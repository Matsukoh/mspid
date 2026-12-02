import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from evaluation_suite.configuration import (
    ModelRun,
    environment_signature,
    manifest_models,
    parse_assignment,
    parse_model,
    restore_run,
)
from evaluation_suite.registry import AlgorithmRegistry, builtin_registry
from evaluation_suite.run import build_plan, comparison_mismatches, main, parser


class SuiteTest(unittest.TestCase):
    def config(self, name="nclql", **kwargs):
        cls = importlib.import_module(f"configs.{name}_socialnav_config").TotalConfig
        return cls(_cli_parse_args=False, _env_file=None, **kwargs)

    def save(self, directory, name="nclql", config=None):
        cfg = config or self.config(name)
        path = Path(directory) / f"{name}.pth"
        torch.save(
            {
                "algorithm": cfg.train.training_alg,
                "config": cfg.model_dump(),
                "step": 4,
            },
            path,
        )
        return path

    def test_saved_config_and_sampler_settings_ignore_ambient_settings(self):
        cfg = self.config(model={"w": 83, "L": 3}, sim={"square_width": 12})
        with tempfile.TemporaryDirectory() as directory:
            path = self.save(directory, config=cfg)
            with patch.dict(
                os.environ,
                {"EXPERIMENT_MODEL__W": "999", "EXPERIMENT_SIM__SQUARE_WIDTH": "999"},
            ):
                restored, _, _, source, _ = restore_run(
                    ModelRun("nc", "nclql", str(path)), builtin_registry().get("nclql")
                )
            self.assertEqual(restored.model.w, 83)
            self.assertEqual(restored.model.L, 3)
            self.assertEqual(restored.sim.square_width, 12)
            self.assertEqual(source, "checkpoint.config")
            self.assertFalse(restored.log.wandb)
            self.assertFalse(restored.log.save_model)

    def test_saved_evaluation_settings_and_explicit_eval_overrides(self):
        cfg = self.config("sac", eval={"deterministic": False, "episodes": 7})
        with tempfile.TemporaryDirectory() as directory:
            path = self.save(directory, "sac", cfg)
            model = ModelRun("sac", "sac", str(path))
            restored, *_ = restore_run(model, builtin_registry().get("sac"))
            self.assertFalse(restored.eval.deterministic)
            self.assertEqual(restored.eval.episodes, 7)
            restored, *_ = restore_run(
                model, builtin_registry().get("sac"), {"eval": {"deterministic": True}}
            )
            self.assertTrue(restored.eval.deterministic)

    def test_global_then_model_overrides_are_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.save(directory)
            model = ModelRun("nc", "nclql", str(path), overrides={"model": {"w": 50}})
            restored, *_ = restore_run(
                model,
                builtin_registry().get("nclql"),
                {"model": {"w": 25}, "sim": {"square_width": 10}},
            )
            self.assertEqual(restored.model.w, 50)
            self.assertEqual(restored.sim.square_width, 10)
            with self.assertRaises(ValueError):
                restore_run(
                    model, builtin_registry().get("nclql"), {"model": {"unknown": 1}}
                )
            with self.assertRaisesRegex(ValueError, "Algorithm mismatch"):
                restore_run(model, builtin_registry().get("qsm"))

    def test_external_and_adjacent_config_priority(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.save(directory)
            external = Path(directory) / "training.json"
            cfg = self.config(model={"w": 31})
            external.write_text(cfg.model_dump_json())
            model = ModelRun("nc", "nclql", str(path), config_path=str(external))
            restored, *_ = restore_run(model, builtin_registry().get("nclql"))
            self.assertEqual(restored.model.w, 31)
            torch.save({"algorithm": "NC-LQL"}, path)
            (Path(directory) / "config.yaml").write_text(
                yaml.safe_dump({k: {"value": v} for k, v in cfg.model_dump().items()})
            )
            model.config_path = None
            restored, *_ = restore_run(model, builtin_registry().get("nclql"))
            self.assertEqual(restored.model.w, 31)

    def test_parsers_manifest_relative_paths_and_duplicate_registry(self):
        model = parse_model("seed2:nclql=some path/model.pth")
        self.assertEqual(
            (model.label, model.algorithm, model.run_path),
            ("seed2", "nclql", "some path/model.pth"),
        )
        self.assertEqual(
            parse_assignment("env.time-limit=2.5"), {"env": {"time_limit": 2.5}}
        )
        self.assertEqual(
            parse_assignment("model.h_dims=[32, 64]"), {"model": {"h_dims": [32, 64]}}
        )
        self.assertEqual(
            parse_assignment("eval.deterministic=false"),
            {"eval": {"deterministic": False}},
        )
        for bad in ("../escape:nclql=path", "broken"):
            with self.assertRaises(ValueError):
                parse_model(bad)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.yaml"
            path.write_text(
                "models:\n- label: nc\n  algorithm: nclql\n  run_path: weights\n  config_path: config.json\n"
            )
            model = manifest_models(path)[0]
            self.assertEqual(Path(model.run_path), (path.parent / "weights").resolve())
            self.assertEqual(
                Path(model.config_path), (path.parent / "config.json").resolve()
            )
        registry = AlgorithmRegistry()
        registry.register(
            "mine", config_type=self.config().__class__, builder=lambda *a: None
        )
        with self.assertRaises(ValueError):
            registry.register("mine", config_type="x:Y", builder=lambda *a: None)

    def test_plan_restores_saved_scenario_and_reports_physical_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            first = self.save(
                directory,
                config=self.config(
                    sim={"test_scenario": "square_crossing"},
                    eval={"save_robot_trajs": True},
                ),
            )
            models = [
                ModelRun("a", "nclql", str(first)),
                ModelRun(
                    "b", "nclql", str(first), overrides={"humans": {"v_pref": 1.2}}
                ),
            ]
            args = parser().parse_args(["--human-counts", "1", "3", "--device", "cpu"])
            cells = build_plan(
                models, builtin_registry(), args, {}, Path(directory) / "out"
            )
            self.assertTrue(all(c.scenario == "square_crossing" for c in cells))
            self.assertEqual(len(comparison_mismatches(cells)), 2)
            self.assertNotEqual(
                environment_signature(cells[0].cfg), environment_signature(cells[2].cfg)
            )
            self.assertEqual(cells[0].cfg.sim.human_num, 1)
            self.assertEqual(cells[1].cfg.sim.human_num, 3)
            self.assertTrue(cells[0].cfg.eval.save_robot_trajs)
            args.save_trajectories = False
            overridden = build_plan(
                models, builtin_registry(), args, {}, Path(directory) / "out2"
            )
            self.assertFalse(overridden[0].cfg.eval.save_robot_trajs)

    def test_dry_run_is_read_only_and_mismatch_fails_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.save(directory)
            output = Path(directory) / "output"
            argv = [
                "--algorithm",
                "nclql",
                "--run-path",
                str(path),
                "--human-counts",
                "1",
                "--episodes",
                "2",
                "--device",
                "cpu",
                "--output-dir",
                str(output),
            ]
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(main(argv + ["--dry-run"]), 0)
            plan = json.loads(stream.getvalue())
            self.assertFalse(plan["guidance"])
            self.assertFalse(output.exists())
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                main(
                    [
                        "--model",
                        f"a:nclql={path}",
                        "--model",
                        f"b:nclql={path}",
                        "--group",
                        "a=variant_a",
                        "--group",
                        "b=variant_b",
                        "--model-set",
                        "b:humans.v_pref=2",
                        "--human-counts",
                        "1",
                        "--device",
                        "cpu",
                        "--output-dir",
                        str(output),
                    ]
                )
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output.exists())

    def test_all_builtin_policy_builders_restore_and_sample_without_guidance(self):
        registry = builtin_registry()
        for key in registry.keys():
            with self.subTest(algorithm=key):
                spec = registry.get(key)
                config_type = spec.config_class()
                fields = config_type.model_fields["model"].annotation.model_fields
                settings = {
                    "h_dims": [8],
                    "projection_dim": 8,
                    "aggregator_enc_hdims": [8],
                }
                for name, value in (
                    ("time_dim", 4),
                    ("L", 2),
                    ("T", 1),
                    ("n_timesteps", 2),
                ):
                    if name in fields:
                        settings[name] = value
                cfg = config_type(_cli_parse_args=False, _env_file=None, model=settings)
                with patch("socialnav.checkpoints.load_weights"):
                    original = spec.builder(
                        cfg,
                        {"actor_state_dict": {}, "critic_state_dict": {}},
                        torch.device("cpu"),
                    )
                if key == "mspid-bi":
                    self.assertEqual(original.uniform_z, cfg.model.uniform_z)
                if key == "mspid-rmflow":
                    from flow.models import RMFlowPolicy

                    original = RMFlowPolicy(
                        original.vnet,
                        2,
                        cfg.env.action_space_high,
                        cfg.env.action_space_low,
                        sigma=0.0004,
                        sigma_min=0.002,
                    )
                original.eval()
                checkpoint = {"actor_state_dict": original.state_dict()}
                if key in ("nclql", "lql"):
                    checkpoint["critic_state_dict"] = original.model.state_dict()
                restored = spec.builder(cfg, checkpoint, torch.device("cpu"))
                restored.eval()
                for count in (0, 2):
                    observations = (torch.zeros(1, 1, 5), torch.zeros(1, count, 4))
                    torch.manual_seed(77)
                    expected = spec.sampler(original, observations, (1, 2))
                    torch.manual_seed(77)
                    actual = spec.sampler(restored, observations, (1, 2))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertEqual(actual.shape, (1, 2))
                self.assertTrue(all(p.grad is None for p in restored.parameters()))

    def test_failed_new_algorithm_is_recorded_and_other_runs_can_continue(self):
        class Policy(torch.nn.Module):
            def __init__(self, bad):
                super().__init__()
                self.bad = bad

            def sample(self, observations, shape):
                return torch.full(shape, float("nan") if self.bad else 0.0)

        registry = AlgorithmRegistry()
        registry.register(
            "fixture",
            config_type=self.config().__class__,
            builder=lambda cfg, checkpoint, device: Policy(
                checkpoint.get("bad", False)
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = self.config(env={"time_limit": 1.5})
            good = self.save(directory, config=cfg)
            bad = root / "bad.pth"
            checkpoint = torch.load(good, weights_only=True)
            checkpoint["bad"] = True
            torch.save(checkpoint, bad)
            output = root / "output"
            with (
                patch("evaluation_suite.run.builtin_registry", return_value=registry),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                status = main(
                    [
                        "--model",
                        f"bad:fixture={bad}",
                        "--model",
                        f"good:fixture={good}",
                        "--human-counts",
                        "0",
                        "--episodes",
                        "1",
                        "--device",
                        "cpu",
                        "--continue-on-error",
                        "--output-dir",
                        str(output),
                    ]
                )
            self.assertEqual(status, 1)
            completion = json.loads((output / "completion.json").read_text())
            self.assertEqual(completion["completed_conditions"], 1)
            self.assertEqual(completion["failures"][0]["model"], "bad")
            self.assertEqual(completion["failures"][0]["error_type"], "ValueError")
            self.assertEqual(
                json.loads((output / "summary.json").read_text())[0]["model"], "good"
            )

    def test_new_algorithm_plugin_runs_full_comparison_and_zero_pedestrians(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = self.config(env={"time_limit": 2})
            path = self.save(directory, config=cfg)
            plugin = root / "suite_fixture_plugin.py"
            plugin.write_text("""import torch
from torch import nn
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(2))
    def forward(self, obs):
        return self.anchor.detach().reshape(1, 2)
def build(cfg, checkpoint, device):
    return Policy().to(device)
def sample(policy, obs, shape):
    return policy(obs)
def register_algorithms(registry):
    registry.register("fixture", config_type="configs.nclql_socialnav_config:TotalConfig", builder=build, sampler=sample)
""")
            output = root / "output"
            sys.path.insert(0, directory)
            try:
                args = [
                    "--plugin",
                    "suite_fixture_plugin",
                    "--model",
                    f"a:fixture={path}",
                    "--model",
                    f"b:fixture={path}",
                    "--group",
                    "a=variant_a",
                    "--group",
                    "b=variant_b",
                    "--human-counts",
                    "0",
                    "1",
                    "--scenarios",
                    "circle_crossing",
                    "square_crossing",
                    "--episodes",
                    "2",
                    "--device",
                    "cpu",
                    "--seed",
                    "11",
                    "--case-start",
                    "3",
                    "--compare",
                    "--save-trajectories",
                    "--model-set",
                    "b:model.w=50",
                    "--output-dir",
                    str(output),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(args), 0)
                summary = json.loads((output / "summary.json").read_text())
                self.assertEqual(len(summary), 8)
                self.assertTrue(all(r["paired_initial_states"] for r in summary))
                self.assertTrue(all(r["timeout_count"] == 2 for r in summary))
                cell = output / "b" / "square_crossing" / "humans_0000"
                resolved = json.loads((cell / "config.json").read_text())
                self.assertEqual(resolved["model"]["w"], 50)
                self.assertEqual(resolved["sim"]["test_scenario"], "square_crossing")
                self.assertFalse(resolved["log"]["wandb"])
                result = json.loads((cell / "results.json").read_text())
                self.assertFalse(result["guidance"])
                self.assertEqual([e["case_id"] for e in result["episodes"]], [3, 4])
                self.assertEqual(
                    [e["sampling_seed"] for e in result["episodes"]], [14, 15]
                )
                self.assertEqual(
                    result["episodes"][0]["initial_conditions"]["humans"], []
                )
                self.assertTrue(
                    (output / "comparisons" / "circle_crossing.png")
                    .read_bytes()
                    .startswith(b"\x89PNG")
                )
                self.assertEqual(
                    json.loads((output / "completion.json").read_text())[
                        "completed_conditions"
                    ],
                    8,
                )
            finally:
                sys.path.remove(directory)
                sys.modules.pop("suite_fixture_plugin", None)


if __name__ == "__main__":
    unittest.main()
