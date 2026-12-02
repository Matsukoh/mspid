import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from configs.nclql_socialnav_config import TotalConfig
from evaluation_suite.aggregation import aggregate_runs
from evaluation_suite.configuration import expand_model_group, manifest_models
from evaluation_suite.registry import AlgorithmRegistry
from evaluation_suite.run import main


def row(model, rate, *, episodes=10, success_count=1, group="nclql"):
    return {
        "model": model,
        "algorithm": "nclql",
        "group": group,
        "scenario": "circle_crossing",
        "human_num": 5,
        "episodes": episodes,
        "episode_reward": rate,
        "cdr": rate,
        "mean_step_return": rate,
        "success_rate": rate,
        "collision_rate": 1 - rate,
        "timeout_rate": 0,
        "avg_nav_time": 30 if not success_count else 8,
        "mean_episode_time_s": 9,
        "success_count": success_count,
    }


class GroupAggregationTest(unittest.TestCase):
    def test_training_runs_are_equally_weighted_and_variance_is_sample_variance(self):
        a, b = (
            row("arbitrary_a", 0.2, episodes=10),
            row("arbitrary_b", 0.8, episodes=100),
        )
        result = aggregate_runs([a, b])[0]
        self.assertAlmostEqual(result["success_rate_mean"], 0.5)
        self.assertAlmostEqual(result["success_rate_variance"], 0.18)
        self.assertAlmostEqual(result["success_rate_std"], 0.18**0.5)
        self.assertEqual(result["success_rate_n"], 2)
        self.assertEqual(result["episode_count_total"], 110)
        self.assertEqual(result["variance_ddof"], 1)

    def test_single_run_has_unknown_variance_and_no_success_time_is_not_a_sentinel_score(
        self,
    ):
        first = row("a", 0, success_count=0)
        result = aggregate_runs([first])[0]
        self.assertEqual(result["success_rate_mean"], 0)
        self.assertIsNone(result["success_rate_variance"])
        self.assertIsNone(result["success_rate_std"])
        self.assertIsNone(result["avg_nav_time_mean"])
        self.assertEqual(result["avg_nav_time_n"], 0)
        second = row("b", 1)
        result = aggregate_runs([first, second])[0]
        self.assertEqual(result["avg_nav_time_mean"], 8)
        self.assertEqual(result["avg_nav_time_n"], 1)
        self.assertIsNone(result["avg_nav_time_variance"])

    def test_failed_runs_are_missing_instead_of_zero_scores(self):
        observed = row("a", 0.8)
        expected = [observed, row("missing_b", 0), row("missing_c", 0)]
        result = aggregate_runs([observed], expected)[0]
        self.assertEqual(result["run_count"], 1)
        self.assertEqual(result["expected_runs"], 3)
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing_models"], ["missing_b", "missing_c"])
        self.assertEqual(result["success_rate_mean"], 0.8)
        empty = aggregate_runs([], expected)[0]
        self.assertEqual(empty["run_count"], 0)
        self.assertIsNone(empty["success_rate_mean"])

    def test_population_and_scenario_are_not_mixed(self):
        rows = [row("a", 0.1), row("b", 0.3)]
        rows.append({**row("a", 0.9), "human_num": 10})
        rows.append({**row("a", 0.5), "scenario": "square_crossing"})
        result = aggregate_runs(rows)
        self.assertEqual(len(result), 3)
        self.assertEqual([r["run_count"] for r in result], [2, 1, 1])
        with self.assertRaises(ValueError):
            aggregate_runs([rows[0], rows[0]])
        with self.assertRaises(ValueError):
            aggregate_runs([rows[0], {**rows[1], "algorithm": "qsm"}])

    def test_group_expansion_and_manifest_accept_arbitrary_paths_and_counts(self):
        models = expand_model_group(
            ["nclql", "weights/apple", "run-xyz/model.pth"], {"nclql__run001"}
        )
        self.assertEqual([m.label for m in models], ["nclql__run002", "nclql__run003"])
        self.assertEqual([m.group for m in models], ["nclql", "nclql"])
        self.assertEqual(models[1].run_path, "run-xyz/model.pth")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.yaml"
            path.write_text("""groups:
- algorithm: nclql
  overrides:
    model: {w: 50}
  runs:
    - folder-whatever
    - label: custom_name
      run_path: no-numeric-seed/weights.pth
      overrides:
        model: {T: 1}
- group: qsm_group
  algorithm: qsm
  runs: [other-name]
""")
            models = manifest_models(path)
            self.assertEqual(len(models), 3)
            self.assertEqual(models[1].label, "custom_name")
            self.assertEqual(models[1].overrides, {"model": {"w": 50, "T": 1}})
            self.assertEqual(models[2].group, "qsm_group")
            self.assertEqual(
                Path(models[0].run_path), (path.parent / "folder-whatever").resolve()
            )

    def test_group_cli_end_to_end_and_duplicate_checkpoint_rejection(self):
        class Policy(torch.nn.Module):
            def __init__(self, go):
                super().__init__()
                self.go = go

            def sample(self, observations, shape):
                return torch.tensor([[1.0 if self.go else 0.0, 0.0]])

        registry = AlgorithmRegistry()
        registry.register(
            "fixture",
            config_type=TotalConfig,
            builder=lambda cfg, checkpoint, device: Policy(checkpoint["go"]),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for name, go, seed in (
                ("any-folder-name", False, 17),
                ("not-a-seed", True, 99),
            ):
                folder = root / name
                folder.mkdir()
                cfg = TotalConfig(
                    _cli_parse_args=False, _env_file=None, train={"random_seed": seed}
                )
                path = folder / "weights.pth"
                torch.save(
                    {"algorithm": "NC-LQL", "config": cfg.model_dump(), "go": go}, path
                )
                paths.append(str(path))
            with (
                patch("evaluation_suite.run.builtin_registry", return_value=registry),
                contextlib.redirect_stdout(io.StringIO()) as stream,
            ):
                self.assertEqual(
                    main(
                        [
                            "--model-group",
                            "fixture",
                            *paths,
                            "--human-counts",
                            "0",
                            "--device",
                            "cpu",
                            "--dry-run",
                        ]
                    ),
                    0,
                )
            plan = json.loads(stream.getvalue())
            self.assertEqual([cell["seed"] for cell in plan["cells"]], [17, 17])
            self.assertEqual(
                [cell["checkpoint_training_seed"] for cell in plan["cells"]], [17, 99]
            )
            output = root / "output"
            args = [
                "--model-group",
                "method_a:fixture",
                *paths,
                "--model-group",
                "method_b:fixture",
                paths[1],
                "--human-counts",
                "0",
                "--scenarios",
                "circle_crossing",
                "--episodes",
                "2",
                "--seed",
                "7",
                "--device",
                "cpu",
                "--compare",
                "--group-set",
                "method_a:model.w=25",
                "--model-set",
                "method_a__run001:model.w=10",
                "--output-dir",
                str(output),
            ]
            with (
                patch("evaluation_suite.run.builtin_registry", return_value=registry),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main(args), 0)
            grouped = json.loads((output / "algorithm_summary.json").read_text())
            a, b = grouped
            self.assertEqual(a["group"], "method_a")
            self.assertEqual(a["run_count"], 2)
            self.assertEqual(a["success_rate_mean"], 0.5)
            self.assertEqual(a["success_rate_variance"], 0.5)
            self.assertEqual(b["run_count"], 1)
            self.assertIsNone(b["success_rate_variance"])
            with (output / "algorithm_summary.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            flat = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(flat), 3)
            self.assertEqual({r["checkpoint_training_seed"] for r in flat}, {17, 99})
            cfg = json.loads(
                (
                    output / "method_a__run001/circle_crossing/humans_0000/config.json"
                ).read_text()
            )
            self.assertEqual(cfg["model"]["w"], 10)
            self.assertTrue(
                (output / "comparisons/by_model/circle_crossing.png").is_file()
            )
            with (
                patch("evaluation_suite.run.builtin_registry", return_value=registry),
                contextlib.redirect_stderr(io.StringIO()) as stream,
                self.assertRaises(SystemExit),
            ):
                main(
                    [
                        "--model-group",
                        "fixture",
                        paths[0],
                        paths[0],
                        "--human-counts",
                        "0",
                        "--device",
                        "cpu",
                        "--dry-run",
                    ]
                )
            self.assertIn("Duplicate checkpoint", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
