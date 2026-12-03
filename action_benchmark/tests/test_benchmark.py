import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from action_benchmark.core import latency_statistics, measure_policy, stack_observations
from action_benchmark.reports import aggregate
from action_benchmark.run import main
from configs.nclql_socialnav_config import TotalConfig
from socialnav.aggregators import GATAggregator
from socialnav.models import SocialNoiseConditionedCritic


class BenchmarkTest(unittest.TestCase):
    def test_statistics_separate_call_latency_and_batch_throughput(self):
        result = latency_statistics([0.001, 0.003], 4)
        self.assertAlmostEqual(result["call_mean_ms"], 2)
        self.assertAlmostEqual(result["call_median_ms"], 2)
        self.assertAlmostEqual(result["call_std_ms"], 2**0.5)
        self.assertAlmostEqual(result["amortized_mean_ms_per_action"], 0.5)
        self.assertAlmostEqual(result["actions_per_second"], 2000)
        self.assertIsNone(latency_statistics([1], 1)["call_std_ms"])
        for bad in ([], [0], [float("nan")]):
            with self.assertRaises(ValueError):
                latency_statistics(bad, 1)

    def test_warmup_excluded_synchronization_and_action_gradient_mode(self):
        calls = []

        class Policy(torch.nn.Module):
            def sample(self, observations, shape):
                calls.append(torch.is_grad_enabled())
                return torch.zeros(shape)

        spec = SimpleNamespace(
            sampler=lambda policy, obs, shape: policy.sample(obs, shape)
        )
        with (
            patch("action_benchmark.core.synchronize") as synchronize,
            patch(
                "action_benchmark.core.perf_counter",
                side_effect=[0, 10, 10, 10.002, 11, 11.004],
            ),
        ):
            result = measure_policy(
                Policy(),
                spec,
                [torch.zeros(1, 5)],
                device=torch.device("cpu"),
                act_dim=2,
                batch_size=1,
                warmup=3,
                repeats=2,
                seed=17,
            )
        self.assertEqual(calls, [False] * 5)
        self.assertAlmostEqual(result["warmup_s"], 10)
        self.assertAlmostEqual(result["call_mean_ms"], 3)
        self.assertEqual(synchronize.call_count, 6)

    def test_nested_batching_preserves_zero_human_shape(self):
        obs = (torch.zeros(1, 5), {"humans": torch.zeros(1, 0, 4)})
        batched = stack_observations([obs, obs, obs])
        self.assertEqual(batched[0].shape, (3, 5))
        self.assertEqual(batched[1]["humans"].shape, (3, 0, 4))

    def test_aggregation_uses_checkpoint_means_and_sample_variance(self):
        def row(value):
            return dict(
                group="test",
                algorithm="mspid",
                scenario="circle_crossing",
                human_num=5,
                batch_size=1,
                device="cpu",
                call_mean_ms=value,
                call_median_ms=value,
                call_p95_ms=value,
                amortized_mean_ms_per_action=value,
                actions_per_second=value,
            )

        result = aggregate([row(1), row(3)])[0]
        self.assertEqual(result["run_count"], 2)
        self.assertEqual(result["call_mean_ms_mean"], 2)
        self.assertEqual(result["call_mean_ms_variance"], 2)
        self.assertIsNone(aggregate([row(1)])[0]["call_mean_ms_variance"])

    def test_sac_and_rmflow_registry_adapters_with_initialized_weights(self):
        from action_benchmark.core import benchmark_registry
        from flow.models import RMFlowPolicy
        from sac.models import SocialGaussianPolicy
        from socialnav.models import SocialConditionalMeanVelocityNet

        registry = benchmark_registry()
        for key in ("sac", "mspid-rmflow"):
            spec = registry.get(key)
            cfg = spec.config_class()(_cli_parse_args=False, _env_file=None)
            aggregator = GATAggregator(
                4, 5, cfg.model.projection_dim, enc_hdims=cfg.model.aggregator_enc_hdims
            )
            if key == "sac":
                actor = SocialGaussianPolicy(
                    cfg.model.projection_dim,
                    2,
                    aggregator=aggregator,
                    h_dims=cfg.model.h_dims,
                    act_min=[-1, -1],
                    act_max=[1, 1],
                    log_std_min=cfg.model.log_std_min,
                    log_std_max=cfg.model.log_std_max,
                )
            else:
                vnet = SocialConditionalMeanVelocityNet(
                    cfg.model.projection_dim,
                    2,
                    h_dim=256,
                    time_dim=cfg.model.time_dim,
                    aggregator=aggregator,
                )
                actor = RMFlowPolicy(vnet, 2, [1, 1], [-1, -1])
            policy = spec.builder(
                cfg, {"actor_state_dict": actor.state_dict()}, torch.device("cpu")
            )
            result = measure_policy(
                policy,
                spec,
                [(torch.zeros(1, 5), torch.zeros(1, 3, 4))],
                device=torch.device("cpu"),
                act_dim=2,
                batch_size=1,
                warmup=1,
                repeats=2,
                seed=17,
            )
            self.assertEqual(result["calls"], 2)
            self.assertGreater(result["call_mean_ms"], 0)

    def test_checkpoint_cli_multirun_fast_variant_and_config_overrides(self):
        cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
        cfg.model.L, cfg.model.T = 3, 1
        cfg.model.projection_dim, cfg.model.time_dim = 16, 8
        cfg.model.h_dims = [16, 16]
        critic = SocialNoiseConditionedCritic(
            26,
            1,
            h_dims=[16, 16],
            time_dim=8,
            aggregator=GATAggregator(
                4, 5, 16, enc_hdims=cfg.model.aggregator_enc_hdims
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for name in ("arbitrary", "77"):
                checkpoint = root / name / "model_best.pth"
                checkpoint.parent.mkdir()
                torch.save(
                    {
                        "critic_state_dict": critic.state_dict(),
                        "config": cfg.model_dump(),
                        "algorithm": "NC-LQL",
                    },
                    checkpoint,
                )
                paths.append(str(checkpoint.parent))
            output = root / "output"
            main(
                [
                    "--model-group",
                    "original:nclql",
                    *paths,
                    "--model-group",
                    "fast:nclql-fast",
                    *paths,
                    "--set",
                    "model.L=2",
                    "--human-counts",
                    "0",
                    "3",
                    "--batch-sizes",
                    "1",
                    "2",
                    "--observation-pool-size",
                    "2",
                    "--warmup",
                    "1",
                    "--repeats",
                    "2",
                    "--no-plot",
                    "--output-dir",
                    str(output),
                ]
            )
            data = json.loads((output / "results.json").read_text())
            self.assertTrue(data["metadata"]["complete"])
            hardware = json.loads((output / "hardware.json").read_text())
            self.assertEqual(data["metadata"]["hardware"], hardware)
            self.assertEqual(hardware["selected_device"]["type"], "cpu")
            self.assertEqual(len(data["runs"]), 16)
            self.assertEqual(len(data["groups"]), 8)
            self.assertTrue(all(g["run_count"] == 2 for g in data["groups"]))
            for row in data["runs"]:
                resolved = json.loads(Path(row["resolved_config"]).read_text())
                self.assertEqual(resolved["model"]["L"], 2)
                self.assertEqual(resolved["model"]["T"], 1)
                matching = [
                    r
                    for r in data["runs"]
                    if r["human_num"] == row["human_num"]
                    and r["batch_size"] == row["batch_size"]
                ]
                self.assertEqual(len({r["input_scene_hash"] for r in matching}), 1)
            for filename in ("runs.csv", "groups.csv", "timings.csv"):
                self.assertTrue((output / filename).is_file())


if __name__ == "__main__":
    unittest.main()
