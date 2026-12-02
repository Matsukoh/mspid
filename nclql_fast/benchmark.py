"""Benchmark eager reference vs cached NC-LQL on identical synthetic observations."""

import argparse
import copy
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from tensordict import TensorDict

from configs.nclql_socialnav_config import TotalConfig
from nclql.models import AnnealedLangevinDynamics
from socialnav.aggregators import GATAggregator
from socialnav.models import SocialNoiseConditionedCritic
from socialnav.trainer import SocialNCLQLTrainer
from .models import CachedAnnealedLangevinDynamics
from .trainer import CachedSocialNCLQLTrainer


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def measure(function, device, repeats, warmup):
    start = time.perf_counter()
    for _ in range(warmup):
        function()
    synchronize(device)
    warmup_s = time.perf_counter() - start
    durations = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        function()
        synchronize(device)
        durations.append(time.perf_counter() - start)
    return {
        "median_ms": statistics.median(durations) * 1000,
        "min_ms": min(durations) * 1000,
        "warmup_s": warmup_s,
    }


class FixedBuffer:
    def __init__(self, batch):
        self.batch = batch

    def sample(self, size):
        return self.batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--human-num", type=int, default=5)
    parser.add_argument("--td-sample-size", type=int, default=1)
    parser.add_argument("--compile-step", action="store_true")
    parser.add_argument(
        "--compile-reference",
        action="store_true",
        help="Also measure explicitly compiled original forward",
    )
    parser.add_argument("--output", default="evaluations/nclql_fast_benchmark.json")
    args = parser.parse_args()
    if (
        min(
            args.threads,
            args.repeats,
            args.warmup,
            args.batch_size,
            args.human_num,
            args.td_sample_size,
        )
        <= 0
    ):
        parser.error("Counts must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(17)
    device = torch.device(args.device)
    cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
    critic = SocialNoiseConditionedCritic(
        cfg.model.projection_dim + cfg.env.act_dim + cfg.model.time_dim,
        1,
        h_dims=cfg.model.h_dims,
        time_dim=cfg.model.time_dim,
        aggregator=GATAggregator(
            cfg.env.obs_dim,
            cfg.env.r_obs_dim,
            cfg.model.projection_dim,
            enc_hdims=cfg.model.aggregator_enc_hdims,
        ),
    ).to(device)
    sampler_options = dict(
        L=cfg.model.L,
        T=cfg.model.T,
        w=cfg.model.w,
        act_dim=2,
        act_max=[1, 1],
        act_min=[-1, -1],
        q_grad_norm=cfg.model.q_grad_norm,
    )
    original = AnnealedLangevinDynamics(critic, **sampler_options)
    fast = CachedAnnealedLangevinDynamics(
        copy.deepcopy(critic), **sampler_options, compile_step=args.compile_step
    ).to(device)
    samplers = {"reference_eager": original, "cached": fast}
    if args.compile_reference:
        compiled = AnnealedLangevinDynamics(
            copy.deepcopy(critic), **sampler_options
        ).to(device)
        # Compile forward itself: a compiled module's delegated .sample method
        # need not invoke the compiled __call__ entry point.
        compiled.forward = torch.compile(
            compiled.forward, fullgraph=True, dynamic=False
        )
        samplers["reference_compiled_forward"] = compiled
    original.to(device)
    results = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "options": vars(args),
        "L": cfg.model.L,
        "T": cfg.model.T,
        "measurements": {},
    }
    for batch_size in dict.fromkeys((1, args.batch_size)):
        obs = (
            torch.randn(batch_size, 5, device=device),
            torch.randn(batch_size, args.human_num, 4, device=device),
        )
        timings = {}
        for name, sampler in samplers.items():
            timings[name] = measure(
                lambda: sampler.sample(obs, (batch_size, 2)),
                device,
                args.repeats,
                args.warmup,
            )
        timings["eager_speedup"] = (
            timings["reference_eager"]["median_ms"] / timings["cached"]["median_ms"]
        )
        results["measurements"][f"sample_batch_{batch_size}"] = timings
        print(f"sample batch={batch_size}: {json.dumps(timings)}", flush=True)
    size = args.batch_size
    batch = TensorDict(
        {
            "robot_obs": torch.randn(size, 5),
            "next_robot_obs": torch.randn(size, 5),
            "humans_obs": torch.randn(size, args.human_num, 4),
            "next_humans_obs": torch.randn(size, args.human_num, 4),
            "action": torch.rand(size, 2) * 2 - 1,
            "reward": torch.randn(size, 1),
            "done": torch.zeros(size, 1),
        },
        batch_size=[size],
    )
    update_timings = {}
    for name in ("reference_eager", "cached"):
        sampler = samplers[name]
        trainer_cls = (
            SocialNCLQLTrainer
            if name == "reference_eager"
            else CachedSocialNCLQLTrainer
        )
        trainer = trainer_cls(
            sampler,
            sampler.model,
            FixedBuffer(batch),
            torch.optim.Adam(sampler.model.parameters(), lr=cfg.train.lr),
            batch_size=size,
            td_sample_size=args.td_sample_size,
            device=device,
        )

        def update():
            trainer.update()
            trainer.update_target()

        update_timings[name] = measure(update, device, args.repeats, args.warmup)
    update_timings["eager_speedup"] = (
        update_timings["reference_eager"]["median_ms"]
        / update_timings["cached"]["median_ms"]
    )
    results["measurements"]["trainer_update_and_target"] = update_timings
    print(f"update: {json.dumps(update_timings)}", flush=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
