"""Measure synchronized sample-call latency using preloaded ReWACS observations."""

from time import perf_counter

import numpy as np
import torch

from evaluation_suite.configuration import fingerprint
from evaluation_suite.environment import make_environment, observation_builder, snapshot
from evaluation_suite.evaluator import seed_all
from evaluation_suite.registry import builtin_registry


def build_cached_nclql(cfg, checkpoint, device):
    from evaluation_suite.registry import build_standard_policy
    from nclql_fast import CachedAnnealedLangevinDynamics

    base = build_standard_policy(cfg, checkpoint, device)
    policy = CachedAnnealedLangevinDynamics(
        base.model,
        L=base.L,
        T=base.T,
        act_dim=base.act_dim,
        act_max=base.act_max.detach().cpu().tolist(),
        act_min=base.act_min.detach().cpu().tolist(),
        q_grad_norm=base.q_grad_norm,
        w=base.w,
        step_lr=base.step_lr,
    ).to(device)
    policy.load_state_dict(base.state_dict(), strict=True)
    policy.sigmas.copy_(base.sigmas)
    return policy.eval()


def benchmark_registry():
    registry = builtin_registry()
    registry.register(
        "nclql-fast",
        config_type="configs.nclql_socialnav_config:TotalConfig",
        builder=build_cached_nclql,
    )
    return registry


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def stack_observations(items):
    first = items[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(items, dim=0)
    if isinstance(first, tuple):
        return tuple(
            stack_observations([item[i] for item in items]) for i in range(len(first))
        )
    if isinstance(first, list):
        return [
            stack_observations([item[i] for item in items]) for i in range(len(first))
        ]
    if isinstance(first, dict):
        return {key: stack_observations([item[key] for item in items]) for key in first}
    raise TypeError("Observation adapters must return tensors, tuples, lists or dicts")


def prepare_inputs(cfg, spec, device, batch_size, pool_size, seed):
    seed_all(seed)
    env = make_environment(cfg)
    observe = (spec.observation_builder or observation_builder)(cfg, device)
    observations, scenes = [], []
    for case in range(pool_size):
        seed_all(seed)
        robot, humans = env.reset("test", test_case=case)
        if len(env.humans) != cfg.sim.human_num:
            raise ValueError("Scenario did not create the requested pedestrian count")
        observations.append(observe(robot, humans))
        scenes.append(snapshot(env))
    # Preload all inputs and construct batches BEFORE starting any timers.
    batches = [
        stack_observations(
            [observations[(offset + i) % pool_size] for i in range(batch_size)]
        )
        for offset in range(pool_size)
    ]
    synchronize(device)
    return batches, fingerprint(scenes)


def latency_statistics(durations_s, batch_size):
    durations = np.asarray(durations_s, dtype=float)
    if (
        durations.ndim != 1
        or not len(durations)
        or not np.isfinite(durations).all()
        or (durations <= 0).any()
    ):
        raise ValueError("Durations must be a nonempty positive finite vector")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    mean_s = float(durations.mean())
    return {
        "calls": len(durations),
        "call_mean_ms": mean_s * 1000,
        "call_median_ms": float(np.median(durations)) * 1000,
        "call_p95_ms": float(np.percentile(durations, 95)) * 1000,
        "call_min_ms": float(durations.min()) * 1000,
        "call_max_ms": float(durations.max()) * 1000,
        "call_std_ms": float(durations.std(ddof=1)) * 1000
        if len(durations) > 1
        else None,
        "amortized_mean_ms_per_action": mean_s * 1000 / batch_size,
        "actions_per_second": batch_size / mean_s,
    }


def measure_policy(
    policy, spec, batches, *, device, act_dim, batch_size, warmup, repeats, seed
):
    if warmup < 1 or repeats < 1 or not batches:
        raise ValueError("warmup, repeats and input pool must be positive")
    policy.eval()
    seed_all(seed)

    def sample(index):
        # ALD needs action gradients: never wrap this in inference_mode().
        with torch.no_grad():
            return spec.sampler(
                policy, batches[index % len(batches)], (batch_size, act_dim)
            )

    synchronize(device)
    start = perf_counter()
    for index in range(warmup):
        action = sample(index)
    synchronize(device)
    warmup_s = perf_counter() - start
    if (
        not isinstance(action, torch.Tensor)
        or tuple(action.shape) != (batch_size, act_dim)
        or not torch.isfinite(action).all()
    ):
        raise ValueError(
            "Sampler must return a finite tensor with shape (batch_size, act_dim)"
        )
    # Seed separately: changing warmup count must not change the measurement RNG.
    seed_all(seed)
    durations = []
    for index in range(repeats):
        synchronize(device)
        start = perf_counter()
        action = sample(index)
        synchronize(device)
        durations.append(perf_counter() - start)
    # Validate outside the timer to avoid including reductions/device transfers.
    if not torch.isfinite(action).all():
        raise ValueError("Sampler returned nonfinite actions during measurement")
    return {
        **latency_statistics(durations, batch_size),
        "warmup_s": warmup_s,
        "call_durations_ms": [value * 1000 for value in durations],
    }
