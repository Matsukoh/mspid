"""One unguided evaluation cell; no guidance modules or modified scenarios."""

import math
from pathlib import Path
import random

import numpy as np
import torch

from .configuration import fingerprint
from .environment import make_environment, observation_builder, snapshot


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def evaluate_cell(
    cfg,
    policy,
    spec,
    *,
    episodes,
    seed,
    case_start=0,
    discount=0.99,
    output=None,
    render=False,
    render_type="video",
    render_episodes=1,
    save_trajectories=False,
    environment_factory=make_environment,
):
    from rewacs.envs.utils.action import ActionXY
    from rewacs.envs.utils.info import Collision, ReachGoal, Timeout

    if episodes <= 0 or not 0 <= discount <= 1:
        raise ValueError("episodes must be positive; discount must be in [0, 1]")
    if render:
        import matplotlib

        matplotlib.use("Agg")
    env = environment_factory(cfg)
    if render:
        # Keep ReWACS shapes/colors while using an available font in headless exports.
        import matplotlib

        matplotlib.rcParams["font.family"] = "DejaVu Sans"
    device = torch.device(cfg.eval.device)
    observe = (spec.observation_builder or observation_builder)(cfg, device)
    low = torch.as_tensor(cfg.env.action_space_low, device=device)
    high = torch.as_tensor(cfg.env.action_space_high, device=device)
    records = []
    for index in range(episodes):
        case_id = case_start + index
        sample_seed = (seed + case_id) % (2**32)
        seed_all(sample_seed)
        # ReWACS uses its usual phase-specific base seed + explicit test case.
        robot, humans = env.reset("test", test_case=case_id)
        if len(env.humans) != cfg.sim.human_num:
            raise ValueError("Scenario did not create the requested pedestrian count")
        initial = snapshot(env)
        if render:
            # Preserve the actual initial frame in the standard ReWACS renderer.
            env.states.append(
                [
                    env.robot.get_full_state(),
                    [h.get_full_state() for h in env.humans],
                    [h.id for h in env.humans],
                ]
            )
        trajectory = [env.robot.get_position()] if save_trajectories else None
        human_trajectory = (
            [[h.get_position() for h in env.humans]] if save_trajectories else None
        )
        rewards, done = [], False
        # ReWACS terminates before this bound; guard custom environments too.
        max_steps = math.ceil(cfg.env.time_limit / cfg.env.time_step) + 2
        while not done:
            observations = observe(robot, humans)
            action = spec.sampler(policy, observations, (1, cfg.env.act_dim))
            if (
                not isinstance(action, torch.Tensor)
                or tuple(action.shape) != (1, 2)
                or not torch.isfinite(action).all()
            ):
                raise ValueError("Algorithm sampler must return finite Tensor[1, 2]")
            action = action.detach().to(device).clamp(low, high).cpu()[0].tolist()
            robot, humans, reward, done, info = env.step(ActionXY(*action))
            rewards.append(float(reward))
            if save_trajectories:
                trajectory.append(env.robot.get_position())
                human_trajectory.append([h.get_position() for h in env.humans])
            if len(rewards) > max_steps:
                raise RuntimeError(
                    "Environment failed to terminate within its configured time limit"
                )
        if isinstance(info, ReachGoal):
            outcome = "success"
        elif isinstance(info, Collision):
            outcome = "collision"
        elif isinstance(info, Timeout):
            outcome = "timeout"
        else:
            raise RuntimeError(f"Unexpected terminal status: {info}")
        returns, g = [], 0.0
        for reward in reversed(rewards):
            g = reward + discount * g
            returns.append(g)
        record = {
            "case_id": case_id,
            "sampling_seed": sample_seed,
            "outcome": outcome,
            "episode_reward": sum(rewards),
            "cdr": g,
            "mean_step_return": float(np.mean(returns)),
            "steps": len(rewards),
            "navigation_time_s": float(env.global_time),
            "scene_hash": fingerprint(initial),
            "initial_conditions": initial,
        }
        if save_trajectories:
            record.update(
                robot_trajectory=trajectory, human_trajectories=human_trajectory
            )
        if render and index < render_episodes:
            directory = Path(output) / "renders"
            directory.mkdir(parents=True, exist_ok=True)
            filename = (
                directory
                / f"case_{case_id:05d}.{'mp4' if render_type == 'video' else 'png'}"
            )
            env.render(render_type, str(filename))
            record["render_file"] = str(filename)
        records.append(record)
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == episodes:
            print(f"  case {case_id} ({index + 1}/{episodes}): {outcome}", flush=True)
    success = [r for r in records if r["outcome"] == "success"]
    counts = {
        name: sum(r["outcome"] == name for r in records)
        for name in ("success", "collision", "timeout")
    }
    metrics = {
        key: float(np.mean([r[key] for r in records]))
        for key in ("episode_reward", "cdr", "mean_step_return")
    }
    metrics.update({f"{name}_rate": count / episodes for name, count in counts.items()})
    metrics.update(
        avg_nav_time=float(np.mean([r["navigation_time_s"] for r in success]))
        if success
        else float(env.time_limit),
        mean_episode_time_s=float(np.mean([r["navigation_time_s"] for r in records])),
        episode_reward_std=float(np.std([r["episode_reward"] for r in records])),
        **{f"{name}_count": count for name, count in counts.items()},
    )
    return {
        "guidance": False,
        "metrics": metrics,
        "episodes": records,
        "discount": discount,
    }
