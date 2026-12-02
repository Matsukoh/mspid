"""Evaluate saved SocialNav policies with wall/target guidance: python -m guidance.evaluate."""

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from socialnav.checkpoints import (
    METRICS,
    build_evaluation_policy,
    load_evaluation_config,
    resolve_checkpoint,
)
from .geometry import GuidanceConfig, WallCost
from .policies import GuidedMSPIDPolicy, GuidedNCLQLPolicy
from .qsm_policy import GuidedQSMPolicy
from .tracking import TrackingConfig, TrackingGuidanceCost
from .tracking_metrics import measure_tracking, tracking_report
from .trajectories import capture_frame, save_episode_trajectory


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(
    cfg,
    walls=None,
    pedestrian_scenario="original",
    tracking_target_id=None,
    target_spawn_distance=None,
    target_goal_extension=1.5,
):
    from rewacs.envs import CrowdSim
    from rewacs.envs.policy.policy_factory import policy_factory
    from rewacs.envs.utils.robot import Robot

    if pedestrian_scenario == "circle-crossing-tracking":
        from .circle_tracking_env import CircleCrossingTrackingSim

        env = CircleCrossingTrackingSim(
            walls,
            tracking_target_id if tracking_target_id is not None else 0,
            target_spawn_distance,
            target_goal_extension,
        )
    elif pedestrian_scenario in ("oncoming", "following"):
        from .rewacs_env import CorridorCrowdSim

        env = CorridorCrowdSim(
            walls,
            follow_target_id=(
                tracking_target_id if tracking_target_id is not None else 0
            )
            if pedestrian_scenario == "following"
            else None,
        )
    else:
        env = CrowdSim()
    env.configure(cfg)
    robot = Robot(cfg, "robot")
    robot.time_step = env.time_step
    robot.set_policy(policy_factory[cfg.robot.policy]())
    robot.policy.safety_space = 0 if robot.visible else 0.15
    env.set_robot(robot)
    return env


def evaluate(
    cfg,
    policy,
    cost,
    *,
    episodes,
    seed,
    guided,
    pedestrian_scenario="original",
    render=False,
    render_type="video",
    render_dir=None,
    render_episodes=None,
    save_trajectories=False,
    trajectory_dir=None,
    tracking_target_id=None,
    target_spawn_distance=None,
    target_goal_extension=1.5,
    tracking_distance_tolerance=0.2,
    tracking_safe_clearance=None,
):
    from rewacs.envs.utils.action import ActionXY
    from rewacs.envs.utils.info import Collision, ReachGoal, Timeout
    from rewacs.envs.utils.transformations import GetRobotFrameObs

    if render:
        import matplotlib

        matplotlib.use("Agg")
    seed_all(seed)
    env = make_env(
        cfg,
        walls=cost.walls.detach().cpu().tolist(),
        pedestrian_scenario=pedestrian_scenario,
        tracking_target_id=tracking_target_id,
        target_spawn_distance=target_spawn_distance,
        target_goal_extension=target_goal_extension,
    )
    transform = GetRobotFrameObs(**cfg.transfunc.model_dump())
    parameter = next(policy.parameters(), None)
    device = parameter.device if parameter is not None else cost.walls.device
    traces, outcomes, returns, cdrs, mean_returns, success_times, clearances = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    wall_collisions = 0
    human_traces, human_clearances, wall_limited_steps = [], [], []
    render_files = []
    trajectory_files = []
    target_distances, target_distance_errors = [], []
    initial_conditions = []
    target_goal_passages = []
    tracking_episodes, tracking_traces = [], []
    safe_clearance = (
        cfg.reward.discomfort_dist
        if tracking_safe_clearance is None
        else tracking_safe_clearance
    )
    for episode in range(episodes):
        robot_state, humans = env.reset("test")
        initial_conditions.append(getattr(env, "scene_initial_conditions", None))
        target = None
        if tracking_target_id is not None:
            if tracking_target_id < 0 or tracking_target_id >= len(env.humans):
                raise ValueError(
                    f"target-id {tracking_target_id} is outside the pedestrian roster (count={len(env.humans)})"
                )
            target = env.humans[tracking_target_id]
            if cost.tracking.follow_distance <= env.robot.radius + target.radius:
                raise ValueError(
                    "follow-distance must exceed the sum of robot and target radii"
                )
            env.tracking_target_index = tracking_target_id
        tracking_times, target_radii, tracking_valid = [], [], []
        if target is not None:
            tracking_times.append(float(env.global_time))
            target_radii.append(float(target.radius))
        if (
            cost.swept_clearance(env.robot.get_position(), env.robot.get_position())
            <= 0
        ):
            raise ValueError("A wall overlaps the initial robot disk; change the scene")
        trace = [env.robot.get_position()]
        human_trace = [[h.get_position() for h in getattr(env, "humans", [])]]
        save_this_trajectory = save_trajectories or (
            render
            and render_type == "traj"
            and (render_episodes is None or episode < render_episodes)
        )
        frames = [capture_frame(env)] if save_this_trajectory else []
        rewards = []
        min_clearance = float("inf")
        done = False
        while not done:
            if humans:
                robot_obs, human_obs = transform(robot_state, humans)
            else:
                # ReWACS transformation expects a nonempty list. Transform the
                # robot using a temporary state, then remove it from the model input.
                from rewacs.envs.utils.state import ObservableState

                robot_obs, human_obs = transform(
                    robot_state, [ObservableState(0, 0, 0, 0, 0)]
                )
                human_obs = human_obs[:0]
            obs = (robot_obs.unsqueeze(0).to(device), human_obs.unsqueeze(0).to(device))
            context = {
                "robot_pos": [env.robot.get_position()],
                "robot_theta": [env.robot.theta],
            }
            if target is not None:
                context.update(
                    target_pos=[target.get_position()],
                    target_velocity=[target.get_velocity()],
                )
            if guided:
                action = policy.sample(obs, (1, 2), **context)
            else:
                action = policy.sample(obs, (1, 2))
            xy = action.detach().cpu()[0].tolist()
            before = env.robot.get_position()
            target_spawn_before = (
                target.get_start_position() if target is not None else None
            )
            robot_state, humans, reward, done, info = env.step(ActionXY(*xy))
            if save_this_trajectory:
                frames.append(capture_frame(env))
            after = env.robot.get_position()
            clearance = cost.swept_clearance(before, after)
            min_clearance = min(min_clearance, clearance)
            if clearance <= 0:
                wall_collisions += 1
                reward, done, info = cfg.reward.collision_penalty, True, Collision()
            trace.append(after)
            if target is not None:
                tracking_times.append(float(env.global_time))
                target_radii.append(float(target.radius))
                tracking_valid.append(
                    target.get_start_position() == target_spawn_before
                )
            human_trace.append([h.get_position() for h in getattr(env, "humans", [])])
            rewards.append(float(reward))
        if isinstance(info, ReachGoal):
            outcomes.append("success")
            success_times.append(env.global_time)
        elif isinstance(info, Collision):
            outcomes.append("collision")
        elif isinstance(info, Timeout):
            outcomes.append("timeout")
        else:
            raise RuntimeError(f"Unexpected terminal info: {info}")
        human_traces.append(human_trace)
        target_goal_passages.append(getattr(env, "target_passed_robot_goal", None))
        if target is not None:
            measured, distance_trace = measure_tracking(
                tracking_times,
                trace,
                [frame[tracking_target_id] for frame in human_trace],
                robot_radius=env.robot.radius,
                target_radius=target_radii,
                desired_distance=cost.tracking.follow_distance,
                tolerance=tracking_distance_tolerance,
                safe_clearance=safe_clearance,
                valid_intervals=tracking_valid,
            )
            measured.update(episode=episode, outcome=outcomes[-1])
            tracking_episodes.append(measured)
            tracking_traces.append(distance_trace)
            target_distances.append(measured["mean_center_distance_m"])
            target_distance_errors.append(measured["distance_rmse_m"])
        clearance = getattr(env, "min_human_wall_clearance", float("inf"))
        human_clearances.append(clearance if np.isfinite(clearance) else None)
        wall_limited_steps.append(
            getattr(getattr(env, "centralized_planner", None), "wall_limited_steps", 0)
        )
        if save_this_trajectory:
            files = save_episode_trajectory(
                env,
                frames,
                cost.walls.detach().cpu().tolist(),
                trajectory_dir
                or Path(render_dir or "evaluations/wall_guidance/renders").parent
                / "trajectories",
                episode,
                outcomes[-1],
                guided=guided,
                seed=seed,
            )
            trajectory_files.append(files)
        if render and (render_episodes is None or episode < render_episodes):
            directory = Path(render_dir or "evaluations/wall_guidance/renders")
            directory.mkdir(parents=True, exist_ok=True)
            filename = (
                directory
                / f"{episode:04d}.{'mp4' if render_type == 'video' else 'png'}"
            )
            print(f"Saving {render_type}: {filename}", flush=True)
            if render_type == "traj":
                from shutil import copyfile

                copyfile(files["png"], filename)
            else:
                env.render(render_type, str(filename))
            render_files.append(str(filename))
        returns.append(sum(rewards))
        g, step_returns = 0.0, []
        for reward in reversed(rewards):
            g = reward + 0.99 * g
            step_returns.append(g)
        cdrs.append(g)
        mean_returns.append(float(np.mean(step_returns)))
        traces.append(trace)
        print(
            f"{'guided' if guided else 'baseline'} episode {episode + 1}/{episodes}: {outcomes[-1]}",
            flush=True,
        )
        clearances.append(min_clearance if np.isfinite(min_clearance) else None)
    values = [
        np.mean(returns),
        np.mean(cdrs),
        np.mean(mean_returns),
        outcomes.count("success") / episodes,
        outcomes.count("collision") / episodes,
        outcomes.count("timeout") / episodes,
        np.mean(success_times) if success_times else env.time_limit,
    ]
    return {
        "metrics": dict(zip(METRICS, map(float, values))),
        "wall_collision_rate": wall_collisions / episodes,
        "min_wall_clearances": clearances,
        "outcomes": outcomes,
        "trajectories": traces,
        "human_trajectories": human_traces,
        "min_human_wall_clearances": human_clearances,
        "human_wall_limited_steps": wall_limited_steps,
        "render_files": render_files,
        "trajectory_files": trajectory_files,
        "tracking_target_id": tracking_target_id,
        "mean_target_distances": target_distances,
        "target_distance_rmse": target_distance_errors,
        "initial_conditions": initial_conditions,
        "target_passed_robot_goal": target_goal_passages,
        "tracking_metrics": tracking_report(
            tracking_episodes,
            cost.tracking.follow_distance,
            tracking_distance_tolerance,
            safe_clearance,
        )
        if target is not None
        else None,
        "tracking_distance_traces": tracking_traces,
    }


def save_plot(result, walls, radius, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))
    for wall in walls:
        a, b = wall
        ax.plot([a[0], b[0]], [a[1], b[1]], color="black", linewidth=4)
    for trace, outcome in zip(result["trajectories"], result["outcomes"]):
        points = np.asarray(trace)
        color = {
            "success": "tab:green",
            "collision": "tab:red",
            "timeout": "tab:orange",
        }[outcome]
        ax.plot(points[:, 0], points[:, 1], color=color, alpha=0.5)
        ax.add_patch(plt.Circle(points[-1], radius, fill=False, color=color, alpha=0.5))
    ax.set(xlabel="world x [m]", ylabel="world y [m]", title=path.stem)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("nclql", "mspid", "qsm"), required=True)
    parser.add_argument(
        "--run-path",
        "--eval.run-path",
        required=True,
        help="Checkpoint file or saved run directory",
    )
    parser.add_argument("--checkpoint", "--eval.checkpoint", default="model_best.pth")
    parser.add_argument(
        "--config-path",
        "--eval.config-path",
        help="Original training config JSON/YAML, if absent from checkpoint",
    )
    parser.add_argument(
        "--walls", help="Optional wall JSON; omit for a wall-free ReWACS environment"
    )
    parser.add_argument("--episodes", "--eval.episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--device", "--eval.device", choices=("cpu", "cuda", "mps"), default="cpu"
    )
    parser.add_argument(
        "--output-dir", "--eval.output-dir", default="evaluations/wall_guidance"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also evaluate unguided policy on the same cases",
    )
    parser.add_argument(
        "--pedestrian-scenario",
        choices=("oncoming", "following", "original", "circle-crossing-tracking"),
        default=None,
        help="Circle crossing with a nearby target, oncoming/following scenes, or legacy placement",
    )
    parser.add_argument(
        "--human-num",
        "--sim.human-num",
        type=int,
        help="Override saved sim.human_num (zero is allowed)",
    )
    parser.add_argument(
        "--render",
        "--eval.render",
        action="store_true",
        help="Save episode videos or trajectories",
    )
    parser.add_argument(
        "--save-trajectories",
        "--eval.save-robot-trajs",
        action="store_true",
        help="Save JSON, CSV and ReWACS-style PNG for every episode, independently of video limits",
    )
    parser.add_argument(
        "--render-type",
        "--eval.render-type",
        choices=("video", "traj"),
        default="video",
    )
    parser.add_argument(
        "--render-episodes", type=int, help="Save only the first N episodes per policy"
    )
    parser.add_argument(
        "--guidance-mode", choices=("wall", "tracking", "wall-tracking"), default="wall"
    )
    parser.add_argument(
        "--target-id",
        type=int,
        default=0,
        help="Stable pedestrian roster index (zero-based)",
    )
    parser.add_argument(
        "--target-spawn-distance",
        type=float,
        help="Minimum target-to-robot spawn distance [m] for circle-crossing-tracking; default: closest safe position",
    )
    parser.add_argument(
        "--target-goal-extension",
        type=float,
        help="Circle-crossing target destination beyond the robot goal [m]; default max(1.5, follow-distance + 0.5)",
    )
    parser.add_argument(
        "--qsm-guide-steps",
        type=int,
        default=1,
        help="Clean-action guidance steps per QSM reverse-diffusion step; 0: final refinement only",
    )
    parser.add_argument("--tracking-strength", type=float, default=5.0)
    parser.add_argument(
        "--follow-distance",
        type=float,
        default=1.0,
        help="Desired center-to-center distance [m]",
    )
    parser.add_argument("--tracking-horizon", type=float, default=1.0)
    parser.add_argument(
        "--tracking-distance-tolerance",
        type=float,
        default=0.2,
        help="Allowed deviation from follow-distance [m]",
    )
    parser.add_argument(
        "--tracking-safe-clearance",
        type=float,
        help="Minimum safe surface clearance [m]; default: reward.discomfort_dist",
    )
    defaults = GuidanceConfig()
    for name in (
        "strength",
        "step_size",
        "horizon",
        "margin",
        "temperature",
        "max_grad_norm",
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"), type=float, default=getattr(defaults, name)
        )
    for name in ("steps", "rollout_steps"):
        parser.add_argument(
            "--" + name.replace("_", "-"), type=int, default=getattr(defaults, name)
        )
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.human_num is not None and args.human_num < 0:
        parser.error("--human-num must be nonnegative")
    if args.render_episodes is not None and args.render_episodes <= 0:
        parser.error("--render-episodes must be positive")
    for name in ("tracking_distance_tolerance", "tracking_safe_clearance"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.qsm_guide_steps < 0:
        parser.error("--qsm-guide-steps must be nonnegative")
    guidance_cfg = GuidanceConfig(
        **{name: getattr(args, name) for name in asdict(defaults)}
    )
    tracking_enabled = args.guidance_mode != "wall"
    tracking_cfg = (
        TrackingConfig(
            args.tracking_strength, args.follow_distance, args.tracking_horizon
        )
        if tracking_enabled
        else None
    )
    if args.target_spawn_distance is not None and (
        not np.isfinite(args.target_spawn_distance) or args.target_spawn_distance <= 0
    ):
        parser.error("--target-spawn-distance must be finite and positive")
    if args.target_goal_extension is None:
        args.target_goal_extension = max(1.5, args.follow_distance + 0.5)
    if not np.isfinite(args.target_goal_extension) or args.target_goal_extension <= 0:
        parser.error("--target-goal-extension must be finite and positive")
    if args.target_id < 0:
        parser.error("--target-id must be nonnegative")
    walls = json.loads(Path(args.walls).read_text())["walls"] if args.walls else []
    if args.pedestrian_scenario is None:
        args.pedestrian_scenario = (
            "following" if tracking_enabled else ("oncoming" if walls else "original")
        )
    config_type = importlib.import_module(
        f"configs.{args.algorithm}_socialnav_config"
    ).TotalConfig
    cli = config_type(
        _cli_parse_args=False,
        _env_file=None,
        eval={"config_path": args.config_path, "device": args.device},
    )
    checkpoint_path = resolve_checkpoint(args.run_path, args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = load_evaluation_config(cli, config_type, checkpoint, checkpoint_path)
    if args.human_num is not None:
        cfg.sim.human_num = args.human_num
    if args.pedestrian_scenario in ("oncoming", "following"):
        cfg.sim.centralized_planning = True
        cfg.sim.test_scenario = "corridor"
    elif args.pedestrian_scenario == "circle-crossing-tracking":
        cfg.sim.test_scenario = "circle_crossing"
    cfg.eval.episodes = args.episodes
    cfg.eval.output_dir = args.output_dir
    cfg.eval.render = args.render
    cfg.eval.render_type = args.render_type
    if cfg.env.act_dim != 2:
        raise ValueError("Only planar ActionXY checkpoints are supported")
    seed_all(args.seed)
    policy = build_evaluation_policy(cfg, checkpoint, torch.device(args.device))
    if tracking_enabled:
        if args.target_id >= cfg.sim.human_num:
            parser.error(
                "--target-id must be smaller than --human-num (or saved human count)"
            )
        cost = TrackingGuidanceCost(
            walls,
            cfg.robot.radius,
            guidance_cfg,
            tracking_cfg,
            include_walls=args.guidance_mode == "wall-tracking",
        ).to(args.device)
    else:
        cost = WallCost(walls, cfg.robot.radius, guidance_cfg).to(args.device)
    if args.algorithm == "qsm":
        guided_policy = GuidedQSMPolicy(
            policy, cost, guide_steps=args.qsm_guide_steps
        ).eval()
    else:
        adapter = GuidedNCLQLPolicy if args.algorithm == "nclql" else GuidedMSPIDPolicy
        guided_policy = adapter(policy, cost).eval()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = {
        "checkpoint": str(checkpoint_path),
        "algorithm": cfg.train.training_alg,
        "guidance": asdict(guidance_cfg),
        "guidance_mode": args.guidance_mode,
        "qsm_guide_steps": args.qsm_guide_steps if args.algorithm == "qsm" else None,
        "tracking": asdict(tracking_cfg) if tracking_cfg else None,
        "tracking_evaluation": {
            "distance_tolerance_m": args.tracking_distance_tolerance,
            "safe_surface_clearance_m": cfg.reward.discomfort_dist
            if args.tracking_safe_clearance is None
            else args.tracking_safe_clearance,
        },
        "target_id": args.target_id if tracking_enabled else None,
        "target_spawn_distance": args.target_spawn_distance,
        "target_goal_extension": args.target_goal_extension,
        "walls": walls,
        "seed": args.seed,
        "episodes": args.episodes,
        "discount": 0.99,
        "device": args.device,
        "pedestrian_scenario": args.pedestrian_scenario,
        "human_num": cfg.sim.human_num,
        "render": args.render,
        "render_type": args.render_type,
        "save_trajectories": args.save_trajectories,
    }
    print(
        f"Evaluating {cfg.train.training_alg}: scenario={args.pedestrian_scenario}, "
        f"pedestrians={cfg.sim.human_num}, episodes={args.episodes}, device={args.device}",
        flush=True,
    )
    for name in ["baseline", "guided"] if args.compare else ["guided"]:
        result = evaluate(
            cfg,
            guided_policy if name == "guided" else policy,
            cost,
            episodes=args.episodes,
            seed=args.seed,
            guided=name == "guided",
            pedestrian_scenario=args.pedestrian_scenario,
            render=args.render,
            render_type=args.render_type,
            render_dir=output / name / "renders",
            render_episodes=args.render_episodes,
            save_trajectories=args.save_trajectories,
            trajectory_dir=output / name / "trajectories",
            tracking_target_id=args.target_id if tracking_enabled else None,
            target_spawn_distance=args.target_spawn_distance,
            target_goal_extension=args.target_goal_extension,
            tracking_distance_tolerance=args.tracking_distance_tolerance,
            tracking_safe_clearance=args.tracking_safe_clearance,
        )
        results[name] = result
        save_plot(result, walls, cfg.robot.radius, output / f"{name}_trajectories.pdf")
        print(
            name,
            json.dumps(
                {
                    **result["metrics"],
                    "wall_collision_rate": result["wall_collision_rate"],
                },
                indent=2,
            ),
        )
        if result["tracking_metrics"] is not None:
            summary = result["tracking_metrics"]["summary"]
            display = {
                key: summary["episode_mean"][key]
                for key in (
                    "mean_center_distance_m",
                    "distance_mae_m",
                    "distance_rmse_m",
                    "following_position_rmse_m",
                    "safe_tracking_ratio",
                    "unsafe_proximity_ratio",
                    "observed_time_s",
                )
            }
            display["global_min_surface_clearance_m"] = summary["pooled_time"][
                "min_surface_clearance_m"
            ]
            display["target_contact_episode_rate"] = summary[
                "target_contact_episode_rate"
            ]
            print(
                name,
                "tracking (episode means; global minimum explicitly labeled)",
                json.dumps(display, indent=2),
            )
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    if tracking_enabled:
        from .tracking_reports import save_tracking_reports

        save_tracking_reports(results, output)
    (output / "config.json").write_text(cfg.model_dump_json(indent=2))
    print(f"Saved results to {output.resolve()}")


if __name__ == "__main__":
    main()
