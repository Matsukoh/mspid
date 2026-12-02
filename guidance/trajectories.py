"""Per-episode world-coordinate trajectories and ReWACS-style figures."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .rendering import render_corridor


def capture_frame(env):
    """Capture live agents, including reset and terminal states, without aliasing."""

    def agent_state(agent, agent_id):
        return {
            "id": agent_id,
            **{
                key: float(getattr(agent, key))
                for key in ("px", "py", "vx", "vy", "radius", "gx", "gy", "theta")
            },
            "start": list(map(float, agent.get_start_position())),
        }

    return {
        "time_s": float(env.global_time),
        "robot": agent_state(env.robot, "robot"),
        "humans": [
            agent_state(h, int(h.id) if h.id is not None else index)
            for index, h in enumerate(env.humans)
        ],
    }


def save_episode_trajectory(
    env, frames, walls, directory, episode, outcome, *, guided, seed
):
    """Save JSON, tidy CSV (one agent per frame/row), and a static PNG."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        kind: directory / f"{episode:04d}.{kind}" for kind in ("json", "csv", "png")
    }
    data = {
        "schema_version": 1,
        "coordinate_frame": "world",
        "units": {"position": "m", "velocity": "m/s", "time": "s", "theta": "rad"},
        "episode": episode,
        "outcome": outcome,
        "guided": guided,
        "seed": seed,
        "time_step_s": float(env.time_step),
        "tracking_target_index": getattr(env, "tracking_target_index", None),
        "walls": walls,
        "frames": frames,
    }
    paths["json"].write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    fields = [
        "frame",
        "time_s",
        "agent_type",
        "id",
        "px",
        "py",
        "vx",
        "vy",
        "radius",
        "gx",
        "gy",
        "theta",
        "start_x",
        "start_y",
        "is_target",
    ]
    with paths["csv"].open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for k, frame in enumerate(frames):
            for index, agent in enumerate([frame["robot"], *frame["humans"]]):
                row = {key: value for key, value in agent.items() if key != "start"}
                row.update(
                    frame=k,
                    time_s=frame["time_s"],
                    agent_type="robot" if index == 0 else "human",
                    start_x=agent["start"][0],
                    start_y=agent["start"][1],
                    is_target=index > 0 and index - 1 == data["tracking_target_index"],
                )
                writer.writerow(row)

    def state(agent):
        return SimpleNamespace(**agent, position=(agent["px"], agent["py"]))

    states = [[state(f["robot"]), [state(h) for h in f["humans"]]] for f in frames]
    points = [a.position for s in states for a in [s[0], *s[1]]]
    points += [(a.gx, a.gy) for s in states for a in [s[0], *s[1]]]
    points += [tuple(p) for wall in walls for p in wall]
    bounds = np.asarray(points)
    first = frames[0]["robot"]
    render_env = SimpleNamespace(
        states=states,
        walls=walls,
        humans=states[0][1],
        robot=SimpleNamespace(
            sx=first["px"], sy=first["py"], gx=first["gx"], gy=first["gy"]
        ),
        bounds_min=bounds.min(axis=0),
        bounds_max=bounds.max(axis=0),
        time_step=env.time_step,
        frame_times=[f["time_s"] for f in frames],
        tracking_target_index=data["tracking_target_index"],
        render_figsize=(7, 7),
    )
    render_corridor(render_env, "traj", str(paths["png"]))
    return {kind: str(path) for kind, path in paths.items()}
