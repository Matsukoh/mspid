import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from configs.mspid_socialnav_config import TotalConfig
from guidance import WallCost
from guidance.evaluate import evaluate, make_env
from guidance.tests.test_circle_tracking import StationaryPolicy
from guidance.trajectories import capture_frame, save_episode_trajectory
from rewacs.envs.utils.action import ActionXY


class EpisodeTrajectoryTest(unittest.TestCase):
    def config(self, count=2):
        cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
        cfg.sim.human_num = count
        cfg.env.time_limit = 1.5
        return cfg

    def test_data_roundtrip_includes_initial_terminal_and_live_goal_changes(self):
        env = make_env(self.config(), pedestrian_scenario="circle-crossing-tracking")
        env.reset("test")
        env.tracking_target_index = 0
        frames = [capture_frame(env)]
        initial_goal = frames[0]["humans"][0]["gy"]
        env.humans[0].gy += 1
        env.step(ActionXY(0.5, 0))
        frames.append(capture_frame(env))
        self.assertEqual(frames[0]["humans"][0]["gy"], initial_goal)
        with tempfile.TemporaryDirectory() as directory:
            paths = save_episode_trajectory(
                env, frames, [], directory, 3, "timeout", guided=True, seed=17
            )
            data = json.loads(Path(paths["json"]).read_text())
            self.assertEqual(data["frames"], frames)
            self.assertEqual(data["episode"], 3)
            self.assertEqual(data["frames"][0]["time_s"], 0)
            self.assertEqual(data["frames"][-1]["time_s"], env.global_time)
            self.assertNotEqual(frames[0]["robot"]["py"], frames[-1]["robot"]["py"])
            with Path(paths["csv"]).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(row["is_target"] == "True" for row in rows), 2)
            self.assertTrue(Path(paths["png"]).read_bytes().startswith(b"\x89PNG"))

    def test_every_episode_saved_independently_of_video_limit(self):
        env = make_env(self.config())
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("guidance.evaluate.make_env", return_value=env),
            patch.object(env, "render") as render,
        ):
            result = evaluate(
                self.config(),
                StationaryPolicy(),
                WallCost([]),
                episodes=2,
                seed=17,
                guided=False,
                save_trajectories=True,
                trajectory_dir=Path(directory) / "trajectories",
                render=True,
                render_episodes=1,
                render_dir=Path(directory) / "renders",
            )
            render.assert_called_once()
            self.assertEqual(len(result["trajectory_files"]), 2)
            for episode, paths in enumerate(result["trajectory_files"]):
                data = json.loads(Path(paths["json"]).read_text())
                self.assertEqual(data["episode"], episode)
                np.testing.assert_allclose(
                    [[f["robot"]["px"], f["robot"]["py"]] for f in data["frames"]],
                    result["trajectories"][episode],
                )
                self.assertEqual(data["frames"][0]["time_s"], 0)
                self.assertTrue(all(Path(path).exists() for path in paths.values()))

    def test_traj_render_also_saves_data_with_zero_humans(self):
        with tempfile.TemporaryDirectory() as directory:
            result = evaluate(
                self.config(0),
                StationaryPolicy(),
                WallCost([]),
                episodes=1,
                seed=17,
                guided=False,
                render=True,
                render_type="traj",
                render_dir=Path(directory) / "renders",
            )
            self.assertEqual(len(result["trajectory_files"]), 1)
            self.assertTrue(Path(result["render_files"][0]).exists())
            data = json.loads(Path(result["trajectory_files"][0]["json"]).read_text())
            self.assertEqual(data["frames"][0]["humans"], [])


if __name__ == "__main__":
    unittest.main()
