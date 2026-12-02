import unittest
from pathlib import Path
import tempfile

import numpy as np

from configs.mspid_socialnav_config import TotalConfig
from guidance.corridor import corridor_walls
from guidance.evaluate import make_env
from guidance.rewacs_env import WallORCA
from rewacs.envs.utils.action import ActionXY
from rewacs.envs.utils.info import Collision
from rewacs.envs.utils.state import FullState


class IntegratedCorridorTest(unittest.TestCase):
    def env(self, count=5, width=2):
        cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
        cfg.sim.human_num = count
        return make_env(cfg, corridor_walls(width), "oncoming")

    def test_oncoming_spawn_is_reproducible_nonoverlapping_and_within_walls(self):
        env = self.env()
        env.reset("test", test_case=3)
        positions = np.array([h.get_position() for h in env.humans])
        self.assertEqual(len(env.humans), 5)
        for i, human in enumerate(env.humans):
            self.assertGreater(human.py, 0)
            self.assertLess(human.gy, 0)
            self.assertTrue(env._clear(human.get_position(), human.radius))
            self.assertTrue(env._clear(human.get_goal_position(), human.radius))
            for other in env.humans[:i]:
                self.assertGreater(
                    np.linalg.norm(
                        np.array(human.get_position()) - other.get_position()
                    ),
                    human.radius + other.radius,
                )
        env.reset("test", test_case=3)
        np.testing.assert_array_equal(positions, [h.get_position() for h in env.humans])
        self.assertEqual(len(env.states), 1)

    def test_orca_walks_toward_robot_and_stays_in_corridor(self):
        env = self.env(count=3)
        env.reset("test", test_case=0)
        initial_y = np.array([h.py for h in env.humans])
        for _ in range(20):
            env.step(ActionXY(0, 0))
        self.assertTrue(all(h.py < start for h, start in zip(env.humans, initial_y)))
        self.assertGreaterEqual(env.min_human_wall_clearance, -1e-6)
        self.assertTrue(all(env._clear(h.get_position(), h.radius) for h in env.humans))

    def test_static_obstacle_is_registered_with_orca(self):
        planner = WallORCA([[[-2, 0], [2, 0]]])
        planner.time_step = 0.25
        position = np.array([0.0, 1.0])
        velocity = np.array([0.0, 0.0])
        for _ in range(30):
            state = FullState(*position, *velocity, 0.3, 0, -2, 1, 0)
            action = planner.predict([state])[0]
            velocity = np.array(action)
            position += velocity * planner.time_step
            self.assertGreater(position[1], 0.3)
        self.assertLess(position[1], 1)
        # ORCA's obstacle constraints should act before the numerical guard.
        self.assertEqual(planner.wall_limited_steps, 0)

    def test_wall_collision_is_part_of_environment_step_and_reward_history(self):
        env = self.env(count=0)
        env.reset("test")
        # Robot yaw is pi/2, so body -y moves toward world +x.
        _, _, reward, done, info = env.step(ActionXY(0, -8))
        self.assertTrue(done)
        self.assertIsInstance(info, Collision)
        self.assertTrue(env.wall_collision)
        self.assertEqual(reward, env.collision_penalty)
        self.assertEqual(env.rewards[-1], reward)

    def test_headless_trajectory_export_contains_wall_and_pedestrian_states(self):
        env = self.env(count=2)
        env.reset("test")
        env.step(ActionXY(0, 0))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.png"
            env.render("traj", path)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(path.stat().st_size, 1000)

    def test_zero_pedestrians_and_unplaceable_crowd(self):
        env = self.env(count=0)
        _, obs = env.reset("test")
        self.assertEqual(obs, [])
        env.step(ActionXY(0, 0))
        env = self.env(count=100)
        with self.assertRaisesRegex(ValueError, "Cannot place"):
            env.reset("test")


if __name__ == "__main__":
    unittest.main()
