import unittest

import numpy as np
import torch
from torch import nn

from configs.nclql_socialnav_config import TotalConfig
from guidance import TrackingConfig, TrackingGuidanceCost
from guidance.evaluate import evaluate, make_env
from rewacs.envs.utils.action import ActionXY


class StationaryPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(2))

    def sample(self, obs, shape, **context):
        return self.anchor.detach().expand(shape)


class CircleTrackingTest(unittest.TestCase):
    def config(self, count=5):
        cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
        cfg.sim.human_num = count
        return cfg

    def test_target_is_near_on_circle_and_routes_through_robot_goal(self):
        cfg = self.config(count=1)
        for requested in (None, 1.2):
            env = make_env(
                cfg,
                pedestrian_scenario="circle-crossing-tracking",
                target_spawn_distance=requested,
            )
            env.reset("test", test_case=0)
            human = env.humans[0]
            distance = np.linalg.norm(
                np.asarray(human.get_position()) - env.robot.get_position()
            )
            self.assertAlmostEqual(
                np.linalg.norm(human.get_position()), cfg.sim.circle_radius
            )
            waypoint = np.asarray(env.robot.get_goal_position())
            np.testing.assert_allclose(human.get_goal_position(), waypoint)
            direction = waypoint - np.asarray(human.get_position())
            direction /= np.linalg.norm(direction)
            np.testing.assert_allclose(
                env.target_final_goal, waypoint + 1.5 * direction
            )
            expected = requested or (
                human.radius + env.robot.radius + env.discomfort_dist + 0.05
            )
            self.assertAlmostEqual(distance, expected)
            self.assertEqual(env.current_scenario, "circle_crossing")
            self.assertEqual(env.walls.shape, (0, 2, 2))

    def test_background_is_exactly_normal_circle_crossing_and_reset_reproduces_scene(
        self,
    ):
        cfg = self.config()
        for target_id in (0, 3):
            normal = make_env(cfg)
            normal.reset("test", test_case=4)
            expected = [h.get_full_state().to_tuple() for h in normal.humans]
            env = make_env(
                cfg,
                pedestrian_scenario="circle-crossing-tracking",
                tracking_target_id=target_id,
            )
            env.reset("test", test_case=4)
            for i, human in enumerate(env.humans):
                if i != target_id:
                    self.assertEqual(human.get_full_state().to_tuple(), expected[i])
            target = env.humans[target_id]
            for other in [env.robot] + [
                h for i, h in enumerate(env.humans) if i != target_id
            ]:
                for point in (target.get_position(), target.get_goal_position()):
                    for other_point in (
                        other.get_position(),
                        other.get_goal_position(),
                    ):
                        if (
                            point == target.get_goal_position()
                            and other is env.robot
                            and other_point == env.robot.get_goal_position()
                        ):
                            continue  # This is the deliberate shared waypoint.
                        self.assertGreaterEqual(
                            np.linalg.norm(np.asarray(point) - other_point),
                            target.radius + other.radius + env.discomfort_dist,
                        )
            initial = env.scene_initial_conditions
            env.reset("test", test_case=4)
            self.assertEqual(env.scene_initial_conditions, initial)

    def test_guided_comparison_uses_identical_initial_positions_and_goals(self):
        cfg = self.config(count=3)
        cfg.env.time_limit = 1.5
        cost = TrackingGuidanceCost([], tracking=TrackingConfig(), include_walls=False)
        kwargs = dict(
            episodes=2,
            seed=17,
            pedestrian_scenario="circle-crossing-tracking",
            tracking_target_id=2,
        )
        base = evaluate(cfg, StationaryPolicy(), cost, guided=False, **kwargs)
        guided = evaluate(cfg, StationaryPolicy(), cost, guided=True, **kwargs)
        self.assertEqual(base["initial_conditions"], guided["initial_conditions"])
        self.assertEqual(len(base["initial_conditions"]), 2)
        self.assertTrue(all(c["target_id"] == 2 for c in base["initial_conditions"]))
        self.assertTrue(
            all(c["target_distance"] < 2 for c in base["initial_conditions"])
        )

    def test_target_continues_past_goal_and_does_not_respawn_in_nonstop_mode(self):
        cfg = self.config(count=1)
        cfg.sim.nonstop_human = True
        env = make_env(
            cfg,
            pedestrian_scenario="circle-crossing-tracking",
            target_goal_extension=2.0,
        )
        env.reset("test")
        target = env.humans[0]
        start = target.get_start_position()
        positions = [target.get_position()]
        for _ in range(100):
            env.step(ActionXY(0, 0))
            positions.append(target.get_position())
        self.assertTrue(env.target_passed_robot_goal)
        np.testing.assert_allclose(target.get_goal_position(), env.target_final_goal)
        self.assertLess(
            np.linalg.norm(np.asarray(target.get_position()) - env.target_final_goal),
            0.1,
        )
        self.assertEqual(target.get_start_position(), start)
        self.assertLessEqual(
            np.linalg.norm(np.diff(np.asarray(positions), axis=0), axis=1).max(),
            cfg.humans.v_pref * env.time_step + 1e-6,
        )
        direction = env.target_final_goal - env.target_waypoint
        direction /= np.linalg.norm(direction)
        self.assertGreater(
            (np.asarray(target.get_position()) - env.target_waypoint) @ direction, 1.8
        )

    def test_route_switch_does_not_mutate_lookahead(self):
        env = make_env(self.config(1), pedestrian_scenario="circle-crossing-tracking")
        env.reset("test")
        target = env.humans[0]
        target.set_position(tuple(env.target_waypoint))
        goal_before = target.get_goal_position()
        env.step(ActionXY(0, 0), update=False)
        self.assertFalse(env.target_passed_robot_goal)
        self.assertEqual(target.get_goal_position(), goal_before)
        env.step(ActionXY(0, 0))
        self.assertTrue(env.target_passed_robot_goal)
        np.testing.assert_allclose(target.get_goal_position(), env.target_final_goal)

    def test_invalid_target_and_impossible_spawn_distance_fail(self):
        with self.assertRaisesRegex(ValueError, "at least one pedestrian"):
            make_env(
                self.config(0), pedestrian_scenario="circle-crossing-tracking"
            ).reset("test")
        with self.assertRaisesRegex(ValueError, "circle diameter"):
            make_env(
                self.config(1),
                pedestrian_scenario="circle-crossing-tracking",
                target_spawn_distance=100,
            ).reset("test")
        with self.assertRaisesRegex(ValueError, "positive"):
            make_env(
                self.config(1),
                pedestrian_scenario="circle-crossing-tracking",
                target_spawn_distance=-1,
            )


if __name__ == "__main__":
    unittest.main()
