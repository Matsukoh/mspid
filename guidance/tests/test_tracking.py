import unittest

import numpy as np
import torch
from torch import nn

from configs.mspid_socialnav_config import TotalConfig
from flow.models import MeanFlowPolicy
from nclql.models import AnnealedLangevinDynamics
from guidance import (
    GuidanceConfig,
    WallCost,
    TrackingConfig,
    TrackingGuidanceCost,
    GuidedMSPIDPolicy,
    GuidedNCLQLPolicy,
)
from guidance.corridor import corridor_walls
from guidance.evaluate import make_env
from rewacs.envs.utils.action import ActionXY


class FlatQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(2))

    def forward(self, obs, action, levels):
        q = (action * self.anchor).sum(-1, keepdim=True)
        return q, q


class ZeroFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(2))

    def forward(self, noise, obs, r, t):
        return self.anchor.expand_as(noise)


class TrackingTest(unittest.TestCase):
    def cost(self, **kwargs):
        return TrackingGuidanceCost(
            [],
            config=GuidanceConfig(steps=20, step_size=0.05),
            tracking=TrackingConfig(**kwargs),
            include_walls=False,
        )

    def test_moving_target_and_rotation(self):
        cost = self.cost(strength=1)
        action = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        context = dict(target_pos=[[2, 0]], target_velocity=[[0.2, 0]])
        gradient = cost.gradient(action, [[0, 0]], [0, torch.pi / 2], **context)
        self.assertLess(gradient[0, 0].item(), 0)
        self.assertGreater(gradient[1, 1].item(), 0)
        # At the desired following offset, matching target velocity costs zero.
        ideal = cost(torch.tensor([[0.2, 0.0]]), [[1, 0]], [0], **context)
        torch.testing.assert_close(ideal, torch.zeros(1))

    def test_stationary_target_stand_off_and_repulsion_when_too_close(self):
        cost = self.cost(strength=1)
        zero = torch.zeros(1, 2)
        context = dict(target_pos=[[1, 0]], target_velocity=[[0, 0]])
        torch.testing.assert_close(cost.gradient(zero, [[0, 0]], [0], **context), zero)
        gradient = cost.gradient(zero, [[0.5, 0]], [0], **context)
        self.assertGreater(gradient[0, 0].item(), 0)
        with self.assertRaisesRegex(ValueError, "requires"):
            cost(zero, [[0, 0]], [0])

    def test_combines_costs_with_independent_weights(self):
        walls = [[[0.6, -2], [0.6, 2]]]
        cfg = GuidanceConfig(strength=2)
        tracking = TrackingConfig(strength=3)
        both = TrackingGuidanceCost(walls, config=cfg, tracking=tracking)
        only_target = TrackingGuidanceCost([], config=cfg, tracking=tracking)
        wall = WallCost(walls, config=cfg)
        action = torch.tensor([[0.8, 0.0]])
        context = dict(target_pos=[[2, 0]], target_velocity=[[0.2, 0]])
        torch.testing.assert_close(
            both(action, [[0, 0]], [0], **context),
            2 * wall(action, [[0, 0]], [0])
            + only_target(action, [[0, 0]], [0], **context),
        )

    def test_both_policies_reduce_tracking_cost_without_updating_networks(self):
        obs = (torch.zeros(8, 1, 5), torch.randn(8, 3, 4))
        original_humans = obs[1].clone()
        context = dict(
            robot_pos=[[0, 0]],
            robot_theta=[0],
            target_pos=[[1.5, 0]],
            target_velocity=[[0.1, 0]],
        )
        cost = self.cost(strength=2)
        bases = [
            MeanFlowPolicy(ZeroFlow(), 2, [1, 1], [-1, -1]),
            AnnealedLangevinDynamics(
                FlatQ(), 2, 1, 2, [1, 1], [-1, -1], sigma_max=0.01
            ),
        ]
        for base, adapter in zip(bases, [GuidedMSPIDPolicy, GuidedNCLQLPolicy]):
            weights = {key: value.clone() for key, value in base.state_dict().items()}
            guided = adapter(base, cost)
            torch.manual_seed(19)
            initial = base.sample(obs, (8, 2))
            torch.manual_seed(19)
            action = guided.sample(obs, (8, 2), **context)
            self.assertLess(
                cost(action, **context).mean(), cost(initial, **context).mean()
            )
            self.assertTrue((action.abs() <= 1).all())
            self.assertFalse(action.requires_grad)
            for key, value in base.state_dict().items():
                torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in base.parameters()))
        # Non-targets are still passed to the learned policy, without modification.
        torch.testing.assert_close(obs[1], original_humans, rtol=0, atol=0)

    def test_zero_tracking_is_original_sampler_and_target_validation(self):
        cost = self.cost(strength=0)
        obs = torch.zeros(2, 5)
        base = AnnealedLangevinDynamics(FlatQ(), 2, 1, 2, [1, 1], [-1, -1])
        torch.manual_seed(4)
        expected = base.sample(obs, (2, 2))
        torch.manual_seed(4)
        actual = GuidedNCLQLPolicy(base, cost).sample(
            obs, (2, 2), robot_pos=[[0, 0]], robot_theta=[0]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            TrackingConfig(strength=float("nan"))

    def test_wall_free_following_always_places_selected_target_ahead(self):
        cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
        cfg.sim.human_num = 4
        env = make_env(cfg, pedestrian_scenario="following", tracking_target_id=3)
        for case in (0, 1, 7):
            env.reset("test", test_case=case)
            target = env.humans[3]
            displacement = np.asarray(target.get_position()) - env.robot.get_position()
            forward = np.array([np.cos(env.robot.theta), np.sin(env.robot.theta)])
            self.assertGreater(displacement @ forward, 0)
            self.assertAlmostEqual(target.px, env.robot.px)
            self.assertAlmostEqual(np.linalg.norm(displacement), 1.5)
            self.assertGreater(target.gy, target.py)
            self.assertEqual(env.walls.shape, (0, 2, 2))
            for human in env.humans[:3]:
                self.assertLess(human.gy, human.py)
        start_y = env.humans[3].py
        for _ in range(4):
            env.step(ActionXY(0, 0))
        self.assertGreater(env.humans[3].py, start_y)
        # Spawn/render extents do not create invisible walls in free space.
        env.robot.set_position((env.bounds_max[0] + 1, 0))
        env.step(ActionXY(0, 0))
        self.assertFalse(env.wall_collision)
        self.assertTrue(np.isinf(env.wall_distance.swept_clearance([0, 0], [100, 0])))

    def test_following_rejects_missing_target_even_without_guidance(self):
        cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
        cfg.sim.human_num = 0
        env = make_env(cfg, pedestrian_scenario="following")
        with self.assertRaisesRegex(ValueError, "at least one pedestrian"):
            env.reset("test")

    def test_following_scene_selects_fixed_roster_member(self):
        cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
        cfg.sim.human_num = 4
        env = make_env(cfg, corridor_walls(), "following", tracking_target_id=2)
        env.reset("test", test_case=2)
        positions = [h.get_position() for h in env.humans]
        for i, human in enumerate(env.humans):
            self.assertEqual(human.id, i)
            self.assertTrue(env._clear(human.get_position(), human.radius))
            if i == 2:
                self.assertGreater(human.py, env.robot.py)
                self.assertGreater(human.gy, human.py)
            else:
                self.assertGreater(human.py, 0)
                self.assertLess(human.gy, 0)
        env.reset("test", test_case=2)
        np.testing.assert_array_equal(positions, [h.get_position() for h in env.humans])


if __name__ == "__main__":
    unittest.main()
