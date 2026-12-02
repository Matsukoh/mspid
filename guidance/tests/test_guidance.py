import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from flow.models import MeanFlowPolicy
from nclql.models import AnnealedLangevinDynamics
from guidance import GuidanceConfig, GuidedMSPIDPolicy, GuidedNCLQLPolicy, WallCost


class QuadraticQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.target = nn.Parameter(torch.tensor([1.0, 0.0]))

    def forward(self, obs, action, level):
        value = -(action - self.target).square().sum(-1, keepdim=True)
        return value, value


class ConstantFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.velocity = nn.Parameter(torch.tensor([-1.0, 0.0]))

    def forward(self, noise, obs, r, t):
        return self.velocity.expand_as(noise)


class WallGuidanceTest(unittest.TestCase):
    def cost(self, **kwargs):
        return WallCost([[[0.6, -2.0], [0.6, 2.0]]], config=GuidanceConfig(**kwargs))

    def test_gradient_away_from_wall_and_robot_frame_rotation(self):
        cost = self.cost()
        action = torch.tensor([[1.0, 0.0], [0.0, -1.0]])
        theta = torch.tensor([0.0, torch.pi / 2])
        g = cost.gradient(action, [[0, 0], [0, 0]], theta)
        self.assertGreater(g[0, 0].item(), 0)
        self.assertLess(g[1, 1].item(), 0)
        torch.testing.assert_close(
            cost(action, [[0, 0], [0, 0]], theta)[0],
            cost(action, [[0, 0], [0, 0]], theta)[1],
        )

    def test_refinement_lowers_cost_and_keeps_bounds_under_no_grad(self):
        cost = self.cost(steps=30, step_size=0.3)
        action = torch.tensor([[1.0, 0.0], [0.8, 0.2]])
        pos, theta = torch.zeros(2, 2), torch.zeros(2)
        with torch.no_grad():
            refined = cost.refine(action, pos, theta, -1, 1)
        self.assertTrue((cost(refined, pos, theta) < cost(action, pos, theta)).all())
        self.assertTrue((refined.abs() <= 1).all())
        self.assertFalse(refined.requires_grad)

    def test_wall_ends_can_be_passed_and_crossings_are_detected(self):
        cost = self.cost()
        self.assertLess(cost.swept_clearance([0, 0], [2, 0]), 0)
        self.assertGreater(cost.swept_clearance([0, 3], [2, 3]), 0)
        self.assertLess(cost.swept_clearance([0.6, 0], [0.6, 0]), 0)
        self.assertLess(cost.swept_clearance([0.6, -3], [0.6, 3]), 0)
        a = torch.tensor([[1.0, 0.0]])
        self.assertLess(cost(a, [[0, 3]], [0]).item(), cost(a, [[0, 0]], [0]).item())

    def test_degenerate_and_nonfinite_geometry_rejected(self):
        for walls in ([[[0, 0], [0, 0]]], [[[0, 0], [float("nan"), 1]]], [[0, 1]]):
            with self.assertRaises(ValueError):
                WallCost(walls)
        with self.assertRaises(ValueError):
            GuidanceConfig(temperature=0)

    def test_empty_walls_and_zero_strength_match_original_policies(self):
        obs = torch.zeros(3, 5)
        base = AnnealedLangevinDynamics(
            QuadraticQ(), L=2, T=2, act_dim=2, act_min=[-1, -1], act_max=[1, 1]
        )
        for cost in (WallCost([]), self.cost(strength=0)):
            guided = GuidedNCLQLPolicy(base, cost)
            torch.manual_seed(7)
            expected = base.sample(obs, (3, 2))
            torch.manual_seed(7)
            actual = guided.sample(obs, (3, 2), robot_pos=[[0, 0]], robot_theta=[0])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        flow = MeanFlowPolicy(ConstantFlow(), 2, [1, 1], [-1, -1])
        noise = torch.zeros(3, 2)
        guided = GuidedMSPIDPolicy(flow, self.cost(strength=0))
        torch.testing.assert_close(
            flow.sample(obs, (3, 2), noise=noise),
            guided.sample(
                obs, (3, 2), noise=noise, robot_pos=[[0, 0]], robot_theta=[0]
            ),
        )

    def test_mspid_wall_guidance_reduces_approach_without_parameter_grads(self):
        base = MeanFlowPolicy(ConstantFlow(), 2, [1, 1], [-1, -1])
        cost = self.cost(steps=30, step_size=0.3)
        guided = GuidedMSPIDPolicy(base, cost)
        action = guided.sample(
            torch.zeros(2, 5),
            (2, 2),
            deterministic=True,
            robot_pos=[[0, 0]],
            robot_theta=[0],
        )
        self.assertTrue((action[:, 0] < 0.3).all())
        self.assertTrue(all(p.grad is None for p in base.parameters()))

    def test_evaluator_counts_wall_crossing_before_goal_as_collision(self):
        from guidance.evaluate import evaluate
        from configs.mspid_socialnav_config import TotalConfig
        from rewacs.envs.utils.info import ReachGoal

        class FakeEnv:
            global_time = 0.25
            time_limit = 30

            def __init__(self):
                self.pos = (0, 0)
                self.robot = SimpleNamespace(get_position=lambda: self.pos, theta=0)

            def reset(self, phase):
                self.pos = (0, 0)
                return None, None

            def step(self, action):
                self.pos = (2, 0)
                return None, None, 1.0, True, ReachGoal()

        cfg = TotalConfig(_cli_parse_args=False, _env_file=None)
        base = MeanFlowPolicy(ConstantFlow(), 2, [1, 1], [-1, -1])
        observations = (torch.zeros(1, 5), torch.zeros(1, 4))
        with (
            patch("guidance.evaluate.make_env", return_value=FakeEnv()),
            patch(
                "rewacs.envs.utils.transformations.GetRobotFrameObs",
                return_value=lambda *args: observations,
            ),
        ):
            result = evaluate(cfg, base, self.cost(), episodes=1, seed=17, guided=False)
        self.assertEqual(result["outcomes"], ["collision"])
        self.assertEqual(result["wall_collision_rate"], 1)
        self.assertEqual(result["metrics"]["success_rate"], 0)
        self.assertEqual(
            result["metrics"]["episode_reward"], cfg.reward.collision_penalty
        )

    def test_nclql_guidance_lowers_wall_cost_and_preserves_weights(self):
        base = AnnealedLangevinDynamics(
            QuadraticQ(),
            L=2,
            T=2,
            act_dim=2,
            act_min=[-1, -1],
            act_max=[1, 1],
            q_grad_norm=True,
            w=10,
            sigma_max=0.01,
        )
        cost = self.cost(steps=30, step_size=0.3, strength=5)
        guided = GuidedNCLQLPolicy(base, cost)
        obs = torch.zeros(32, 5)
        weights = {k: v.clone() for k, v in base.state_dict().items()}
        torch.manual_seed(17)
        original = base.sample(obs, (32, 2))
        torch.manual_seed(17)
        action = guided.sample(obs, (32, 2), robot_pos=[[0, 0]], robot_theta=[0])
        self.assertLess(
            cost(action, [[0, 0]], [0]).mean(), cost(original, [[0, 0]], [0]).mean()
        )
        self.assertTrue(torch.isfinite(action).all())
        self.assertTrue((action.abs() <= 1).all())
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        for key, value in base.state_dict().items():
            torch.testing.assert_close(value, weights[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
