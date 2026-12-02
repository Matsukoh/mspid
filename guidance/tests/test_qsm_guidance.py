import unittest
from unittest.mock import patch

import torch
from torch import nn

from diffusion.diffusion_models import DiffusionActor
from guidance import (
    GuidanceConfig,
    GuidedQSMPolicy,
    TrackingConfig,
    TrackingGuidanceCost,
    WallCost,
)


class ZeroNoise(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(2))

    def forward(self, action, time, obs):
        return self.offset.expand_as(action)


class QSMGuidanceTest(unittest.TestCase):
    def actor(self, schedule="linear", random_sample=False, **kwargs):
        return DiffusionActor(
            5,
            2,
            ZeroNoise(),
            n_timesteps=3,
            beta_schedule=schedule,
            random_sample=random_sample,
            **kwargs,
        )

    def test_disabled_guidance_matches_original_output_and_rng_exactly(self):
        obs = (torch.zeros(3, 5), torch.randn(3, 2, 4))
        for schedule in ("linear", "cosine", "vp"):
            actor = self.actor(
                schedule, random_sample=True, act_min=[-0.7, -0.3], act_max=[0.2, 0.8]
            )
            for cost in (
                WallCost([]),
                WallCost([[[0.5, -2], [0.5, 2]]], config=GuidanceConfig(strength=0)),
                WallCost([[[0.5, -2], [0.5, 2]]], config=GuidanceConfig(steps=0)),
                TrackingGuidanceCost(
                    [], tracking=TrackingConfig(strength=0), include_walls=False
                ),
            ):
                guided = GuidedQSMPolicy(actor, cost)
                torch.manual_seed(13)
                expected = actor.sample(obs, (3, 2))
                expected_rng = torch.get_rng_state()
                torch.manual_seed(13)
                actual = guided.sample(obs, (3, 2), robot_pos=[[0, 0]], robot_theta=[0])
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))

    def test_wall_guidance_during_denoising_reduces_approach_cost(self):
        actor = self.actor()
        cost = WallCost([[[0.5, -2], [0.5, 2]]], config=GuidanceConfig(steps=4))
        guided = GuidedQSMPolicy(actor, cost, guide_steps=2)
        obs = (torch.zeros(4, 5), torch.zeros(4, 3, 4))
        original = actor.sample(obs)
        with patch.object(cost, "gradient", wraps=cost.gradient) as gradient:
            action = guided.sample(obs, robot_pos=[[0, 0]], robot_theta=[0])
            self.assertEqual(
                gradient.call_count, actor.n_timesteps * 2 + cost.config.steps
            )
        self.assertLess(
            cost(action, [[0, 0]], [0]).mean(), cost(original, [[0, 0]], [0]).mean()
        )
        self.assertTrue((action[:, 0] < 0).all())

    def test_tracking_improves_without_changing_observations_weights_or_grads(self):
        actor = self.actor(random_sample=True, act_min=[-0.7, -0.3], act_max=[0.2, 0.8])
        cost = TrackingGuidanceCost(
            [],
            config=GuidanceConfig(steps=20, step_size=0.05),
            tracking=TrackingConfig(strength=2),
            include_walls=False,
        )
        guided = GuidedQSMPolicy(actor, cost)
        obs = (torch.zeros(8, 5), torch.randn(8, 3, 4))
        original_humans = obs[1].clone()
        weights = {key: value.clone() for key, value in actor.state_dict().items()}
        context = dict(
            robot_pos=[[0, 0]],
            robot_theta=[0],
            target_pos=[[1.5, 0]],
            target_velocity=[[0, 0]],
        )
        torch.manual_seed(7)
        initial = actor.sample(obs)
        torch.manual_seed(7)
        with torch.no_grad():
            action = guided.sample(obs, (8, 2), **context)
        self.assertLess(cost(action, **context).mean(), cost(initial, **context).mean())
        self.assertTrue(torch.isfinite(action).all())
        self.assertTrue((action >= actor.act_min).all())
        self.assertTrue((action <= actor.act_max).all())
        self.assertFalse(action.requires_grad)
        self.assertTrue(all(parameter.grad is None for parameter in actor.parameters()))
        for key, value in actor.state_dict().items():
            torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
        torch.testing.assert_close(obs[1], original_humans, rtol=0, atol=0)

    def test_zero_denoising_steps_is_final_action_refinement_only(self):
        actor = self.actor(random_sample=True)
        cost = WallCost([[[0.5, -2], [0.5, 2]]])
        obs = (torch.zeros(2, 5), torch.zeros(2, 1, 4))
        torch.manual_seed(11)
        original = actor.sample(obs)
        expected = cost.refine(original, [[0, 0]], [0], actor.act_min, actor.act_max)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(11)
        actual = GuidedQSMPolicy(actor, cost, guide_steps=0).sample(
            obs, robot_pos=[[0, 0]], robot_theta=[0]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))

    def test_combined_guidance_and_direct_clean_prediction_are_supported(self):
        actor = self.actor(predict_epsilon=False, clip_denoised=False)
        cost = TrackingGuidanceCost([[[0.5, -2], [0.5, 2]]])
        obs = (torch.zeros(2, 5), torch.zeros(2, 1, 4))
        action = GuidedQSMPolicy(actor, cost).sample(
            obs,
            robot_pos=[[0, 0]],
            robot_theta=[0],
            target_pos=[[0, 2]],
            target_velocity=[[0, 0.1]],
        )
        self.assertEqual(action.shape, (2, 2))
        self.assertTrue(torch.isfinite(action).all())

    def test_invalid_guide_steps_and_observation_shape_are_rejected(self):
        actor = self.actor()
        cost = WallCost([[[0.5, -2], [0.5, 2]]])
        with self.assertRaises(ValueError):
            GuidedQSMPolicy(actor, cost, guide_steps=-1)
        with self.assertRaisesRegex(ValueError, "shape"):
            GuidedQSMPolicy(actor, cost).sample(
                (torch.zeros(1, 5), torch.zeros(1, 1, 4)),
                shape=(2, 2),
                robot_pos=[[0, 0]],
                robot_theta=[0],
            )


if __name__ == "__main__":
    unittest.main()
