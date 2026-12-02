import copy
import unittest
from unittest.mock import patch

import torch
from tensordict import TensorDict

from nclql.models import AnnealedLangevinDynamics
from nclql_fast import CachedAnnealedLangevinDynamics, CachedSocialNCLQLTrainer
from socialnav.aggregators import GATAggregator
from socialnav.models import SocialNoiseConditionedCritic
from socialnav.trainer import SocialNCLQLTrainer


def make_critic():
    return SocialNoiseConditionedCritic(
        16 + 2 + 8,
        1,
        h_dims=[32, 32],
        time_dim=8,
        aggregator=GATAggregator(4, 5, 16, enc_hdims=[16]),
    )


def make_sampler(critic, cls=AnnealedLangevinDynamics, **kwargs):
    return cls(
        critic,
        L=3,
        T=2,
        act_dim=2,
        act_max=[1, 1],
        act_min=[-1, -1],
        w=1,
        step_lr=1e-5,
        q_grad_norm=True,
        **kwargs,
    )


class StaticBuffer:
    def __init__(self, batch):
        self.batch = batch

    def sample(self, size):
        return self.batch.clone()


class FastEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sampler_matches_reference_rng_gradients_and_state_dict(self):
        torch.manual_seed(3)
        critic = make_critic()
        original = make_sampler(critic)
        fast = make_sampler(copy.deepcopy(critic), CachedAnnealedLangevinDynamics)
        fast.load_state_dict(original.state_dict(), strict=True)
        obs = (torch.randn(7, 5), torch.randn(7, 5, 4))
        torch.manual_seed(17)
        expected = original.sample(obs, (7, 2))
        rng = torch.get_rng_state()
        with patch.object(
            fast.model.aggregator, "forward", wraps=fast.model.aggregator.forward
        ) as encode:
            torch.manual_seed(17)
            with torch.no_grad():
                actual = fast.sample(obs, (7, 2))
            self.assertEqual(encode.call_count, 1)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(actual.requires_grad)
        self.assertTrue(all(p.grad is None for p in fast.parameters()))
        self.assertEqual(set(original.state_dict()), set(fast.state_dict()))

    def test_default_schedule_and_cache_refresh_after_parameter_update(self):
        torch.manual_seed(8)
        critic = make_critic()
        settings = dict(
            L=10,
            T=2,
            act_dim=2,
            act_max=[1, 1],
            act_min=[-1, -1],
            w=500,
            q_grad_norm=True,
        )
        original = AnnealedLangevinDynamics(critic, **settings)
        fast = CachedAnnealedLangevinDynamics(copy.deepcopy(critic), **settings)
        obs = (torch.randn(4, 5), torch.randn(4, 5, 4))
        for _ in range(2):
            torch.manual_seed(17)
            expected = original.sample(obs, (4, 2))
            torch.manual_seed(17)
            torch.testing.assert_close(
                fast.sample(obs, (4, 2)), expected, atol=1e-4, rtol=1e-4
            )
            with torch.no_grad():
                for parameter in critic.parameters():
                    parameter.add_(torch.randn_like(parameter) * 0.01)
            fast.model.load_state_dict(critic.state_dict())

    def test_stochastic_encoder_is_rejected(self):
        critic = make_critic()
        critic.aggregator.gat1.dropout.p = 0.1
        with self.assertRaisesRegex(ValueError, "dropout"):
            make_sampler(critic, CachedAnnealedLangevinDynamics)

    def test_compiled_gradient_path_matches_eager(self):
        torch.manual_seed(4)
        fast = make_sampler(make_critic(), CachedAnnealedLangevinDynamics)
        compiled = make_sampler(
            copy.deepcopy(fast.model),
            CachedAnnealedLangevinDynamics,
            compile_step=True,
            compile_backend="aot_eager",
        )
        obs = (torch.randn(2, 5), torch.randn(2, 3, 4))
        torch.manual_seed(17)
        expected = fast.sample(obs, (2, 2))
        torch.manual_seed(17)
        torch.testing.assert_close(compiled.sample(obs, (2, 2)), expected)

    def test_update_matches_both_losses_gradients_adam_and_polyak(self):
        for count in (1, 3):
            with self.subTest(td_sample_size=count):
                torch.manual_seed(5)
                critic = make_critic()
                other = copy.deepcopy(critic)
                batch = TensorDict(
                    {
                        "robot_obs": torch.randn(4, 5),
                        "next_robot_obs": torch.randn(4, 5),
                        "humans_obs": torch.randn(4, 3, 4),
                        "next_humans_obs": torch.randn(4, 3, 4),
                        "action": torch.rand(4, 2),
                        "reward": torch.randn(4, 1),
                        "done": torch.tensor([[0], [1], [0], [1]]),
                    },
                    batch_size=[4],
                )
                trainers = []
                for model, sampler_cls, trainer_cls in (
                    (critic, AnnealedLangevinDynamics, SocialNCLQLTrainer),
                    (other, CachedAnnealedLangevinDynamics, CachedSocialNCLQLTrainer),
                ):
                    trainers.append(
                        trainer_cls(
                            make_sampler(model, sampler_cls),
                            model,
                            StaticBuffer(batch),
                            torch.optim.Adam(model.parameters(), lr=1e-3),
                            batch_size=4,
                            td_sample_size=count,
                        )
                    )
                torch.manual_seed(17)
                expected = trainers[0].update()
                torch.manual_seed(17)
                actual = trainers[1].update()
                torch.testing.assert_close(
                    torch.stack(actual), torch.stack(expected), atol=2e-5, rtol=2e-5
                )
                for a, b in zip(critic.parameters(), other.parameters()):
                    if a.grad is not None:
                        torch.testing.assert_close(a.grad, b.grad, atol=2e-5, rtol=2e-4)
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
                for trainer in trainers:
                    trainer.update_target()
                for a, b in zip(
                    trainers[0].target_critic.parameters(),
                    trainers[1].target_critic.parameters(),
                ):
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()
