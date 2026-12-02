"""Same TD/consistency losses, with shared differentiable observation features."""

import torch
import torch.nn.functional as F

from socialnav.trainer import SocialNCLQLTrainer
from .models import critic_heads


class CachedSocialNCLQLTrainer(SocialNCLQLTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.td_sample_size < 1:
            raise ValueError("td_sample_size must be positive")
        self.gamma = self.gamma.to(self.device)
        self.target_critic.requires_grad_(False)

    def update(self):
        batch = self.replay_buffer.sample(self.batch_size).to(self.device)
        # Explicit keys avoid dependence on TensorDict insertion order.
        r_obs, h_obs, next_r_obs, next_h_obs, act, reward, done = (
            batch[key]
            for key in (
                "robot_obs",
                "humans_obs",
                "next_robot_obs",
                "next_humans_obs",
                "action",
                "reward",
                "done",
            )
        )
        batch_size, count = self.batch_size, self.td_sample_size
        level = torch.full(
            (batch_size,), self.ald.L - 1, device=self.device, dtype=torch.long
        )
        with torch.no_grad():
            # Encode BEFORE repeating the independent Monte Carlo action samples.
            next_features = self.critic.aggregator(next_r_obs, next_h_obs)
            repeated = next_features.repeat_interleave(count, dim=0)
            next_actions = self.ald.sample_encoded(
                repeated, (batch_size * count, self.ald.act_dim)
            )
            target_features = self.target_critic.aggregator(
                next_r_obs, next_h_obs
            ).repeat_interleave(count, dim=0)
            target_time = self.target_critic.time_mlp(level).repeat_interleave(
                count, dim=0
            )
            target1, target2 = critic_heads(
                self.target_critic, target_features, next_actions, target_time
            )
            # Preserve min(mean(Q1), mean(Q2)), not mean(min(Q1, Q2)).
            target_min = torch.minimum(
                target1.view(batch_size, count, 1).mean(1),
                target2.view(batch_size, count, 1).mean(1),
            )
            target = reward + self.gamma * target_min * (1 - done)
        features = self.critic.aggregator(r_obs, h_obs)
        q1, q2 = critic_heads(self.critic, features, act, self.critic.time_mlp(level))
        loss_td = F.mse_loss(target, q1) + F.mse_loss(target, q2)
        q_mean = ((q1 + q2) * 0.5).detach()
        # Draw level indices on CPU, matching the existing trainer's RNG stream.
        indices = torch.randint(0, self.ald.L - 1, (batch_size,)).to(self.device)
        noise = torch.randn((batch_size, self.ald.act_dim), device=self.device)
        noisy_action = act + self.ald.sigmas[indices, None] * noise
        qt1, qt2 = critic_heads(
            self.critic, features, noisy_action, self.critic.time_mlp(indices)
        )
        loss_t = F.mse_loss(q_mean, qt1) + F.mse_loss(q_mean, qt2)
        self.critic_optimizer.zero_grad(set_to_none=True)
        (loss_td + loss_t).backward()
        self.critic_optimizer.step()
        return loss_td.detach(), loss_t.detach()
