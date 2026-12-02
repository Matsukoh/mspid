"""DDPM clean-action guidance for the current SocialNav QSM actor."""

import torch
from torch import nn

from diffusion.diffusion_models import DiffusionActor

from .geometry import WallCost


class GuidedQSMPolicy(nn.Module):
    """Refine predicted x0 during reverse diffusion, then refine the final action.

    Costs are differentiated in clean-action space, without accumulating model
    parameter gradients or differentiating through the denoising network.
    DDPM schedules, posterior coefficients and noise settings come from policy.
    """

    def __init__(self, policy: DiffusionActor, wall_cost: WallCost, guide_steps=1):
        super().__init__()
        if policy.act_dim != 2:
            raise ValueError("Guidance currently supports planar ActionXY only")
        if not isinstance(guide_steps, int) or guide_steps < 0:
            raise ValueError("QSM guide_steps must be a nonnegative integer")
        self.policy, self.wall_cost = policy, wall_cost
        self.act_dim = policy.act_dim
        self.guide_steps = guide_steps

    @torch.no_grad()
    def sample(
        self,
        obs,
        shape=None,
        *,
        robot_pos,
        robot_theta,
        target_pos=None,
        target_velocity=None,
    ):
        p, cost = self.policy, self.wall_cost
        if not cost.active:
            # Preserve the original output and RNG consumption exactly.
            return p.sample(obs, shape=shape)
        context = (
            {}
            if target_pos is None
            else dict(target_pos=target_pos, target_velocity=target_velocity)
        )
        batch_size = obs[0].shape[0]
        shape = (batch_size, self.act_dim) if shape is None else tuple(shape)
        if shape != (batch_size, self.act_dim):
            raise ValueError(
                "shape must match the observation batch and action dimension"
            )
        if self.guide_steps == 0:
            x = p.sample(obs, shape=shape)
        else:
            x = (
                torch.randn(shape, device=p.betas.device)
                if p.random_sample
                else torch.zeros(shape, device=p.betas.device)
            )
            for level in reversed(range(p.n_timesteps)):
                t = torch.full((batch_size,), level, device=x.device, dtype=torch.long)
                x0 = p.predict_start_from_noise(x, t=t, noise=p.model(x, t, obs))
                if p.clip_denoised:
                    x0 = x0.clamp(p.act_min, p.act_max)
                for _ in range(self.guide_steps):
                    gradient = cost.gradient(x0, robot_pos, robot_theta, **context)
                    x0 = (
                        x0 - cost.config.step_size * cost.config.strength * gradient
                    ).clamp(p.act_min, p.act_max)
                mean, _, log_variance = p.q_posterior(x_start=x0, x_t=x, t=t)
                noise = torch.randn_like(x)
                nonzero_mask = (1 - (t == 0).float()).reshape(batch_size, 1)
                x = (
                    mean
                    + nonzero_mask
                    * (0.5 * log_variance).exp()
                    * noise
                    * p.sampling_noise_scale
                    * p.random_sample
                )
        x = x.clamp(p.act_min, p.act_max)
        return cost.refine(x, robot_pos, robot_theta, p.act_min, p.act_max, **context)

    forward = sample
