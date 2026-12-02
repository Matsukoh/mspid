"""Inference-only adapters; trained networks and their checkpoints stay intact."""

import torch
from torch import nn

from flow.models import MeanFlowPolicy
from nclql.models import AnnealedLangevinDynamics

from .geometry import WallCost


def tensor_clamp(x: torch.Tensor, max_tensor: torch.Tensor, min_tensor: torch.Tensor):
    return torch.max(torch.min(x, max_tensor), min_tensor)


class GuidedNCLQLPolicy(nn.Module):
    """Add -strength * grad(wall cost) to each Langevin score update.

    Q-gradient normalization applies only to Q, so it cannot erase the relative
    wall weight. Noise schedule and clipping follow AnnealedLangevinDynamics.
    A final clean-action refinement reduces the effect of the last noise draw.
    """

    def __init__(self, policy: AnnealedLangevinDynamics, wall_cost: WallCost):
        super().__init__()
        if policy.act_dim != 2:
            raise ValueError("Wall guidance currently supports planar ActionXY only")
        self.policy, self.wall_cost = policy, wall_cost
        self.act_dim = policy.act_dim

    @torch.no_grad()
    def sample(
        self,
        obs,
        shape,
        *,
        robot_pos,
        robot_theta,
        device=None,
        dtype=None,
        target_pos=None,
        target_velocity=None,
    ):
        p, cost = self.policy, self.wall_cost
        context = (
            {}
            if target_pos is None
            else dict(target_pos=target_pos, target_velocity=target_velocity)
        )
        if not cost.active:
            return p.sample(obs, shape, device=device, dtype=dtype)
        if len(shape) != 2 or shape[-1] != 2 or shape[0] <= 0:
            raise ValueError("shape must be [B, 2]")
        parameter = next(p.model.parameters(), None)
        device = device or (
            parameter.device if parameter is not None else p.act_min.device
        )
        dtype = dtype or (parameter.dtype if parameter is not None else p.act_min.dtype)
        low, high = (
            p.act_min.to(device=device, dtype=dtype),
            p.act_max.to(device=device, dtype=dtype),
        )
        sigmas = p.sigmas.to(device=device, dtype=dtype)
        x = torch.rand(shape, device=device, dtype=dtype) * (high - low) + low
        for level, sigma in enumerate(sigmas):
            levels = torch.full((shape[0],), level, device=device, dtype=torch.long)
            step = p.step_lr * (sigma / sigmas[-1]).square()
            for _ in range(p.T):
                with torch.enable_grad():
                    q_gradient = p._q_grad(x.detach(), obs, levels).detach()
                if p.q_grad_norm:
                    q_gradient = q_gradient / (
                        q_gradient.norm(dim=-1, keepdim=True) + 1e-8
                    )
                wall_gradient = cost.gradient(x, robot_pos, robot_theta, **context)
                drift = p.w * q_gradient - cost.config.strength * wall_gradient
                x = (x + 0.5 * step * drift + step.sqrt() * torch.randn_like(x)).clamp(
                    low, high
                )

                # x = tensor_clamp(x, p.act_max, p.act_min)
        return cost.refine(x, robot_pos, robot_theta, low, high, **context)
        # return x.detach()

    forward = sample


class GuidedMSPIDPolicy(nn.Module):
    """Generate a MeanFlow action, then descend the clean-action wall cost.

    MSPID is a one-step distilled policy, so guidance uses explicit clean-action
    refinement rather than assuming DDPM posterior variance or noise levels.
    """

    def __init__(self, policy: MeanFlowPolicy, wall_cost: WallCost):
        super().__init__()
        if policy.act_dim != 2:
            raise ValueError("Wall guidance currently supports planar ActionXY only")
        self.policy, self.wall_cost = policy, wall_cost
        self.act_dim = policy.act_dim

    @torch.no_grad()
    def sample(
        self,
        obs,
        shape,
        *,
        robot_pos,
        robot_theta,
        noise=None,
        deterministic=False,
        target_pos=None,
        target_velocity=None,
    ):
        action = self.policy.sample(
            obs, shape, noise=noise, deterministic=deterministic
        )
        context = (
            {}
            if target_pos is None
            else dict(target_pos=target_pos, target_velocity=target_velocity)
        )
        return self.wall_cost.refine(
            action,
            robot_pos,
            robot_theta,
            self.policy.act_min,
            self.policy.act_max,
            **context,
        )

    forward = sample
