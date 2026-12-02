"""Differentiable costs for finite, static wall segments in world coordinates."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GuidanceConfig:
    strength: float = 1.0
    step_size: float = 0.1
    steps: int = 10
    horizon: float = 1.0
    rollout_steps: int = 8
    margin: float = 0.2
    temperature: float = 0.1
    max_grad_norm: float = 10.0

    def __post_init__(self):
        for name in (
            "strength",
            "step_size",
            "horizon",
            "margin",
            "temperature",
            "max_grad_norm",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if min(self.horizon, self.temperature, self.max_grad_norm) <= 0:
            raise ValueError("horizon, temperature and max_grad_norm must be positive")
        if self.steps < 0 or self.rollout_steps < 1:
            raise ValueError("steps must be nonnegative and rollout_steps positive")


def point_segment_distance(points, start, end):
    """Broadcastable distance, also defined for zero-length motion segments."""
    delta = end - start
    fraction = ((points - start) * delta).sum(-1) / delta.square().sum(-1).clamp_min(
        1e-12
    )
    closest = start + fraction.clamp(0, 1).unsqueeze(-1) * delta
    return torch.linalg.vector_norm(points - closest, dim=-1)


class WallCost(nn.Module):
    """Zero-thickness wall segments; inflate by robot radius and safety margin.

    Input actions are physical planar velocities in the robot frame. Each batch
    entry has its own world position and yaw. Wall geometry is shared by batches.
    """

    def __init__(self, walls, robot_radius=0.3, config=None):
        super().__init__()
        self.config = config or GuidanceConfig()
        if not math.isfinite(robot_radius) or robot_radius < 0:
            raise ValueError("robot_radius must be finite and nonnegative")
        self.robot_radius = robot_radius
        walls = torch.as_tensor(walls, dtype=torch.float32)
        if walls.numel() == 0:
            walls = walls.reshape(0, 2, 2)
        if walls.ndim != 3 or walls.shape[1:] != (2, 2):
            raise ValueError("walls must have shape [N, 2, 2]")
        if not torch.isfinite(walls).all():
            raise ValueError("walls must be finite")
        if ((walls[:, 1] - walls[:, 0]).norm(dim=-1) <= 1e-6).any():
            raise ValueError("wall endpoints must be distinct")
        self.register_buffer("walls", walls)

    @property
    def active(self):
        return (
            bool(self.walls.shape[0])
            and self.config.strength > 0
            and self.config.steps > 0
        )

    def world_velocity(self, actions, theta):
        theta = torch.as_tensor(
            theta, device=actions.device, dtype=actions.dtype
        ).reshape(-1)
        c, s = theta.cos(), theta.sin()
        return torch.stack(
            (
                c * actions[:, 0] - s * actions[:, 1],
                s * actions[:, 0] + c * actions[:, 1],
            ),
            -1,
        )

    def forward(self, actions, robot_pos, robot_theta):
        if actions.ndim != 2 or actions.shape[-1] != 2:
            raise ValueError("actions must have shape [B, 2]")
        if not self.walls.shape[0]:
            return actions.sum(-1) * 0
        pos = torch.as_tensor(
            robot_pos, device=actions.device, dtype=actions.dtype
        ).reshape(-1, 2)
        velocity = self.world_velocity(actions, robot_theta)
        cfg = self.config
        times = torch.linspace(
            cfg.horizon / cfg.rollout_steps,
            cfg.horizon,
            cfg.rollout_steps,
            device=actions.device,
            dtype=actions.dtype,
        )
        points = (
            pos[:, None, None, :]
            + times[None, :, None, None] * velocity[:, None, None, :]
        )
        walls = self.walls.to(actions)
        start, end = walls[:, 0], walls[:, 1]
        delta = end - start
        tangent = delta / delta.norm(dim=-1, keepdim=True)
        normal = torch.stack((-tangent[:, 1], tangent[:, 0]), -1)
        initial_side = ((pos[:, None, :] - start) * normal).sum(-1)
        side = torch.where(initial_side >= 0, 1.0, -1.0)
        # Signed distance inside the finite segment prevents a step from jumping
        # through a wall. Outside its endpoints radial distance permits bypasses.
        projection = ((points - start) * delta).sum(-1) / delta.square().sum(-1)
        signed = ((points - start) * normal).sum(-1) * side[:, None, :]
        radial = point_segment_distance(points, start, end)
        clearance = torch.where((projection >= 0) & (projection <= 1), signed, radial)
        penetration = self.robot_radius + cfg.margin - clearance
        return (
            (cfg.temperature * F.softplus(penetration / cfg.temperature))
            .mean(1)
            .sum(-1)
        )

    def gradient(self, actions, robot_pos, robot_theta, **context):
        # Explicitly reenable autograd for callers evaluating policies in no_grad.
        with torch.enable_grad():
            x = actions.detach().requires_grad_(True)
            gradient = torch.autograd.grad(
                self(x, robot_pos, robot_theta, **context).sum(), x
            )[0]
        norm = gradient.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return gradient * (self.config.max_grad_norm / norm).clamp(max=1)

    @torch.no_grad()
    def refine(self, actions, robot_pos, robot_theta, act_min, act_max, **context):
        if not self.active:
            return actions.detach()
        x = actions.detach()
        for _ in range(self.config.steps):
            gradient = self.gradient(x, robot_pos, robot_theta, **context)
            x = (x - self.config.step_size * self.config.strength * gradient).clamp(
                act_min, act_max
            )
        return x.detach()

    def swept_clearance(self, start, end):
        """Exact swept disk clearance for one world-space motion (no margin).

        Endpoint distances plus segment intersection detect tunnelling, including
        a complete crossing whose final point is far away from the wall.
        """
        if not self.walls.shape[0]:
            return float("inf")
        a = torch.as_tensor(start, dtype=self.walls.dtype, device=self.walls.device)
        b = torch.as_tensor(end, dtype=self.walls.dtype, device=self.walls.device)
        c, d = self.walls[:, 0], self.walls[:, 1]
        distances = torch.stack(
            (
                point_segment_distance(a, c, d),
                point_segment_distance(b, c, d),
                point_segment_distance(c, a, b),
                point_segment_distance(d, a, b),
            )
        )

        def cross(x, y):
            return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

        # Strict crossings; collinear overlaps already have zero endpoint distance.
        intersects = (cross(b - a, c - a) * cross(b - a, d - a) < 0) & (
            cross(d - c, a - c) * cross(d - c, b - c) < 0
        )
        distance = torch.where(intersects, 0.0, distances.min(0).values).min()
        return float(distance) - self.robot_radius
