"""Selected-pedestrian tracking, optionally combined with static wall costs."""

from dataclasses import dataclass, replace
import math

import torch

from .geometry import GuidanceConfig, WallCost


@dataclass(frozen=True)
class TrackingConfig:
    strength: float = 5.0
    follow_distance: float = 1.0
    horizon: float = 1.0

    def __post_init__(self):
        for name in ("strength", "follow_distance", "horizon"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"tracking {name} must be finite and nonnegative")
        if self.horizon <= 0:
            raise ValueError("tracking horizon must be positive")


class TrackingGuidanceCost(WallCost):
    """Tracking cost sees only the selected target; other humans stay in policy obs.

    World-space target position/velocity are supplied at each sample call. The
    goal is behind the target's predicted position, offset along its velocity.
    At rest, the robot-to-target bearing defines the stand-off direction.
    Weighted wall and tracking costs are summed before action differentiation.
    """

    def __init__(
        self, walls, robot_radius=0.3, config=None, tracking=None, include_walls=True
    ):
        config = config or GuidanceConfig()
        self.wall_strength = config.strength if include_walls else 0.0
        super().__init__(walls, robot_radius, replace(config, strength=1.0))
        self.tracking = tracking or TrackingConfig()

    @property
    def active(self):
        return self.config.steps > 0 and (
            self.tracking.strength > 0
            or (self.wall_strength > 0 and bool(self.walls.shape[0]))
        )

    def forward(
        self, actions, robot_pos, robot_theta, *, target_pos=None, target_velocity=None
    ):
        wall = super().forward(actions, robot_pos, robot_theta) * self.wall_strength
        if self.tracking.strength == 0:
            return wall
        if target_pos is None or target_velocity is None:
            raise ValueError(
                "Tracking requires target_pos and target_velocity at each sampling call"
            )

        def batch(value, name):
            tensor = torch.as_tensor(
                value, device=actions.device, dtype=actions.dtype
            ).detach()
            if (
                tensor.ndim != 2
                or tensor.shape[1] != 2
                or tensor.shape[0] not in (1, actions.shape[0])
            ):
                raise ValueError(f"{name} must have shape [1, 2] or [B, 2]")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} must be finite")
            return tensor

        position = batch(robot_pos, "robot_pos")
        target = batch(target_pos, "target_pos")
        velocity = batch(target_velocity, "target_velocity")
        relative = target - position
        speed = velocity.norm(dim=-1, keepdim=True)
        bearing = relative / relative.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        heading = torch.where(speed > 1e-4, velocity / speed.clamp_min(1e-8), bearing)
        cfg = self.tracking
        desired_velocity = (
            velocity + (relative - cfg.follow_distance * heading) / cfg.horizon
        )
        tracking_cost = (
            (self.world_velocity(actions, robot_theta) - desired_velocity)
            .square()
            .sum(-1)
        )
        return wall + cfg.strength * tracking_cost
