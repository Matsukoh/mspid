"""Time-integrated tracking metrics for piecewise-linear ReWACS motion.

Distances use simultaneous world coordinates. Integrals, threshold durations,
 and closest approaches are evaluated along each recorded motion interval.
"""

import math

import numpy as np


MEAN_FIELDS = (
    "mean_center_distance_m",
    "mean_surface_clearance_m",
    "distance_mae_m",
    "mean_follow_position_error_m",
    "within_distance_band_ratio",
    "safe_tracking_ratio",
    "unsafe_proximity_ratio",
    "too_far_ratio",
    "overlap_time_ratio",
)
RMSE_FIELDS = ("distance_rmse_m", "following_position_rmse_m")
_QUAD_NODES, _QUAD_WEIGHTS = np.polynomial.legendre.leggauss(8)


def _crossings(start, delta, radius):
    if radius < 0:
        return []
    a = float(delta @ delta)
    if a < 1e-24:
        return []
    b = 2 * float(start @ delta)
    c = float(start @ start) - radius * radius
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    root = math.sqrt(max(0, disc))
    return [t for t in ((-b - root) / (2 * a), (-b + root) / (2 * a)) if 0 < t < 1]


def _fraction_below(start, delta, radius, *, inclusive=True):
    if radius < 0:
        return 0.0
    knots = sorted([0.0, *_crossings(start, delta, radius), 1.0])
    fraction = 0.0
    for left, right in zip(knots, knots[1:]):
        point = start + (left + right) * 0.5 * delta
        distance_sq = float(point @ point)
        inside = (
            distance_sq <= radius * radius
            if inclusive
            else distance_sq < radius * radius
        )
        if inside:
            fraction += right - left
    return fraction


def _band_fraction(start, delta, lower, upper):
    if lower > upper:
        return 0.0
    return max(
        0.0,
        _fraction_below(start, delta, upper)
        - _fraction_below(start, delta, lower, inclusive=False),
    )


def _norm_integral(start, delta, left=0.0, right=1.0):
    """Integral of ||start + alpha * delta|| d alpha."""
    length = float(np.linalg.norm(delta))
    if length < 1e-12:
        return float(np.linalg.norm(start)) * (right - left)
    # Avoid subtracting nearly identical antiderivatives for tiny motion.
    if length * (right - left) < 1e-5 * max(
        1.0, float(np.linalg.norm(start + left * delta))
    ):
        alpha = (left + right) / 2 + (right - left) / 2 * _QUAD_NODES
        values = np.linalg.norm(start[None, :] + alpha[:, None] * delta, axis=1)
        return float(values @ _QUAD_WEIGHTS) * (right - left) / 2
    u = float(start @ delta) / length
    h2 = max(0.0, float(start @ start) - u * u)

    def primitive(x):
        if h2 < 1e-20:
            return 0.5 * x * abs(x)
        h = math.sqrt(h2)
        return 0.5 * (x * math.hypot(x, h) + h2 * math.asinh(x / h))

    return max(
        0.0, (primitive(u + right * length) - primitive(u + left * length)) / length
    )


def _squared_norm_integral(start, delta):
    return float(start @ start + start @ delta + (delta @ delta) / 3)


def measure_tracking(
    times,
    robot_positions,
    target_positions,
    *,
    robot_radius,
    target_radius,
    desired_distance,
    tolerance=0.2,
    safe_clearance=0.2,
    valid_intervals=None,
):
    """Measure one episode, excluding explicitly marked target respawn jumps.

    Radius can be scalar or one value per snapshot; it must stay constant within
    each valid interval. No warm-up exclusion or collision-tail extrapolation.
    """
    t = np.asarray(times, dtype=float)
    robot = np.asarray(robot_positions, dtype=float)
    target = np.asarray(target_positions, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or robot.shape != (len(t), 2)
        or target.shape != robot.shape
    ):
        raise ValueError("Expected >=2 timestamps and [N, 2] position arrays")
    if not all(np.isfinite(x).all() for x in (t, robot, target)) or np.any(
        np.diff(t) <= 0
    ):
        raise ValueError(
            "Tracking samples must be finite and timestamps strictly increasing"
        )
    if not all(
        math.isfinite(v) and v >= 0
        for v in (desired_distance, tolerance, safe_clearance)
    ):
        raise ValueError(
            "Tracking distance and thresholds must be finite and nonnegative"
        )
    radius_arrays = [
        np.broadcast_to(np.asarray(radius, dtype=float), t.shape)
        for radius in (robot_radius, target_radius)
    ]
    if any(
        not np.isfinite(radius).all() or np.any(radius < 0) for radius in radius_arrays
    ):
        raise ValueError("Agent radii must be finite and nonnegative")
    radii = radius_arrays[0] + radius_arrays[1]
    valid = (
        np.ones(len(t) - 1, dtype=bool)
        if valid_intervals is None
        else np.asarray(valid_intervals, dtype=bool)
    )
    if valid.shape != (len(t) - 1,):
        raise ValueError("valid_intervals must have N-1 entries")
    if np.any(np.abs(np.diff(radii)[valid]) > 1e-10):
        raise ValueError("Radius changes require marking the respawn interval invalid")
    relative = target - robot
    snapshot_distances = np.linalg.norm(relative, axis=1)
    duration = float(np.diff(t)[valid].sum())
    if duration <= 0:
        raise ValueError("At least one observed movement interval is required")
    totals = {key: 0.0 for key in (*MEAN_FIELDS, *RMSE_FIELDS)}
    minimum, maximum, min_clearance = math.inf, 0.0, math.inf
    for i in np.flatnonzero(valid):
        dt = t[i + 1] - t[i]
        start, delta = relative[i], relative[i + 1] - relative[i]
        mean_distance = _norm_integral(start, delta)
        distance_mse = max(
            0.0,
            _squared_norm_integral(start, delta)
            - 2 * desired_distance * mean_distance
            + desired_distance**2,
        )
        knots = sorted([0.0, *_crossings(start, delta, desired_distance), 1.0])
        mae = sum(
            abs(
                _norm_integral(start, delta, left, right)
                - desired_distance * (right - left)
            )
            for left, right in zip(knots, knots[1:])
        )
        motion = target[i + 1] - target[i]
        speed = float(np.linalg.norm(motion))
        if speed > 1e-10:
            # Desired following position is behind the target's actual motion.
            offset = desired_distance * motion / speed - start
            follow_mean = _norm_integral(offset, -delta)
            follow_mse = _squared_norm_integral(offset, -delta)
        else:
            # Same stationary-target convention as the guidance cost.
            follow_mean, follow_mse = mae, distance_mse
        denom = float(delta @ delta)
        closest = (
            float(np.clip(-float(start @ delta) / denom, 0, 1))
            if denom > 1e-24
            else 0.0
        )
        min_distance = float(np.linalg.norm(start + closest * delta))
        minimum = min(minimum, min_distance)
        maximum = max(maximum, snapshot_distances[i], snapshot_distances[i + 1])
        min_clearance = min(min_clearance, min_distance - radii[i])
        band_lower, band_upper = (
            max(0.0, desired_distance - tolerance),
            desired_distance + tolerance,
        )
        values = {
            "mean_center_distance_m": mean_distance,
            "mean_surface_clearance_m": mean_distance - radii[i],
            "distance_mae_m": mae,
            "distance_rmse_m": distance_mse,
            "mean_follow_position_error_m": follow_mean,
            "following_position_rmse_m": max(0.0, follow_mse),
            "within_distance_band_ratio": _band_fraction(
                start, delta, band_lower, band_upper
            ),
            "safe_tracking_ratio": _band_fraction(
                start, delta, max(band_lower, radii[i] + safe_clearance), band_upper
            ),
            "unsafe_proximity_ratio": _fraction_below(
                start, delta, radii[i] + safe_clearance, inclusive=False
            ),
            "too_far_ratio": 1 - _fraction_below(start, delta, band_upper),
            "overlap_time_ratio": _fraction_below(
                start, delta, radii[i], inclusive=False
            ),
        }
        for key, value in values.items():
            totals[key] += dt * value
    measured = {key: value / duration for key, value in totals.items()}
    for key in RMSE_FIELDS:
        measured[key] = math.sqrt(max(0.0, measured[key]))
    for key in MEAN_FIELDS:
        if key.endswith("_ratio"):
            measured[key] = float(np.clip(measured[key], 0, 1))
    measured.update(
        elapsed_time_s=float(t[-1] - t[0]),
        observed_time_s=duration,
        observation_coverage=duration / float(t[-1] - t[0]),
        excluded_intervals=int((~valid).sum()),
        initial_center_distance_m=float(snapshot_distances[0]),
        final_center_distance_m=float(snapshot_distances[-1]),
        min_center_distance_m=minimum,
        max_center_distance_m=float(maximum),
        min_surface_clearance_m=min_clearance,
        target_contact=bool(min_clearance <= 1e-10),
    )
    trace = {
        "time_s": t.tolist(),
        "center_distance_m": snapshot_distances.tolist(),
        "surface_clearance_m": (snapshot_distances - radii).tolist(),
        "distance_error_m": (snapshot_distances - desired_distance).tolist(),
        "valid_intervals": valid.tolist(),
    }
    return measured, trace


def aggregate_tracking(episodes):
    """Report episode-equal statistics and a separately time-pooled estimate."""
    if not episodes:
        return None
    fields = (*MEAN_FIELDS, *RMSE_FIELDS, "min_surface_clearance_m", "observed_time_s")
    duration = sum(e["observed_time_s"] for e in episodes)
    pooled = {
        key: sum(e[key] * e["observed_time_s"] for e in episodes) / duration
        for key in MEAN_FIELDS
    }
    pooled.update(
        {
            key: math.sqrt(
                sum(e[key] ** 2 * e["observed_time_s"] for e in episodes) / duration
            )
            for key in RMSE_FIELDS
        }
    )
    pooled["min_surface_clearance_m"] = min(
        e["min_surface_clearance_m"] for e in episodes
    )
    return {
        "episode_count": len(episodes),
        "observed_time_s": duration,
        "episode_mean": {
            key: float(np.mean([e[key] for e in episodes])) for key in fields
        },
        "episode_std": {
            key: float(np.std([e[key] for e in episodes])) for key in fields
        },
        "pooled_time": pooled,
        "target_contact_episode_rate": sum(e["target_contact"] for e in episodes)
        / len(episodes),
    }


def tracking_report(episodes, desired_distance, tolerance, safe_clearance):
    if not episodes:
        return None
    return {
        "method": "piecewise_linear_world_coordinates_v1",
        "desired_distance_m": desired_distance,
        "distance_tolerance_m": tolerance,
        "safe_surface_clearance_m": safe_clearance,
        "episodes": episodes,
        "summary": aggregate_tracking(episodes),
        "by_outcome": {
            outcome: aggregate_tracking(
                [e for e in episodes if e["outcome"] == outcome]
            )
            for outcome in ("success", "collision", "timeout")
        },
    }
