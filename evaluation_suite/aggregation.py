"""Equal-weight aggregation over independently trained checkpoints.

Episodes are first averaged within each checkpoint by the evaluator. Sample
variance here describes between-training-run variability, not episode noise.
"""

from collections import defaultdict
import math

import numpy as np

METRICS = (
    "episode_reward",
    "cdr",
    "mean_step_return",
    "success_rate",
    "collision_rate",
    "timeout_rate",
    "avg_nav_time",
    "mean_episode_time_s",
)


def aggregate_runs(rows, expected=None):
    planned, observed = defaultdict(dict), defaultdict(dict)
    for row in expected if expected is not None else rows:
        key = (row.get("group", row["algorithm"]), row["scenario"], row["human_num"])
        planned[key][row["model"]] = row
    for row in rows:
        key = (row.get("group", row["algorithm"]), row["scenario"], row["human_num"])
        if row["model"] in observed[key]:
            raise ValueError("A training run was counted twice in the same condition")
        observed[key][row["model"]] = row
    result = []
    for key in sorted(planned.keys() | observed.keys()):
        group, scenario, count = key
        actual = list(observed[key].values())
        requested = planned[key]
        algorithms = {r["algorithm"] for r in [*requested.values(), *actual]}
        if len(algorithms) != 1:
            raise ValueError(f"Group {group!r} mixes different algorithms")
        missing = sorted(set(requested) - set(observed[key]))
        record = {
            "group": group,
            "algorithm": next(iter(algorithms)),
            "scenario": scenario,
            "human_num": count,
            "run_count": len(actual),
            "expected_runs": len(requested),
            "complete": not missing,
            "models": sorted(observed[key]),
            "missing_models": missing,
            "variance_ddof": 1,
            "episode_count_total": sum(r["episodes"] for r in actual),
        }
        for metric in METRICS:
            # A time-limit sentinel is not an observation of successful travel time.
            values = [
                float(r[metric])
                for r in actual
                if metric != "avg_nav_time" or r.get("success_count", 0) > 0
            ]
            if any(not math.isfinite(v) for v in values):
                raise ValueError(f"Nonfinite {metric} in group {group}")
            n = len(values)
            variance = float(np.var(values, ddof=1)) if n > 1 else None
            record.update(
                {
                    f"{metric}_mean": float(np.mean(values)) if n else None,
                    f"{metric}_variance": variance,
                    f"{metric}_std": math.sqrt(variance)
                    if variance is not None
                    else None,
                    f"{metric}_n": n,
                }
            )
        result.append(record)
    return result
