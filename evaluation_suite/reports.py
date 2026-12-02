"""Incremental summaries and optional multi-algorithm comparison plots."""

import csv
import json
from pathlib import Path

import numpy as np

from .aggregation import aggregate_runs


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_summary(output, rows, expected=None):
    grouped = aggregate_runs(rows, expected)
    write_json(output / "algorithm_summary.json", grouped)
    if grouped:
        with (output / "algorithm_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(grouped[0]))
            writer.writeheader()
            writer.writerows(
                {
                    key: json.dumps(value) if isinstance(value, (list, dict)) else value
                    for key, value in row.items()
                }
                for row in grouped
            )

    write_json(output / "summary.json", rows)
    if not rows:
        return
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_model_comparisons(output, rows, mismatched=False):
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = output / "comparisons" / "by_model"
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        for scenario in sorted({r["scenario"] for r in rows}):
            data = [r for r in rows if r["scenario"] == scenario]
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            for label in sorted({r["model"] for r in data}):
                values = sorted(
                    (r for r in data if r["model"] == label),
                    key=lambda r: r["human_num"],
                )
                counts = [r["human_num"] for r in values]
                axes[0].plot(
                    counts, [r["success_rate"] for r in values], "o-", label=label
                )
                axes[1].plot(
                    counts, [r["collision_rate"] for r in values], "o-", label=label
                )
                axes[2].plot(
                    counts,
                    [
                        r["avg_nav_time"] if r["success_count"] else np.nan
                        for r in values
                    ],
                    "o-",
                    label=label,
                )
            for ax, title, ylabel in zip(
                axes,
                (
                    "Success rate",
                    "Collision rate",
                    "Navigation time (successful episodes)",
                ),
                ("Fraction", "Fraction", "Time [s]"),
            ):
                ax.set(title=title, xlabel="Number of pedestrians", ylabel=ylabel)
                ax.grid(alpha=0.2)
                ax.legend(fontsize=8)
                ax.set_xticks(sorted({r["human_num"] for r in data}))
            axes[0].set_ylim(-0.03, 1.03)
            axes[1].set_ylim(-0.03, 1.03)
            fig.suptitle(
                scenario
                + (
                    " (environment mismatch permitted)"
                    if mismatched
                    else " (shared test cases)"
                )
            )
            fig.tight_layout()
            fig.savefig(destination / f"{scenario}.png", dpi=150)
            plt.close(fig)


def save_comparisons(output, rows, mismatched=False, expected=None):
    _save_model_comparisons(output, rows, mismatched)
    grouped = aggregate_runs(rows, expected)
    if not grouped:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = output / "comparisons"
    destination.mkdir(exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        for scenario in sorted({r["scenario"] for r in grouped}):
            available = [
                r for r in grouped if r["scenario"] == scenario and r["complete"]
            ]
            if not available:
                continue
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            for group in sorted({r["group"] for r in available}):
                values = sorted(
                    [r for r in available if r["group"] == group],
                    key=lambda r: r["human_num"],
                )
                counts = [r["human_num"] for r in values]
                for ax, metric in zip(
                    axes, ("success_rate", "collision_rate", "avg_nav_time")
                ):
                    means = np.array(
                        [
                            r[f"{metric}_mean"]
                            if r[f"{metric}_mean"] is not None
                            else np.nan
                            for r in values
                        ]
                    )
                    stds = np.array(
                        [
                            r[f"{metric}_std"]
                            if r[f"{metric}_std"] is not None
                            else np.nan
                            for r in values
                        ]
                    )
                    valid_counts = [r[f"{metric}_n"] for r in values]
                    metric_label = (
                        f"{group} (n={min(valid_counts)})"
                        if min(valid_counts) == max(valid_counts)
                        else f"{group} (n={min(valid_counts)}–{max(valid_counts)})"
                    )
                    (line,) = ax.plot(counts, means, "o-", label=metric_label)
                    # Missing SD for n<2 is never presented as zero variance.
                    defined = np.isfinite(stds) & np.isfinite(means)
                    if defined.any():
                        ax.errorbar(
                            np.asarray(counts)[defined],
                            means[defined],
                            yerr=stds[defined],
                            fmt="none",
                            capsize=3,
                            color=line.get_color(),
                        )
                    ax.fill_between(
                        counts,
                        means - stds,
                        means + stds,
                        color=line.get_color(),
                        alpha=0.16,
                    )
            for ax, title, ylabel in zip(
                axes,
                (
                    "Success rate",
                    "Collision rate",
                    "Navigation time (successful runs only)",
                ),
                ("Fraction", "Fraction", "Time [s]"),
            ):
                ax.set(title=title, xlabel="Number of pedestrians", ylabel=ylabel)
                ax.set_xticks(sorted({r["human_num"] for r in available}))
                ax.grid(alpha=0.2)
                ax.legend(fontsize=8)
            for ax in axes[:2]:
                lower, upper = ax.get_ylim()
                ax.set_ylim(min(-0.03, lower), max(1.03, upper))
            fig.suptitle(
                scenario
                + "; equal-run mean ± sample SD"
                + (" (environment mismatch permitted)" if mismatched else "")
            )
            fig.tight_layout()
            fig.savefig(destination / f"{scenario}.png", dpi=150)
            plt.close(fig)
