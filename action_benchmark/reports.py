"""Keep repeated-call variation separate from variation between trained models."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

MEASURES = (
    "call_mean_ms",
    "call_median_ms",
    "call_p95_ms",
    "amortized_mean_ms_per_action",
    "actions_per_second",
)


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["group"],
                row["algorithm"],
                row["scenario"],
                row["human_num"],
                row["batch_size"],
                row["device"],
            )
        ].append(row)
    records = []
    for key, runs in sorted(grouped.items()):
        record = dict(
            zip(
                ("group", "algorithm", "scenario", "human_num", "batch_size", "device"),
                key,
            )
        )
        record.update(run_count=len(runs), variance_ddof=1)
        for metric in MEASURES:
            values = np.asarray([r[metric] for r in runs])
            record[metric + "_mean"] = float(values.mean())
            record[metric + "_variance"] = (
                float(values.var(ddof=1)) if len(values) > 1 else None
            )
            record[metric + "_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else None
            )
        records.append(record)
    return records


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_reports(output, metadata, rows, *, plot=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    groups = aggregate(rows)
    write_json(
        output / "results.json", {"metadata": metadata, "runs": rows, "groups": groups}
    )
    write_csv(
        output / "runs.csv",
        [{k: v for k, v in row.items() if k != "call_durations_ms"} for row in rows],
    )
    write_csv(output / "groups.csv", groups)
    raw = [
        {
            "model": row["model"],
            "scenario": row["scenario"],
            "human_num": row["human_num"],
            "batch_size": row["batch_size"],
            "call": i,
            "call_ms": value,
        }
        for row in rows
        for i, value in enumerate(row["call_durations_ms"])
    ]
    write_csv(output / "timings.csv", raw)
    if plot and groups:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.family"] = "DejaVu Sans"
        for scenario, batch_size in sorted(
            {(r["scenario"], r["batch_size"]) for r in groups}
        ):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            selected = [
                r
                for r in groups
                if r["scenario"] == scenario and r["batch_size"] == batch_size
            ]
            for group in sorted({r["group"] for r in selected}):
                points = sorted(
                    [r for r in selected if r["group"] == group],
                    key=lambda r: r["human_num"],
                )
                ax.errorbar(
                    [r["human_num"] for r in points],
                    [r["call_mean_ms_mean"] for r in points],
                    yerr=[r["call_mean_ms_std"] or 0 for r in points],
                    marker="o",
                    capsize=3,
                    label=group,
                )
            ax.set(
                xlabel="Pedestrian count",
                ylabel="Sample call latency [ms]",
                title=f"{scenario}, batch={batch_size} (mean ± between-run SD)",
            )
            ax.legend()
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(output / f"latency_{scenario}_batch{batch_size}.png", dpi=160)
            plt.close(fig)
