"""CSV and distance-curve exports for tracking comparisons."""

import csv

import numpy as np


def save_tracking_reports(results, output):
    conditions = [
        name
        for name in ("baseline", "guided")
        if name in results and results[name].get("tracking_metrics")
    ]
    if not conditions:
        return
    summaries, episodes = [], []
    for name in conditions:
        result = results[name]
        report = result["tracking_metrics"]
        summary = report["summary"]
        row = {
            "condition": name,
            **result["metrics"],
            "observed_time_s": summary["observed_time_s"],
            "target_contact_episode_rate": summary["target_contact_episode_rate"],
        }
        for group in ("episode_mean", "episode_std", "pooled_time"):
            row.update(
                {f"{group}_{key}": value for key, value in summary[group].items()}
            )
        summaries.append(row)
        episodes.extend(
            {"condition": name, **episode} for episode in report["episodes"]
        )
    for filename, rows in (
        ("tracking_summary.csv", summaries),
        ("tracking_episodes.csv", episodes),
    ):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    _plot_distances(results, conditions, output / "tracking_distances.png")


def _plot_distances(results, conditions, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = min(
        6, max(len(results[name]["tracking_distance_traces"]) for name in conditions)
    )
    columns = min(2, count)
    rows = (count + columns - 1) // columns
    with plt.rc_context({"font.family": "DejaVu Sans"}):
        fig, axes = plt.subplots(
            rows, columns, figsize=(6 * columns, 3.5 * rows), squeeze=False
        )
        for episode, ax in enumerate(axes.flat):
            if episode >= count:
                ax.set_visible(False)
                continue
            reference = results[conditions[0]]["tracking_metrics"]
            desired = reference["desired_distance_m"]
            tolerance = reference["distance_tolerance_m"]
            ax.axhspan(
                max(0, desired - tolerance),
                desired + tolerance,
                color="tab:green",
                alpha=0.12,
                label="Desired distance band",
            )
            ax.axhline(desired, color="black", linestyle="--", linewidth=1)
            for name in conditions:
                result = results[name]
                if episode >= len(result["tracking_distance_traces"]):
                    continue
                trace = result["tracking_distance_traces"][episode]
                # Show interval geometry too: endpoint distances alone can
                # conceal a close approach between two recorded frames.
                robot = np.asarray(result["trajectories"][episode])
                target = np.asarray(result["human_trajectories"][episode])[
                    :, result["tracking_target_id"]
                ]
                relative = target - robot
                times, distances = [], []
                for i, valid in enumerate(trace["valid_intervals"]):
                    if not valid:
                        times.append(float("nan"))
                        distances.append(float("nan"))
                        continue
                    alpha = np.linspace(0, 1, 9)
                    times.extend(
                        trace["time_s"][i]
                        + alpha * (trace["time_s"][i + 1] - trace["time_s"][i])
                    )
                    distances.extend(
                        np.linalg.norm(
                            relative[i]
                            + alpha[:, None] * (relative[i + 1] - relative[i]),
                            axis=1,
                        )
                    )
                outcome = result["outcomes"][episode]
                ax.plot(
                    times,
                    distances,
                    color="tab:blue" if name == "guided" else "tab:orange",
                    label=f"{name}: {outcome}",
                )
                ax.plot(
                    trace["time_s"][-1],
                    trace["center_distance_m"][-1],
                    marker="x" if outcome == "collision" else "o",
                    color="tab:blue" if name == "guided" else "tab:orange",
                    markersize=5,
                )
            ax.set(
                title=f"Episode {episode}",
                xlabel="Elapsed time [s]",
                ylabel="Center distance [m]",
            )
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        fig.suptitle(
            "Target distance (curves end at episode termination; first 6 episodes at most)",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
