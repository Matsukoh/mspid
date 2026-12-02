"""Wall-aware rendering using ReWACS states and its render(mode, file) API."""

from pathlib import Path


def render_corridor(env, mode="video", output_file=None):
    # File export must not initialize the macOS GUI backend. In a terminal
    # session it can abort the interpreter instead of raising an exception.
    if output_file:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation, patches
    from matplotlib.lines import Line2D
    import numpy as np

    if not env.states:
        raise ValueError("Reset the environment before rendering")
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=getattr(env, "render_figsize", (6, 9)))
    ax.set(
        xlim=(env.bounds_min[0] - 0.8, env.bounds_max[0] + 0.8),
        ylim=(env.bounds_min[1] - 0.5, env.bounds_max[1] + 0.5),
        xlabel="world x [m]",
        ylabel="world y [m]",
    )
    ax.set_aspect("equal")
    for a, b in env.walls:
        ax.plot([a[0], b[0]], [a[1], b[1]], "k-", linewidth=3)
    # Match CrowdSim.render: black square start, black star goal,
    # unfilled agent circles, and the ten-color HSV pedestrian palette.
    (goal,) = ax.plot(env.robot.gx, env.robot.gy, "k*", markersize=15, label="Goal")
    ax.plot(env.robot.sx, env.robot.sy, "ks", markersize=8, linestyle="None")
    cmap = plt.colormaps["hsv"].resampled(10)
    colors = [cmap(i % 10) for i in range(len(env.humans))]
    target_index = getattr(env, "tracking_target_index", None)
    if mode == "traj":
        ax.tick_params(labelsize=12)
        ax.set(xlabel="x(m)", ylabel="y(m)")
        times = getattr(
            env, "frame_times", [k * env.time_step for k in range(len(env.states))]
        )
        agents = [[s[0], *s[1]] for s in env.states]
        for i in range(len(colors) + 1):
            color = "black" if i == 0 else colors[i - 1]
            label = (
                "Robot"
                if i == 0
                else (f"Target {i - 1}" if i - 1 == target_index else None)
            )
            width = 2 if i > 0 and i - 1 == target_index else 1
            if i > 0:
                start = agents[0][i]
                ax.plot(*start.position, "o", color=color, markersize=10)
                goals = dict.fromkeys((frame[i].gx, frame[i].gy) for frame in agents)
                for gx, gy in goals:
                    ax.plot(gx, gy, "*", color=color, markersize=15)
            for k, frame in enumerate(agents):
                agent = frame[i]
                if k > 0:
                    previous = agents[k - 1][i]
                    # A nonstop pedestrian may respawn; never connect its teleport.
                    same_segment = getattr(previous, "start", None) == getattr(
                        agent, "start", None
                    )
                    if same_segment:
                        ax.plot(
                            [previous.px, agent.px],
                            [previous.py, agent.py],
                            color=color,
                            linewidth=width,
                        )
                if k % 4 == 0 or k == len(agents) - 1:
                    ax.add_patch(
                        plt.Circle(
                            agent.position,
                            agent.radius,
                            fill=False,
                            color=color,
                            linewidth=width,
                        )
                    )
                if np.isclose(times[k] % 4, 0) or k == len(agents) - 1:
                    ax.text(
                        agent.px - 0.2, agent.py - 0.4, f"{times[k]:.1f}", fontsize=10
                    )
            if label:
                ax.plot([], [], color=color, marker="o", fillstyle="none", label=label)
        ax.legend(loc="upper right")
        fig.tight_layout()
        if output_file:
            Path(output_file).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_file)
        else:
            plt.show()
        plt.close(fig)
        return
    first = env.states[0]
    robot = plt.Circle(first[0].position, first[0].radius, fill=False, color="black")
    ax.add_patch(robot)
    humans = []
    labels = []
    for i, human in enumerate(first[1]):
        circle = plt.Circle(
            human.position,
            human.radius,
            color=colors[i],
            fill=False,
            linewidth=2 if i == target_index else 1,
        )
        ax.add_patch(circle)
        humans.append(circle)
        labels.append(
            ax.text(
                human.px - 0.2,
                human.py + 0.4,
                f"{i}*" if i == target_index else str(i),
                color="black",
            )
        )
    clock = ax.text(0.4, 0.9, "Time: 0", fontsize=16, transform=ax.transAxes)
    robot_legend = Line2D(
        [],
        [],
        color="black",
        marker="o",
        fillstyle="none",
        linestyle="none",
        markersize=10,
    )
    legend_handles, legend_labels = [robot_legend, goal], ["Robot", "Goal"]
    if target_index is not None:
        legend_handles.append(
            Line2D(
                [],
                [],
                color=colors[target_index],
                marker="o",
                fillstyle="none",
                linestyle="none",
                markersize=10,
                markeredgewidth=2,
            )
        )
        legend_labels.append(f"Target {target_index}")
    ax.legend(legend_handles, legend_labels, fontsize=14)
    arrow_style = patches.ArrowStyle("->", head_length=4, head_width=2)

    def direction(agent, is_robot=False):
        if is_robot and env.robot.kinematics == "unicycle":
            theta = agent.theta
        else:
            theta = np.arctan2(agent.vy, agent.vx)
        radius = env.robot.radius
        return agent.position, (
            agent.px + radius * np.cos(theta),
            agent.py + radius * np.sin(theta),
        )

    arrows = []
    for i, agent in enumerate([first[0], *first[1]]):
        arrow = patches.FancyArrowPatch(
            *direction(agent, i == 0),
            color="black" if i == 0 else colors[i - 1],
            arrowstyle=arrow_style,
        )
        ax.add_patch(arrow)
        arrows.append(arrow)
    fig.tight_layout()

    def update(frame):
        state = env.states[frame]
        robot.center = state[0].position
        for circle, label, human in zip(humans, labels, state[1]):
            circle.center = human.position
            label.set_position((human.px - 0.2, human.py + 0.4))
        clock.set_text(f"Time: {frame * env.time_step:.2f}")
        for i, (arrow, agent) in enumerate(zip(arrows, [state[0], *state[1]])):
            arrow.set_positions(*direction(agent, i == 0))
        return [robot, *humans, *labels, clock, *arrows]

    movie = animation.FuncAnimation(
        fig, update, frames=len(env.states), interval=env.time_step * 1000
    )
    try:
        if output_file:
            if not animation.writers.is_available("ffmpeg"):
                raise RuntimeError("Video export requires ffmpeg on PATH")
            Path(output_file).parent.mkdir(parents=True, exist_ok=True)
            # Match the existing ReWACS video writer and playback rate.
            writer = animation.FFMpegWriter(
                fps=10, metadata={"artist": "ReWACS wall guidance"}, bitrate=1800
            )
            movie.save(str(output_file), writer=writer)
        else:
            plt.show()
    finally:
        plt.close(fig)
