"""Ordinary ReWACS circle crossing with one target placed near the robot."""

import math

import numpy as np

from rewacs.envs import CrowdSim

from .rewacs_env import CorridorCrowdSim, WallORCA


class CircleCrossingTrackingSim(CorridorCrowdSim):
    """Generate the ordinary crowd, then relocate only the selected target.

    Target starts on the circle, visits the robot goal, then continues beyond it. Search
    both sides of the robot's circle position in increasing distance order,
    respecting agent radii, discomfort distance, and optional static walls.
    """

    def __init__(
        self, walls=None, target_id=0, spawn_distance=None, goal_extension=1.5
    ):
        super().__init__(walls)
        if spawn_distance is not None and (
            not math.isfinite(spawn_distance) or spawn_distance <= 0
        ):
            raise ValueError("target-spawn-distance must be finite and positive")
        if not math.isfinite(goal_extension) or goal_extension <= 0:
            raise ValueError("target-goal-extension must be finite and positive")
        self.goal_extension = goal_extension
        self.target_waypoint = None
        self.target_final_goal = None
        self.target_passed_robot_goal = False
        self.near_target_id = target_id
        self.spawn_distance = spawn_distance
        self.tracking_target_index = target_id
        self.render_figsize = (7, 7)
        self.scene_initial_conditions = None

    def configure(self, config):
        # Keep the usual ReWACS planner and attribute settings without imposing
        # the corridor/oncoming population model.
        CrowdSim.configure(self, config)
        self.test_scenario = "circle_crossing"
        self.train_val_scenario = "circle_crossing"
        if self.circle_radius <= 0:
            raise ValueError("circle radius must be positive")
        extent = self.circle_radius + max(1.5, self.goal_extension + 0.5)
        self.bounds_min = np.array([-extent, -extent])
        self.bounds_max = np.array([extent, extent])
        if len(self.walls):
            if config.humans.policy != "orca":
                raise ValueError(
                    "Circle crossing with walls requires humans.policy='orca'"
                )
            self.centralized_planning = True
            self.centralized_planner = WallORCA(self.walls)

    def generate_human(self, human=None):
        # ReWACS nonstop mode calls this on arrival. The target advances to the
        # next waypoint and stays at the final destination instead of respawning.
        if (
            human is not None
            and human.id == self.near_target_id
            and self.target_final_goal is not None
        ):
            self._advance_target_route()
            return human
        # Background generation and antipodal goals come directly from ReWACS.
        person = CrowdSim.generate_human(self, human)
        if person.id is None:
            person.id = len(self.humans)
        return person

    def _relocate_target(self):
        target = self.humans[self.near_target_id]
        robot_position = np.asarray(self.robot.get_position())
        minimum = self.robot.radius + target.radius + self.discomfort_dist + 0.05
        minimum = max(minimum, self.spawn_distance or 0)
        radius = self.circle_radius
        if minimum > 2 * radius:
            raise ValueError("target-spawn-distance exceeds the circle diameter")
        angle = np.arctan2(robot_position[1], robot_position[0])
        smallest_angle = 2 * np.arcsin(minimum / (2 * radius))
        first_side = np.random.choice([-1.0, 1.0])
        others = [self.robot] + [
            h for i, h in enumerate(self.humans) if i != self.near_target_id
        ]
        for offset in np.linspace(smallest_angle, np.pi, 2048):
            for side in (first_side, -first_side):
                start = radius * np.array(
                    [np.cos(angle + side * offset), np.sin(angle + side * offset)]
                )
                waypoint = np.asarray(self.robot.get_goal_position())
                direction = waypoint - start
                direction /= np.linalg.norm(direction)
                final_goal = waypoint + self.goal_extension * direction
                if not all(
                    self._clear(point, target.radius)
                    for point in (start, waypoint, final_goal)
                ):
                    continue
                if any(
                    np.linalg.norm(point - np.asarray(other_point))
                    < target.radius + other.radius + self.discomfort_dist + 1e-8
                    for point in (start, final_goal)
                    for other in others
                    for other_point in (other.get_position(), other.get_goal_position())
                ):
                    continue
                target.set(
                    *start,
                    *waypoint,
                    0,
                    0,
                    math.atan2(direction[1], direction[0]),
                )
                self.target_waypoint = waypoint.copy()
                self.target_final_goal = final_goal.copy()
                return
        raise ValueError(
            "Cannot place a nearby circle-crossing target without overlap; reduce pedestrian count or change the scene"
        )

    def _advance_target_route(self):
        if self.target_final_goal is None or self.target_passed_robot_goal:
            return
        target = self.humans[self.near_target_id]
        if np.linalg.norm(
            np.asarray(target.get_position()) - self.target_waypoint
        ) <= max(1e-3, self.robot.radius):
            self.target_passed_robot_goal = True
            target.gx, target.gy = map(float, self.target_final_goal)

    def step(self, action, update=True):
        # A goal switch is simulation state, so lookahead calls do not change it.
        if update:
            self._advance_target_route()
        result = super().step(action, update=update)
        if update:
            self._advance_target_route()
        return result

    def reset(self, phase="test", test_case=None):
        if not (0 <= self.near_target_id < self.human_num):
            raise ValueError(
                "circle-crossing-tracking requires at least one pedestrian and a valid target-id"
            )
        if hasattr(self.centralized_planner, "sim"):
            self.centralized_planner.sim = None
        if hasattr(self.centralized_planner, "wall_limited_steps"):
            self.centralized_planner.wall_limited_steps = 0
        self.wall_collision = False
        self.min_human_wall_clearance = float("inf")
        self.target_waypoint = None
        self.target_final_goal = None
        self.target_passed_robot_goal = False
        CrowdSim.reset(self, phase, test_case)
        self._relocate_target()
        if any(
            not self._clear(point, agent.radius)
            for agent in [self.robot, *self.humans]
            for point in (agent.get_position(), agent.get_goal_position())
        ):
            raise ValueError(
                "A circle-crossing agent start/goal overlaps a wall; use a compatible wall scene"
            )
        self.states.append(
            [
                self.robot.get_full_state(),
                [h.get_full_state() for h in self.humans],
                [h.id for h in self.humans],
            ]
        )
        self.scene_initial_conditions = {
            "robot": {
                "position": self.robot.get_position(),
                "goal": self.robot.get_goal_position(),
            },
            "humans": [
                {
                    "id": h.id,
                    "position": h.get_position(),
                    "goal": h.get_goal_position(),
                    "radius": h.radius,
                }
                for h in self.humans
            ],
            "target_id": self.near_target_id,
            "target_route": {
                "waypoint": self.target_waypoint.tolist(),
                "final_goal": self.target_final_goal.tolist(),
                "goal_extension": self.goal_extension,
            },
            "target_distance": float(
                np.linalg.norm(
                    np.asarray(self.humans[self.near_target_id].get_position())
                    - self.robot.get_position()
                )
            ),
        }
        return self.robot.get_full_state(), self.compute_observation_for(self.robot)
