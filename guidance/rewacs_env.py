"""ReWACS corridor with oncoming pedestrians and static ORCA obstacles.

All changes are confined to this subclass; ReWACS itself stays unchanged.
"""

import numpy as np
import rvo2

from rewacs.envs import CrowdSim
from rewacs.envs.policy.orca import CentralizedORCA
from rewacs.envs.utils.action import ActionXY
from rewacs.envs.utils.human import Human
from rewacs.envs.utils.info import Collision
from rewacs.envs.utils.state import RobotFullState

from .geometry import WallCost


class WallORCA(CentralizedORCA):
    def __init__(self, walls):
        super().__init__()
        self.walls = np.asarray(walls, dtype=float).reshape(-1, 2, 2)
        self.wall_distance = WallCost(walls, robot_radius=0)
        self.wall_limited_steps = 0

    def predict(self, state):
        params = (
            self.neighbor_dist,
            max(self.max_neighbors, len(state)),
            self.time_horizon,
            self.time_horizon_obst,
        )
        if self.sim is None or self.sim.getNumAgents() != len(state):
            self.sim = rvo2.PyRVOSimulator(
                self.time_step, *params, self.radius, self.max_speed
            )
            for wall in self.walls:
                self.sim.addObstacle([tuple(wall[0]), tuple(wall[1])])
            self.sim.processObstacles()
            for agent in state:
                self.sim.addAgent(
                    agent.position,
                    *params,
                    agent.radius + 0.01 + self.safety_space,
                    agent.v_pref,
                    agent.velocity,
                )
        for i, agent in enumerate(state):
            self.sim.setAgentPosition(i, agent.position)
            self.sim.setAgentVelocity(i, agent.velocity)
            velocity = np.asarray(agent.goal_position) - np.asarray(agent.position)
            distance = np.linalg.norm(velocity)
            preferred = velocity * min(agent.v_pref / max(distance, 1e-12), 1.0)
            self.sim.setAgentPrefVelocity(i, tuple(preferred))
        self.sim.doStep()
        actions = []
        for i, agent in enumerate(state):
            velocity = np.asarray(self.sim.getAgentVelocity(i))
            start = np.asarray(agent.position)

            def safe(scale):
                return (
                    self.wall_distance.swept_clearance(
                        start, start + scale * velocity * self.time_step
                    )
                    > agent.radius + 1e-6
                )

            # Numerical safeguard: never let a pedestrian tunnel through a wall.
            # ORCA supplies the normal wall avoidance and mutual avoidance.
            if not safe(1):
                if not isinstance(agent, RobotFullState):
                    self.wall_limited_steps += 1
                low, high = 0.0, 1.0
                for _ in range(24):
                    mid = (low + high) / 2
                    if safe(mid):
                        low = mid
                    else:
                        high = mid
                velocity *= low
            actions.append(ActionXY(*velocity))
        return actions


class CorridorCrowdSim(CrowdSim):
    """Robot goes from -y to +y; pedestrians spawn on +y and head toward -y.

    In the following scenario, one selected pedestrian starts ahead of the robot
    and walks in the same +y direction; remaining pedestrians are oncoming.

    Walls are optional. With walls, spawn bounds are their bounding box.
    Without walls, finite bounds are used only for spawning and rendering;
    they do not restrict motion or create invisible collision boundaries.
    """

    def __init__(self, walls, follow_target_id=None):
        super().__init__()
        self.follow_target_id = follow_target_id
        self.tracking_target_index = follow_target_id
        self.wall_distance = WallCost([] if walls is None else walls, robot_radius=0)
        self.walls = self.wall_distance.walls.cpu().numpy()
        self.bounds_min = self.walls.min(axis=(0, 1)) if len(self.walls) else None
        self.bounds_max = self.walls.max(axis=(0, 1)) if len(self.walls) else None
        self.wall_collision = False
        self.min_human_wall_clearance = float("inf")

    def configure(self, config):
        super().configure(config)
        if config.humans.policy != "orca":
            raise ValueError(
                "Integrated corridor currently requires humans.policy='orca'"
            )
        if not len(self.walls):
            half_width = max(2.0, self.circle_radius)
            half_length = self.circle_radius + 2.0
            self.bounds_min = np.array([-half_width, -half_length])
            self.bounds_max = np.array([half_width, half_length])
        self.test_scenario = "corridor"
        self.centralized_planning = True
        self.centralized_planner = WallORCA(self.walls)

    def _clear(self, point, radius):
        return self.wall_distance.swept_clearance(point, point) > radius + 0.02

    def _following_points(self, radius):
        point = np.array(
            [0.0, -self.circle_radius + max(1.5, radius + self.robot.radius + 0.3)]
        )
        goal = np.array(
            [0.0, min(self.bounds_max[1] - radius - 0.1, self.circle_radius + 1.5)]
        )
        return point, goal

    def generate_human(self, human=None):
        if human is None:
            human = Human(self.config, "humans")
            human.id = len(self.humans)
        if self.randomize_attributes:
            human.sample_random_attributes()
        if self.follow_target_id is not None and human.id == self.follow_target_id:
            point, goal = self._following_points(human.radius)
            if not (
                self._clear(point, human.radius) and self._clear(goal, human.radius)
            ):
                raise ValueError("Tracking target start/goal does not fit in corridor")
            for other in [self.robot] + [h for h in self.humans if h is not human]:
                if (
                    np.linalg.norm(point - np.asarray(other.get_position()))
                    <= human.radius + other.radius
                ):
                    raise ValueError("Tracking target overlaps another agent at spawn")
            human.set(*point, *goal, 0, 0, np.pi / 2)
            return human
        clearance = human.radius + 0.06
        xlow, xhigh = self.bounds_min[0] + clearance, self.bounds_max[0] - clearance
        ylow = max(clearance, self.circle_radius * 0.35)
        yhigh = min(self.bounds_max[1] - clearance, self.circle_radius + 1.0)
        if xlow >= xhigh or ylow >= yhigh:
            raise ValueError("Corridor is too small to spawn oncoming pedestrians")
        for _ in range(5000):
            point = np.array(
                [np.random.uniform(xlow, xhigh), np.random.uniform(ylow, yhigh)]
            )
            goal = np.array([point[0], -point[1]])
            if not (
                self._clear(point, human.radius) and self._clear(goal, human.radius)
            ):
                continue
            if goal[1] <= self.bounds_min[1] + clearance:
                continue
            # Reserve the selected target's start even if it is generated later
            # in the roster, so background pedestrians cannot occupy that spot.
            if self.follow_target_id is not None:
                target_radius = (
                    max(0.5, self.config.humans.radius)
                    if self.randomize_attributes
                    else self.config.humans.radius
                )
                reserved, _ = self._following_points(target_radius)
                if (
                    np.linalg.norm(point - reserved)
                    < human.radius + target_radius + self.discomfort_dist
                ):
                    continue
            others = [self.robot] + [h for h in self.humans if h is not human]
            if any(
                np.linalg.norm(point - np.asarray(a.get_position()))
                < human.radius + a.radius + self.discomfort_dist
                or np.linalg.norm(goal - np.asarray(a.get_goal_position()))
                < human.radius + a.radius + self.discomfort_dist
                for a in others
            ):
                continue
            human.set(*point, *goal, 0, 0, -np.pi / 2)
            return human
        raise ValueError(
            f"Cannot place {self.human_num} pedestrians without overlap; reduce --human-num or widen the corridor"
        )

    def reset(self, phase="test", test_case=None):
        if self.follow_target_id is not None and not (
            0 <= self.follow_target_id < self.human_num
        ):
            raise ValueError(
                "following requires at least one pedestrian and a valid target-id"
            )
        # Validate before sampling, including both end walls and corridor bounds.
        for point in ([0, -self.circle_radius], [0, self.circle_radius]):
            if not (
                np.all(np.asarray(point) > self.bounds_min)
                and np.all(np.asarray(point) < self.bounds_max)
                and self._clear(point, self.robot.radius)
            ):
                raise ValueError(
                    "Robot start/goal does not fit in corridor; increase corridor length/width"
                )
        self.centralized_planner.sim = None
        self.centralized_planner.wall_limited_steps = 0
        self.wall_collision = False
        self.min_human_wall_clearance = float("inf")
        result = super().reset(phase, test_case)
        self.states.append(
            [
                self.robot.get_full_state(),
                [h.get_full_state() for h in self.humans],
                [h.id for h in self.humans],
            ]
        )
        return result

    def step(self, action, update=True):
        before = self.robot.get_position()
        end = self.robot.compute_position(action, self.time_step)
        human_starts = [h.get_position() for h in self.humans]
        spawn_positions = [h.get_start_position() for h in self.humans]
        result = super().step(action, update=update)
        state, humans, reward, done, info = result
        wall_collision = (
            self.wall_distance.swept_clearance(before, end) <= self.robot.radius
        )
        if wall_collision:
            reward, done, info = self.collision_penalty, True, Collision()
            if update:
                self.rewards[-1] = reward
        if update:
            self.wall_collision = wall_collision
            for start, spawn, human in zip(human_starts, spawn_positions, self.humans):
                if human.get_start_position() != spawn:
                    # ReWACS nonstop mode respawned this pedestrian; the jump
                    # is not a physical motion segment for collision metrics.
                    continue
                self.min_human_wall_clearance = min(
                    self.min_human_wall_clearance,
                    self.wall_distance.swept_clearance(start, human.get_position())
                    - human.radius,
                )
        return state, humans, reward, done, info

    def render(self, mode="video", output_file=None, switching_list=None):
        if mode not in ("video", "traj"):
            return super().render(mode, output_file, switching_list)
        from .rendering import render_corridor

        return render_corridor(self, mode, output_file)
