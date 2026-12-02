import numpy as np
import random
from numba import njit
from enum import Enum
import rvo2
from crowd_sim.envs.policy.policy import Policy
from crowd_sim.envs.utils.action import ActionRot


class RobotType(Enum):
    circle = 0
    rectangle = 1


class DWA(Policy):
    def __init__(self):
        super().__init__()
        self.name = "DWA"
        self.trainable = False
        self.multiagent_training = True
        self.safety_space = 0
        self.neighbor_dist = 10
        self.max_neighbors = 10
        self.time_horizon = 5
        self.time_horizon_obst = 5
        self.radius = 0.3
        self.max_speed = 1
        self.kinematics = "non-holonomic"
        self.v_min = 0.0
        self.v_max = 1.0
        self.w_min = -40.0 * np.pi / 180.0
        self.w_max = 40.0 * np.pi / 180.0

        self.v_acc_max = 0.5
        self.w_acc_max = 40.0 * np.pi / 180.0

        self.sim = None

        # self.v_res = 0.01
        # self.w_res = 0.1
        # self.w_res = 0.1 * np.pi / 180.0
        self.v_sample_num = 3
        self.w_sample_num = 20

        self.alpha = 0.15  # cost for to-goal
        self.beta = 1.0  # cost for velocity
        self.gamma = 1.0  # cost for obstacle

        self.sim_time = 1.0
        self.robot_type = RobotType.circle

        self.robot_radius = 0.3  # [m]

        # if robot_type == RobotType.rectangle
        self.robot_width = 0.5  # [m]
        self.robot_length = 1.2  # [m]

    def configure(self, config):
        return

    def set_phase(self, phase):
        return

    def transition(self, px, py, theta, v, w):
        px += v * np.cos(theta) * self.time_step
        py += v * np.sin(theta) * self.time_step
        theta += w * self.time_step

        return px, py, theta

    def simulate_trajectory(self, current_pose, v, w):
        num_steps = int(self.sim_time / self.time_step)
        trajectory = np.array([current_pose])

        for i in range(num_steps):
            px, py, theta, vx, vy = trajectory[-1]
            # px += v * np.cos(theta) * self.time_step
            # py += v * np.sin(theta) * self.time_step
            # theta += w * self.time_step
            px, py, theta = self.transition(px, py, theta, v, w)
            trajectory = np.vstack((trajectory, np.array([[px, py, theta, v, w]])))

        return trajectory

    # @staticmethod
    # @njit
    # def __simulate_trajectory(current_pose, v, w, sim_time, time_step):
    #     num_steps = int(sim_time / time_step)
    #     trajectory = np.array([current_pose])

    #     for i in range(num_steps):
    #         px, py, theta, vx, vy = trajectory[-1]
    #         px += v * np.cos(theta) * time_step
    #         py += v * np.sin(theta) * time_step
    #         theta += w * time_step
    #         trajectory = np.vstack((trajectory, np.array([[px, py, theta, v, w]])))

    #     return trajectory
    def is_danger(self, current_pose, ob):
        ox = ob[:, 0]
        oy = ob[:, 1]
        dx = current_pose[:, 0] - ox[:, None]
        dy = current_pose[:, 1] - oy[:, None]
        r = np.hypot(dx, dy)

        if self.robot_type == RobotType.rectangle:
            yaw = current_pose[:, 2]
            rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            rot = np.transpose(rot, [2, 0, 1])
            local_ob = ob[:, None] - current_pose[:, 0:2]
            local_ob = local_ob.reshape(-1, local_ob.shape[-1])
            local_ob = np.array([local_ob @ x for x in rot])
            local_ob = local_ob.reshape(-1, local_ob.shape[-1])
            upper_check = local_ob[:, 0] <= self.robot_length / 2
            right_check = local_ob[:, 1] <= self.robot_width / 2
            bottom_check = local_ob[:, 0] >= -self.robot_length / 2
            left_check = local_ob[:, 1] >= -self.robot_width / 2
            if (
                np.logical_and(
                    np.logical_and(upper_check, right_check),
                    np.logical_and(bottom_check, left_check),
                )
            ).any():
                return True
        elif self.robot_type == RobotType.circle:
            if np.array(r <= self.robot_radius * 2).any():
                return True

        return False

    def calc_obstacle_cost(self, trajectory, ob):
        ox = ob[:, 0]
        oy = ob[:, 1]
        dx = trajectory[:, 0] - ox[:, None]
        dy = trajectory[:, 1] - oy[:, None]
        r = np.hypot(dx, dy)

        if self.robot_type == RobotType.rectangle:
            yaw = trajectory[:, 2]
            rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            rot = np.transpose(rot, [2, 0, 1])
            local_ob = ob[:, None] - trajectory[:, 0:2]
            local_ob = local_ob.reshape(-1, local_ob.shape[-1])
            local_ob = np.array([local_ob @ x for x in rot])
            local_ob = local_ob.reshape(-1, local_ob.shape[-1])
            upper_check = local_ob[:, 0] <= self.robot_length / 2
            right_check = local_ob[:, 1] <= self.robot_width / 2
            bottom_check = local_ob[:, 0] >= -self.robot_length / 2
            left_check = local_ob[:, 1] >= -self.robot_width / 2
            if (
                np.logical_and(
                    np.logical_and(upper_check, right_check),
                    np.logical_and(bottom_check, left_check),
                )
            ).any():
                return float("Inf")
        elif self.robot_type == RobotType.circle:
            if np.array(r <= self.robot_radius * 2).any():
                return float("Inf")

        min_r = np.min(r)
        return 1.0 / min_r

    def calc_to_goal_cost(self, trajectory, goal):
        dx = goal[0] - trajectory[-1, 0]
        dy = goal[1] - trajectory[-1, 1]
        diff_angle = np.arctan2(dy, dx)
        cost_angle = diff_angle - trajectory[-1, 2]
        cost = np.abs(np.arctan2(np.sin(cost_angle), np.cos(cost_angle)))
        # dist = np.linalg.norm([dx, dy])
        # cost = np.abs(dist)
        return cost

    def calc_dynamic_window(self, x):
        Vs = [self.v_min, self.v_max, self.w_min, self.w_max]

        Vd = [
            x[3] - self.v_acc_max * self.time_step,
            x[3] + self.v_acc_max * self.time_step,
            x[4] - self.w_acc_max * self.time_step,
            x[4] + self.w_acc_max * self.time_step,
        ]

        dw = [
            max(Vs[0], Vd[0]),
            min(Vs[1], Vd[1]),
            max(Vs[2], Vd[2]),
            min(Vs[3], Vd[3]),
        ]

        return dw

    def dynamic_window_approach(self, current_pose, target_pose, obstacles):
        min_cost = float("inf")
        best_cmd = [0, 0]
        best_traj = np.array([[current_pose]])
        dw = self.calc_dynamic_window(current_pose)
        # v_space = random.sample(list(np.arange(dw[0], dw[1], self.v_res)), 3)
        # w_space = random.sample(list(np.arange(dw[2], dw[3], self.w_res)), 20)
        v_space = np.random.uniform(dw[0], dw[1], self.v_sample_num)
        w_space = np.random.uniform(dw[2], dw[3], self.w_sample_num)
        # for v in np.arange(dw[0], dw[1], self.v_res):
        #     for w in np.arange(dw[2], dw[3], self.w_res):
        vv, ww = np.meshgrid(v_space, w_space)
        vv = vv.flatten()
        ww = ww.flatten()
        vvww = np.c_[vv, ww]
        for vw in vvww:
            v = vw[0]
            w = vw[1]
            trajectory = self.simulate_trajectory(current_pose, v, w)
            to_goal_cost = self.alpha * self.calc_to_goal_cost(trajectory, target_pose)
            speed_cost = self.beta * (self.v_max - trajectory[-1, 3])
            ob_cost = self.gamma * self.calc_obstacle_cost(trajectory, obstacles)

            cost = to_goal_cost + speed_cost + ob_cost
            # cost = self.calculate_cost(trajectory, target_pose, obstacles)
            if min_cost >= cost:
                min_cost = cost
                best_cmd = [v, w]
                best_traj = trajectory

            if self.is_danger(best_traj, obstacles):
                best_cmd = [0, 0]
        return best_cmd

    def predict(self, state):
        robot_state = state.robot_state
        human_states = state.human_states
        robot_pose = [
            robot_state.px,
            robot_state.py,
            robot_state.theta,
            robot_state.v,
            robot_state.w,
        ]

        target_pose = [robot_state.gx, robot_state.gy]

        obstacles = []
        for hs in human_states:
            obstacles.append([hs.px, hs.py])

        obstacles = np.array(obstacles)

        v, w = self.dynamic_window_approach(robot_pose, target_pose, obstacles)
        action = ActionRot(v, w)
        self.last_state = state

        return action
