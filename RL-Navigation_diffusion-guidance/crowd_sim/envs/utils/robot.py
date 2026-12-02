import numpy as np
from crowd_sim.envs.utils.agent import Agent
from crowd_sim.envs.utils.state import JointState, FullState


class Robot(Agent):
    def __init__(self, config, section):
        super().__init__(config, section)
        if self.kinematics != "holonomic":
            self.v = None
            self.w = None

    def act(self, ob):
        if self.policy is None:
            raise AttributeError("Policy attribute has to be set!")

        state = JointState(self.get_full_state(), ob)
        action = self.policy.predict(state)
        return action

    def set(
        self, px, py, gx, gy, vx, vy, theta, radius=None, v_pref=None, v=None, w=None
    ):
        self.px = px
        self.py = py
        self.sx = px
        self.sy = py
        self.gx = gx
        self.gy = gy
        self.vx = vx
        self.vy = vy
        self.theta = theta
        if radius is not None:
            self.radius = radius
        if v_pref is not None:
            self.v_pref = v_pref
        if v is not None:
            self.v = v
        if w is not None:
            self.w = w

    def get_full_state(self):
        if self.kinematics != "holonomic":
            return FullState(
                self.px,
                self.py,
                self.vx,
                self.vy,
                self.radius,
                self.gx,
                self.gy,
                self.v_pref,
                self.theta,
                self.v,
                self.w,
            )
        else:
            return FullState(
                self.px,
                self.py,
                self.vx,
                self.vy,
                self.radius,
                self.gx,
                self.gy,
                self.v_pref,
                self.theta,
            )

    def step(self, action):
        """
        Perform an action and update the state
        """
        self.check_validity(action)
        pos = self.compute_position(action, self.time_step)
        self.px, self.py = pos
        if self.kinematics == "holonomic":
            self.vx = action.vx
            self.vy = action.vy
        else:
            self.theta = (self.theta + action.r) % (2 * np.pi)
            self.vx = action.v * np.cos(self.theta)
            self.vy = action.v * np.sin(self.theta)
            self.v = action.v
            self.w = action.r
