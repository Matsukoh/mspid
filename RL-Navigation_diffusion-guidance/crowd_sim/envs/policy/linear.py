import numpy as np
from crowd_sim.envs.policy.policy import Policy
from crowd_sim.envs.utils.action import ActionXY


class Linear(Policy):
    def __init__(self):
        super().__init__()
        self.trainable = False
        self.kinematics = 'holonomic'
        self.multiagent_training = True

    def configure(self, config):
        assert True

    def predict(self, state):
        vx = []
        vy = []
        for i, self_state in enumerate(state):
            #self_state = state.self_state
            theta = np.arctan2(self_state.gy-self_state.py, self_state.gx-self_state.px)
            vx.append(np.cos(theta) * self_state.v_pref)
            vy.append(np.sin(theta) * self_state.v_pref)
        actions = [ActionXY(vx[j], vy[j]) for j in range(len(state))]
        return actions
