import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qvpo.helpers import SinusoidalPosEmb, init_weights

def weighted_mse_loss(input, target, weight):
    return torch.sum(weight * (input - target) ** 2)
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256,integrator=None):
        super(Critic, self).__init__()
        self.integrator = integrator
        self.q1_model = nn.Sequential(nn.Linear(state_dim + action_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, 1))

        self.q2_model = nn.Sequential(nn.Linear(state_dim + action_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, 1))

    def forward(self, state, action):
        if self.integrator != None:
            obs = state[:,5:]
            r_obs = state[:,:5]
            state = self.integrator(obs,r_obs)
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x), self.q2_model(x)

    def q1(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x)

    def q_min(self, state, action):
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)


# class Model(nn.Module):
#     def __init__(self, state_dim, action_dim, hidden_size=256, time_dim=32):
#         super(Model, self).__init__()

#         self.time_mlp = nn.Sequential(
#             SinusoidalPosEmb(time_dim),
#             nn.Linear(time_dim, hidden_size),
#             nn.Mish(),
#             nn.Linear(hidden_size, time_dim),
#         )

#         input_dim = state_dim + action_dim + time_dim
#         self.layer = nn.Sequential(nn.Linear(input_dim, hidden_size),
#                                        nn.Mish(),
#                                        nn.Linear(hidden_size, hidden_size),
#                                        nn.Mish(),
#                                        nn.Linear(hidden_size, hidden_size),
#                                        nn.Mish(),
#                                        nn.Linear(hidden_size, action_dim))
#         self.apply(init_weights)
        

#     def forward(self, x, time, state):

#         t = self.time_mlp(time)
#         out = torch.cat([x, t, state], dim=-1)
#         out = self.layer(out)

#         return out
class Model(nn.Module):
    """
    MLP Model
    """
    def __init__(self,
                 state_dim,
                 action_dim,
                 device,
                 integrator=None,
                 t_dim=16):

        super(Model, self).__init__()
        self.device = device
        self.integrator = integrator

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(t_dim),
            nn.Linear(t_dim, t_dim * 2),
            nn.Mish(),
            nn.Linear(t_dim * 2, t_dim),
        )

        input_dim = state_dim + action_dim + t_dim
        self.mid_layer = nn.Sequential(nn.Linear(input_dim, 256),
                                       nn.Mish(),
                                       nn.Linear(256, 256),
                                       nn.Mish(),
                                       nn.Linear(256, 256),
                                       nn.Mish())

        self.final_layer = nn.Linear(256, action_dim)

    def forward(self, x, time, state):
        if self.integrator != None:
            obs = state[:,5:]
            r_obs = state[:,:5]
            state = self.integrator(obs,r_obs)
        t = self.time_mlp(time)
        x = torch.cat([x, t, state], dim=1)
        x = self.mid_layer(x)

        return self.final_layer(x)

class MLP(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=256):
        super(MLP, self).__init__()

        input_dim = state_dim
        self.mid_layer = nn.Sequential(nn.Linear(input_dim, hidden_size),
                                       nn.Mish(),
                                       nn.Linear(hidden_size, hidden_size),
                                       nn.Mish(),
                                       nn.Linear(hidden_size, hidden_size),
                                       nn.Mish())
        
        self.final_layer = nn.Linear(hidden_size, action_dim)

        self.apply(init_weights)

    def forward(self, state, eval=False, q_func=None):
        out = self.mid_layer(state)
        out = self.final_layer(out)

        if not eval:
            out += torch.randn_like(out) * 0.1

        return out

    def loss(self, action, state, weights=1.0):
        return weighted_mse_loss(self.forward(state), action, weights)

    def sample_n(self, state, times=32, chosen=1, q_func=None):
        raise NotImplemented