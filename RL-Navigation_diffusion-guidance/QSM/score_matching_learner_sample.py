# Copyright 2022 Twitter, Inc and Zhendong Wang.
# SPDX-License-Identifier: Apache-2.0

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
#from utils.logger import logger
import random
from QSM.model import MLP
from QSM.helpers import EMA
import wandb
from tqdm import tqdm
from utils.models import MLPGraphConvEmbeddedGaussianIntegrator
import time
from torch.utils.data import DataLoader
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
class ScoreMatchingLearner(object):
    def __init__(self,
                 state_dim,
                 action_dim,
                 obs_dim,
                 r_obs_dim,
                 projection_dim,
                 max_action,
                 device,
                 beta_schedule='linear',
                 n_timesteps=100,
                 lr=1e-3,
                 eval=False,
                 random_sample=True,
                 gc=True,
                 ):
        actor_integrator = MLPGraphConvEmbeddedGaussianIntegrator(
            obs_dim=obs_dim,
            r_obs_dim=r_obs_dim,
            projection_dim=projection_dim,
            enc_hdims=[64],
        )
        self.gc = gc
        if self.gc:
            self.model = MLP(state_dim=projection_dim, action_dim=action_dim, device=device,integrator=actor_integrator)
        else:
            self.model = MLP(state_dim=state_dim, action_dim=action_dim, device=device)

        from QSM.diffusion import Diffusion
        self.actor = Diffusion(state_dim=state_dim, action_dim=action_dim, model=self.model, max_action=max_action,
                                beta_schedule=beta_schedule, n_timesteps=n_timesteps,random_sample=random_sample).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        critic_integrator = MLPGraphConvEmbeddedGaussianIntegrator(
            obs_dim=obs_dim,
            r_obs_dim=r_obs_dim,
            projection_dim=projection_dim,
            enc_hdims=[64],
        )
        self.model = MLP(state_dim=projection_dim, action_dim=action_dim, device=device,integrator=actor_integrator)

        self.actor = Diffusion(state_dim=state_dim, action_dim=action_dim, model=self.model, max_action=max_action,
                               beta_schedule=beta_schedule, n_timesteps=n_timesteps,random_sample=random_sample).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        self.critic = Critic(projection_dim, action_dim,integrator=critic_integrator).to(device)
        self.device = device
        self.n_timesteps = n_timesteps

    def sample_action(self, state, position_wall=None, eval=False, guidance=False ,input_action=None,time_scale=5):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        if guidance:
            position_wall = torch.FloatTensor(position_wall.reshape(1, -1)).to(self.device)
        if np.all(input_action != None):
            input_action = torch.FloatTensor(input_action.reshape(1,-1)).to(self.device)
        # 処理の開始時刻を取得
        start_time = time.time()

        # ここに測りたい処理を書く
        with torch.no_grad():
            if guidance:
                if np.all(input_action != None):
                    action = self.actor.sample(state,position_wall,input_action)
                else:
                    x = state[:, 0]  
                    y = state[:, 1]  
                    x = -x
                    y = -(y - 4)
                    robot_pos = torch.stack([x, y], dim=1)
                    # print(f"robot_pos{robot_pos}")
                    action = self.actor.sample(state,position_wall,robot_pos=robot_pos)
            else:
                if np.all(input_action != None):
                    action = self.actor.sample(state,cond=None,input_action=input_action,time_scale=time_scale)
                else:
                    action = self.actor.sample(state)
        if not eval:
            action = action + torch.randn_like(action) * 0.1
        action = torch.clamp(action, min=-1.0, max=1.0)
        # 処理の終了時刻を取得
        end_time = time.time()

        # 処理時間を計算
        elapsed_time = end_time - start_time
        return action.cpu().data.numpy().flatten(),elapsed_time
    def save_model(self, dir, id=None):
        if id is not None:
            torch.save(self.actor.state_dict(), f'{dir}/actor_{id}.pth')
            torch.save(self.critic.state_dict(), f'{dir}/critic_{id}.pth')
        else:
            torch.save(self.actor.state_dict(), f'{dir}/actor.pth')
            torch.save(self.critic.state_dict(), f'{dir}/critic.pth')

    def load_model(self, dir, id=None):
        if id is not None:
            self.actor.load_state_dict(torch.load(f'{dir}/actor_{id}.pth'))
        else:
            self.actor.load_state_dict(torch.load(f'{dir}/actor.pth'))


