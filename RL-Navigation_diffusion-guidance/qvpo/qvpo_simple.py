import copy
import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from qvpo.model import MLP, Critic,Model
from qvpo.diffusion import Diffusion
from qvpo.vae import VAE
from qvpo.helpers import EMA
from qvpo.q_transform import *
import os
import wandb
from utils.models import MLPGraphConvEmbeddedGaussianIntegrator


class QVPO(object):
    def __init__(self,
                 args,
                 state_dim,
                 action_dim,
                 obs_dim,
                 r_obs_dim,
                 projection_dim,
                 device,
                 n_timesteps,
                 eval=False,
                 ):
        actor_integrator = MLPGraphConvEmbeddedGaussianIntegrator(
            obs_dim=obs_dim,
            r_obs_dim=r_obs_dim,
            projection_dim=projection_dim,
            enc_hdims=[64],
        )
        critic_integrator = MLPGraphConvEmbeddedGaussianIntegrator(
            obs_dim=obs_dim,
            r_obs_dim=r_obs_dim,
            projection_dim=projection_dim,
            enc_hdims=[64],
        )
        self.model = Model(state_dim=projection_dim, action_dim=action_dim, device=device,integrator=actor_integrator)
        self.actor = Diffusion(state_dim=state_dim, action_dim=action_dim,model=self.model, noise_ratio=args.noise_ratio,
                                beta_schedule=args.beta_schedule, n_timesteps=n_timesteps, behavior_sample=args.behavior_sample,
                                eval_sample=args.eval_sample, deterministic=args.deterministic,device=device).to(device)
        self.running_q_std = 1.0
        self.running_q_mean = 0.0




        self.step = 0
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_target.behavior_sample = args.target_sample
        self.update_actor_target_every = args.update_actor_target_every

        self.critic = Critic(projection_dim, action_dim,integrator=critic_integrator).to(device)

        self.action_dim = action_dim


        self.device = device
        if not eval: 
            wandb.init(
            # set the wandb project where this run will be logged
                project="QVPO-graph-epoch",
                config={
                "learning_rate": lr,
                "architecture": "MLP",
                "dataset": "Crowd_sim",
                "enviroment":"circle_crossing",
                "num_steps": n_timesteps,
                }
            )

    def sample_action(self, state, eval=False):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)

        normal = False
        if not eval:
            normal = True

        action = self.actor(state, eval, q_func=self.critic, normal=normal).cpu().data.numpy().flatten()
        action = action.clip(-1, 1)
        # action = action * self.action_scale + self.action_bias
        return action

    def save_model(self, dir, id=None):
        if not os.path.exists(dir):
            os.mkdir(dir)
        if id is not None:
            torch.save(self.actor.state_dict(), f'{dir}/actor_{id}.pth')
            torch.save(self.critic.state_dict(), f'{dir}/critic_{id}.pth')

        else:
            torch.save(self.actor.state_dict(), f'{dir}/actor.pth')
            torch.save(self.critic.state_dict(), f'{dir}/critic.pth')


    def load_model(self, dir, id=None):
        if id is not None:
            self.actor.load_state_dict(torch.load(f'{dir}/actor_{id}.pth', map_location=self.device))
            self.critic.load_state_dict(torch.load(f'{dir}/critic_{id}.pth', map_location=self.device))

        else:
            self.actor.load_state_dict(torch.load(f'{dir}/actor.pth', map_location=self.device))
            self.critic.load_state_dict(torch.load(f'{dir}/critic.pth', map_location=self.device))

    def get_policy(self, states, times):
        batch_size = states.shape[0]
        states = states.unsqueeze(1).repeat(1, times, 1).view(times*batch_size, -1)
        actions = self.actor(states, eval=False, normal=True)
        return actions

    def get_value(self, states, actions):
        action_shape = actions.shape[0]
        state_shape = states.shape[0]
        rep = int(action_shape / state_shape)
        states = states.unsqueeze(1).repeat(1, rep, 1).view(rep*state_shape, -1)
        q1, q2 = self.critic(states, actions)
        return q1.view(state_shape, rep, 1), q2.view(state_shape, rep, 1)
