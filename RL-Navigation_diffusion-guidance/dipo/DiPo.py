import copy
import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from utils.models import MLPGraphConvEmbeddedGaussianIntegrator

from dipo.model import MLP, Critic
from dipo.diffusion import Diffusion
from dipo.vae import VAE
from dipo.helpers import EMA
import wandb


class DiPo(object):
    def __init__(self,
                 args,
                 state_dim, 
                 action_dim, 
                 obs_dim, 
                 r_obs_dim, 
                 projection_dim,
                 memory,
                 diffusion_memory,
                 device,
                 num_steps,
                 eval=False,
                 noise=False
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
        self.policy_type = args.policy_type
        if self.policy_type == 'Diffusion':
            self.actor = Diffusion(state_dim=state_dim, action_dim=action_dim,projection_dim=projection_dim, noise_ratio=args.noise_ratio,
                                   beta_schedule=args.beta_schedule, n_timesteps=args.n_timesteps,integrator=actor_integrator).to(device)
        elif self.policy_type == 'VAE':
            self.actor = VAE(state_dim=state_dim, action_dim=action_dim, device=device).to(device)
        else:
            self.actor = MLP(state_dim=state_dim, action_dim=action_dim,integrator=actor_integrator).to(device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=args.diffusion_lr, eps=1e-5)

        self.memory = memory
        self.diffusion_memory = diffusion_memory
        self.action_gradient_steps = args.action_gradient_steps

        self.action_grad_norm = action_dim * args.ratio
        self.ac_grad_norm = args.ac_grad_norm

        self.step = 0
        self.tau = args.tau
        self.actor_target = copy.deepcopy(self.actor)
        self.update_actor_target_every = args.update_actor_target_every

        self.critic = Critic(state_dim=projection_dim, action_dim=action_dim,integrator=critic_integrator).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, eps=1e-5)

        self.action_dim = action_dim

        self.action_lr = args.action_lr
        self.num_steps = num_steps
        self.device = device
        self.noise = noise
        if not eval:
            if not self.noise:
                wandb.init(
                    # set the wandb project where this run will be logged
                    project="diffusion-online-graph-epoch",

                    # track hyperparameters and run metadata
                    config={
                    "learning_rate": 1e-4,
                    "architecture": "ConditionalUnet1D",
                    "dataset": "Crowd_sim",
                    "enviroment":"square",
                    "num_steps": num_steps,
                    }
                )
            else :
                wandb.init(
                    # set the wandb project where this run will be logged
                    project="diffusion-online-noise-graph-epoch",

                    # track hyperparameters and run metadata
                    config={
                    "learning_rate": 1e-4,
                    "architecture": "ConditionalUnet1D",
                    "dataset": "Crowd_sim",
                    "enviroment":"square",
                    "num_steps": num_steps,
                    }
                )


    def append_memory(self, state, action, reward, next_state, mask):
        self.memory.append(state, action, reward, next_state, mask)
        self.diffusion_memory.append(state, action)

    def sample_action(self, state, eval=False):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action = self.actor(state, eval).cpu().data.numpy().flatten()
        action = action.clip(-1, 1)
        return action

    # def action_gradient(self, batch_size, global_steps=global_steps,itr_num=None):
    #     states, best_actions, idxs = self.diffusion_memory.sample(batch_size)
    #     if self.noise:
    #         noise_std = 0.3 * (self.num_steps - self.step) / self.num_steps
    #         best_actions.requires_grad_(False)
    #         # ノイズを生成して `best_actions` に加える
    #         best_actions = best_actions + torch.randn_like(best_actions) * noise_std
    #         # 勾配を計算するためにrequires_gradを設定
    #         best_actions.requires_grad_(True)
    #     #print(best_actions.is_leaf)
    #     # オプティマイザを初期化する
    #     actions_optim = torch.optim.Adam([best_actions], lr=self.action_lr, eps=1e-5)


    #     for i in range(self.action_gradient_steps):
            
    #         q1, q2 = self.critic(states, best_actions)
    #         loss = -torch.min(q1, q2)

    #         actions_optim.zero_grad()
    #         wandb.log({"action_loss": loss.mean()},step=global_steps)
    #         loss.backward(torch.ones_like(loss))
    #         if self.action_grad_norm > 0:
    #             actions_grad_norms = nn.utils.clip_grad_norm_([best_actions], max_norm=self.action_grad_norm, norm_type=2)

    #         actions_optim.step()

    #         best_actions.requires_grad_(False)
    #         best_actions.clamp_(-1., 1.)

    #     best_actions = best_actions.detach()

    #     self.diffusion_memory.replace(idxs, best_actions.cpu().numpy())

    #     return states, best_actions

    def train(self, data_loader, diffusion_data_loader,  batch_size=256, global_steps=None,itr_num=None):
        #for _ in range(iterations):
        critic_cnt = 0
        actor_cnt = 0
        for states, actions, rewards, next_states, masks, done in data_loader:
            # Sample replay buffer / batch
            #states, actions, rewards, next_states, masks = self.memory.sample(batch_size)
            states = states.to(self.device)
            next_states = next_states.to(self.device)
            actions = (actions.view(batch_size,-1)).to(self.device)
            rewards = rewards.to(self.device)
            masks = masks.to(self.device)
            """ Q Training """
            current_q1, current_q2 = self.critic(states, actions)

            next_actions = self.actor_target(next_states, eval=False)
            target_q1, target_q2 = self.critic_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)

            target_q = (rewards + masks * target_q).detach()

            critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
            wandb.log({"critic_loss": critic_loss},step=global_steps)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            if self.ac_grad_norm > 0:
                critic_grad_norms = nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=self.ac_grad_norm, norm_type=2)
                # if self.step % 10 == 0:
                #     log_writer.add_scalar('Critic Grad Norm', critic_grad_norms.max().item(), self.step)
            self.critic_optimizer.step()

            """ Step Target network """
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
            if self.step % self.update_actor_target_every == 0:
                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            self.step += 1
            critic_cnt += 1
            if critic_cnt >= itr_num:
                break
        """ Policy Training """
        for states, best_actions, idxs in diffusion_data_loader:
            states = states.to(self.device)
            best_actions = best_actions.to(self.device)
            # if self.noise:
            #     noise_std = 0.3 * (self.num_steps - self.step) / self.num_steps
            #     best_actions.requires_grad_(False)
            #     # ノイズを生成して `best_actions` に加える
            #     best_actions = best_actions + torch.randn_like(best_actions) * noise_std
            #     # 勾配を計算するためにrequires_gradを設定
            #     best_actions.requires_grad_(True)
            #print(best_actions.is_leaf)
            actions_optim = torch.optim.Adam([best_actions], lr=self.action_lr, eps=1e-5)

            for i in range(self.action_gradient_steps):
                
                q1, q2 = self.critic(states, best_actions)
                loss = -torch.min(q1, q2)

                actions_optim.zero_grad()
                wandb.log({"action_loss": loss.mean()},step=global_steps)
                loss.backward(torch.ones_like(loss))
                if self.action_grad_norm > 0:
                    actions_grad_norms = nn.utils.clip_grad_norm_([best_actions], max_norm=self.action_grad_norm, norm_type=2)

                actions_optim.step()

                best_actions.requires_grad_(False)
                best_actions.clamp_(-1., 1.)

            best_actions = best_actions.detach()

            self.diffusion_memory.replace(idxs, best_actions.cpu().numpy())
            actor_loss = self.actor.loss(best_actions, states)
            wandb.log({"diffusion_loss": actor_loss},step=global_steps)
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.ac_grad_norm > 0:
                actor_grad_norms = nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.ac_grad_norm, norm_type=2)
            self.actor_optimizer.step()
            actor_cnt += 1
            if actor_cnt >= itr_num:
                break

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
            self.critic.load_state_dict(torch.load(f'{dir}/critic_{id}.pth'))
        else:
            self.actor.load_state_dict(torch.load(f'{dir}/actor.pth'))
            self.critic.load_state_dict(torch.load(f'{dir}/critic.pth'))

