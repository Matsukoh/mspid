import copy
import numpy as np
import math
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from dipo.model import MLP, Critic
from dipo.vae import VAE
from dipo.helpers import EMA
from dipo.Unet import ConditionalUnet1D
import wandb
import random
from diffusers.training_utils import EMAModel
from diffusers.optimization import get_scheduler


"""
def normalize_data(data, stats):
    # nomalize to [0,1]
    denominator = stats['max'] - stats['min']
    safe_denominator = np.where(denominator == 0, np.nan, denominator)

    # 正規化計算
    ndata = (data - stats['min']) / safe_denominator

    # NaNを適切に処理
    ndata = np.nan_to_num(ndata, nan=0.0)
    # normalize to [-1, 1]
    ndata = ndata * 2 - 1
    #print(ndata)
    return ndata
def unnormalize_data(ndata, stats):
    ndata = (ndata + 1) / 2
    data = ndata * (stats['max'] - stats['min']) + stats['min']
    return data
"""
class DiPo_Unet(object):
    def __init__(self,
                 args,
                 state_dim,
                 action_size,
                 memory,
                 diffusion_memory,
                 device,
                 obs_horizon,
                 action_horizon,
                 pred_horizon,
                 num_steps,
                 eval_bool=False
                 ):

        self.policy_type = args.policy_type
        if self.policy_type == 'Diffusion':
            #self.actor = Diffusion(state_dim=state_dim, action_dim=action_size, noise_ratio=args.noise_ratio,
            #                       beta_schedule=args.beta_schedule, n_timesteps=args.n_timesteps).to(device)
            self.actor = ConditionalUnet1D(input_dim=action_size,global_cond_dim=state_dim*obs_horizon).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4, weight_decay=1e-6)
        # Cosine LR schedule with linear warmup
        self.lr_scheduler = get_scheduler(
            name='cosine',
            optimizer=self.actor_optimizer,
            num_warmup_steps=500,
            num_training_steps=num_steps
        )
        self.memory = memory
        self.diffusion_memory = diffusion_memory
        self.action_gradient_steps = args.action_gradient_steps


        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        self.pred_horizon = pred_horizon

        self.action_grad_norm = action_size * args.ratio
        self.ac_grad_norm = args.ac_grad_norm

        self.step = 0
        self.tau = args.tau

        self.actor_target = copy.deepcopy(self.actor).to(device)
        self.update_actor_target_every = args.update_actor_target_every

        self.critic = Critic(state_dim, action_size).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, eps=1e-5)

        self.action_dim = action_size
        self.ema = EMAModel(
            parameters=self.actor.parameters(),
            power=0.75)
        self.action_lr = args.action_lr
        self.num_steps = num_steps
        self.device = device
        if not eval_bool:
            wandb.init(
                # set the wandb project where this run will be logged
                project="diffusion-Unet",

                # track hyperparameters and run metadata
                config={
                "learning_rate": 1e-4,
                "architecture": "ConditionalUnet1D",
                "dataset": "Crowd_sim",
                "enviroment":"square",
                "num_steps": num_steps,
                }
            )
    def append_memory(self, state, action, reward, next_state, mask,done):
        self.memory.append(state, action, reward, next_state, mask,done)
        self.diffusion_memory.append(state, action,done)


    def sample_action(self, obs_cond,noise_scheduler,random_sample=True):

        noisy_action = torch.randn((1, self.pred_horizon, 2), device=self.device)
        if random_sample == False:
            noisy_action = torch.zeros((1, self.pred_horizon, 2), device=self.device)
        naction = noisy_action
        # sample a diffusion iteration for each data point
        #noise_scheduler.set_timesteps(num_diffusion_iters)
        for k in noise_scheduler.timesteps:
            # predict noise
            noise_pred = self.actor(sample=naction,timestep=k,global_cond=obs_cond)
                # inverse diffusion step (remove noise)
            naction = noise_scheduler.step(model_output=noise_pred,timestep=k,sample=naction).prev_sample

        return naction

    def action_gradient(self, batch_size,diffusion_data):
        #states, best_actions, idxs = self.diffusion_memory.sample(batch_size)
        batch_indices, batch_data = diffusion_data.sample(batch_size)
        states = batch_data['state'].to(self.device)
        best_actions = batch_data['action'].to(self.device)
        noise_std = 0.3*(self.num_steps - self.step)/self.num_steps

        # ノイズを生成して `best_actions` に加える
        best_actions = best_actions + torch.randn_like(best_actions) * noise_std
        #best_actions = torch.randn_like(best_actions)
        for ii in range(self.obs_horizon):
            for i in range(self.action_gradient_steps):
                actions_optim = torch.optim.Adam([best_actions[:,ii,:]], lr=self.action_lr, eps=1e-5)
                best_actions[:,ii,:].requires_grad_(True)
                q1, q2 = self.critic(states[:,ii,:], best_actions[:,ii,:])
                loss = -torch.min(q1, q2)

                actions_optim.zero_grad()
                #wandb.log({"action_loss": loss})
                loss.backward(torch.ones_like(loss))
                actions_optim.step()
                best_actions[:,ii,:].requires_grad_(False)
                best_actions[:,ii,:].clamp_(-1., 1.)

        # if self.step % 10 == 0:
        #     log_writer.add_scalar('Action Grad Norm', actions_grad_norms.max().item(), self.step)
        
        diffusion_data.replace(batch_indices, best_actions.cpu().numpy())
        
        return states, best_actions

    def train(self, nbatch,noise_scheduler,diffusion_data):
        
            # Sample replay buffer / batch
        states = nbatch['state'].to(self.device)
        actions = nbatch['action'].to(self.device)
        batch_size = states.shape[0]
        #print(batch_size)
        #print(states.shape,actions.shape)
        #print(type(actions))
        next_state = nbatch['next_state'].to(self.device)
        rewards = nbatch['reward'].to(self.device)
        masks = nbatch['mask'].to(self.device)
            #print(rewards.shape,masks.shape)
        obs_cond = states[:,:self.obs_horizon,:]
            #print(obs_cond)
        obs_cond = obs_cond.flatten(start_dim=1)
        
        """ Q Training """
        for ii in range(self.obs_horizon):
            current_q1, current_q2 = self.critic(states[:,ii,:], actions[:,self.obs_horizon - 1 + ii,:])
            next_actions = torch.randn((batch_size, self.pred_horizon, 2), device=self.device)
            # sample a diffusion iteration for each data point
            #noise_scheduler.set_timesteps(num_diffusion_iters)
            for k in noise_scheduler.timesteps:
            # predict noise
                noise_pred = self.actor_target(sample=next_actions,timestep=k,global_cond=obs_cond)
                # inverse diffusion step (remove noise)
                next_actions = noise_scheduler.step(model_output=noise_pred,timestep=k,sample=next_actions).prev_sample
            target_q1, target_q2 = self.critic_target(next_state[:,ii,:],next_actions[:,ii,:])
            target_q = torch.min(target_q1, target_q2)
            target_q = (rewards[:,ii,:] + masks[:,ii,:] * target_q).detach()
            critic_loss = nn.functional.mse_loss(current_q1, target_q) + nn.functional.mse_loss(current_q2, target_q)
            wandb.log({"critic_loss": critic_loss})
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
        """ Policy Training """
        states, best_actions = self.action_gradient(batch_size,diffusion_data)
        obs_cond = states[:,:self.obs_horizon,:]
        obs_cond = obs_cond.flatten(start_dim=1)
        noise = torch.randn(best_actions.shape, device=self.device)
        # sample a diffusion iteration for each data point
        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps,
            (best_actions.shape[0],), device=self.device
        ).long()
        noisy_actions = noise_scheduler.add_noise(best_actions, noise, timesteps)
        
        #noise_pred = #noise_pred_net(noisy_actions,timesteps, global_cond=obs_cond)
        noise_pred = self.actor(noisy_actions,timesteps, global_cond=obs_cond)
        actor_loss = nn.functional.mse_loss(noise_pred, noise)

        wandb.log({"diffusion_loss": actor_loss})
        actor_loss.backward()
            #if self.ac_grad_norm > 0:
                #actor_grad_norms = nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.ac_grad_norm, norm_type=2)
                # if self.step % 10 == 0:
                #     log_writer.add_scalar('Actor Grad Norm', actor_grad_norms.max().item(), self.step)
        self.actor_optimizer.step()
        self.actor_optimizer.zero_grad()
        self.lr_scheduler.step()
        self.ema.step(self.actor.parameters())

        """ Step Target network """
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        if self.step % self.update_actor_target_every == 0:
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        self.step += 1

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

