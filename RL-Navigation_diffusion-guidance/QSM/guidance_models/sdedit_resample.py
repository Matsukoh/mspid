# Copyright 2022 Twitter, Inc and Zhendong Wang.
# SPDX-License-Identifier: Apache-2.0

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from QSM.helpers import (cosine_beta_schedule,
                            linear_beta_schedule,
                            vp_beta_schedule,
                            extract,
                            Losses)
#from utils.utils import Progress, Silent
# def somooth_compute_cost(vector, noisy_actions):
#     guide = vector - noisy_actions
#     return guide
def somooth_compute_cost(vector, noisy_actions, max_cost=10):
    if not noisy_actions.requires_grad:
        noisy_actions = noisy_actions.clone().requires_grad_(True)

    cost = torch.sum((vector - noisy_actions) ** 2)

    grad = torch.autograd.grad([cost.sum()], noisy_actions)[0]
    cost_gradient = -grad * max_cost

    return cost_gradient
class Progress:

	def __init__(self, total, name='Progress', ncol=3, max_length=20, indent=0, line_width=100, speed_update_freq=100):
		self.total = total
		self.name = name
		self.ncol = ncol
		self.max_length = max_length
		self.indent = indent
		self.line_width = line_width
		self._speed_update_freq = speed_update_freq

		self._step = 0
		self._prev_line = '\033[F'
		self._clear_line = ' ' * self.line_width

		self._pbar_size = self.ncol * self.max_length
		self._complete_pbar = '#' * self._pbar_size
		self._incomplete_pbar = ' ' * self._pbar_size

		self.lines = ['']
		self.fraction = '{} / {}'.format(0, self.total)

		self.resume()

	def update(self, description, n=1):
		self._step += n
		if self._step % self._speed_update_freq == 0:
			self._time0 = time.time()
			self._step0 = self._step
		self.set_description(description)

	def resume(self):
		self._skip_lines = 1
		print('\n', end='')
		self._time0 = time.time()
		self._step0 = self._step

	def pause(self):
		self._clear()
		self._skip_lines = 1

	def set_description(self, params=[]):

		if type(params) == dict:
			params = sorted([
				(key, val)
				for key, val in params.items()
			])

		############
		# Position #
		############
		self._clear()

		###########
		# Percent #
		###########
		percent, fraction = self._format_percent(self._step, self.total)
		self.fraction = fraction

		#########
		# Speed #
		#########
		speed = self._format_speed(self._step)

		##########
		# Params #
		##########
		num_params = len(params)
		nrow = math.ceil(num_params / self.ncol)
		params_split = self._chunk(params, self.ncol)
		params_string, lines = self._format(params_split)
		self.lines = lines

		description = '{} | {}{}'.format(percent, speed, params_string)
		print(description)
		self._skip_lines = nrow + 1

	def append_description(self, descr):
		self.lines.append(descr)

	def _clear(self):
		position = self._prev_line * self._skip_lines
		empty = '\n'.join([self._clear_line for _ in range(self._skip_lines)])
		print(position, end='')
		print(empty)
		print(position, end='')

	def _format_percent(self, n, total):
		if total:
			percent = n / float(total)

			complete_entries = int(percent * self._pbar_size)
			incomplete_entries = self._pbar_size - complete_entries

			pbar = self._complete_pbar[:complete_entries] + self._incomplete_pbar[:incomplete_entries]
			fraction = '{} / {}'.format(n, total)
			string = '{} [{}] {:3d}%'.format(fraction, pbar, int(percent * 100))
		else:
			fraction = '{}'.format(n)
			string = '{} iterations'.format(n)
		return string, fraction

	def _format_speed(self, n):
		num_steps = n - self._step0
		t = time.time() - self._time0
		speed = num_steps / t
		string = '{:.1f} Hz'.format(speed)
		if num_steps > 0:
			self._speed = string
		return string

	def _chunk(self, l, n):
		return [l[i:i + n] for i in range(0, len(l), n)]

	def _format(self, chunks):
		lines = [self._format_chunk(chunk) for chunk in chunks]
		lines.insert(0, '')
		padding = '\n' + ' ' * self.indent
		string = padding.join(lines)
		return string, lines

	def _format_chunk(self, chunk):
		line = ' | '.join([self._format_param(param) for param in chunk])
		return line

	def _format_param(self, param):
		k, v = param
		return '{} : {}'.format(k, v)[:self.max_length]

	def stamp(self):
		if self.lines != ['']:
			params = ' | '.join(self.lines)
			string = '[ {} ] {}{} | {}'.format(self.name, self.fraction, params, self._speed)
			self._clear()
			print(string, end='\n')
			self._skip_lines = 1
		else:
			self._clear()
			self._skip_lines = 0

	def close(self):
		self.pause()


class Silent:

	def __init__(self, *args, **kwargs):
		pass

	def __getattr__(self, attr):
		return lambda *args: None
class SDEdit(nn.Module):
    def __init__(self, state_dim, action_dim, model, max_action,
                 beta_schedule='linear', n_timesteps=100,
                 loss_type='l2', clip_denoised=True, predict_epsilon=True,random_sample=True):
        super(SDEdit, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.model = model
        self.random_sample = random_sample
        if beta_schedule == 'linear':
            betas = linear_beta_schedule(n_timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(n_timesteps)
        elif beta_schedule == 'vp':
            betas = vp_beta_schedule(n_timesteps)

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

        ## log calculation clipped because the posterior variance
        ## is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped',
                             torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
                             betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))

        self.loss_fn = Losses[loss_type]()

    # ------------------------------------------ sampling ------------------------------------------#

    def predict_start_from_noise(self, x_t, t, noise):
        '''
            if self.predict_epsilon, model output is (scaled) noise;
            otherwise, model predicts x0 directly
        '''
        if self.predict_epsilon:
            return (
                    extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                    extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
                extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, s,time_scale=None):
        x_recon = self.predict_start_from_noise(x, t=t, noise=self.model(x, t, s))
        if self.clip_denoised:
            x_recon.clamp_(-self.max_action, self.max_action)
        else:
            assert RuntimeError()

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    # @torch.no_grad()
    def p_sample(self, x, t, s,time_scale=None):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, s=s,time_scale=time_scale)
        noise = torch.randn_like(x)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise *0.2 * self.random_sample
    # @torch.no_grad()
    def n_step_guided_p_sample(self, x, t, s, cond, scale=0.5, n_guide_steps=1, scale_grad_by_std=True,):
        model_log_variance = extract(self.posterior_log_variance_clipped, t, x.shape)
        model_std = torch.exp(0.5 * model_log_variance)
        model_var = torch.exp(model_log_variance)
        guide = somooth_compute_cost(cond,x.clone())

        for _ in range(n_guide_steps):
            if scale_grad_by_std:
                guide = model_var * guide
            x = x + scale * guide
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, s=s,)

        # no noise when t == 0
        noise = torch.randn_like(x)
        noise[t == 0] = 0

        return model_mean + model_std * noise*0.2
    # @torch.no_grad()
    def p_sample_loop(self, state, shape, cond=None, input_action=None, time_scale=5, verbose=False, return_diffusion=False):
        device = self.betas.device
        batch_size = shape[0]
        x=input_action
        if return_diffusion: diffusion = [x]
        progress = Progress(self.n_timesteps) if verbose else Silent()
        resample_num = 10#int(self.n_timesteps/time_scale)
        if self.random_sample:
            if not input_action == None:
                noise=torch.randn(shape, device=device)
                t = torch.full((batch_size,), time_scale, device=device, dtype=torch.long)
                x = self.q_sample(x,t)
                # x = input_action + noise*0.3
            else:
                x = torch.randn(shape, device=device)
        if not input_action == None:
            for i in reversed(range(0,self.n_timesteps)):# time_scale)):#
                timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
                if not cond == None:
                    x = self.n_step_guided_p_sample(x,timesteps,state,cond)#n_step_guided_p_sample(x, timesteps, state, cond)
                else:
                    x = self.p_sample(x, timesteps, state,time_scale=time_scale)
                for it in range(resample_num):
                    if self.random_sample:
                        if not input_action == None:
                            noise=torch.randn(shape, device=device)
                            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
                            x = self.q_sample(x,t)
                            # x = input_action + noise*0.3
                        else:
                            x = torch.randn(shape, device=device)
                    else:
                        x = torch.zeros(shape,device=device)
                    timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
                    # print(timesteps)
                    if not cond == None:
                        x = self.n_step_guided_p_sample(x,timesteps,state,cond)#n_step_guided_p_sample(x, timesteps, state, cond)
                    else:
                        x = self.p_sample(x, timesteps, state,time_scale=time_scale)

                    if return_diffusion: diffusion.append(x)
        else:
            if self.random_sample:
                if not input_action == None:
                    noise=torch.randn(shape, device=device)
                    t = torch.full((batch_size,), i, device=device, dtype=torch.long)
                    x = self.q_sample(x,t)
                    # x = input_action + noise*0.3
                else:
                    x = torch.randn(shape, device=device)
            else:
                x = torch.zeros(shape,device=device)
            for i in reversed(range(0,time_scale)):#
                # if not input_action == None:
                #     timesteps = torch.full((batch_size,), time_scale*i/self.n_timesteps, device=device, dtype=torch.long)
                # else:
                timesteps = torch.full((batch_size,), i, device=device, dtype=torch.long)
                # print(timesteps)
                if not cond == None:
                    x = self.n_step_guided_p_sample(x, timesteps, state, cond)
                else:
                    x = self.p_sample(x, timesteps, state,time_scale=time_scale)
                progress.update({'t': i})
        x0=x        
                    # if return_diffusion: diffusion.append(x)
        progress.close()
        # print("loss",torch.mean(x - input_action))
        if return_diffusion:
            return x, torch.stack(diffusion, dim=1)
        else:
            return x

    # @torch.no_grad()
    def sample(self, state, *args, **kwargs):
        batch_size = state.shape[0]
        shape = (batch_size, self.action_dim)
        action = self.p_sample_loop(state, shape, *args, **kwargs)
        return action.clamp_(-self.max_action, self.max_action)

    # ------------------------------------------ training ------------------------------------------#

    def q_sample(self, x_start, t, noise=None,noise_level=1.0):
        if noise is None:
            noise = torch.randn_like(x_start) * noise_level

        sample = (
                extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

        return sample

    def p_losses(self, x_start, state, t, x_noisy ,weights=1.0):
        #noise = torch.randn_like(x_start)

        #x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        x_recon = self.model(x_noisy, t, state)


        #if self.predict_epsilon:
        #    loss = self.loss_fn(x_recon, noise, weights)
        #else:
        loss = self.loss_fn(x_recon, x_start, weights)

        return loss

    def loss(self, x, state, weights=1.0):
        batch_size = len(x)
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        return self.p_losses(x, state, t, weights)

    def forward(self, state, *args, **kwargs):
        return self.sample(state, *args, **kwargs)

