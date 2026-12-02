"""Reuse action-independent GAT/time features during Langevin sampling."""

import torch
from torch.func import grad

from nclql.models import AnnealedLangevinDynamics


def critic_heads(critic, features, actions, time_features):
    """Exactly the existing SocialNoiseConditionedCritic heads and normalization.

    The original uses final_layer1 for BOTH branches. Keep that behavior for
    numerical/checkpoint compatibility rather than silently changing the model.
    """
    data = torch.cat((features, actions, time_features), -1)
    phi1, phi2 = critic.net1(data), critic.net2(data)
    phi1 = phi1 / (phi1.norm(dim=-1, keepdim=True) + 1e-8)
    phi2 = phi2 / (phi2.norm(dim=-1, keepdim=True) + 1e-8)
    return critic.final_layer1(phi1), critic.final_layer1(phi2)


def require_cacheable(critic):
    # Cache reuse is equivalent only for deterministic, per-sample encoders.
    for module in critic.modules():
        if isinstance(
            module,
            (
                torch.nn.modules.dropout._DropoutNd,
                torch.nn.modules.batchnorm._BatchNorm,
            ),
        ):
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) or module.p:
                raise ValueError(
                    "Cached NC-LQL requires an encoder without dropout or batch normalization"
                )
        if getattr(module, "dropout_rate", 0):
            raise ValueError("Cached NC-LQL requires dropout_rate=0")


class CachedAnnealedLangevinDynamics(AnnealedLangevinDynamics):
    """Same state_dict and stochastic update; cache is local to each sample call."""

    def __init__(self, *args, compile_step=False, compile_backend="inductor", **kwargs):
        super().__init__(*args, **kwargs)
        if self.L < 2 or self.T < 1:
            raise ValueError("NC-LQL training requires L >= 2 and T >= 1")
        require_cacheable(self.model)
        # Compile just the repeated gradient step, not the unrolled L*T sampler.
        self._action_gradient = grad(self._encoded_energy, argnums=0)
        if compile_step:
            self._action_gradient = torch.compile(
                self._action_gradient,
                backend=compile_backend,
                fullgraph=True,
                dynamic=False,
            )

    def _encoded_energy(self, action, features, time_features):
        q1, q2 = critic_heads(self.model, features, action, time_features)
        return (q1 + q2).sum()

    @torch.no_grad()
    def forward(self, obs, shape, device=None, dtype=None):
        features = (
            self.model.aggregator(*obs) if self.model.aggregator is not None else obs
        )
        return self.sample_encoded(features, shape, device=device, dtype=dtype)

    @torch.no_grad()
    def sample_encoded(self, features, shape, device=None, dtype=None):
        if (
            len(shape) != 2
            or shape[0] != features.shape[0]
            or shape[1] != self.act_dim
            or min(shape) <= 0
        ):
            raise ValueError("Expected sample shape (observation batch size, act_dim)")
        device = torch.device(device) if device is not None else self.act_min.device
        dtype = dtype or self.act_min.dtype
        if device != self.act_min.device or not dtype.is_floating_point:
            raise ValueError(
                "Sampler device must match model and dtype must be floating point"
            )
        features = features.detach()
        x = torch.rand(shape, device=device) * self.act_ranges + self.act_min
        # Keep random draws in the same order as the original implementation.
        for level, sigma in enumerate(self.sigmas):
            indices = torch.full((1,), level, device=device, dtype=torch.long)
            time_features = self.model.time_mlp(indices).expand(shape[0], -1).detach()
            step_size = self.step_lr * (sigma / self.sigmas[-1]).square()
            drift, noise_scale = 0.5 * step_size * self.w, step_size.sqrt()
            for _ in range(self.T):
                with torch.enable_grad():
                    gradient = self._action_gradient(
                        x, features, time_features
                    ).detach()
                if self.q_grad_norm:
                    gradient = gradient / (
                        torch.linalg.vector_norm(gradient, dim=-1, keepdim=True) + 1e-8
                    )
                noise = torch.randn(shape, device=device, dtype=dtype)
                x = torch.maximum(
                    torch.minimum(
                        x + drift * gradient + noise_scale * noise, self.act_max
                    ),
                    self.act_min,
                )
        return x.detach()
