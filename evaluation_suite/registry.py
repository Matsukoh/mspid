"""Algorithm adapters: extending the suite does not require editing its runner."""

from dataclasses import dataclass
import importlib
from typing import Callable


def import_symbol(path):
    module, separator, name = path.partition(":")
    if not separator:
        raise ValueError("Import paths must use module:attribute syntax")
    value = importlib.import_module(module)
    for component in name.split("."):
        value = getattr(value, component)
    return value


def default_sample(policy, observations, shape):
    return policy.sample(observations, shape=shape)


@dataclass(frozen=True)
class AlgorithmSpec:
    key: str
    config_type: str | type
    builder: Callable
    sampler: Callable = default_sample
    observation_builder: Callable | None = None

    def config_class(self):
        return (
            import_symbol(self.config_type)
            if isinstance(self.config_type, str)
            else self.config_type
        )


class AlgorithmRegistry:
    def __init__(self):
        self._algorithms = {}

    def register(
        self,
        key,
        *,
        config_type,
        builder,
        sampler=default_sample,
        observation_builder=None,
    ):
        key = key.lower()
        if not key or key in self._algorithms:
            raise ValueError(f"Algorithm is empty or already registered: {key!r}")
        self._algorithms[key] = AlgorithmSpec(
            key, config_type, builder, sampler, observation_builder
        )

    def get(self, key):
        try:
            return self._algorithms[key.lower()]
        except KeyError:
            raise ValueError(
                f"Unknown algorithm {key!r}; available: {', '.join(self.keys())}"
            ) from None

    def keys(self):
        return sorted(self._algorithms)

    def load_plugin(self, module):
        importlib.import_module(module).register_algorithms(self)


def build_standard_policy(cfg, checkpoint, device):
    from socialnav.checkpoints import build_evaluation_policy
    import torch

    policy = build_evaluation_policy(cfg, checkpoint, device)
    # These inference settings are not all represented by persistent buffers.
    if cfg.train.training_alg == "MSPID-BI":
        policy.uniform_z = cfg.model.uniform_z
    if cfg.train.training_alg == "MSPID-RMFlow":
        if not (0 <= policy.sigma < policy.sigma_min):
            raise ValueError("RMFlow checkpoint must satisfy 0 <= sigma < sigma_min")
        with torch.no_grad():
            policy.refinement_std.copy_(
                torch.sqrt(policy.sigma_min.square() - policy.sigma.square())
            )
    return policy


def builtin_registry():
    registry = AlgorithmRegistry()
    for key, config in {
        "nclql": "nclql",
        "lql": "lql",
        "mspid": "mspid",
        "mspid-bi": "mspid_bi",
        "mspid-rmflow": "mspid_rmflow",
        "qsm": "qsm",
        "sac": "sac",
    }.items():
        registry.register(
            key,
            config_type=f"configs.{config}_socialnav_config:TotalConfig",
            builder=build_standard_policy,
        )
    return registry
