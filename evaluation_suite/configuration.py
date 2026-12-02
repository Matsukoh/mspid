"""Restore saved experiment settings, then apply only explicit overrides."""

from dataclasses import dataclass, field
import copy
import hashlib
import json
from pathlib import Path
import re

import torch
import yaml

from socialnav.checkpoints import (
    load_evaluation_config,
    merge_config_overrides,
    read_config,
    resolve_checkpoint,
)


@dataclass
class ModelRun:
    label: str
    algorithm: str
    run_path: str
    checkpoint: str = "model_best.pth"
    config_path: str | None = None
    overrides: dict = field(default_factory=dict)
    group: str | None = None

    def __post_init__(self):
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.label
        ) or self.label in (".", ".."):
            raise ValueError(
                "Model labels must be safe directory names (letters, digits, _, -, .)"
            )
        self.algorithm = self.algorithm.lower()
        self.group = self.algorithm if self.group is None else self.group
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.group):
            raise ValueError("Group names must be safe directory/series names")
        if not isinstance(self.overrides, dict):
            raise ValueError("Model overrides must be a mapping")


def parse_model(text):
    left, separator, path = text.partition("=")
    if not separator or not path:
        raise ValueError("--model expects [LABEL:]ALGORITHM=RUN_PATH")
    label, colon, algorithm = left.partition(":")
    return ModelRun(label, algorithm if colon else label, path)


def parse_assignment(text):
    key, separator, value = text.partition("=")
    if not separator:
        raise ValueError("Overrides must use section.field=VALUE")
    parts = [part.replace("-", "_") for part in key.split(".")]
    if len(parts) < 2 or any(not part or part.startswith("_") for part in parts):
        raise ValueError(
            "Overrides need a public dotted path, e.g. sim.square_width=10"
        )
    result = yaml.safe_load(value)
    for part in reversed(parts):
        result = {part: result}
    return result


def expand_model_group(values, reserved_labels=None):
    if len(values) < 2:
        raise ValueError("--model-group expects [GROUP:]ALGORITHM PATH [PATH ...]")
    first, colon, algorithm = values[0].partition(":")
    group, algorithm = (
        (first if colon else first.lower()),
        algorithm if colon else first,
    )
    reserved = set(reserved_labels or ())
    models = []
    for path in values[1:]:
        index = 1
        while f"{group}__run{index:03d}" in reserved:
            index += 1
        label = f"{group}__run{index:03d}"
        reserved.add(label)
        models.append(ModelRun(label, algorithm, path, group=group))
    return models


def manifest_models(path, reserved_labels=None):
    path = Path(path).expanduser().resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or not data or set(data) - {"models", "groups"}:
        raise ValueError("Manifest must contain models and/or groups lists")
    if any(not isinstance(data.get(key, []), list) for key in ("models", "groups")):
        raise ValueError("Manifest models/groups must be lists")
    models = [ModelRun(**row) for row in data.get("models", [])]
    reserved = set(reserved_labels or ()) | {m.label for m in models}
    for entry in data.get("groups", []):
        if not isinstance(entry, dict) or set(entry) - {
            "group",
            "algorithm",
            "runs",
            "checkpoint",
            "config_path",
            "overrides",
        }:
            raise ValueError("Invalid group entry in manifest")
        algorithm = entry["algorithm"]
        group = entry.get("group", algorithm.lower())
        runs = entry.get("runs")
        if not isinstance(runs, list) or not runs:
            raise ValueError("Each group requires a nonempty runs list")
        for run in runs:
            run = {"run_path": run} if isinstance(run, str) else dict(run)
            prototype = expand_model_group(
                [f"{group}:{algorithm}", run["run_path"]], reserved
            )[0]
            label = run.pop("label", prototype.label)
            if set(run) - {"run_path", "checkpoint", "config_path", "overrides"}:
                raise ValueError("Invalid run fields in group manifest")
            overrides = merge_config_overrides(
                entry.get("overrides", {}), run.pop("overrides", {})
            )
            options = {
                key: entry[key] for key in ("checkpoint", "config_path") if key in entry
            }
            options.update(run)
            model = ModelRun(
                label, algorithm, group=group, overrides=overrides, **options
            )
            reserved.add(label)
            models.append(model)
    for model in models:
        for name in ("run_path", "config_path"):
            value = getattr(model, name)
            if value is not None:
                candidate = Path(value).expanduser()
                setattr(
                    model,
                    name,
                    str(
                        candidate
                        if candidate.is_absolute()
                        else path.parent / candidate
                    ),
                )
    return models


def saved_configuration(checkpoint, checkpoint_path, config_path=None):
    if config_path:
        return read_config(config_path), str(Path(config_path).expanduser().resolve())
    if "config" in checkpoint:
        return copy.deepcopy(checkpoint["config"]), "checkpoint.config"
    for directory in (checkpoint_path.parent, checkpoint_path.parent.parent):
        for filename in ("config.json", "config.yaml", "config.yml"):
            path = directory / filename
            if path.is_file():
                return read_config(path), str(path)
    raise FileNotFoundError(
        "Training config missing; supply a model config_path or --config-path"
    )


def restore_run(model, spec, shared_overrides=None):
    path = resolve_checkpoint(model.run_path, model.checkpoint)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved, source = saved_configuration(checkpoint, path, model.config_path)
    if not isinstance(saved, dict):
        raise ValueError("Saved configuration must be a mapping")
    overrides = merge_config_overrides(shared_overrides or {}, model.overrides)
    config_type = spec.config_class()
    # model_construct bypasses BaseSettings' ambient CLI, .env and environment
    # sources. Nested models are still validated by the established loader.
    cli = config_type.model_construct()
    saved_algorithm = checkpoint.get(
        "algorithm", saved.get("train", {}).get("training_alg")
    )
    if saved_algorithm != cli.train.training_alg:
        raise ValueError(
            f"Algorithm mismatch: expected {cli.train.training_alg}, checkpoint/config uses {saved_algorithm}"
        )
    evaluation = merge_config_overrides(
        saved.get("eval", {}), overrides.get("eval", {})
    )
    evaluation.update(run_path=str(path), checkpoint=model.checkpoint, config_path=None)
    cli.eval = config_type.model_fields["eval"].annotation.model_validate(evaluation)
    cfg = load_evaluation_config(
        cli, config_type, {**checkpoint, "config": saved}, path, cli_overrides=overrides
    )
    return cfg, checkpoint, path, source, overrides


def checkpoint_training_seed(checkpoint):
    config = checkpoint.get("config")
    train = config.get("train", {}) if isinstance(config, dict) else {}
    return train.get("random_seed") if isinstance(train, dict) else None


def environment_signature(cfg):
    """Policy input encoding may differ; physical simulation/rewards must match."""
    data = cfg.model_dump()
    signature = {name: data[name] for name in ("reward", "humans", "robot")}
    signature["env"] = {
        key: data["env"][key]
        for key in (
            "time_limit",
            "time_step",
            "randomize_attributes",
            "robot_sensor_range",
        )
    }
    signature["sim"] = {
        key: data["sim"][key]
        for key in (
            "test_scenario",
            "human_num",
            "circle_radius",
            "square_width",
            "nonstop_human",
            "centralized_planning",
        )
    }
    return signature


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
