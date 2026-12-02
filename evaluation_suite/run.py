"""Unguided evaluation sweeps: python -m evaluation_suite.run --help."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
import yaml

from socialnav.checkpoints import merge_config_overrides
from .configuration import (
    environment_signature,
    checkpoint_training_seed,
    expand_model_group,
    fingerprint,
    manifest_models,
    parse_assignment,
    parse_model,
    ModelRun,
    restore_run,
)
from .evaluator import evaluate_cell, seed_all
from .registry import builtin_registry
from .reports import save_comparisons, save_summary, write_json

SCENARIOS = (
    "circle_crossing",
    "square_crossing",
    "circle_crossing_fixed",
    "corridor",
    "monotonic",
    "alone",
)


@dataclass
class Cell:
    model: object
    spec: object
    cfg: object
    checkpoint: dict
    checkpoint_path: Path
    config_source: str
    overrides: dict
    scenario: str
    human_num: int
    episodes: int
    seed: int
    output: Path

    def description(self):
        return {
            "model": self.model.label,
            "algorithm": self.model.algorithm,
            "group": self.model.group,
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_step": self.checkpoint.get("step"),
            "checkpoint_training_seed": checkpoint_training_seed(self.checkpoint),
            "config_source": self.config_source,
            "overrides": self.overrides,
            "scenario": self.scenario,
            "human_num": self.human_num,
            "episodes": self.episodes,
            "seed": self.seed,
            "device": self.cfg.eval.device,
            "resolved_model_settings": self.cfg.model.model_dump(),
            "config_hash": fingerprint(self.cfg.model_dump(mode="json")),
            "environment_signature": environment_signature(self.cfg),
            "output": str(self.output),
        }


def resolve_device(requested):
    if requested == "auto":
        return (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return requested


def build_plan(models, registry, args, shared, output):
    cells = []
    common_seed = args.seed
    for model in models:
        spec = registry.get(model.algorithm)
        base, checkpoint, path, source, overrides = restore_run(model, spec, shared)
        if common_seed is None and len(models) > 1:
            common_seed = base.train.random_seed
        scenarios = args.scenarios or [base.sim.test_scenario]
        for scenario in scenarios:
            if scenario not in SCENARIOS:
                raise ValueError(f"Unsupported scenario: {scenario}")
            for count in args.human_counts:
                if (scenario == "alone" and count != 0) or (
                    scenario == "monotonic" and count != 1
                ):
                    raise ValueError(
                        "alone requires human count 0; monotonic requires human count 1"
                    )
                cfg = base.model_copy(deep=True)
                cfg.sim.test_scenario, cfg.sim.human_num = scenario, count
                episodes = (
                    args.episodes
                    if args.episodes is not None
                    else (cfg.eval.episodes or cfg.env.test_size)
                )
                if episodes <= 0 or cfg.env.time_step <= 0 or cfg.env.time_limit <= 0:
                    raise ValueError(
                        "episodes, time_step and time_limit must be positive"
                    )
                if cfg.env.act_dim != 2:
                    raise ValueError(
                        "This SocialNav suite supports planar ActionXY (act_dim=2)"
                    )
                seed = common_seed if common_seed is not None else cfg.train.random_seed
                cfg.train.random_seed = seed
                cfg.eval.device = resolve_device(args.device or cfg.eval.device)
                cfg.eval.episodes = episodes
                cfg.eval.render = (
                    cfg.eval.render if args.render is None else args.render
                )
                cfg.eval.render_type = args.render_type or cfg.eval.render_type
                cfg.eval.save_robot_trajs = (
                    cfg.eval.save_robot_trajs
                    if args.save_trajectories is None
                    else args.save_trajectories
                )
                if cfg.eval.render_type not in ("video", "traj"):
                    raise ValueError("render_type must be video or traj")
                cell_output = output / model.label / scenario / f"humans_{count:04d}"
                cfg.eval.output_dir = str(cell_output)
                cells.append(
                    Cell(
                        model,
                        spec,
                        cfg,
                        checkpoint,
                        path,
                        source,
                        overrides,
                        scenario,
                        count,
                        episodes,
                        seed,
                        cell_output,
                    )
                )
    return cells


def comparison_mismatches(cells):
    """Detect incomparable grids/settings before any expensive inference."""
    labels = sorted({c.model.label for c in cells})
    if len(labels) < 2:
        return []
    reference = {
        (c.scenario, c.human_num): c for c in cells if c.model.label == labels[0]
    }
    differences = []
    for label in labels[1:]:
        candidate = {
            (c.scenario, c.human_num): c for c in cells if c.model.label == label
        }
        if reference.keys() != candidate.keys():
            differences.append(
                {
                    "model": label,
                    "reason": "Different scenario/population grid; set --scenarios explicitly",
                }
            )
        for key in reference.keys() & candidate.keys():
            a, b = reference[key], candidate[key]
            if (
                environment_signature(a.cfg) != environment_signature(b.cfg)
                or a.episodes != b.episodes
            ):
                differences.append(
                    {
                        "model": label,
                        "scenario": key[0],
                        "human_num": key[1],
                        "reference_model": labels[0],
                        "reason": "Physical/reward settings or episode counts differ",
                        "reference": environment_signature(a.cfg),
                        "candidate": environment_signature(b.cfg),
                        "episode_counts": [a.episodes, b.episodes],
                    }
                )
    return differences


def validate_group_runs(cells):
    groups, paths = {}, {}
    for cell in cells:
        group = cell.model.group
        algorithm = groups.setdefault(group, cell.spec.key)
        if algorithm != cell.spec.key:
            raise ValueError(
                f"Group {group!r} mixes algorithms; use separate group names"
            )
        key = (group, str(cell.checkpoint_path.resolve()))
        previous = paths.setdefault(key, cell.model.label)
        if previous != cell.model.label:
            raise ValueError(
                f"Duplicate checkpoint in group {group!r}: {cell.checkpoint_path}. A checkpoint cannot count as two training runs"
            )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", action="append", default=[], metavar="[LABEL:]ALGORITHM=RUN_PATH"
    )
    p.add_argument(
        "--model-group",
        action="append",
        nargs="+",
        default=[],
        metavar="ITEM",
        help="[GROUP:]ALGORITHM PATH [PATH ...]; each path is a separate training run",
    )
    p.add_argument(
        "--group",
        action="append",
        default=[],
        metavar="LABEL=GROUP",
        help="Assign an existing --model label to a comparison group",
    )
    p.add_argument(
        "--group-set", action="append", default=[], metavar="GROUP:SECTION.FIELD=VALUE"
    )
    p.add_argument(
        "--algorithm", help="Single-model shortcut (also specify --run-path)"
    )
    p.add_argument(
        "--run-path", "--eval.run-path", help="Single-model checkpoint/run path"
    )
    p.add_argument(
        "--manifest",
        action="append",
        default=[],
        help="YAML/JSON model manifest (paths relative to manifest)",
    )
    p.add_argument(
        "--plugin",
        action="append",
        default=[],
        help="Python module exposing register_algorithms(registry)",
    )
    p.add_argument("--list-algorithms", action="store_true")
    p.add_argument(
        "--human-counts", "--sim.human-num", type=int, nargs="+", default=[1, 3, 5, 10]
    )
    p.add_argument(
        "--scenarios",
        "--sim.test-scenario",
        nargs="+",
        choices=SCENARIOS,
        help="Default: each model's saved test scenario",
    )
    p.add_argument("--episodes", "--eval.episodes", type=int)
    p.add_argument(
        "--seed",
        type=int,
        help="Common policy sampling seed; multiple runs default to the first checkpoint config seed",
    )
    p.add_argument(
        "--case-start", type=int, default=0, help="First ReWACS test case ID"
    )
    p.add_argument("--device", "--eval.device", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--discount", type=float, default=0.99)
    p.add_argument(
        "--checkpoint",
        "--eval.checkpoint",
        help="Override checkpoint filename for all model runs",
    )
    p.add_argument(
        "--config-path",
        "--eval.config-path",
        help="External training config for a single-model invocation",
    )
    p.add_argument("--model-config", action="append", default=[], metavar="LABEL=PATH")
    p.add_argument(
        "--override-file",
        help="Nested JSON/YAML config overrides applied to every model",
    )
    p.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE")
    p.add_argument(
        "--model-set", action="append", default=[], metavar="LABEL:SECTION.FIELD=VALUE"
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="Save population comparison plots (requires >=2 model labels)",
    )
    p.add_argument(
        "--allow-env-mismatch",
        action="store_true",
        help="Explicitly allow differing simulation/reward settings",
    )
    p.add_argument(
        "--render", "--eval.render", action=argparse.BooleanOptionalAction, default=None
    )
    p.add_argument("--render-type", "--eval.render-type", choices=("video", "traj"))
    p.add_argument(
        "--render-episodes",
        type=int,
        default=1,
        help="First N episodes to render per condition",
    )
    p.add_argument(
        "--save-trajectories",
        "--eval.save-robot-trajs",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    p.add_argument("--output-dir", "--eval.output-dir")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate/print the plan without inference or output writes",
    )
    p.add_argument("--continue-on-error", action="store_true")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    registry = builtin_registry()
    try:
        for plugin in args.plugin:
            registry.load_plugin(plugin)
        if args.list_algorithms:
            print("\n".join(registry.keys()))
            return 0
        models = [parse_model(value) for value in args.model]
        if args.algorithm or args.run_path:
            if not (args.algorithm and args.run_path):
                raise ValueError(
                    "Single-model evaluation requires both --algorithm and --run-path"
                )
            models.append(ModelRun(args.algorithm, args.algorithm, args.run_path))
        for values in args.model_group:
            models.extend(expand_model_group(values, {m.label for m in models}))
        for manifest in args.manifest:
            models.extend(manifest_models(manifest, {m.label for m in models}))
        if not models:
            raise ValueError("Supply --model or --manifest")
        labels = {model.label: model for model in models}
        if len(labels) != len(models):
            raise ValueError("Model labels must be unique; use LABEL:ALGORITHM=PATH")
        for item in args.group:
            label, sep, group = item.partition("=")
            if not sep or label not in labels or not group:
                raise ValueError("--group expects an existing LABEL=GROUP")
            labels[label].group = group
            labels[label].__post_init__()
        if args.compare and len(models) < 2:
            raise ValueError("--compare requires at least two model labels")
        if any(n < 0 for n in args.human_counts) or len(set(args.human_counts)) != len(
            args.human_counts
        ):
            raise ValueError("--human-counts must be unique nonnegative integers")
        if args.scenarios and len(set(args.scenarios)) != len(args.scenarios):
            raise ValueError("--scenarios must be unique")
        if args.episodes is not None and args.episodes <= 0:
            raise ValueError("--episodes must be positive")
        if (
            args.case_start < 0
            or args.render_episodes < 0
            or not 0 <= args.discount <= 1
        ):
            raise ValueError(
                "case-start/render-episodes must be nonnegative and discount must be in [0,1]"
            )
        if args.config_path:
            if len(models) != 1:
                raise ValueError(
                    "Use --model-config LABEL=PATH or manifest config_path for multiple models"
                )
            models[0].config_path = args.config_path
        for model in models:
            if args.checkpoint:
                model.checkpoint = args.checkpoint
        for item in args.model_config:
            label, sep, value = item.partition("=")
            if not sep or label not in labels or not value:
                raise ValueError("--model-config expects an existing LABEL=PATH")
            labels[label].config_path = value
        shared = {}
        if args.override_file:
            shared = yaml.safe_load(Path(args.override_file).expanduser().read_text())
            if not isinstance(shared, dict):
                raise ValueError("Override file must contain a nested mapping")
        for item in args.set:
            shared = merge_config_overrides(shared, parse_assignment(item))
        for item in args.group_set:
            group, sep, assignment = item.partition(":")
            selected = [model for model in models if model.group == group]
            if not sep or not selected:
                raise ValueError("--group-set must name an existing comparison group")
            override = parse_assignment(assignment)
            for model in selected:
                model.overrides = merge_config_overrides(model.overrides, override)
        for item in args.model_set:
            label, sep, assignment = item.partition(":")
            if not sep or label not in labels:
                raise ValueError("--model-set must name an existing model LABEL")
            labels[label].overrides = merge_config_overrides(
                labels[label].overrides, parse_assignment(assignment)
            )
        output = (
            Path(
                args.output_dir
                or (
                    "evaluations/baseline_sweep/"
                    + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                )
            )
            .expanduser()
            .resolve()
        )
        cells = build_plan(models, registry, args, shared, output)
        validate_group_runs(cells)
        differences = comparison_mismatches(cells)
        if differences and not args.allow_env_mismatch:
            raise ValueError(
                "Comparison environments differ. Align them with --set/--scenarios/--episodes, or explicitly pass --allow-env-mismatch. Details: "
                + str(differences)
            )
        plan = {
            "guidance": False,
            "aggregation": {
                "unit": "trained_checkpoint",
                "weighting": "equal_per_run",
                "variance_ddof": 1,
            },
            "plugins": args.plugin,
            "models": [asdict(m) for m in models],
            "case_start": args.case_start,
            "discount": args.discount,
            "environment_mismatches": differences,
            "cells": [cell.description() for cell in cells],
        }
        if args.dry_run:
            import json

            print(json.dumps(plan, indent=2, allow_nan=False))
            return 0
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output directory is not empty; choose a new --output-dir")
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "run_manifest.json", plan)
    except (ValueError, FileNotFoundError, TypeError) as exc:
        p.error(str(exc))
    rows, failures, reference_cases = [], [], {}
    expected = [
        {
            "model": cell.model.label,
            "algorithm": cell.model.algorithm,
            "group": cell.model.group,
            "scenario": cell.scenario,
            "human_num": cell.human_num,
        }
        for cell in cells
    ]
    save_summary(output, rows, expected=expected)
    print(
        f"Unguided evaluation: {len(cells)} conditions, {sum(c.episodes for c in cells)} episodes",
        flush=True,
    )
    for index, cell in enumerate(cells):
        print(
            f"[{index + 1}/{len(cells)}] {cell.model.label}: {cell.scenario}, humans={cell.human_num}",
            flush=True,
        )
        try:
            cell.output.mkdir(parents=True, exist_ok=True)
            write_json(cell.output / "config.json", cell.cfg.model_dump(mode="json"))
            seed_all(cell.seed)
            policy = cell.spec.builder(
                cell.cfg, cell.checkpoint, torch.device(cell.cfg.eval.device)
            )
            policy.eval()
            result = evaluate_cell(
                cell.cfg,
                policy,
                cell.spec,
                episodes=cell.episodes,
                seed=cell.seed,
                case_start=args.case_start,
                discount=args.discount,
                output=cell.output,
                render=cell.cfg.eval.render,
                render_type=cell.cfg.eval.render_type,
                render_episodes=args.render_episodes,
                save_trajectories=cell.cfg.eval.save_robot_trajs,
            )
            cases = [(r["case_id"], r["scene_hash"]) for r in result["episodes"]]
            key = (cell.scenario, cell.human_num)
            reference = reference_cases.setdefault(key, cases)
            paired = cases == reference
            if not paired and not args.allow_env_mismatch:
                raise ValueError(
                    "Initial states differ across models despite aligned configuration; results cannot be treated as paired"
                )
            result.update(
                model=cell.model.label,
                algorithm=cell.model.algorithm,
                group=cell.model.group,
                checkpoint=str(cell.checkpoint_path),
                scenario=cell.scenario,
                human_num=cell.human_num,
                sampling_seed=cell.seed,
                paired_initial_states=paired,
                config_hash=fingerprint(cell.cfg.model_dump(mode="json")),
            )
            write_json(cell.output / "results.json", result)
            rows.append(
                {
                    "model": cell.model.label,
                    "algorithm": cell.model.algorithm,
                    "group": cell.model.group,
                    "checkpoint_training_seed": checkpoint_training_seed(
                        cell.checkpoint
                    ),
                    "scenario": cell.scenario,
                    "human_num": cell.human_num,
                    "episodes": cell.episodes,
                    "sampling_seed": cell.seed,
                    "checkpoint": str(cell.checkpoint_path),
                    "paired_initial_states": paired,
                    **result["metrics"],
                }
            )
            save_summary(output, rows, expected=expected)
            print(
                f"  success={result['metrics']['success_rate']:.3f}, collision={result['metrics']['collision_rate']:.3f}",
                flush=True,
            )
            del policy
        except Exception as exc:
            failures.append(
                {
                    "model": cell.model.label,
                    "scenario": cell.scenario,
                    "human_num": cell.human_num,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            write_json(output / "failures.json", failures)
            if not args.continue_on_error:
                raise
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
    if args.compare:
        save_comparisons(
            output,
            rows,
            expected=expected,
            mismatched=bool(differences)
            or any(not r["paired_initial_states"] for r in rows),
        )
    write_json(
        output / "completion.json",
        {
            "planned_conditions": len(cells),
            "completed_conditions": len(rows),
            "failures": failures,
            "summary": str(output / "summary.csv"),
            "algorithm_summary": str(output / "algorithm_summary.csv"),
        },
    )
    print(f"Results: {output}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
