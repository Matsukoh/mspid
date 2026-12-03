"""Benchmark saved policies: python -m action_benchmark.run --help."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform

import torch

from evaluation_suite.configuration import (
    checkpoint_training_seed,
    expand_model_group,
    manifest_models,
    parse_assignment,
    parse_model,
    restore_run,
)
from socialnav.checkpoints import merge_config_overrides
from .core import benchmark_registry, measure_policy, prepare_inputs
from .reports import save_reports, write_json
from .hardware import collect_hardware

SCENARIOS = (
    "circle_crossing",
    "square_crossing",
    "circle_crossing_fixed",
    "corridor",
    "monotonic",
    "alone",
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", action="append", default=[], metavar="[LABEL:]ALGORITHM=PATH"
    )
    p.add_argument(
        "--model-group",
        action="append",
        nargs="+",
        default=[],
        metavar="ITEM",
        help="[GROUP:]ALGORITHM PATH [PATH ...]",
    )
    p.add_argument("--manifest", action="append", default=[])
    p.add_argument("--algorithm")
    p.add_argument("--run-path", "--eval.run-path")
    p.add_argument("--plugin", action="append", default=[])
    p.add_argument("--list-algorithms", action="store_true")
    p.add_argument("--checkpoint", "--eval.checkpoint")
    p.add_argument("--config-path", "--eval.config-path")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE")
    p.add_argument(
        "--model-set", action="append", default=[], metavar="LABEL:SECTION.FIELD=VALUE"
    )
    p.add_argument(
        "--group-set", action="append", default=[], metavar="GROUP:SECTION.FIELD=VALUE"
    )
    p.add_argument("--human-counts", type=int, nargs="+", default=[1, 3, 5, 10])
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--observation-pool-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu")
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--output-dir", default="evaluations/action_latency")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument(
        "--hardware-specs",
        action="append",
        default=[],
        metavar="YAML_OR_JSON",
        help="Add exact-match, source-linked CPU/GPU catalog profiles",
    )
    return p


def select_models(args):
    models = [parse_model(text) for text in args.model]
    if args.algorithm or args.run_path:
        if not (args.algorithm and args.run_path):
            raise ValueError("--algorithm and --run-path must be used together")
        models.append(parse_model(f"{args.algorithm}={args.run_path}"))
    for values in args.model_group:
        models.extend(expand_model_group(values, {m.label for m in models}))
    for path in args.manifest:
        models.extend(manifest_models(path, {m.label for m in models}))
    if not models or len({m.label for m in models}) != len(models):
        raise ValueError("Specify at least one model, with unique labels")
    for model in models:
        if args.checkpoint:
            model.checkpoint = args.checkpoint
        if args.config_path:
            model.config_path = args.config_path
    for entries, attribute in ((args.group_set, "group"), (args.model_set, "label")):
        for text in entries:
            name, colon, assignment = text.partition(":")
            selected = [model for model in models if getattr(model, attribute) == name]
            if not colon or not selected:
                raise ValueError(f"Unknown {attribute} in override: {text}")
            override = parse_assignment(assignment)
            for model in selected:
                model.overrides = merge_config_overrides(model.overrides, override)
    return models


def resolve_device(requested):
    if requested == "auto":
        requested = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    return torch.device(requested)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    registry = benchmark_registry()
    for plugin in args.plugin:
        registry.load_plugin(plugin)
    if args.list_algorithms:
        print("\n".join(registry.keys()))
        return
    if (
        min(
            args.warmup,
            args.repeats,
            args.observation_pool_size,
            args.num_threads,
            *args.batch_sizes,
        )
        < 1
        or min(args.human_counts) < 0
    ):
        p.error("Counts must be positive; pedestrian count may be zero")
    if len(set(args.batch_sizes)) != len(args.batch_sizes) or len(
        set(args.human_counts)
    ) != len(args.human_counts):
        p.error("Duplicate batch sizes or pedestrian counts")
    if args.scenarios and len(set(args.scenarios)) != len(args.scenarios):
        p.error("Duplicate scenarios")
    torch.set_num_threads(args.num_threads)
    device = resolve_device(args.device)
    models = select_models(args)
    shared = {}
    for text in args.set:
        shared = merge_config_overrides(shared, parse_assignment(text))
    # Validate and restore all runs before starting measurements.
    restored, duplicates, group_algorithms = [], set(), {}
    for model in models:
        spec = registry.get(model.algorithm)
        cfg, checkpoint, path, source, overrides = restore_run(model, spec, shared)
        key = (model.group, str(path.resolve()))
        if key in duplicates:
            raise ValueError("The same checkpoint cannot count twice in a group")
        duplicates.add(key)
        if group_algorithms.setdefault(model.group, model.algorithm) != model.algorithm:
            raise ValueError(
                "Use separate groups for different algorithm implementations"
            )
        restored.append((model, spec, cfg, checkpoint, path, source, overrides))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    hardware = collect_hardware(device, args.hardware_specs)
    write_json(output / "hardware.json", hardware)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "device_name": hardware["selected_device"]["name"],
        "hardware": hardware,
        "hardware_file": str(output / "hardware.json"),
        "num_threads": torch.get_num_threads(),
        "options": vars(args),
        "timing_scope": "synchronized wall-clock policy.sample; preloaded device inputs; no observation transform, H2D/D2H transfer or environment step",
        "warmup_included": False,
        "guidance": False,
        "builtin_execution": "eager (plugin execution defined by plugin)",
        "complete": False,
    }
    rows = []
    for model, spec, base, checkpoint, path, source, overrides in restored:
        base.eval.device = str(device)
        policy = spec.builder(base, checkpoint, device)
        for scenario in args.scenarios or [base.sim.test_scenario]:
            if scenario not in SCENARIOS:
                raise ValueError(f"Unsupported scenario: {scenario}")
            for count in args.human_counts:
                if (scenario == "alone" and count != 0) or (
                    scenario == "monotonic" and count != 1
                ):
                    raise ValueError("alone requires 0 humans; monotonic requires 1")
                cfg = base.model_copy(deep=True)
                cfg.sim.human_num, cfg.sim.test_scenario = count, scenario
                config_file = (
                    output / "configs" / model.label / f"{scenario}_humans{count}.json"
                )
                write_json(config_file, cfg.model_dump(mode="json"))
                for batch_size in args.batch_sizes:
                    print(
                        f"{model.label}: {scenario}, humans={count}, batch={batch_size}",
                        flush=True,
                    )
                    batches, scene_hash = prepare_inputs(
                        cfg,
                        spec,
                        device,
                        batch_size,
                        args.observation_pool_size,
                        args.seed,
                    )
                    measured = measure_policy(
                        policy,
                        spec,
                        batches,
                        device=device,
                        act_dim=cfg.env.act_dim,
                        batch_size=batch_size,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        seed=args.seed,
                    )
                    row = {
                        "model": model.label,
                        "group": model.group,
                        "algorithm": model.algorithm,
                        "checkpoint": str(path),
                        "checkpoint_training_seed": checkpoint_training_seed(
                            checkpoint
                        ),
                        "config_source": source,
                        "resolved_config": str(config_file),
                        "scenario": scenario,
                        "human_num": count,
                        "batch_size": batch_size,
                        "device": str(device),
                        "device_name": hardware["selected_device"]["name"],
                        "cpu_model": hardware["cpu"].get("name"),
                        "hardware_file": str(output / "hardware.json"),
                        "input_scene_hash": scene_hash,
                        **measured,
                    }
                    rows.append(row)
                    print(
                        f"  mean={row['call_mean_ms']:.3f} ms, median={row['call_median_ms']:.3f} ms, p95={row['call_p95_ms']:.3f} ms",
                        flush=True,
                    )
                    # Persist completed cells so a later failure does not lose them.
                    save_reports(output, metadata, rows, plot=False)
                    del batches
        del policy
    metadata["complete"] = True
    save_reports(output, metadata, rows, plot=not args.no_plot)
    print(f"Saved benchmarks: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
