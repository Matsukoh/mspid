"""Best-effort hardware inventory plus sourced, exact-match offline catalogs."""

import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess

import torch
import yaml


def number(value):
    try:
        result = float(value)
        return result if result >= 0 and result < float("inf") else None
    except (TypeError, ValueError):
        return None


def memory_bytes(value):
    match = re.fullmatch(r"\s*([\d.]+)\s*(GB|MB|TB|GiB|MiB|TiB)\s*", str(value), re.I)
    if not match:
        return None
    # OS capacity displays normally represent binary DIMM/unified-memory sizes.
    power = {"mb": 2, "mib": 2, "gb": 3, "gib": 3, "tb": 4, "tib": 4}[match[2].lower()]
    return int(float(match[1]) * 1024**power)


def command(arguments, errors):
    try:
        result = subprocess.run(
            arguments, capture_output=True, text=True, timeout=5, check=True
        )
        return result.stdout
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append({"probe": arguments[0], "error": type(exc).__name__})
        return None


def parse_macos(data):
    hardware = next(iter(data.get("SPHardwareDataType", [])), {})
    cpu = {
        "name": hardware.get("chip_type") or hardware.get("cpu_type"),
        "physical_cores": None,
        "performance_cores": None,
        "efficiency_cores": None,
        "source": "system_profiler",
    }
    counts = re.fullmatch(
        r"proc (\d+):\d+:(\d+):(\d+)", hardware.get("number_processors", "")
    )
    if counts:
        cpu.update(
            physical_cores=int(counts[1]),
            performance_cores=int(counts[2]),
            efficiency_cores=int(counts[3]),
        )
    gpus = []
    for display in data.get("SPDisplaysDataType", []):
        gpus.append(
            {
                "name": display.get("sppci_model") or display.get("_name"),
                "cores": number(display.get("sppci_cores")),
                "memory_bytes": memory_bytes(display.get("spdisplays_vram")),
                "memory_type": "unified"
                if str(display.get("sppci_model", "")).startswith("Apple ")
                else None,
                "source": "system_profiler",
            }
        )
    # Explicit allowlist: never persist profiler serial numbers, UDIDs or UUIDs.
    return {
        "cpu": cpu,
        "gpus": gpus,
        "system_model": hardware.get("machine_model"),
        "system_model_name": hardware.get("machine_name"),
        "memory_total_bytes": memory_bytes(hardware.get("physical_memory")),
    }


def parse_lscpu(data):
    values = {
        entry["field"].rstrip(":"): entry.get("data") for entry in data.get("lscpu", [])
    }
    sockets, cores = (
        number(values.get("Socket(s)")),
        number(values.get("Core(s) per socket")),
    )
    return {
        "name": values.get("Model name"),
        "physical_cores": int(sockets * cores) if sockets and cores else None,
        "logical_cores": number(values.get("CPU(s)")),
        "sockets": sockets,
        "reported_max_clock_mhz": number(values.get("CPU max MHz")),
        "reported_min_clock_mhz": number(values.get("CPU min MHz")),
        "source": "lscpu --json",
    }


def nvidia_inventory(errors):
    query = "name,memory.total,driver_version,clocks.max.sm,clocks.max.memory,power.default_limit"
    raw = command(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], errors
    )
    if raw is None:
        return []
    result = []
    for row in csv.reader(io.StringIO(raw), skipinitialspace=True):
        if len(row) != 6:
            continue
        name, memory, driver, sm_clock, memory_clock, power = [v.strip() for v in row]
        result.append(
            {
                "name": name,
                "memory_bytes": int(float(memory) * 1024**2)
                if number(memory) is not None
                else None,
                "driver_version": driver,
                "reported_max_sm_clock_mhz": number(sm_clock),
                "reported_max_memory_clock_mhz": number(memory_clock),
                "reported_default_power_limit_w": number(power),
                "source": "nvidia-smi",
            }
        )
    return result


def load_catalog(path):
    data = yaml.safe_load(Path(path).read_text())
    if (
        not isinstance(data, dict)
        or set(data) != {"profiles"}
        or not isinstance(data["profiles"], list)
    ):
        raise ValueError("Hardware catalog must contain a profiles list")
    for profile in data["profiles"]:
        match = profile.get("match", {})
        if match.get("kind") not in ("cpu", "gpu") or not isinstance(
            match.get("name"), str
        ):
            raise ValueError(
                "Catalog match requires kind=cpu/gpu and an exact device name"
            )
        if not isinstance(profile.get("specs"), dict) or not str(
            profile.get("source_url", "")
        ).startswith(("https://", "http://")):
            raise ValueError("Catalog requires specs mapping and source_url")
    return data["profiles"]


def attach_catalog(device, kind, profiles):
    matches = []
    for profile in profiles:
        match = profile["match"]
        if match["kind"] != kind:
            continue
        if all(
            (str(device.get(key, "")).strip().casefold() == value.strip().casefold())
            if key == "name"
            else device.get(key) == value
            for key, value in match.items()
            if key != "kind"
        ):
            matches.append(profile)
    # Most-specific match wins; later user entries override equally specific builtins.
    chosen = (
        max(enumerate(matches), key=lambda p: (len(p[1]["match"]), p[0]))[1]
        if matches
        else None
    )
    device["catalog"] = (
        {
            "status": "matched",
            "match": chosen["match"],
            "specs": chosen["specs"],
            "source_url": chosen["source_url"],
            "source_title": chosen.get("source_title"),
            "checked_on": str(chosen["checked_on"])
            if chosen.get("checked_on")
            else None,
        }
        if chosen
        else {"status": "unavailable", "specs": None, "source_url": None}
    )


def collect_hardware(device, catalog_paths=()):
    device = torch.device(device)
    errors = []
    profiles = load_catalog(Path(__file__).with_name("hardware_catalog.yaml"))
    for path in catalog_paths:
        profiles.extend(load_catalog(path))
    info = {
        "schema_version": 1,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
        "cpu": {"name": platform.processor() or None, "physical_cores": None},
        "gpus": [],
        "memory_total_bytes": None,
        "system_model": None,
    }
    if platform.system() == "Darwin":
        raw = command(
            ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"],
            errors,
        )
        if raw:
            try:
                info.update(parse_macos(json.loads(raw)))
            except (ValueError, TypeError, KeyError):
                errors.append({"probe": "system_profiler", "error": "invalid_response"})
    elif platform.system() == "Linux":
        raw = command(["lscpu", "--json"], errors)
        if raw:
            try:
                info["cpu"].update(parse_lscpu(json.loads(raw)))
            except (ValueError, TypeError, KeyError):
                errors.append({"probe": "lscpu", "error": "invalid_response"})
    info["cpu"].setdefault("logical_cores", os.cpu_count())
    try:
        info["cpu"]["process_affinity_cores"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        info["cpu"]["process_affinity_cores"] = None
    if info["memory_total_bytes"] is None:
        try:
            info["memory_total_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf(
                "SC_PHYS_PAGES"
            )
        except (AttributeError, OSError, ValueError):
            pass
    if platform.system() != "Darwin":
        info["gpus"].extend(nvidia_inventory(errors))
    cuda_devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(index)
            gpu = {
                "visible_cuda_index": index,
                "name": prop.name,
                "memory_bytes": prop.total_memory,
                "multiprocessor_count": prop.multi_processor_count,
                "compute_capability": f"{prop.major}.{prop.minor}",
                "source": "torch.cuda",
            }
            cuda_devices.append(gpu)
        # Keep driver-reported limits separate; CUDA_VISIBLE_DEVICES may reorder GPUs.
    info["visible_cuda_devices"] = cuda_devices
    for gpu in [*info["gpus"], *cuda_devices]:
        attach_catalog(gpu, "gpu", profiles)
    attach_catalog(info["cpu"], "cpu", profiles)
    if device.type == "cuda":
        selected = cuda_devices[
            device.index if device.index is not None else torch.cuda.current_device()
        ]
    elif device.type == "mps":
        selected = next(
            (g for g in info["gpus"] if str(g.get("name", "")).startswith("Apple ")), {}
        )
    else:
        selected = info["cpu"]
    info["selected_device"] = {
        "type": device.type,
        "index": device.index,
        "name": selected.get("name"),
        "catalog": selected.get("catalog"),
    }
    info["runtime"] = {
        "pytorch": torch.__version__,
        "cuda_build_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
    }
    info["probe_errors"] = errors
    info["catalog_paths"] = [str(Path(p).resolve()) for p in catalog_paths]
    return info
