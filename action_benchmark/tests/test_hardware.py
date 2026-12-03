import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from action_benchmark.hardware import (
    attach_catalog,
    collect_hardware,
    load_catalog,
    memory_bytes,
    parse_lscpu,
    parse_macos,
)


class HardwareTest(unittest.TestCase):
    def test_macos_variant_and_sensitive_identifiers_are_not_saved(self):
        raw = {
            "SPHardwareDataType": [
                {
                    "chip_type": "Apple M4 Pro",
                    "machine_model": "Mac16,8",
                    "number_processors": "proc 14:0:10:4",
                    "physical_memory": "48 GB",
                    "serial_number": "secret-serial",
                    "platform_UUID": "secret-uuid",
                }
            ],
            "SPDisplaysDataType": [
                {"sppci_model": "Apple M4 Pro", "sppci_cores": "20"}
            ],
        }
        data = parse_macos(raw)
        profiles = load_catalog(Path("action_benchmark/hardware_catalog.yaml"))
        attach_catalog(data["cpu"], "cpu", profiles)
        attach_catalog(data["gpus"][0], "gpu", profiles)
        self.assertEqual(data["cpu"]["physical_cores"], 14)
        self.assertEqual(data["cpu"]["catalog"]["specs"]["performance_cores"], 10)
        self.assertEqual(
            data["gpus"][0]["catalog"]["specs"]["shared_memory_bandwidth_gb_s"], 273
        )
        self.assertEqual(data["memory_total_bytes"], 48 * 1024**3)
        self.assertNotIn("secret", json.dumps(data))
        self.assertIsNone(memory_bytes("unknown"))

    def test_catalog_requires_exact_model_and_all_variant_fields(self):
        profiles = load_catalog(Path("action_benchmark/hardware_catalog.yaml"))
        for name in ("Unknown GPU", "NVIDIA GeForce RTX 4090 Laptop GPU"):
            device = {"name": name}
            attach_catalog(device, "gpu", profiles)
            self.assertEqual(device["catalog"]["status"], "unavailable")
        cpu = {"name": "Apple M4 Pro"}
        attach_catalog(cpu, "cpu", profiles)
        self.assertEqual(cpu["catalog"]["status"], "unavailable")
        gpu = {"name": "NVIDIA GeForce RTX 4090"}
        attach_catalog(gpu, "gpu", profiles)
        self.assertEqual(gpu["catalog"]["specs"]["shader_fp32_peak_tflops"], 83)
        self.assertTrue(
            gpu["catalog"]["source_url"].startswith("https://www.nvidia.com")
        )

    def test_user_catalog_adds_cpu_and_overrides_equal_match(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "specs.json"
            file.write_text(
                json.dumps(
                    {
                        "profiles": [
                            {
                                "match": {"kind": "cpu", "name": "Test CPU"},
                                "specs": {"boost_clock_ghz": 5.2},
                                "source_url": "https://example.com/specs",
                            }
                        ]
                    }
                )
            )
            with (
                patch(
                    "action_benchmark.hardware.platform.system", return_value="Other"
                ),
                patch(
                    "action_benchmark.hardware.platform.processor",
                    return_value="Test CPU",
                ),
                patch("action_benchmark.hardware.command", return_value=None),
                patch(
                    "action_benchmark.hardware.torch.cuda.is_available",
                    return_value=False,
                ),
            ):
                hardware = collect_hardware("cpu", [file])
            self.assertEqual(
                hardware["cpu"]["catalog"]["specs"]["boost_clock_ghz"], 5.2
            )
            self.assertEqual(hardware["selected_device"]["name"], "Test CPU")

    def test_lscpu_and_missing_probes_do_not_prevent_cpu_benchmarks(self):
        parsed = parse_lscpu(
            {
                "lscpu": [
                    {"field": key + ":", "data": value}
                    for key, value in {
                        "Model name": "Test CPU",
                        "Socket(s)": "2",
                        "Core(s) per socket": "8",
                        "CPU(s)": "32",
                        "CPU max MHz": "4200.0",
                    }.items()
                ]
            }
        )
        self.assertEqual(parsed["physical_cores"], 16)
        self.assertEqual(parsed["reported_max_clock_mhz"], 4200)
        with (
            patch(
                "action_benchmark.hardware.subprocess.run",
                side_effect=FileNotFoundError,
            ),
            patch("action_benchmark.hardware.platform.system", return_value="Linux"),
            patch(
                "action_benchmark.hardware.torch.cuda.is_available", return_value=False
            ),
        ):
            hardware = collect_hardware("cpu")
        self.assertEqual(hardware["selected_device"]["type"], "cpu")
        self.assertEqual(len(hardware["probe_errors"]), 2)
        json.dumps(hardware, allow_nan=False)

    def test_selected_cuda_uses_pytorch_visible_index_not_physical_inventory_order(
        self,
    ):
        props = SimpleNamespace(
            name="Visible GPU",
            total_memory=12345,
            multi_processor_count=20,
            major=8,
            minor=9,
        )
        with (
            patch("action_benchmark.hardware.platform.system", return_value="Linux"),
            patch("action_benchmark.hardware.command", return_value=None),
            patch(
                "action_benchmark.hardware.nvidia_inventory",
                return_value=[{"name": "Other physical GPU"}],
            ),
            patch(
                "action_benchmark.hardware.torch.cuda.is_available", return_value=True
            ),
            patch("action_benchmark.hardware.torch.cuda.device_count", return_value=1),
            patch(
                "action_benchmark.hardware.torch.cuda.get_device_properties",
                return_value=props,
            ),
        ):
            hardware = collect_hardware("cuda:0")
        self.assertEqual(hardware["selected_device"]["name"], "Visible GPU")
        self.assertEqual(hardware["gpus"][0]["name"], "Other physical GPU")
        self.assertEqual(hardware["visible_cuda_devices"][0]["memory_bytes"], 12345)


if __name__ == "__main__":
    unittest.main()
