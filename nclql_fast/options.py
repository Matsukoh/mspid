"""Parse accelerator options separately so saved configs stay loader-compatible."""

import argparse


def parse_options(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--fast.device",
        dest="device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--fast.compile-step", dest="compile_step", action="store_true")
    parser.add_argument(
        "--fast.compile-backend", dest="compile_backend", default="inductor"
    )
    parser.add_argument("--fast.num-threads", dest="num_threads", type=int)
    parser.add_argument("--fast.output-dir", dest="output_dir")
    parser.add_argument(
        "--fast.skip-final-eval", dest="skip_final_eval", action="store_true"
    )
    options, remaining = parser.parse_known_args(argv)
    if options.num_threads is not None and options.num_threads < 1:
        parser.error("--fast.num-threads must be positive")
    if "--help" in remaining or "-h" in remaining:
        print("Accelerated NC-LQL options (in addition to the original configuration):")
        parser.print_help()
    return options, remaining
