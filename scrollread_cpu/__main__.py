"""CPU-only entry point for ScrollRead's read command."""

import argparse
import os
import sys

import cv2
import psutil
import torch
from scrollread import cli

from . import session


def main(args=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--cpu-threads", default=8, type=int, choices=range(1, 9))
    opts, rest = parser.parse_known_args(sys.argv[1:] if args is None else args)
    if not rest or rest[0] in ("-h", "--help"):
        print("Use python -m scrollread_cpu [--cpu-threads 1..8] read ...")
        print(
            "CPU inference only. Defaults are one window per batch, 2 GB of scan memory and 1200 cubes."
        )
        print("For the read options run python -m scrollread_cpu read --help.")
        return
    if rest[0] != "read":
        parser.error("Use the original ScrollRead command for actions other than read.")
    if any(s == "--device" or s.startswith("--device=") for s in rest):
        parser.error("This command sets --device cpu for you.")
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    cv2.setNumThreads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    # Insert the smaller local defaults before user overrides. Keep the device fixed.
    options = [
        "read",
        "--memory",
        "2",
        "--cubes",
        "1200",
        "--batch",
        "1",
        "--processes",
        "0",
        *rest[1:],
        "--device",
        "cpu",
    ]
    with session(opts.cpu_threads):
        cli.main(options)


if __name__ == "__main__":
    main()
