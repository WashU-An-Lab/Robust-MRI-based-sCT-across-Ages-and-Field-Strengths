#!/usr/bin/env python3
"""
Wait for a GPU to become available then run a command with CUDA_VISIBLE_DEVICES set.

Usage examples:
  python run_on_free_gpu.py --min-free-mem 8000 --max-util 10 -- python train.py --epochs 10
  python run_on_free_gpu.py --min-free-mem 4000 "bash run_my_job.sh"

This script polls `nvidia-smi` and chooses the first GPU meeting the thresholds.
"""
import argparse
import os
import shlex
import subprocess
import time
from typing import List, Tuple


def query_gpus() -> List[Tuple[int, int]]:
    """Return list of (free_mem_MB, util_percent) per GPU using nvidia-smi.
    If nvidia-smi is unavailable, raises RuntimeError.
    """
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ], encoding="utf8")
    except FileNotFoundError:
        raise RuntimeError("nvidia-smi not found on PATH")

    lines = [l.strip() for l in out.strip().splitlines() if l.strip()]
    gpus = []
    for i, line in enumerate(lines):
        # expected: "12345, 0"
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            free = int(parts[0])
            util = int(parts[1])
        except ValueError:
            free = 0
            util = 100
        gpus.append((free, util))
    return gpus


def choose_gpu(gpus: List[Tuple[int, int]], min_free: int, max_util: int) -> int:
    """Return index of first GPU meeting requirements or -1 if none."""
    for idx, (free, util) in enumerate(gpus):
        if free >= min_free and util <= max_util:
            return idx
    return -1


def main():
    parser = argparse.ArgumentParser(description="Run a command when a GPU becomes available")
    parser.add_argument("--min-free-mem", type=int, default=4000,
                        help="minimum free GPU memory in MiB to consider it free (default 4000)")
    parser.add_argument("--max-util", type=int, default=10,
                        help="maximum GPU utilization percent allowed (default 10)")
    parser.add_argument("--poll-interval", type=float, default=10.0,
                        help="seconds between nvidia-smi polls (default 10)")
    parser.add_argument("--select", choices=["first","max_free"], default="first",
                        help="selection policy when multiple GPUs qualify")
    parser.add_argument("--wait-after-launch", action="store_true",
                        help="wait for launched process to finish before exiting")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="command to run when a GPU is free (pass after --)")

    args = parser.parse_args()

    if not args.command:
        parser.error("no command provided; pass the command after --\nexample: -- python train.py --epochs 10")

    # join remainder into a single shell command string
    cmd = " ".join(args.command).strip()

    print(f"Waiting for GPU with >={args.min_free_mem} MiB free and util <= {args.max_util}%")
    try:
        while True:
            gpus = query_gpus()
            if not gpus:
                print("no GPUs detected by nvidia-smi, retrying...")
            else:
                if args.select == "first":
                    idx = choose_gpu(gpus, args.min_free_mem, args.max_util)
                else:
                    # choose GPU with max free memory among qualified
                    qualified = [(i, free) for i, (free, util) in enumerate(gpus) if free >= args.min_free_mem and util <= args.max_util]
                    idx = max(qualified, key=lambda x: x[1])[0] if qualified else -1

                if idx >= 0:
                    print(f"Selected GPU {idx}. Launching: {cmd}")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(idx)
                    # run under shell so user can pass complex commands
                    p = subprocess.Popen(cmd, shell=True, env=env)
                    print(f"Started pid={p.pid} on GPU {idx}")
                    if args.wait_after_launch:
                        p.wait()
                        print(f"Process {p.pid} finished with exit code {p.returncode}")
                    return
                else:
                    print("no suitable GPU found, sleeping...")

            time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        print("Interrupted by user, exiting.")


if __name__ == "__main__":
    main()
