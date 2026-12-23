#!/usr/bin/env python
"""Sample GPU utilisation, memory and power for the lifetime of one job.

Started and stopped by :mod:`run.py`; not called by the agent directly. Writes
one CSV per job to ``out/gpu/<job_id>.csv``. The power column is what makes
energy in Wh computable, which together with GPU-hours is the resource figure
worth showing.

Usage:
    python experiment_log-tools/gpu_sampler.py --job-id <id> [--interval 1]
"""

import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _paths

QUERY = "timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw"


def main() -> int:
    """Run ``nvidia-smi`` in a loop until killed, appending to the job's CSV.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(_paths.GPU_DIR, exist_ok=True)
    path = os.path.join(_paths.GPU_DIR, f"{args.job_id}.csv")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("wall_epoch," + QUERY.replace(".", "_") + "\n")
        handle.flush()
        while True:
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=" + QUERY,
                        "--format=csv,noheader,nounits",
                    ],
                    stderr=subprocess.DEVNULL,
                ).decode()
            except Exception:
                # A sampler failure must never take the job down with it; the
                # collector reports a short or missing trace as unknown.
                time.sleep(args.interval)
                continue
            now = time.time()
            for line in out.strip().splitlines():
                if line.strip():
                    handle.write(f"{now:.3f},{line.strip()}\n")
            handle.flush()
            time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
