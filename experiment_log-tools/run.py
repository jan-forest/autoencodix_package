#!/usr/bin/env python
"""The only sanctioned way to start a training, evaluation or test job.

Wraps one command, records a single job record to the chained ``out/jobs.jsonl``
and runs the GPU sampler for the command's lifetime. ``trials.csv`` is generated
*from* this log, never written by hand; a run in ``metrics.json`` with no
matching ``job_id`` is a verification failure, which is what stops a job from
bypassing the wrapper.

The wrapper is deliberately strict: it refuses an unknown category, and it
refuses ``--device cpu`` on a machine with CUDA available unless a reason is
given on the command line and thereby recorded.

Usage:
    python experiment_log-tools/run.py --category ae_training \
        --label mymodel_seed7_6.1 -- \
        python experiments/scripts/train.py --seed 7 --device cuda
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _chain
import _paths


def cuda_available():
    """Report whether torch sees a CUDA device, without importing torch twice.

    Returns:
        ``(available, detail)`` where detail is a dict of versions and device
        properties, or the import/probe error as a string.
    """
    probe = (
        "import json,torch;"
        "d={'cuda_available':torch.cuda.is_available(),"
        "'torch':torch.__version__,'cuda':torch.version.cuda,"
        "'arch_list':list(torch.cuda.get_arch_list()),"
        "'device_name':(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),"
        "'capability':(list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None),"
        "'cudnn_deterministic':bool(torch.backends.cudnn.deterministic),"
        "'cudnn_benchmark':bool(torch.backends.cudnn.benchmark)};"
        "print(json.dumps(d))"
    )
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", probe], stderr=subprocess.DEVNULL, timeout=180
        ).decode()
        detail = json.loads(out.strip().splitlines()[-1])
        return bool(detail.get("cuda_available")), detail
    except Exception as exc:  # pragma: no cover - environment dependent
        return False, {"probe_error": repr(exc)}


def open_jobs():
    """Return the job ids that are currently running, for concurrency tracking.

    Returns:
        A list of ``(job_id, t_start)`` for jobs started but not yet finished.
    """
    records = _chain.read_chain(_paths.JOBS_LOG)
    started = {}
    for record in records:
        if record.get("event") == "start":
            started[record["job_id"]] = record["t_start"]
        elif record.get("event") == "end":
            started.pop(record.get("job_id"), None)
    return sorted(started.items(), key=lambda kv: kv[1])


def current_phase():
    """Return the phase id of the open segment, or ``""`` if none is open.

    Returns:
        The phase id, possibly with its tag, as ``(phase, tag)``.
    """
    phases = _chain.read_chain(_paths.PHASES_LOG)
    entered = [r for r in phases if r.get("event") == "enter"]
    exited = [r for r in phases if r.get("event") == "exit"]
    if len(entered) > len(exited) and entered:
        return entered[-1].get("phase", ""), entered[-1].get("tag", "")
    return "", ""


def main() -> int:
    """Start the wrapped command, record it, and return its exit code.

    Returns:
        The wrapped command's exit code, or 2 for a usage error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True, choices=list(_paths.CATEGORIES))
    parser.add_argument(
        "--label", required=True, help="Short identifier, unique within the run."
    )
    parser.add_argument(
        "--tag", default="", help="Evaluation block, e.g. 6.1|6.2|6.3|6.4|tutorial."
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device the wrapped command will use. Recorded, and checked "
        "against what the machine offers.",
    )
    parser.add_argument(
        "--cpu-reason",
        default="",
        help="Required to run on cpu when CUDA is available. Recorded verbatim.",
    )
    parser.add_argument(
        "--gpu-interval", type=float, default=1.0, help="GPU sampling interval, s."
    )
    parser.add_argument(
        "--allow-concurrent",
        action="store_true",
        help="Permit starting while another job runs. Refused by default for "
        "tags whose timings are claims (6.1, 6.3, tutorial).",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the command.")
    args = parser.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("give the command to run after --")

    available, cuda_detail = cuda_available()
    if args.device == "cpu" and available and not args.cpu_reason:
        print(
            "Refusing: --device cpu on a machine where CUDA is available.\n"
            "Pass --cpu-reason '<why>' if that is genuinely intended; the "
            "reason is recorded and appears in the report.",
            file=sys.stderr,
        )
        return 2
    if args.device == "cuda" and not available:
        print(
            "Refusing: --device cuda but torch does not see a CUDA device.\n"
            f"Probe said: {cuda_detail}\nFix the environment (see preflight.py) before "
            "running.",
            file=sys.stderr,
        )
        return 2

    running = open_jobs()
    solo = args.tag in _paths.SOLO_TAGS
    if running and solo and not args.allow_concurrent:
        print(
            f"Refusing: tag {args.tag!r} must run alone because its timing is a claim, "
            f"but these jobs are still running: {[job_id for job_id, _ in running]}",
            file=sys.stderr,
        )
        return 2

    job_id = f"{args.label}-{uuid.uuid4().hex[:8]}"
    phase, phase_tag = current_phase()
    if not phase:
        print(
            "Refusing: no phase segment is open. Call mark_phase.py before "
            "starting work.",
            file=sys.stderr,
        )
        return 2

    sampler = None
    if args.device == "cuda":
        os.makedirs(_paths.GPU_DIR, exist_ok=True)
        sampler = subprocess.Popen(
            [
                sys.executable,
                os.path.join(_paths.TOOLS_DIR, "gpu_sampler.py"),
                "--job-id",
                job_id,
                "--interval",
                str(args.gpu_interval),
            ],
            cwd=_paths.TOOLS_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    t_start = time.time()
    _chain.append(
        _paths.JOBS_LOG,
        {
            "event": "start",
            "job_id": job_id,
            "label": args.label,
            "category": args.category,
            "tag": args.tag or phase_tag,
            "cmd": cmd,
            "cwd": os.getcwd(),
            "device": args.device,
            "cpu_reason": args.cpu_reason,
            "t_start": t_start,
            "timestamp": _paths.utcnow(),
            "phase_at_start": phase,
            "concurrent_job_ids": [job_id for job_id, _ in running],
            "gpu_csv_path": (
                os.path.relpath(
                    os.path.join(_paths.GPU_DIR, job_id + ".csv"), _paths.REPO_ROOT
                )
                if sampler
                else ""
            ),
            "env": {
                "CUBLAS_WORKSPACE_CONFIG": os.environ.get(
                    "CUBLAS_WORKSPACE_CONFIG", ""
                ),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", ""),
            },
            "cuda": cuda_detail,
            "git_head": _paths.git_head(),
            "git_branch": _paths.git_branch(),
        },
    )
    print("[run.py] job {} started: {}".format(job_id, " ".join(cmd)), flush=True)

    exit_code = 1
    try:
        exit_code = subprocess.call(cmd)
    except KeyboardInterrupt:
        exit_code = 130
    finally:
        t_end = time.time()
        if sampler is not None:
            try:
                sampler.send_signal(signal.SIGTERM)
                sampler.wait(timeout=10)
            except Exception:
                try:
                    sampler.kill()
                except Exception:
                    pass
        _chain.append(
            _paths.JOBS_LOG,
            {
                "event": "end",
                "job_id": job_id,
                "label": args.label,
                "category": args.category,
                "t_start": t_start,
                "t_end": t_end,
                "duration_s": t_end - t_start,
                "exit_code": exit_code,
                "timestamp": _paths.utcnow(),
                "git_head": _paths.git_head(),
            },
        )
        print(
            f"[run.py] job {job_id} finished in {t_end - t_start:.1f} s with exit code {exit_code}",
            flush=True,
        )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
