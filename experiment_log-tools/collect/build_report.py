#!/usr/bin/env python
"""Turn the collected logs into ``out/cost.json`` and the figure source CSVs.

The agent does not write ``cost.json``; this does. Every value carries its
``source`` and ``method``, and a value that cannot be measured is emitted as
``unknown`` rather than estimated. The three top-level buckets - agent, compute,
data - are reported separately and are never summed into one total, because
agent time and compute time overlap whenever a job runs in the background.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _chain
import _paths


def run_collector(script, extra=None):
    """Run one collector script in-process-safe fashion.

    Args:
        script: File name inside ``collect/``.
        extra: Extra command-line arguments.

    Raises:
        SystemExit: If the collector fails.
    """
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), script)]
    cmd += list(extra or [])
    code = subprocess.call(cmd)
    if code != 0:
        raise SystemExit(f"{script} failed with exit code {code}")


def load(path):
    """Load a JSON file, or return None when it does not exist.

    Args:
        path: Path to the file.

    Returns:
        The parsed object or None.
    """
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def pricing_cost(tokens, pricing):
    """Recompute cost from a price table, as a cross-check on the harness figure.

    Args:
        tokens: ``totals_authoritative.by_model`` from the token collector.
        pricing: The parsed ``pricing.json``.

    Returns:
        A dict of per-model and total recomputed cost in USD, or None when the
        price table does not cover the models used.
    """
    if not tokens or not pricing:
        return None
    rates = pricing.get("usd_per_mtok") or {}
    out = {}
    total = 0.0
    for model, usage in tokens.items():
        rate = rates.get(model)
        if not rate:
            out[model] = None
            continue
        cost = (
            usage.get("inputTokens", 0) * rate.get("input", 0)
            + usage.get("outputTokens", 0) * rate.get("output", 0)
            + usage.get("cacheReadInputTokens", 0) * rate.get("cache_read", 0)
            + usage.get("cacheCreationInputTokens", 0) * rate.get("cache_write", 0)
        ) / 1e6
        out[model] = round(cost, 4)
        total += cost
    out["total"] = round(total, 4)
    return out


def code_stats():
    """Measure the code footprint against the merge base with ``main``.

    Returns:
        A dict of counts, all source ``measured``, or an ``unknown`` marker.
    """
    try:
        base = (
            subprocess.check_output(
                ["git", "merge-base", "HEAD", "main"],
                cwd=_paths.REPO_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        numstat = (
            subprocess.check_output(
                ["git", "diff", "--numstat", base + "..HEAD"],
                cwd=_paths.REPO_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception as exc:
        return {"status": _paths.value(None, "unknown", f"git failed: {exc!r}")}
    added = removed = files = 0
    per_file = []
    for line in numstat.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        try:
            a = int(parts[0])
            r = int(parts[1])
        except ValueError:
            continue  # binary file
        added += a
        removed += r
        files += 1
        per_file.append({"path": parts[2], "added": a, "removed": r})
    return {
        "merge_base": base,
        "files_changed": _paths.value(files, "measured", "git diff --numstat"),
        "lines_added": _paths.value(added, "measured", "git diff --numstat"),
        "lines_removed": _paths.value(removed, "measured", "git diff --numstat"),
        "per_file": per_file,
    }


def main() -> int:
    """Build ``cost.json`` and ``figures_data/*.csv``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript-dir", default="")
    parser.add_argument("--skip-collect", action="store_true")
    args = parser.parse_args()

    if not args.skip_collect:
        extra = ["--transcript-dir", args.transcript_dir] if args.transcript_dir else []
        run_collector("collect_tokens.py", extra)
        run_collector("collect_jobs.py")

    tokens = load(os.path.join(_paths.OUT_DIR, "tokens.json"))
    jobs = load(os.path.join(_paths.OUT_DIR, "jobs_summary.json"))
    environment = load(_paths.ENVIRONMENT_JSON)
    pricing = load(os.path.join(_paths.TOOLS_DIR, "pricing.json"))

    notes = _chain.read_chain(_paths.NOTES_LOG)
    phases = _chain.read_chain(_paths.PHASES_LOG)

    recomputed = pricing_cost(
        (tokens or {}).get("totals_authoritative", {}).get("by_model"), pricing
    )

    cost = {
        "schema_version": 2,
        "generated_by": "experiment_log-tools/collect/build_report.py",
        "generated_at": _paths.utcnow(),
        "git_head": _paths.git_head(),
        "readme": (
            "Every value carries source and method. 'estimated' is not a "
            "permitted source; a value that cannot be measured is 'unknown'. "
            "The three buckets agent / compute / data are reported separately "
            "and MUST NOT be summed: a background job's compute time overlaps "
            "the agent's own working time."
        ),
        "environment": environment or {"status": "preflight.py was not run"},
        "tokens": {
            "totals_authoritative": (tokens or {}).get("totals_authoritative"),
            "per_call_lower_bound": (tokens or {}).get("per_call_lower_bound"),
            "reconciliation": (tokens or {}).get("reconciliation"),
            "by_phase": (tokens or {}).get("by_phase"),
            "n_api_calls": (tokens or {}).get("n_api_calls_deduplicated"),
            "cost_usd_recomputed_from_pricing_json": _paths.value(
                recomputed,
                "derived" if recomputed else "unknown",
                "token counts x pricing.json rates; cross-check on the "
                "harness-reported costUSD",
            ),
        },
        "time": {
            "agent": {
                "from_harness": (tokens or {}).get("harness_time"),
                "from_timestamps": (tokens or {}).get("derived_time"),
                "warning": (
                    "cost-state.totalDuration is how long the session was OPEN, "
                    "idle included. It is not working time. Attempt 1 reported "
                    "7.5 h of 'agent time' which happened to sit near that "
                    "number while the actual work spanned about 1 h 40."
                ),
            },
            "compute": (jobs or {}).get("buckets", {}).get("compute"),
            "data": (jobs or {}).get("buckets", {}).get("data"),
            "other": (jobs or {}).get("buckets", {}).get("other"),
            "never_sum_these": ["agent", "compute", "data"],
        },
        "jobs": {
            "n_jobs": (jobs or {}).get("n_jobs"),
            "n_failed": (jobs or {}).get("n_failed"),
            "max_parallel_jobs": (jobs or {}).get("max_parallel_jobs"),
            "work_seconds_total": (jobs or {}).get("work_seconds_total"),
            "occupied_seconds_total": (jobs or {}).get("occupied_seconds_total"),
            "concurrency_factor_total": (jobs or {}).get("concurrency_factor_total"),
            "share_of_work_with_company": (jobs or {}).get(
                "share_of_work_with_company"
            ),
            "by_category": (jobs or {}).get("by_category"),
        },
        "gpu": (jobs or {}).get("gpu_total"),
        "code": code_stats(),
        "agent_reported": {
            "note": (
                "Everything here was written by the agent through note.py and is "
                "source=reported_by_agent. It is kept separate from the measured "
                "tables on purpose and is never merged into them."
            ),
            "n_notes": len(notes),
            "by_kind": {
                kind: sum(1 for n in notes if n.get("kind") == kind)
                for kind in sorted({n.get("kind") for n in notes if n.get("kind")})
            },
            "failure_classes": {
                cls: sum(1 for n in notes if n.get("failure_class") == cls)
                for cls in sorted(
                    {n.get("failure_class") for n in notes if n.get("failure_class")}
                )
            },
        },
        "phases": {
            "n_markers": len(phases),
            "segments": [
                {
                    "phase": r.get("phase"),
                    "event": r.get("event"),
                    "tag": r.get("tag"),
                    "why": r.get("why"),
                    "timestamp": r.get("timestamp"),
                }
                for r in phases
            ],
        },
    }

    os.makedirs(_paths.OUT_DIR, exist_ok=True)
    with open(_paths.COST_JSON, "w", encoding="utf-8") as handle:
        json.dump(cost, handle, indent=1, default=str)

    # ---- figure source CSVs ------------------------------------------------
    os.makedirs(_paths.FIGURES_DATA_DIR, exist_ok=True)

    with open(
        os.path.join(_paths.FIGURES_DATA_DIR, "f1_tokens_by_phase.csv"),
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "phase",
                "model",
                "stream",
                "calls",
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "output_tokens",
                "thinking_tokens",
            ]
        )
        for key, bucket in sorted(((tokens or {}).get("by_phase") or {}).items()):
            phase, model, stream = key.split("|")
            writer.writerow(
                [
                    phase,
                    model,
                    stream,
                    bucket.get("calls", 0),
                    bucket.get("input_tokens", 0),
                    bucket.get("cache_creation_input_tokens", 0),
                    bucket.get("cache_read_input_tokens", 0),
                    bucket.get("output_tokens", 0),
                    bucket.get("thinking_tokens", 0),
                ]
            )

    with open(
        os.path.join(_paths.FIGURES_DATA_DIR, "f3_time_budget.csv"),
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["category", "n_jobs", "work_seconds", "occupied_seconds", "concurrency"]
        )
        for category, stats in sorted(((jobs or {}).get("by_category") or {}).items()):
            writer.writerow(
                [
                    category,
                    stats["n_jobs"],
                    stats["work_seconds"]["value"],
                    stats["occupied_seconds"]["value"],
                    stats["concurrency_factor"]["value"],
                ]
            )

    with open(
        os.path.join(_paths.FIGURES_DATA_DIR, "f4_trials.csv"),
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["t_start", "job_id", "category", "tag", "exit_code", "status", "phase"]
        )
        for job in (jobs or {}).get("jobs", []):
            writer.writerow(
                [
                    job["t_start"],
                    job["job_id"],
                    job["category"],
                    job["tag"],
                    job["exit_code"],
                    (
                        "running"
                        if job["exit_code"] is None
                        else ("success" if job["exit_code"] == 0 else "failed")
                    ),
                    job["phase_at_start"],
                ]
            )

    with open(
        os.path.join(_paths.FIGURES_DATA_DIR, "f6_gpu.csv"),
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "job_id",
                "category",
                "tag",
                "duration_s",
                "gpu_seconds",
                "gpu_util_mean",
                "gpu_util_peak",
                "vram_peak_mib",
                "energy_wh",
                "samples",
            ]
        )
        for job in (jobs or {}).get("jobs", []):
            gpu = job.get("gpu") or {}
            writer.writerow(
                [
                    job["job_id"],
                    job["category"],
                    job["tag"],
                    job["duration_s"],
                    gpu.get("gpu_seconds"),
                    gpu.get("gpu_util_mean"),
                    gpu.get("gpu_util_peak"),
                    gpu.get("vram_peak_mib"),
                    gpu.get("energy_wh"),
                    gpu.get("samples"),
                ]
            )

    print(f"build_report: wrote {_paths.COST_JSON} and figures_data/*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
