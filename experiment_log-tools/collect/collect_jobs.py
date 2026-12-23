#!/usr/bin/env python
"""Aggregate ``out/jobs.jsonl`` into per-category time and GPU resource figures.

Two aggregates are always produced together and never collapsed into one:

* ``work_seconds``: the sum of job durations. With parallel jobs this exceeds
  the elapsed time. This is the *resource* figure.
* ``occupied_seconds``: the length of the union of the job intervals. This is
  the *elapsed* figure.

Their ratio is the concurrency factor; 1.0 means the jobs ran strictly one after
another. Reporting only the first is how attempt 1 came to present 54 minutes of
summed run time as if it were 54 minutes of elapsed time.

Also derives, per job, GPU seconds above a utilisation floor, mean and peak
utilisation, peak VRAM and energy in Wh integrated from the power trace, and
regenerates ``trials.csv`` from the job log so that no one has to append to it
by hand.
"""

import argparse
import collections
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _chain
import _paths

UTILISATION_FLOOR = 5.0


def load_jobs():
    """Pair the start and end records of every job.

    Returns:
        A list of job dicts with the start fields plus ``t_end``, ``duration_s``
        and ``exit_code``; unfinished jobs keep ``t_end`` of None.

    Raises:
        SystemExit: If the chain does not verify.
    """
    ok, problem = _chain.verify(_paths.JOBS_LOG)
    if not ok:
        raise SystemExit(f"jobs.jsonl chain is broken: {problem}")
    records = _chain.read_chain(_paths.JOBS_LOG)
    jobs = {}
    for record in records:
        job_id = record.get("job_id")
        if record.get("event") == "start":
            jobs[job_id] = dict(record)
            jobs[job_id]["t_end"] = None
            jobs[job_id]["exit_code"] = None
            jobs[job_id]["duration_s"] = None
        elif record.get("event") == "end" and job_id in jobs:
            jobs[job_id]["t_end"] = record.get("t_end")
            jobs[job_id]["exit_code"] = record.get("exit_code")
            jobs[job_id]["duration_s"] = record.get("duration_s")
    return [jobs[k] for k in sorted(jobs, key=lambda k: jobs[k]["t_start"])]


def gpu_metrics(job):
    """Derive GPU resource figures from a job's sampler trace.

    Args:
        job: One job dict from :func:`load_jobs`.

    Returns:
        A dict of derived figures; values are None when no usable trace exists.
    """
    empty = {
        "gpu_seconds": None,
        "gpu_util_mean": None,
        "gpu_util_peak": None,
        "vram_peak_mib": None,
        "energy_wh": None,
        "samples": 0,
    }
    relative = job.get("gpu_csv_path") or ""
    if not relative:
        return empty
    path = os.path.join(_paths.REPO_ROOT, relative)
    if not os.path.exists(path):
        return empty
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                rows.append(
                    {
                        "t": float(row["wall_epoch"]),
                        "util": float(row["utilization_gpu"]),
                        "mem": float(row["memory_used"]),
                        "power": float(row["power_draw"]),
                    }
                )
            except (KeyError, ValueError):
                continue
    if not rows:
        return empty
    rows.sort(key=lambda r: r["t"])
    busy = [r for r in rows if r["util"] >= UTILISATION_FLOOR]
    energy_j = 0.0
    for index in range(1, len(rows)):
        dt = rows[index]["t"] - rows[index - 1]["t"]
        if 0 < dt <= 10:
            energy_j += 0.5 * (rows[index]["power"] + rows[index - 1]["power"]) * dt
    span = rows[-1]["t"] - rows[0]["t"]
    return {
        "gpu_seconds": round(
            len(busy) * (span / len(rows)) if len(rows) > 1 else 0.0, 1
        ),
        "gpu_util_mean": round(sum(r["util"] for r in rows) / len(rows), 1),
        "gpu_util_peak": round(max(r["util"] for r in rows), 1),
        "vram_peak_mib": round(max(r["mem"] for r in rows), 1),
        "energy_wh": round(energy_j / 3600.0, 4),
        "samples": len(rows),
    }


def main() -> int:
    """Aggregate the job log and write ``out/jobs_summary.json`` and ``trials.csv``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default=os.path.join(_paths.OUT_DIR, "jobs_summary.json")
    )
    parser.add_argument("--trials", default=os.path.join(_paths.OUT_DIR, "trials.csv"))
    args = parser.parse_args()

    jobs = load_jobs()
    finished = [j for j in jobs if j.get("t_end")]

    per_job = []
    for job in jobs:
        metrics = gpu_metrics(job)
        per_job.append(
            {
                "job_id": job["job_id"],
                "label": job.get("label"),
                "category": job.get("category"),
                "tag": job.get("tag", ""),
                "phase_at_start": job.get("phase_at_start", ""),
                "device": job.get("device"),
                "cpu_reason": job.get("cpu_reason", ""),
                "t_start": job["t_start"],
                "t_end": job.get("t_end"),
                "duration_s": job.get("duration_s"),
                "exit_code": job.get("exit_code"),
                "ran_with_company": bool(job.get("concurrent_job_ids")),
                "concurrent_job_ids": job.get("concurrent_job_ids", []),
                "git_head": job.get("git_head"),
                "gpu": metrics,
            }
        )

    by_category = collections.defaultdict(list)
    for job in finished:
        by_category[job.get("category", "unknown")].append(
            (job["t_start"], job["t_end"])
        )

    categories = {}
    for category, intervals in by_category.items():
        work = sum(end - start for start, end in intervals)
        occupied = _paths.union_seconds(intervals)
        categories[category] = {
            "n_jobs": len(intervals),
            "work_seconds": _paths.value(
                round(work, 1), "measured", "sum of (t_end - t_start) over jobs"
            ),
            "occupied_seconds": _paths.value(
                round(occupied, 1), "derived", "length of the union of job intervals"
            ),
            "concurrency_factor": _paths.value(
                round(work / occupied, 3) if occupied else None,
                "derived",
                "work_seconds / occupied_seconds; 1.0 means strictly serial",
            ),
        }

    all_intervals = [(j["t_start"], j["t_end"]) for j in finished]
    total_work = sum(end - start for start, end in all_intervals)
    total_occupied = _paths.union_seconds(all_intervals)

    # Maximum parallelism and the share of work done with company.
    events = []
    for start, end in all_intervals:
        events.append((start, 1))
        events.append((end, -1))
    events.sort()
    depth = 0
    max_parallel = 0
    for _, delta in events:
        depth += delta
        max_parallel = max(max_parallel, depth)
    work_with_company = sum(
        (job["t_end"] - job["t_start"])
        for job in finished
        if job.get("concurrent_job_ids")
    )

    buckets = {
        "compute": [c for c in categories if c in _paths.COMPUTE_CATEGORIES],
        "data": [c for c in categories if c in _paths.DATA_CATEGORIES],
        "other": [
            c
            for c in categories
            if c not in _paths.COMPUTE_CATEGORIES and c not in _paths.DATA_CATEGORIES
        ],
    }
    bucket_totals = {}
    for name, members in buckets.items():
        intervals = [
            (j["t_start"], j["t_end"]) for j in finished if j.get("category") in members
        ]
        bucket_totals[name] = {
            "categories": members,
            "work_seconds": _paths.value(
                round(sum(e - s for s, e in intervals), 1),
                "measured",
                "sum of job durations in this bucket",
            ),
            "occupied_seconds": _paths.value(
                round(_paths.union_seconds(intervals), 1),
                "derived",
                "union of job intervals in this bucket",
            ),
        }

    payload = {
        "schema_version": 1,
        "n_jobs": len(jobs),
        "n_finished": len(finished),
        "n_failed": sum(1 for j in finished if j.get("exit_code")),
        "max_parallel_jobs": max_parallel,
        "work_seconds_total": _paths.value(
            round(total_work, 1), "measured", "sum of all job durations"
        ),
        "occupied_seconds_total": _paths.value(
            round(total_occupied, 1), "derived", "union of all job intervals"
        ),
        "concurrency_factor_total": _paths.value(
            round(total_work / total_occupied, 3) if total_occupied else None,
            "derived",
            "work/occupied over all jobs",
        ),
        "share_of_work_with_company": _paths.value(
            round(work_with_company / total_work, 3) if total_work else None,
            "derived",
            "fraction of summed job time during which another job also ran",
        ),
        "gpu_total": {
            "energy_wh": _paths.value(
                round(
                    sum(
                        j["gpu"]["energy_wh"]
                        for j in per_job
                        if j["gpu"]["energy_wh"] is not None
                    ),
                    3,
                ),
                "derived",
                "trapezoidal integral of nvidia-smi power.draw over each job",
            ),
            "gpu_hours": _paths.value(
                round(
                    sum(
                        j["gpu"]["gpu_seconds"]
                        for j in per_job
                        if j["gpu"]["gpu_seconds"] is not None
                    )
                    / 3600.0,
                    4,
                ),
                "derived",
                f"seconds with utilisation >= {UTILISATION_FLOOR} %, summed",
            ),
        },
        "by_category": categories,
        "buckets": bucket_totals,
        "jobs": per_job,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, default=str)

    # trials.csv is generated, never hand-edited.
    notes = _chain.read_chain(_paths.NOTES_LOG)
    notes_by_job = collections.defaultdict(list)
    for note in notes:
        if note.get("job_id"):
            notes_by_job[note["job_id"]].append(note)
    with open(args.trials, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "job_id",
                "timestamp",
                "phase",
                "category",
                "tag",
                "label",
                "device",
                "duration_s",
                "exit_code",
                "status",
                "ran_with_company",
                "failure_classes_from_notes",
                "git_head",
            ]
        )
        for job in per_job:
            classes = sorted(
                {
                    n.get("failure_class")
                    for n in notes_by_job.get(job["job_id"], [])
                    if n.get("failure_class")
                }
            )
            writer.writerow(
                [
                    job["job_id"],
                    job.get("t_start"),
                    job.get("phase_at_start"),
                    job.get("category"),
                    job.get("tag"),
                    job.get("label"),
                    job.get("device"),
                    job.get("duration_s"),
                    job.get("exit_code"),
                    (
                        "running"
                        if job.get("exit_code") is None
                        else ("success" if job["exit_code"] == 0 else "failed")
                    ),
                    job["ran_with_company"],
                    ";".join(classes),
                    job.get("git_head"),
                ]
            )

    print(
        "collect_jobs: {} jobs ({} finished, {} failed), work {:.1f} s / occupied "
        "{:.1f} s (concurrency {:.2f}) -> {}".format(
            len(jobs),
            len(finished),
            payload["n_failed"],
            total_work,
            total_occupied,
            (total_work / total_occupied) if total_occupied else 1.0,
            args.out,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
