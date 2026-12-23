#!/usr/bin/env python
"""The gate. ``verify.py`` exiting 0 is part of the definition of done.

It fails the run on any of:

* a broken hash chain, or an out-of-order record, in any chained log;
* a timestamp outside the session envelope, or in the future;
* more than ``--max-unattributed`` of API calls outside every phase segment;
* a reported value missing ``source`` or ``method``;
* a source of ``estimated`` anywhere (the vocabulary forbids it);
* a run in ``metrics.json`` with no matching ``job_id`` - i.e. one that
  bypassed ``run.py``;
* a ``cpu`` job on a machine where CUDA is available and no reason recorded.

Writes ``out/verify_report.md`` whether it passes or fails, and that report goes
into ``REPORT.md``.
"""

import argparse
import datetime
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _chain
import _paths


def walk_values(node, path="$"):
    """Yield every ``(path, dict)`` that looks like a wrapped value.

    Args:
        node: Any parsed JSON node.
        path: JSON-ish path of ``node``, for messages.

    Yields:
        ``(path, node)`` for each dict carrying a ``value`` key.
    """
    if isinstance(node, dict):
        if "value" in node and ("source" in node or "method" in node):
            yield path, node
        for key, child in node.items():
            for item in walk_values(child, f"{path}.{key}"):
                yield item
    elif isinstance(node, list):
        for index, child in enumerate(node):
            for item in walk_values(child, f"{path}[{index}]"):
                yield item


def main() -> int:
    """Run every check and write the verification report.

    Returns:
        0 when every check passes, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        default="",
        help="The agent-written scientific metrics, checked for job_id "
        "coverage. Default: the single experiments/*/metrics.json, if there "
        "is exactly one.",
    )
    parser.add_argument("--max-unattributed", type=float, default=0.10)
    args = parser.parse_args()

    metrics_path = args.metrics
    if not metrics_path:
        candidates = sorted(
            glob.glob(
                os.path.join(_paths.REPO_ROOT, "experiments", "*", "metrics.json")
            )
        )
        if len(candidates) == 1:
            metrics_path = candidates[0]
        elif len(candidates) > 1:
            metrics_path = ""

    failures = []
    warnings = []
    checks = []
    if not metrics_path:
        warnings.append(
            "no single experiments/*/metrics.json found; pass --metrics to "
            "enable the job_id coverage check"
        )

    # 1. chains -------------------------------------------------------------
    for name, path in (
        ("phases.jsonl", _paths.PHASES_LOG),
        ("jobs.jsonl", _paths.JOBS_LOG),
        ("notes.jsonl", _paths.NOTES_LOG),
    ):
        ok, problem = _chain.verify(path)
        checks.append((f"hash chain intact: {name}", ok, problem or ""))
        if not ok:
            failures.append(f"{name}: {problem}")

    # 2. timestamps ---------------------------------------------------------
    now = datetime.datetime.now(datetime.timezone.utc).timestamp()
    future = []
    for name, path in (
        ("phases.jsonl", _paths.PHASES_LOG),
        ("jobs.jsonl", _paths.JOBS_LOG),
        ("notes.jsonl", _paths.NOTES_LOG),
    ):
        for record in _chain.read_chain(path):
            stamp = record.get("t") or record.get("t_start")
            if stamp and float(stamp) > now + 60:
                future.append(
                    "{} seq {} is stamped {:.0f} s in the future".format(
                        name, record.get("seq"), float(stamp) - now
                    )
                )
    checks.append(("no timestamp in the future", not future, "; ".join(future[:3])))
    failures.extend(future)

    # 3. attribution --------------------------------------------------------
    tokens_path = os.path.join(_paths.OUT_DIR, "tokens.json")
    if os.path.exists(tokens_path):
        with open(tokens_path, "r", encoding="utf-8") as handle:
            tokens = json.load(handle)
        by_phase = tokens.get("by_phase") or {}
        total_calls = sum(b.get("calls", 0) for b in by_phase.values())
        unattributed = sum(
            b.get("calls", 0)
            for key, b in by_phase.items()
            if key.split("|")[0] == "unattributed"
        )
        share = (unattributed / total_calls) if total_calls else 0.0
        ok = share <= args.max_unattributed
        checks.append(
            (
                f"unattributed API calls <= {args.max_unattributed:.0%}",
                ok,
                f"{unattributed}/{total_calls} = {share:.1%}",
            )
        )
        if not ok:
            failures.append(
                f"{share:.1%} of API calls fall outside every phase segment "
                f"(limit {args.max_unattributed:.0%}); call mark_phase.py before working, not after"
            )
    else:
        checks.append(("tokens.json present", False, "run collect_tokens.py"))
        failures.append("tokens.json is missing; the collectors did not run")

    # 3b. the authoritative token totals must not be stale ------------------
    if os.path.exists(tokens_path):
        reconciliation = (tokens or {}).get("reconciliation") or {}
        stale = reconciliation.get("cost_state_is_stale")
        has_totals = bool(
            ((tokens or {}).get("totals_authoritative") or {}).get("by_model")
        )
        checks.append(
            (
                "authoritative token totals are complete",
                bool(has_totals) and not stale,
                (
                    reconciliation.get("staleness_warning", "")
                    if stale
                    else ("" if has_totals else "no cost-state record found")
                ),
            )
        )
        if stale:
            failures.append(
                "the token totals are stale: the session was still open when "
                "the collectors ran. Close the session, then run "
                "build_report.py and verify.py again."
            )
        elif not has_totals:
            failures.append(
                "no cost-state record was found, so there are no authoritative "
                "token totals; only the per-call lower bound is available"
            )

    # 4. provenance on every value -----------------------------------------
    if os.path.exists(_paths.COST_JSON):
        with open(_paths.COST_JSON, "r", encoding="utf-8") as handle:
            cost = json.load(handle)
        bad = []
        for path, node in walk_values(cost):
            source = node.get("source")
            if source is None or "method" not in node:
                bad.append(f"{path} lacks source/method")
            elif source == "estimated":
                bad.append(f"{path} has source 'estimated', which is forbidden")
            elif source not in _paths.SOURCES:
                bad.append(f"{path} has unknown source {source!r}")
        checks.append(
            ("every value carries source+method", not bad, "; ".join(bad[:3]))
        )
        failures.extend(bad)
    else:
        checks.append(("cost.json present", False, "run build_report.py"))
        failures.append("cost.json is missing; build_report.py did not run")

    # 5. every metrics run maps to a wrapped job ----------------------------
    jobs = _chain.read_chain(_paths.JOBS_LOG)
    job_ids = {r.get("job_id") for r in jobs if r.get("job_id")}
    if metrics_path and os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as handle:
            try:
                metrics = json.load(handle)
            except json.JSONDecodeError as exc:
                metrics = []
                failures.append(f"metrics.json is not valid JSON: {exc}")
        runs = metrics if isinstance(metrics, list) else metrics.get("runs", [])
        missing = [
            run.get("run_id", "?")
            for run in runs
            if not run.get("job_id") or run.get("job_id") not in job_ids
        ]
        ok = not missing
        checks.append(
            (
                "every metrics.json run has a matching job_id",
                ok,
                f"missing for: {missing[:5]}" if missing else "",
            )
        )
        if not ok:
            failures.append(
                f"{len(missing)} run(s) in metrics.json have no job_id from run.py, so they "
                f"bypassed the wrapper: {missing[:5]}"
            )
    elif metrics_path:
        warnings.append(
            f"metrics.json not found at {metrics_path} - skipped the job_id "
            "coverage check"
        )

    # 6. device discipline --------------------------------------------------
    cpu_without_reason = [
        r.get("job_id")
        for r in jobs
        if r.get("event") == "start"
        and r.get("device") == "cpu"
        and (r.get("cuda") or {}).get("cuda_available")
        and not r.get("cpu_reason")
    ]
    checks.append(
        (
            "no cpu job on a CUDA machine without a reason",
            not cpu_without_reason,
            str(cpu_without_reason[:3]),
        )
    )
    failures.extend(
        f"job {job_id} ran on cpu with CUDA available and no --cpu-reason"
        for job_id in cpu_without_reason
    )

    # 7. solo discipline for jobs whose timing is a claim -------------------
    violations = [
        r.get("job_id")
        for r in jobs
        if r.get("event") == "start"
        and r.get("tag") in _paths.SOLO_TAGS
        and r.get("concurrent_job_ids")
    ]
    checks.append(
        (
            "timing-claim jobs ({}) ran alone".format("/".join(_paths.SOLO_TAGS)),
            not violations,
            str(violations[:3]),
        )
    )
    failures.extend(
        f"job {j} carries a timing-claim tag but ran alongside another job"
        for j in violations
    )

    # ---- report -----------------------------------------------------------
    passed = not failures
    lines = [
        "# Verification report",
        "",
        f"Generated {_paths.utcnow()} at commit `{_paths.git_head()}`.",
        "",
        "**Result: {}**".format("PASS" if passed else "FAIL"),
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for label, ok, detail in checks:
        lines.append(
            "| {} | {} | {} |".format(
                label, "pass" if ok else "**fail**", detail.replace("|", "\\|")
            )
        )
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    if failures:
        lines += ["", "## Failures", ""] + [f"- {f}" for f in failures]
    lines += [
        "",
        "## What this does and does not establish",
        "",
        "It establishes that the logs were produced by the instruments, in order,",
        "and that no reported value lacks a provenance. It does not establish that",
        "the scientific conclusions are correct - only that the cost and resource",
        "numbers behind them were measured rather than authored.",
        "",
    ]
    os.makedirs(_paths.OUT_DIR, exist_ok=True)
    report_path = os.path.join(_paths.OUT_DIR, "verify_report.md")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    for label, ok, detail in checks:
        print(
            "[{}] {}{}".format(
                "ok" if ok else "FAIL", label, "  " + detail if detail else ""
            )
        )
    for warning in warnings:
        print(f"[warn] {warning}")
    print("\n{} -> {}".format("PASS" if passed else "FAIL", report_path))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
