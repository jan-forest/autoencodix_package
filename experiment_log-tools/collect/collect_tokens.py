#!/usr/bin/env python
"""Collect token usage and model/tool time from the Claude Code session transcripts.

Ground truth, and why there are two series
------------------------------------------
Claude Code writes one JSONL per session to
``~/.claude/projects/<slugified-cwd>/<session-uuid>.jsonl``. Two different
things in it carry usage, and they do **not** agree:

1. ``type == "assistant"`` records carry ``message.usage`` per API call, with a
   ``timestamp``. These are the only records that can be attributed to a phase.
2. A single ``type == "cost-state"`` record carries ``modelUsage`` per model
   plus ``totalCostUSD``, ``totalAPIDuration``, ``totalToolDuration`` and
   ``totalDuration``. These are the harness's own accounting.

Measured on attempt 1 (session e8539d4f, 193 deduplicated calls), summing the
per-call usage gives input 384 / output 219,499 / cache-read 37,925,958, while
``cost-state`` gives input 3,867 / output 228,401 / cache-read 38,234,564 for
the same session. The per-call sum is a **lower bound**: title generation and
the per-turn classifier are billed as separate model calls that have no
``assistant`` record at all (attempt 1 shows 104 ``ai-title`` records and a
haiku entry in ``modelUsage`` with no corresponding assistant record).

So this collector reports both and never silently prefers one:

* ``totals`` comes from ``cost-state`` - authoritative, includes every billed
  call, carries the harness's own ``costUSD``.
* ``by_phase`` comes from per-call records, which is the only timestamped
  series, and is reported as *shares* alongside absolute lower-bound counts.
* ``reconciliation`` states the gap between the two explicitly.

The agent writes none of this. If ``cost-state`` is absent - a crashed session -
the totals are reported with source ``unknown`` rather than being replaced by
the lower bound.
"""

import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _chain
import _paths

USAGE_FIELDS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


def transcript_dir_for(path):
    """Return the transcript directory Claude Code uses for a working directory.

    Args:
        path: Absolute path of the clone the agent worked in.

    Returns:
        The absolute path of the session directory (which may not exist).
    """
    slug = os.path.abspath(path).replace("/", "-")
    return os.path.expanduser(os.path.join("~/.claude/projects", slug))


def load_sessions(transcript_dir, cwd_filter, branch_filter):
    """Read every session file, keeping entries from this experiment.

    Args:
        transcript_dir: Directory holding ``<session-uuid>.jsonl`` files.
        cwd_filter: Only keep entries whose ``cwd`` is this path, or "" for all.
        branch_filter: Only keep entries on this git branch, or "" for all.

    Returns:
        ``(entries, files, skipped, dropped)``: the kept records, the session
        files they came from, a count of unparseable lines, and the session
        files excluded as not belonging to this experiment.

    Raises:
        SystemExit: If the directory holds no session file at all.
    """
    files = sorted(glob.glob(os.path.join(transcript_dir, "*.jsonl")))
    if not files:
        raise SystemExit(
            f"No session transcript found in {transcript_dir}.\n"
            "The slug is the absolute clone path with '/' replaced by '-'; "
            "pass --transcript-dir if the clone has moved."
        )
    entries = []
    skipped = 0
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                record["_file"] = os.path.basename(path)
                entries.append(record)
    # A cost-state record carries no cwd and no gitBranch of its own, so it
    # cannot be filtered directly. Decide per FILE whether the session belongs
    # to this experiment - by the branch and cwd its other records carry - and
    # keep that file's cost-state only if it does. Without this, an unrelated
    # session sitting in the same project directory would add its tokens to the
    # totals.
    kept_files = set()
    per_file = collections.defaultdict(list)
    for entry in entries:
        per_file[entry["_file"]].append(entry)
    for name, records in per_file.items():
        branches = {r.get("gitBranch") for r in records if r.get("gitBranch")}
        cwds = {r.get("cwd") for r in records if r.get("cwd")}
        branch_ok = (not branch_filter) or (not branches) or (branch_filter in branches)
        cwd_ok = (not cwd_filter) or (not cwds) or (cwd_filter in cwds)
        if branch_ok and cwd_ok:
            kept_files.add(name)
    dropped = sorted(set(per_file) - kept_files)

    entries = [e for e in entries if e["_file"] in kept_files]
    if cwd_filter:
        entries = [
            e
            for e in entries
            if e.get("cwd") in (None, "", cwd_filter) or e.get("type") == "cost-state"
        ]
    if branch_filter:
        entries = [
            e
            for e in entries
            if e.get("gitBranch") in (None, "", branch_filter)
            or e.get("type") == "cost-state"
        ]
    return entries, sorted(kept_files), skipped, dropped


def dedup_calls(entries):
    """Deduplicate assistant records into one entry per API call.

    One response arrives as several ``assistant`` records, one per content
    block, each repeating the *same* usage (verified on attempt 1: three
    records for one ``requestId`` all carrying ``out=243 in=2 cr=17246``).
    Summing them would multiply the usage, so they are collapsed by
    ``requestId``.

    Args:
        entries: All transcript records.

    Returns:
        A list of ``(record, usage)`` pairs, one per distinct ``requestId``.
    """
    best = {}
    for record in entries:
        if record.get("type") != "assistant":
            continue
        request_id = record.get("requestId")
        if request_id is None:
            # No requestId: fall back to the record uuid so it is not dropped.
            request_id = "uuid:" + str(record.get("uuid"))
        usage = (record.get("message") or {}).get("usage") or {}
        previous = best.get(request_id)
        if previous is None or (usage.get("output_tokens") or 0) > (
            previous[1].get("output_tokens") or 0
        ):
            best[request_id] = (record, usage)
    return list(best.values())


def phase_segments():
    """Build the phase segments from the chained phase log.

    Returns:
        A list of dicts with ``phase``, ``tag``, ``t_start``, ``t_end``.

    Raises:
        SystemExit: If the chain does not verify.
    """
    ok, problem = _chain.verify(_paths.PHASES_LOG)
    if not ok:
        raise SystemExit(f"phases.jsonl chain is broken: {problem}")
    records = _chain.read_chain(_paths.PHASES_LOG)
    segments = []
    open_segment = None
    for record in records:
        if record.get("event") == "enter":
            if open_segment is not None:
                open_segment["t_end"] = record["t"]
                segments.append(open_segment)
            open_segment = {
                "phase": record["phase"],
                "tag": record.get("tag", ""),
                "t_start": record["t"],
                "t_end": None,
            }
        elif record.get("event") == "exit" and open_segment is not None:
            open_segment["t_end"] = record["t"]
            segments.append(open_segment)
            open_segment = None
    if open_segment is not None:
        open_segment["t_end"] = float("inf")
        segments.append(open_segment)
    return segments


def phase_of(epoch, segments):
    """Return the phase id covering ``epoch``, or ``"unattributed"``.

    Args:
        epoch: Epoch seconds.
        segments: Output of :func:`phase_segments`.

    Returns:
        The phase id or ``"unattributed"``.
    """
    for segment in segments:
        if segment["t_start"] <= epoch <= segment["t_end"]:
            return segment["phase"]
    return "unattributed"


def iso_to_epoch(stamp):
    """Convert an ISO-8601 ``...Z`` timestamp to epoch seconds.

    Args:
        stamp: The timestamp string, or None.

    Returns:
        Epoch seconds as a float, or None when unparseable.
    """
    if not stamp:
        return None
    import datetime

    text = stamp.replace("Z", "+00:00")
    try:
        return datetime.datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _reliability(reconciliation, field):
    """Describe how trustworthy a per-phase split of one token class is.

    Args:
        reconciliation: The reconciliation block.
        field: The token class.

    Returns:
        A one-line verdict for a reader of the figures.
    """
    gap = reconciliation[field].get("missing_pct")
    if gap is None:
        return "unknown: no authoritative total for this class"
    if reconciliation.get("cost_state_is_stale") and gap < 0:
        return (
            "solid, but the authoritative total is stale: per-call records "
            "already exceed it by {:.1f} %, because the session was still "
            "open. Re-run after closing it.".format(abs(gap))
        )
    if abs(gap) <= 10:
        return "solid: per-call records account for {:.1f} % of the total".format(
            100.0 - abs(gap)
        )
    return (
        "weak: per-call records miss {:.1f} % of the total, so a per-phase "
        "split of this class is an extrapolation, not a measurement".format(gap)
    )


def main() -> int:
    """Collect token and time series and write ``out/tokens.json``.

    Returns:
        Process exit code; non-zero on a structural problem.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transcript-dir",
        default="",
        help="Override the session directory. Default: derived from the repo path.",
    )
    parser.add_argument(
        "--cwd-filter",
        default=_paths.REPO_ROOT,
        help="Keep only entries whose cwd is this. Pass '' to keep all.",
    )
    parser.add_argument(
        "--branch-filter",
        default="__current__",
        help="Keep only entries on this branch. Default: the current branch. "
        "Pass an empty string to keep every branch.",
    )
    parser.add_argument("--out", default=os.path.join(_paths.OUT_DIR, "tokens.json"))
    args = parser.parse_args()

    transcript_dir = args.transcript_dir or transcript_dir_for(_paths.REPO_ROOT)
    branch_filter = (
        _paths.git_branch()
        if args.branch_filter == "__current__"
        else args.branch_filter
    )
    entries, files, skipped, dropped = load_sessions(
        transcript_dir, args.cwd_filter, branch_filter
    )

    segments = phase_segments()
    calls = dedup_calls(entries)

    # --- per-call series: the only one that can be attributed to a phase ----
    by_phase = collections.defaultdict(lambda: collections.Counter())
    per_call_rows = []
    sidechain = collections.Counter()
    for record, usage in calls:
        epoch = iso_to_epoch(record.get("timestamp"))
        phase = phase_of(epoch, segments) if epoch is not None else "unattributed"
        model = (record.get("message") or {}).get("model", "unknown")
        is_side = bool(record.get("isSidechain"))
        bucket = by_phase[(phase, model, "sidechain" if is_side else "main")]
        for field in USAGE_FIELDS:
            bucket[field] += usage.get(field) or 0
        bucket["thinking_tokens"] += (usage.get("output_tokens_details") or {}).get(
            "thinking_tokens"
        ) or 0
        bucket["calls"] += 1
        sidechain["sidechain" if is_side else "main"] += 1
        per_call_rows.append(
            {
                "timestamp": record.get("timestamp"),
                "epoch": epoch,
                "phase": phase,
                "model": model,
                "sidechain": is_side,
                "thinking_ms": record.get("thinkingDurationMs"),
                **{f: usage.get(f) or 0 for f in USAGE_FIELDS},
            }
        )

    # --- time decomposition from consecutive timestamps --------------------
    stamped = sorted(
        [
            (iso_to_epoch(e.get("timestamp")), e)
            for e in entries
            if e.get("timestamp") and e.get("type") in ("assistant", "user")
        ],
        key=lambda pair: (pair[0] is None, pair[0]),
    )
    stamped = [(t, e) for t, e in stamped if t is not None]
    model_latency = 0.0
    tool_exec = 0.0
    for index in range(1, len(stamped)):
        previous_t, previous_e = stamped[index - 1]
        current_t, current_e = stamped[index]
        delta = current_t - previous_t
        if delta < 0 or delta > 3600:
            continue
        if current_e.get("type") == "assistant" and previous_e.get("type") == "user":
            model_latency += delta
        elif current_e.get("type") == "user" and previous_e.get("type") == "assistant":
            tool_exec += delta

    idle_threshold = 600.0
    wall = 0.0
    removed_gaps = 0
    if stamped:
        for index in range(1, len(stamped)):
            delta = stamped[index][0] - stamped[index - 1][0]
            if delta > idle_threshold:
                removed_gaps += 1
            else:
                wall += delta

    # --- cost-state: the authoritative totals ------------------------------
    cost_states = [e for e in entries if e.get("type") == "cost-state"]
    totals = {}
    harness_time = {}
    if cost_states:
        merged = collections.Counter()
        cost_usd = 0.0
        for state in cost_states:
            for model, usage in (state.get("modelUsage") or {}).items():
                for key, val in usage.items():
                    if isinstance(val, (int, float)) and key != "costUSD":
                        merged[(model, key)] += val
                cost_usd += usage.get("costUSD") or 0.0
        per_model = collections.defaultdict(dict)
        for (model, key), val in merged.items():
            per_model[model][key] = val
        totals = {
            "by_model": dict(per_model),
            "cost_usd": _paths.value(
                round(cost_usd, 4),
                "measured",
                "sum of cost-state.modelUsage[*].costUSD, written by Claude Code",
            ),
            "n_cost_state_records": len(cost_states),
        }
        harness_time = {
            "api_duration_s": _paths.value(
                round(
                    sum(s.get("totalAPIDuration", 0) for s in cost_states) / 1000.0, 1
                ),
                "measured",
                "cost-state.totalAPIDuration (ms), model time",
            ),
            "tool_duration_s": _paths.value(
                round(
                    sum(s.get("totalToolDuration", 0) for s in cost_states) / 1000.0, 1
                ),
                "measured",
                "cost-state.totalToolDuration (ms), tool execution incl. training",
            ),
            "session_open_s": _paths.value(
                round(sum(s.get("totalDuration", 0) for s in cost_states) / 1000.0, 1),
                "measured",
                "cost-state.totalDuration (ms). NOTE: this is how long the "
                "session was open, idle included; it is NOT working time and "
                "must not be reported as agent effort.",
            ),
        }
    else:
        totals = {
            "by_model": {},
            "cost_usd": _paths.value(
                None, "unknown", "no cost-state record in any session file"
            ),
            "n_cost_state_records": 0,
        }
        harness_time = {
            key: _paths.value(None, "unknown", "no cost-state record")
            for key in ("api_duration_s", "tool_duration_s", "session_open_s")
        }

    # --- reconciliation between the two series -----------------------------
    lower_bound = collections.Counter()
    for bucket in by_phase.values():
        for key, val in bucket.items():
            lower_bound[key] += val
    reconciliation = {}
    if totals["by_model"]:
        authoritative = collections.Counter()
        name_map = {
            "input_tokens": "inputTokens",
            "output_tokens": "outputTokens",
            "cache_read_input_tokens": "cacheReadInputTokens",
            "cache_creation_input_tokens": "cacheCreationInputTokens",
            "thinking_tokens": "thinkingTokens",
        }
        for usage in totals["by_model"].values():
            for ours, theirs in name_map.items():
                authoritative[ours] += usage.get(theirs, 0)
        for field in name_map:
            got = lower_bound.get(field, 0)
            want = authoritative.get(field, 0)
            reconciliation[field] = {
                "per_call_sum": got,
                "cost_state": want,
                "missing": want - got,
                "missing_pct": (
                    round(100.0 * (want - got) / want, 2) if want else None
                ),
            }
        # cost-state is written by the harness as the session proceeds, and it
        # LAGS a session that is still open. startTime + totalDuration gives
        # the moment it last accounted for; per-call records after that moment
        # are work it does not yet include, which shows up as a NEGATIVE gap.
        as_of = None
        for state in cost_states:
            start_ms = state.get("startTime")
            total_ms = state.get("totalDuration")
            if start_ms and total_ms:
                candidate = (start_ms + total_ms) / 1000.0
                as_of = candidate if as_of is None else max(as_of, candidate)
        last_call = max(
            (row["epoch"] for row in per_call_rows if row.get("epoch")), default=None
        )
        stale = bool(as_of and last_call and last_call > as_of + 60)
        reconciliation["cost_state_as_of_epoch"] = as_of
        reconciliation["last_api_call_epoch"] = last_call
        reconciliation["cost_state_is_stale"] = stale
        if stale:
            reconciliation["staleness_warning"] = (
                "cost-state last accounted for work {:.0f} s before the final "
                "API call, so the authoritative totals are INCOMPLETE. They "
                "become exact once the session is closed: re-run "
                "build_report.py after closing the session.".format(last_call - as_of)
            )
        reconciliation["explanation"] = (
            "Per-call assistant records are a lower bound: title generation and "
            "the per-turn classifier are billed model calls with no assistant "
            "record. Use cost_state for totals and the per-call series only for "
            "phase shares."
        )

    # --- per-phase, scaled to the authoritative totals --------------------
    # Per-call records are the only timestamped series, so they are the only
    # way to split tokens by phase; but they are a lower bound, and the gap
    # differs per class. Scaling each class's per-phase SHARES up to the
    # cost-state total gives a usable per-phase series, at the cost of one
    # stated assumption: that the calls with no assistant record (title
    # generation, the per-turn classifier) are distributed across phases like
    # the calls that do have one. That is plausible - they fire per turn - but
    # it is an assumption, so the result is "derived", never "measured".
    by_phase_scaled = {}
    if reconciliation:
        totals_by_class = {
            field: reconciliation[field]["cost_state"]
            for field in reconciliation
            if isinstance(reconciliation[field], dict)
        }
        phase_sums = collections.defaultdict(lambda: collections.Counter())
        for key, bucket in by_phase.items():
            for field, val in bucket.items():
                phase_sums[key[0]][field] += val
        for phase, bucket in phase_sums.items():
            scaled = {}
            for field, total in totals_by_class.items():
                observed = lower_bound.get(field, 0)
                scaled[field] = (
                    int(round(total * bucket.get(field, 0) / observed))
                    if observed
                    else None
                )
            by_phase_scaled[phase] = scaled

    payload = {
        "schema_version": 2,
        "transcript_dir": transcript_dir,
        "session_files": files,
        "session_files_excluded": dropped,
        "unparseable_lines": skipped,
        "filters": {"cwd": args.cwd_filter, "branch": branch_filter},
        "n_api_calls_deduplicated": len(calls),
        "calls_main_vs_sidechain": dict(sidechain),
        "totals_authoritative": totals,
        "harness_time": harness_time,
        "per_call_lower_bound": dict(lower_bound),
        "reconciliation": reconciliation,
        "by_phase": {
            "{}|{}|{}".format(*key): dict(val) for key, val in by_phase.items()
        },
        "by_phase_scaled": {
            "note": (
                "Per-phase counts scaled so each token class sums to the "
                "cost-state total. Assumes the untimestamped billed calls "
                "(title generation, per-turn classifier) are distributed "
                "across phases like the timestamped ones. source=derived."
            ),
            "reliability_by_class": {
                field: _reliability(reconciliation, field)
                for field in (reconciliation or {})
                if isinstance(reconciliation.get(field), dict)
            },
            "phases": by_phase_scaled,
        },
        "derived_time": {
            "model_latency_s": _paths.value(
                round(model_latency, 1),
                "derived",
                "sum over consecutive (user -> assistant) timestamp gaps < 3600 s",
            ),
            "tool_exec_s": _paths.value(
                round(tool_exec, 1),
                "derived",
                "sum over consecutive (assistant -> user) timestamp gaps < 3600 s",
            ),
            "agent_active_s": _paths.value(
                round(wall, 1),
                "derived",
                f"transcript span minus idle gaps > {idle_threshold:.0f} s ({removed_gaps} gaps removed)",
            ),
            "idle_gaps_removed": removed_gaps,
            "idle_threshold_s": idle_threshold,
        },
        "per_call_rows": per_call_rows,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, default=str)
    print(
        f"collect_tokens: {len(calls)} calls, {len(files)} session files -> {args.out}"
    )
    if reconciliation:
        worst = max(
            (
                abs(v["missing_pct"])
                for k, v in reconciliation.items()
                if isinstance(v, dict) and v.get("missing_pct") is not None
            ),
            default=0.0,
        )
        print(
            f"  reconciliation: per-call sum is up to {worst:.1f} % below cost-state "
            "(expected; see 'explanation')"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
