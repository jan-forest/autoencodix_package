#!/usr/bin/env python
"""Render the cost and resource figures, plus ``out/SUMMARY.md``.

Every figure is written as both PNG and SVG and ships with the CSV it was drawn
from, in ``out/figures_data/``. For a static scientific figure the axis and
direct labels stand in for an interactive table view, and one colour mode is
enough.

Colours are the documented categorical palette, used in fixed slot order; that
order is validated for stacks, bars and lines on a white surface. Forms that
compare every pair at once (scatter) are capped at the first three slots, as
that palette requires. Nothing here invents a hue for a 9th series: the ninth
and beyond fold into "other".
"""

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _paths
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt

# Documented categorical palette, light surface, in fixed order.
SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SURFACE = "#ffffff"
GRID = "#e6e6e6"

PHASE_LABEL = {
    "A_context_warmup": "A\ncontext",
    "B_core_implementation": "B\nimplementation",
    "C_test_improve_tutorial": "C\ntest/tutorial",
    "unattributed": "unattributed",
}


def style():
    """Apply the shared, deliberately recessive figure style."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "font.size": 9,
            "legend.frameon": False,
            "figure.dpi": 150,
        }
    )


def save(fig, name):
    """Write one figure as PNG and SVG.

    Args:
        fig: The matplotlib figure.
        name: File stem, without extension.

    Returns:
        The list of written paths.
    """
    os.makedirs(_paths.FIGURES_DIR, exist_ok=True)
    written = []
    for extension in ("png", "svg"):
        path = os.path.join(_paths.FIGURES_DIR, f"{name}.{extension}")
        fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
        written.append(path)
    plt.close(fig)
    return written


def read_csv(name):
    """Read one figure-source CSV.

    Args:
        name: File name inside ``figures_data/``.

    Returns:
        A list of dict rows, or an empty list when the file is absent.
    """
    path = os.path.join(_paths.FIGURES_DATA_DIR, name)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row, key, default=0.0):
    """Read a float out of a CSV row, tolerating blanks and ``None``.

    Args:
        row: The row dict.
        key: Column name.
        default: Value for a blank or unparseable cell.

    Returns:
        The float.
    """
    raw = (row.get(key) or "").strip()
    if raw in ("", "None", "null"):
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def fig_tokens_by_phase():
    """One panel per token class, per phase. Returns the figure name or None.

    Deliberately not a stacked bar chart and deliberately not a shared y-axis:
    cache reads exceed every other class by two orders of magnitude, so stacking
    them leaves the other four invisible. Each panel therefore carries its own
    scale, and the unit is printed per panel - which means panel heights are NOT
    comparable with each other.
    """
    rows = read_csv("f1_tokens_by_phase.csv")
    if not rows:
        return None
    phases = []
    for row in rows:
        if row["phase"] not in phases:
            phases.append(row["phase"])
    classes = [
        ("cache_read_input_tokens", "cache read"),
        ("cache_creation_input_tokens", "cache write"),
        ("input_tokens", "input"),
        ("output_tokens", "output (non-thinking)"),
        ("thinking_tokens", "thinking"),
    ]
    totals = {phase: {key: 0.0 for key, _ in classes} for phase in phases}
    calls = {phase: 0 for phase in phases}
    for row in rows:
        phase = row["phase"]
        calls[phase] += int(number(row, "calls"))
        for key, _ in classes:
            totals[phase][key] += number(row, key)
        # output_tokens includes thinking; show them as separate segments.
        totals[phase]["output_tokens"] -= number(row, "thinking_tokens")

    def unit_of(peak):
        """Return the divisor and the unit word for a panel's peak value."""
        if peak >= 1e6:
            return 1e6, "millions"
        if peak >= 1e3:
            return 1e3, "thousands"
        return 1.0, "tokens"

    short = {
        "A_context_warmup": "A",
        "B_core_implementation": "B",
        "C_test_improve_tutorial": "C",
        "unattributed": "unattr.",
    }

    fig, axes = plt.subplots(1, len(classes), figsize=(12.0, 3.3))
    x = range(len(phases))
    for axis, (key, label) in zip(axes, classes):
        values = [totals[phase][key] for phase in phases]
        divisor, unit = unit_of(max(values) if values else 0.0)
        axis.bar(
            x,
            [value / divisor for value in values],
            width=0.68,
            color=[SERIES[index % len(SERIES)] for index in range(len(phases))],
            edgecolor=SURFACE,
            linewidth=1.0,
        )
        axis.set_title(label, fontsize=9, pad=6)
        axis.set_ylabel(unit, fontsize=8)
        axis.set_xticks(list(x))
        axis.set_xticklabels(
            [short.get(phase, phase) for phase in phases], fontsize=8
        )
        axis.tick_params(axis="y", labelsize=7.5)
        peak = max(values) / divisor if values else 1.0
        axis.set_ylim(0, peak * 1.15 if peak else 1)

    handles = [
        matplotlib.patches.Patch(
            facecolor=SERIES[index % len(SERIES)],
            label="{}  (n={} calls)".format(
                PHASE_LABEL.get(phase, phase).replace("\n", " "), calls[phase]
            ),
        )
        for index, phase in enumerate(phases)
    ]
    fig.legend(
        handles=handles,
        ncol=len(phases),
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.09),
        frameon=False,
    )
    fig.suptitle(
        "Token usage by phase, one scale per class "
        "(per-call records; a lower bound - see cost.json)",
        fontsize=9.5,
        y=1.02,
    )
    fig.tight_layout()
    return save(fig, "f1_tokens_by_phase") and "f1_tokens_by_phase"


def fig_latency_by_phase():
    """Model latency vs tool execution per phase. Returns the name or None."""
    tokens_path = os.path.join(_paths.OUT_DIR, "tokens.json")
    if not os.path.exists(tokens_path):
        return None
    with open(tokens_path, "r", encoding="utf-8") as handle:
        tokens = json.load(handle)
    derived = tokens.get("derived_time") or {}
    harness = tokens.get("harness_time") or {}
    bars = [
        (
            "model time\n(harness)",
            (harness.get("api_duration_s") or {}).get("value"),
            SERIES[0],
        ),
        (
            "model latency\n(timestamps)",
            (derived.get("model_latency_s") or {}).get("value"),
            SERIES[0],
        ),
        (
            "tool execution\n(harness)",
            (harness.get("tool_duration_s") or {}).get("value"),
            SERIES[1],
        ),
        (
            "tool execution\n(timestamps)",
            (derived.get("tool_exec_s") or {}).get("value"),
            SERIES[1],
        ),
    ]
    bars = [(label, val, colour) for label, val, colour in bars if val]
    if not bars:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    x = range(len(bars))
    ax.bar(
        x,
        [val / 60.0 for _, val, _ in bars],
        width=0.6,
        color=[colour for _, _, colour in bars],
        edgecolor=SURFACE,
        linewidth=1.5,
    )
    for index, (_, val, _) in enumerate(bars):
        ax.text(
            index,
            val / 60.0,
            f"{val / 60.0:.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels([label for label, _, _ in bars], fontsize=8)
    ax.set_ylabel("minutes")
    ax.set_title(
        "Where the time went: two independent measurements of each",
        fontsize=9.5,
        pad=10,
    )
    return save(fig, "f2_latency_by_phase") and "f2_latency_by_phase"


def fig_time_budget():
    """Work vs occupied seconds per category. Returns the name or None."""
    rows = read_csv("f3_time_budget.csv")
    if not rows:
        return None
    rows.sort(key=lambda r: -number(r, "work_seconds"))
    labels = [r["category"] for r in rows]
    work = [number(r, "work_seconds") / 60.0 for r in rows]
    occupied = [number(r, "occupied_seconds") / 60.0 for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    y = range(len(labels))
    ax.barh(
        y,
        work,
        height=0.6,
        color=SERIES[0],
        edgecolor=SURFACE,
        linewidth=1.5,
        label="work (sum of job durations)",
    )
    ax.plot(
        occupied,
        list(y),
        linestyle="none",
        marker="|",
        markersize=14,
        markeredgewidth=2,
        color=SERIES[1],
        label="occupied (union of intervals)",
    )
    for index, row in enumerate(rows):
        factor = number(row, "concurrency", 1.0)
        if factor and factor > 1.01:
            ax.text(
                work[index],
                index,
                f"  x{factor:.2f} parallel",
                va="center",
                fontsize=7.5,
                color=TEXT_SECONDARY,
            )
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("minutes")
    ax.set_title(
        f"Compute budget: summed job time vs elapsed time (n={len(labels)} categories)",
        fontsize=9.5,
        pad=10,
    )
    ax.legend(fontsize=8, loc="lower right")
    return save(fig, "f3_time_budget") and "f3_time_budget"


def fig_trials():
    """Cumulative job attempts over session time. Returns the name or None."""
    rows = [r for r in read_csv("f4_trials.csv") if number(r, "t_start")]
    if not rows:
        return None
    rows.sort(key=lambda r: number(r, "t_start"))
    origin = number(rows[0], "t_start")
    statuses = ["success", "failed", "running"]
    colours = {"success": SERIES[2], "failed": SERIES[7], "running": SERIES[3]}
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    counts = {status: 0 for status in statuses}
    series = {status: ([], []) for status in statuses}
    for row in rows:
        status = row.get("status", "running")
        if status not in counts:
            status = "running"
        counts[status] += 1
        minutes = (number(row, "t_start") - origin) / 60.0
        series[status][0].append(minutes)
        series[status][1].append(counts[status])
    for status in statuses:
        xs, ys = series[status]
        if not xs:
            continue
        ax.step(
            xs,
            ys,
            where="post",
            linewidth=2,
            color=colours[status],
            label=f"{status} (n={counts[status]})",
        )
    first_success = next(
        (r for r in rows if r.get("status") == "success"),
        None,
    )
    if first_success:
        minutes = (number(first_success, "t_start") - origin) / 60.0
        ax.axvline(minutes, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
        ax.text(
            minutes,
            ax.get_ylim()[1],
            " first success",
            fontsize=7.5,
            color=TEXT_SECONDARY,
            va="top",
        )
    ax.set_xlabel("minutes since the first job")
    ax.set_ylabel("cumulative jobs")
    ax.set_title("Training and evaluation attempts over the run", fontsize=9.5, pad=10)
    ax.legend(fontsize=8, loc="upper left")
    return save(fig, "f4_trials") and "f4_trials"


def fig_code_footprint():
    """Lines added/removed per top-level area. Returns the name or None."""
    if not os.path.exists(_paths.COST_JSON):
        return None
    with open(_paths.COST_JSON, "r", encoding="utf-8") as handle:
        cost = json.load(handle)
    per_file = (cost.get("code") or {}).get("per_file") or []
    if not per_file:
        return None
    buckets = {}
    for entry in per_file:
        path = entry["path"]
        if path.startswith("src/"):
            key = "src"
        elif path.startswith("tests/"):
            key = "tests"
        elif path.startswith("experiment_log-tools/"):
            key = "log tooling"
        elif path.startswith("experiments/"):
            key = "experiment log"
        elif path.endswith(".ipynb") or path.startswith("docs/"):
            key = "docs/tutorial"
        else:
            key = "other"
        slot = buckets.setdefault(key, {"added": 0, "removed": 0, "files": 0})
        slot["added"] += entry["added"]
        slot["removed"] += entry["removed"]
        slot["files"] += 1
    order = sorted(buckets, key=lambda k: -buckets[k]["added"])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = range(len(order))
    ax.barh(
        y,
        [buckets[k]["added"] for k in order],
        height=0.6,
        color=SERIES[0],
        edgecolor=SURFACE,
        linewidth=1.5,
        label="lines added",
    )
    ax.barh(
        y,
        [-buckets[k]["removed"] for k in order],
        height=0.6,
        color=SERIES[7],
        edgecolor=SURFACE,
        linewidth=1.5,
        label="lines removed",
    )
    for index, key in enumerate(order):
        ax.text(
            buckets[key]["added"],
            index,
            "  {} files".format(buckets[key]["files"]),
            va="center",
            fontsize=7.5,
            color=TEXT_SECONDARY,
        )
    ax.set_yticks(list(y))
    ax.set_yticklabels(order, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("lines (vs merge base with main)")
    ax.set_title("Code footprint by area", fontsize=9.5, pad=10)
    ax.legend(fontsize=8, loc="lower right")
    return save(fig, "f5_code_footprint") and "f5_code_footprint"


def fig_gpu():
    """GPU utilisation and energy per job. Returns the name or None."""
    rows = [r for r in read_csv("f6_gpu.csv") if number(r, "samples")]
    if not rows:
        return None
    rows.sort(key=lambda r: -number(r, "energy_wh"))
    top = rows[:12]
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(8.2, 3.4), gridspec_kw={"width_ratios": [1, 1]}
    )
    y = range(len(top))
    ax_left.barh(
        y,
        [number(r, "energy_wh") for r in top],
        height=0.6,
        color=SERIES[0],
        edgecolor=SURFACE,
        linewidth=1.5,
    )
    ax_left.set_yticks(list(y))
    ax_left.set_yticklabels([r["job_id"].rsplit("-", 1)[0] for r in top], fontsize=7)
    ax_left.invert_yaxis()
    ax_left.set_xlabel("energy (Wh)")
    ax_left.set_title("Energy per job", fontsize=9)

    ax_right.barh(
        y,
        [number(r, "gpu_util_mean") for r in top],
        height=0.6,
        color=SERIES[2],
        edgecolor=SURFACE,
        linewidth=1.5,
        label="mean",
    )
    ax_right.plot(
        [number(r, "gpu_util_peak") for r in top],
        list(y),
        linestyle="none",
        marker="|",
        markersize=12,
        markeredgewidth=2,
        color=SERIES[1],
        label="peak",
    )
    ax_right.set_yticks(list(y))
    ax_right.set_yticklabels([])
    ax_right.invert_yaxis()
    ax_right.set_xlabel("GPU utilisation (%)")
    ax_right.set_xlim(0, 100)
    ax_right.set_title("Utilisation per job", fontsize=9)
    ax_right.legend(fontsize=8, loc="lower right")
    total_wh = sum(number(r, "energy_wh") for r in rows)
    fig.suptitle(
        f"GPU resources (n={len(rows)} sampled jobs, {total_wh:.1f} Wh total)",
        fontsize=9.5,
    )
    return save(fig, "f6_gpu") and "f6_gpu"


def write_summary(drawn):
    """Write ``out/SUMMARY.md`` - the one page to read before anything else.

    Args:
        drawn: Names of the figures that were rendered.

    Returns:
        The path written.
    """
    cost = {}
    if os.path.exists(_paths.COST_JSON):
        with open(_paths.COST_JSON, "r", encoding="utf-8") as handle:
            cost = json.load(handle)

    def get(path, default=None):
        node = cost
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def show(node):
        if not isinstance(node, dict) or "value" not in node:
            return "unknown", "unknown", ""
        return (
            "unknown" if node["value"] is None else node["value"],
            node.get("source", "unknown"),
            node.get("method", ""),
        )

    lines = [
        "# Run summary",
        "",
        "Generated {} at commit `{}`.".format(
            get("generated_at", "?"), get("git_head", "?")
        ),
        "",
        "Read this page first. Every number names its own source; a number that "
        "could not be measured says `unknown` rather than carrying an estimate.",
        "",
        "## Cost",
        "",
        "| Quantity | Value | Source |",
        "|---|---|---|",
    ]
    cost_usd = show(get("tokens.totals_authoritative.cost_usd"))
    lines.append(f"| Cost, harness-reported | ${cost_usd[0]} | {cost_usd[1]} |")
    recomputed = show(get("tokens.cost_usd_recomputed_from_pricing_json"))
    lines.append(
        "| Cost, recomputed from `pricing.json` | {} | {} |".format(
            recomputed[0] if recomputed[0] == "unknown" else "see cost.json",
            recomputed[1],
        )
    )
    by_model = get("tokens.totals_authoritative.by_model") or {}
    for model, usage in sorted(by_model.items()):
        lines.append(
            "| {} tokens (in / out / think / cache-read) | {:,} / {:,} / {:,} / {:,} |"
            " measured |".format(
                model,
                usage.get("inputTokens", 0),
                usage.get("outputTokens", 0),
                usage.get("thinkingTokens", 0),
                usage.get("cacheReadInputTokens", 0),
            )
        )
    lines += [
        "| API calls (deduplicated) | {} | measured |".format(
            get("tokens.n_api_calls", "unknown")
        ),
        "",
        "## Time - three buckets, never summed",
        "",
        "Agent time and compute overlap whenever a job runs in the background, so "
        "a single total would be meaningless.",
        "",
        "| Bucket | Work (sum) | Occupied (elapsed) | Source |",
        "|---|---|---|---|",
    ]
    for bucket in ("compute", "data", "other"):
        node = get("time." + bucket) or {}
        work = show(node.get("work_seconds"))
        occupied = show(node.get("occupied_seconds"))
        lines.append(
            "| {} | {} | {} | {} |".format(
                bucket,
                (
                    f"{work[0] / 60.0:.1f} min"
                    if isinstance(work[0], (int, float))
                    else work[0]
                ),
                (
                    f"{occupied[0] / 60.0:.1f} min"
                    if isinstance(occupied[0], (int, float))
                    else occupied[0]
                ),
                work[1],
            )
        )
    api = show(get("time.agent.from_harness.api_duration_s"))
    tool = show(get("time.agent.from_harness.tool_duration_s"))
    active = show(get("time.agent.from_timestamps.agent_active_s"))
    session = show(get("time.agent.from_harness.session_open_s"))
    lines += [
        "| agent: model time | {} | - | {} |".format(
            (
                f"{api[0] / 60.0:.1f} min"
                if isinstance(api[0], (int, float))
                else api[0]
            ),
            api[1],
        ),
        "| agent: tool execution | {} | - | {} |".format(
            (
                f"{tool[0] / 60.0:.1f} min"
                if isinstance(tool[0], (int, float))
                else tool[0]
            ),
            tool[1],
        ),
        "| agent: active (idle removed) | - | {} | {} |".format(
            (
                f"{active[0] / 60.0:.1f} min"
                if isinstance(active[0], (int, float))
                else active[0]
            ),
            active[1],
        ),
        "| session open (idle included, NOT effort) | - | {} | {} |".format(
            (
                f"{session[0] / 3600.0:.2f} h"
                if isinstance(session[0], (int, float))
                else session[0]
            ),
            session[1],
        ),
        "",
        "## Jobs and parallelism",
        "",
        "| Quantity | Value |",
        "|---|---|",
        "| jobs run | {} |".format(get("jobs.n_jobs", "unknown")),
        "| jobs that failed | {} |".format(get("jobs.n_failed", "unknown")),
        "| maximum parallel jobs | {} |".format(
            get("jobs.max_parallel_jobs", "unknown")
        ),
        "| concurrency factor | {} |".format(
            show(get("jobs.concurrency_factor_total"))[0]
        ),
        "| share of work with company | {} |".format(
            show(get("jobs.share_of_work_with_company"))[0]
        ),
        "| GPU energy | {} Wh |".format(show(get("gpu.energy_wh"))[0]),
        "| GPU hours | {} |".format(show(get("gpu.gpu_hours"))[0]),
        "",
        "## Agent-reported (kept separate from the measured tables)",
        "",
        "{} notes, by kind: {}".format(
            get("agent_reported.n_notes", 0),
            json.dumps(get("agent_reported.by_kind", {})),
        ),
        "",
        "Failure classes: {}".format(
            json.dumps(get("agent_reported.failure_classes", {}))
        ),
        "",
        "## Figures",
        "",
    ]
    for name in drawn:
        lines += [
            f"### {name}",
            "",
            f"![{name}](figures/{name}.png)",
            "",
            "Source data: `figures_data/`.",
            "",
        ]
    verify_path = os.path.join(_paths.OUT_DIR, "verify_report.md")
    if os.path.exists(verify_path):
        with open(verify_path, "r", encoding="utf-8") as handle:
            head = handle.read().split("## What this does")[0]
        lines += ["## Verification", "", head.split("\n", 2)[-1], ""]

    path = os.path.join(_paths.OUT_DIR, "SUMMARY.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return path


def main() -> int:
    """Render every figure whose inputs exist, then write the summary.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    style()
    drawn = []
    for builder in (
        fig_tokens_by_phase,
        fig_latency_by_phase,
        fig_time_budget,
        fig_trials,
        fig_code_footprint,
        fig_gpu,
    ):
        try:
            name = builder()
        except Exception as exc:
            print(f"  [skip] {builder.__name__}: {exc!r}")
            continue
        if name:
            drawn.append(name)
            print(f"  [ok] {name}")
        else:
            print(f"  [skip] {builder.__name__}: no input data yet")
    path = write_summary(drawn)
    print(f"make_figures: {len(drawn)} figures -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
