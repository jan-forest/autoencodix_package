"""Shared constants and small helpers for the experiment log tools."""

import datetime
import os
import subprocess
from typing import Optional

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
OUT_DIR = os.path.join(TOOLS_DIR, "out")

PHASES_LOG = os.path.join(OUT_DIR, "phases.jsonl")
JOBS_LOG = os.path.join(OUT_DIR, "jobs.jsonl")
NOTES_LOG = os.path.join(OUT_DIR, "notes.jsonl")
GPU_DIR = os.path.join(OUT_DIR, "gpu")
ENVIRONMENT_JSON = os.path.join(OUT_DIR, "environment.json")
COST_JSON = os.path.join(OUT_DIR, "cost.json")
FIGURES_DATA_DIR = os.path.join(OUT_DIR, "figures_data")
FIGURES_DIR = os.path.join(OUT_DIR, "figures")

#: The only phase ids the loggers accept.
PHASES = ("A_context_warmup", "B_core_implementation", "C_test_improve_tutorial")

#: The only job categories ``run.py`` accepts. Anything else is rejected, so
#: that the category axis of the cost figures cannot silently grow a bucket.
CATEGORIES = (
    "env_setup",
    "data_fetch",
    "data_prepare",
    "ae_training",
    "ae_evaluation",
    "test_suite",
    "notebook_execution",
    "collect_verify",
)

#: Categories that count as autoencoder compute in the three top-level buckets.
COMPUTE_CATEGORIES = (
    "ae_training",
    "ae_evaluation",
    "test_suite",
    "notebook_execution",
)

#: Categories that count as data handling.
DATA_CATEGORIES = ("data_fetch", "data_prepare")

#: Evaluation blocks whose timings are claims, so they must run alone.
SOLO_TAGS = ("6.1", "6.3", "tutorial")

#: Vocabulary for the provenance of every reported value. "estimated" is
#: deliberately absent: a number that cannot be measured is "unknown".
SOURCES = ("measured", "derived", "reported_by_agent", "unknown")


def utcnow() -> str:
    """Return the current UTC time as an ISO-8601 string with a ``Z`` suffix."""
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .replace(tzinfo=None)
        .isoformat(timespec="milliseconds")
        + "Z"
    )


def git_head(cwd: Optional[str] = None) -> str:
    """Return the current commit SHA, or ``"unknown"`` outside a repository.

    Args:
        cwd: Directory to ask in; defaults to the repository root.

    Returns:
        The 40-character SHA or ``"unknown"``.
    """
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=cwd or REPO_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def git_branch(cwd: Optional[str] = None) -> str:
    """Return the current branch name, or ``"unknown"``.

    Args:
        cwd: Directory to ask in; defaults to the repository root.

    Returns:
        The branch name or ``"unknown"``.
    """
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=cwd or REPO_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def value(val, source, method=""):
    """Wrap a reported value together with its provenance.

    Every number in ``cost.json`` goes through this, so that no figure can be
    read without also reading how it was obtained.

    Args:
        val: The value itself; ``None`` together with source ``"unknown"``.
        source: One of :data:`SOURCES`.
        method: How it was obtained - the formula for ``derived``, the
            instrument for ``measured``.

    Returns:
        A dict with ``value``, ``source`` and ``method``.

    Raises:
        ValueError: If ``source`` is outside the vocabulary.
    """
    if source not in SOURCES:
        raise ValueError(
            f"source {source!r} is not one of {SOURCES}; 'estimated' is not allowed, "
            "use 'unknown'"
        )
    return {"value": val, "source": source, "method": method}


def union_seconds(intervals):
    """Total length of the union of ``intervals``.

    With parallel jobs the sum of durations exceeds the elapsed time; this
    returns the elapsed part, so that the two can be reported side by side.

    Args:
        intervals: Iterable of ``(start, end)`` pairs as epoch floats.

    Returns:
        The union length in seconds.
    """
    merged = []
    current_start = None
    current_end = None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                merged.append((current_start, current_end))
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        merged.append((current_start, current_end))
    return sum(end - start for start, end in merged)
