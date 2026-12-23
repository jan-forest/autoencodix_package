#!/usr/bin/env python
"""Record a manual observation in the separate, agent-authored channel.

Everything written here is stamped ``source = reported_by_agent`` and is
reported in its own section of the summary. It is never merged into the
measured tables. This exists so that observations which no instrument captures
- a failure found while reading code, a dead end, a decision - have somewhere
to go *other than* the machine-written logs, which the agent must not touch.

Usage:
    python experiment_log-tools/note.py --kind failure \
        --failure-class data_handling \
        --text "dataset.metadata is a dict of DataFrames for tabular data"
    python experiment_log-tools/note.py --kind decision --text "..." --job-id <id>
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _chain
import _paths

KINDS = (
    "failure",  # something broke; pair with --failure-class
    "fix",  # what was changed in response
    "decision",  # a choice made, with its reason
    "dead_end",  # an approach abandoned
    "information_gap",  # the paper did not say; had to read the reference code
    "ask_human",  # a point where a human would have been asked
    "milestone",  # a phase of work reached
    "observation",  # anything else worth keeping
)

FAILURE_CLASSES = (
    "data_handling",
    "api_misuse",
    "shape_mismatch",
    "numerical",
    "convergence",
    "dependency_env",
    "test_failure",
    "resource",
    "other",
)


def main() -> int:
    """Parse arguments and append one note.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=list(KINDS))
    parser.add_argument("--text", required=True, help="The observation itself.")
    parser.add_argument(
        "--failure-class",
        default="",
        choices=[""] + list(FAILURE_CLASSES),
        help="Required when --kind failure.",
    )
    parser.add_argument(
        "--job-id",
        default="",
        help="Job this refers to, if any, so the collector can line them up.",
    )
    parser.add_argument(
        "--fix-attempt",
        type=int,
        default=0,
        help="How many substantively different fixes have been tried for this "
        "failure. The spec stops the run at 5.",
    )
    args = parser.parse_args()

    if args.kind == "failure" and not args.failure_class:
        parser.error("--kind failure requires --failure-class")

    phases = _chain.read_chain(_paths.PHASES_LOG)
    entered = [r for r in phases if r.get("event") == "enter"]
    exited = [r for r in phases if r.get("event") == "exit"]
    phase_now = entered[-1]["phase"] if len(entered) > len(exited) else ""

    record = _chain.append(
        _paths.NOTES_LOG,
        {
            "kind": args.kind,
            "text": args.text,
            "failure_class": args.failure_class,
            "job_id": args.job_id,
            "fix_attempt": args.fix_attempt,
            "source": "reported_by_agent",
            "phase_at_write": phase_now,
            "t": time.time(),
            "timestamp": _paths.utcnow(),
            "git_head": _paths.git_head(),
        },
    )
    print("note {} recorded (seq {})".format(record["kind"], record["seq"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
