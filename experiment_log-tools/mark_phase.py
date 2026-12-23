#!/usr/bin/env python
"""Append a phase marker to the chained phase log.

The agent calls this at every transition between the three phases, *before*
doing the work of the new phase. Re-entry is expected (debugging falls back to
B_core_implementation) and each re-entry opens a new segment; the collector
intersects API-call and job timestamps with the segments, and anything outside
a segment is reported as ``unattributed`` rather than redistributed.

Usage:
    python experiment_log-tools/mark_phase.py B_core_implementation --why "..."
    python experiment_log-tools/mark_phase.py C_test_improve_tutorial --tag 6.2 --why "..."
    python experiment_log-tools/mark_phase.py --end --why "run finished"
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _chain
import _paths


def main() -> int:
    """Parse arguments and append one phase marker.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        nargs="?",
        choices=list(_paths.PHASES),
        help="Phase being entered. Omit together with --end to close the last one.",
    )
    parser.add_argument(
        "--why",
        required=True,
        help="One sentence on what this phase segment is for. Recorded verbatim.",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Optional sub-tag, e.g. the evaluation block 6.1|6.2|6.3|6.4.",
    )
    parser.add_argument(
        "--end",
        action="store_true",
        help="Close the current segment without opening a new one.",
    )
    args = parser.parse_args()

    if args.end and args.phase:
        parser.error("--end closes the current segment; do not also name a phase")
    if not args.end and not args.phase:
        parser.error("name a phase, or pass --end")

    records = _chain.read_chain(_paths.PHASES_LOG)
    open_segments = [r for r in records if r.get("event") == "enter"]
    closed = [r for r in records if r.get("event") == "exit"]
    if args.end and len(open_segments) <= len(closed):
        print("No open phase segment to close.", file=sys.stderr)
        return 1

    record = _chain.append(
        _paths.PHASES_LOG,
        {
            "event": "exit" if args.end else "enter",
            "phase": args.phase
            or (open_segments[-1]["phase"] if open_segments else ""),
            "tag": args.tag,
            "why": args.why,
            "t": time.time(),
            "timestamp": _paths.utcnow(),
            "git_head": _paths.git_head(),
            "git_branch": _paths.git_branch(),
        },
    )
    print(
        "phase {} {} (seq {}){}".format(
            record["event"],
            record["phase"],
            record["seq"],
            " tag=" + record["tag"] if record["tag"] else "",
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
