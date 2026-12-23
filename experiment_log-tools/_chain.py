"""Hash-chained, append-only JSONL writer.

Every record carries ``seq``, ``prev_hash`` and ``hash``, where

    hash = sha256(prev_hash + canonical_json(record_without_hash))

so that editing, reordering or deleting any earlier record breaks the chain at
that point and every point after it. This is the mechanism that makes the logs
of this experiment non-fabricable after the fact: a hand-edited row cannot be
made to verify without recomputing every following hash, and the collector
refuses to aggregate a broken chain.

The writer is deliberately dependency-free and tolerant of concurrent writers
(``run.py`` may append from several processes at once): it takes an exclusive
``flock`` on the target file for the whole read-tail-then-append cycle.
"""

import fcntl
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

GENESIS = "0" * 64


def canonical_json(obj: Any) -> str:
    """Serialise ``obj`` so that the same content always gives the same bytes.

    Args:
        obj: Any JSON-serialisable object.

    Returns:
        A compact JSON string with sorted keys.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def record_hash(prev_hash: str, payload: Dict[str, Any]) -> str:
    """Compute the chain hash of one record.

    Args:
        prev_hash: Hash of the preceding record, or :data:`GENESIS` for the first.
        payload: The record without its own ``hash`` field.

    Returns:
        The hex sha256 digest.
    """
    return hashlib.sha256(
        (prev_hash + canonical_json(payload)).encode("utf-8")
    ).hexdigest()


def read_chain(path: str) -> List[Dict[str, Any]]:
    """Read every record of a chained log.

    Args:
        path: Path to the JSONL file. A missing file reads as empty.

    Returns:
        The records in file order.

    Raises:
        ValueError: If a line is not valid JSON.
    """
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} is not valid JSON: {exc}")
    return out


def append(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Append one record to a chained log, under an exclusive lock.

    Args:
        path: Path to the JSONL file; created with its parents if absent.
        payload: The record's own fields. ``seq``, ``prev_hash`` and ``hash``
            are added here and must not be present.

    Returns:
        The record as written, including the chain fields.

    Raises:
        ValueError: If ``payload`` already carries a chain field.
    """
    for reserved in ("seq", "prev_hash", "hash"):
        if reserved in payload:
            raise ValueError(
                f"{reserved!r} is set by the chain writer, not by the caller"
            )
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    # "a+" so the file is created if missing; the lock covers read-tail+append,
    # which is what makes concurrent writers safe.
    with open(path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0)
            existing = [line for line in handle.read().splitlines() if line.strip()]
            if existing:
                last = json.loads(existing[-1])
                seq = int(last["seq"]) + 1
                prev_hash = str(last["hash"])
            else:
                seq = 0
                prev_hash = GENESIS
            record = dict(payload)
            record["seq"] = seq
            record["prev_hash"] = prev_hash
            record["hash"] = record_hash(prev_hash, record)
            handle.write(canonical_json(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return record


def verify(path: str) -> Tuple[bool, Optional[str]]:
    """Check that a chained log has not been edited after the fact.

    Args:
        path: Path to the JSONL file. A missing or empty file verifies as intact.

    Returns:
        ``(ok, problem)``; ``problem`` is None when ok.
    """
    try:
        records = read_chain(path)
    except ValueError as exc:
        return False, str(exc)
    prev_hash = GENESIS
    for index, record in enumerate(records):
        if "hash" not in record or "prev_hash" not in record or "seq" not in record:
            return False, f"record {index} is missing a chain field"
        if int(record["seq"]) != index:
            return False, "record {} has seq {} (out of order)".format(
                index, record["seq"]
            )
        if record["prev_hash"] != prev_hash:
            return False, f"record {index} does not link to its predecessor"
        payload = {k: v for k, v in record.items() if k != "hash"}
        if record_hash(prev_hash, payload) != record["hash"]:
            return False, f"record {index} has been modified after it was written"
        prev_hash = str(record["hash"])
    return True, None
