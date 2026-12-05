#!/usr/bin/env python3
"""Measure task queue wait from the journal, by joining enqueue to start (#1369).

Usage:
    python scripts/queue_wait.py [path/to/corvidae.log]

``corvidae.task`` logs ``task enqueued`` and ``task started``, both carrying
``task_id``; the record's ``asctime`` is second-resolution
(``corvidae/logging.py:107`` sets ``datefmt``). This joins the pairs and reports
the wait distribution, plus the tasks that were enqueued and never started —
the tail a join silently drops if you only count matches.

This measures what the journal still holds. Recording the duration on the task
result instead is the storage question on the issue, and needs the owner.
"""

import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

# "2026-12-04 00:04:14 INFO corvidae.task: task enqueued task_id='09772e69' ..."
# The gap before ``task_id=`` is ``\s+``, not one space: StructuredFormatter
# appends unknown ``extra`` fields with two spaces (``corvidae/logging.py:47``),
# so a single-space pattern matches hand-written lines and nothing production
# writes (#1369, measured on a real journal).
LINE = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \w+\s+\S+: task (enqueued|started)\s+"
    r"task_id='([^']+)'"
)


def parse(path: Path) -> tuple[list[float], int]:
    """Return (per-task waits in seconds, count that never started)."""
    enqueued: dict[str, datetime] = {}
    waits: list[float] = []
    with path.open(errors="replace") as handle:
        for line in handle:
            match = LINE.match(line)
            if not match:
                continue
            stamp = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
            kind, task_id = match.group(2), match.group(3)
            if kind == "enqueued":
                # A repeated enqueue keeps the first: task ids are unique, so a
                # duplicate is a log artefact rather than a second wait.
                enqueued.setdefault(task_id, stamp)
            elif task_id in enqueued:
                waits.append((stamp - enqueued.pop(task_id)).total_seconds())
    return waits, len(enqueued)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = Path(args[0]) if args else Path("state/corvidae.log")
    if not path.exists():
        print(f"no journal at {path}", file=sys.stderr)
        return 1
    waits, never_started = parse(path)
    print(f"started: {len(waits)}, never started: {never_started}")
    if waits:
        waits.sort()
        print(
            f"wait s: min {waits[0]:.0f} "
            f"p50 {statistics.median(waits):.0f} "
            f"p90 {waits[int(len(waits) * 0.9) - 1]:.0f} "
            f"max {waits[-1]:.0f}"
        )
    else:
        print("no matched pairs: the journal holds no enqueue and start for the same task")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
