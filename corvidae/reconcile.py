"""Pair durable tool completions to the deliveries that answered them (corvidae#1384).

Why this exists: ``state/task-results.jsonl`` is the audit trail of completed
background work, and ``message_log`` holds the ``role: tool`` rows the model was
actually shown. Nothing joined them, so the question "did this finished call ever
reach the conversation?" could only be answered by inference from my own context —
and measured twice on 2026-11-29, that inference said "lost" about calls whose
result rows were sitting in the store. This module makes it a query.

Two facts shape the design:

* A completion record may legitimately answer no tool call, and records written
  before the ``tool_call_id`` key existed have no such field. Neither is a gap.
  The first is reported as ``unpairable`` (the key is present and null), the
  second as ``unpairable`` too, and the distinction is preserved for whoever
  wants it: ``missing`` is only ever a completion with a real id and no delivery.
* A reconciliation that returns nothing in both directions is indistinguishable
  from one that found nothing to look at, so the report carries ``scanned`` and
  ``is_vacuous``; the CLI prints them, and an empty run says so out loud.

Both functions here are synchronous: they are meant for an operator CLI or a
diagnostic, reading a second connection alongside the daemon (the second-process
discipline ``corvidae/commands/redact.py`` follows). Nothing in the daemon's hot
path calls into this module, so the ``json_extract`` scan over ``message_log`` —
which is not index-backed — is a CLI cost, not a per-turn one.
"""

from __future__ import annotations

import json
import sqlite3
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

#: Seconds a delivery may take before it counts as late rather than healthy.
DEFAULT_LATE_AFTER_SECONDS = 30.0

#: How far past a completion to look for its delivery. A result that shows up a
#: day later is a different story than one that shows up in the next turn, and a
#: bounded scan is a scan I can reason about.
_DELIVERY_LOOKAHEAD_SECONDS = 86_400.0


@dataclass(frozen=True)
class Delivered:
    """A completion whose ``role: tool`` row was found."""

    tool_call_id: str
    task_id: str
    completed_at: float
    delivered_at: float
    elapsed: float


@dataclass(frozen=True)
class Missing:
    """A completion carrying a real ``tool_call_id`` with no delivery row."""

    tool_call_id: str
    task_id: str
    completed_at: float
    description: str


@dataclass(frozen=True)
class PairingReport:
    """What a reconciliation looked at and what it found.

    ``delivered`` excludes the late ones; the three lists are mutually exclusive
    and ``scanned`` is their total. ``unpairable`` and ``malformed`` sit outside
    that total: they were read but could not be paired.
    """

    scanned: int
    unpairable: int
    malformed: int
    delivered: list[Delivered]
    late: list[Delivered]
    missing: list[Missing]
    late_after: float
    window_start: float | None = None
    window_end: float | None = None

    @property
    def is_vacuous(self) -> bool:
        """True when nothing could be paired, so a clean result proves nothing."""
        return self.scanned == 0


def _iter_records(results_path: Path):
    """Yield (index, record) for each parseable JSON line; count broken ones.

    A file that outlives a restart is a file that can be truncated mid-write, so
    an unparseable line is reported, never skipped in silence.
    """
    with open(results_path, encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                yield index, json.loads(line), None
            except json.JSONDecodeError as exc:
                yield index, None, str(exc)


def _delivery_index(
    conn: sqlite3.Connection, lower: float, upper: float
) -> dict[str, list[float]]:
    """Every ``role: tool`` delivery timestamp in [lower, upper], by call id."""
    cursor = conn.execute(
        "SELECT json_extract(message,'$.tool_call_id'), timestamp "
        "FROM message_log "
        "WHERE json_extract(message,'$.role')='tool' "
        "AND timestamp >= ? AND timestamp <= ? "
        "ORDER BY timestamp",
        (lower, upper),
    )
    by_id: dict[str, list[float]] = {}
    for tool_call_id, ts in cursor.fetchall():
        if tool_call_id is None:
            continue
        by_id.setdefault(str(tool_call_id), []).append(float(ts))
    return by_id


def pair_completions(
    *,
    results_path: str | Path,
    session_db: str | Path,
    since: float | None = None,
    until: float | None = None,
    late_after: float = DEFAULT_LATE_AFTER_SECONDS,
) -> PairingReport:
    """Pair each completion in ``results_path`` to its delivery in ``session_db``.

    Args:
        results_path: the ``daemon.task_results_path`` JSONL file.
        session_db: the session database holding ``message_log``.
        since: epoch seconds; completions before this are not candidates.
        until: epoch seconds; completions after this are not candidates.
        late_after: seconds a delivery may take before it is reported as late.

    Returns:
        A :class:`PairingReport`. ``missing`` is the list that matters: a
        completion whose call id appears nowhere in the delivered ``role: tool``
        rows at or after the completion's own timestamp.

    The delivery is the earliest ``role: tool`` row for that id at or after the
    completion — a row from before the call finished is somebody else's delivery,
    and counting it would hide a real gap.
    """
    results_path = Path(results_path)
    candidates: list[dict] = []
    unpairable = 0
    malformed = 0

    if results_path.exists():
        for _index, record, error in _iter_records(results_path):
            if error is not None:
                malformed += 1
                continue
            ts = float(record.get("ts", 0.0))
            if since is not None and ts < since:
                continue
            if until is not None and ts > until:
                continue
            tool_call_id = record.get("tool_call_id")
            if tool_call_id is None:
                # Either absent (written before #1384) or null (the completion
                # answered no tool call). Both are read, neither is a gap.
                unpairable += 1
                continue
            candidates.append(
                {
                    "tool_call_id": str(tool_call_id),
                    "task_id": str(record.get("task_id", "")),
                    "completed_at": ts,
                    "description": str(record.get("description", "")),
                }
            )

    delivered: list[Delivered] = []
    late: list[Delivered] = []
    missing: list[Missing] = []

    if candidates:
        lower = min(c["completed_at"] for c in candidates) - 1.0
        upper = max(c["completed_at"] for c in candidates) + _DELIVERY_LOOKAHEAD_SECONDS
        uri = f"file:{Path(session_db).as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            by_id = _delivery_index(conn, lower, upper)
        finally:
            conn.close()

        for cand in candidates:
            stamps = by_id.get(cand["tool_call_id"], [])
            # Earliest delivery at or after the completion, not merely any delivery.
            position = bisect_left(stamps, cand["completed_at"])
            if position >= len(stamps):
                missing.append(
                    Missing(
                        tool_call_id=cand["tool_call_id"],
                        task_id=cand["task_id"],
                        completed_at=cand["completed_at"],
                        description=cand["description"],
                    )
                )
                continue
            delivered_at = stamps[position]
            pair = Delivered(
                tool_call_id=cand["tool_call_id"],
                task_id=cand["task_id"],
                completed_at=cand["completed_at"],
                delivered_at=delivered_at,
                elapsed=round(delivered_at - cand["completed_at"], 3),
            )
            if pair.elapsed > late_after:
                late.append(pair)
            else:
                delivered.append(pair)

    return PairingReport(
        scanned=len(candidates),
        unpairable=unpairable,
        malformed=malformed,
        delivered=delivered,
        late=late,
        missing=missing,
        late_after=late_after,
        window_start=since,
        window_end=until,
    )
