"""Pair durable tool completions to the deliveries that answered them (corvidae#1384).

Why this exists: ``state/task-results.jsonl`` is the audit trail of completed
background work, and ``message_log`` holds the ``role: tool`` rows the model was
actually shown. Nothing joined them, so the question "did this finished call ever
reach the conversation?" could only be answered by inference from my own context —
and measured twice on 2026-11-29, that inference said "lost" about calls whose
result rows were sitting in the store. This module makes it a query.

Four facts shape the design:

* A completion record may legitimately answer no tool call, and records written
  before the ``tool_call_id`` key existed have no such field. Neither is a gap:
  both land in ``unpairable``. ``missing`` is only ever a completion with a real
  id and no delivery, because reporting pre-#1384 data as missing would
  manufacture the incident this instrument exists to detect. The join has the
  same failure on its delivery side, and a ``role: tool`` row with an absent,
  null or blank id is counted as ``unpairable_deliveries`` rather than skipped:
  a row dropped in silence makes the completion it probably answers read as a
  clean gap, which is that same manufactured incident arriving from the other
  direction.
* One delivery row answers one completion. A re-persisted completion (a retry, a
  record written twice around a restart) must not be satisfied by the same row
  twice, so a matched timestamp is consumed and the duplicate falls through to
  ``missing`` — the honest reading of "this record produced nothing in the loop".
* The two stores keep separate clocks, so a delivery can be stamped very slightly
  *before* the completion it answers. ``clock_tolerance`` absorbs that; a stamp
  older than the tolerance belongs to somebody else and does not mask a gap.
* A torn line is forgiven only at the unterminated tail, because that is what a
  daemon mid-append looks like. A torn line in the body raises
  :class:`ResultsFileBroken`: a record was destroyed there, and the record it
  destroyed could be the undelivered one this report exists to find.
* A reconciliation that returns nothing in both directions is indistinguishable
  from one that found nothing to look at, so the report carries ``scanned``,
  ``unpairable``, ``malformed`` and ``is_vacuous``, and the CLI's exit code
  distinguishes "clean" from "nothing to check" from "refused to run".

A completion that names a call id but carries no usable timestamp is counted in
``unplaced``, not buried in ``malformed``: this module cannot evaluate it, so the
run reports itself unable rather than printing a gap count that quietly omits it.

What ``missing`` means, exactly: no ``role: tool`` row was left **unclaimed** for
that call id. A second completion record for an id whose only delivery another
record already took is ``missing`` even though a row exists — that is what
``duplicate_of`` is for: it names the record that took it. The query equates a row in ``message_log`` with the model having been shown
it, because that row is what the session builder replays into the next turn; a
row that was written but suppressed by a downstream filter is invisible here. The
join is by call id with no channel predicate — provider ids are globally unique,
and narrowing by ``channel_id`` would invent gaps wherever a delivery is written
under a different surface than the completion was recorded.

Both functions here are synchronous: they are meant for an operator CLI or a
diagnostic, reading a second connection alongside the daemon (the second-process
discipline ``corvidae/commands/redact.py`` follows). Nothing in the daemon's hot
path calls into this module, so the ``json_extract`` scan over ``message_log`` —
which is not index-backed — is a CLI cost, not a per-turn one.

Not provided here, deliberately: corvidae#1384's third acceptance criterion asks
for a log line emitted at stall time. The elapsed value computed here is
recomputable after the fact from the two stores, but it is not emitted at stall
time and it excludes any delay before ``_persist_result`` stamped the completion,
because both stamps come from the same moment on the queue side. See the issue.
"""

from __future__ import annotations

import json
import math
import sqlite3
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

#: Seconds a delivery may take before it counts as late rather than healthy.
DEFAULT_LATE_AFTER_SECONDS = 30.0

#: How far past a completion to look for its delivery in the main scan. Past
#: this, a delivery is still looked for (see ``beyond_lookahead``) — it is just
#: not fetched in the bounded pass, so the memory cost stays bounded too.
DELIVERY_LOOKAHEAD_SECONDS = 86_400.0

#: The completion timestamp and the delivery timestamp come from two writes with
#: their own ``time()`` calls, and a clock step can order them wrongly by a
#: little. Absorb that rather than calling it a gap; anything older is treated as
#: a different delivery.
DEFAULT_CLOCK_TOLERANCE_SECONDS = 2.0

#: Chunk size for the second query's IN-list, kept under SQLite's variable limit.
_MAX_IDS_PER_QUERY = 400


class ResultsFileBroken(Exception):
    """A results line in the body of the file could not be read as a record.

    Only the unterminated tail is forgiven, because that is what a daemon
    mid-append looks like. A torn line in the body is a different claim: a record
    was destroyed, and the one it destroys may be the undelivered one the whole
    report exists to find. Answering "scanned 0, missing none" for that is a clean
    bill of health printed over a hole.
    """

    def __init__(self, line_number: int, reason: str) -> None:
        self.line_number = line_number
        super().__init__(f"line {line_number}: {reason}")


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
    """A completion carrying a real ``tool_call_id`` with no delivery row.

    ``duplicate_of`` names the other task id that already claimed the delivery
    when the same call id was recorded more than once; it is empty otherwise.
    """

    tool_call_id: str
    task_id: str
    completed_at: float
    description: str
    duplicate_of: str = ""


@dataclass(frozen=True)
class PairingReport:
    """What a reconciliation looked at and what it found.

    ``delivered``, ``late``, ``beyond_lookahead`` and ``missing`` are mutually
    exclusive and together cover ``scanned``. ``unpairable`` and ``malformed``
    sit outside that total: they were read but could not be paired.

    ``unpairable_deliveries`` is the same fact from the other side of the join:
    ``role: tool`` rows inside the window whose ``tool_call_id`` is absent, null
    or blank. They are not gaps and not deliveries — a delivery happened, but
    nothing identifies which call it answers — so they cannot be paired. When
    ``missing`` is non-zero and this counter is non-zero too, a listed gap may be
    one of these rows rather than a lost delivery, which is the difference
    between repairing a writer and hunting a phantom.
    """

    scanned: int
    unpairable: int
    malformed: int
    unplaced: int
    delivered: list[Delivered]
    late: list[Delivered]
    beyond_lookahead: list[Delivered]
    missing: list[Missing]
    late_after: float
    clock_tolerance: float = DEFAULT_CLOCK_TOLERANCE_SECONDS
    window_start: float | None = None
    window_end: float | None = None
    unpairable_deliveries: int = 0

    @property
    def is_vacuous(self) -> bool:
        """True when nothing could be paired, so a clean result proves nothing."""
        return self.scanned == 0

    @property
    def is_stalled(self) -> bool:
        """True when something was delivered, but slowly or far too late."""
        return bool(self.late or self.beyond_lookahead)


def _classify_line(index: int, line: str, *, last: bool):
    """One line of the results file, as (index, record-or-None, error-or-None).

    ``error`` is ``(reason, torn)``, where ``torn`` says the damage is explainable
    by a half-written final line rather than by a lost record.
    """
    if not line.strip():
        return index, None, None
    torn = last and not line.endswith("\n")
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        return index, None, (f"invalid JSON: {exc}", torn)
    if not isinstance(record, dict):
        # A bare `null` or `[]`: valid JSON, wrong shape. Only a tail tear
        # explains it, since that is what truncation leaves behind.
        return index, None, (f"line is a JSON {type(record).__name__}, not an object", torn)
    return index, record, None


def _iter_records(fh):
    """Yield (index, record-or-None, error-or-None) for every line in order.

    The file is streamed with one line held back, so a line is only known to be
    the last one once the iterator runs out: that is what separates a torn tail
    from a torn body.
    """
    pending: tuple[int, str] | None = None
    for index, line in enumerate(fh):
        if pending is not None:
            yield _classify_line(pending[0], pending[1], last=False)
        pending = (index, line)
    if pending is not None:
        yield _classify_line(pending[0], pending[1], last=True)


def _delivery_timestamps(
    conn: sqlite3.Connection, lower: float, upper: float
) -> tuple[dict[str, list[float]], int]:
    """Delivery timestamps in [lower, upper] by call id, and the rows that had no id.

    The second value is the count of ``role: tool`` rows in the window whose
    ``tool_call_id`` is absent, null or blank. They are returned as a number
    rather than as keys: there is nothing to key them on, and a row that is
    silently skipped is indistinguishable from a row that was never read.
    """
    cursor = conn.execute(
        "SELECT json_extract(message,'$.tool_call_id'), timestamp "
        "FROM message_log "
        "WHERE json_extract(message,'$.role')='tool' "
        "AND timestamp >= ? AND timestamp <= ? "
        "ORDER BY timestamp",
        (lower, upper),
    )
    by_id: dict[str, list[float]] = {}
    unpairable = 0
    for tool_call_id, ts in cursor.fetchall():
        # No None and no isfinite guard here, and not an oversight: this query
        # constrains ``timestamp`` between two bounds, and in SQL a comparison
        # with NULL is never true while ``inf`` fails the upper bound. A row whose
        # stamp is NULL (which is how SQLite stores a NaN) or infinite therefore
        # never reaches this loop. The past-horizon lookup cannot lean on that,
        # because ``inf > upper`` is true, so it filters them itself.
        if tool_call_id is None or not str(tool_call_id).strip():
            # Counted, not skipped. This row is evidence that a delivery landed in
            # the window; dropping it left the completion it probably answers
            # reading as a clean ``missing`` gap, which sends an operator hunting
            # a lost delivery instead of at the writer that omitted the id.
            unpairable += 1
            continue
        by_id.setdefault(str(tool_call_id), []).append(float(ts))
    return by_id, unpairable


def _first_stamp_after(stamps: list[float], boundary: float) -> float | None:
    """The earliest stamp at or after ``boundary``, or None."""
    position = bisect_left(stamps, boundary)
    return stamps[position] if position < len(stamps) else None


def _lookup_beyond(conn: sqlite3.Connection, ids: list[str], after: float) -> dict[str, float]:
    """Earliest delivery strictly after ``after`` for each id, past the scan bound.

    Without this, a result delivered 25 hours late would be indistinguishable
    from one never delivered, which is the wrong kind of certainty for the one
    number an operator acts on.
    """
    found: dict[str, float] = {}
    for start in range(0, len(ids), _MAX_IDS_PER_QUERY):
        chunk = ids[start : start + _MAX_IDS_PER_QUERY]
        placeholders = ",".join("?" * len(chunk))
        cursor = conn.execute(
            "SELECT json_extract(message,'$.tool_call_id'), MIN(timestamp) "
            "FROM message_log "
            "WHERE json_extract(message,'$.role')='tool' "
            f"AND json_extract(message,'$.tool_call_id') IN ({placeholders}) "
            "AND timestamp > ? GROUP BY 1",
            (*chunk, after),
        )
        for tool_call_id, ts in cursor.fetchall():
            if tool_call_id is None or ts is None:
                continue
            stamp = float(ts)
            if math.isfinite(stamp):
                found[str(tool_call_id)] = stamp
    return found


def pair_completions(
    *,
    results_path: str | Path,
    session_db: str | Path,
    since: float | None = None,
    until: float | None = None,
    late_after: float = DEFAULT_LATE_AFTER_SECONDS,
    clock_tolerance: float = DEFAULT_CLOCK_TOLERANCE_SECONDS,
    delivery_lookahead: float = DELIVERY_LOOKAHEAD_SECONDS,
) -> PairingReport:
    """Pair each completion in ``results_path`` to its delivery in ``session_db``.

    Args:
        results_path: the ``daemon.task_results_path`` JSONL file; must exist.
        session_db: the session database holding ``message_log``.
        since: epoch seconds; completions before this are not candidates.
        until: epoch seconds; completions after this are not candidates.
        late_after: seconds a delivery may take before it is reported late.
        clock_tolerance: seconds by which a delivery may predate the completion
            it answers and still count as that delivery.
        delivery_lookahead: how far past the latest completion to fetch and
            treat as ordinary; the effective horizon is the larger of this and
            ``late_after``, so an operator who accepts a slow handover does not
            get it reported as a stall. Deliveries past the horizon are still
            looked for, and land in ``beyond_lookahead``.

    Returns:
        A :class:`PairingReport`. ``missing`` is the list that matters: a
        completion with a real call id and no ``role: tool`` row at or near (and
        after) its own timestamp.

    Raises:
        FileNotFoundError: ``results_path`` does not exist. A missing audit file
            is not an empty one, and answering "no gaps" for it would be the
            exact false reassurance this module exists to prevent.
        sqlite3.OperationalError: the session database has no readable
            ``message_log`` or refused the read.
    """
    results_path = Path(results_path)
    candidates: list[dict] = []
    unpairable = 0
    unpairable_deliveries = 0
    malformed = 0
    unplaced = 0

    with open(results_path, encoding="utf-8") as fh:
        for index, record, error in _iter_records(fh):
            if error is not None:
                reason, torn = error
                if not torn:
                    raise ResultsFileBroken(index + 1, reason)
                malformed += 1
                continue
            if record is None:
                continue  # blank line
            has_call_id = bool(record.get("tool_call_id"))
            ts = record.get("ts")
            if isinstance(ts, bool) or ts is None:
                # A completion with no stamp cannot be placed in a window;
                # guessing 0.0 would date it 1970 and report it undelivered.
                if has_call_id:
                    unplaced += 1
                malformed += 1
                continue
            try:
                # Coerce rather than type-check: a numeric string is a writer
                # that got the type wrong, not a lost record. Refusing to coerce
                # turned a file of them into a permanent VACUOUS, and one of them
                # mixed into clean records into an exit 0 with its gap unreported.
                ts = float(ts)
            except (TypeError, ValueError):
                if has_call_id:
                    unplaced += 1
                malformed += 1
                continue
            if not math.isfinite(ts):
                # json.loads accepts the bare tokens NaN and Infinity, and
                # datetime.fromtimestamp(nan) raises while formatting a gap.
                if has_call_id:
                    unplaced += 1
                malformed += 1
                continue
            if since is not None and ts < since:
                continue
            if until is not None and ts > until:
                continue
            tool_call_id = record.get("tool_call_id")
            if not tool_call_id:
                # Absent (a record written before corvidae#1384), null (the completion
                # answered no tool call), or empty (a writer that had nothing to put
                # there). All three read as "no call id answered here", and none of
                # them is a gap: an id of "" could never match a delivery row, so
                # calling it a candidate would manufacture a gap out of a writer's
                # placeholder. An id written as the number 0 reads the same way;
                # every provider in use here issues non-empty strings.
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
    beyond: list[Delivered] = []
    missing: list[Missing] = []

    # A pair is beyond the horizon only when it is past both the scan bound and
    # the caller's own tolerance. Using the scan bound alone would move a pair to
    # `beyond_lookahead`, and the run to a non-zero exit, when `late_after` was set
    # above the scan bound and the operator had said that long is acceptable. The
    # fetch window below deliberately ignores this number: an operator asking for a
    # patient verdict must not thereby size an unbounded scan.
    scan_horizon = max(delivery_lookahead, late_after)

    if candidates:
        lower = min(c["completed_at"] for c in candidates) - clock_tolerance
        upper = max(c["completed_at"] for c in candidates) + delivery_lookahead
        uri = f"file:{Path(session_db).as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            by_id, unpairable_deliveries = _delivery_timestamps(conn, lower, upper)

            # One delivery row answers one completion: walk completions in
            # timestamp order and consume the row, so a duplicated record
            # reports as a gap rather than reusing a satisfied delivery.
            pending: dict[str, list[float]] = {k: list(v) for k, v in by_id.items()}
            claimed_by: dict[tuple[str, float], str] = {}
            unresolved: list[dict] = []

            for cand in sorted(candidates, key=lambda c: c["completed_at"]):
                stamps = pending.setdefault(cand["tool_call_id"], [])
                while stamps and stamps[0] < cand["completed_at"] - clock_tolerance:
                    stamps.pop(0)
                if stamps:
                    delivered_at = stamps.pop(0)
                    # Recorded so a later duplicate of the same id can name who
                    # already took this row, which is how `duplicate_of` is filled.
                    claimed_by[(cand["tool_call_id"], delivered_at)] = cand["task_id"]
                    pair = Delivered(
                        tool_call_id=cand["tool_call_id"],
                        task_id=cand["task_id"],
                        completed_at=cand["completed_at"],
                        delivered_at=delivered_at,
                        elapsed=round(delivered_at - cand["completed_at"], 3),
                    )
                    if delivered_at > cand["completed_at"] + scan_horizon:
                        # Past this pair's own horizon. The fetch window is
                        # bounded by the batch, so deciding on batch shape would
                        # make the same pair land differently in different runs.
                        beyond.append(pair)
                    elif pair.elapsed > late_after:
                        late.append(pair)
                    else:
                        delivered.append(pair)
                    continue
                unresolved.append(cand)

            # Anything still unresolved may have been delivered past the bound.
            beyond_lookup = _lookup_beyond(
                conn, sorted({c["tool_call_id"] for c in unresolved}), upper
            )
        finally:
            conn.close()

        for cand in sorted(unresolved, key=lambda c: c["completed_at"]):
            # One row answers one completion here too: a duplicated record must
            # not both be satisfied by the same late delivery.
            stamp = beyond_lookup.pop(cand["tool_call_id"], None)
            if stamp is not None:
                pair = Delivered(
                    tool_call_id=cand["tool_call_id"],
                    task_id=cand["task_id"],
                    completed_at=cand["completed_at"],
                    delivered_at=stamp,
                    elapsed=round(stamp - cand["completed_at"], 3),
                )
                # Classified by the pair, exactly as a row found in the bounded
                # pass is. Where this lookup differs is only that it had to be
                # asked for: the row sat outside the batch's fetch window.
                claimed_by[(cand["tool_call_id"], stamp)] = cand["task_id"]
                if stamp > cand["completed_at"] + scan_horizon:
                    beyond.append(pair)
                elif pair.elapsed > late_after:
                    late.append(pair)
                else:
                    delivered.append(pair)
                continue
            # The nearest stamp at or after this completion, within the same
            # tolerance the matching pass used: if that row is already claimed,
            # this record is a duplicate of whoever took it.
            nearest = _first_stamp_after(
                sorted(
                    s
                    for (claimed_id, s) in claimed_by
                    if claimed_id == cand["tool_call_id"]
                ),
                cand["completed_at"] - clock_tolerance,
            )
            missing.append(
                Missing(
                    tool_call_id=cand["tool_call_id"],
                    task_id=cand["task_id"],
                    completed_at=cand["completed_at"],
                    description=cand["description"],
                    duplicate_of=(
                        claimed_by.get((cand["tool_call_id"], nearest), "")
                        if nearest is not None
                        else ""
                    ),
                )
            )

    return PairingReport(
        scanned=len(candidates),
        unpairable=unpairable,
        unpairable_deliveries=unpairable_deliveries,
        malformed=malformed,
        unplaced=unplaced,
        delivered=delivered,
        late=late,
        beyond_lookahead=beyond,
        missing=missing,
        late_after=late_after,
        clock_tolerance=clock_tolerance,
        window_start=since,
        window_end=until,
    )
