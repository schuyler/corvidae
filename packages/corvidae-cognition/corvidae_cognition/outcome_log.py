"""Outcome log — the per-trace record log and the trace-origin index.

``OutcomeLogPlugin`` listens on ``on_trace_record`` (owned by the ``trace``
protocol plugin) and appends one JSON line per record to
``<session db stem>.outcomes.jsonl``, beside the session DB. It writes its
own records the same way from the message lifecycle: admitted, rejected,
persisted (with the originating message rowid). Reporters (appraisal,
critique, gates, memory, silence) never call it; they fire the hook.

It also answers ``resolve_trace_origin`` from a bounded in-memory index fed
by those records, first origin per trace winning. The index is lost on
restart.

The log accumulates every record about an exchange so retrieval quality,
lens scores, critique and gate outcomes can be correlated offline, and is
training data for a lens-selection head (#141). A trace has many lines;
readers group by ``trace_id`` and take the last line per top-level key of a
source's records.

``exchange_log``, the table this plugin wrote before #1179: no code creates or
writes it. Old rows stay in old databases as history.
"""

import collections
import json
import logging
import time
from pathlib import Path

import aiosqlite

from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl

# Named explicitly: corvidae/logging.py configures the "corvidae" logger,
# and __name__ would be corvidae_cognition.outcome_log.
logger = logging.getLogger("corvidae.outcome_log")

# How many traces the origin index remembers; the oldest is evicted first.
# A trace older than this resolves to None (gates then treats it as "task").
ORIGIN_INDEX_MAX = 65536

# The source name outcome_log's own lifecycle records carry.
SOURCE = "outcome_log"


async def outcomes_path(db: aiosqlite.Connection) -> Path | None:
    """The outcomes JSONL file for ``db``: beside the main database file,
    named ``<stem>.outcomes.jsonl``. None for a database with no file
    (``:memory:`` or a temporary DB).
    """
    # PRAGMA database_list rows are (seq, name, file); "main" is ours.
    async with db.execute("PRAGMA database_list") as cursor:
        rows = await cursor.fetchall()
    for _seq, name, file in rows:
        if name == "main":
            return Path(file).with_suffix(".outcomes.jsonl") if file else None
    return None


class OutcomeLogPlugin(CorvidaePlugin):
    """Appends trace records to JSONL and remembers each trace's origin."""

    depends_on = frozenset({"persistence", "trace", "registry"})

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm
        # trace_id -> origin, oldest first, bounded by ORIGIN_INDEX_MAX.
        self._origins: collections.OrderedDict[str, str] = collections.OrderedDict()
        # The connection the cached path was resolved from, and the path
        # (None for a DB with no file). Keyed on the connection so a
        # reopened DB is resolved again.
        self._path_for: tuple[aiosqlite.Connection, Path | None] | None = None
        # The "nowhere to write" warning is said once.
        self._warned_no_file = False
        self._db_path = "sessions.db"

    @hookimpl
    async def on_start(self, config: dict) -> None:
        # Remember the configured path so the "nowhere to write" warning
        # can name it.
        self._db_path = config.get("daemon", {}).get("session_db", "sessions.db")

    def _channel_is_known(self, channel_id: str, trace_id: str) -> bool:
        """Return False when the registry never held channel_id (#261).

        A transport gate refuses strangers on a transient channel the
        registry never held. A record keyed on that id would grow the log
        without bound and keep a trace of a refused sender, and it feeds no
        calibration.
        """
        from corvidae.channel import ChannelRegistry

        if get_dependency(self.pm, "registry", ChannelRegistry).get(channel_id) is None:
            logger.debug(
                "outcome_log: no record for unregistered channel %s (trace %s)",
                channel_id, trace_id,
            )
            return False
        return True

    def _index(self, trace_id: str, origin: str | None) -> str | None:
        """Record ``origin`` for ``trace_id`` unless one is already known
        (first wins, as the table's INSERT OR IGNORE did); return the
        trace's origin after this step."""
        known = self._origins.get(trace_id)
        if known is not None:
            self._origins.move_to_end(trace_id)
            return known
        if origin is None:
            return None
        self._origins[trace_id] = origin
        # Evict the least recently used traces past the bound.
        while len(self._origins) > ORIGIN_INDEX_MAX:
            self._origins.popitem(last=False)
        return origin

    async def _path(self) -> tuple[bool, Path | None]:
        """Whether the session DB is open, and the file to append to (None
        for a DB with no file).

        Caches only a result read from an open DB; while the DB is not open
        (before start, or after shutdown closed it) nothing is cached, so a
        later record retries.
        """
        from corvidae.persistence import PersistencePlugin

        db = get_dependency(self.pm, "persistence", PersistencePlugin).db
        if db is None:
            return False, None
        if self._path_for is None or self._path_for[0] is not db:
            self._path_for = (db, await outcomes_path(db))
        return True, self._path_for[1]

    async def _append(
        self, trace_id: str, channel_id: str, source: str,
        origin: str | None, record: dict,
    ) -> None:
        """Index the origin and append one line, unless the channel is a
        refused stranger's. A failed write is logged, never raised: the
        reporter's turn is not the place to fail."""
        if not self._channel_is_known(channel_id, trace_id):
            return
        origin = self._index(trace_id, origin)
        db_open, path = await self._path()
        if not db_open:
            # The session DB is not open (before start, or closed at
            # shutdown; rare): this record is lost, the next one retries.
            logger.warning(
                "outcome_log: the %s record for trace %s is not written: the "
                "session DB is not open (daemon.session_db=%r); the next "
                "record retries",
                source, trace_id, self._db_path,
                extra={"trace_id": trace_id, "channel": channel_id},
            )
            return
        if path is None:
            # Nowhere to write: an in-memory session DB. Say so once; the
            # origin index still works.
            if not self._warned_no_file:
                self._warned_no_file = True
                logger.warning(
                    "outcome_log: trace records are not written: the session "
                    "DB has no file to write beside (daemon.session_db=%r); "
                    "set daemon.session_db to a file path to keep them",
                    self._db_path,
                )
            return
        line = json.dumps({
            "ts": time.time(), "trace_id": trace_id, "channel_id": channel_id,
            "source": source, "origin": origin, "record": record,
        })
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as exc:
            logger.warning(
                "outcome_log: could not append the %s record for trace %s to "
                "%s (%s); check disk space and permissions on that path",
                source, trace_id, path, type(exc).__name__,
                exc_info=True, extra={"trace_id": trace_id, "channel": channel_id},
            )

    # ------------------------------------------------------------------
    # The trace hooks
    # ------------------------------------------------------------------

    @hookimpl
    async def on_trace_record(
        self, trace_id: str, channel_id: str, source: str,
        origin: str | None, record: dict,
    ) -> None:
        """Append a reporter's record."""
        await self._append(trace_id, channel_id, source, origin, record)

    @hookimpl
    async def resolve_trace_origin(self, trace_id: str) -> str | None:
        """The first origin recorded for ``trace_id``, or None. A lookup
        keeps the trace in the index, as a record does."""
        origin = self._origins.get(trace_id)
        if origin is not None:
            self._origins.move_to_end(trace_id)
        return origin

    # ------------------------------------------------------------------
    # Lifecycle records. Observe hooks fail soft in dispatch, so these
    # need no try/except of their own.
    # ------------------------------------------------------------------

    @hookimpl
    async def on_message_admitted(self, channel, trace_id: str, sender: str, text: str) -> None:
        await self._append(trace_id, channel.id, SOURCE, "user", {"event": "admitted"})

    @hookimpl
    async def on_message_rejected(self, channel, trace_id: str, sender: str, text: str) -> None:
        # Unregistered (transport-refused) channels are skipped in _append.
        await self._append(trace_id, channel.id, SOURCE, "user", {"event": "rejected"})

    @hookimpl
    async def on_message_persisted(
        self, channel, trace_id: str, rowid: int | None, text: str, annotations: dict,
    ) -> None:
        # A notification-born exchange has no admission record, so its
        # origin lands here; annotations["origin"] defaults to "task" for
        # background work. A user trace already holds "user" (first wins).
        origin = annotations.get("origin") or "task"
        await self._append(
            trace_id, channel.id, SOURCE, origin,
            {"event": "persisted", "message_rowid": rowid},
        )
