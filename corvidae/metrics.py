"""Metrics emission and sinks for LLM observability.

Three plugins:
  - MetricsPlugin: consumes on_llm_response and emits on_metrics events
    (token counts, latency, errors) with profile/model/stage/channel tags.
  - UsageLogPlugin: consumes on_llm_response and writes one row per LLM
    call into the ``usage_log`` SQLite table (persistence plugin's DB).
  - MetricsJsonlPlugin: consumes on_metrics and appends one JSON line per
    event to a configurable file. Disabled when unconfigured.

All emission and sinking is fail-soft: a metering bug must never take
down the agent, so every failure is logged with a traceback and swallowed.

Config:
    daemon:
      metrics_jsonl: metrics.jsonl   # path for the JSONL sink; omit to disable
"""

import asyncio
import json
import logging
import time
from pathlib import Path

import aiosqlite

from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl
from corvidae.jsonl_rotate import RotatingAppender, parse_rotation
from corvidae.persistence import add_column_if_missing_sync
from corvidae.session_writer import MAX_WRITE_DEADLINE_S, WriteCursor

logger = logging.getLogger(__name__)

# DDL for the per-call usage log. trace_id is NULL when the call
# ran outside any trace.
USAGE_LOG_DDL = """
CREATE TABLE IF NOT EXISTS usage_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    request_id TEXT NOT NULL,
    profile TEXT NOT NULL,
    model TEXT NOT NULL,
    stage TEXT,
    channel_id TEXT,
    trace_id TEXT,
    trigger TEXT,
    mode TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    cached_tokens INTEGER,
    cache_n INTEGER,
    prompt_n INTEGER,
    latency_ms REAL,
    error TEXT,
    started_at REAL,
    ended_at REAL,
    total_ms REAL,
    attempts INTEGER,
    message_count INTEGER,
    tool_count INTEGER,
    max_context_tokens INTEGER,
    prompt_ms REAL,
    predicted_ms REAL,
    lease_key TEXT,
    lease_wait_ms REAL
)
"""
# Columns added by #350, as (name, type) for the in-place upgrade sweep.
# Must match the columns in USAGE_LOG_DDL.
USAGE_LOG_TIMING_COLUMNS = (
    ("started_at", "REAL"),
    ("ended_at", "REAL"),
    ("total_ms", "REAL"),
    ("attempts", "INTEGER"),
    ("message_count", "INTEGER"),
    ("tool_count", "INTEGER"),
    ("max_context_tokens", "INTEGER"),
    ("prompt_ms", "REAL"),
    ("predicted_ms", "REAL"),
)
USAGE_LOG_INDEX_DDL = "CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_log (ts)"


class MetricsPlugin(CorvidaePlugin):
    """Emits on_metrics events from every LLM response.

    Emission happens from on_llm_response — never from inside an
    on_metrics implementation (that would recurse through pluggy).
    """

    depends_on = frozenset()
    optional_depends_on = frozenset({"llm"})

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm

    async def _emit(self, name: str, value: float, tags: dict[str, str]) -> None:
        """Fire one on_metrics event. Observe hooks fail soft (#1094) and
        PolicyAHook logs each failing implementation itself, so this needs no
        try/except of its own (#1097)."""
        await self.pm.ahook.on_metrics(name=name, value=value, tags=tags)

    @hookimpl
    async def on_llm_response(
        self, profile, model, request_id, usage, latency_ms, attribution, error,
        lease_wait_ms,
    ) -> None:
        """Translate one LLM response into token/latency/error metrics."""
        tags = {
            "profile": profile,
            "model": model,
            "stage": attribution.get("stage", ""),
            "channel": attribution.get("channel_id", ""),
            "trigger": attribution.get("trigger", ""),
            "lease_key": attribution.get("lease_key", ""),
        }
        # Token metrics: emit only the fields the usage dict actually has.
        if usage:
            for metric, key in (
                ("llm.tokens.prompt", "prompt_tokens"),
                ("llm.tokens.completion", "completion_tokens"),
                ("llm.tokens.total", "total_tokens"),
            ):
                if usage.get(key) is not None:
                    await self._emit(metric, float(usage[key]), tags)
        # Latency is always known — the client measured it.
        await self._emit("llm.latency_ms", float(latency_ms), tags)
        # The lease wait, for a call that took a lease (#367).
        if lease_wait_ms is not None:
            await self._emit("llm.lease_wait_ms", float(lease_wait_ms), tags)
        # Errors are counted as 1.0 events.
        if error is not None:
            await self._emit("llm.errors", 1.0, tags)


class UsageLogPlugin(CorvidaePlugin):
    """Writes one usage_log row per LLM call via the persistence DB."""

    depends_on = frozenset({"persistence"})
    optional_depends_on = frozenset({"llm", "registry"})

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm
        self._table_ready = False

    def _resolve_db(self) -> aiosqlite.Connection | None:
        """Return the persistence plugin's DB connection, or None if not open yet."""
        from corvidae.persistence import PersistencePlugin
        persistence = get_dependency(self.pm, "persistence", PersistencePlugin)
        return persistence.db

    async def _ensure_table(self) -> aiosqlite.Connection | None:
        """Create the usage_log table on first use; returns the DB or None.

        on_start hook ordering is LIFO across plugins, so the persistence
        DB may not exist yet during our on_start — creation is retried
        lazily on the first write.
        """
        db = self._resolve_db()
        if db is None:
            return None
        if not self._table_ready:
            from corvidae.persistence import PersistencePlugin

            persistence = get_dependency(self.pm, "persistence", PersistencePlugin)

            # Schema unit: DDL and in-place upgrades, at the schema deadline.
            def schema(cur: WriteCursor) -> None:
                cur.execute(USAGE_LOG_DDL)
                cur.execute(USAGE_LOG_INDEX_DDL)
                # Lazy in-place upgrade: columns added after the table's first
                # schema are appended on first use (same pattern as memory.py's
                # _ensure_table ADD COLUMN sweep).
                columns = {
                    row[1] for row in cur.execute("PRAGMA table_info(usage_log)").rows
                }
                # The llm-config column was named role before profiles.
                if "role" in columns and "profile" not in columns:
                    cur.execute("ALTER TABLE usage_log RENAME COLUMN role TO profile")
                if "cached_tokens" not in columns:
                    cur.execute("ALTER TABLE usage_log ADD COLUMN cached_tokens INTEGER")
                if "trigger" not in columns:
                    cur.execute("ALTER TABLE usage_log ADD COLUMN trigger TEXT")
                # fork | standalone for stages that can fork (#51); NULL otherwise.
                add_column_if_missing_sync(cur, "usage_log", "mode", "TEXT")
                # llama-server's timings.cache_n / prompt_n: prompt tokens reused
                # from cache vs prefilled, per call (PRD §3.13.10).
                add_column_if_missing_sync(cur, "usage_log", "cache_n", "INTEGER")
                add_column_if_missing_sync(cur, "usage_log", "prompt_n", "INTEGER")
                # #350: call timing (wall-clock start, end, total incl. retries),
                # attempts, the request's message/tool counts, the channel's
                # context budget, and the backend's prefill/decode split.
                for column, column_type in USAGE_LOG_TIMING_COLUMNS:
                    add_column_if_missing_sync(cur, "usage_log", column, column_type)
                # #363: the queue the call leased (or would lease); NULL when
                # unleased or written before the column existed.
                add_column_if_missing_sync(cur, "usage_log", "lease_key", "TEXT")
                # #364: milliseconds the call waited for a lease; NULL when the
                # call took none (unleased, unbounded provider) or predates it.
                add_column_if_missing_sync(cur, "usage_log", "lease_wait_ms", "REAL")

            await persistence.write(
                schema, owner="metrics", deadline_s=MAX_WRITE_DEADLINE_S
            )
            self._table_ready = True
        return db

    @hookimpl
    async def on_start(self, config: dict) -> None:
        # Best-effort early DDL; falls back to lazy creation on first write
        # if the persistence DB hasn't opened yet (hook-ordering dependent).
        try:
            await self._ensure_table()
        except Exception:
            logger.warning("usage_log table creation deferred", exc_info=True)

    def _max_context_tokens(self, channel_id: str | None) -> int | None:
        """The channel's resolved max_context_tokens budget, or None.

        None when there is no channel, no registry plugin, or the channel is
        unknown. A failing lookup is logged and also gives None, so the row
        is still written.
        """
        # No channel means no budget to look up.
        if not channel_id:
            return None
        # The registry is optional: without it the budget is unknown.
        registry = self.pm.get_plugin("registry")
        if registry is None:
            return None
        try:
            # Resolve the channel's effective config, budget included.
            channel = registry.get(channel_id)
            if channel is None:
                return None
            return registry.resolve_config(channel)["max_context_tokens"]
        except Exception:
            logger.warning(
                "usage_log max_context_tokens lookup failed for channel %s; "
                "writing NULL", channel_id, exc_info=True,
            )
            return None

    @hookimpl
    async def on_llm_response(
        self, profile, model, request_id, usage, latency_ms, attribution, error,
        timings, started_at, total_ms, attempts, message_count, tool_count,
        lease_wait_ms,
    ) -> None:
        """Insert one row for this LLM call. Fail-soft."""
        try:
            db = await self._ensure_table()
            if db is None:
                logger.warning(
                    "usage_log write skipped: persistence DB not available"
                )
                return
            usage = usage or {}
            timings = timings or {}
            # One monotonic duration gives the end time, so the interval
            # and total_ms never disagree.
            ended_at = started_at + total_ms / 1000
            sql = (
                "INSERT INTO usage_log (ts, request_id, profile, model, stage, "
                "channel_id, trace_id, trigger, mode, prompt_tokens, "
                "completion_tokens, total_tokens, cached_tokens, cache_n, "
                "prompt_n, latency_ms, error, started_at, ended_at, total_ms, "
                "attempts, message_count, tool_count, max_context_tokens, "
                "prompt_ms, predicted_ms, lease_key, lease_wait_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            )
            params = (
                time.time(),
                request_id,
                profile,
                model,
                attribution.get("stage"),
                attribution.get("channel_id"),
                attribution.get("trace_id"),
                attribution.get("trigger"),
                attribution.get("mode"),
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                timings.get("cache_n"),
                timings.get("prompt_n"),
                latency_ms,
                error,
                started_at,
                ended_at,
                total_ms,
                attempts,
                message_count,
                tool_count,
                self._max_context_tokens(attribution.get("channel_id")),
                timings.get("prompt_ms"),
                timings.get("predicted_ms"),
                attribution.get("lease_key"),
                lease_wait_ms,
            )
            from corvidae.persistence import PersistencePlugin

            persistence = get_dependency(self.pm, "persistence", PersistencePlugin)

            # One unit: the single INSERT.
            def insert(cur: WriteCursor) -> None:
                cur.execute(sql, params)

            await persistence.write(insert, owner="metrics")
        except Exception:
            logger.warning("usage_log write failed", exc_info=True)


class MetricsJsonlPlugin(CorvidaePlugin):
    """Appends on_metrics events as JSON lines to a configurable file.

    Mirrors JsonlLogPlugin's open/fail-soft behavior: a single append-mode
    handle opened lazily, flushed per write, closed on stop. Disabled
    entirely when ``daemon.metrics_jsonl`` is unset.
    """

    depends_on = frozenset()

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm
        self._path: Path | None = None
        self._handle: RotatingAppender | None = None
        self._max_bytes, self._backup_count = parse_rotation({})

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        path = config.get("daemon", {}).get("metrics_jsonl")
        if path is None:
            return
        base_dir = config.get("_base_dir", Path("."))
        self._path = Path(base_dir) / path
        # logging.jsonl caps this file (#404); a bad value is a config error.
        self._max_bytes, self._backup_count = parse_rotation(config)

    @hookimpl
    async def on_start(self, config: dict) -> None:
        if self._path is None:
            return
        # Ensure the parent directory exists before the first append.
        await asyncio.to_thread(
            self._path.parent.mkdir, parents=True, exist_ok=True
        )
        logger.info("metrics JSONL sink: %s", self._path)

    @hookimpl
    async def on_metrics(self, name: str, value: float, tags: dict) -> None:
        """Append one JSON line per metric event. Fail-soft."""
        if self._path is None:
            return
        record = {"ts": time.time(), "name": name, "value": value, "tags": tags}
        try:
            await asyncio.to_thread(self._write_record, record)
        except Exception:
            logger.warning("metrics JSONL write failed for %s", self._path, exc_info=True)

    def _write_record(self, record: dict) -> None:
        """Write a single JSON record (sync, for use with to_thread)."""
        if self._handle is None:
            self._handle = RotatingAppender(self._path, self._max_bytes, self._backup_count)
        self._handle.write_line(json.dumps(record))

    @hookimpl
    async def on_stop(self) -> None:
        if self._handle is not None:
            await asyncio.to_thread(self._handle.close)
            self._handle = None
