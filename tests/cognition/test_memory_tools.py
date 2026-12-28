"""Tests for WP1b.3 — message_log FTS (message_fts) and memory tools.

Red phase: all tests in this file fail at collection with:
    ModuleNotFoundError: No module named 'corvidae.tools.memory_tools'
because corvidae/tools/memory_tools.py does not exist yet.

Designed failure reason: missing corvidae.tools.memory_tools module.

Covers:
- search_memory: FTS keyword search, date filters, the optional channel
  filter, demoted/superseded flags, include_demoted behavior, stat
  non-mutation.
- recall_raw: verbatim role:content dialog, participants header, token cap,
  channel_id predicate (interleaved-channel regression), stat bump.
- Whole memory (#168): both tools reach every channel's records.
- message_fts backfill: pre-existing rows indexed once; partial-backfill
  rerun completes without uniqueness error.
"""

import hashlib
import json
import logging
import math
import re
import time

import aiosqlite
import pytest
from _optional_extras import optional_extra

# PRIMARY IMPORT FAILURE — all tests below fail at collection time with
# ModuleNotFoundError: No module named 'corvidae.tools.memory_tools'
from fake_clock import install_kernel_clock
from helpers import (
    add_kernel_held,
    add_kernel_registry,
    attach_store,
    fresh_session_db_path,
    add_kernel_fork,
)

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.memory_tools import MemoryToolsPlugin

from corvidae.channel import Channel
from corvidae.hooks import create_plugin_manager
from corvidae.llm_plugin import LLMPlugin

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.memory import MemoryPlugin
from helpers import (
    CORRUPT_MESSAGES,
    insert_raw_message,
    skip_warnings,
    stub_llm_config,
    with_chat_llm,
)

from corvidae.persistence import PersistencePlugin, init_db

from .vec_seed import load_vec_for_seed

DIMS = 32

EMBED_CONFIG = {
    "llm": {
        "providers": {
            "main": {"base_url": "http://localhost:8080"},
            "embedding": {"base_url": "http://localhost:8081"},
        },
        "profiles": {
            "main": {"model": "chat"},
            "embedding": {
                "provider": "embedding",
                "kind": "embedding",
                "model": "test-embedder",
                "dimensions": DIMS,
            },
        },
    },
}

def bow_embed(text: str) -> list[float]:
    vec = [0.0] * DIMS
    for token in re.findall(r"\w+", text.lower()):
        bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % DIMS
        vec[bucket] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class StubEmbedClient:
    async def embed(self, texts, kind=None):
        return [bow_embed(t) for t in texts]

    async def chat(self, messages, tools=None, extra_body=None):
        raise AssertionError("tools tests must not call chat()")


async def build_tools_env(config=None):
    """Full pm: persistence + llm(stub) + held store + memory + memory_tools."""
    config = with_chat_llm(config or EMBED_CONFIG)
    db = await aiosqlite.connect(fresh_session_db_path(), isolation_level=None)
    await init_db(db)

    pm = create_plugin_manager()
    # Kernel plugins the memory plugin resolves with get_dependency (#1180).
    add_kernel_registry(pm)
    install_kernel_clock(pm)
    persistence = PersistencePlugin(pm)
    persistence.db, persistence.writer = await attach_store(db)
    pm.register(persistence, name="persistence")

    llm = LLMPlugin()
    pm.register(llm, name="llm")
    await llm.on_init(pm=pm, config=config)
    embedder = StubEmbedClient()
    llm._clients["main"] = embedder
    llm._clients["embedding"] = embedder
    stub_llm_config(llm, config.get("llm"))

    # The held-text store admits what memory contributes (#1176).
    await add_kernel_held(pm)

    add_kernel_fork(pm)
    memory = MemoryPlugin()
    pm.register(memory, name="memory")
    await memory.on_init(pm=pm, config=config)
    await memory.on_start(config=config)

    memory_tools = MemoryToolsPlugin()
    pm.register(memory_tools, name="memory_tools")
    await memory_tools.on_init(pm=pm, config=config)

    await load_vec_for_seed(db)
    return memory, memory_tools, db


async def get_tools(memory_tools: MemoryToolsPlugin) -> dict:
    """Register tools and return a name→fn dict."""
    tool_list = []
    await memory_tools.on_register_tools(tool_list)
    return {t.name: t.fn for t in tool_list}


async def seed_memory(
    db,
    channel_id: str,
    summary: str,
    importance: float = 0.5,
    indexed: int = 1,
    embedded: int = 1,
    retrieval_count: int = 0,
    last_retrieved_at: float | None = None,
    created_at: float | None = None,
    participants: list[str] | None = None,
    msg_id_start: int = 1,
    msg_id_end: int = 2,
) -> int:
    created_at = created_at or time.time()
    cursor = await db.execute(
        "INSERT INTO memory (channel_id, created_at, summary, importance, "
        "msg_id_start, msg_id_end, embedded, indexed, retrieval_count, "
        "last_retrieved_at, participants) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (channel_id, created_at, summary, importance, msg_id_start, msg_id_end,
         embedded, indexed, retrieval_count, last_retrieved_at,
         json.dumps(participants or []) ),
    )
    rowid = cursor.lastrowid
    if embedded:
        try:
            import sqlite_vec
            await db.execute(
                "INSERT INTO memory_vec (memory_id, embedding) VALUES (?, ?)",
                (rowid, sqlite_vec.serialize_float32(bow_embed(summary))),
            )
        except ImportError:
            pass
    await db.commit()
    return rowid


async def seed_message_log_row(
    db,
    channel_id: str,
    role: str,
    content: str,
    ts: float | None = None,
) -> int:
    """Insert a raw message_log row; returns its id."""
    msg = json.dumps({"role": role, "content": content})
    cursor = await db.execute(
        "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
        "VALUES (?, ?, ?, ?)",
        (channel_id, msg, ts or time.time(), "message"),
    )
    rowid = cursor.lastrowid
    await db.commit()
    return rowid


# ---------------------------------------------------------------------------
# WP1b.3 search_memory — keyword search and filters
# ---------------------------------------------------------------------------


class TestSearchMemory:
    """Keyword search with filters; scope; stat non-mutation."""

    async def test_keyword_search_finds_seeded_content(self):
        """search_memory must return results matching the query keyword."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        mid = await seed_memory(
            db, channel.id, "kestrel's ESP32 weather station wifi power-save dropout"
        )

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"]("ESP32 wifi")

        assert str(mid) in result or "ESP32" in result or "wifi" in result, (
            f"search_memory must find seeded content; got: {result!r}"
        )
        await db.close()

    async def test_date_filter_after_excludes_old_records(self):
        """search_memory after=<date> excludes records created before that date."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        old_ts = time.time() - 86400.0 * 30  # 30 days ago
        new_ts = time.time()

        _old_mid = await seed_memory(
            db, channel.id, "old ESP32 wifi record", created_at=old_ts
        )
        new_mid = await seed_memory(
            db, channel.id, "new ESP32 wifi record", created_at=new_ts
        )

        # Filter to only records after 7 days ago
        after_date = "2000-01-01"  # epoch-safe; adjust to test specific filtering
        # Use yesterday's date to exclude old_ts (30 days ago) but include new_ts
        import datetime
        yesterday = (
            datetime.datetime.utcfromtimestamp(time.time() - 86400.0)
            .date()
            .isoformat()
        )

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "ESP32 wifi", after=yesterday
        )

        assert str(new_mid) in result or "new" in result, (
            "after filter must allow the recent record"
        )
        # Old record (30 days ago) must not appear
        assert "old ESP32" not in result, (
            f"after filter must exclude old record; got: {result!r}"
        )
        await db.close()

    async def test_date_filter_before_excludes_new_records(self):
        """search_memory before=<date> excludes records created on/after that date."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        import datetime
        old_ts = time.time() - 86400.0 * 30
        _new_ts = time.time()

        old_mid = await seed_memory(
            db, channel.id, "old kestrel rain gauge location", created_at=old_ts
        )
        _new_mid = await seed_memory(
            db, channel.id, "new kestrel rain gauge update", created_at=time.time()
        )

        yesterday = (
            datetime.datetime.utcfromtimestamp(time.time() - 86400.0)
            .date()
            .isoformat()
        )

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "kestrel rain gauge", before=yesterday
        )

        assert str(old_mid) in result or "old" in result, (
            "before filter must include old record"
        )
        assert "new kestrel rain gauge update" not in result, (
            "before filter must exclude new record"
        )
        await db.close()

    async def test_unparseable_date_returns_error_string(self):
        """search_memory with an unparseable date returns an error string."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")
        await seed_memory(db, channel.id, "some summary")

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "some query", after="not-a-date"
        )

        assert "error" in result.lower() or "invalid" in result.lower(), (
            f"unparseable date must return error string; got: {result!r}"
        )
        await db.close()

    async def test_demoted_record_flagged_in_search_results(self):
        """search_memory must include demoted records and flag them [demoted]."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        _mid = await seed_memory(
            db, channel.id, "demoted record about kestrel wifi issue",
            indexed=0, embedded=0,
        )

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "kestrel wifi"
        )

        assert "[demoted]" in result, (
            f"demoted record must appear with [demoted] flag; got: {result!r}"
        )

    async def test_include_demoted_false_hides_demoted_records(self):
        """include_demoted=False restricts to indexed=1 records."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        _demoted_mid = await seed_memory(
            db, channel.id, "demoted record about rain gauge",
            indexed=0, embedded=0,
        )
        _active_mid = await seed_memory(
            db, channel.id, "active record about weather station",
            indexed=1, embedded=1,
        )

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "rain gauge", include_demoted=False
        )

        assert "[demoted]" not in result, (
            "include_demoted=False must hide demoted records"
        )
        assert "rain gauge" not in result, (
            "demoted rain gauge record must not appear with include_demoted=False"
        )
        await db.close()


# ---------------------------------------------------------------------------
# WP1b.3 recall_raw — verbatim dialog, channel predicate, stat bump
# ---------------------------------------------------------------------------


class TestRecallRaw:
    """recall_raw: verbatim dialog, participants header, cap, channel predicate."""

    async def test_recall_raw_returns_verbatim_dialog_with_header(self):
        """recall_raw returns role:content dialog with participants header."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        # Insert message_log rows
        msg1_id = await seed_message_log_row(db, channel.id, "user", "what is the wifi fix?")
        msg2_id = await seed_message_log_row(db, channel.id, "assistant", "disable WIFI_PS_NONE")

        mid = await seed_memory(
            db, channel.id, "kestrel wifi power-save fix",
            participants=["kestrel"],
            msg_id_start=msg1_id, msg_id_end=msg2_id,
        )

        tools = await get_tools(memory_tools)
        result = await tools["recall_raw"](mid)

        # Header with participants
        assert "kestrel" in result, f"participants header must be present; got: {result!r}"
        # Verbatim dialog
        assert "user: what is the wifi fix?" in result, (
            f"verbatim user message must appear; got: {result!r}"
        )
        assert "assistant: disable WIFI_PS_NONE" in result, (
            f"verbatim assistant message must appear; got: {result!r}"
        )
        await db.close()

    async def test_recall_raw_token_cap_truncates_with_marker(self):
        """recall_raw truncates to max_tokens and adds a truncation marker."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        # Insert many messages
        ids = []
        for i in range(20):
            msg_id = await seed_message_log_row(
                db, channel.id, "user" if i % 2 == 0 else "assistant",
                f"message content number {i} " + "word " * 20
            )
            ids.append(msg_id)

        mid = await seed_memory(
            db, channel.id, "long conversation summary",
            msg_id_start=min(ids), msg_id_end=max(ids),
        )

        tools = await get_tools(memory_tools)
        result = await tools["recall_raw"](mid, max_tokens=10)

        assert "[truncated" in result or "truncated" in result.lower(), (
            f"token-capped recall must include truncation marker; got: {result!r}"
        )
        await db.close()

    async def test_recall_raw_channel_id_predicate_excludes_foreign_rows(self):
        """recall_raw must filter by channel_id to exclude interleaved foreign-channel rows.

        message_log uses a global AUTOINCREMENT id. With two channels, a record's
        [msg_id_start, msg_id_end] range contains interleaved foreign-channel rows.
        An unfiltered BETWEEN would replay those rows: another channel's dialog under this record.

        (Design review important finding #3 — bootstrap-mapping §4.12.)
        """
        memory, memory_tools, db = await build_tools_env()
        channel_a = Channel(transport="irc", scope="#electronics")
        channel_b = Channel(transport="irc", scope="#garden")

        # Interleave messages from both channels in the global id sequence:
        # a1, b1, a2, b2
        a1 = await seed_message_log_row(db, channel_a.id, "user", "ESP32 wifi fix needed")
        b1 = await seed_message_log_row(db, channel_b.id, "user", "garden sensor data")
        a2 = await seed_message_log_row(db, channel_a.id, "assistant", "disable WIFI_PS_NONE")
        b2 = await seed_message_log_row(db, channel_b.id, "assistant", "MQTT garden/power")

        # channel_a's record spans a1..a2 (but b1 is inside that numeric range)
        mid_a = await seed_memory(
            db, channel_a.id, "channel A wifi memory",
            participants=["kestrel"],
            msg_id_start=a1, msg_id_end=a2,
        )

        tools = await get_tools(memory_tools)
        result = await tools["recall_raw"](mid_a)

        # channel_b's rows must NOT appear
        assert "garden sensor data" not in result, (
            f"recall_raw must not include foreign-channel row b1; got: {result!r}"
        )
        assert "MQTT garden/power" not in result, (
            f"recall_raw must not include foreign-channel row b2; got: {result!r}"
        )
        # channel_a's rows must appear
        assert "ESP32 wifi fix needed" in result, (
            f"recall_raw must include own-channel row a1; got: {result!r}"
        )
        assert "disable WIFI_PS_NONE" in result, (
            f"recall_raw must include own-channel row a2; got: {result!r}"
        )
        await db.close()

    async def test_recall_raw_bumps_access_stats(self):
        """recall_raw must bump retrieval_count and set last_retrieved_at."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        msg1 = await seed_message_log_row(db, channel.id, "user", "hello")
        msg2 = await seed_message_log_row(db, channel.id, "assistant", "hi")
        mid = await seed_memory(
            db, channel.id, "greeting exchange",
            retrieval_count=0, last_retrieved_at=None,
            msg_id_start=msg1, msg_id_end=msg2,
        )

        tools = await get_tools(memory_tools)
        await tools["recall_raw"](mid)

        async with db.execute(
            "SELECT retrieval_count, last_retrieved_at FROM memory WHERE id = ?", (mid,)
        ) as c:
            count, last = await c.fetchone()

        assert count == 1, "recall_raw must increment retrieval_count"
        assert isinstance(last, float) and last > 0, (
            "recall_raw must set last_retrieved_at to current time"
        )
        await db.close()

    async def test_recall_raw_works_on_demoted_record(self):
        """recall_raw can fetch demoted and superseded records (remember harder)."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        msg1 = await seed_message_log_row(db, channel.id, "user", "demoted content here")
        msg2 = await seed_message_log_row(db, channel.id, "assistant", "old reply")
        mid = await seed_memory(
            db, channel.id, "demoted record for recall_raw test",
            indexed=0, embedded=0,
            msg_id_start=msg1, msg_id_end=msg2,
        )

        tools = await get_tools(memory_tools)
        result = await tools["recall_raw"](mid)

        assert "demoted content here" in result, (
            f"recall_raw must work on demoted records; got: {result!r}"
        )
        await db.close()


# ---------------------------------------------------------------------------
# Issue #168: the tools span the whole memory
# ---------------------------------------------------------------------------


class TestToolsSpanWholeMemory:
    """search_memory and recall_raw reach every channel's records."""

    async def test_search_memory_sees_other_channel_memories(self):
        memory, memory_tools, db = await build_tools_env()
        channel_a = Channel(transport="irc", scope="#electronics")
        await seed_memory(db, channel_a.id, "channel A wifi password hunter2")

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "wifi password hunter2"
        )

        assert "hunter2" in result, result
        await db.close()

    async def test_search_memory_sees_other_transport_memories(self):
        memory, memory_tools, db = await build_tools_env()
        await seed_memory(db, "signal:runtime-aci", "kestrel solar MQTT signal fact")

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "solar MQTT"
        )

        assert "signal fact" in result, result
        await db.close()

    async def test_recall_raw_replays_another_channels_dialog(self):
        """recall_raw replays the record's own channel's messages, and bumps stats."""
        memory, memory_tools, db = await build_tools_env()
        channel_a = Channel(transport="irc", scope="#electronics")
        channel_b = Channel(transport="irc", scope="#garden")
        msg1 = await seed_message_log_row(db, channel_b.id, "user", "garden channel content")
        msg2 = await seed_message_log_row(db, channel_b.id, "assistant", "garden reply")
        # A row from a third channel inside the id range must stay out.
        await seed_message_log_row(db, channel_a.id, "user", "interleaved foreign row")
        msg3 = await seed_message_log_row(db, channel_b.id, "user", "later garden row")
        mid_b = await seed_memory(
            db, channel_b.id, "garden memory about solar",
            retrieval_count=0, msg_id_start=msg1, msg_id_end=msg3,
        )

        tools = await get_tools(memory_tools)
        result = await tools["recall_raw"](mid_b)

        assert "error" not in result.lower(), result
        assert "garden channel content" in result, result
        assert "interleaved foreign row" not in result, (
            "message_log ids are global: the channel_id predicate must stay"
        )
        async with db.execute(
            "SELECT retrieval_count FROM memory WHERE id = ?", (mid_b,)
        ) as c:
            assert (await c.fetchone())[0] == 1
        await db.close()

    async def test_search_memory_channel_arg_narrows_to_that_channel(self):
        """channel= is an equality filter over the whole memory, not a boundary."""
        memory, memory_tools, db = await build_tools_env()
        await seed_memory(db, "signal:runtime-aci", "kestrel solar MQTT from signal")
        await seed_memory(db, "irc:#garden", "kestrel solar MQTT from garden")

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "solar MQTT", channel="signal:runtime-aci"
        )

        assert "from signal" in result, result
        assert "from garden" not in result, result
        await db.close()

    async def test_search_memory_channel_arg_is_not_a_pattern(self):
        # channel= matches by equality: a pattern must not become a GLOB
        # over every matching channel.
        memory, memory_tools, db = await build_tools_env()
        await seed_memory(db, "signal:runtime-aci", "kestrel solar MQTT literal")

        tools = await get_tools(memory_tools)
        # Positive control: the exact id finds the record...
        exact = await tools["search_memory"](
            "solar MQTT", channel="signal:runtime-aci"
        )
        assert "literal" in exact, exact
        # ...and the pattern, which a GLOB would match, finds nothing.
        result = await tools["search_memory"](
            "solar MQTT", channel="signal:*"
        )

        # Ends with the message: without sqlite-vec a keyword-only note leads (#667).
        assert result.endswith("No memories found matching your query."), result
        await db.close()

    async def test_search_memory_unknown_channel_arg_finds_nothing(self):
        # No visible-channel list to name any more: an unknown channel is
        # simply an empty filter, not an error.
        memory, memory_tools, db = await build_tools_env()
        await seed_memory(db, "irc:#electronics", "kestrel solar MQTT here")

        tools = await get_tools(memory_tools)
        # Positive control: the channel that has the record finds it...
        assert "here" in await tools["search_memory"](
            "solar MQTT", channel="irc:#electronics"
        )
        # ...and an unknown channel is an empty filter, not an error.
        result = await tools["search_memory"](
            "solar MQTT", channel="irc:#nowhere"
        )

        # Ends with the message: without sqlite-vec a keyword-only note leads (#667).
        assert result.endswith("No memories found matching your query."), result
        await db.close()


# ---------------------------------------------------------------------------
# WP1b.3 stat semantics: recall_raw bumps, search_memory does not
# ---------------------------------------------------------------------------


class TestStatSemantics:
    """search_memory must not bump stats; recall_raw must bump them."""

    async def test_search_memory_does_not_bump_stats(self):
        """search_memory leaves retrieval_count and last_retrieved_at unchanged."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        mid = await seed_memory(
            db, channel.id, "kestrel ESP32 birdhouse firmware PlatformIO",
            retrieval_count=0, last_retrieved_at=None,
        )

        tools = await get_tools(memory_tools)
        await tools["search_memory"]("ESP32 PlatformIO")

        async with db.execute(
            "SELECT retrieval_count, last_retrieved_at FROM memory WHERE id = ?", (mid,)
        ) as c:
            count, last = await c.fetchone()

        assert count == 0, "search_memory must not increment retrieval_count"
        assert last is None, "search_memory must not set last_retrieved_at"
        await db.close()

    async def test_recall_raw_bumps_stats_search_memory_does_not(self):
        """Two tools, two behaviors: recall_raw bumps, search_memory does not."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        msg1 = await seed_message_log_row(db, channel.id, "user", "kestrel stats test")
        msg2 = await seed_message_log_row(db, channel.id, "assistant", "reply stats")
        mid = await seed_memory(
            db, channel.id, "kestrel stats test memory",
            retrieval_count=0, last_retrieved_at=None,
            msg_id_start=msg1, msg_id_end=msg2,
        )

        tools = await get_tools(memory_tools)
        # search_memory first
        await tools["search_memory"]("kestrel stats")
        async with db.execute(
            "SELECT retrieval_count FROM memory WHERE id = ?", (mid,)
        ) as c:
            assert (await c.fetchone())[0] == 0, (
                "retrieval_count must be 0 after search_memory"
            )

        # recall_raw second
        await tools["recall_raw"](mid)
        async with db.execute(
            "SELECT retrieval_count FROM memory WHERE id = ?", (mid,)
        ) as c:
            assert (await c.fetchone())[0] == 1, (
                "retrieval_count must be 1 after recall_raw"
            )
        await db.close()


# ---------------------------------------------------------------------------
# WP1b.3 message_fts backfill
# ---------------------------------------------------------------------------


class TestMessageFtsBackfill:
    """Backfill indexes pre-existing message_log rows exactly once.

    The backfill selects rows absent from message_fts (NOT IN rowid)
    so it is crash-safe: a rerun after partial completion picks up only
    missing rows without hitting FTS5 rowid uniqueness.
    """

    async def test_preexisting_rows_indexed_by_backfill(self):
        """Rows in message_log before MemoryPlugin starts are indexed by backfill."""
        # Build a fresh DB with message_log rows (no FTS yet)
        db = await aiosqlite.connect(fresh_session_db_path(), isolation_level=None)
        await init_db(db)

        # Insert messages before memory schema (no FTS triggers yet)
        ids = []
        for i in range(5):
            cursor = await db.execute(
                "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
                "VALUES (?, ?, ?, ?)",
                ("irc:#test", json.dumps({"role": "user", "content": f"preexisting message {i}"}),
                 time.time(), "message"),
            )
            ids.append(cursor.lastrowid)
        await db.commit()

        # Now initialize the memory stack (schema + backfill)
        pm = create_plugin_manager()
        # Kernel plugins the memory plugin resolves with get_dependency (#1180).
        add_kernel_registry(pm)
        install_kernel_clock(pm)
        persistence = PersistencePlugin(pm)
        persistence.db, persistence.writer = await attach_store(db)
        pm.register(persistence, name="persistence")

        llm = LLMPlugin()
        pm.register(llm, name="llm")
        await llm.on_init(pm=pm, config=EMBED_CONFIG)
        llm._clients["embedding"] = StubEmbedClient()

        add_kernel_fork(pm)
        memory = MemoryPlugin()
        pm.register(memory, name="memory")
        await memory.on_init(pm=pm, config=EMBED_CONFIG)
        await memory.on_start(config=EMBED_CONFIG)
        await memory.wait_for_background_tasks()  # wait for backfill

        # message_fts must now contain the pre-existing rows
        async with db.execute("SELECT COUNT(*) FROM message_fts") as c:
            fts_count = (await c.fetchone())[0]

        assert fts_count >= len(ids), (
            f"backfill must index all {len(ids)} pre-existing message_log rows; "
            f"message_fts has {fts_count}"
        )
        await db.close()

    async def test_backfill_rerun_after_partial_completes_without_uniqueness_error(self):
        """Partial backfill crash-safe: rerun completes the remaining rows.

        The backfill uses 'NOT IN (SELECT rowid FROM message_fts)' so a rerun
        skips already-indexed rows and does not hit FTS5 rowid uniqueness error.
        (Design review cosmetic finding #3 — verified empirically, SQLite 3.47.1.)
        """
        db = await aiosqlite.connect(fresh_session_db_path(), isolation_level=None)
        await init_db(db)

        # Insert 10 messages
        all_ids = []
        for i in range(10):
            cursor = await db.execute(
                "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
                "VALUES (?, ?, ?, ?)",
                ("irc:#test",
                 json.dumps({"role": "user", "content": f"crash-safe test message {i}"}),
                 time.time(), "message"),
            )
            all_ids.append(cursor.lastrowid)
        await db.commit()

        # Initialize memory to create schema (including message_fts)
        pm = create_plugin_manager()
        # Kernel plugins the memory plugin resolves with get_dependency (#1180).
        add_kernel_registry(pm)
        install_kernel_clock(pm)
        persistence = PersistencePlugin(pm)
        persistence.db, persistence.writer = await attach_store(db)
        pm.register(persistence, name="persistence")
        llm = LLMPlugin()
        pm.register(llm, name="llm")
        await llm.on_init(pm=pm, config=EMBED_CONFIG)
        llm._clients["embedding"] = StubEmbedClient()
        add_kernel_fork(pm)
        memory = MemoryPlugin()
        pm.register(memory, name="memory")
        await memory.on_init(pm=pm, config=EMBED_CONFIG)
        await memory.on_start(config=EMBED_CONFIG)
        await memory.wait_for_background_tasks()

        # Simulate partial backfill: manually insert only the first 5 rows into
        # message_fts, then delete them so we have a partial state.
        # (The real test: run backfill twice; second run must not raise.)
        # Actually, do it cleanly: delete half the fts rows, simulate crash mid-run.
        first_five = all_ids[:5]
        for rowid in first_five:
            await db.execute("DELETE FROM message_fts WHERE rowid = ?", (rowid,))
        await db.commit()

        # Rerun: a second on_start triggers the backfill task again
        memory2 = MemoryPlugin()
        await memory2.on_init(pm=pm, config=EMBED_CONFIG)
        await memory2.on_start(config=EMBED_CONFIG)
        await memory2.wait_for_background_tasks()  # must not raise uniqueness error

        # All rows must now be in message_fts
        async with db.execute("SELECT COUNT(*) FROM message_fts") as c:
            fts_count = (await c.fetchone())[0]

        assert fts_count == len(all_ids), (
            f"after crash-safe rerun, all {len(all_ids)} rows must be indexed; "
            f"got {fts_count}"
        )
        await db.close()

    async def test_fts_trigger_on_new_insert(self):
        """Newly inserted message_log rows are FTS-indexed via the insert trigger."""
        memory, memory_tools, db = await build_tools_env()

        # Insert after schema is in place (triggers are active)
        cursor = await db.execute(
            "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
            "VALUES (?, ?, ?, ?)",
            ("irc:#test",
             json.dumps({"role": "user", "content": "unique phrase zorkblarg"}),
             time.time(), "message"),
        )
        new_id = cursor.lastrowid
        await db.commit()

        async with db.execute(
            "SELECT rowid FROM message_fts WHERE message_fts MATCH '\"zorkblarg\"'"
        ) as c:
            rows = await c.fetchall()
        assert any(r[0] == new_id for r in rows), (
            "insert trigger must index new message_log rows into message_fts"
        )
        await db.close()

    async def test_fts_trigger_on_update_message(self):
        """Updating message_log.message re-indexes the row (update trigger).

        The update trigger uses plain DELETE (not FTS5 'delete' command) because
        message_fts is a regular (non-external-content) FTS5 table.
        (Design review important finding #1 — fix verified empirically, SQLite 3.47.1.)
        """
        memory, memory_tools, db = await build_tools_env()

        cursor = await db.execute(
            "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
            "VALUES (?, ?, ?, ?)",
            ("irc:#test",
             json.dumps({"role": "user", "content": "original secret content"}),
             time.time(), "message"),
        )
        row_id = cursor.lastrowid
        await db.commit()

        # Replace the row's text, as a hand edit would
        replacement = json.dumps({"role": "user", "content": "replacement text"})
        # This UPDATE must not raise "SQL logic error" (the bug fixed by using
        # plain DELETE instead of the FTS5 'delete' command in the trigger).
        await db.execute(
            "UPDATE message_log SET message = ? WHERE id = ?", (replacement, row_id)
        )
        await db.commit()

        # Original content must no longer be findable
        async with db.execute(
            "SELECT rowid FROM message_fts WHERE message_fts MATCH '\"secret\"'"
        ) as c:
            rows = await c.fetchall()
        assert not any(r[0] == row_id for r in rows), (
            "original content must not be FTS-indexed after the UPDATE"
        )

        # The new text must be indexed
        async with db.execute(
            "SELECT rowid FROM message_fts WHERE message_fts MATCH '\"replacement\"'"
        ) as c:
            rows = await c.fetchall()
        assert any(r[0] == row_id for r in rows), (
            "the new text must be FTS-indexed after the update trigger fires"
        )
        await db.close()


# ---------------------------------------------------------------------------
# WP1b.3 tags filter (green fix #2 — 2026-07-07)
# ---------------------------------------------------------------------------


class TestTagsFilter:
    """search_memory tags= parameter must filter by topic_tags JSON array.

    Green fix report finding #3: tags parameter was accepted but never applied,
    returning unfiltered results when tags were specified.
    """

    async def _seed_with_tags(self, db, channel_id, summary, tags):
        """Seed a memory row with topic_tags as a JSON array."""
        cursor = await db.execute(
            "INSERT INTO memory (channel_id, created_at, summary, importance, "
            "msg_id_start, msg_id_end, embedded, indexed, topic_tags) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (channel_id, time.time(), summary, 0.5, 1, 2, 0, 1,
             json.dumps(tags)),
        )
        rowid = cursor.lastrowid
        await db.commit()
        return rowid

    async def test_tags_filter_returns_only_matching_records(self):
        """search_memory(tags=['electronics']) must exclude records without that tag.

        Both records share a common query keyword ('kestrel') but differ by tag.
        The tags filter must narrow to only the electronics-tagged one.
        """
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        elec_mid = await self._seed_with_tags(
            db, channel.id,
            "kestrel ESP32 firmware build power-save dropout electronics",
            ["electronics", "firmware"],
        )
        garden_mid = await self._seed_with_tags(
            db, channel.id,
            "kestrel solar panel rain gauge sensor garden mqtt",
            ["garden", "sensors"],
        )

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "kestrel", tags=["electronics"]
        )

        # The electronics record must appear (has matching tag)
        assert str(elec_mid) in result or "ESP32" in result or "firmware" in result, (
            f"electronics-tagged record must appear with tags=['electronics']; got: {result!r}"
        )
        # The garden record must not appear (lacks 'electronics' tag)
        assert "rain gauge" not in result and "garden mqtt" not in result, (
            f"garden-tagged record must be excluded by tags=['electronics']; got: {result!r}"
        )
        await db.close()

    async def test_tags_filter_excludes_untagged_and_wrong_tagged_records(self):
        """Tags filter excludes records with no topic_tags or wrong tags."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        # Record with matching tag
        matching_mid = await self._seed_with_tags(
            db, channel.id, "solar charge controller MPPT",
            ["solar", "power"],
        )
        # Record with different tags
        nonmatching_mid = await self._seed_with_tags(
            db, channel.id, "solar charge MPPT algorithm different tags",
            ["network", "mqtt"],
        )

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "solar charge MPPT", tags=["solar"]
        )

        assert str(matching_mid) in result or "controller" in result, (
            f"matching-tag record must appear; got: {result!r}"
        )
        assert str(nonmatching_mid) not in result or "different tags" not in result, (
            f"non-matching-tag record must not appear; got: {result!r}"
        )
        await db.close()

    async def test_tags_filter_none_returns_all_records(self):
        """tags=None (default) must not apply any tag filter — all records returned."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        mid1 = await self._seed_with_tags(
            db, channel.id, "ESP32 firmware update kestrel build",
            ["electronics"],
        )
        mid2 = await self._seed_with_tags(
            db, channel.id, "kestrel garden sensor mqtt firmware",
            ["garden"],
        )

        tools = await get_tools(memory_tools)
        result = await tools["search_memory"](
            "kestrel firmware", tags=None
        )

        # Both records should appear since tags=None disables filtering
        assert str(mid1) in result or "ESP32" in result or "electronics" in result, (
            f"first record must appear with tags=None; got: {result!r}"
        )
        assert str(mid2) in result or "garden" in result or "sensor" in result, (
            f"second record must appear with tags=None; got: {result!r}"
        )
        await db.close()


# ---------------------------------------------------------------------------
# WP1b.3 token cap (green fix #2 — 2026-07-07)
# ---------------------------------------------------------------------------


class TestTokenCap:
    """search_memory must be token-capped like recall_raw.

    Green fix report finding #4: search_memory had only a LIMIT 50 row cap,
    with no token/character cap. A broad query with 50 long summaries could
    inflate the agent's context window by ~2500 tokens.
    """

    async def test_search_memory_token_cap_truncates_oversized_result(self):
        """search_memory with max_tokens=<small> truncates results with a marker."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        # Seed many records with substantial summaries
        for i in range(15):
            await seed_memory(
                db, channel.id,
                f"kestrel wifi sensor firmware build ESP32 record {i} " + "word " * 30,
            )

        tools = await get_tools(memory_tools)
        # max_tokens=1 is extremely small — guarantees truncation
        result = await tools["search_memory"](
            "kestrel wifi", max_tokens=1
        )

        assert "[truncated" in result or "truncated" in result.lower(), (
            f"search_memory with max_tokens=1 must include truncation marker; got: {result!r}"
        )
        await db.close()

    async def test_search_memory_large_token_cap_returns_all(self):
        """search_memory with a large max_tokens returns all matched results."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")

        # Seed a small number of records
        mids = []
        for i in range(3):
            mid = await seed_memory(
                db, channel.id,
                f"kestrel solar panel sensor record {i}",
            )
            mids.append(mid)

        tools = await get_tools(memory_tools)
        # Large cap — all records must appear
        result = await tools["search_memory"](
            "kestrel solar panel", max_tokens=100000
        )

        assert "[truncated" not in result, (
            "large max_tokens must not trigger truncation for a small result set"
        )
        for mid in mids:
            assert str(mid) in result, (
                f"record {mid} must appear with large max_tokens; got: {result!r}"
            )
        await db.close()

# ---------------------------------------------------------------------------
# Schema availability and FTS failure fallbacks
# ---------------------------------------------------------------------------


class TestSchemaAndSearchDegradation:
    async def test_search_memory_retries_while_schema_initializes(self, monkeypatch):
        """A None schema may be a concurrent initializer; retry before failing."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")
        await seed_memory(db, channel.id, "kestrel ESP32 retry probe")

        real = memory._ensure_schema
        calls = []

        async def flaky():
            calls.append(1)
            if len(calls) < 3:
                return None
            return await real()

        monkeypatch.setattr(memory, "_ensure_schema", flaky)
        result = await (await get_tools(memory_tools))["search_memory"](
            "kestrel"
        )

        assert "retry probe" in result, result
        assert len(calls) >= 3
        await db.close()

    async def test_recall_raw_retries_while_schema_initializes(self, monkeypatch):
        """recall_raw must also wait out a transiently unavailable schema."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")
        msg = await seed_message_log_row(db, channel.id, "user", "raw retry probe")
        mid = await seed_memory(
            db, channel.id, "probe memory", msg_id_start=msg, msg_id_end=msg
        )

        real = memory._ensure_schema
        calls = []

        async def flaky():
            calls.append(1)
            if len(calls) < 3:
                return None
            return await real()

        monkeypatch.setattr(memory, "_ensure_schema", flaky)
        result = await (await get_tools(memory_tools))["recall_raw"](mid)

        assert "raw retry probe" in result, result
        assert len(calls) >= 3
        await db.close()

    async def test_fts_failure_falls_back_to_scan(self, caplog):
        """A broken FTS index degrades to a summary scan, not a hard error."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")
        await seed_memory(db, channel.id, "kestrel ESP32 fallback probe")

        # Simulate FTS corruption/unavailability while the memory table is fine.
        await db.execute("DROP TABLE memory_fts")
        await db.commit()

        with caplog.at_level(logging.WARNING, logger="corvidae.tools.memory_tools"):
            result = await (await get_tools(memory_tools))["search_memory"](
                "ESP32 wifi"
            )

        assert "fallback probe" in result, result
        assert "search failed internally" not in result
        assert any(
            "falling back" in r.getMessage()
            for r in caplog.records if r.levelno >= logging.WARNING
        ), [r.getMessage() for r in caplog.records]
        await db.close()


class TestRecallRawUnsent:
    """WP2.8 follow-through: a withheld (UNSENT) row was never said."""

    async def test_recall_raw_labels_unsent_rows(self):
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")
        msg1_id = await seed_message_log_row(db, channel.id, "user", "anything new?")
        cursor = await db.execute(
            "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
            "VALUES (?, ?, ?, ?)",
            (channel.id, json.dumps({"role": "assistant", "content": "kept quiet"}), time.time(), "unsent"),
        )
        msg2_id = cursor.lastrowid
        await db.commit()
        mid = await seed_memory(db, channel.id, "quiet exchange", msg_id_start=msg1_id, msg_id_end=msg2_id)

        result = await (await get_tools(memory_tools))["recall_raw"](mid)

        assert "assistant (withheld, not sent): kept quiet" in result
        assert "\nassistant: kept quiet" not in result
        await db.close()


# ---------------------------------------------------------------------------
# Corrupt message_log rows (#232)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("value_sql", "params"), CORRUPT_MESSAGES)
class TestCorruptRows:

    async def test_recall_raw_skips_corrupt_row_with_warning(
        self, caplog, value_sql, params
    ):
        """recall_raw returns the valid rows in order and warns about the corrupt one."""
        memory, memory_tools, db = await build_tools_env()
        channel = Channel(transport="irc", scope="#electronics")
        first = await seed_message_log_row(db, channel.id, "user", "alpha question")
        corrupt = await insert_raw_message(
            db, channel.id, value_sql, params, drop_fts_trigger=True
        )
        last = await seed_message_log_row(db, channel.id, "assistant", "omega answer")
        mid = await seed_memory(
            db, channel.id, "kestrel summary", msg_id_start=first, msg_id_end=last
        )

        with caplog.at_level(logging.WARNING):
            result = await (await get_tools(memory_tools))["recall_raw"](
                mid
            )

        assert result.index("user: alpha question") < result.index(
            "assistant: omega answer"
        )
        skips = skip_warnings(caplog, corrupt, channel.id)
        assert skips, [r.getMessage() for r in caplog.records]
        assert any("inspect the row and repair it by hand" in w for w in skips), skips
        await db.close()

    async def test_fts_backfill_indexes_valid_rows_and_corrupt_as_empty(
        self, caplog, value_sql, params
    ):
        """A corrupt row doesn't abandon the backfill; it is indexed as empty text."""
        memory, _tools, db = await build_tools_env()
        channel_id = "irc:#electronics"
        first = await seed_message_log_row(db, channel_id, "user", "zebra unique")
        corrupt = await insert_raw_message(
            db, channel_id, value_sql, params, drop_fts_trigger=True
        )
        last = await seed_message_log_row(db, channel_id, "user", "quokka unique")
        # Forget the index so the backfill has all three rows to do
        await db.execute("DELETE FROM message_fts")
        await db.commit()

        with caplog.at_level(logging.WARNING):
            await memory._backfill_message_fts()

        async with db.execute(
            "SELECT rowid, content_text FROM message_fts ORDER BY rowid"
        ) as cursor:
            indexed = await cursor.fetchall()
        assert indexed == [(first, "zebra unique"), (corrupt, ""), (last, "quokka unique")]
        assert skip_warnings(caplog, corrupt, channel_id)
        assert not [r for r in caplog.records if "backfill failed" in r.getMessage()]
        await db.close()
