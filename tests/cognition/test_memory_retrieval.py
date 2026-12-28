"""Tests for the retrieval read path (Phase 1a WP1a.7, bootstrap-mapping §3.1).

before_held_compose embeds the inbound user text, scores vec-KNN candidates
by similarity × recency decay, annotates relevance bands, admits the
winners through the funnel, bumps access stats for what was admitted, and
persists a retrieval_log row. Encoder failure degrades to FTS5.

The stub embedder is a deterministic hashed bag-of-words unit vector, so
related texts have reproducibly higher cosine similarity.
"""

import asyncio
import hashlib
import json
import logging
import math
import re
import time
from pathlib import Path

import aiosqlite
import pytest
from _optional_extras import optional_extra
from helpers import (
    add_kernel_held,
    add_kernel_registry,
    attach_store,
    fresh_session_db_path,
    memory_turn,
    add_kernel_fork,
)

from corvidae.channel import Channel
from corvidae.context import ContextWindow, MessageType

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.funnel import FunnelPlugin
from fake_clock import install_kernel_clock
from helpers import stub_llm_config, with_chat_llm

from corvidae.hooks import create_plugin_manager
from corvidae.llm_plugin import LLMPlugin
from tests.cognition.trace_helpers import TraceRecorder, add_trace

from .vec_seed import load_vec_for_seed

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.memory import SQLITE_VEC_KNN_MAX, MemoryPlugin
from evals.metrics import recall_at_k

from corvidae.persistence import PersistencePlugin, init_db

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


# Retrieval settings whose gate admits any record with a measured similarity
# (#409). For tests of admission mechanics (dedupe, access stats, logging,
# window exclusion), not of the gate: the stub embedder's hashed cosines put
# most paraphrases below the default thresholds, and since #409 a weak record
# is no longer admitted when nothing else matched.
GATE_OPEN = {"band_on": "similarity", "bands": {"moderate": 0.0}}


def gate_open(config: dict | None = None) -> dict:
    """``config`` (default EMBED_CONFIG) with GATE_OPEN under memory.retrieval;
    retrieval keys already in ``config`` win."""
    config = config or EMBED_CONFIG
    memory = dict(config.get("memory", {}))
    memory["retrieval"] = {**GATE_OPEN, **memory.get("retrieval", {})}
    return {**config, "memory": memory}


def bow_embed(text: str) -> list[float]:
    """Deterministic hashed bag-of-words unit vector."""
    vec = [0.0] * DIMS
    for token in re.findall(r"\w+", text.lower()):
        bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % DIMS
        vec[bucket] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class StubEmbedClient:
    """Embedding client stand-in with a controllable failure mode."""

    def __init__(self):
        self.fail = False
        self.calls: list[list[str]] = []

    async def embed(self, texts, kind=None):
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("encoder down")
        return [bow_embed(t) for t in texts]

    async def chat(self, messages, tools=None, extra_body=None):
        raise AssertionError("retrieval must not call chat()")


async def build_retrieval_env(config=None, db_path=":memory:"):
    """persistence + llm(stub embedder) + held store + funnel + memory on one pm.

    ``db_path`` lets a test open a pre-seeded on-disk database.
    Returns (memory, embedder, channel, conv, db).
    """
    config = with_chat_llm(config or EMBED_CONFIG)
    # The write route needs a file; ":memory:" gets a fresh temp one.
    if db_path == ":memory:":
        db_path = fresh_session_db_path()
    db = await aiosqlite.connect(db_path, isolation_level=None)
    await init_db(db)

    pm = create_plugin_manager()
    # Kernel clock, which memory resolves in on_start (#1180).
    install_kernel_clock(pm)
    persistence = PersistencePlugin(pm)
    persistence.db, persistence.writer = await attach_store(db)
    pm.register(persistence, name="persistence")
    # Memory reports its retrieval profile through on_trace_record.
    add_trace(pm)

    llm = LLMPlugin()
    pm.register(llm, name="llm")
    await llm.on_init(pm=pm, config=config)
    embedder = StubEmbedClient()
    llm._clients["main"] = embedder
    llm._clients["embedding"] = embedder
    stub_llm_config(llm, config.get("llm"))

    # The held-text store admits what memory contributes, under the funnel's
    # policy (#1176); the store reads the registry and the clock.
    add_kernel_registry(pm)
    await add_kernel_held(pm)
    funnel = FunnelPlugin()
    pm.register(funnel, name="funnel")
    await funnel.on_init(pm=pm, config=config)

    add_kernel_fork(pm)
    memory = MemoryPlugin()
    pm.register(memory, name="memory")
    await memory.on_init(pm=pm, config=config)
    await memory.on_start(config=config)

    channel = Channel(transport="irc", scope="#electronics")
    conv = ContextWindow(channel.id)
    channel.conversation = conv
    await load_vec_for_seed(db)
    return memory, embedder, channel, conv, db


async def seed_memory(
    db, channel_id: str, summary: str, created_at: float | None = None,
    embedded: bool = True,
) -> int:
    """Insert one memory row (+ vec row when embedded).

    The vec import happens only when a vec row is written, so seeding with
    ``embedded=False`` works in a build without sqlite-vec (#130).
    """
    cursor = await db.execute(
        "INSERT INTO memory (channel_id, created_at, summary, importance, "
        "msg_id_start, msg_id_end, embedded) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (channel_id, created_at or time.time(), summary, 0.5, 1, 2,
         1 if embedded else 0),
    )
    rowid = cursor.lastrowid
    if embedded:
        try:
            import sqlite_vec
        except ImportError:
            # The test asked for a vec row, which this build cannot write.
            # Skipping matches the file's other sqlite-vec guards (#130).
            pytest.skip("sqlite-vec unavailable; this test needs an embedded row")

        await db.execute(
            "INSERT INTO memory_vec (memory_id, embedding) VALUES (?, ?)",
            (rowid, sqlite_vec.serialize_float32(bow_embed(summary))),
        )
    await db.commit()
    return rowid


async def ask(memory, channel, conv, text: str) -> None:
    """Simulate the turn-loop entry: append the user message, fire retrieval."""
    conv.append({"role": "user", "content": text})
    await memory_turn(memory, channel=channel, trace_id=None)


def context_messages(conv) -> list[dict]:
    return [m for m in conv.messages
            if m.get("_message_type") == MessageType.CONTEXT]


class TestRetrievalBasics:
    async def test_relevant_memory_ranks_first_with_bands_and_framing(self):
        memory, embedder, channel, conv, db = await build_retrieval_env()
        relevant = await seed_memory(
            db, channel.id,
            "kestrel's ESP32 weather station kept dropping off wifi until "
            "power-save was disabled",
        )
        await seed_memory(
            db, channel.id, "the greenhouse humidity sensor reads four percent high",
        )

        await ask(memory, channel, conv,
                  "why did the ESP32 weather station drop off wifi?")

        contexts = context_messages(conv)
        assert len(contexts) == 1
        content = contexts[0]["content"]
        # Funnel framing wraps the entries.
        assert content.startswith("[CONTEXT from memory")
        assert content.rstrip().endswith("[end CONTEXT from memory]")
        # An age and the record id prefix each line, after a [marginal] label
        # when the record banded moderate (#409, #632); a strong record
        # carries no label.
        assert re.search(
            rf"^(\[marginal\] )?\((now|\d+[mhd]), memory {relevant}\) .*wifi",
            content, re.MULTILINE,
        )
        # The relevant memory is the first entry line.
        lines = content.split("\n")[1:-1]
        assert "wifi" in lines[0]
        await db.close()

    async def test_no_memories_admits_nothing(self):
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await ask(memory, channel, conv, "anything at all?")
        assert context_messages(conv) == []
        await db.close()

    async def test_notification_turns_skip_retrieval(self):
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await seed_memory(db, channel.id, "some memory about wifi networks")
        conv.append({"role": "system", "content": "[task]\n\nwifi wifi wifi"})
        await memory_turn(memory, channel=channel, trace_id=None)
        assert context_messages(conv) == []
        assert embedder.calls == []
        await db.close()


class TestWholeMemory:
    """Retrieval spans every channel's memory (issue #168, principle 14)."""

    async def test_other_channel_memories_surface(self):
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await seed_memory(
            db, "irc:#garden",
            "the solar charge controller logs power data to MQTT",
        )
        await ask(memory, channel, conv,
                  "where does the solar charge controller log power data?")
        contexts = context_messages(conv)
        assert len(contexts) == 1
        assert "MQTT" in contexts[0]["content"]
        await db.close()

    async def test_other_transport_memories_surface(self):
        # A transport the caller has never shared a channel with.
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await seed_memory(db, "signal:a1b2-runtime-aci",
                          "the rain gauge is on the north fence")
        await ask(memory, channel, conv, "where is the rain gauge?")
        contexts = context_messages(conv)
        assert len(contexts) == 1
        assert "north fence" in contexts[0]["content"]
        await db.close()

    async def test_whole_memory_applies_in_fts_degraded_path(self):
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await seed_memory(db, "signal:some-aci",
                          "kestrel's weather station uses an ESP32 board")
        embedder.fail = True
        await ask(memory, channel, conv, "what board does the weather station use?")
        contexts = context_messages(conv)
        assert len(contexts) == 1
        assert "ESP32" in contexts[0]["content"]
        await db.close()

    async def test_retrieve_takes_no_channel(self):
        # retrieve() takes no channel to scope by; its only channel input is
        # the optional window exclusion (#634), which is not a scope.
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await seed_memory(db, "irc:#garden", "the rain gauge is on the north fence")
        candidates, degraded = await memory.retrieve("where is the rain gauge?")
        assert not degraded
        assert [c["summary"] for c in candidates] == [
            "the rain gauge is on the north fence"
        ]
        await db.close()


class TestDedupeAndStats:
    async def test_reasking_does_not_duplicate_context(self):
        memory, embedder, channel, conv, db = await build_retrieval_env(gate_open())
        await seed_memory(db, channel.id,
                          "kestrel moved the rain gauge to the north fence")
        await ask(memory, channel, conv, "where is the rain gauge?")
        await ask(memory, channel, conv, "where is the rain gauge?")
        assert len(context_messages(conv)) == 1
        await db.close()

    async def test_access_stats_increment_only_for_admitted(self):
        # A one-token budget admits nothing — stats must not move. The gate
        # is opened (#409) so the record reaches the funnel and is dropped
        # for budget, not as weak before it.
        config = gate_open({**EMBED_CONFIG, "funnel": {"budgets": {"memory": 1}}})
        memory, embedder, channel, conv, db = await build_retrieval_env(config)
        rowid = await seed_memory(
            db, channel.id, "kestrel moved the rain gauge to the north fence",
        )
        await ask(memory, channel, conv, "where is the rain gauge?")
        async with db.execute(
            "SELECT retrieval_count, last_retrieved_at FROM memory WHERE id = ?",
            (rowid,),
        ) as cursor:
            count, last = await cursor.fetchone()
        assert count == 0 and last is None
        await db.close()

    async def test_access_stats_increment_for_admitted(self):
        memory, embedder, channel, conv, db = await build_retrieval_env(gate_open())
        rowid = await seed_memory(
            db, channel.id, "kestrel moved the rain gauge to the north fence",
        )
        await ask(memory, channel, conv, "where is the rain gauge?")
        async with db.execute(
            "SELECT retrieval_count, last_retrieved_at FROM memory WHERE id = ?",
            (rowid,),
        ) as cursor:
            count, last = await cursor.fetchone()
        assert count == 1
        assert isinstance(last, float)
        await db.close()

    async def test_budget_dropped_record_is_not_credited(self):
        """Bug I-1 regression: only B is admitted and A is budget-dropped, so
        only B's access stats move. Records are credited from the exact keys
        the store reports as admitted, never by substring search of the
        framed window content."""
        from corvidae.context import count_tokens

        # Both memories band strong (band_on: similarity with thresholds at
        # 0.0, so scoring differences don't affect the label), so both lines
        # are bare (#409). Since #632 each line carries its record id, so A's
        # line is no longer a prefix of B's; the guard that remains is that a
        # budget-dropped record is never credited as admitted.
        config = {
            **EMBED_CONFIG,
            "memory": {"retrieval": {
                "band_on": "similarity",
                "bands": {"strong": 0.0, "moderate": 0.0},
            }},
        }
        memory, embedder, channel, conv, db = await build_retrieval_env(config)

        rowid_a = await seed_memory(db, channel.id, "wifi router")
        rowid_b = await seed_memory(db, channel.id, "wifi router fixed the issue")

        # Budget: admits B's line exactly; budget-drops A after it.
        line_b_formatted = f"(now, memory {rowid_b}) wifi router fixed the issue"
        await memory.pm.get_plugin("funnel").on_config_watcher_reloaded(
            {"funnel": {"budgets": {"memory": count_tokens(line_b_formatted)}}}
        )

        # Query that scores B (5 shared tokens) higher than A (2 shared tokens).
        await ask(memory, channel, conv, "wifi router fixed the issue")

        async with db.execute(
            "SELECT id, retrieval_count FROM memory ORDER BY id"
        ) as cursor:
            rows = {row[0]: row[1] for row in await cursor.fetchall()}

        assert rows[rowid_b] == 1, "B was admitted; its retrieval_count must be 1"
        # A was offered to the funnel and budget-dropped; it must not be
        # credited.
        assert rows[rowid_a] == 0, (
            f"A was budget-dropped (not admitted); retrieval_count must be 0, "
            f"got {rows[rowid_a]}"
        )
        await db.close()


class TestDegradation:
    async def test_encoder_down_degrades_to_fts(self):
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await seed_memory(db, channel.id,
                          "kestrel's weather station uses an ESP32 board")
        embedder.fail = True
        await ask(memory, channel, conv, "what board does the weather station use?")

        contexts = context_messages(conv)
        assert len(contexts) == 1
        assert "ESP32" in contexts[0]["content"]
        async with db.execute(
            "SELECT degraded_to_fts FROM retrieval_log ORDER BY id DESC LIMIT 1"
        ) as cursor:
            assert (await cursor.fetchone())[0] == 1
        await db.close()


class TestBandingPath:
    """#931: the retrieval_log row says which banding path ran.

    The relative gate's fallback warns once per process and is then silent, so
    a z-banded retrieval and a raw-similarity one used to look identical.
    """

    async def _banding_path(self, db) -> str:
        async with db.execute(
            "SELECT banding_path FROM retrieval_log ORDER BY id DESC LIMIT 1"
        ) as cursor:
            return (await cursor.fetchone())[0]

    async def test_relative_over_enough_records_records_the_z_path(self):
        needs_vec()
        memory, embedder, channel, conv, db = await build_retrieval_env(gate_open())
        try:
            # RELATIVE_MIN_RECORDS embedded records, so the spread is measured.
            for i in range(51):
                await seed_memory(
                    db, channel.id, f"note {i} about the north fence rain gauge",
                )
            memory._band_on = "relative"
            await ask(memory, channel, conv, "where is the rain gauge?")
            assert await self._banding_path(db) == "relative"
        finally:
            await db.close()

    async def test_relative_on_a_small_memory_records_the_fallback_and_why(self):
        needs_vec()
        memory, embedder, channel, conv, db = await build_retrieval_env(gate_open())
        try:
            await seed_memory(db, channel.id, "the rain gauge is on the north fence")
            memory._band_on = "relative"
            await ask(memory, channel, conv, "where is the rain gauge?")
            # Too few embedded records to trust the spread: raw similarity ran.
            assert await self._banding_path(db) == "relative_fallback:few_records"
        finally:
            await db.close()

    async def test_a_degraded_retrieval_records_the_fts_path(self):
        memory, embedder, channel, conv, db = await build_retrieval_env(gate_open())
        try:
            await seed_memory(db, channel.id, "the rain gauge is on the north fence")
            embedder.fail = True
            await ask(memory, channel, conv, "where is the rain gauge?")
            assert await self._banding_path(db) == "fts5"
        finally:
            await db.close()

    @pytest.mark.parametrize(
        "degraded, band_on, reason, expected",
        [
            (True, "relative", None, "fts5"),
            (True, "score", None, "fts5"),
            (False, "relative", None, "relative"),
            (False, "relative", "few_records", "relative_fallback:few_records"),
            (False, "relative", "no_spread", "relative_fallback:no_spread"),
            (False, "relative", "scan_failed", "relative_fallback:scan_failed"),
            (False, "similarity", None, "similarity"),
            (False, "score", None, "score"),
        ],
    )
    def test_every_path_has_a_name(self, degraded, band_on, reason, expected):
        """The three fallback reasons and the three configured modes, because
        a degraded retrieval bands on nothing and the split has to be total."""
        from corvidae_cognition.memory import _banding_path

        assert _banding_path(degraded, band_on, reason) == expected


class TestRetrievalLog:
    async def test_retrieval_log_row_per_retrieval(self):
        memory, embedder, channel, conv, db = await build_retrieval_env(gate_open())
        await seed_memory(db, channel.id,
                          "kestrel moved the rain gauge to the north fence")
        await ask(memory, channel, conv, "where is the rain gauge?")

        async with db.execute(
            "SELECT channel_id, top_score, hit_count, admitted_count, "
            "degraded_to_fts FROM retrieval_log"
        ) as cursor:
            rows = await cursor.fetchall()
        assert len(rows) == 1
        channel_id, top_score, hit_count, admitted_count, degraded = rows[0]
        assert channel_id == channel.id
        assert hit_count == 1
        assert admitted_count == 1
        assert degraded == 0
        assert top_score is not None and top_score > 0
        await db.close()

    async def test_empty_retrieval_still_logged(self):
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await ask(memory, channel, conv, "anything at all?")
        async with db.execute(
            "SELECT hit_count, admitted_count FROM retrieval_log"
        ) as cursor:
            rows = await cursor.fetchall()
        assert rows == [(0, 0)]
        await db.close()


# --- RED: design item 6 (retrieval call site) ---


class _KindTrackingRetrievalStub(StubEmbedClient):
    """StubEmbedClient variant that records the kind argument passed to embed()."""

    def __init__(self):
        super().__init__()
        self.embed_kind_calls: list[str | None] = []

    async def embed(self, texts, kind=None):
        self.embed_kind_calls.append(kind)
        if self.fail:
            raise RuntimeError("encoder down")
        return [bow_embed(t) for t in texts]


class TestEmbedCallSiteKinds:
    async def test_retrieval_embeds_with_query_kind(self):
        """item 6: the retrieval read path calls embed() with kind='query'."""
        memory, _original_embedder, channel, conv, db = await build_retrieval_env()
        if not memory._vec_available:
            pytest.skip("sqlite-vec unavailable; retrieval embed path not exercised")

        tracker = _KindTrackingRetrievalStub()
        llm = memory.pm.get_plugin("llm")
        llm._clients["embedding"] = tracker

        await seed_memory(db, channel.id, "kestrel's ESP32 weather station")
        await ask(memory, channel, conv, "what board does the weather station use?")

        assert tracker.embed_kind_calls, "embed() was never called during retrieval"
        assert tracker.embed_kind_calls[0] == "query", (
            f"expected kind='query', got {tracker.embed_kind_calls[0]!r}"
        )
        await db.close()


class TestRecallBenchmark:
    async def test_recall_at_k_beats_floor_on_seed_fixture(self):
        """The Phase 0 harness doing real work over the real retrieval path."""
        fixture_path = (
            Path(__file__).parent.parent / "fixtures" / "memory_retrieval_basic.json"
        )
        fixture = json.loads(fixture_path.read_text())
        # Every query sees the whole corpus, whatever channel wrote it.
        memory, embedder, channel, conv, db = await build_retrieval_env()

        id_map: dict[int, str] = {}
        for record in fixture["memories"]:
            rowid = await seed_memory(db, record["channel_id"], record["summary"])
            id_map[rowid] = record["id"]

        recalls = []
        for query in fixture["queries"]:
            candidates, degraded = await memory.retrieve(query["text"], k=5)
            assert not degraded
            ranked = [id_map[c["id"]] for c in candidates]
            recalls.append(recall_at_k(ranked, query["relevant"], 5))

        mean_recall = sum(recalls) / len(recalls)
        # Floor, not aspiration: hashed bag-of-words retrieval on the seed
        # fixture measured well above this; a regression below it means the
        # scoring path broke.
        assert mean_recall >= 0.75, f"mean recall@5 {mean_recall:.2f} below floor"
        await db.close()


# --- #66: raw similarity logged alongside the decayed score ---


class TestRetrievalLogSimilarity:
    async def test_top_similarity_is_raw_similarity_of_top_ranked(self):
        """top_similarity is the undecayed similarity; top_score stays decayed."""
        memory, embedder, channel, conv, db = await build_retrieval_env()
        if not memory._vec_available:
            pytest.skip("sqlite-vec unavailable; similarity not measured")
        # Aged 30 days so the recency decay pulls score well below similarity.
        await seed_memory(db, channel.id,
                          "kestrel moved the rain gauge to the north fence",
                          created_at=time.time() - 30 * 86400)
        candidates, _ = await memory.retrieve("where is the rain gauge?")
        await ask(memory, channel, conv, "where is the rain gauge?")

        async with db.execute(
            "SELECT top_score, top_similarity FROM retrieval_log"
        ) as cursor:
            top_score, top_similarity = await cursor.fetchone()
        assert top_similarity == pytest.approx(candidates[0]["similarity"])
        assert top_score == pytest.approx(candidates[0]["score"])
        assert top_similarity > top_score
        await db.close()

    async def test_empty_retrieval_logs_null_similarity(self):
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await ask(memory, channel, conv, "anything at all?")
        async with db.execute("SELECT top_similarity FROM retrieval_log") as cursor:
            assert await cursor.fetchall() == [(None,)]
        await db.close()

    async def test_similarity_reported_on_the_trace(self):
        """on_trace_record receives retrieval_top_similarity under the key."""
        memory, embedder, channel, conv, db = await build_retrieval_env()
        recorder = TraceRecorder()
        memory.pm.register(recorder, name="trace_recorder")
        await seed_memory(db, channel.id,
                          "kestrel moved the rain gauge to the north fence")
        conv.append({"role": "user", "content": "where is the rain gauge?"})
        await memory_turn(memory, channel=channel, trace_id="ex-sim")

        async with db.execute(
            "SELECT top_similarity FROM retrieval_log"
        ) as cursor:
            (logged,) = await cursor.fetchone()
        [report] = recorder.by_source("memory")
        assert report["trace_id"] == "ex-sim"
        fields = report["record"]
        assert fields["retrieval_hit_count"] == 1
        assert fields["retrieval_top_similarity"] == logged
        assert logged is not None
        await db.close()

    async def test_legacy_retrieval_log_upgraded_on_start(self, tmp_path):
        """A retrieval_log created before #66 gains top_similarity, rows kept."""
        path = tmp_path / "sessions.db"
        async with aiosqlite.connect(path) as legacy:
            await legacy.execute(
                "CREATE TABLE retrieval_log (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts REAL NOT NULL, channel_id TEXT NOT NULL, trace_id TEXT, "
                "top_score REAL, hit_count INTEGER NOT NULL, "
                "admitted_count INTEGER NOT NULL, "
                "degraded_to_fts INTEGER NOT NULL DEFAULT 0)"
            )
            await legacy.execute(
                "INSERT INTO retrieval_log (ts, channel_id, top_score, hit_count, "
                "admitted_count) VALUES (1.0, 'irc:#old', 0.42, 2, 1)"
            )
            await legacy.commit()

        memory, embedder, channel, conv, db = await build_retrieval_env(db_path=path)
        await ask(memory, channel, conv, "anything at all?")
        async with db.execute(
            "SELECT channel_id, top_score, top_similarity FROM retrieval_log "
            "ORDER BY id"
        ) as cursor:
            rows = await cursor.fetchall()
        assert rows == [("irc:#old", 0.42, None), (channel.id, None, None)]
        await db.close()

    async def test_concurrent_upgrade_does_not_fail(self, tmp_path):
        """Two first retrievals racing the retrieval_log upgrade both succeed."""
        path = tmp_path / "sessions.db"
        async with aiosqlite.connect(path) as legacy:
            await legacy.execute(
                "CREATE TABLE retrieval_log (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts REAL NOT NULL, channel_id TEXT NOT NULL, trace_id TEXT, "
                "top_score REAL, hit_count INTEGER NOT NULL, "
                "admitted_count INTEGER NOT NULL, "
                "degraded_to_fts INTEGER NOT NULL DEFAULT 0)"
            )
            await legacy.commit()
        memory, embedder, channel, conv, db = await build_retrieval_env(db_path=path)
        # on_start already upgraded the table; put it back in the legacy
        # shape and rerun the schema pass twice at once, as two first
        # retrievals after a deferred start would.
        memory._schema_ready = False
        await memory._persistence().write(
            lambda cur: cur.execute(
                "ALTER TABLE retrieval_log DROP COLUMN top_similarity"
            ),
            owner="test",
        )
        results = await asyncio.gather(memory._ensure_schema(), memory._ensure_schema())
        assert all(r is memory._resolve_db() for r in results)
        async with db.execute("PRAGMA table_info(retrieval_log)") as cursor:
            cols = {row[1] for row in await cursor.fetchall()}
        assert "top_similarity" in cols
        await db.close()


# ---------------------------------------------------------------------------
# #398: recall draws on every message of a coalesced burst (R11)
# ---------------------------------------------------------------------------


class TestBurstRetrieval:
    """R11 (#398): the retrieval query covers every unanswered user message."""

    async def test_embedding_path_recalls_memory_matching_only_the_first_message(self):
        """R11 AC1: a three-message burst where only m1 matches a stored memory
        still retrieves it. retrieval k is 1 and a distractor memory matches
        the last message exactly, so a tail-only query retrieves the
        distractor instead."""
        config = {**EMBED_CONFIG, "memory": {"retrieval": {"k": 1}}}
        memory, embedder, channel, conv, db = await build_retrieval_env(config)
        await seed_memory(db, channel.id, "zephyr quasar nebula pulsar")
        await seed_memory(db, channel.id, "thanks")

        # Three unanswered user messages; only the first matches a memory.
        for text in ("zephyr quasar nebula pulsar", "ok", "thanks"):
            conv.append({"role": "user", "content": text})
        await memory_turn(memory, channel=channel, trace_id=None)

        # m1's text reaches the embedded query, and its memory is admitted.
        assert "zephyr" in embedder.calls[-1][0]
        recalled = " ".join(m["content"] for m in context_messages(conv))
        assert "zephyr quasar nebula pulsar" in recalled
        await db.close()

    async def test_fts_fallback_recalls_memories_matching_first_and_last_message(self):
        """R11 AC2: with no embeddings, a three-message burst whose messages each
        hold 20+ words, where m1 and m3 each match a different stored memory
        (m1's matching word past its 6th token), retrieves both."""
        memory, embedder, channel, conv, db = await build_retrieval_env()
        await seed_memory(db, channel.id, "falconry apprenticeship needs a sponsor",
                          embedded=False)
        await seed_memory(db, channel.id, "gazebo roof was rebuilt last spring",
                          embedded=False)
        embedder.fail = True

        # 22 distinct filler tokens per message, one matching word in each of
        # m1 (position 10) and m3 (position 9); m2 matches nothing.
        m1 = " ".join([f"alpha{i}" for i in range(9)] + ["falconry"]
                      + [f"alpha{i}" for i in range(9, 21)])
        m2 = " ".join(f"beta{i}" for i in range(22))
        m3 = " ".join([f"gamma{i}" for i in range(8)] + ["gazebo"]
                      + [f"gamma{i}" for i in range(8, 21)])
        for text in (m1, m2, m3):
            conv.append({"role": "user", "content": text})
        await memory_turn(memory, channel=channel, trace_id=None)

        recalled = " ".join(m["content"] for m in context_messages(conv))
        assert "falconry apprenticeship" in recalled
        assert "gazebo roof" in recalled
        await db.close()


# --- #637: sqlite-vec's KNN row limit ---


def needs_vec() -> None:
    """Skip a test that only means something on the vector path."""
    try:
        import sqlite_vec  # noqa: F401
    except ImportError:
        pytest.skip("sqlite-vec unavailable; the KNN limit needs vectors")


class TestKnnRowLimit:
    """sqlite-vec refuses a KNN query above 4096 rows; retrieval must not fall
    back to FTS5 because of that, and a KNN refusal must not be logged as an
    embedding failure."""

    async def test_retrieval_stays_on_the_vector_path_past_the_limit(self, caplog):
        needs_vec()
        memory, _, channel, _, db = await build_retrieval_env()
        # The record the query should find lives on another channel, so it is
        # not among the excluded ones; the excluded channel is where the rows
        # pile up.
        await seed_memory(db, "irc:#garden", "the rain gauge is on the north wall")
        # More in-window records than sqlite-vec will scan in one KNN call once
        # the over-fetch and k are added, which is what used to make the
        # extension refuse the query and retrieval degrade.
        over = SQLITE_VEC_KNN_MAX + 10
        await db.executemany(
            "INSERT INTO memory (channel_id, created_at, summary, importance, "
            "msg_id_start, msg_id_end, embedded) VALUES (?, ?, ?, ?, ?, ?, 0)",
            [
                (channel.id, 1_700_000_000.0, f"filler record {n}", 0.5, n, n)
                for n in range(1, over + 1)
            ],
        )
        await db.commit()

        with caplog.at_level(logging.WARNING):
            candidates, degraded = await memory.retrieve(
                "where is the rain gauge?", k=5, exclude=(channel.id, 1),
            )

        assert not degraded, "the KNN refusal must not push retrieval to FTS5"
        assert [c["summary"] for c in candidates] == [
            "the rain gauge is on the north wall"
        ]
        clamp_warnings = [r for r in caplog.records
                          if "clamped to sqlite-vec's limit" in r.getMessage()]
        assert len(clamp_warnings) == 1, "the clamp is logged, once per process"
        # The message names the limit, what was asked for, and how many rows on
        # the channel were excluded, so an operator can tell which side grew.
        message = clamp_warnings[0].getMessage()
        assert str(SQLITE_VEC_KNN_MAX) in message and "in-window on" in message

        # Second query: same clamp, no second warning.
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            await memory.retrieve("where is the rain gauge?", k=5,
                                  exclude=(channel.id, 1))
        assert not [r for r in caplog.records
                    if "clamped to sqlite-vec's limit" in r.getMessage()]
        await db.close()

    async def test_knn_failure_is_logged_as_itself_not_as_an_embedding_failure(
        self, caplog, monkeypatch,
    ):
        needs_vec()
        memory, _, channel, _, db = await build_retrieval_env()
        await seed_memory(db, channel.id, "the rain gauge is on the north wall")

        async def refuse(*args, **kwargs):
            raise RuntimeError("k value in knn query too large")

        monkeypatch.setattr(memory, "_vec_candidates", refuse)

        with caplog.at_level(logging.WARNING):
            _, degraded = await memory.retrieve("where is the rain gauge?")

        assert degraded, "a failed KNN still degrades, as before"
        messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert any("KNN query failed" in m for m in messages), messages
        assert not [m for m in messages if "embedding failed" in m], (
            "a KNN refusal must not send the operator to the embed server"
        )
        await db.close()

    async def test_a_knn_refusal_skips_the_hybrid_path(self, monkeypatch):
        """Degraded rows rank by the decayed score, not by RRF (#637 review).

        The hybrid path fills ``fts_order``. Letting it run after a refused KNN
        sends the FTS rows that replace them through fusion, which is the rule
        the degraded branch exists to keep.
        """
        needs_vec()
        memory, _, channel, _, db = await build_retrieval_env()
        await seed_memory(db, channel.id, "the rain gauge is on the north wall")
        await seed_memory(db, channel.id, "the rain gauge reads in millimetres")
        memory._candidates = "hybrid"
        memory._band_on = "relative"
        ran: list[str] = []

        async def refuse(*args, **kwargs):
            raise RuntimeError("k value in knn query too large")

        async def hybrid(*args, **kwargs):
            ran.append("hybrid")
            return args[-1], [1], set()

        async def spread(*args, **kwargs):
            ran.append("spread")
            return (0.5, 0.1)

        monkeypatch.setattr(memory, "_vec_candidates", refuse)
        monkeypatch.setattr(memory, "_hybrid_rows", hybrid)
        monkeypatch.setattr(memory, "_relative_spread", spread)

        candidates, degraded = await memory.retrieve("where is the rain gauge?")

        assert degraded
        assert candidates, "the FTS fallback still returns the rows"
        assert ran == [], "neither fusion nor the spread scan runs when degraded"
        scores = [c["score"] for c in candidates]
        assert scores == sorted(scores, reverse=True), (
            "degraded rows are ranked by the decayed score")
        await db.close()
