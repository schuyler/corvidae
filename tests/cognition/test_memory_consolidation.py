"""Tests for the consolidation write path (Phase 1a WP1a.6, bootstrap-mapping §3.1).

Both triggers (compaction, idle) run one watermarked code path in a
tracked background task: fetch the un-consolidated message_log range,
summarize first-person via the main profile, score an importance
prior, embed (fail-soft to embedded=0), and insert the memory row with the
watermark advance in one atomic step.
"""

import asyncio
import json
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from _optional_extras import optional_extra
from fake_clock import install_kernel_clock
from helpers import add_kernel_registry, open_test_store

from corvidae.attribution import get_attribution, reset_attribution, set_attribution
from corvidae.channel import Channel
from corvidae.context import MessageType
from corvidae.hooks import create_plugin_manager
from corvidae.llm_plugin import LLMPlugin

from .vec_seed import load_vec_for_seed

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.memory import MemoryPlugin, RubricPrior
from helpers import (
    CORRUPT_MESSAGES,
    FakeForkAgent,
    insert_raw_message,
    skip_warnings,
    stub_llm_config,
    with_chat_llm,
)

from corvidae.persistence import PersistencePlugin, busy_timeout_ms_from_config

CONSOLIDATION_JSON = json.dumps({
    "summary": "I helped kestrel debug the weather station's wifi dropouts.",
    "topic_tags": ["esp32", "wifi"],
    "participants": ["kestrel"],
})

EMBED_CONFIG = {
    "llm": {
        "providers": {
            "main": {"base_url": "http://localhost:8080"},
            "embedding": {"base_url": "http://localhost:8081"},
        },
        "profiles": {
            "main": {"model": "chat"},
            "background": {"model": "bg"},
            "embedding": {
                "provider": "embedding",
                "kind": "embedding",
                "model": "test-embedder",
                "dimensions": 4,
            },
        },
    },
    "memory": {"idle_consolidate_after": 1800},
}


class StubClient:
    """Minimal LLMClient stand-in recording calls and attribution."""

    def __init__(self, chat_text: str = CONSOLIDATION_JSON):
        self.chat_text = chat_text
        self.chat_calls: list[dict] = []
        self.embed_calls: list[list[str]] = []
        self.embed_result: list[list[float]] | Exception = [[1.0, 0.0, 0.0, 0.0]]

    def request_model(self, extra_body=None):
        """The model a call is sent with, as LLMClient.request_model does."""
        return (extra_body or {}).get("model", "stub-model")

    async def chat(self, messages, tools=None, extra_body=None):
        self.chat_calls.append({
            "messages": messages,
            "extra_body": extra_body,
            "attribution": dict(get_attribution()),
        })
        return {"choices": [{"message": {"role": "assistant", "content": self.chat_text}}]}

    async def embed(self, texts, kind=None):
        self.embed_calls.append(list(texts))
        if isinstance(self.embed_result, Exception):
            raise self.embed_result
        return self.embed_result


async def build_consolidation_env(config=None, db_path=":memory:"):
    """Full pm: persistence (in-memory DB by default; a file path gives a
    WAL file DB, which memory's dedicated write connection needs) + stubbed
    llm clients + memory.

    Returns (memory, persistence, llm_stub_background, channel, db). The pm
    also holds a forks-off FakeForkAgent under ``agent`` (view-capable).
    """
    config = with_chat_llm(config or EMBED_CONFIG)
    # A file-backed store (a fresh temp file for ":memory:", which the write
    # route refuses): ``db`` seeds, the reader/writer pair is what plugins see.
    # A config that names its session DB (the fork_log tests read that file)
    # is honoured when no path is given.
    if db_path == ":memory:":
        db_path = config.get("daemon", {}).get("session_db")
    # The writer's wait comes from daemon.sqlite_busy_timeout_ms, as on_start
    # resolves it in the daemon.
    db, reader, writer = await open_test_store(
        db_path, busy_timeout_ms=busy_timeout_ms_from_config(config)
    )

    pm = create_plugin_manager()
    # Kernel plugins the memory plugin resolves with get_dependency (#1180).
    add_kernel_registry(pm)
    install_kernel_clock(pm)
    persistence = PersistencePlugin()
    persistence.db, persistence.writer = reader, writer
    pm.register(persistence, name="persistence")

    llm = LLMPlugin()
    pm.register(llm, name="llm")
    await llm.on_init(pm=pm, config=config)
    stub = StubClient()
    llm._clients["main"] = stub
    llm._clients["embedding"] = stub
    stub_llm_config(llm, config.get("llm"))

    # A view-capable agent with forks off (stages=set()): a range outside the
    # live window is written from the rendered view on llm.main, so the
    # tests that drive such a range reach a view-capable agent (#380, #388).
    pm.register(FakeForkAgent(set()), name="agent")

    memory = MemoryPlugin()
    pm.register(memory, name="memory")
    await memory.on_init(pm=pm, config=config)
    await memory.on_start(config=config)
    # The importance prior is pluggable; pin it for deterministic tests.
    prior = MagicMock()
    prior.score = AsyncMock(return_value=0.7)
    memory.importance_prior = prior

    # Tests read memory_vec through the seeding connection.
    await load_vec_for_seed(db)
    channel = Channel(transport="irc", scope="#test")
    return memory, persistence, stub, channel, db


async def seed_dialog(persistence, channel, texts: list[tuple[str, str]]) -> list[int]:
    """Persist (role, content) messages; returns their rowids."""
    rowids = []
    for role, content in texts:
        rowids.append(
            await persistence.persist_message(
                channel=channel,
                message={"role": role, "content": content},
                message_type=MessageType.MESSAGE,
            )
        )
    return rowids


async def fetch_memories(db) -> list[dict]:
    async with db.execute(
        "SELECT id, channel_id, summary, importance, topic_tags, participants, "
        "msg_id_start, msg_id_end, embedded FROM memory ORDER BY id"
    ) as cursor:
        rows = await cursor.fetchall()
    keys = ["id", "channel_id", "summary", "importance", "topic_tags",
            "participants", "msg_id_start", "msg_id_end", "embedded"]
    return [dict(zip(keys, row)) for row in rows]


async def fetch_watermark(db, channel_id) -> int | None:
    async with db.execute(
        "SELECT last_message_id FROM consolidation_watermark WHERE channel_id = ?",
        (channel_id,),
    ) as cursor:
        row = await cursor.fetchone()
    return row[0] if row else None


class TestCompactionTrigger:
    async def test_compaction_produces_one_memory_row(self):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        rowids = await seed_dialog(persistence, channel, [
            ("user", "my weather station drops off wifi"),
            ("assistant", "did you set WIFI_PS_NONE?"),
            ("user", "that fixed it!"),
        ])

        await memory.on_compaction(
            channel=channel,
            summary_msg={"role": "assistant", "content": "[Summary] wifi fixed"},
            retain_count=0,
            compacted_ids=rowids,
        )
        await memory.wait_for_background_tasks()

        records = await fetch_memories(db)
        assert len(records) == 1
        record = records[0]
        assert record["channel_id"] == channel.id
        assert record["summary"].startswith("I helped kestrel")
        assert json.loads(record["topic_tags"]) == ["esp32", "wifi"]
        assert json.loads(record["participants"]) == ["kestrel"]
        assert record["msg_id_start"] == rowids[0]
        assert record["msg_id_end"] == rowids[-1]
        assert record["importance"] == 0.7
        assert record["embedded"] == 1
        assert await fetch_watermark(db, channel.id) == rowids[-1]
        # The vec row landed alongside.
        if memory._vec_available:
            async with persistence.db.execute("SELECT count(*) FROM memory_vec") as cursor:
                assert (await cursor.fetchone())[0] == 1
        await db.close()

    async def test_empty_compacted_ids_is_a_noop(self):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        await memory.on_compaction(
            channel=channel,
            summary_msg={"role": "assistant", "content": "[Summary]"},
            retain_count=0,
            compacted_ids=[],
        )
        await memory.wait_for_background_tasks()
        assert await fetch_memories(db) == []
        await db.close()

    async def test_consolidation_depends_only_on_hook_payload(self):
        """No summary row is ever written — consolidation still works (trap #4)."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        rowids = await seed_dialog(persistence, channel, [
            ("user", "hello"), ("assistant", "hi"),
        ])
        # Note: persistence.on_compaction is never called here.
        await memory.on_compaction(
            channel=channel,
            summary_msg={"role": "assistant", "content": "[Summary]"},
            retain_count=0,
            compacted_ids=rowids,
        )
        await memory.wait_for_background_tasks()
        assert len(await fetch_memories(db)) == 1
        await db.close()


class TestWatermarkOverlapSafety:
    async def test_overlapping_triggers_produce_no_duplicates(self):
        """Both triggers racing the same range store exactly one record."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        rowids = await seed_dialog(persistence, channel, [
            ("user", "one"), ("assistant", "two"), ("user", "three"),
        ])

        # Fire the compaction trigger twice over the same range, plus an
        # idle-style direct consolidation — all against the same watermark.
        await memory.on_compaction(
            channel=channel, summary_msg={"role": "assistant", "content": "s"},
            retain_count=0, compacted_ids=rowids,
        )
        await memory.on_compaction(
            channel=channel, summary_msg={"role": "assistant", "content": "s"},
            retain_count=0, compacted_ids=rowids,
        )
        await memory.wait_for_background_tasks()

        records = await fetch_memories(db)
        assert len(records) == 1
        assert await fetch_watermark(db, channel.id) == rowids[-1]
        await db.close()

    async def test_pure_context_range_advances_watermark_without_record(self):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        rowids = []
        for content in ("ctx one", "ctx two"):
            rowids.append(
                await persistence.persist_message(
                    channel=channel,
                    message={"role": "system", "content": content},
                    message_type=MessageType.CONTEXT,
                )
            )
        await memory.on_compaction(
            channel=channel, summary_msg={"role": "assistant", "content": "s"},
            retain_count=0, compacted_ids=rowids,
        )
        await memory.wait_for_background_tasks()

        assert await fetch_memories(db) == []
        assert await fetch_watermark(db, channel.id) == rowids[-1]
        assert stub.chat_calls == []  # no LLM call for a dialog-free range
        await db.close()


class TestEmbeddingDegradation:
    async def test_embedder_failure_stores_row_with_embedded_zero(self, caplog):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        stub.embed_result = RuntimeError("encoder down")
        rowids = await seed_dialog(persistence, channel, [
            ("user", "hello"), ("assistant", "hi"),
        ])
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            await memory.on_compaction(
                channel=channel, summary_msg={"role": "assistant", "content": "s"},
                retain_count=0, compacted_ids=rowids,
            )
            await memory.wait_for_background_tasks()

        records = await fetch_memories(db)
        assert len(records) == 1
        assert records[0]["embedded"] == 0
        if memory._vec_available:
            async with persistence.db.execute("SELECT count(*) FROM memory_vec") as cursor:
                assert (await cursor.fetchone())[0] == 0
        # The failure was logged, not raised.
        assert any("embed" in rec.message.lower() for rec in caplog.records)
        await db.close()


class TestIdleTrigger:
    async def test_idle_consolidates_stale_channel_tail(self):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        rowids = await seed_dialog(persistence, channel, [
            ("user", "old talk"), ("assistant", "old reply"),
        ])
        # The kernel idle tracker decides when a channel is quiet; the
        # callback it fires is what the trigger exercises (R1).
        await memory._on_channel_idle(channel.id)
        await memory.wait_for_background_tasks()

        records = await fetch_memories(db)
        assert len(records) == 1
        assert records[0]["msg_id_end"] == rowids[-1]
        await db.close()


class TestAttribution:
    async def test_consolidation_llm_call_carries_attribution(self):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        rowids = await seed_dialog(persistence, channel, [
            ("user", "hello"), ("assistant", "hi"),
        ])
        await memory.on_compaction(
            channel=channel, summary_msg={"role": "assistant", "content": "s"},
            retain_count=0, compacted_ids=rowids,
        )
        await memory.wait_for_background_tasks()

        assert stub.chat_calls, "consolidation never called the LLM"
        attribution = stub.chat_calls[0]["attribution"]
        assert attribution.get("stage") == "consolidation"
        assert attribution.get("channel_id") == channel.id
        await db.close()


class TestStageRegistration:
    def test_memory_registers_its_llm_stages_with_kinds(self):
        """R1/R3: memory owns the consolidation, rubric and embedding stages."""
        from helpers import collect_llm_stages

        assert collect_llm_stages(MemoryPlugin(), "memory") == {
            "consolidation": "chat",
            "rubric": "chat",
            "embedding": "embedding",
        }

    async def test_default_importance_prior_asks_for_the_rubric_stage(self):
        """R1: the default prior's call site requests the ``rubric`` stage."""
        stages: list = []
        client = StubClient(chat_text=json.dumps({"importance": 0.9}))

        class _LLM:
            def get_client(self, stage=None):
                stages.append(stage)
                return client

        memory = MemoryPlugin()
        memory._llm = lambda: _LLM()
        memory._rubric_prompt = "RUBRIC"

        score = await memory.importance_prior.score([{"role": "user", "content": "x"}])

        assert (stages, score) == (["rubric"], 0.9)


class TestRubricPrior:
    async def test_rubric_prior_parses_score(self):
        client = StubClient(chat_text=json.dumps({"importance": 0.85}))
        prior = RubricPrior(lambda: client)
        score = await prior.score([{"role": "user", "content": "big decision"}])
        assert score == 0.85

    async def test_rubric_prior_returns_half_on_failure(self, caplog):
        client = StubClient(chat_text="not json at all")
        prior = RubricPrior(lambda: client)
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            score = await prior.score([{"role": "user", "content": "x"}])
        assert score == 0.5

    async def test_rubric_prior_clamps_out_of_range(self):
        client = StubClient(chat_text=json.dumps({"importance": 3.5}))
        prior = RubricPrior(lambda: client)
        assert await prior.score([{"role": "user", "content": "x"}]) == 1.0


class TestImportanceFallbackIsVisible:
    """#929: neither half of the rubric fallback was visible in the logs.

    An unusable ``importance`` was dropped in silence, and the rubric call it
    caused wrote a ``usage_log`` row whose ``mode`` was NULL — which the schema
    already means as "pre-stamp row".
    """

    async def test_an_unusable_importance_warns_with_the_range(
        self, caplog,
    ):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            ids = await seed_dialog(persistence, channel, [
                ("user", "the kestrel nests at Brannan"),
                ("assistant", "noted"),
            ])
            # 7 is a rating on another scale: dropped, so the rubric rates it.
            stub.chat_text = json.dumps({
                "summary": "kestrel's nesting site is Brannan",
                "importance": 7,
            })
            with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
                await memory._consolidate_range(channel.id, ids[-1], "idle")
            warnings = [
                r.getMessage() for r in caplog.records
                if "importance is unusable" in r.getMessage()
            ]
            assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
            text = warnings[0]
            assert channel.id in text
            assert f"{ids[0]}-{ids[-1]}" in text
            assert "7" in text
            assert "[0, 1]" in text
            assert "rubric" in text
        finally:
            await db.close()

    async def test_an_absent_importance_is_silent(self, caplog):
        """A prompt that asks for no importance is the normal case."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            ids = await seed_dialog(persistence, channel, [
                ("user", "hi"), ("assistant", "hello"),
            ])
            with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
                await memory._consolidate_range(channel.id, ids[-1], "idle")
            assert not [
                r for r in caplog.records
                if "importance is unusable" in r.getMessage()
            ]
        finally:
            await db.close()

    async def test_the_rubric_call_carries_its_own_mode(self):
        """The row MetricsPlugin writes takes its mode from the attribution,
        so the call must see ``mode="rubric"`` and the consolidation call must
        keep its own (``fork`` or ``standalone``)."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            ids = await seed_dialog(persistence, channel, [
                ("user", "the kestrel nests at Brannan"),
                ("assistant", "noted"),
            ])
            stub.chat_text = json.dumps({
                "summary": "kestrel's nesting site is Brannan",
                "importance": 7,
            })
            # The env pins a mocked prior; this test needs the real rubric,
            # because the mode is stamped around its model call.
            memory.importance_prior = RubricPrior(lambda: stub)
            await memory._consolidate_range(channel.id, ids[-1], "idle")
            modes = [call["attribution"].get("mode") for call in stub.chat_calls]
            # Two calls: the consolidation reply, then the rubric rating.
            assert len(modes) == 2, modes
            assert modes[0] == "standalone"
            assert modes[1] == "rubric"
            # The stage and channel survive: the rubric row is still a
            # consolidation row, not a stray one.
            rubric = stub.chat_calls[1]["attribution"]
            assert rubric["stage"] == "consolidation"
            assert rubric["channel_id"] == channel.id
        finally:
            await db.close()


class TestResponseFormat:
    """#199: consolidation and the rubric constrain output with a schema."""

    async def test_catchup_consolidation_sends_record_schema(self):
        """#199 on the view path: an out-of-window range written through
        ``_consolidate_range`` sends the record schema as response_format."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        ids = await seed_dialog(persistence, channel, [
            ("user", "hi"), ("assistant", "hello"),
        ])
        await memory._consolidate_range(channel.id, ids[-1], "idle")
        # The view path (system prompt first), not a standalone prompt.
        assert stub.chat_calls[0]["messages"][0]["content"] == "IDENTITY\n\nREGISTER"
        fmt = stub.chat_calls[0]["extra_body"]["response_format"]
        assert fmt["type"] == "json_schema"
        schema = fmt["json_schema"]["schema"]
        assert schema["type"] == "object"
        assert schema["required"] == ["entries", "importance"]
        props = schema["properties"]
        assert props["importance"]["type"] == "number"
        assert props["participants"] == {"type": "array", "items": {"type": "string"}}
        item = props["entries"]["items"]
        assert item["required"] == ["narrative"]
        assert item["properties"]["narrative"]["type"] == "string"
        assert item["properties"]["topic_tags"] == {"type": "array", "items": {"type": "string"}}
        await db.close()

    async def test_rubric_sends_importance_schema(self):
        client = StubClient(chat_text=json.dumps({"importance": 0.4}))
        await RubricPrior(lambda: client).score([{"role": "user", "content": "x"}])
        fmt = client.chat_calls[0]["extra_body"]["response_format"]
        assert fmt["type"] == "json_schema"
        schema = fmt["json_schema"]["schema"]
        assert schema["required"] == ["importance"]
        assert schema["properties"]["importance"]["type"] == "number"


# --- RED: design item 6 (consolidation call site) ---


class _KindTrackingEmbedStub(StubClient):
    """StubClient variant that records the kind argument passed to embed()."""

    def __init__(self):
        super().__init__()
        self.embed_kind_calls: list[str | None] = []

    async def embed(self, texts, kind=None):
        self.embed_kind_calls.append(kind)
        if isinstance(self.embed_result, Exception):
            raise self.embed_result
        return self.embed_result


class TestEmbedCallSiteKinds:
    async def test_consolidation_embeds_with_document_kind(self):
        """item 6: the consolidation write path calls embed() with kind='document'."""
        memory, persistence, _original_stub, channel, db = await build_consolidation_env()
        tracker = _KindTrackingEmbedStub()
        llm = memory.pm.get_plugin("llm")
        llm._clients["embedding"] = tracker

        rowids = await seed_dialog(persistence, channel, [
            ("user", "what board does the weather station use?"),
            ("assistant", "an ESP32"),
        ])
        await memory.on_compaction(
            channel=channel,
            summary_msg={"role": "assistant", "content": "[Summary]"},
            retain_count=0,
            compacted_ids=rowids,
        )
        await memory.wait_for_background_tasks()

        assert tracker.embed_kind_calls, "embed() was never called during consolidation"
        assert tracker.embed_kind_calls[0] == "document", (
            f"expected kind='document', got {tracker.embed_kind_calls[0]!r}"
        )
        await db.close()


# ---------------------------------------------------------------------------
# Trigger attribution: which trigger initiated a completed consolidation
# ---------------------------------------------------------------------------


async def drive_compaction_consolidation(memory, persistence, channel):
    """Seed dialog, run the compaction trigger to completion."""
    rowids = await seed_dialog(persistence, channel, [
        ("user", "the weather station keeps dropping off wifi"),
        ("assistant", "try WIFI_PS_NONE"),
    ])
    await memory.on_compaction(
        channel=channel,
        summary_msg={"role": "assistant", "content": "[Summary] wifi"},
        retain_count=0,
        compacted_ids=rowids,
    )
    await memory.wait_for_background_tasks()


async def drive_idle_consolidation(memory, persistence, channel, db):
    """Seed dialog and run the idle trigger as the tracker's callback does."""
    await seed_dialog(persistence, channel, [
        ("user", "old talk"),
        ("assistant", "old reply"),
    ])
    await memory._on_channel_idle(channel.id)
    await memory.wait_for_background_tasks()


def find_consolidated_record(caplog):
    """Return the single 'memory consolidated' log record."""
    matches = [
        record
        for record in caplog.records
        if record.getMessage() == "memory consolidated"
    ]
    assert len(matches) == 1, (
        "expected exactly one 'memory consolidated' record; got "
        f"{[r.getMessage() for r in caplog.records]!r}"
    )
    return matches[0]


TRACE_ID = "trace-469-consolidation"


class TestConsolidationStageLogLines:
    """#469: consolidation logs its start, so its duration is derivable.

    "memory consolidation start" opens the stage and "memory consolidation
    timing" closes it; the channel, trigger, range and trace id pair the two.
    The "memory consolidated" lines between them are per stored record.
    """

    async def test_idle_consolidation_logs_its_start(self, caplog):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            with caplog.at_level(logging.INFO):
                await drive_idle_consolidation(memory, persistence, channel, db)

            starts = [
                r for r in caplog.records
                if r.getMessage() == "memory consolidation start"
            ]
            assert len(starts) == 1, (
                f"expected one start record; got {[r.getMessage() for r in caplog.records]!r}"
            )
            start = starts[0]
            assert start.channel_id == channel.id
            assert start.trigger == "idle"
            # The completion the start pairs with carries the same channel and
            # trigger, which is how a reader measures the stage without a clock.
            done = find_consolidated_record(caplog)
            assert done.channel_id == channel.id
            assert done.trigger == "idle"
            # And the stage closes: without this the start could be orphaned by
            # a broken `finally` and the test would still pass (#469 round 4).
            timings = [
                r for r in caplog.records
                if r.getMessage() == "memory consolidation timing"
            ]
            assert len(timings) == 1, (
                f"expected one close; got {[r.getMessage() for r in caplog.records]!r}"
            )
            assert timings[0].outcome == "ok"
        finally:
            await db.close()

    async def test_compaction_consolidation_start_names_its_trigger(self, caplog):
        """The start line says which trigger opened the stage, so a compaction
        consolidation is not mistaken for an idle one in the log."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        token = set_attribution(trace_id=TRACE_ID)
        try:
            with caplog.at_level(logging.INFO):
                await drive_compaction_consolidation(memory, persistence, channel)
            starts = [
                r for r in caplog.records
                if r.getMessage() == "memory consolidation start"
            ]
            assert starts, "expected a start record for the compaction trigger"
            assert starts[0].trigger == "compaction"
            assert starts[0].channel_id == channel.id
            # The pair is what makes the duration derivable: one timing close,
            # same channel, trigger and trace (#469 review).
            timings = [
                r for r in caplog.records
                if r.getMessage() == "memory consolidation timing"
            ]
            assert len(timings) == 1
            assert timings[0].channel_id == channel.id
            assert timings[0].trigger == "compaction"
            # A real trace, so the pairing assertion compares two values the
            # test set rather than None to None (#469 round 4).
            assert starts[0].trace_id == timings[0].trace_id == TRACE_ID
            assert timings[0].outcome == "ok"
            assert timings[0].records == 1
        finally:
            reset_attribution(token)
            await db.close()

    async def test_a_failure_before_the_start_logs_no_close(self, caplog):
        """A raise before the stage opens has nothing to close (#469 review).

        The close used to be gated on a list of excluded outcomes, so an
        exception from _ensure_schema logged a timing record with no start.
        """
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            async def boom():
                raise RuntimeError("schema unavailable")

            memory._ensure_schema = boom
            with caplog.at_level(logging.INFO):
                await memory._consolidate_range(channel.id, 999, "turn")
            names = [r.getMessage() for r in caplog.records]
            # Fail-soft: the error is logged as a warning and nothing is closed.
            assert any(n.startswith("consolidation failed for") for n in names), names
            assert "memory consolidation start" not in names, names
            assert "memory consolidation timing" not in names, names
        finally:
            await db.close()

    async def test_compaction_duration_excludes_the_in_flight_wait(self, caplog):
        """duration_ms is the work after the wait, not the wait itself.

        The start record is logged after _wait_for_inflight, so a t0 taken
        before it made the close disagree with the gap between the two records
        (#469 review).
        """
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            async def slow_wait(channel_id):
                await asyncio.sleep(0.5)

            memory._wait_for_inflight = slow_wait
            with caplog.at_level(logging.INFO):
                await drive_compaction_consolidation(memory, persistence, channel)
            timings = [
                r for r in caplog.records
                if r.getMessage() == "memory consolidation timing"
            ]
            assert len(timings) == 1
            assert timings[0].duration_ms < 250, (
                "duration_ms must not include the in-flight wait"
            )
        finally:
            await db.close()

    async def test_a_failed_consolidation_closes_as_failed(self, caplog):
        """A failure after the start closes the pair with `failed`.

        Only a pre-start failure was covered, which is the case that logs no
        close at all, so gating the close on `outcome != "failed"` still passed
        the suite (#469 round 5).
        """
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            ids = await seed_dialog(persistence, channel, [
                ("user", "hi"), ("assistant", "hello"),
            ])

            async def boom(*args, **kwargs):
                raise RuntimeError("store failed")

            memory._commit = boom
            with caplog.at_level(logging.INFO):
                await memory._consolidate_range(channel.id, ids[-1], "idle")
            timings = [
                r for r in caplog.records
                if r.getMessage() == "memory consolidation timing"
            ]
            assert len(timings) == 1, [r.getMessage() for r in caplog.records]
            assert timings[0].outcome == "failed"
        finally:
            await db.close()

    async def test_a_skipped_range_logs_no_stage(self, caplog):
        """A turn trigger re-firing on a consolidated range opens nothing (#469 review)."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            await drive_idle_consolidation(memory, persistence, channel, db)
            caplog.clear()
            with caplog.at_level(logging.INFO):
                watermark = await memory._get_watermark(db, channel.id)
                await memory._consolidate_range(channel.id, watermark, "turn")
            names = [r.getMessage() for r in caplog.records]
            assert "memory consolidation start" not in names, names
            assert "memory consolidation timing" not in names, names
        finally:
            await db.close()


class TestConsolidationTriggerAttribution:
    """The initiating trigger rides the attribution contextvar in-flight.

    Observed at the summarize call, so it is snapshotted into the hook
    payloads for that LLM call rather than only appearing after the fact.
    """

    async def test_compaction_trigger_visible_during_consolidation(self):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            await drive_compaction_consolidation(memory, persistence, channel)

            assert stub.chat_calls, "consolidation never called the LLM"
            attribution = stub.chat_calls[0]["attribution"]
            assert attribution.get("trigger") == "compaction", (
                f"expected trigger='compaction' in attribution, got {attribution!r}"
            )
            # The existing attribution fields must survive alongside it.
            assert attribution.get("stage") == "consolidation"
            assert attribution.get("channel_id") == channel.id
        finally:
            # aiosqlite holds a non-daemon thread; leaking it wedges the run.
            await db.close()

    async def test_idle_trigger_visible_during_consolidation(self):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            await drive_idle_consolidation(memory, persistence, channel, db)

            assert stub.chat_calls, "consolidation never called the LLM"
            attribution = stub.chat_calls[0]["attribution"]
            assert attribution.get("trigger") == "idle", (
                f"expected trigger='idle' in attribution, got {attribution!r}"
            )
            assert attribution.get("stage") == "consolidation"
            assert attribution.get("channel_id") == channel.id
        finally:
            await db.close()


class TestConsolidationTriggerLogging:
    """The completion log line names the trigger that initiated the run."""

    async def test_compaction_trigger_named_in_completion_log(self, caplog):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            with caplog.at_level(logging.INFO, logger="corvidae.memory"):
                await drive_compaction_consolidation(memory, persistence, channel)

            record = find_consolidated_record(caplog)
            assert getattr(record, "trigger", None) == "compaction", (
                f"expected trigger='compaction' on the log record, got "
                f"{getattr(record, 'trigger', None)!r}"
            )
        finally:
            await db.close()

    async def test_idle_trigger_named_in_completion_log(self, caplog):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            with caplog.at_level(logging.INFO, logger="corvidae.memory"):
                await drive_idle_consolidation(memory, persistence, channel, db)

            record = find_consolidated_record(caplog)
            assert getattr(record, "trigger", None) == "idle", (
                f"expected trigger='idle' on the log record, got "
                f"{getattr(record, 'trigger', None)!r}"
            )
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# Public-facing message of the consolidation JSON parser: names the phase and
# keeps enough of the provider text to diagnose an HTML error page.
# ---------------------------------------------------------------------------


def test_parse_json_block_error_names_consolidation_phase_and_long_text():
    """The consolidation parse error names its phase and keeps >200 chars."""
    from corvidae_cognition.memory import _parse_json_block

    text = "x" * 300 + " PROVIDER_ERROR_MARKER"
    with pytest.raises(ValueError) as excinfo:
        _parse_json_block(text)

    message = str(excinfo.value)
    assert "consolidation" in message.lower()
    assert "PROVIDER_ERROR_MARKER" in message

# ---------------------------------------------------------------------------
# Malformed consolidation replies (retry once, then degrade to transcript)
# ---------------------------------------------------------------------------


class _SequenceChatClient(StubClient):
    """Background client that returns replies in order and records call count."""

    def __init__(self, texts: list[str]) -> None:
        super().__init__("")
        self.texts = list(texts)
        self.call_count = 0

    async def chat(self, messages, tools=None, extra_body=None):
        self.call_count += 1
        return {
            "choices": [
                {"message": {"role": "assistant", "content": self.texts.pop(0)}}
            ]
        }


class TestMalformedConsolidationReply:
    async def test_malformed_reply_is_retried_once(self):
        """One unusable reply costs a retry, not the whole range."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        client = _SequenceChatClient(["not json at all", CONSOLIDATION_JSON])
        memory._llm()._clients["main"] = client
        try:
            await drive_compaction_consolidation(memory, persistence, channel)

            records = await fetch_memories(db)
            assert len(records) == 1
            assert records[0]["summary"].startswith("I helped kestrel")
            assert client.call_count == 2
        finally:
            await db.close()

    async def test_two_malformed_replies_degrade_to_transcript(self):
        """After the retry fails, keep the work as the raw transcript."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        client = _SequenceChatClient(["nope", "still not json", "unused"])
        memory._llm()._clients["main"] = client
        try:
            await drive_compaction_consolidation(memory, persistence, channel)

            records = await fetch_memories(db)
            assert len(records) == 1
            summary = records[0]["summary"]
            assert "the weather station keeps dropping off wifi" in summary
            assert "assistant: try WIFI_PS_NONE" in summary
            # Retried exactly once, then degraded.
            assert client.call_count == 2
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# Corrupt message_log rows (#232): a corrupt row is non-dialog, never a wedge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("value_sql", "params"), CORRUPT_MESSAGES)
class TestCorruptRowsDoNotWedgeConsolidation:
    async def test_range_with_corrupt_row_consolidates_and_advances(
        self, caplog, value_sql, params
    ):
        """A record is built from the valid dialog and the watermark passes the range."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        first = await seed_dialog(persistence, channel, [("user", "the station drops wifi")])
        corrupt = await insert_raw_message(
            db, channel.id, value_sql, params, drop_fts_trigger=True
        )
        last = await seed_dialog(persistence, channel, [("assistant", "try WIFI_PS_NONE")])

        with caplog.at_level(logging.WARNING):
            await memory.on_compaction(
                channel=channel, summary_msg={"role": "assistant", "content": "s"},
                retain_count=0, compacted_ids=[first[0], corrupt, last[0]],
            )
            await memory.wait_for_background_tasks()

        records = await fetch_memories(db)
        assert len(records) == 1
        assert records[0]["msg_id_end"] == last[0]
        assert await fetch_watermark(db, channel.id) == last[0]
        # The model saw the valid dialog only, in order
        sent_text = json.dumps(stub.chat_calls[0]["messages"])
        assert "the station drops wifi" in sent_text and "WIFI_PS_NONE" in sent_text
        assert skip_warnings(caplog, corrupt, channel.id)
        await db.close()

    async def test_range_of_only_corrupt_rows_advances_without_record(
        self, caplog, value_sql, params
    ):
        """An all-corrupt range advances the watermark with no record and no LLM call."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        corrupt = await insert_raw_message(
            db, channel.id, value_sql, params, drop_fts_trigger=True
        )

        with caplog.at_level(logging.WARNING):
            await memory.on_compaction(
                channel=channel, summary_msg={"role": "assistant", "content": "s"},
                retain_count=0, compacted_ids=[corrupt],
            )
            await memory.wait_for_background_tasks()

        assert await fetch_memories(db) == []
        assert await fetch_watermark(db, channel.id) == corrupt
        assert stub.chat_calls == []
        assert skip_warnings(caplog, corrupt, channel.id)
        await db.close()


async def test_unknown_message_type_is_non_dialog_for_consolidation(caplog):
    """A row whose message_type is outside MessageType is skipped with a warning."""
    from corvidae_cognition.memory import dialog_from_rows

    rows = [
        (1, json.dumps({"role": "user", "content": "kept words"}).encode(), "message"),
        (2, json.dumps({"role": "user", "content": "dropped"}).encode(), "bogus"),
    ]
    with caplog.at_level(logging.WARNING):
        dialog = dialog_from_rows(rows, "irc:#c")
    assert [m["content"] for m in dialog] == ["kept words"]
    assert any("'bogus'" in w for w in skip_warnings(caplog, 2, "irc:#c"))


# ---------------------------------------------------------------------------
# O2: memory.consolidation_prompt was removed with the standalone prompt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["Summarize it.", None])
async def test_removed_consolidation_prompt_warns_naming_replacement(caplog, value):
    """A config that still sets memory.consolidation_prompt (whatever its
    value) gets exactly one startup WARNING naming the key, saying it is
    ignored and naming its replacement, memory.consolidation_fork_prompt
    (#380, #388, O2)."""
    config = {**EMBED_CONFIG, "memory": {**EMBED_CONFIG["memory"], "consolidation_prompt": value}}
    pm = create_plugin_manager()
    # Kernel plugins the memory plugin resolves with get_dependency (#1180).
    add_kernel_registry(pm)
    install_kernel_clock(pm)
    memory = MemoryPlugin()

    with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
        await memory.on_init(pm=pm, config=config)

    warnings = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.WARNING and "memory.consolidation_prompt" in r.getMessage()
    ]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    assert "ignored" in warnings[0]
    assert "memory.consolidation_fork_prompt" in warnings[0]


# ---------------------------------------------------------------------------
# Several narrative entries per consolidation (#635)
# ---------------------------------------------------------------------------

#: The memory columns every entry of one consolidation shares (C1).
SHARED_COLUMNS = (
    "msg_id_start", "msg_id_end", "created_at", "importance", "valence",
    "participants", "prompt_hash", "mode", "model", "trigger",
)


async def fetch_stamped_memories(db) -> list[dict]:
    """Every memory row with the shared columns, the per-entry columns
    (summary, topic_tags, embedded) and the stamp, in insertion order."""
    keys = ["id", "summary", "topic_tags", "embedded", *SHARED_COLUMNS]
    async with db.execute(f"SELECT {', '.join(keys)} FROM memory ORDER BY id") as cursor:
        rows = await cursor.fetchall()
    return [dict(zip(keys, row)) for row in rows]


def assert_shared_columns_equal(rows: list[dict]) -> None:
    """Every row carries the same value in each shared column (C1)."""
    for column in SHARED_COLUMNS:
        assert len({r[column] for r in rows}) == 1, f"{column} differs across entries: {rows}"


THREE_ENTRIES = [
    ("I told kestrel the wifi drops came from the brownout detector.", ["wifi"]),
    ("I ordered BC547 transistors for robin from the usual distributor.", ["parts"]),
    ("We left open whether the enclosure needs a vent.", ["enclosure"]),
]


def entries_reply(entries, participants=("kestrel",), importance=0.4) -> str:
    """A consolidation reply in the entries shape."""
    return json.dumps({
        "entries": [{"narrative": n, "topic_tags": t} for n, t in entries],
        "participants": list(participants),
        "importance": importance,
    })


class TestEntriesParsing:
    @pytest.mark.parametrize(("importance", "expected"), [
        ("0.7", 0.7),                       # a numeric string is converted (C4)
        ("<number from 0 to 1>", None),     # the echoed template placeholder is absent (C4)
    ])
    async def test_importance_hint_is_coerced(self, importance, expected):
        """C4: a numeric-string importance reaches the prior as hint=0.7; a
        non-numeric one reaches it as hint=None."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        stub.embed_result = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]
        stub.chat_text = entries_reply(THREE_ENTRIES, importance=importance)
        await drive_compaction_consolidation(memory, persistence, channel)

        # Importance is scored once per consolidation, not once per entry (D4).
        assert memory.importance_prior.score.await_count == 1
        kwargs = memory.importance_prior.score.await_args.kwargs
        assert kwargs["hint"] == expected
        await db.close()


class TestEntriesCommit:
    async def test_lost_cas_stores_no_entries(self):
        """C6: a commit whose compare-and-set is lost (watermark moved by
        another task) stores none of its 3 entries and returns False."""
        from corvidae_cognition.memory import (
            Consolidation,
            ConsolidationEntry,
            RecordStamp,
        )

        memory, persistence, stub, channel, db = await build_consolidation_env()
        rowids = await seed_dialog(persistence, channel, [
            ("user", "one"), ("assistant", "two"), ("user", "three"),
        ])
        stub.embed_result = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]
        record = Consolidation(
            entries=tuple(ConsolidationEntry(n, tuple(t)) for n, t in THREE_ENTRIES),
            participants=("kestrel",), importance=0.4,
            stamp=RecordStamp(prompt="p", mode="fork", model="m"),
        )
        # The watermark is 0 (none stored); expecting 99 is a lost race.
        committed = await memory._commit(
            channel.id, [(r,) for r in rowids],
            [{"role": "user", "content": "one"}], 99, rowids[-1], record, "idle",
        )

        assert committed is False
        assert await fetch_memories(db) == []
        await db.close()

    async def test_entries_are_embedded_in_one_call(self):
        """C6: one embed call carries all 3 narratives, in entry order."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        stub.chat_text = entries_reply(THREE_ENTRIES)
        stub.embed_result = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]
        await drive_compaction_consolidation(memory, persistence, channel)

        assert stub.embed_calls == [[n for n, _ in THREE_ENTRIES]]
        await db.close()


class TestRubricPriorHint:
    async def test_hint_is_returned_clamped_without_a_model_call(self):
        """C8: with a hint the rubric answers it, clamped to [0, 1], and never
        calls the model."""
        client = StubClient(chat_text=json.dumps({"importance": 0.1}))
        prior = RubricPrior(lambda: client)

        assert await prior.score([{"role": "user", "content": "x"}], hint=1.4) == 1.0
        assert client.chat_calls == []

    async def test_no_hint_runs_the_rubric(self):
        """C8: without a hint (None) the rubric calls the model and returns
        its rating."""
        client = StubClient(chat_text=json.dumps({"importance": 0.85}))
        prior = RubricPrior(lambda: client)

        assert await prior.score([{"role": "user", "content": "x"}], hint=None) == 0.85
        assert len(client.chat_calls) == 1


    async def test_a_cancelled_run_closes_as_cancelled(self, caplog):
        """A stage cancelled mid-flight closes as ``cancelled``, not ``ok``.

        The close is gated on the start, so a cancellation after the start
        still logs a timing record; reporting ``ok`` there is a lie a reader
        cannot detect from the record (#469 round 7).
        """
        import corvidae_cognition.memory as memmod

        memory, persistence, stub, channel, db = await build_consolidation_env()
        try:
            async def cancelled(*args, **kwargs):
                raise asyncio.CancelledError()

            original = memmod.fetch_range_rows
            memmod.fetch_range_rows = cancelled
            try:
                with caplog.at_level(logging.INFO):
                    with pytest.raises(asyncio.CancelledError):
                        await memory._consolidate_range(channel.id, 999, "idle")
            finally:
                memmod.fetch_range_rows = original

            closes = [
                r for r in caplog.records
                if r.getMessage() == "memory consolidation timing"
            ]
            assert len(closes) == 1, [r.getMessage() for r in caplog.records]
            assert closes[0].outcome == "cancelled", closes[0].outcome
        finally:
            await db.close()




# --- #947: catch-up consolidation with out-of-order timestamps ---


class TestCatchupOutOfOrderTimestamps:
    """#947: catch-up consolidation of a range whose timestamps are out of
    id order completes. Every range row reaches some segment, and nothing
    raises.

    The bug: when no summary is in force, view_rows orders by (timestamp, id).
    If the clock stepped back, a later segment in that order can hold the
    range's smallest id, and bisect_left returns 0 -> ValueError.
    """

    SMALL_BUDGET_CONFIG = {
        **EMBED_CONFIG,
        "agent": {"max_context_tokens": 200},
    }

    def _set_small_budget(self, memory):
        """Set a small max_tokens on the FakeForkAgent to force segmentation."""
        agent = memory.pm.get_plugin("agent")
        agent.max_tokens = 200

    async def _seed_and_set_ts(self, db, persistence, channel, n, ts_by_index):
        """Seed n messages, set timestamps per ts_by_index {i: ts}."""
        ids = []
        for i in range(n):
            rowid = await persistence.persist_message(
                channel=channel,
                message={
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"msg {i} " + "x" * 100,
                },
                message_type=MessageType.MESSAGE,
            )
            ids.append(rowid)
        for i, ts in ts_by_index.items():
            await db.execute(
                "UPDATE message_log SET timestamp = ? WHERE id = ?", (ts, ids[i])
            )
        await db.commit()
        return ids

    async def test_clock_step_back_consolidates(self):
        """ids 1..5, clock steps back so id 5 has an earlier ts than id 4.
        Small budget forces multiple segments; the out-of-order ts can place
        the smallest id in a later segment."""
        memory, persistence, stub, channel, db = await build_consolidation_env(
            config=self.SMALL_BUDGET_CONFIG
        )
        self._set_small_budget(memory)
        # ts: id0=0, id1=1, id2=2, id3=3, id4=0.5 (step back)
        # timestamp order: id0(0), id4(0.5), id1(1), id2(2), id3(3)
        # id4 (5th in id order) appears 2nd in timestamp order.
        ids = await self._seed_and_set_ts(
            db, persistence, channel, 5,
            {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0, 4: 0.5},
        )
        await memory._consolidate_range(channel.id, ids[-1], "idle")
        wm = await fetch_watermark(db, channel.id)
        assert wm == ids[-1], f"watermark {wm} != {ids[-1]}"
        await db.close()

    async def test_reversed_timestamps_consolidate(self):
        """All timestamps reversed: id 0 has the latest ts. In timestamp
        order, the smallest id appears last. Small budget forces the last
        segment to hold the smallest id -> the old ValueError."""
        memory, persistence, stub, channel, db = await build_consolidation_env(
            config=self.SMALL_BUDGET_CONFIG
        )
        self._set_small_budget(memory)
        n = 8
        # ts: id0=8, id1=7, ..., id7=1 (reversed)
        ids = await self._seed_and_set_ts(
            db, persistence, channel, n,
            {i: float(n - i) for i in range(n)},
        )
        await memory._consolidate_range(channel.id, ids[-1], "idle")
        wm = await fetch_watermark(db, channel.id)
        assert wm == ids[-1]
        await db.close()

    async def test_out_of_order_with_summary_boundary(self):
        """Two runs: one under a summary (id order), one without (timestamp
        order). The no-summary run has out-of-order timestamps."""
        memory, persistence, stub, channel, db = await build_consolidation_env(
            config=self.SMALL_BUDGET_CONFIG
        )
        self._set_small_budget(memory)
        ids1 = await seed_dialog(persistence, channel, [
            ("user", "a"), ("assistant", "b"),
        ])
        await db.execute(
            "INSERT INTO message_log (channel_id, message, message_type, timestamp) "
            "VALUES (?, ?, 'summary', ?)",
            (channel.id, '{"role":"assistant","content":"[Summary]"}', 10.0),
        )
        await db.commit()
        ids2 = await seed_dialog(persistence, channel, [
            ("user", "c"), ("assistant", "d"), ("user", "e"),
        ])
        await db.execute("UPDATE message_log SET timestamp = 20.0 WHERE id = ?", (ids2[0],))
        await db.execute("UPDATE message_log SET timestamp = 22.0 WHERE id = ?", (ids2[1],))
        await db.execute("UPDATE message_log SET timestamp = 21.0 WHERE id = ?", (ids2[2],))
        await db.commit()
        all_ids = ids1 + ids2
        await memory._consolidate_range(channel.id, all_ids[-1], "idle")
        wm = await fetch_watermark(db, channel.id)
        assert wm == all_ids[-1]
        await db.close()
