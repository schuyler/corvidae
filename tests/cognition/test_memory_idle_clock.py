"""Memory's idle consolidation and retention: on_idle and the kernel clock.

The tests call ``memory.on_idle()`` as the loop's tick would and drive a
FakeClock; nothing sleeps real time. Rows written through persist_message
carry ``time.time()``, so tests that gate on a row's age stamp it relative
to the fake clock with ``Env.stamp``. After each step the tests await
``memory.wait_for_background_tasks()``, because ``advance`` only waits for
clock-recorded tasks. All times are whole seconds so sums are exact.
"""

import json
import logging
import sqlite3
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import pytest
from _optional_extras import optional_extra

from corvidae.attribution import get_attribution
from corvidae.channel import Channel
from corvidae.context import MessageType
from corvidae.hooks import create_plugin_manager
from corvidae.llm_plugin import LLMPlugin
from corvidae.persistence import PersistencePlugin, init_db

with optional_extra("corvidae_cognition"):
    from corvidae_cognition import memory as memory_module
    from corvidae_cognition import retention as retention_module
    from corvidae_cognition.memory import MemoryPlugin
from fake_clock import install_kernel_clock
from helpers import (
    FakeForkAgent,
    add_kernel_registry,
    attach_store,
    fresh_session_db_path,
    stub_llm_config,
    with_chat_llm,
)

CONSOLIDATION_JSON = json.dumps({
    "summary": "I helped kestrel debug the weather station's wifi dropouts.",
    "topic_tags": ["esp32", "wifi"],
    "participants": ["kestrel"],
})

PERIOD = 60
INTERVAL = 3600
MAX_DELAY = 600

CONFIG = {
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
    "memory": {
        "idle_consolidate_after": PERIOD,
        "retention": {"interval": INTERVAL, "max_delay": MAX_DELAY},
    },
}


class StubClient:
    """Minimal LLMClient stand-in that answers chat and embed calls."""

    def __init__(self):
        self.chat_calls: list[dict] = []

    def request_model(self, extra_body=None):
        """The model a call is sent with, as LLMClient.request_model does."""
        return (extra_body or {}).get("model", "stub-model")

    async def chat(self, messages, tools=None, extra_body=None):
        self.chat_calls.append({"attribution": dict(get_attribution())})
        return {"choices": [{"message": {
            "role": "assistant", "content": CONSOLIDATION_JSON,
        }}]}

    async def embed(self, texts, kind=None):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class Env:
    """Handles to the wired plugins a test needs."""

    def __init__(self, memory, persistence, stub, clock, db, channel):
        self.memory = memory
        self.persistence = persistence
        self.stub = stub
        self.clock = clock
        self.db = db
        self.channel = channel
        self.t0 = clock.now()

    async def seed(self, channel=None) -> list[int]:
        """Persist a short dialog on the channel; returns the rowids."""
        channel = channel or self.channel
        rowids = []
        for role, text in [("user", "old talk"), ("assistant", "old reply")]:
            rowids.append(await self.persistence.persist_message(
                channel=channel,
                message={"role": role, "content": text},
                message_type=MessageType.MESSAGE,
            ))
        return rowids

    async def stamp(self, age: float, channel_id: str | None = None) -> None:
        """Make the channel's rows (all rows when None) ``age`` seconds old."""
        if channel_id is None:
            await self.db.execute(
                "UPDATE message_log SET timestamp = ?", (self.clock.now() - age,)
            )
        else:
            await self.db.execute(
                "UPDATE message_log SET timestamp = ? WHERE channel_id = ?",
                (self.clock.now() - age, channel_id),
            )
        await self.db.commit()

    async def idle(self) -> None:
        """Fire memory's on_idle as the loop's tick does, then let its tasks finish."""
        await self.memory.on_idle()
        await self.memory.wait_for_background_tasks()

    async def advance(self, seconds: float) -> None:
        """Advance the fake clock, then let memory's spawned tasks finish."""
        await self.clock.advance(seconds)
        await self.memory.wait_for_background_tasks()

    async def memories(self) -> list[tuple[str, int]]:
        """Return (channel_id, msg_id_end) for every memory row."""
        async with self.db.execute(
            "SELECT channel_id, msg_id_end FROM memory ORDER BY id"
        ) as cursor:
            return [tuple(r) for r in await cursor.fetchall()]


@pytest.fixture
def retention_runs(monkeypatch) -> list[float]:
    """Replace the retention job with a recorder of its ``now`` argument."""
    runs: list[float] = []

    async def fake_job(memory, now=None):
        runs.append(now)

    monkeypatch.setattr(retention_module, "run_retention_job", fake_job)
    return runs


@pytest.fixture
async def make_env(retention_runs):
    """Factory wiring persistence, llm stub, a fake kernel clock and memory."""
    cleanups = []

    async def make(
        config=None, *, last_run=None, pm=None, db=None,
        persistence=None, channel=None,
    ) -> Env:
        config = with_chat_llm(config or CONFIG)
        if db is None:
            # A standalone plugin manager with an in-memory session DB.
            db = await aiosqlite.connect(fresh_session_db_path(), isolation_level=None)
            await init_db(db)
            pm = create_plugin_manager()
            persistence = PersistencePlugin()
            persistence.db, persistence.writer = await attach_store(db)
            pm.register(persistence, name="persistence")
            channel = Channel(transport="irc", scope="#test")
        cleanups.append(db.close)

        llm = LLMPlugin()
        pm.register(llm, name="llm")
        await llm.on_init(pm=pm, config=config)
        stub = StubClient()
        for profile in ("main", "embedding"):
            llm._clients[profile] = stub
        stub_llm_config(llm, config.get("llm"))

        # A view-capable agent with forks off: an out-of-window range is
        # written from the rendered view on llm.main (#380, #388).
        # (A caller passing its own pm may already hold a real Agent.)
        if pm.get_plugin("agent") is None:
            pm.register(FakeForkAgent(set()), name="agent")

        # Kernel registry (consolidation resolves channels through it) and
        # the fake clock (#1180).
        add_kernel_registry(pm)
        clock = install_kernel_clock(pm)
        cleanups.append(clock.close)

        memory = MemoryPlugin()
        pm.register(memory, name="memory")
        await memory.on_init(pm=pm, config=config)
        if last_run is not None:
            # Seed retention_meta before on_start so the startup check sees it.
            await memory._ensure_schema()
            await db.execute(
                "INSERT INTO retention_meta (last_run) VALUES (?)",
                (last_run(clock),),
            )
            await db.commit()
        await memory.on_start(config=config)
        cleanups.append(memory.on_stop)
        await memory.wait_for_background_tasks()
        prior = MagicMock()
        prior.score = AsyncMock(return_value=0.7)
        memory.importance_prior = prior
        return Env(memory, persistence, stub, clock, db, channel)

    yield make
    for cleanup in reversed(cleanups):
        await cleanup()


# ---------------------------------------------------------------------------
# Consolidation on on_idle
# ---------------------------------------------------------------------------


async def test_on_idle_consolidates_tail_once_period_old(make_env):
    """A channel whose last logged message is a period old is consolidated
    on on_idle; one second younger, it is not."""
    env = await make_env()
    cid = env.channel.id
    rowids = await env.seed()

    await env.stamp(PERIOD - 1)
    await env.idle()
    assert await env.memories() == []

    await env.stamp(PERIOD)
    await env.idle()
    assert await env.memories() == [(cid, rowids[-1])]


async def test_on_idle_reaches_history_only_channels_independently(make_env):
    """Every channel in message_log is judged on its own last message: a
    channel known only from history is reached, a recent one is not."""
    env = await make_env()
    old = Channel(transport="irc", scope="#history")
    recent = Channel(transport="irc", scope="#recent")
    old_rows = await env.seed(old)
    await env.seed(recent)
    await env.stamp(PERIOD, old.id)
    await env.stamp(PERIOD - 1, recent.id)

    await env.idle()

    assert await env.memories() == [(old.id, old_rows[-1])]


async def test_idle_consolidation_attempts_at_most_once_per_period(make_env):
    """A quiet channel is tried once per period, not on every firing."""
    env = await make_env()
    cid = env.channel.id
    await env.seed()
    await env.stamp(PERIOD)
    calls = []

    async def record(channel_id):
        calls.append(channel_id)

    env.memory._on_channel_idle = record

    await env.idle()
    await env.clock.advance(PERIOD - 1)
    await env.idle()
    assert calls == [cid]

    await env.clock.advance(1)
    await env.idle()
    assert calls == [cid, cid]


async def test_quiet_channel_at_watermark_spawns_nothing(make_env):
    """A quiet channel with nothing above the watermark spawns no consolidation."""
    env = await make_env()
    cid = env.channel.id
    rowids = await env.seed()
    # Consolidate everything first so the watermark covers the whole log.
    await env.memory._consolidate_range(cid, rowids[-1], "idle")
    assert len(await env.memories()) == 1
    chat_calls = len(env.stub.chat_calls)

    spawned = []
    env.memory._consolidate_range = lambda *a: spawned.append(a)
    await env.stamp(PERIOD)
    await env.idle()

    assert spawned == []
    assert len(env.stub.chat_calls) == chat_calls
    assert len(await env.memories()) == 1


async def test_repeat_does_not_double_spawn_inflight_consolidation(make_env):
    """A later firing while a consolidation runs spawns no second one."""
    import asyncio

    env = await make_env()
    await env.seed()
    gate = asyncio.Event()
    real = env.memory._consolidate_range
    spawned = []

    def gated(*args, **kwargs):
        # Count at spawn time; the coroutine blocks until the gate opens.
        spawned.append(args)

        async def run():
            await gate.wait()
            await real(*args, **kwargs)

        return run()

    env.memory._consolidate_range = gated
    await env.stamp(PERIOD)
    await env.memory.on_idle()
    assert len(spawned) == 1

    # Two more periods pass while the first consolidation is still blocked.
    await env.clock.advance(PERIOD * 2)
    await env.memory.on_idle()
    assert len(spawned) == 1

    gate.set()
    await env.memory.wait_for_background_tasks()


# ---------------------------------------------------------------------------
# Retention on the clock (R4, R9a)
# ---------------------------------------------------------------------------


async def test_retention_runs_each_interval_without_traffic_or_scheduler(
    make_env, retention_runs,
):
    """R4: retention runs every interval with no traffic and no scheduler
    loaded, at the on_idle firing when it falls due."""
    env = await make_env()
    assert env.memory.pm.get_plugin("scheduler") is None
    # The startup check already ran the job once.
    # Memory ran the check once; when it ran is not pinned.
    assert len(retention_runs) == 1

    for k in range(1, 4):
        await env.advance(INTERVAL)
        await env.idle()
        assert retention_runs == [env.t0 + j * INTERVAL for j in range(k + 1)]


async def test_retention_restart_within_interval_waits_for_due(make_env, retention_runs):
    """R4: a recent persisted last_run skips startup and the run waits for last_run + interval."""
    env = await make_env(last_run=lambda clock: clock.now() - 1000)
    assert retention_runs == []

    await env.advance(INTERVAL - 1000 - 1)
    await env.idle()
    assert retention_runs == []

    await env.advance(1)
    await env.idle()
    assert retention_runs == [env.t0 + INTERVAL - 1000]


async def test_retention_prefers_quiet_log(make_env, retention_runs):
    """A due retention runs at the first on_idle once the newest logged
    message is RETENTION_QUIET_SECONDS old, not before."""
    env = await make_env()
    retention_runs.clear()
    await env.advance(INTERVAL)
    assert retention_runs == []

    await env.seed()
    await env.stamp(59)
    await env.idle()
    assert retention_runs == []

    await env.stamp(60)
    await env.idle()
    assert retention_runs == [env.t0 + INTERVAL]


async def test_retention_runs_by_max_delay_under_constant_traffic(
    make_env, retention_runs,
):
    """A message logged every 5 s never quiets the log, yet retention runs
    by due + max_delay."""
    env = await make_env()
    retention_runs.clear()
    due = env.t0 + INTERVAL
    await env.seed()

    for _ in range((INTERVAL + MAX_DELAY) // 5 + 4):
        await env.stamp(0)
        await env.idle()
        await env.advance(5)
        if retention_runs:
            break

    assert len(retention_runs) == 1
    assert due + MAX_DELAY <= retention_runs[0] <= due + MAX_DELAY + 5


async def test_idle_upkeep_enqueues_no_turn(make_env, retention_runs):
    """Consolidation and retention fire without queueing work or notifying.

    A fork is allowed, so this does not assert the LLM was never called.
    """
    from helpers import build_plugin_and_channel

    agent, channel, db = await build_plugin_and_channel()
    pm = agent.pm
    persistence = pm.get_plugin("persistence")
    pm.ahook_raise.on_notify = AsyncMock()
    env = await make_env(pm=pm, db=db, persistence=persistence, channel=channel)

    try:
        await env.seed()
        await env.stamp(PERIOD)
        await env.advance(INTERVAL)
        await env.idle()

        # Both upkeep paths ran: one consolidation, and the startup plus due retention.
        assert len(await env.memories()) == 1
        assert len(retention_runs) == 2
        # Neither started a turn: nothing queued, nothing notified.
        assert all(q.is_empty for q in agent.queues.values())
        assert pm.get_plugin("task").task_queue.is_idle
        pm.ahook_raise.on_notify.assert_not_called()
    finally:
        await pm.get_plugin("task").on_stop()


async def test_retention_write_failure_retries_at_bounded_rate(
    make_env, retention_runs, caplog,
):
    """R9a: a failing last_run write retries no faster than RETENTION_DB_RETRY_SECONDS.

    Guards the ``now + RETENTION_DB_RETRY_SECONDS`` floor: without it a
    ``last_run`` that never advances arms in the past and loops at zero delay.
    The log is empty, so every on_idle finds it quiet and runs a pending
    retention at once; the test fires on_idle at every step.
    """
    attempts = []

    db = await aiosqlite.connect(fresh_session_db_path(), isolation_level=None)
    await init_db(db)
    pm = create_plugin_manager()
    persistence = PersistencePlugin()
    persistence.db, persistence.writer = await attach_store(db)
    pm.register(persistence, name="persistence")
    caplog.set_level(logging.WARNING)

    # Every write unit fails as a disk error would, except the schema units
    # (they alone pass a deadline): in the counted window the only writer is
    # the retention last_run stamp.
    real_write = persistence.write

    async def failing_write(fn, **kwargs):
        if "deadline_s" in kwargs:
            return await real_write(fn, **kwargs)
        attempts.append(kwargs.get("owner"))
        raise sqlite3.OperationalError("disk I/O error")

    persistence.write = failing_write
    env = await make_env(
        pm=pm, db=db, persistence=persistence,
        channel=Channel(transport="irc", scope="#test"),
    )

    await env.advance(60)
    await env.idle()
    # Count only attempts and warnings from a clean window.
    attempts.clear()
    caplog.clear()

    # One second at a time, so a zero-delay retry loop would show as one attempt per step.
    for _ in range(60):
        await env.advance(1)
        await env.idle()

    limit = 60 // int(memory_module.RETENTION_DB_RETRY_SECONDS) + 1
    warnings = [
        r for r in caplog.records
        if "retention startup trigger failed" in r.getMessage()
    ]
    # Without the floor this is about 60 attempts; with it, at most 13.
    assert 1 <= len(attempts) <= limit
    assert len(warnings) == len(attempts)


# ---------------------------------------------------------------------------
# Startup deferral log (#175)
# ---------------------------------------------------------------------------


async def test_retention_arm_before_db_opens_logs_one_plain_warning(
    make_env, caplog
):
    """Memory's on_start runs before persistence opens the DB: the retention
    arm defers with one plain WARNING (no traceback), then arms once open."""
    db = await aiosqlite.connect(fresh_session_db_path(), isolation_level=None)
    await init_db(db)
    pm = create_plugin_manager()
    persistence = PersistencePlugin()  # DB not open yet, as at boot
    pm.register(persistence, name="persistence")
    channel = Channel(transport="irc", scope="#test")

    with caplog.at_level(logging.DEBUG, logger="corvidae.memory"):
        env = await make_env(pm=pm, db=db, persistence=persistence, channel=channel)
        # Persistence opens the DB; the re-arm then reads retention_meta.
        persistence.db, persistence.writer = await attach_store(db)
        await env.advance(memory_module.RETENTION_DB_RETRY_SECONDS)

    # Only the re-arm warning is under test. A build without sqlite-vec also
    # logs its degradation notice here, and that is not this test's subject.
    warnings = [r for r in caplog.records
                if r.name == "corvidae.memory" and r.levelno >= logging.WARNING
                and "sqlite-vec" not in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]
    assert warnings[0].levelno == logging.WARNING
    assert warnings[0].exc_info is None
    message = warnings[0].getMessage()
    assert "retention" in message and "not open" in message, message
    assert f"{memory_module.RETENTION_DB_RETRY_SECONDS}s" in message, message
    assert env.memory._retention_timer is not None
    assert env.memory._retention_timer.name == "memory.retention"


async def test_retention_meta_read_failure_keeps_traceback(make_env, caplog):
    """A real failure (DB open, reading retention_meta fails) still logs a
    WARNING with its traceback, and re-arms."""
    env = await make_env()
    # Memory reads retention_meta on the persistence reader, not the seeding db.
    reader = env.memory._resolve_db()
    real_execute = reader.execute

    # Fail only the retention_meta read the arm performs.
    def failing_execute(sql, *args, **kwargs):
        if "FROM retention_meta" in sql:
            raise sqlite3.OperationalError("disk I/O error")
        return real_execute(sql, *args, **kwargs)

    reader.execute = failing_execute
    try:
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            await env.memory._arm_retention()
    finally:
        reader.execute = real_execute

    # The in-memory test DB has no file, so memory notes (once, at WARNING)
    # that its writes share the persistence connection; not under test here.
    warnings = [r for r in caplog.records
                if r.name == "corvidae.memory" and r.levelno >= logging.WARNING
                and "share the persistence connection" not in r.getMessage()
                and "sqlite-vec" not in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]
    assert warnings[0].levelno == logging.WARNING
    assert warnings[0].exc_info is not None
    assert env.memory._retention_timer.name == "memory.retention.rearm"


@pytest.mark.parametrize("bad", [0, -5, float("nan"), float("inf")])
async def test_idle_consolidate_after_must_be_positive(bad):
    """#248 R3: a non-positive or non-finite idle_consolidate_after fails at
    startup naming the config key and the rejected value, rather than at the
    first on_idle."""
    with pytest.raises(ValueError) as exc:
        await MemoryPlugin().on_init(
            pm=create_plugin_manager(),
            config=with_chat_llm({"memory": {"idle_consolidate_after": bad}}),
        )

    msg = str(exc.value)
    assert "memory.idle_consolidate_after" in msg
    assert repr(bad) in msg
    assert "positive finite number of seconds" in msg
    assert "agent.yaml" in msg
