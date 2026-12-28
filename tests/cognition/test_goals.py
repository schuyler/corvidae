"""Tests for the goals plugin (#133): G1 tools and seed, G2 window entry, G3 retirement record.

Red phase: every test fails at collection with
    ModuleNotFoundError: No module named 'corvidae_cognition.goals'
because corvidae_cognition/goals.py does not exist yet.
"""

from helpers import add_kernel_fork
import asyncio
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiosqlite
import pytest
from _optional_extras import optional_extra

from corvidae.channel import Channel, ChannelRegistry
from corvidae.context import ContextWindow
from corvidae.hooks import CorvidaePlugin, create_plugin_manager, hookimpl
from corvidae.llm_plugin import LLMPlugin
from corvidae.persistence import PersistencePlugin

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.goals import GoalsPlugin, goals_command
    from corvidae_cognition.memory import MemoryPlugin
from fake_clock import install_kernel_clock

DIMS = 32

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


class StubEncoder:
    async def embed(self, texts, kind=None):
        return [bow_embed(t) for t in texts]

    async def chat(self, messages, tools=None, extra_body=None):
        raise AssertionError("goals tests must not call chat()")

    async def start(self):
        pass

    async def stop(self):
        pass


def utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def day(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


@pytest.fixture
async def env(tmp_path, monkeypatch):
    """persistence (WAL file DB) + stub llm + clock + memory + goals."""
    db_path = str(tmp_path / "sessions.db")
    config = {**CONFIG, "_base_dir": str(tmp_path)}

    pm = create_plugin_manager()
    persistence = PersistencePlugin(pm)
    pm.register(persistence, name="persistence")

    llm = LLMPlugin()
    pm.register(llm, name="llm")
    await llm.on_init(pm=pm, config=CONFIG)
    encoder = StubEncoder()
    # LLMPlugin.on_start builds one client per profile; hand it the stub.
    monkeypatch.setattr(llm, "_create_client", lambda cfg, profile="main": encoder)

    clock = install_kernel_clock(pm)


    add_kernel_fork(pm)
    memory = MemoryPlugin()
    pm.register(memory, name="memory")
    await memory.on_init(pm=pm, config=CONFIG)

    goals = GoalsPlugin(pm)
    pm.register(goals, name="goals")
    await goals.on_init(pm=pm, config=CONFIG)

    # Production order: goals' on_start runs before persistence opens the DB
    # (on_start is broadcast LIFO), so goals must create its table lazily.
    await pm.ahook.on_start(config=config)
    # ``db`` is a read-write autocommit seeding connection on the same file:
    # the plugins under test read on persistence.db (read-only) and write
    # through persistence.write, so seeds and raw checks go through this one.
    db = await aiosqlite.connect(db_path, isolation_level=None)
    assert llm._config.profiles["embedding"]["dimensions"] == DIMS

    registry: list = []
    await pm.ahook.on_register_tools(tool_registry=registry)
    tools = {t.name: t.fn for t in registry}

    channel = Channel(transport="irc", scope="#test")
    channel.conversation = ContextWindow(channel.id)

    # Registry + a real pluggy subscriber for on_goals_state_changed, so the
    # tests see exactly what a subscriber plugin would receive.
    channel_registry = ChannelRegistry()
    channel_registry.channels[channel.id] = channel
    pm.register(channel_registry, name="registry")
    state_changes: list[dict] = []

    class _StateChangeRecorder(CorvidaePlugin):
        @hookimpl
        async def on_goals_state_changed(
            self, goal_id, kind, old_status, new_status,
            origin_channel, actor_channel, conclusion,
        ):
            state_changes.append(dict(
                goal_id=goal_id, kind=kind, old_status=old_status,
                new_status=new_status, origin_channel=origin_channel,
                actor_channel=actor_channel, conclusion=conclusion,
            ))

    pm.register(_StateChangeRecorder())

    yield SimpleNamespace(
        pm=pm, db=db, db_path=db_path, clock=clock, memory=memory,
        goals=goals, tools=tools, channel=channel,
        registry=channel_registry, state_changes=state_changes,
    )

    await memory.on_stop()
    await clock.close()
    await db.close()
    await persistence.db.close()
    await persistence.writer.close()


def ctx_for(channel):
    ctx = MagicMock()
    ctx.channel = channel
    return ctx


async def turn(env, channel=None):
    """Run before_agent_turn through the plugin manager."""
    channel = channel or env.channel
    await env.pm.ahook.before_agent_turn(channel=channel, trace_id=None, annotations={})


def goals_messages(channel) -> list[str]:
    return [
        m["content"]
        for m in channel.conversation.messages
        if m.get("role") == "system"
        and m.get("content", "").startswith("[CONTEXT from goals")
    ]


async def beat_text(env) -> str:
    """The goals section of a beat, as the heartbeat would collect it."""
    # The retired-goals query joins memory, whose table this fixture creates lazily.
    await env.memory._ensure_schema()
    return await env.goals.on_heartbeat_collect_prompts(env.channel)


async def rows(env, sql: str, params=()) -> list[tuple]:
    async with env.db.execute(sql, params) as cursor:
        return await cursor.fetchall()


async def add_message(env, channel_id: str, content: str) -> int:
    cursor = await env.db.execute(
        "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
        "VALUES (?, ?, ?, ?)",
        (channel_id, json.dumps({"role": "user", "content": content}),
         env.clock.now(), "message"),
    )
    await env.db.commit()
    return cursor.lastrowid


# ---------------------------------------------------------------------------
# G1
# ---------------------------------------------------------------------------


async def test_line1_of_goal_tools_carries_the_contract_to_the_model(env):
    """#1099 + review 2026-11-20: tool_to_schema sends ONLY docstring line 1
    as the description and emits no parameter descriptions, so line 1 is the
    entire surface the model sees. Pin the status-vs-text contract and the
    position affordance there."""
    from corvidae.tool import tool_to_schema

    add = tool_to_schema(env.tools["add_goal"])["function"]["description"]
    upd = tool_to_schema(env.tools["update_goal"])["function"]["description"]
    assert "set_goal_status" in add
    assert "prepend" in add and "append" in add
    assert "set_goal_status" in upd and "open goal" in upd


async def test_g1_tools_round_trip(env):
    """add_goal -> update_goal -> retire_goal; the goals row reflects each step."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "talking about the wiki backup")
    t0 = env.clock.now()

    await env.tools["add_goal"]("Get the wiki backup job running", _ctx=ctx)
    row = (await rows(
        env, "SELECT id, text, created_at, updated_at, retired_at, memory_id FROM goals"
    ))[0]
    assert row[1] == "Get the wiki backup job running"
    assert row[2] == row[3] == t0
    assert row[4] is None and row[5] is None
    gid = row[0]

    env.clock.jump(60)
    await env.tools["update_goal"](gid, "Get the wiki backup running nightly", _ctx=ctx)
    row = (await rows(
        env, "SELECT text, created_at, updated_at, retired_at FROM goals WHERE id = ?",
        (gid,),
    ))[0]
    assert row == ("Get the wiki backup running nightly", t0, t0 + 60, None)

    env.clock.jump(60)
    await env.tools["retire_goal"](gid, "I concluded it is done, because cron runs.", _ctx=ctx)
    row = (await rows(
        env, "SELECT retired_at, updated_at, memory_id FROM goals WHERE id = ?", (gid,)
    ))[0]
    assert row[0] == row[1] == t0 + 120
    assert row[2] is not None


async def test_g1_seed_cli_reaches_the_next_beat(env):
    """`corvidae goals --db PATH seed X` in a second process; the next beat lists X."""
    from click.testing import CliRunner

    result = await asyncio.to_thread(
        CliRunner().invoke, goals_command,
        ["--db", env.db_path, "seed", "Watch the kestrel nest"],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    assert "Watch the kestrel nest" in await beat_text(env)


async def test_no_turn_admits_a_goals_entry(env):
    """#1091: goals reach the beat only; an ordinary turn, on any channel,
    leaves the window without a goals entry."""
    await env.tools["add_goal"]("Watch the kestrel nest", _ctx=ctx_for(env.channel))
    other = Channel(transport="discord", scope="general")
    other.conversation = ContextWindow(other.id)
    for channel in (env.channel, other):
        await turn(env, channel)
        assert goals_messages(channel) == []


# ---------------------------------------------------------------------------
# G2
# ---------------------------------------------------------------------------


async def test_g2_supersession_and_empty_list(env):
    """Each beat carries the current list; retiring the last goal says 'No open goals'."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "context")

    t0 = env.clock.now()
    await env.tools["add_goal"]("Write the goals plugin", _ctx=ctx)
    first = await beat_text(env)
    assert f"Open or in-progress goals as of {utc(t0)} (this list replaces any earlier goals list):" in first
    assert "#1 Write the goals plugin" in first

    env.clock.jump(60)
    await env.tools["update_goal"](1, "Write and test the goals plugin", _ctx=ctx)
    latest = await beat_text(env)
    assert f"as of {utc(t0 + 60)}" in latest
    assert "#1 Write and test the goals plugin" in latest
    assert "#1 Write the goals plugin" not in latest

    env.clock.jump(60)
    await env.tools["retire_goal"](1, "I concluded it shipped, because tests pass.", _ctx=ctx)
    last = await beat_text(env)
    assert (
        f"No open goals as of {utc(t0 + 120)} (this replaces any earlier goals list)."
        in last
    )
    assert "Open or in-progress goals as of" not in last


# ---------------------------------------------------------------------------
# G3 deterministic
# ---------------------------------------------------------------------------


async def test_g3_retirement_writes_memory_record(env):
    """retire_goal writes the summary-format memory row, importance 1.0, channel, and sets memory_id."""
    ctx = ctx_for(env.channel)
    msg_id = await add_message(env, env.channel.id, "kestrel nest evidence")
    t0 = env.clock.now()
    await env.tools["add_goal"]("Find the kestrel nest", _ctx=ctx)

    env.clock.jump(86400 * 2)
    conclusion = "I concluded the nest is on Brannan Street, because kestrels were seen carrying twigs."
    await env.tools["retire_goal"](1, conclusion, _ctx=ctx)

    (memory_id,) = (await rows(env, "SELECT memory_id FROM goals WHERE id = 1"))[0]
    assert memory_id is not None
    row = (await rows(
        env,
        "SELECT channel_id, created_at, summary, importance, msg_id_start, msg_id_end "
        "FROM memory WHERE id = ?",
        (memory_id,),
    ))[0]
    assert row[0] == env.channel.id
    assert row[1] == env.clock.now()
    assert row[2] == f'I retired my goal "Find the kestrel nest" (set {day(t0)}). {conclusion}'
    assert row[3] == 1.0
    assert row[4] == row[5] == msg_id


async def test_g3_retirement_record_is_retrievable(env):
    """Under a stub encoder, retrieve(evidence) returns the retirement record."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "kestrel nest evidence")
    await env.tools["add_goal"]("Find the kestrel nest", _ctx=ctx)
    await env.tools["retire_goal"](
        1, "I concluded the kestrel nest is on Brannan Street, because twigs.", _ctx=ctx
    )
    (memory_id,) = (await rows(env, "SELECT memory_id FROM goals WHERE id = 1"))[0]

    candidates, _degraded = await env.memory.retrieve(
        "kestrels carrying twigs to the nest on Brannan Street"
    )
    assert memory_id in [c["id"] for c in candidates]


# -- list_goals tests -------------------------------------------------------


async def test_list_goals_open(env):
    """list_goals returns open goals with ids and dates."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("Find the kestrel nest", _ctx=ctx)
    await env.tools["add_goal"]("Write the blog post", _ctx=ctx)
    result = await env.tools["list_goals"](_ctx=ctx)
    assert "#1" in result
    assert "#2" in result
    assert "Find the kestrel nest" in result
    assert "Write the blog post" in result
    assert "[open since" in result


async def test_list_goals_empty(env):
    """list_goals with no goals returns 'No open goals.'"""
    ctx = ctx_for(env.channel)
    result = await env.tools["list_goals"](_ctx=ctx)
    assert result == "No open goals."


async def test_list_goals_exclude_retired_by_default(env):
    """list_goals excludes retired goals by default."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "context")
    await env.tools["add_goal"]("Open goal", _ctx=ctx)
    await env.tools["add_goal"]("To be retired", _ctx=ctx)
    await env.tools["retire_goal"](2, "Done.", _ctx=ctx)
    result = await env.tools["list_goals"](_ctx=ctx)
    assert "#1" in result
    assert "#2" not in result
    assert "To be retired" not in result


async def test_list_goals_include_retired(env):
    """list_goals(include_retired=True) includes retired goals."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "context")
    await env.tools["add_goal"]("Open goal", _ctx=ctx)
    await env.tools["add_goal"]("To be retired", _ctx=ctx)
    await env.tools["retire_goal"](2, "Done.", _ctx=ctx)
    result = await env.tools["list_goals"](include_retired=True, _ctx=ctx)
    assert "#1" in result
    assert "#2" in result
    assert "[retired" in result


async def test_list_goals_truncates_long_text(env):
    """list_goals truncates goal text longer than 120 chars."""
    ctx = ctx_for(env.channel)
    long_text = "A" * 200
    await env.tools["add_goal"](long_text, _ctx=ctx)
    result = await env.tools["list_goals"](_ctx=ctx)
    # Truncated to 117 chars + "..."
    assert "..." in result
    # The full 200-char text should NOT appear
    assert long_text not in result


# ---------------------------------------------------------------------------
# G4: priority queue (prepend/append), in-progress, origin-channel, notify
# ---------------------------------------------------------------------------


async def test_g4_prepend_goes_to_front(env):
    """A prepended goal sorts before appended ones (lower position = front)."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("second", _ctx=ctx)
    await env.tools["add_goal"]("third", _ctx=ctx)
    await env.tools["add_goal"]("first", position="prepend", _ctx=ctx)

    data = await rows(
        env, "SELECT text, position FROM goals ORDER BY position ASC, id ASC"
    )
    assert [t for t, _ in data] == ["first", "second", "third"]


async def test_g4_append_is_default_and_ordered(env):
    """Append (the default) puts new goals at the back, in order."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("a", _ctx=ctx)
    await env.tools["add_goal"]("b", _ctx=ctx)
    data = await rows(
        env, "SELECT text, position FROM goals ORDER BY position ASC, id ASC"
    )
    assert [t for t, _ in data] == ["a", "b"]
    assert data[0][1] < data[1][1]


async def test_g4_position_validation(env):
    """An invalid position is rejected; no row is written."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("valid", _ctx=ctx)  # creates the table
    result = await env.tools["add_goal"]("x", position="sideways", _ctx=ctx)
    assert "position must be" in result
    assert (await rows(env, "SELECT COUNT(*) FROM goals"))[0][0] == 1


async def test_g4_in_progress_is_a_valid_status(env):
    """in-progress is accepted (the WIP state)."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("wip", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    result = await env.tools["set_goal_status"](gid, "in-progress", _ctx=ctx)
    assert "status set to" in result
    status = (await rows(env, "SELECT status FROM goals WHERE id = ?", (gid,)))[0][0]
    assert status == "in-progress"


async def test_g4_origin_channel_captured(env):
    """The goal records the channel that created it."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("from signal", _ctx=ctx)
    origin = (await rows(env, "SELECT origin_channel FROM goals"))[0][0]
    assert origin == env.channel.id


async def test_g4_state_change_fires_hook(env):
    """A status change fires on_goals_state_changed with the right args."""
    from unittest.mock import AsyncMock, patch
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("watch this", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    
    with patch.object(env.pm.ahook, "on_goals_state_changed", AsyncMock()) as mock_hook:
        await env.tools["set_goal_status"](gid, "in-progress", _ctx=ctx)
    
    mock_hook.assert_called_once()
    kwargs = mock_hook.call_args.kwargs
    assert kwargs["goal_id"] == gid
    assert kwargs["kind"] == "status"
    assert kwargs["old_status"] == "open"
    assert kwargs["new_status"] == "in-progress"
    assert kwargs["origin_channel"] == env.channel.id
    assert kwargs["actor_channel"] == env.channel.id
    assert kwargs["conclusion"] is None


async def test_g4_retire_fires_hook(env):
    """Retiring a goal fires on_goals_state_changed with the conclusion."""
    from unittest.mock import AsyncMock, patch
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "working on it")
    await env.tools["add_goal"]("do the thing", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    
    with patch.object(env.pm.ahook, "on_goals_state_changed", AsyncMock()) as mock_hook:
        await env.tools["retire_goal"](gid, "I concluded it is done.", _ctx=ctx)
    
    mock_hook.assert_called_once()
    kwargs = mock_hook.call_args.kwargs
    assert kwargs["goal_id"] == gid
    assert kwargs["kind"] == "retired"
    assert kwargs["old_status"] == "open"
    assert kwargs["new_status"] == "retired"
    assert kwargs["origin_channel"] == env.channel.id
    assert kwargs["actor_channel"] == env.channel.id
    assert kwargs["conclusion"] == "I concluded it is done."


async def test_g4_unregistered_origin_still_records_and_fires_hook(env):
    """A goal whose origin channel isn't registered: the state change is
    recorded and the hook still fires, naming that origin. Whether the origin
    can be reached is a subscriber's concern, not the goals plugin's."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("orphan", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    await env.db.execute(
        "UPDATE goals SET origin_channel = ? WHERE id = ?",
        ("signal:does-not-exist", gid),
    )
    await env.db.commit()
    env.state_changes.clear()
    result = await env.tools["set_goal_status"](gid, "blocked", _ctx=ctx)
    assert "status set to" in result
    assert [c["origin_channel"] for c in env.state_changes] == ["signal:does-not-exist"]
    assert (await rows(env, "SELECT status FROM goals WHERE id = ?", (gid,)))[0][0] == "blocked"


async def test_g4_open_goals_ordered_by_position(env):
    """open_goals() returns the queue front-first (position ASC)."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("low", _ctx=ctx)
    await env.tools["add_goal"]("high", position="prepend", _ctx=ctx)
    goals = await env.goals.open_goals()
    assert [g["summary"] for g in goals] == ["high", "low"]


# ---------------------------------------------------------------------------
# G5: review-loop test gaps (migration, notify edges, multi-prepend, no-op)
# ---------------------------------------------------------------------------


async def test_g5_migration_adds_columns_and_preserves_order(env):
    """A pre-migration table (no position/origin_channel) gains the columns;
    position = id (id order preserved), origin_channel is NULL."""
    # Create the table first (lazy), then rebuild it without the new columns
    # to simulate the old schema.
    await env.goals._require_db()
    await env.db.execute("ALTER TABLE goals RENAME TO goals_old")
    await env.db.execute(
        "CREATE TABLE goals (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL, retired_at REAL, "
        "memory_id INTEGER, status TEXT NOT NULL DEFAULT 'open')"
    )
    now = env.clock.now()
    for i, text in enumerate(["first", "second", "third"]):
        await env.db.execute(
            "INSERT INTO goals (id, text, created_at, updated_at, status) "
            "VALUES (?, ?, ?, ?, 'open')",
            (i + 1, text, now, now),
        )
    await env.db.commit()
    env.goals._schema_ready = False  # force the migration to run
    db = await env.goals._require_db()
    async with db.execute("PRAGMA table_info(goals)") as cur:
        cols = {row[1] for row in await cur.fetchall()}
    assert "position" in cols and "origin_channel" in cols
    data = await rows(
        env, "SELECT id, text, position, origin_channel FROM goals ORDER BY id"
    )
    assert [d[1] for d in data] == ["first", "second", "third"]
    assert [d[2] for d in data] == [1, 2, 3]  # position = id
    assert all(d[3] is None for d in data)  # origin_channel NULL
    goals = await env.goals.open_goals()
    assert [g["summary"] for g in goals] == ["first", "second", "third"]


async def test_g5_add_goal_no_ctx_has_no_origin_and_hook_reports_it(env):
    """add_goal with no channel context: origin_channel is NULL. A later state
    change still fires the hook, with origin None and the "" actor sentinel;
    a subscriber has no origin to route to and skips it."""
    await env.tools["add_goal"]("no origin", _ctx=None)
    assert (await rows(env, "SELECT origin_channel FROM goals"))[0][0] is None
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    env.state_changes.clear()
    await env.tools["set_goal_status"](gid, "blocked", _ctx=None)
    assert len(env.state_changes) == 1
    assert env.state_changes[0]["origin_channel"] is None
    assert env.state_changes[0]["actor_channel"] == ""


async def test_g5_retire_already_retired_does_not_fire_hook(env):
    """Retiring an already-retired goal errors and fires no hook."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "work")
    await env.tools["add_goal"]("do it", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    await env.tools["retire_goal"](gid, "done.", _ctx=ctx)
    env.state_changes.clear()
    result = await env.tools["retire_goal"](gid, "again.", _ctx=ctx)
    assert "already retired" in result
    assert env.state_changes == []


async def test_g5_multiple_prepends_preserve_order(env):
    """Multiple prepends: each new prepend goes to the very front."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("a", _ctx=ctx)
    await env.tools["add_goal"]("c", position="prepend", _ctx=ctx)
    await env.tools["add_goal"]("b", position="prepend", _ctx=ctx)
    data = await rows(env, "SELECT text FROM goals ORDER BY position ASC, id ASC")
    assert [d[0] for d in data] == ["b", "c", "a"]


async def test_g5_noop_status_change_does_not_fire_hook(env):
    """Setting the same status fires no hook."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("watch", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    await env.tools["set_goal_status"](gid, "blocked", _ctx=ctx)
    env.state_changes.clear()
    await env.tools["set_goal_status"](gid, "blocked", _ctx=ctx)  # no-op
    assert env.state_changes == []


class TestG6ReviewLoop:
    """Second-pass review findings: notify failure, retired status-set, orphan memory."""

    async def test_subscriber_failure_does_not_undo_retirement(self, env, caplog):
        """A subscriber that raises, dispatched through pluggy, must not undo a
        committed retirement; the failure is logged at WARNING naming the hook
        and the subscriber's plugin (the fail-soft dispatcher, #1094)."""
        import logging

        class _Raiser(CorvidaePlugin):
            @hookimpl
            async def on_goals_state_changed(
                self, goal_id, kind, old_status, new_status,
                origin_channel, actor_channel, conclusion,
            ):
                raise RuntimeError("subscriber failed")

        env.pm.register(_Raiser())
        ctx = ctx_for(env.channel)
        await add_message(env, env.channel.id, "test")
        await env.tools["add_goal"]("test goal", _ctx=ctx)
        goal_id = (await rows(env, "SELECT id FROM goals WHERE retired_at IS NULL"))[0][0]

        with caplog.at_level(logging.WARNING):
            result = await env.tools["retire_goal"](id=goal_id, conclusion="done", _ctx=ctx)

        assert "retired" in result.lower()
        assert (await rows(env, "SELECT retired_at FROM goals WHERE id = ?", (goal_id,)))[0][0] is not None
        assert any(
            r.levelno == logging.WARNING
            and "on_goals_state_changed" in r.getMessage()
            and "_Raiser" in r.getMessage()
            for r in caplog.records
        )

    async def test_set_status_on_retired_goal_returns_error(self, env):
        """Setting status on an already-retired goal must return an error."""
        ctx = ctx_for(env.channel)
        await add_message(env, env.channel.id, "test")
        await env.tools["add_goal"]("test goal", _ctx=ctx)
        rows_data = await rows(env, "SELECT id FROM goals WHERE retired_at IS NULL")
        goal_id = rows_data[0][0]
        await env.tools["retire_goal"](id=goal_id, conclusion="done", _ctx=ctx)
        result = await env.tools["set_goal_status"](id=goal_id, status="blocked", _ctx=ctx)
        assert "error" in result.lower() or "retired" in result.lower()

    async def test_re_retire_does_not_write_orphan_memory(self, env):
        """Re-retiring a goal must not write a second memory record."""
        ctx = ctx_for(env.channel)
        await add_message(env, env.channel.id, "test")
        await env.tools["add_goal"]("test goal", _ctx=ctx)
        rows_data = await rows(env, "SELECT id, memory_id FROM goals WHERE retired_at IS NULL")
        goal_id = rows_data[0][0]
        await env.tools["retire_goal"](id=goal_id, conclusion="done", _ctx=ctx)

        # Get the original memory_id
        rows_data = await rows(env, "SELECT memory_id FROM goals WHERE id = ?", (goal_id,))
        original_mem_id = rows_data[0][0]
        assert original_mem_id is not None

        # Re-retire: should error
        result = await env.tools["retire_goal"](id=goal_id, conclusion="again", _ctx=ctx)
        assert "already retired" in result.lower()

        # memory_id should be unchanged (no orphan write)
        rows_data = await rows(env, "SELECT memory_id FROM goals WHERE id = ?", (goal_id,))
        assert rows_data[0][0] == original_mem_id


async def test_set_goal_status_on_background_turn_fires_hook_with_empty_actor(env):
    """A background turn has ToolContext.channel = None; the tool must not
    raise, and the hook reports 'no channel' with the same sentinel ("")
    that a missing context uses."""
    from unittest.mock import AsyncMock, patch
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("bg work", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    bg_ctx = SimpleNamespace(channel=None)

    with patch.object(env.pm.ahook, "on_goals_state_changed", AsyncMock()) as mock_hook:
        result = await env.tools["set_goal_status"](gid, "blocked", _ctx=bg_ctx)

    assert "blocked" in result
    assert mock_hook.call_args.kwargs["actor_channel"] == ""
    assert mock_hook.call_args.kwargs["origin_channel"] == env.channel.id


async def test_seed_cli_appends_behind_existing_goals(env):
    """A CLI-seeded goal is an appended goal: it goes behind the whole queue,
    prepended goals and appended goals alike."""
    from click.testing import CliRunner

    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("appended one", _ctx=ctx)
    await env.tools["add_goal"]("appended two", _ctx=ctx)
    await env.tools["add_goal"]("prepended", position="prepend", _ctx=ctx)

    result = await asyncio.to_thread(
        CliRunner().invoke, goals_command,
        ["--db", env.db_path, "seed", "operator seeded"],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    order = [t for (t,) in await rows(env, "SELECT text FROM goals ORDER BY position ASC, id ASC")]
    assert order == ["prepended", "appended one", "appended two", "operator seeded"]


async def test_list_goals_follows_queue_order(env):
    """list_goals shows the queue in pick order, so a prepended goal looks prepended."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("back", _ctx=ctx)
    await env.tools["add_goal"]("front", position="prepend", _ctx=ctx)
    lines = (await env.tools["list_goals"](_ctx=ctx)).splitlines()
    assert "front" in lines[0] and "back" in lines[1]


async def test_goals_entry_follows_queue_order_and_marks_status(env):
    """The beat's list is in queue order, and a goal that is not plain open
    carries its status."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("back", _ctx=ctx)
    await env.tools["add_goal"]("front", position="prepend", _ctx=ctx)
    front_id = (await rows(env, "SELECT id FROM goals WHERE text = 'front'"))[0][0]
    await env.tools["set_goal_status"](front_id, "in-progress", _ctx=ctx)

    entry_lines = (await beat_text(env)).splitlines()
    goal_lines = [ln for ln in entry_lines if ln.startswith("#")]
    assert "front" in goal_lines[0] and "[in-progress]" in goal_lines[0]
    assert "back" in goal_lines[1] and "[" not in goal_lines[1]


async def test_set_goal_status_unknown_id_names_the_remedy(env):
    """An unknown id names the id and says where the valid ids are."""
    result = await env.tools["set_goal_status"](99, "blocked", _ctx=ctx_for(env.channel))
    assert "#99" in result and "list_goals" in result


async def test_set_goal_status_bad_status_lists_accepted_values(env):
    """A bad status names the rejected value and lists the accepted ones plainly."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("x", _ctx=ctx)
    result = await env.tools["set_goal_status"](1, "done", _ctx=ctx)
    assert "'done'" in result
    assert "open, in-progress, blocked, waiting" in result


async def test_concurrent_retire_writes_exactly_one_memory_record(env):
    """Two retire_goal calls racing on one goal: one wins, and the loser must
    not leave an orphan memory record behind."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "work")
    await env.tools["add_goal"]("race me", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]

    results = await asyncio.gather(
        env.tools["retire_goal"](gid, "I concluded A.", _ctx=ctx),
        env.tools["retire_goal"](gid, "I concluded B.", _ctx=ctx),
    )

    assert sorted("already retired" in r for r in results) == [False, True]
    assert (await rows(env, "SELECT COUNT(*) FROM memory"))[0][0] == 1
    assert len([c for c in env.state_changes if c["kind"] == "retired"]) == 1


async def test_concurrent_status_changes_report_a_consistent_chain(env):
    """Racing set_goal_status calls: each hook's old_status is the previous
    change's new_status, so a subscriber never sees two changes from 'open'."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("flip", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    env.state_changes.clear()

    await asyncio.gather(
        env.tools["set_goal_status"](gid, "blocked", _ctx=ctx),
        env.tools["set_goal_status"](gid, "waiting", _ctx=ctx),
        env.tools["set_goal_status"](gid, "in-progress", _ctx=ctx),
    )

    seen = [(c["old_status"], c["new_status"]) for c in env.state_changes]
    assert len(seen) == 3
    assert seen[0][0] == "open"
    for (_, prev_new), (next_old, _) in zip(seen, seen[1:]):
        assert next_old == prev_new


async def test_seed_cli_works_before_the_daemon_has_migrated_the_table(env):
    """An operator may seed before the upgraded daemon has started: the table
    has no position column yet. The seed must still work, and the daemon's
    migration then places the seeded goal behind the older ones (position = id)."""
    from click.testing import CliRunner

    # Rebuild the table as the old schema: no position, no origin_channel.
    await env.goals._require_db()
    await env.db.execute("ALTER TABLE goals RENAME TO goals_old")
    await env.db.execute(
        "CREATE TABLE goals (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL, retired_at REAL, "
        "memory_id INTEGER, status TEXT NOT NULL DEFAULT 'open')"
    )
    now = env.clock.now()
    await env.db.execute(
        "INSERT INTO goals (text, created_at, updated_at) VALUES ('older', ?, ?)",
        (now, now),
    )
    await env.db.commit()

    result = await asyncio.to_thread(
        CliRunner().invoke, goals_command,
        ["--db", env.db_path, "seed", "operator seeded"],
    )
    assert result.exit_code == 0, (result.output, result.exception)

    # The daemon starts: the migration runs and orders by id.
    env.goals._schema_ready = False
    await env.goals._require_db()
    order = [g["summary"] for g in await env.goals.open_goals()]
    assert order == ["older", "operator seeded"]


async def test_hook_fires_outside_the_goals_lock(env):
    """A subscriber that calls a goal tool from inside the hook must not
    deadlock: the hook fires after the goals lock and the memory lock are
    released (#808)."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "work")
    await env.tools["add_goal"]("first", _ctx=ctx)
    await env.tools["add_goal"]("second", _ctx=ctx)
    first_id, second_id = [r[0] for r in await rows(env, "SELECT id FROM goals ORDER BY id")]

    class _Reentrant(CorvidaePlugin):
        @hookimpl
        async def on_goals_state_changed(
            self, goal_id, kind, old_status, new_status,
            origin_channel, actor_channel, conclusion,
        ):
            # Only react to the retirement; the change we make fires the hook again.
            if kind == "retired":
                await env.tools["set_goal_status"](second_id, "blocked", _ctx=ctx)

    env.pm.register(_Reentrant())
    await asyncio.wait_for(
        env.tools["retire_goal"](first_id, "I concluded it is done.", _ctx=ctx), timeout=5
    )

    assert (await rows(env, "SELECT status FROM goals WHERE id = ?", (second_id,)))[0][0] == "blocked"


# ---------------------------------------------------------------------------
# #846 gaps 1 and 4: update/retire and add/seed races
# ---------------------------------------------------------------------------


async def _retire_with_update_mid_flight(env, new_text: str) -> tuple[str, str]:
    """Pause retire_goal inside its record write, run update_goal meanwhile,
    then release. Returns (update result, retirement record summary)."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "work")
    await env.tools["add_goal"]("old text", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]

    entered = asyncio.Event()
    release = asyncio.Event()
    real_write = env.memory.write_record

    # Hold retire inside the record write so the update lands mid-retire.
    async def paused_write(*args, **kwargs):
        entered.set()
        await release.wait()
        return await real_write(*args, **kwargs)

    env.memory.write_record = paused_write
    retire = asyncio.create_task(env.tools["retire_goal"](gid, "I concluded.", _ctx=ctx))
    await asyncio.wait_for(entered.wait(), 5)
    update = asyncio.create_task(env.tools["update_goal"](gid, new_text, _ctx=ctx))
    # Give update_goal every chance to run (or block on a lock) before release.
    for _ in range(20):
        await asyncio.sleep(0)
    release.set()
    update_result, _ = await asyncio.gather(update, retire)
    summary = (await rows(env, "SELECT summary FROM memory"))[0][0]
    return update_result, summary


async def test_g1_update_during_retire_never_quotes_stale_text(env):
    """AC (retire first): an update racing a retire either gets the 'already
    retired' error or the record quotes the updated text; never the old text
    with the update reported as successful."""
    result, summary = await _retire_with_update_mid_flight(env, "new text")
    assert "already retired" in result or "new text" in summary, (
        f"update said {result!r} but the record says {summary!r}"
    )


async def test_g1_update_committed_before_retire_is_quoted(env):
    """AC (update first): the retirement record quotes the new text."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "work")
    await env.tools["add_goal"]("old text", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    assert "updated" in await env.tools["update_goal"](gid, "new text", _ctx=ctx)
    await env.tools["retire_goal"](gid, "I concluded.", _ctx=ctx)
    summary = (await rows(env, "SELECT summary FROM memory"))[0][0]
    assert "new text" in summary and "old text" not in summary


async def test_g4_seed_between_add_goal_read_and_write_keeps_positions_distinct(env):
    """AC: a seed landing between add_goal's position read and its INSERT
    leaves distinct positions. The seed is injected right before add_goal's
    INSERT (using the seed CLI's own statement), which is after any separate
    SELECT MAX and before the write."""
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("existing", _ctx=ctx)

    seed_sql = (
        "INSERT INTO goals (text, created_at, updated_at, position) "
        "VALUES (?, ?, ?, COALESCE((SELECT MAX(position) FROM goals), 0) + 1)"
    )
    persistence = env.goals._persistence()
    real_write = persistence.write
    fired = []

    # Wrap the write route: just before add_goal's unit runs, perform the
    # seed's insert (committed on the seeding connection).
    async def racing_write(fn, **kwargs):
        if kwargs.get("owner") == "goals" and not fired:
            fired.append(True)
            await env.db.execute(seed_sql, ("seeded", 1.0, 1.0))
        return await real_write(fn, **kwargs)

    persistence.write = racing_write
    try:
        await env.tools["add_goal"]("racer", _ctx=ctx)
    finally:
        persistence.write = real_write

    data = await rows(env, "SELECT text, position FROM goals")
    assert sorted(t for t, _ in data) == ["existing", "racer", "seeded"]
    positions = [p for _, p in data]
    assert len(set(positions)) == len(positions), f"tied positions: {data}"


async def test_g3_retirement_sets_status_retired(env):
    """#1119: the row a retirement leaves behind says it is retired.

    The UPDATE that writes `retired_at` wrote no status, so every retired row kept
    whatever it had while open and the column lied. Drop `status = ?` from that
    statement and this test fails.
    """
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "kestrel nest evidence")
    await env.tools["add_goal"]("Find the kestrel nest", _ctx=ctx)
    await env.tools["set_goal_status"](1, "in-progress", _ctx=ctx)

    await env.tools["retire_goal"](
        1, "I concluded the nest is on Brannan Street, because twigs were carried.",
        _ctx=ctx,
    )

    (status,) = (await rows(env, "SELECT status FROM goals WHERE id = 1"))[0]
    assert status == "retired"
    # And the status column no longer lists it as live work.
    live = await rows(env, "SELECT id FROM goals WHERE status != 'retired'")
    assert live == []


async def test_g3_retired_status_is_not_settable(env):
    """#1119: "retired" is what retirement writes, not a status a caller picks.

    Offering it in `set_goal_status` would validate, then answer "no open goal"
    for the goal the caller just asked to retire by hand.
    """
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("Find the kestrel nest", _ctx=ctx)

    answer = await env.tools["set_goal_status"](1, "retired", _ctx=ctx)

    assert "status must be one of" in answer
    (status,) = (await rows(env, "SELECT status FROM goals WHERE id = 1"))[0]
    assert status == "open"


async def test_a_row_retired_before_the_fix_is_still_off_the_board(env):
    """#1119: the deferral rests on this — liveness is `retired_at`, not `status`.

    A row retired before the fix carries `retired_at` set and `status='open'`.
    Every guard and every list must still treat it as retired, or the repair
    command becomes load-bearing for correctness instead of cosmetic. Mutating
    `_check_open` or the beat's filter to read `status` fails this test.
    """
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "older history")
    await env.tools["add_goal"]("An old goal retired before the fix", _ctx=ctx)
    await env.db.execute(
        "UPDATE goals SET retired_at = ?, status = 'open' WHERE id = 1",
        (env.clock.now(),),
    )
    await env.db.commit()

    listing = await env.tools["list_goals"](_ctx=ctx)
    assert "An old goal retired before the fix" not in listing
    refused = await env.tools["retire_goal"](
        1, "I concluded nothing; it was already retired.", _ctx=ctx,
    )
    assert "already retired" in refused
    # And it refused before writing a conclusion record. Under the mutation
    # (_check_open reading status) this comes back refused *after* write_record
    # ran, which is the damage the deferral must not allow; the memory table only
    # exists once something has written to it.
    (tables,) = (await rows(
        env,
        "SELECT COUNT(*) FROM sqlite_master "
        "WHERE type = 'table' AND name = 'memory'",
    ))[0]
    assert tables == 0, "a refused retirement wrote a conclusion record"
    summary = await env.tools["list_goals"](include_retired=True, _ctx=ctx)
    assert "An old goal retired before the fix" in summary
    # open_goals() is the planning lens's reader; it keys on retired_at too.
    assert await env.goals.open_goals() == []
    updated = await env.tools["update_goal"](1, "new text", _ctx=ctx)
    assert "already retired" in updated
    (text,) = (await rows(env, "SELECT text FROM goals WHERE id = 1"))[0]
    assert text == "An old goal retired before the fix"


async def test_set_goal_status_on_a_just_retired_goal_leaves_no_transaction_open(
    env, monkeypatch
):
    """The retired-between-read-and-write branch closes its transaction (#1211).

    The zero-row UPDATE runs inside a write unit; the route must end it, so
    the file's write lock is free for the next writer at once.
    """
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("soon retired", _ctx=ctx)
    gid = (await rows(env, "SELECT id FROM goals"))[0][0]
    # Read the goal while it is open, then retire it underneath the tool.
    open_goal = await env.goals._get(env.db, gid)
    await env.db.execute("UPDATE goals SET retired_at = ? WHERE id = ?", ("2026-01-01", gid))
    await env.db.commit()

    async def stale_get(db, goal_id):
        return open_goal

    monkeypatch.setattr(env.goals, "_get", stale_get)
    result = await env.tools["set_goal_status"](gid, "blocked", _ctx=ctx)
    assert "was retired just now" in result
    # Another writer takes the write lock at once, without waiting.
    await env.db.execute("PRAGMA busy_timeout = 0")
    await env.db.execute("UPDATE goals SET text = 'after' WHERE id = ?", (gid,))
