"""Tests for CacheWarmPlugin — warm-on-idle prefill after compaction (#993).

The compaction fixture applies the kernel's real ``replace_with_summary``
and then fires the plugin's ``on_compaction`` handler, in the compactor's
own order. The chat double records kwargs. The harness logs a message on
the channel to start its quiet and fires ``on_idle`` after advancing a fake
clock, as the loop's tick does.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, NonCallableMagicMock

import aiosqlite
from _optional_extras import optional_extra

from corvidae.agent import Agent
from corvidae.attribution import get_attribution
from corvidae.context import ContextWindow
from corvidae.llm_plugin import LLMPlugin
from corvidae.persistence import PersistencePlugin, init_db
from corvidae.tool_collection import ToolCollectionPlugin

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.cache_warm import CacheWarmPlugin

from fake_clock import install_kernel_clock

DEFAULT_PERIOD = 300
WATCH_PERIOD = 10
PARK_TIMEOUT = 10  # generous under load; a TimeoutError is diagnosable

CHANNEL = "warm-test-channel"


class _Absent:
    """Sentinel: the knob key is not in the config at all."""


ABSENT = _Absent()


class _FakePM:
    """Minimal plugin manager: register(name=...) + get_plugin.

    get_dependency(pm, name, type) needs get_plugin only; install_kernel_clock
    needs register(plugin, name=...).
    """

    def __init__(self):
        self._plugins = {}

    def register(self, plugin, name=None):
        self._plugins[name or type(plugin).__name__] = plugin

    def get_plugin(self, name):
        return self._plugins.get(name)

    def has_plugin(self, name):
        return name in self._plugins


class _FakeChannel:
    """The kernel's Channel shape the mark holds: an id, the conversation
    (set at lazy init, None before and after teardown), and the pending
    tool-call ids the warm payload mirrors."""

    def __init__(self):
        self.id = CHANNEL
        self.conversation = None
        self.pending_tool_call_ids = set()


def _window(channel):
    """A real ContextWindow wired to the fake channel the way the kernel's
    lazy init leaves it (``channel.conversation = conv``)."""
    conv = ContextWindow(CHANNEL)
    conv.system_prompt = "You are a test agent."
    # The kernel's conversation init builds the tool view (agent.py); a
    # window without one is the degenerate state the warm now skips.
    conv.tool_view = SimpleNamespace(schemas=[], generation=0)
    conv.messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "second"},
    ]
    channel.conversation = conv
    return conv


@asynccontextmanager
async def _warm_env(
    *,
    after=WATCH_PERIOD,
    max_attempts=ABSENT,
    warm_fails=False,
    client_none=False,
    start=True,
    capture=None,
    chat_side_effect=None,
):
    """CacheWarmPlugin on a _FakePM with a FakeClock and a session DB.

    ``after``/``max_attempts`` go into the cache_warm config section; ABSENT
    leaves the key out. ``warm_fails`` makes every chat call raise;
    ``chat_side_effect`` replaces the chat behavior (the race tests block on
    an event) — the two are mutually exclusive; entering with both raises
    (the check runs at enter, not at call). ``capture`` is a list the chat
    side effect appends ``get_attribution()`` to, per call. ``client_none``
    makes llm.get_client() return None. ``start=False`` leaves the plugin
    unstarted.
    """
    if chat_side_effect is not None and warm_fails:
        raise ValueError(
            "_warm_env: chat_side_effect and warm_fails are mutually exclusive"
        )
    pm = _FakePM()
    clock = install_kernel_clock(pm)
    db = await aiosqlite.connect(":memory:")
    await init_db(db)
    persistence = PersistencePlugin(pm)
    persistence.db = db
    pm.register(persistence, name="persistence")

    async def _chat(messages, **kwargs):
        if capture is not None:
            capture.append(get_attribution())
        if chat_side_effect is not None:
            return await chat_side_effect(messages, **kwargs)
        if warm_fails:
            raise RuntimeError("warm boom")
        return None

    client = MagicMock()
    client.chat = AsyncMock(side_effect=_chat)
    llm = NonCallableMagicMock(spec=LLMPlugin)
    llm.get_client.return_value = None if client_none else client
    pm.register(llm, name="llm")
    # The tool registry the warm's staleness guard reads; generation 0
    # matches _window's view, the guard tests re-register a moved one.
    tools = NonCallableMagicMock(spec=ToolCollectionPlugin)
    tools.generation = 0
    pm.register(tools, name="tools")
    agent = NonCallableMagicMock(spec=Agent)
    agent.mid_conversation_system_role = "system"
    pm.register(agent, name="agent")

    section = {}
    if not isinstance(after, _Absent):
        section["after"] = after
    if not isinstance(max_attempts, _Absent):
        section["max_attempts"] = max_attempts
    config = {}
    if section:
        config["cache_warm"] = section

    plugin = CacheWarmPlugin()
    channel = _FakeChannel()
    await plugin.on_init(pm, config)
    if start:
        await plugin.on_start(config)

    env = {
        "plugin": plugin, "pm": pm, "clock": clock, "db": db,
        "client": client, "llm": llm, "config": config, "channel": channel,
    }
    try:
        yield env
    finally:
        # on_stop raising must not skip the clock and DB teardown.
        try:
            await plugin.on_stop()
        finally:
            await clock.close()
            await db.close()


async def _settle(env):
    """Log a message on CHANNEL now, so its quiet starts here."""
    await env["db"].execute(
        "INSERT INTO message_log (channel_id, message, timestamp) VALUES (?, ?, ?)",
        (CHANNEL, "{}", env["clock"].now()),
    )
    await env["db"].commit()


async def _tick(env, seconds):
    """Let ``seconds`` pass, then fire on_idle as the loop's tick does."""
    await env["clock"].advance(seconds)
    await env["plugin"].on_idle()
    await asyncio.gather(*env["plugin"]._warms.values(), return_exceptions=True)


async def _compact(env, conv, retain_count=1):
    """Run the compaction seams in the kernel's order: apply the
    kernel's real ``replace_with_summary`` (which tags the summary row
    itself), then fire the plugin's ``on_compaction`` — the broadcast
    the compactor fires after a successful replace."""
    plugin = env["plugin"]
    channel = env["channel"]
    summary_msg = {"role": "assistant", "content": "SUMMARY: earlier exchange."}
    conv.replace_with_summary(summary_msg, retain_count)
    await plugin.on_compaction(
        channel=channel,
        summary_msg=summary_msg,
        retain_count=retain_count,
        compacted_ids=[],
    )


async def _drive_to_quiescence(env, max_rounds=20):
    """Advance until two consecutive advances produce no new chat calls.

    The cap behavior stays pinned without making the retry cadence (re-arm
    timing vs advance width vs boundary-inclusive dispatch) load-bearing on
    arithmetic. Exhaustion is an error, not a return: a truncated run that
    happened to land on the expected total would otherwise be
    indistinguishable from convergence.
    """
    prev = -1
    stagnant = 0
    for _ in range(max_rounds):
        await _tick(env, WATCH_PERIOD + 5)
        now = env["client"].chat.await_count
        stagnant = stagnant + 1 if now == prev else 0
        if stagnant >= 2:
            return now
        prev = now
    raise AssertionError(
        f"_drive_to_quiescence: no quiescence within {max_rounds} rounds "
        f"(last count {prev})"
    )


# ---------------------------------------------------------------- behavior


async def test_warm_fires_once_after_compaction():
    """A compaction marks the channel; the quiet tick past the period issues
    one call with the turn's payload, and the mark clears."""
    schemas = [{"type": "function", "function": {"name": "test_tool"}}]
    capture = []
    async with _warm_env(capture=capture) as env:
        conv = _window(env["channel"])
        conv.tool_view = SimpleNamespace(schemas=schemas, generation=0)
        env["channel"].pending_tool_call_ids = {"call_x"}
        # Plain rows render identically with or without pending ids, so the
        # arguments are pinned at the call.
        seen = []
        orig_build = conv.build_prompt

        def spy(*args, **kwargs):
            seen.append((args, kwargs))
            return orig_build(*args, **kwargs)

        conv.build_prompt = spy
        await _settle(env)
        await _compact(env, conv)
        await _tick(env, WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        call = env["client"].chat.await_args
        assert seen == [
            ((frozenset({"call_x"}),), {"mid_conversation_system_role": "system"})
        ]
        assert call.args[0] == orig_build(
            frozenset({"call_x"}), mid_conversation_system_role="system"
        )
        assert call.kwargs == {"tools": schemas, "extra_body": {"max_tokens": 1}}
        assert capture == [
            {"stage": "cache_warm", "channel_id": CHANNEL, "lease_key": CHANNEL}
        ]
        assert get_attribution() == {}
        await _tick(env, WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


async def test_empty_tool_view_sends_no_tools():
    async with _warm_env() as env:
        conv = _window(env["channel"])
        await _settle(env)
        await _compact(env, conv)
        await _tick(env, WATCH_PERIOD + 5)
        assert env["client"].chat.await_args.kwargs["tools"] is None


async def test_warm_uses_the_agents_current_mid_role():
    """The role is read from the agent at warm time, so a reload that changes
    ``agent.mid_conversation_system_role`` reaches the next warm."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        seen = []
        orig_build = conv.build_prompt

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return orig_build(*args, **kwargs)

        conv.build_prompt = spy
        env["pm"].get_plugin("agent").mid_conversation_system_role = "user"
        await _settle(env)
        await _compact(env, conv)
        await _tick(env, WATCH_PERIOD + 5)
        assert seen == [{"mid_conversation_system_role": "user"}]


async def test_uncompacted_turn_warms_nothing():
    """Turn activity without a compaction marks nothing."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.append({"role": "user", "content": "hi"})
        conv.append({"role": "assistant", "content": "reply"})
        await _settle(env)
        await _tick(env, 2 * (WATCH_PERIOD + 5))
        assert env["client"].chat.await_count == 0


async def test_zero_after_disables():
    async with _warm_env(after=0) as env:
        conv = _window(env["channel"])
        await _settle(env)
        await _compact(env, conv)
        await _tick(env, DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == 0


async def test_no_client_stays_inert(caplog):
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        async with _warm_env(client_none=True) as env:
            conv = _window(env["channel"])
            await _settle(env)
            await _compact(env, conv)
            await _tick(env, WATCH_PERIOD + 5)
            assert env["client"].chat.await_count == 0
    assert "no LLM client" in caplog.text


async def test_failed_warm_retries_then_drops_at_cap(caplog):
    async with _warm_env(warm_fails=True, max_attempts=2) as env:
        conv = _window(env["channel"])
        await _settle(env)
        await _compact(env, conv)
        assert await _drive_to_quiescence(env) == 2
        assert CHANNEL not in env["plugin"]._pending
    assert "dropping" in caplog.text


async def test_invalid_knobs_warn_and_use_defaults(caplog):
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        plugin = CacheWarmPlugin()
        await plugin.on_init(
            _FakePM(), {"cache_warm": {"after": -1, "max_attempts": 0}}
        )
    assert plugin._after == 300.0
    assert plugin._max_attempts == 3
    assert "cache_warm.after is invalid" in caplog.text
    assert "cache_warm.max_attempts is invalid" in caplog.text


async def test_compaction_during_inflight_warm_keeps_newer_mark():
    """A compaction landing while a warm is in flight installs a fresh mark;
    the failed warm's write-back must not overwrite it."""
    gate = asyncio.Event()
    parked = asyncio.Event()
    calls = 0

    async def slow_chat(messages, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            parked.set()
            await gate.wait()
            raise RuntimeError("warm boom")

    async with _warm_env(chat_side_effect=slow_chat) as env:
        conv = _window(env["channel"])
        await _settle(env)
        await _compact(env, conv)
        fire1 = asyncio.create_task(_tick(env, WATCH_PERIOD + 5))
        await asyncio.wait_for(parked.wait(), PARK_TIMEOUT)
        await _compact(env, conv)
        gate.set()
        await fire1
        assert env["plugin"]._pending[CHANNEL][1] == 0
        await _tick(env, WATCH_PERIOD + 5)
        assert calls == 2


async def test_on_idle_returns_while_warm_runs_and_starts_no_second_warm():
    gate = asyncio.Event()
    parked = asyncio.Event()

    async def slow_chat(messages, **kwargs):
        parked.set()
        await gate.wait()

    async with _warm_env(chat_side_effect=slow_chat) as env:
        conv = _window(env["channel"])
        await _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        await asyncio.wait_for(env["plugin"].on_idle(), PARK_TIMEOUT)
        await asyncio.wait_for(parked.wait(), PARK_TIMEOUT)
        await _compact(env, conv)
        await asyncio.wait_for(env["plugin"].on_idle(), PARK_TIMEOUT)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert env["client"].chat.await_count == 1
        gate.set()
        await asyncio.gather(*env["plugin"]._warms.values())


async def test_stop_cancels_inflight_warm():
    gate = asyncio.Event()
    parked = asyncio.Event()

    async def slow_chat(messages, **kwargs):
        parked.set()
        await gate.wait()

    async with _warm_env(chat_side_effect=slow_chat) as env:
        conv = _window(env["channel"])
        await _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        await env["plugin"].on_idle()
        await asyncio.wait_for(parked.wait(), PARK_TIMEOUT)
        task = env["plugin"]._warms[CHANNEL]
        await env["plugin"].on_stop()
        assert task.cancelled()
        assert not env["plugin"]._warms


async def test_torn_down_channel_drops_mark():
    async with _warm_env() as env:
        conv = _window(env["channel"])
        await _settle(env)
        await _compact(env, conv)
        env["channel"].conversation = None
        await _tick(env, WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert env["plugin"]._pending == {}


async def test_warm_skips_when_tool_view_absent():
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.tool_view = None
        await _settle(env)
        await _compact(env, conv)
        await _tick(env, WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0


async def test_warm_skips_when_tool_view_stale():
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.tool_view = SimpleNamespace(schemas=[{"name": "old_tool"}], generation=7)
        env["pm"].get_plugin("tools").generation = 8
        await _settle(env)
        await _compact(env, conv)
        await _tick(env, WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0


async def test_max_attempts_reloads_live():
    async with _warm_env() as env:
        await env["plugin"].on_config_watcher_reloaded({"cache_warm": {"max_attempts": 7}})
        assert env["plugin"]._max_attempts == 7


async def test_no_warm_until_the_channels_last_message_is_after_old():
    """The warm waits ``after`` seconds from the channel's last logged message."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        await _compact(env, conv)
        await _settle(env)
        await _tick(env, WATCH_PERIOD - 1)
        assert env["client"].chat.await_count == 0
        await _tick(env, 1)
        assert env["client"].chat.await_count == 1


async def test_no_persistence_logs_error_and_stays_inert(caplog):
    """Without the persistence plugin there is no log to measure quiet from:
    one ERROR naming persistence and the remedy, and no warm."""
    pm = _FakePM()
    clock = install_kernel_clock(pm)
    llm = NonCallableMagicMock(spec=LLMPlugin)
    llm.get_client.return_value = MagicMock()
    pm.register(llm, name="llm")
    pm.register(NonCallableMagicMock(spec=ToolCollectionPlugin), name="tools")
    pm.register(NonCallableMagicMock(spec=Agent), name="agent")
    plugin = CacheWarmPlugin()
    try:
        with caplog.at_level(logging.ERROR, logger="corvidae.cache_warm"):
            await plugin.on_init(pm, {})
            await plugin.on_start({})
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert "persistence" in errors[0] and "cache_warm.after" in errors[0]
        await plugin.on_compaction(
            channel=_FakeChannel(), summary_msg={}, retain_count=0, compacted_ids=[]
        )
        await plugin.on_idle()
        llm.get_client.return_value.chat.assert_not_called()
    finally:
        await clock.close()
