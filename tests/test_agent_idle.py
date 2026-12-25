"""The Agent's idle tick: one timer on the kernel clock that fires on_idle().

Each test starts a real Agent on a FakeClock with a plain plugin that
implements on_idle; nothing registers with the Agent to receive it. Nothing
sleeps real time: the only waits are ``asyncio.sleep(0)`` yields and
``FakeClock.advance``.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, NonCallableMagicMock

from helpers import build_plugin_and_channel, drain
from llm_response_fixtures import _make_text_response

from corvidae.hooks import hookimpl
from corvidae.trace import mint_trace_id


async def _yield(n: int = 20) -> None:
    """Let ready tasks run without moving any clock."""
    for _ in range(n):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# The loop's on_idle tick
# ---------------------------------------------------------------------------


class _IdleRecorder:
    """A plain plugin implementing on_idle; registers nothing with the Agent."""

    def __init__(self):
        self.calls = 0

    @hookimpl
    async def on_idle(self):
        self.calls += 1


async def _start_agent_on_fake_clock(config: dict | None = None, chat=None):
    """(plugin, channel, db, clock, recorder): an Agent started through
    on_init and _start_plugin on a FakeClock, with an on_idle recorder."""
    from fake_clock import FakeClock

    from corvidae.llm_plugin import LLMPlugin
    from corvidae.tool import DEFAULT_TOOL_TIMEOUTS
    from corvidae.tool_collection import ToolCollectionPlugin

    config = config or {}
    plugin, channel, db = await build_plugin_and_channel()
    clock = FakeClock()
    plugin.pm.register(clock, name="clock")
    client = MagicMock()
    client.chat = chat or AsyncMock(return_value=_make_text_response("ok"))
    # Not callable: apluggy's register() would call it and register the result.
    llm = NonCallableMagicMock(spec=LLMPlugin)
    llm.get_client.return_value = client
    tools = NonCallableMagicMock(spec=ToolCollectionPlugin)
    tools.get_tools.return_value = ({}, [])
    tools.max_result_chars = 100_000
    tools.call_timeouts = DEFAULT_TOOL_TIMEOUTS
    tools.generation = 0
    plugin.pm.register(llm, name="llm")
    plugin.pm.unregister(name="tools")
    plugin.pm.register(tools, name="tools")
    recorder = _IdleRecorder()
    plugin.pm.register(recorder, name="idle_recorder")
    await plugin.on_init(plugin.pm, config)
    await plugin._start_plugin(config)
    return plugin, channel, db, clock, recorder


async def _teardown(plugin, db, clock):
    await plugin.on_stop()
    await clock.close()
    await plugin.pm.get_plugin("task").on_stop()
    await db.close()


async def test_on_idle_fires_once_per_tick_while_no_channel_has_work():
    """The tick fires on_idle() once per interval while nothing has work."""
    plugin, channel, db, clock, rec = await _start_agent_on_fake_clock()
    try:
        await clock.advance(29)
        assert rec.calls == 0
        await clock.advance(1)
        assert rec.calls == 1
        await clock.advance(30)
        assert rec.calls == 2
    finally:
        await _teardown(plugin, db, clock)


async def test_tick_runs_at_configured_interval():
    """daemon.idle_interval sets the tick."""
    plugin, channel, db, clock, rec = await _start_agent_on_fake_clock(
        {"daemon": {"idle_interval": 10}}
    )
    try:
        await clock.advance(9)
        assert rec.calls == 0
        await clock.advance(1)
        assert rec.calls == 1
    finally:
        await _teardown(plugin, db, clock)


async def test_no_on_idle_while_item_queued_or_in_flight():
    """A tick while one item is in flight and another queued fires nothing;
    the first tick after both finish fires."""
    gate = asyncio.Event()

    async def slow_chat(*args, **kwargs):
        await gate.wait()
        return _make_text_response("ok")

    plugin, channel, db, clock, rec = await _start_agent_on_fake_clock(chat=slow_chat)
    try:
        await plugin.on_message(channel=channel, sender="u", text="one", trace_id=mint_trace_id())
        await _yield()
        await plugin.on_message(channel=channel, sender="u", text="two", trace_id=mint_trace_id())
        await clock.advance(30)
        assert rec.calls == 0
        gate.set()
        await drain(plugin, channel)
        await clock.advance(30)
        assert rec.calls == 1
    finally:
        gate.set()
        await _teardown(plugin, db, clock)


async def test_no_on_idle_while_item_in_flight():
    """A tick during a turn whose queue is otherwise empty fires nothing."""
    gate = asyncio.Event()

    async def slow_chat(*args, **kwargs):
        await gate.wait()
        return _make_text_response("ok")

    plugin, channel, db, clock, rec = await _start_agent_on_fake_clock(chat=slow_chat)
    try:
        await plugin.on_message(channel=channel, sender="u", text="one", trace_id=mint_trace_id())
        await _yield()
        assert plugin.queues[channel.id].is_empty
        await clock.advance(30)
        assert rec.calls == 0
    finally:
        gate.set()
        await drain(plugin, channel)
        await _teardown(plugin, db, clock)


async def test_on_idle_fires_while_tool_call_in_flight_but_not_once_its_result_is_queued():
    """An outstanding tool call is not work; its result on the queue is."""
    gate = asyncio.Event()

    async def slow_chat(*args, **kwargs):
        await gate.wait()
        return _make_text_response("ok")

    plugin, channel, db, clock, rec = await _start_agent_on_fake_clock(chat=slow_chat)
    try:
        channel.pending_tool_call_ids.add("call-1")
        await clock.advance(30)
        assert rec.calls == 1
        await plugin.on_notify(
            channel=channel, source="task", text="done", tool_call_id="call-1", annotations=None
        )
        await clock.advance(30)
        assert rec.calls == 1
    finally:
        gate.set()
        channel.pending_tool_call_ids.clear()
        await drain(plugin, channel)
        await _teardown(plugin, db, clock)


async def test_tick_starts_with_the_loop_and_stops_with_it():
    """No tick before _start_plugin, none after on_stop."""
    from fake_clock import FakeClock

    plugin, channel, db = await build_plugin_and_channel()
    clock = FakeClock()
    plugin.pm.register(clock, name="clock")
    rec = _IdleRecorder()
    plugin.pm.register(rec, name="idle_recorder")
    try:
        # Built and registered, not started: nothing ticks.
        await clock.advance(120)
        assert rec.calls == 0
        assert clock.live_timer_names() == []
    finally:
        await clock.close()
        await plugin.pm.get_plugin("task").on_stop()
        await db.close()

    plugin, channel, db, clock, rec = await _start_agent_on_fake_clock()
    await clock.advance(30)
    assert rec.calls == 1
    await plugin.on_stop()
    await clock.advance(120)
    assert rec.calls == 1
    assert clock.live_timer_names() == []
    await clock.close()
    await plugin.pm.get_plugin("task").on_stop()
    await db.close()
