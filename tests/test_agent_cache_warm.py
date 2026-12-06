"""Warm-on-idle after compaction — corvidae issue 993.

Design commitments pinned here (the issue's proposal plus the 2026-12-06 seam
corrections recorded at Journal/2026-12-06.md line 209):

- resolve_compaction's return is ignored by the agent (hooks.py:1424 — the
  resolve grammar says who compacts); the warm marker is a window-shrink
  comparison across the call, not a return value.
- Knob ``daemon.cache_warm_seconds``: absent -> enabled at the default period
  of 300 s; 0 -> disabled; invalid -> warn and use the default (log-and-
  default, never raise; the corvidae-dev config pattern).
- Warm call shape: ``client.chat(messages=<window>, extra_body={"max_tokens": 1})``
  — prefill-only: send the window the next turn would use, generate minimally.
- The flag clears only after a successful warm; a failed warm keeps the flag
  and the watch's repeat re-arm retries (the callback contains its own
  exceptions so the tracker's re-arm path runs).
- Inert when no idle tracker is registered: no watch, no crash.

The turn itself is patched out (``corvidae.agent.run_agent_turn``) so every
observed ``client.chat`` call is a warm call; counts are deltas taken after
the turn drains, per the test_agent_idle pattern.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, NonCallableMagicMock, patch

from corvidae.hooks import hookimpl
from corvidae.llm_plugin import LLMPlugin
from corvidae.tool import DEFAULT_TOOL_TIMEOUTS
from corvidae.tool_collection import ToolCollectionPlugin
from corvidae.trace import mint_trace_id
from corvidae.turn import AgentTurnResult
from fake_clock import install_kernel_clock
from helpers import build_plugin_and_channel, drain
from llm_response_fixtures import _make_text_response

KNOB = "cache_warm_seconds"
DEFAULT_PERIOD = 300
WATCH_PERIOD = 10


class _ShrinkCompact:
    """resolve_compaction hook that drops the oldest window row, the way a
    real compaction cut does. Returns None — the agent ignores the return
    (hooks.py:1424); the shrink across the call is the warm marker."""

    @hookimpl
    async def resolve_compaction(self, conversation, max_tokens):
        conversation.messages.pop(0)
        return None


class _TruthyNoShrink:
    """Returns a truthy value without touching the window. Pins that the
    marker is the shrink comparison: a truthy return must mark nothing."""

    @hookimpl
    async def resolve_compaction(self, conversation, max_tokens):
        return True


class _RebindSameLength:
    """Rebinds conv.messages to a new list of the same rows — a net-zero
    compaction rewrite. replace_with_summary always rebinds, so the marker's
    identity clause catches this where a length comparison would not."""

    @hookimpl
    async def resolve_compaction(self, conversation, max_tokens):
        conversation.messages = list(conversation.messages)
        return None


def _turn_result():
    return AgentTurnResult(
        message={"role": "assistant", "content": "answer"},
        tool_calls=[],
        text="answer",
        latency_ms=1.0,
    )


@asynccontextmanager
async def _warm_env(*, knob=None, compact=None, warm_fails=False, force_null=False):
    """Agent on the real tracker and a FakeClock, with the turn patched out.

    ``knob`` goes into the config passed to _start_plugin as the daemon
    section (the agent.yaml root shape); ``compact`` is a resolve_compaction
    hook plugin registered before the turn; ``warm_fails`` makes every chat
    call raise, for the retry test; ``force_null`` puts the knob
    present-but-null (YAML ``cache_warm_seconds:`` with no value), which
    must warn-and-default rather than raise.
    """
    plugin, channel, db = await build_plugin_and_channel()
    clock, tracker = install_kernel_clock(plugin.pm)
    client = MagicMock()
    if warm_fails:
        client.chat = AsyncMock(side_effect=RuntimeError("warm boom"))
    else:
        client.chat = AsyncMock(return_value=_make_text_response("READY"))
    # Stand-ins for the two plugins _start_plugin borrows from, per
    # test_agent_start_resolves: they must not be callable.
    llm = NonCallableMagicMock(spec=LLMPlugin)
    llm.get_client.return_value = client
    tools = NonCallableMagicMock(spec=ToolCollectionPlugin)
    tools.get_tools.return_value = ({}, [])
    tools.max_result_chars = 100_000
    tools.call_timeouts = DEFAULT_TOOL_TIMEOUTS
    tools.generation = 0
    plugin.pm.register(llm, name="llm")
    plugin.pm.register(tools, name="tools")
    config = {}
    if force_null:
        config["daemon"] = {KNOB: None}
    elif knob is not None:
        config["daemon"] = {KNOB: knob}
    await plugin._start_plugin(config)
    if compact is not None:
        plugin.pm.register(compact, name="shrink_compact")
    env = {
        "plugin": plugin, "channel": channel, "db": db,
        "clock": clock, "tracker": tracker, "client": client,
    }
    try:
        yield env
    finally:
        tracker.stop()
        await clock.close()
        for q in plugin.queues.values():
            await q.stop()
        task_plugin = plugin.pm.get_plugin("task")
        if task_plugin:
            await task_plugin.on_stop()
        await db.close()


async def _run_turn(env):
    """One message through the patched turn; returns the post-drain chat
    count (the delta baseline for warm-call assertions)."""
    plugin, channel, client = env["plugin"], env["channel"], env["client"]
    with patch("corvidae.agent.run_agent_turn", new_callable=AsyncMock) as mock_turn:
        mock_turn.return_value = _turn_result()
        await plugin.on_message(
            channel=channel, sender="u", text="hi", trace_id=mint_trace_id()
        )
        await drain(plugin, channel)
    return client.chat.await_count


async def test_warm_call_after_compaction_shrink():
    """A compaction that shrinks the window marks the channel; the next idle
    tick past the knob period issues the prefill-only call, and the flag
    clears so the following tick does not re-warm."""
    async with _warm_env(knob=WATCH_PERIOD, compact=_ShrinkCompact()) as env:
        baseline = await _run_turn(env)
        clock, client = env["clock"], env["client"]

        await clock.advance(WATCH_PERIOD + 5)
        assert client.chat.await_count == baseline + 1
        call = client.chat.await_args
        # messages rides positionally (the fork path's convention: positional
        # messages, kwargs for the rest); generation bound in extra_body.
        assert call.kwargs.get("extra_body") == {"max_tokens": 1}
        messages = call.args[0]
        assert isinstance(messages, list)
        assert len(messages) >= 1
        # build_prompt's first row is the leading system message.
        assert messages[0].get("role") == "system"
        # Warm success popped the pending flag itself (the direct pin; the
        # count check below stays behavioral, and T7 pins the re-arm).
        assert env["channel"].id not in env["plugin"]._warm_pending

        # Flag cleared: the repeat re-arm fires but finds nothing pending.
        await clock.advance(WATCH_PERIOD + 5)
        assert client.chat.await_count == baseline + 1


async def test_no_warm_without_compaction():
    """No shrink means no marker: idle ticks past the period issue no warm
    call (resolve_compaction unimplemented is a no-op, so the window is
    unchanged across it)."""
    async with _warm_env(knob=WATCH_PERIOD) as env:
        baseline = await _run_turn(env)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == baseline


async def test_truthy_return_without_shrink_marks_nothing():
    """The return value is ignored (hooks.py:1424): a truthy return with an
    unchanged window must not warm."""
    async with _warm_env(knob=WATCH_PERIOD, compact=_TruthyNoShrink()) as env:
        baseline = await _run_turn(env)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == baseline


async def test_inert_without_tracker():
    """No idle tracker registered: _start_plugin does not crash, _idle stays
    None, and a compaction-marked turn still drains."""
    plugin, channel, db = await build_plugin_and_channel()
    client = MagicMock()
    client.chat = AsyncMock(return_value=_make_text_response("ok"))
    llm = NonCallableMagicMock(spec=LLMPlugin)
    llm.get_client.return_value = client
    tools = NonCallableMagicMock(spec=ToolCollectionPlugin)
    tools.get_tools.return_value = ({}, [])
    tools.max_result_chars = 100_000
    tools.call_timeouts = DEFAULT_TOOL_TIMEOUTS
    tools.generation = 0
    plugin.pm.register(llm, name="llm")
    plugin.pm.register(tools, name="tools")
    try:
        await plugin._start_plugin({})
        assert plugin._idle is None
        plugin.pm.register(_ShrinkCompact(), name="shrink_compact")
        with patch("corvidae.agent.run_agent_turn", new_callable=AsyncMock) as mock_turn:
            mock_turn.return_value = _turn_result()
            await plugin.on_message(
                channel=channel, sender="u", text="hi", trace_id=mint_trace_id()
            )
            await drain(plugin, channel)
            assert mock_turn.await_count == 1
        # No clock exists to advance; the assertion is that the turn ran and
        # nothing raised on the missing tracker.
    finally:
        for q in plugin.queues.values():
            await q.stop()
        task_plugin = plugin.pm.get_plugin("task")
        if task_plugin:
            await task_plugin.on_stop()
        await db.close()


async def test_invalid_knob_warns_and_uses_default(caplog):
    """A non-numeric period warns naming the knob and falls back to the
    default period (300 s), never raises."""
    async with _warm_env(knob="not-a-number", compact=_ShrinkCompact()) as env:
        baseline = await _run_turn(env)
        clock, client = env["clock"], env["client"]

        await clock.advance(DEFAULT_PERIOD - 5)
        assert client.chat.await_count == baseline
        await clock.advance(10)
        assert client.chat.await_count == baseline + 1
    assert KNOB in caplog.text


async def test_failed_warm_keeps_flag_and_retries():
    """A warm call that raises keeps the flag: the callback contains the
    exception (the tracker's re-arm runs), and the next tick retries."""
    async with _warm_env(
        knob=WATCH_PERIOD, compact=_ShrinkCompact(), warm_fails=True
    ) as env:
        baseline = await _run_turn(env)
        clock, client = env["clock"], env["client"]

        await clock.advance(WATCH_PERIOD + 5)
        assert client.chat.await_count == baseline + 1
        # repeat defaults to the period: the first advance fires once
        # (settle+10); the second window (15→30) covers two more fires
        # (settle+20, settle+30), each retrying because the flag never
        # cleared — that is the retry semantics the issue asked for.
        await clock.advance(WATCH_PERIOD + 5)
        assert client.chat.await_count == baseline + 3


async def test_knob_zero_disables():
    """0 disables: no watch is registered, so even a shrink-marked window
    never warms."""
    async with _warm_env(knob=0, compact=_ShrinkCompact()) as env:
        baseline = await _run_turn(env)
        await env["clock"].advance(DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == baseline


async def test_knob_negative_warns_and_uses_default(caplog):
    """A negative period is invalid config: warn naming the knob and fall
    back to the default period — never raise, never silently disable."""
    async with _warm_env(knob=-5, compact=_ShrinkCompact()) as env:
        baseline = await _run_turn(env)
        clock, client = env["clock"], env["client"]

        await clock.advance(DEFAULT_PERIOD - 5)
        assert client.chat.await_count == baseline
        await clock.advance(10)
        assert client.chat.await_count == baseline + 1
    assert KNOB in caplog.text


async def test_knob_absent_uses_default():
    """Absent knob (no daemon section at all): enabled at the default
    period — the timing proves 300 and not some other default."""
    async with _warm_env(compact=_ShrinkCompact()) as env:
        baseline = await _run_turn(env)
        clock, client = env["clock"], env["client"]

        await clock.advance(DEFAULT_PERIOD - 5)
        assert client.chat.await_count == baseline
        await clock.advance(10)
        assert client.chat.await_count == baseline + 1


async def test_nan_knob_warns_and_uses_default(caplog):
    """NaN is not a finite number: warn and default (the isfinite branch),
    so a YAML .nan cannot silently disable or register a broken period."""
    async with _warm_env(knob=float("nan"), compact=_ShrinkCompact()) as env:
        baseline = await _run_turn(env)
        clock, client = env["clock"], env["client"]

        await clock.advance(DEFAULT_PERIOD - 5)
        assert client.chat.await_count == baseline
        await clock.advance(10)
        assert client.chat.await_count == baseline + 1
    assert KNOB in caplog.text


async def test_rebind_same_length_marks():
    """A net-zero compaction rewrite (rebind, same row count) still marks:
    replace_with_summary always rebinds, and the identity clause catches it
    where a length comparison would not."""
    async with _warm_env(knob=WATCH_PERIOD, compact=_RebindSameLength()) as env:
        baseline = await _run_turn(env)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == baseline + 1


async def test_knob_present_null_warns_and_defaults(caplog):
    """Present-but-null (YAML ``cache_warm_seconds:`` with no value) reads as
    None, not absence: warn naming the knob and use the default — the
    isinstance guard catches it before float() could raise."""
    async with _warm_env(force_null=True, compact=_ShrinkCompact()) as env:
        baseline = await _run_turn(env)
        clock, client = env["clock"], env["client"]

        await clock.advance(DEFAULT_PERIOD - 5)
        assert client.chat.await_count == baseline
        await clock.advance(10)
        assert client.chat.await_count == baseline + 1
    assert KNOB in caplog.text
