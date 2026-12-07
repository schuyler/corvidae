"""Tests for CacheWarmPlugin — warm-on-idle prefill after compaction (#993).

The fixtures mirror the kernel's seams rather than re-inventing them: the
compaction fixture applies the kernel's real ``replace_with_summary``
and then fires the plugin's ``on_compaction`` handler, in the compactor's
own order; the turn-activity fixture appends rows through the real
``ContextWindow.append``. The chat double records kwargs so payload parity
with the turn path is pin-able, and the idle harness drives the real
``IdleTracker`` on a fake clock.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, NonCallableMagicMock

import pytest
from _optional_extras import optional_extra

from corvidae.agent import MID_CONVERSATION_SYSTEM_ROLES
from corvidae.attribution import get_attribution
from corvidae.context import ContextWindow
from corvidae.llm_plugin import LLMPlugin

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.cache_warm import (
        DEFAULT_AFTER,
        DEFAULT_MAX_ATTEMPTS,
        CacheWarmPlugin,
        _parse_warm_config,
        _resolve_mid_role,
    )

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
    agent_cfg=None,
    start=True,
    capture=None,
    chat_side_effect=None,
):
    """CacheWarmPlugin on a _FakePM with the real tracker + FakeClock.

    ``after``/``max_attempts`` go into the cache_warm config section; ABSENT
    leaves the key out. ``warm_fails`` makes every chat call raise;
    ``chat_side_effect`` replaces the chat behavior (the race tests block on
    an event) — the two are mutually exclusive; entering with both raises
    (the check runs at enter, not at call). ``capture`` is a list the chat
    side effect appends ``get_attribution()`` to, per call. ``client_none``
    makes llm.get_client() return None. ``agent_cfg`` is the ``agent:``
    section (the mid_conversation_system_role mirror). ``start=False``
    leaves the plugin unstarted (the inert test).
    """
    if chat_side_effect is not None and warm_fails:
        raise ValueError(
            "_warm_env: chat_side_effect and warm_fails are mutually exclusive"
        )
    pm = _FakePM()
    clock, tracker = install_kernel_clock(pm)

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
    pm.register(SimpleNamespace(generation=0), name="tools")

    section = {}
    if not isinstance(after, _Absent):
        section["after"] = after
    if not isinstance(max_attempts, _Absent):
        section["max_attempts"] = max_attempts
    config = {}
    if section:
        config["cache_warm"] = section
    if agent_cfg is not None:
        config["agent"] = agent_cfg

    plugin = CacheWarmPlugin()
    channel = _FakeChannel()
    await plugin.on_init(pm, config)
    if start:
        await plugin.on_start(config)

    env = {
        "plugin": plugin, "pm": pm, "clock": clock, "tracker": tracker,
        "client": client, "llm": llm, "config": config, "channel": channel,
    }
    try:
        yield env
    finally:
        # on_stop raising must not skip the tracker/clock teardown: a leaked
        # tracker across tests turns a real failure into a confusing one.
        try:
            await plugin.on_stop()
        finally:
            tracker.stop()
            await clock.close()


def _settle(env):
    """Make CHANNEL tracked and quiet, arming the watch at settle + period.

    The kernel normally feeds these from the agent's turn; a plugin-local
    harness pushes them by hand (note_activity/note_settled).
    """
    env["tracker"].note_activity(CHANNEL)
    env["tracker"].note_settled(CHANNEL)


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
        await env["clock"].advance(WATCH_PERIOD + 5)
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


async def test_warm_call_after_compaction(caplog):
    """A compaction marks the channel; the quiet tick past the period issues
    the prefill-only call, and the mark clears so the following tick does
    not re-warm. This test carries the shape pins: exact kwargs, payload
    provenance, attribution during and after the call, the no-stage client
    borrow, and the negative control on config warnings."""
    capture = []
    async with _warm_env(capture=capture) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        call = env["client"].chat.await_args
        # Exact call shape: messages positional; tools and extra_body the
        # kwargs — the turn path sends tools= too (schemas or None), so a
        # warm without the kwarg diverges from the turn's prefix.
        assert set(call.kwargs) == {"tools", "extra_body"}
        assert call.kwargs.get("extra_body") == {"max_tokens": 1}
        # A fresh window carries no tool view: the conversion the turn's
        # request builder makes (empty -> None) applies here too.
        assert call.kwargs.get("tools") is None
        # Payload provenance: the warm's messages are exactly what the live
        # window builds now — late-build from the settled window, the
        # channel's pending ids, the same mid-role resolution the turn uses.
        assert call.args[0] == conv.build_prompt(
            frozenset(env["channel"].pending_tool_call_ids),
            mid_conversation_system_role="system",
        )
        # The warm left the conversation history untouched (post-compaction:
        # summary + retained row).
        assert len(conv.messages) == 2
        # Attribution during the call: stage, channel, lease key.
        assert capture == [
            {"stage": "cache_warm", "channel_id": CHANNEL, "lease_key": CHANNEL}
        ]
        # Attribution baseline restored after the call (the finally reset).
        assert get_attribution() == {}
        # The client borrow took no stage (default profile, as the agent's).
        env["llm"].get_client.assert_called_once_with()
        # No warning on the default valid path (negative control).
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        # The successful warm popped its mark itself.
        assert CHANNEL not in env["plugin"]._pending
        # Mark cleared: the repeat re-arm fires but finds nothing pending.
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


async def test_warm_payload_matches_turn_construction():
    """The parity pin: with a tool view and pending ids, the warm's call
    carries the same tools schemas and the same build_prompt arguments the
    turn path uses — the rendered prefix matches, so the server's cache is
    reused rather than replaced. The empty-schemas conversion is pinned in
    the same test: an empty view renders as tools=None, exactly as the
    turn's request builder converts it."""
    schemas = [{"type": "function", "function": {"name": "test_tool"}}]
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.tool_view = SimpleNamespace(schemas=schemas, generation=0)
        env["channel"].pending_tool_call_ids = {"call_x"}
        # The spy pins the build_prompt argument path directly: with plain
        # rows the pending ids are invisible in the rendering, so an
        # equality-only pin would survive a warm that passed frozenset().
        seen = []
        orig_build = conv.build_prompt

        def spy(*args, **kwargs):
            seen.append((args, kwargs))
            return orig_build(*args, **kwargs)

        conv.build_prompt = spy
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        call = env["client"].chat.await_args
        assert call.kwargs.get("tools") == schemas
        assert seen[-1][0] == (frozenset({"call_x"}),)
        assert seen[-1][1] == {"mid_conversation_system_role": "system"}
        assert call.args[0] == orig_build(
            frozenset({"call_x"}), mid_conversation_system_role="system"
        )
        # An empty view converts to None — the same falsy-to-None the turn's
        # request builder applies — and the pending ids still reach the
        # payload.
        conv.tool_view = SimpleNamespace(schemas=[], generation=0)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 2
        call = env["client"].chat.await_args_list[-1]
        assert call.kwargs.get("tools") is None
        assert seen[-1][0] == (frozenset({"call_x"}),)


async def test_uncompacted_turn_warms_nothing():
    """The regression pin for the warm-after-every-turn failure: a turn
    appends its rows and the channel goes quiet — with no compaction, no
    mark exists and no warm fires, at any number of quiet ticks. The rows
    go through the real append, so the fire-time shape of an uncompacted
    turn (longer window than at any earlier observation) is the real one."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.append({"role": "user", "content": "hi"})
        conv.append({"role": "assistant", "content": "reply"})
        # The production turn path fires the resolve_compaction chain on
        # every turn; the pre-fix design marked through it. Drive the seam
        # so this pin is not vacuous against that design: a plugin that
        # implements resolve_compaction marks here — the shipped one has
        # no such method, and nothing marks.
        seam = getattr(env["plugin"], "resolve_compaction", None)
        if seam is not None:
            await seam(env["channel"], conv, 4096)
        _settle(env)
        assert env["plugin"]._pending == {}
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0


async def test_watch_period_comes_from_config():
    """The period the watch arms with is the configured ``after``, exactly:
    the fixture default (10) equals the width every fire test advances
    past, so those cannot tell a configured period from a smaller
    hardcode. With after=6, five quiet seconds do not fire and the next
    three do."""
    async with _warm_env(after=6) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(5)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(3)
        assert env["client"].chat.await_count == 1


async def test_reload_invalid_after_stays_silent_and_unassigned(caplog):
    """An invalid ``after`` at reload is not re-warned — the handler
    discards the parsed period (the armed watch keeps its period),
    validity is warned at start, and a changed value is covered by the
    watcher's restart-only warning (#408) — and the armed period is
    unchanged either way."""
    async with _warm_env() as env:
        with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
            await env["plugin"].on_config_reload(
                {"cache_warm": {"after": "banana", "max_attempts": 1}}
            )
        assert "is invalid" not in caplog.text
        assert env["plugin"]._after == WATCH_PERIOD


async def test_torn_down_channel_drops_mark():
    """A channel torn down between mark and fire (conversation None at
    fire time) drops its mark without a call and without raising — the
    window the mark was for no longer exists to warm."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        assert CHANNEL in env["plugin"]._pending
        env["channel"].conversation = None
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert CHANNEL not in env["plugin"]._pending


async def test_config_reload_reborrows_client():
    """A reload re-borrows the client: the next warm goes to the client the
    LLM plugin now hands out, not the one borrowed at start."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        replacement = MagicMock()
        replacement.chat = AsyncMock(return_value=None)
        env["llm"].get_client.return_value = replacement
        await env["plugin"].on_config_reload(env["config"])
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert replacement.chat.await_count == 1
        assert env["client"].chat.await_count == 0


async def test_config_reload_keeps_client_when_gone(caplog):
    """A reload whose get_client() returns None keeps the previous client
    and warns — the warm keeps working on the borrowed client rather than
    going inert mid-flight."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        env["llm"].get_client.return_value = None
        with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
            await env["plugin"].on_config_reload(env["config"])
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
    assert "no LLM client after reload" in caplog.text


async def test_config_reload_rereads_knobs():
    """A reload re-reads the knobs: max_attempts=1 lands without a restart,
    so the first failure drops the mark."""
    async with _warm_env(warm_fails=True) as env:
        conv = _window(env["channel"])
        _settle(env)
        await env["plugin"].on_config_reload(
            {"cache_warm": {"after": 999, "max_attempts": 1}}
        )
        # The restart-only period is not reassigned: the armed watch
        # keeps WATCH_PERIOD even though the payload carried 999.
        assert env["plugin"]._after == WATCH_PERIOD
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        assert CHANNEL not in env["plugin"]._pending


# ------------------------------------------------------------------ races


async def test_compaction_during_inflight_warm_keeps_newer_mark(caplog):
    """The claim/setdefault race: a compaction landing while a warm is in
    flight installs a fresh mark; the failed warm's write-back must not
    clobber it, and the fresh mark still warms on the next fire. The warm is
    parked inside the chat call (a real await on the gate), so the
    compaction genuinely interleaves — a fire-and-compare sequence would
    pass against an overwrite implementation. The fresh mark is asserted by
    contents and identity, not merely non-None."""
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
        _settle(env)
        await _compact(env, conv)
        fire1 = asyncio.create_task(env["clock"].advance(WATCH_PERIOD + 5))
        await asyncio.wait_for(parked.wait(), PARK_TIMEOUT)
        assert calls == 1
        # A second compaction lands while the first warm is in flight.
        await _compact(env, conv)
        gate.set()
        await fire1
        # The failed write-back did not clobber the fresh mark: the mark
        # kept its own generation — the channel object and its fresh
        # attempt counter (0), installed by the second on_compaction.
        entry = env["plugin"]._pending.get(CHANNEL)
        assert entry is not None
        assert entry[0] is env["channel"]
        assert entry[1] == 0
        # The fresh mark warms on the next fire.
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert calls == 2
        assert CHANNEL not in env["plugin"]._pending
        # The failed warm's write-back no-op'd against the fresh mark, and
        # its warning says so instead of promising a retry of a discarded
        # mark.
        assert any(
            "newer mark" in r.getMessage()
            for r in caplog.records
            if r.levelno >= logging.WARNING
        )


async def test_writeback_after_restart_skips_new_generation(caplog):
    """A mark claimed before a stop→restart cycle is never written into the
    new generation's dict: the write-back compares generations by identity
    and drops the stale mark with a warning naming why. The callback is
    called directly, for the same visibility reason as the stop test."""
    gate = asyncio.Event()
    parked = asyncio.Event()
    calls = 0

    async def parked_chat(messages, **kwargs):
        nonlocal calls
        calls += 1
        parked.set()
        await gate.wait()
        raise RuntimeError("warm boom")

    async with _warm_env(chat_side_effect=parked_chat) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        await asyncio.wait_for(parked.wait(), PARK_TIMEOUT)
        assert calls == 1
        await env["plugin"].on_stop()
        await env["plugin"].on_start(env["config"])
        gate.set()
        await fire
        assert calls == 1
        # The new generation's dict is empty: the stale write-back was
        # dropped, not written.
        assert env["plugin"]._pending == {}
        assert any(
            "generation changed" in r.getMessage()
            for r in caplog.records
            if r.levelno >= logging.WARNING
        )


async def test_stop_during_inflight_warm_converges():
    """on_stop while a warm is parked at the chat call: the write-back sees
    the claimed dict is no longer current and stops — no exception replacing
    the contained failure, and no mark resurrected after on_stop. The
    callback is called directly, not through the clock: exceptions that
    escape the plugin propagate to the fake clock, which logs them, so a
    fire-task path would pass against a guardless write-back — the direct
    call makes the callback's own exceptions visible."""
    gate = asyncio.Event()
    parked = asyncio.Event()
    calls = 0

    async def parked_chat(messages, **kwargs):
        nonlocal calls
        calls += 1
        parked.set()
        await gate.wait()
        raise RuntimeError("warm boom")

    async with _warm_env(chat_side_effect=parked_chat) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        await asyncio.wait_for(parked.wait(), PARK_TIMEOUT)
        assert calls == 1
        # Teardown happens mid-warm: the watch is cancelled and _pending
        # goes None while the callback is suspended at the gate.
        await env["plugin"].on_stop()
        gate.set()
        # The in-flight callback completes: its failure is contained, its
        # write-back skips the dropped dict — awaiting the task must not
        # raise.
        await fire
        assert calls == 1
        assert env["plugin"]._pending is None


async def test_cancellation_propagates_not_swallowed():
    """except Exception does not catch CancelledError: cancelling a warm
    mid-call propagates the cancellation (on_stop's cancel path relies on
    it) rather than swallowing it into a contained failure — and a swallow
    would re-add the claimed mark via the retry write-back. Direct call, for
    the same visibility reason as the stop test: the clock layer would mask
    a suppression."""
    gate = asyncio.Event()
    parked = asyncio.Event()
    calls = 0

    async def parked_chat(messages, **kwargs):
        nonlocal calls
        calls += 1
        parked.set()
        await gate.wait()
        return None

    async with _warm_env(chat_side_effect=parked_chat) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        await asyncio.wait_for(parked.wait(), PARK_TIMEOUT)
        assert calls == 1
        fire.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fire
        # The mark was claimed (popped) at fire; a contained cancellation
        # leaves no write-back behind.
        assert env["plugin"]._pending == {}


async def test_payload_build_failure_is_contained():
    """Pins the try boundary: build_prompt raising is contained like a chat
    failure — the mark is kept for retry and attribution stays clean. A
    payload build that ran outside the try would escape containment, and
    this direct call would raise."""
    async with _warm_env() as env:
        conv = _window(env["channel"])

        def boom(*args, **kwargs):
            raise RuntimeError("build boom")

        conv.build_prompt = boom
        await _compact(env, conv)
        await env["plugin"]._warm_if_pending(CHANNEL)
        assert CHANNEL in env["plugin"]._pending
        assert get_attribution() == {}


def test_marking_lives_on_the_post_replace_hook():
    """The mark hangs on on_compaction — the broadcast the kernel fires
    after replace_with_summary succeeded — and not on before_compaction:
    a replace that fails must not be able to leave a mark on the
    unchanged window."""
    assert hasattr(CacheWarmPlugin, "on_compaction")
    assert not hasattr(CacheWarmPlugin, "before_compaction")


async def test_warm_skips_when_tool_view_absent():
    """A window with no tool view (built outside conversation init): the
    turn would build a real view and render a different prefix, so the
    warm skips — the claimed mark dies with the skip."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.tool_view = None
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert env["plugin"]._pending == {}


async def test_warm_skips_when_tool_view_stale():
    """The registry moved since the view was built: the turn would
    re-narrow to a different schema set, so the warm skips rather than
    spend a prefill it cannot reuse."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.tool_view = SimpleNamespace(schemas=[{"name": "old_tool"}], generation=7)
        env["pm"].register(SimpleNamespace(generation=8), name="tools")
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert env["plugin"]._pending == {}


async def test_warm_proceeds_when_registry_absent():
    """No tool-registry plugin: nothing can go stale against and the turn
    cannot re-narrow either, so the warm proceeds with the view as it
    stands."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        del env["pm"]._plugins["tools"]
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


# ------------------------------------------------------------- inert modes


async def test_inert_before_start():
    """An on_compaction fire on a plugin that never started does not
    raise and marks nothing (the guard is the None-state of _pending), and
    on_stop stays safe — the harness teardown calls it."""
    async with _warm_env(start=False) as env:
        _window(env["channel"])
        await env["plugin"].on_compaction(
            channel=env["channel"],
            summary_msg={"role": "assistant", "content": "S"},
            retain_count=2,
            compacted_ids=[],
        )
        assert env["plugin"]._pending is None
        assert env["plugin"]._watch is None


async def test_zero_disables():
    """after=0: no watch is registered and _pending stays None — the state
    model is two-valued (None = not marking, dict = marking), so nothing
    can fire and nothing accumulates, marks included."""
    async with _warm_env(after=0) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        assert env["plugin"]._watch is None
        assert env["plugin"]._pending is None
        await env["clock"].advance(DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == 0


async def test_no_client_stays_inert(caplog):
    """llm.get_client() returning None: warn and register no watch — the
    contract is non-registration (nothing armed, nothing can fire), and
    _pending stays None: an inert start marks nothing."""
    async with _warm_env(client_none=True) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        assert env["plugin"]._watch is None
        assert env["plugin"]._pending is None
        # Nothing armed: a quiet tick past the default period finds nothing
        # to fire and issues no call.
        await env["clock"].advance(DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == 0
    assert "no LLM client" in caplog.text


# ------------------------------------------------------------- config parse


def test_absent_section_uses_defaults(caplog):
    """No cache_warm section: defaults, and no warning — absence is the
    normal state, not an error."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config({})
    assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
    assert not caplog.records


def test_null_section_reads_as_absent(caplog):
    """A bare ``cache_warm:`` key (YAML null) is the friendly spelling of
    "no configuration": defaults, no warning."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config({"cache_warm": None})
    assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
    assert not caplog.records


def test_null_knob_warns_and_uses_default(caplog):
    """A present-but-null knob value warns: a null there implies an intended
    value that did not parse, unlike a null section."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config({"cache_warm": {"after": None}})
    assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
    assert "cache_warm.after is invalid" in caplog.text


def test_bool_knobs_warn_and_use_defaults(caplog):
    """YAML no/off/yes/on parse to bools, and bool is an int subclass: the
    numeric checks alone would admit ``after: off`` as a silent disable and
    ``max_attempts: on`` as a silent 1. Both are invalid, not numbers."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config(
            {"cache_warm": {"after": False, "max_attempts": True}}
        )
    assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
    assert caplog.text.count("is invalid") == 2


def test_boundary_values_accepted_silently(caplog):
    """The caps are inclusive: the boundary values themselves parse
    silently. The values are hardcoded, not read from the constants, so a
    lowered cap turns this red."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config(
            {"cache_warm": {"after": 1e12, "max_attempts": 1000}}
        )
    assert (after, attempts) == (1e12, 1000)
    assert "is invalid" not in caplog.text


def test_just_over_cap_rejected(caplog):
    """One step past each cap is invalid, not accepted: the comparison is
    inclusive at the bound, so an exclusive one turns it red. Each knob is
    parsed alone, so its warning must name its own knob — a swapped pair
    of messages turns this red too."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, _ = _parse_warm_config({"cache_warm": {"after": 1e13}})
    assert after == DEFAULT_AFTER
    assert "cache_warm.after is invalid" in caplog.text
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        _, attempts = _parse_warm_config({"cache_warm": {"max_attempts": 1001}})
    assert attempts == DEFAULT_MAX_ATTEMPTS
    assert "cache_warm.max_attempts is invalid" in caplog.text


def test_invalid_after_warns_and_uses_default(caplog):
    """A non-number ``after`` warns naming the knob and the fallback, and
    the value itself is not echoed — the operator reads their own config;
    echoing it is how a giant YAML integer would land in a log line."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config(
            {"cache_warm": {"after": "banana"}}
        )
    assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
    assert "cache_warm.after is invalid" in caplog.text
    # The warning names the fallback: exact end-of-message, so a longer
    # number sharing the prefix cannot satisfy it.
    assert any(
        r.getMessage().endswith(f"using {DEFAULT_AFTER}") for r in caplog.records
    )
    assert "banana" not in caplog.text


def test_negative_after_warns_and_uses_default(caplog):
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, _ = _parse_warm_config({"cache_warm": {"after": -5}})
    assert after == DEFAULT_AFTER
    assert "cache_warm.after is invalid" in caplog.text


def test_nonfinite_after_warns_and_uses_default(caplog):
    """YAML produces NaN and infinity as floats; both are invalid periods
    and both warn rather than reaching the watch."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
            after, _ = _parse_warm_config({"cache_warm": {"after": bad}})
        assert after == DEFAULT_AFTER
        assert "cache_warm.after is invalid" in caplog.text


def test_huge_int_after_warns_and_uses_default(caplog):
    """YAML integers are arbitrary precision. A giant one is caught by the
    exact comparison before any float conversion — converting it would
    raise OverflowError inside startup — and warns like any other invalid
    value."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config(
            {"cache_warm": {"after": 10**400, "max_attempts": 10**400}}
        )
    assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
    assert "cache_warm.after is invalid" in caplog.text
    assert "cache_warm.max_attempts is invalid" in caplog.text


def test_oversized_knobs_warn_and_use_defaults(caplog):
    """The caps: a period past ~31,700 years cannot fire within a daemon
    lifetime, and the attempt cap is the spend guard on a failing warm.
    Both ends of each boundary are pinned: the cap value itself is valid,
    one past it is not."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config(
            {"cache_warm": {"after": 1e13, "max_attempts": 1001}}
        )
    assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
    assert "cache_warm.after is invalid" in caplog.text
    assert "cache_warm.max_attempts is invalid" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config(
            {"cache_warm": {"after": 1e12, "max_attempts": 1000}}
        )
    assert (after, attempts) == (1e12, 1000)
    assert not caplog.records


# --------------------------------------------------------------- retry cap


async def test_failed_warm_retries_then_drops_at_cap(caplog):
    """A warm call that raises keeps the mark up to max_attempts (default
    3): the callback contains the exception (the tracker's re-arm runs),
    and the cap drops the mark with a warning instead of retrying forever —
    the bound that turns a persistently failing warm into a bounded cost.
    The fires are driven by the real IdleTracker's repeat re-arm, not by
    calling the callback directly."""
    async with _warm_env(warm_fails=True) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        # First fire: attempt 1, mark kept.
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        assert CHANNEL in env["plugin"]._pending
        # Drive to quiescence: later fires reach the cap, drop the mark, and
        # find nothing to warm. The loop keeps the cadence arithmetic out of
        # the pin — the total and the drop are the contract.
        total = await _drive_to_quiescence(env)
        assert total == 3
        assert CHANNEL not in env["plugin"]._pending
        # Attribution baseline restored after the contained failures — the
        # fires run inline in the test task (advance is awaited here), so
        # the reset is observable from this context. The child-task fire
        # paths cannot observe it; the direct-call test owns that pin.
        assert get_attribution() == {}
    assert "dropping" in caplog.text


async def test_max_attempts_one_drops_after_first_failure():
    """max_attempts=1: the first failure drops the mark — one call, ever."""
    async with _warm_env(warm_fails=True, max_attempts=1) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        assert CHANNEL not in env["plugin"]._pending
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


async def test_invalid_max_attempts_warns_and_uses_default(caplog):
    """A non-int max_attempts warns naming the knob and falls back to the
    default cap of 3 (proven behaviorally: 3 fires, then dropped)."""
    async with _warm_env(warm_fails=True, max_attempts="lots") as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        total = await _drive_to_quiescence(env)
        assert total == 3
        assert CHANNEL not in env["plugin"]._pending
    # The parse warning's own phrase — the drop warning does not name the
    # knob, so a later record cannot satisfy this.
    assert "max_attempts is invalid" in caplog.text


async def test_zero_max_attempts_warns_and_uses_default(caplog):
    """max_attempts=0 is invalid, not a disable: a cap of zero would turn
    the attempt knob into a second off-switch. Warn naming the knob, fall
    back to the default cap (behaviorally: 3 fires, then dropped)."""
    async with _warm_env(warm_fails=True, max_attempts=0) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        total = await _drive_to_quiescence(env)
        assert total == 3
        assert CHANNEL not in env["plugin"]._pending
    # The parse warning's own phrase.
    assert "max_attempts is invalid" in caplog.text


# ----------------------------------------------------------------- mid role


async def test_mid_role_invalid_falls_back_silently(caplog):
    """The plugin mirrors the agent's resolution of
    agent.mid_conversation_system_role so the warm payload falls back the
    same way the turn's does. The agent owns the key and warns on an
    unsupported value; this plugin resolves silently — a second warning for
    the same config would be noise. The value pins are direct: every public
    role passes through unchanged (the drift pin — a role added upstream is
    accepted here), the invalid value resolves to 'system', a container
    value cannot raise and resolves to 'system', and absent config resolves
    to 'system'."""
    for role in MID_CONVERSATION_SYSTEM_ROLES:
        assert _resolve_mid_role(
            {"agent": {"mid_conversation_system_role": role}}
        ) == role
    assert (
        _resolve_mid_role({"agent": {"mid_conversation_system_role": "banana"}})
        == "system"
    )
    assert (
        _resolve_mid_role({"agent": {"mid_conversation_system_role": ["system"]}})
        == "system"
    )
    assert _resolve_mid_role({}) == "system"
    async with _warm_env(agent_cfg={"mid_conversation_system_role": "banana"}) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        # The plugin path, not just the helper: the payload the warm built
        # used the resolved fallback role.
        assert env["client"].chat.await_args.args[0] == conv.build_prompt(
            frozenset(), mid_conversation_system_role="system"
        )
    # No cache_warm warning for the invalid role: the agent owns it.
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


async def test_mid_role_nondefault_reaches_payload():
    """The role is read from config, not hardcoded to the fallback: the warm
    calls build_prompt with the configured role. Payload equality is the
    wrong instrument here — build_prompt returns [system_message, *messages]
    and the role argument has no visible effect on a window without
    mid-conversation content, so a hardcoded "system" survived the equality
    form. The pin observes the call."""
    async with _warm_env(agent_cfg={"mid_conversation_system_role": "user"}) as env:
        conv = _window(env["channel"])
        calls = []
        orig_build = conv.build_prompt

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return orig_build(*args, **kwargs)

        conv.build_prompt = spy
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        assert {"mid_conversation_system_role": "user"} in calls


# --------------------------------------------------------------- attribution


async def test_warm_restores_attribution_in_its_own_context():
    """The finally reset, pinned where it is observable. The tracker's fire
    loop runs in an isolated contextvar context, so an after-advance
    assertion in the test context cannot see the set/reset pair — a direct
    call runs the callback in the test's own context, where a missing reset
    leaves the stage/channel/lease fields behind. The baseline is asserted
    empty before each call too: the captured state must be this warm's own
    set/reset pair, not a leak from an earlier scope."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        assert get_attribution() == {}
        await env["plugin"]._warm_if_pending(CHANNEL)
        assert get_attribution() == {}
    async with _warm_env(warm_fails=True) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        assert get_attribution() == {}
        await env["plugin"]._warm_if_pending(CHANNEL)
        assert get_attribution() == {}
        # The failure was contained: the mark is kept for retry.
        assert CHANNEL in env["plugin"]._pending
