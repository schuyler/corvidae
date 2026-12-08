"""Tests for CacheWarmPlugin — warm-on-idle prefill after compaction (#993).

The fixtures mirror the kernel's seams: the compaction fixture applies the
kernel's real ``replace_with_summary`` and then fires ``on_compaction`` in
the compactor's order; activity rows go through the real
``ContextWindow.append``; the idle harness drives the real ``IdleTracker``
on a fake clock; the chat double records kwargs so payload parity is
pin-able.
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
from corvidae.tool_collection import ToolCollectionPlugin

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
    """Minimal plugin manager: register(name=...) + get_plugin."""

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

    ``after``/``max_attempts`` go into the cache_warm config section;
    ABSENT leaves the key out. ``warm_fails`` makes every chat call raise;
    ``chat_side_effect`` replaces the chat behavior (the race tests block
    on an event) — the two are mutually exclusive. ``capture`` appends
    ``get_attribution()`` per call. ``client_none`` makes llm.get_client()
    return None. ``agent_cfg`` is the ``agent:`` section. ``start=False``
    leaves the plugin unstarted.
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
    # The tool registry the warm's staleness guard reads — a declared
    # dependency resolved at start; generation 0 matches _window's view,
    # the staleness test moves it.
    tools = NonCallableMagicMock(spec=ToolCollectionPlugin)
    tools.generation = 0
    pm.register(tools, name="tools")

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
        "client": client, "llm": llm, "tools": tools,
        "config": config, "channel": channel,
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
    """Make CHANNEL tracked and quiet, arming the watch at settle + period."""
    env["tracker"].note_activity(CHANNEL)
    env["tracker"].note_settled(CHANNEL)


async def _compact(env, conv, retain_count=1):
    """Run the compaction seams in the kernel's order: the kernel's real
    ``replace_with_summary``, then the ``on_compaction`` broadcast the
    compactor fires after a successful replace."""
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
    """Advance until two consecutive advances produce no new chat calls;
    the returned total is the contract, the cadence arithmetic is not.
    Exhaustion is an error, not a return."""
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
    """The happy path: a compaction marks the channel; the quiet tick past
    the period issues the prefill-only call; the mark clears so the next
    tick does not re-warm."""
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
        # The warm left the conversation history untouched.
        assert len(conv.messages) == 2
        # Attribution during the call: stage, channel, lease key.
        assert capture == [
            {"stage": "cache_warm", "channel_id": CHANNEL, "lease_key": CHANNEL}
        ]
        # Attribution baseline restored after the call (the finally reset).
        assert get_attribution() == {}
        # The client borrow took no stage (default profile, as the agent's).
        env["llm"].get_client.assert_called_once_with()
        # No warning on the default valid path.
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        # The successful warm popped its mark itself; the repeat re-arm
        # fires but finds nothing pending.
        assert CHANNEL not in env["plugin"]._pending
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


async def test_warm_payload_matches_turn_construction():
    """The parity pin: with a tool view and pending ids, the warm's call
    carries the same tools schemas and the same build_prompt arguments the
    turn path uses, so the rendered prefix matches and the server's cache
    is reused rather than replaced."""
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
    """The regression pin for the warm-after-every-turn failure: rows and
    quiet ticks with no compaction mark nothing and fire nothing."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.append({"role": "user", "content": "hi"})
        conv.append({"role": "assistant", "content": "reply"})
        # The production turn path fires the resolve_compaction chain on
        # every turn; the pre-fix design marked through it. Drive the seam
        # so this pin is not vacuous against that design — the shipped
        # plugin has no such method, so the branch normally never runs.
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
    with after=6, five quiet seconds do not fire and the next three do."""
    async with _warm_env(after=6) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        await env["clock"].advance(5)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(3)
        assert env["client"].chat.await_count == 1


async def test_warm_skips_when_tool_view_absent_or_stale():
    """The turn resolves the view through the agent (builds when absent,
    re-narrows when the registry moved), so a warm on a divergent view
    would spend a prefill the next turn cannot reuse: skip, and the
    claimed mark dies with the skip."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        conv.tool_view = None
        _settle(env)
        await _compact(env, conv)
        # The marking control: without it a plugin that never marks would
        # pass this phase vacuously.
        assert CHANNEL in env["plugin"]._pending
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert env["plugin"]._pending == {}
        # The registry moved since the view was built.
        conv.tool_view = SimpleNamespace(schemas=[{"name": "old_tool"}], generation=7)
        env["tools"].generation = 8
        await _compact(env, conv)
        assert CHANNEL in env["plugin"]._pending
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert env["plugin"]._pending == {}


async def test_torn_down_channel_drops_mark():
    """A channel torn down between mark and fire drops its mark without a
    call and without raising — the window no longer exists to warm."""
    async with _warm_env() as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        assert CHANNEL in env["plugin"]._pending
        env["channel"].conversation = None
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert CHANNEL not in env["plugin"]._pending


def test_marking_lives_on_the_post_replace_hook():
    """The mark hangs on on_compaction — the broadcast the kernel fires
    after replace_with_summary succeeded — and not on before_compaction:
    a replace that fails must not be able to leave a mark on the
    unchanged window."""
    assert hasattr(CacheWarmPlugin, "on_compaction")
    assert not hasattr(CacheWarmPlugin, "before_compaction")


# ------------------------------------------------------------------ races


async def test_compaction_during_inflight_warm_keeps_newer_mark():
    """The claim/setdefault race: a compaction landing while a warm is in
    flight installs a fresh mark; the failed warm's write-back must not
    clobber it, and the fresh mark still warms on the next fire. The warm
    is parked inside the chat call, so the compaction genuinely
    interleaves."""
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
        # carries the fresh attempt counter (0), installed by the second
        # on_compaction.
        entry = env["plugin"]._pending.get(CHANNEL)
        assert entry is not None
        assert entry[1] == 0
        # The fresh mark warms on the next fire.
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert calls == 2
        assert CHANNEL not in env["plugin"]._pending


async def test_teardown_during_inflight_warm_converges():
    """on_stop while a warm is parked at the chat call: the failure stays
    contained, no mark is resurrected (``_pending`` goes None), and a mark
    claimed before a stop→restart cycle is never written into the new
    generation's dict. The callback is called directly — the clock layer
    logs escaping exceptions, which would let a guardless write-back pass
    a fire-task path."""
    phase = {"n": 0}
    gates = [asyncio.Event(), asyncio.Event()]
    parkeds = [asyncio.Event(), asyncio.Event()]
    calls = 0

    async def parked_chat(messages, **kwargs):
        nonlocal calls
        i = phase["n"]
        calls += 1
        parkeds[i].set()
        await gates[i].wait()
        raise RuntimeError("warm boom")

    async with _warm_env(chat_side_effect=parked_chat) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        await asyncio.wait_for(parkeds[0].wait(), PARK_TIMEOUT)
        assert calls == 1
        # Teardown happens mid-warm: the watch is cancelled and _pending
        # goes None while the callback is suspended at the gate.
        await env["plugin"].on_stop()
        assert env["plugin"]._pending is None
        gates[0].set()
        # The in-flight callback completes: its failure is contained and
        # its write-back skips the dropped dict — awaiting must not raise.
        await fire
        assert calls == 1
        assert env["plugin"]._pending is None
        # A restart claims a new generation's dict; a mark claimed and
        # then torn down across a second cycle is never written into the
        # generation that follows.
        phase["n"] = 1
        await env["plugin"].on_start(env["config"])
        await _compact(env, conv)
        fire2 = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        await asyncio.wait_for(parkeds[1].wait(), PARK_TIMEOUT)
        assert calls == 2
        await env["plugin"].on_stop()
        await env["plugin"].on_start(env["config"])
        gates[1].set()
        await fire2
        assert env["plugin"]._pending == {}


async def test_cancellation_propagates_not_swallowed():
    """except Exception does not catch CancelledError: cancelling a warm
    mid-call propagates (on_stop's cancel path relies on it) rather than
    swallowing it into a contained failure — and a swallow would re-add
    the claimed mark via the retry write-back."""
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
    failure — the mark is kept for retry and attribution stays clean."""
    async with _warm_env() as env:
        conv = _window(env["channel"])

        def boom(*args, **kwargs):
            raise RuntimeError("build boom")

        conv.build_prompt = boom
        await _compact(env, conv)
        await env["plugin"]._warm_if_pending(CHANNEL)
        assert CHANNEL in env["plugin"]._pending
        assert get_attribution() == {}


# ------------------------------------------------------------- inert modes


async def test_inert_before_start():
    """An on_compaction fire on a plugin that never started does not raise
    and marks nothing, and on_stop stays safe — the harness teardown calls
    it."""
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
    """after=0: no watch is registered and _pending stays None — nothing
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
    """llm.get_client() returning None: warn and register no watch — an
    inert start marks nothing and can never fire."""
    async with _warm_env(client_none=True) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        assert env["plugin"]._watch is None
        assert env["plugin"]._pending is None
        await env["clock"].advance(DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == 0
    assert caplog.records  # warned at start, not silent


# ------------------------------------------------------------- config parse


def test_absent_and_null_sections_use_defaults(caplog):
    """No cache_warm section, or a bare ``cache_warm:`` key (YAML null):
    defaults and no warning — absence is the normal state, and a null
    section is the friendly spelling of "no configuration"."""
    for config in ({}, {"cache_warm": None}):
        with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
            after, attempts = _parse_warm_config(config)
        assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
        assert not caplog.records


@pytest.mark.parametrize(
    "section, warned, not_echoed",
    [
        ({"after": "banana"}, ("after",), "banana"),
        ({"after": -5}, ("after",), None),
        ({"after": float("nan")}, ("after",), None),
        ({"after": float("inf")}, ("after",), None),
        ({"after": None}, ("after",), None),
        (
            {"after": False, "max_attempts": True},
            ("after", "max_attempts"),
            None,
        ),
        (
            {"after": 10**400, "max_attempts": 10**400},
            ("after", "max_attempts"),
            None,
        ),
        ({"after": 1e13}, ("after",), None),
        ({"max_attempts": 1001}, ("max_attempts",), None),
        ({"max_attempts": "lots"}, ("max_attempts",), None),
        ({"max_attempts": 0}, ("max_attempts",), None),
    ],
)
def test_invalid_values_warn_and_use_default(section, warned, not_echoed, caplog):
    """Every invalid knob value warns naming its knob and falls back to the
    default — never raises, never silently accepts (a bool ``after`` would
    otherwise disable silently, a giant YAML integer would otherwise
    OverflowError the conversion). The warning does not echo the value."""
    with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
        after, attempts = _parse_warm_config({"cache_warm": section})
    assert (after, attempts) == (DEFAULT_AFTER, DEFAULT_MAX_ATTEMPTS)
    for knob in warned:
        assert f"cache_warm.{knob} is invalid" in caplog.text
    if not_echoed is not None:
        assert not_echoed not in caplog.text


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


# ----------------------------------------------------------------- reload


async def test_config_reload_rereads_cap_and_leaves_period(caplog):
    """A reload lands max_attempts live (the first failure drops the mark)
    and leaves the armed period untouched; an invalid ``after`` at reload
    is not re-warned — validity is warned at start, and the watcher's
    restart-only warning covers a changed value."""
    async with _warm_env(warm_fails=True) as env:
        conv = _window(env["channel"])
        _settle(env)
        await env["plugin"].on_config_reload(
            {"cache_warm": {"after": 999, "max_attempts": 1}}
        )
        # The restart-only period is not reassigned: the armed watch keeps
        # WATCH_PERIOD even though the payload carried 999.
        assert env["plugin"]._after == WATCH_PERIOD
        await _compact(env, conv)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        assert CHANNEL not in env["plugin"]._pending
        # A second reload with an invalid period: silent, and the armed
        # period unchanged.
        before = len(caplog.records)
        await env["plugin"].on_config_reload({"cache_warm": {"after": "banana"}})
        assert len(caplog.records) == before
        assert env["plugin"]._after == WATCH_PERIOD


async def test_config_reload_reborrows_client(caplog):
    """A reload re-borrows the client: a replacement hands the next warm to
    it; a None get_client() keeps the borrowed client working (with a
    warning) rather than going inert mid-flight."""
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
    # A reload whose get_client() returns None keeps the previous client.
    async with _warm_env() as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        env["llm"].get_client.return_value = None
        with caplog.at_level(logging.WARNING, logger="corvidae.cache_warm"):
            await env["plugin"].on_config_reload(env["config"])
        assert caplog.records  # warned, not silent
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


# --------------------------------------------------------------- retry cap


@pytest.mark.parametrize(
    "attempts_kw, expected_fires, expected_warnings",
    [
        pytest.param({}, 3, 3, id="default-cap"),
        pytest.param({"max_attempts": 1}, 1, 1, id="single-attempt"),
        pytest.param({"max_attempts": "lots"}, 3, 4, id="invalid-falls-back"),
        pytest.param({"max_attempts": 0}, 3, 4, id="zero-falls-back"),
    ],
)
async def test_failed_warm_retries_then_drops_at_cap(
    attempts_kw, expected_fires, expected_warnings, caplog
):
    """A failing warm retries on the watch's repeat fires until the cap
    drops the mark — a bounded cost instead of a full-window prefill every
    period. An invalid or zero cap falls back to the default; warnings are
    bounded — one per failed fire, plus the parse warning for an invalid
    knob."""
    async with _warm_env(warm_fails=True, **attempts_kw) as env:
        conv = _window(env["channel"])
        _settle(env)
        await _compact(env, conv)
        total = await _drive_to_quiescence(env)
        assert total == expected_fires
        assert CHANNEL not in env["plugin"]._pending
        # Attribution baseline restored after the contained failures — the
        # fires run inline in the test task, so the reset is observable.
        assert get_attribution() == {}
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    # The last fire warning is the cap warning, which carries the drop;
    # the drop itself is pinned by the state assertion above.
    assert len(warnings) == expected_warnings


# ----------------------------------------------------------------- mid role


async def test_mid_role_invalid_falls_back_silently(caplog):
    """The plugin mirrors the agent's resolution of
    agent.mid_conversation_system_role so the warm payload falls back the
    same way the turn's does — silently, because the agent owns the key
    and already warns. Every public role passes through unchanged (the
    drift pin), invalid and container values resolve to 'system', and the
    plugin path builds the payload with the resolved role."""
    for role in MID_CONVERSATION_SYSTEM_ROLES:
        assert (
            _resolve_mid_role(
                {"agent": {"mid_conversation_system_role": role}}
            )
            == role
        )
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
    """The role is read from config, not hardcoded to the fallback: the
    warm calls build_prompt with the configured role. Payload equality is
    the wrong instrument — the role argument has no visible effect on a
    window without mid-conversation content — so the pin observes the
    call."""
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
    """The finally reset, pinned where it is observable: the tracker's fire
    loop runs in an isolated contextvar context, so a direct call — which
    runs the callback in the test's own context — is where a missing reset
    leaves the stage/channel/lease fields behind. Success and contained
    failure both restore the baseline."""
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
