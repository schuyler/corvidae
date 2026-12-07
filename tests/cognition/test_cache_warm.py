"""CacheWarmPlugin — warm-on-idle prefill after compaction (corvidae issue #993).

Plugin rework of the core implementation (old head 1b818735,
tests/test_agent_cache_warm.py). Schuyler ruled 2026-12-07: the core is meant
to be lean, and the plugin lives in corvidae-cognition, close to the
functionality it supports.

Design commitments carried over from the core version, plus the review-pass
additions (2026-12-07): the marker is a side-effect observer on
resolve_compaction (tryfirst, returns None — the resolve grammar says who
compacts, hooks.py:1418) recording (conversation, len, messages-ref,
attempts); the footprint verdict (shrink or rebind) is deferred to warm-fire
time; cache_warm.max_attempts bounds retries per compaction (the bound the
core version's review hold asked for); cache_warm.after keeps the core's
absent/zero/invalid knob semantics.

Pins beyond call counts, per the reviews: exact call shape (messages
positional, extra_body the only kwarg), payload provenance (the warm's
messages equal what the live window builds now — late-build, same
mid-role resolution), attribution during the call (stage, channel_id,
lease_key) and its restoration in the callback's own context, the client
borrow with no stage, a negative control on config warnings, the timing band
around the default period, the claim/setdefault race (a compaction landing
mid-warm keeps its fresh mark), on_stop convergence over an in-flight warm,
cancellation propagating rather than being swallowed, the zero-cap and
mid-role value pins, and the huge-int parse (OverflowError before the
magnitude cap).

Harness: plugin-local — a _FakePM (register/get_plugin), the real IdleTracker
on a FakeClock (install_kernel_clock), a real ContextWindow, and an LLMPlugin
mock. The channel is made quiet with note_activity/note_settled (the kernel
normally feeds these from the agent's turn), then time advances past the
watch period.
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
        CacheWarmPlugin,
        _parse_warm_config,
        _resolve_mid_role,
    )

from fake_clock import install_kernel_clock

DEFAULT_PERIOD = 300
WATCH_PERIOD = 10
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


def _window():
    """A real ContextWindow with a system prompt and three plain rows."""
    conv = ContextWindow(CHANNEL)
    conv.system_prompt = "You are a test agent."
    conv.messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "second"},
    ]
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
    an event) — the two are mutually exclusive and setting both raises.
    ``capture`` is a list the chat side effect appends ``get_attribution()``
    to, per call. ``client_none`` makes llm.get_client() return None.
    ``agent_cfg`` is the ``agent:`` section (the mid_conversation_system_role
    mirror). ``start=False`` leaves the plugin unstarted (the inert test).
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
    await plugin.on_init(pm, config)
    if start:
        await plugin.on_start(config)

    env = {
        "plugin": plugin, "pm": pm, "clock": clock, "tracker": tracker,
        "client": client, "llm": llm, "config": config,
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
    harness pushes them by hand (idle.py note_activity/note_settled).
    """
    env["tracker"].note_activity(CHANNEL)
    env["tracker"].note_settled(CHANNEL)


async def _compact(env, conv, kind):
    """Dispatch resolve_compaction to the plugin's observer as the kernel
    would (kwargs and all), then apply the compaction's footprint to the
    window: ``shrink`` drops a row, ``rebind`` rebinds the list to a copy,
    ``none`` leaves it untouched. The observer runs first, like tryfirst in
    the real chain."""
    plugin = env["plugin"]
    channel = SimpleNamespace(id=CHANNEL)
    await plugin.resolve_compaction(
        channel=channel, conversation=conv, max_tokens=1000
    )
    if kind == "shrink":
        conv.messages.pop(0)
    elif kind == "rebind":
        conv.messages = list(conv.messages)


async def _park_fire(env, chat_side_effect_calls, want=1):
    """Start a fire task and wait until the parked chat call has been entered
    ``want`` times. Returns the task. The wait loop polls the call counter
    rather than sleeping a fixed amount: the fire runs inside the tracker's
    dispatch, and the counter is the only honest signal it got there."""
    fire = asyncio.create_task(env["clock"].advance(WATCH_PERIOD + 5))
    for _ in range(200):
        await asyncio.sleep(0.005)
        if chat_side_effect_calls() >= want:
            return fire
    raise AssertionError("the fire never reached the parked chat call")


async def test_warm_call_after_compaction_shrink(caplog):
    """A compaction that shrinks the window marks the channel; the quiet tick
    past the period issues the prefill-only call, and the flag clears so the
    following tick does not re-warm. This test carries the shape pins: exact
    kwargs, payload provenance, attribution during and after the call, the
    no-stage client borrow, and the negative control on config warnings."""
    capture = []
    async with _warm_env(capture=capture) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        call = env["client"].chat.await_args
        # Exact call shape: messages positional; extra_body the only kwarg.
        assert set(call.kwargs) == {"extra_body"}
        assert call.kwargs.get("extra_body") == {"max_tokens": 1}
        # Payload provenance: the warm's messages are exactly what the live
        # window builds now — late-build, same mid-role resolution the turn
        # uses, nothing stale.
        assert call.args[0] == conv.build_prompt(
            mid_conversation_system_role="system"
        )
        # The warm left the conversation history untouched (post-shrink: 2).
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
        # The successful warm popped the pending flag itself.
        assert CHANNEL not in env["plugin"]._pending
        # Flag cleared: the repeat re-arm fires but finds nothing pending.
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


async def test_no_warm_without_compaction():
    """No observer fire means no mark: quiet ticks past the period issue no
    warm call."""
    async with _warm_env() as env:
        _settle(env)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0


async def test_mark_dropped_when_window_unchanged():
    """The observer marked, but the window never changed: the warm-fire drops
    the mark without calling. This is the core version's truthy-return test
    in deferred form — a truthy return from another handler must not warm,
    because the footprint is the only verdict."""
    async with _warm_env() as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "none")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert CHANNEL not in env["plugin"]._pending
        # Dropped: later ticks stay quiet.
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 0


async def test_rebind_same_length_warms():
    """A net-zero compaction rewrite (rebind, same row count) still warms:
    the identity clause catches the rebind where a length comparison would
    not. replace_with_summary always rebinds. The fixture keeps the rows
    content-equal, so an ==-based identity check would treat this as
    unchanged and fail here — the pin is on `is`, not `==`."""
    async with _warm_env() as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "rebind")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


async def test_compaction_during_inflight_warm_keeps_newer_mark():
    """The claim/setdefault race: a compaction landing while a warm is in
    flight installs a fresh mark; the failed warm's write-back must not
    clobber it (the fresh mark keeps its own attempt counter), and the fresh
    mark still warms on the next fire. The warm is parked inside the chat
    call (the gate), so the compaction genuinely interleaves — a fire-and-
    compare sequence would pass against an overwrite implementation."""
    gate = asyncio.Event()
    calls = 0

    async def slow_chat(messages, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            await gate.wait()
            raise RuntimeError("warm boom")

    async with _warm_env(chat_side_effect=slow_chat) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        fire1 = await _park_fire(env, lambda: calls)
        assert calls == 1
        # A second compaction lands while the first warm is in flight.
        await _compact(env, conv, "rebind")
        gate.set()
        await fire1
        # The failed write-back did not clobber the fresh mark: it keeps its
        # own generation (attempts 0), not the in-flight warm's counter.
        entry = env["plugin"]._pending.get(CHANNEL)
        assert entry is not None
        assert entry[3] == 0
        # Attribution is clean after the contained failure.
        assert get_attribution() == {}
        # The fresh mark warms on the next fire.
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert calls == 2
        assert CHANNEL not in env["plugin"]._pending


async def test_stop_during_inflight_warm_converges():
    """on_stop while a warm is parked at the chat call: the write-back guard
    sees _pending None and stops — no AttributeError replacing the contained
    failure, and no mark resurrected after on_stop. The callback is called
    directly, not through the clock: exceptions that escape the plugin
    propagate to FakeClock, which logs them (idle.py _fire), so a fire-task
    path would pass against a guardless write-back — the direct call makes
    the callback's own exceptions visible."""
    gate = asyncio.Event()
    calls = 0

    async def parked_chat(messages, **kwargs):
        nonlocal calls
        calls += 1
        await gate.wait()
        raise RuntimeError("warm boom")

    async with _warm_env(chat_side_effect=parked_chat) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        for _ in range(200):
            await asyncio.sleep(0.005)
            if calls == 1:
                break
        assert calls == 1
        # Teardown happens mid-warm: the watch is cancelled and _pending
        # goes None while the callback is suspended at the gate.
        await env["plugin"].on_stop()
        gate.set()
        # The in-flight callback completes: its failure is contained and its
        # write-back skips the None map — awaiting the task must not raise.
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
    calls = 0

    async def parked_chat(messages, **kwargs):
        nonlocal calls
        calls += 1
        await gate.wait()
        return None

    async with _warm_env(chat_side_effect=parked_chat) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        for _ in range(200):
            await asyncio.sleep(0.005)
            if calls == 1:
                break
        assert calls == 1
        fire.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fire
        # The mark was claimed (popped) at fire; a contained cancellation
        # leaves no write-back behind.
        assert env["plugin"]._pending == {}


async def test_inert_before_start():
    """An observer fire on a plugin that never started does not raise and
    marks nothing (the guard is None-state and watch-based), and on_stop
    stays safe — the harness teardown calls it."""
    async with _warm_env(start=False) as env:
        conv = _window()
        channel = SimpleNamespace(id=CHANNEL)
        await env["plugin"].resolve_compaction(
            channel=channel, conversation=conv, max_tokens=1000
        )
        assert env["plugin"]._pending is None
        assert env["plugin"]._watch is None


async def test_zero_disables():
    """after=0: no watch is registered and _pending stays None — the state
    model is two-valued (None = not marking, dict = marking), so nothing can
    fire and nothing accumulates."""
    async with _warm_env(after=0) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        assert env["plugin"]._watch is None
        assert env["plugin"]._pending is None
        await env["clock"].advance(DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == 0


async def test_invalid_after_warns_and_uses_default(caplog):
    """A non-numeric period warns naming the knob and falls back to the
    default period (300 s), never raises. The advance band (299, 301] pins
    the fallback to the default within a tick."""
    async with _warm_env(after="not-a-number") as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 1)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(2)
        assert env["client"].chat.await_count == 1
    assert "cache_warm.after" in caplog.text


async def test_negative_after_warns_and_uses_default(caplog):
    """A negative period is invalid config: warn naming the knob and fall
    back to the default period — never raise, never silently disable."""
    async with _warm_env(after=-5) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 1)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(2)
        assert env["client"].chat.await_count == 1
    assert "cache_warm.after" in caplog.text


async def test_nan_after_warns_and_uses_default(caplog):
    """NaN is not a finite number: warn and default (the isfinite branch),
    so a YAML .nan cannot silently disable or register a broken period."""
    async with _warm_env(after=float("nan")) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 1)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(2)
        assert env["client"].chat.await_count == 1
    assert "cache_warm.after" in caplog.text


async def test_huge_int_after_warns_and_uses_default(caplog):
    """A YAML giant integer reaches math.isfinite's float conversion, which
    raises OverflowError on an int too large for a double — the magnitude
    cap fires first: warn naming the knob, default period, never raise (the
    parse contract, on the input class that exists to absorb it)."""
    after, attempts = _parse_warm_config({"cache_warm": {"after": 10**400}})
    assert (after, attempts) == (300.0, 3)
    assert "cache_warm.after" in caplog.text


async def test_null_after_warns_and_uses_default(caplog):
    """Present-but-null (YAML ``after:`` with no value) reads as None, not
    absence: warn naming the knob and use the default. (The section-level
    null is the exception: a bare ``cache_warm:`` reads as absent — the
    docstring records the decision.)"""
    async with _warm_env(after=None) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 1)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(2)
        assert env["client"].chat.await_count == 1
    assert "cache_warm.after" in caplog.text


async def test_absent_section_uses_default():
    """No cache_warm section at all: enabled at the default period — the
    timing band proves 300 (within a tick) and not some other default."""
    async with _warm_env(after=ABSENT) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 1)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(2)
        assert env["client"].chat.await_count == 1


async def test_failed_warm_retries_then_drops_at_cap(caplog):
    """A warm call that raises keeps the flag up to max_attempts (default 3):
    the callback contains the exception (the tracker's re-arm runs), and the
    cap drops the mark with a warning instead of retrying forever — the
    bound the core version's review hold asked for. The fires are driven by
    the real IdleTracker's repeat re-arm, not by calling the callback
    directly."""
    async with _warm_env(warm_fails=True) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        clock = env["clock"]
        # repeat defaults to the period: the first advance fires once
        # (attempt 1, flag kept).
        await clock.advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        assert CHANNEL in env["plugin"]._pending
        # The second window covers two more fires: attempt 2 keeps, attempt
        # 3 reaches the cap and drops the mark.
        await clock.advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 3
        assert CHANNEL not in env["plugin"]._pending
        # Attribution baseline restored after the contained failures.
        assert get_attribution() == {}
        # Dropped: no further calls.
        await clock.advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 3
    assert "dropping" in caplog.text


async def test_max_attempts_one_drops_after_first_failure():
    """max_attempts=1: the first failure drops the mark — one call, ever."""
    async with _warm_env(warm_fails=True, max_attempts=1) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        assert CHANNEL not in env["plugin"]._pending
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


async def test_invalid_max_attempts_warns_and_uses_default(caplog):
    """A non-int max_attempts warns naming the knob and falls back to the
    default cap of 3 (proven behaviorally: 3 fires, then dropped)."""
    async with _warm_env(warm_fails=True, max_attempts="lots") as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(WATCH_PERIOD + 5)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 3
        assert CHANNEL not in env["plugin"]._pending
    assert "cache_warm.max_attempts" in caplog.text


async def test_zero_max_attempts_warns_and_uses_default(caplog):
    """max_attempts=0 is invalid, not a disable: a cap of zero would turn
    the attempt knob into a second off-switch. Warn naming the knob, fall
    back to the default cap (behaviorally: 3 fires, then dropped)."""
    async with _warm_env(warm_fails=True, max_attempts=0) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(WATCH_PERIOD + 5)
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 3
        assert CHANNEL not in env["plugin"]._pending
    assert "cache_warm.max_attempts" in caplog.text


async def test_no_client_stays_inert(caplog):
    """llm.get_client() returning None: warn and register no watch — the
    contract is non-registration (nothing armed, nothing can fire), and
    _pending stays None: an inert start marks nothing."""
    async with _warm_env(client_none=True) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        assert env["plugin"]._watch is None
        assert env["plugin"]._pending is None
    assert "no LLM client" in caplog.text


async def test_mid_role_invalid_warns_and_defaults(caplog):
    """The plugin mirrors the agent's resolution of
    agent.mid_conversation_system_role: an unsupported value warns naming
    the offending value and falls back to 'system' (the public
    MID_CONVERSATION_SYSTEM_ROLES contract), and the warm still issues. The
    value pins are direct: every public role passes through unchanged (the
    drift pin — a role added upstream is accepted here), the invalid value
    resolves to 'system', and absent config resolves to 'system'."""
    for role in MID_CONVERSATION_SYSTEM_ROLES:
        assert _resolve_mid_role(
            {"agent": {"mid_conversation_system_role": role}}
        ) == role
    assert (
        _resolve_mid_role({"agent": {"mid_conversation_system_role": "banana"}})
        == "system"
    )
    assert _resolve_mid_role({}) == "system"
    async with _warm_env(agent_cfg={"mid_conversation_system_role": "banana"}) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
    named = [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and "banana" in r.getMessage()
    ]
    assert named, "no warning naming the offending role value"


async def test_warm_restores_attribution_in_its_own_context():
    """The finally reset, pinned where it is observable. The tracker's fire
    loop runs in an isolated contextvar context, so an after-advance
    assertion in the test context cannot see the set/reset pair — a direct
    call runs the callback in the test's own context, where a missing reset
    leaves the stage/channel/lease fields behind. The baseline is asserted
    empty before each call too: the captured state must be this warm's own
    set/reset pair, not a leak from an earlier scope."""
    async with _warm_env() as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        assert get_attribution() == {}
        await env["plugin"]._warm_if_pending(CHANNEL)
        assert get_attribution() == {}
    async with _warm_env(warm_fails=True) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        assert get_attribution() == {}
        await env["plugin"]._warm_if_pending(CHANNEL)
        assert get_attribution() == {}
        # The failure was contained: the mark is kept for retry.
        assert CHANNEL in env["plugin"]._pending
