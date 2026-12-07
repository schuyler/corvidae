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
mid-warm keeps its fresh mark — asserted by contents and identity), the
generation identity guard (a stop→restart write-back skips the new dict),
on_stop convergence over an in-flight warm, cancellation propagating rather
than being swallowed, the try boundary (a raising build_prompt is contained),
the zero-cap and mid-role value pins, and the parse-contract pins (huge int
both signs, bools, oversized knobs with the truncating log rendering).

Harness: plugin-local — a _FakePM (register/get_plugin), the real IdleTracker
on a FakeClock (install_kernel_clock), a real ContextWindow, and an LLMPlugin
mock. Parked-warm tests block the fake chat call on an asyncio.Event the
side effect sets on entry, awaited with a generous timeout (polling a call
counter under load CI is a flake source). The channel is made quiet with
note_activity/note_settled (the kernel normally feeds these from the
agent's turn), then time advances past the watch period.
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
        _log_value,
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
    an event) — the two are mutually exclusive; entering with both raises
    (the check runs at enter, not at call).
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


async def _drive_to_quiescence(env, max_rounds=20):
    """Advance until two consecutive advances produce no new chat calls.

    The cap behavior stays pinned without making the retry cadence (re-arm
    timing vs advance width vs boundary-inclusive dispatch) load-bearing on
    arithmetic — pass-4 finding B. Exhaustion is an error, not a return: a
    truncated run that happened to land on the expected total would
    otherwise be indistinguishable from convergence (pass-6 finding).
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
    """The observer marked, the window never changed, and the warm-fire
    drops the mark without calling. The premise assertion between compact
    and advance is what makes this pin the drop path rather than the
    no-mark path — without it the body also passes when the observer never
    marked (pass-6 finding)."""
    async with _warm_env() as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "none")
        # The premise: the mark exists before the fire.
        assert CHANNEL in env["plugin"]._pending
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
        ref_before = conv.messages
        await _compact(env, conv, "rebind")
        # The fixture premise the pin rests on (pass-6 finding): a new list
        # object whose contents still compare equal — `is` distinguishes
        # them, `==` would not.
        assert conv.messages == ref_before
        assert conv.messages is not ref_before
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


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
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        ref_after_shrink = conv.messages
        fire1 = asyncio.create_task(env["clock"].advance(WATCH_PERIOD + 5))
        await asyncio.wait_for(parked.wait(), 10)
        assert calls == 1
        # A second compaction lands while the first warm is in flight.
        await _compact(env, conv, "rebind")
        gate.set()
        await fire1
        # The failed write-back did not clobber the fresh mark: it kept its
        # own generation — the window ref the observer saw at compact time,
        # the length then current, and its own attempt counter (0).
        entry = env["plugin"]._pending.get(CHANNEL)
        assert entry is not None
        assert entry[0] is conv
        assert entry[1] == 2
        assert entry[2] is ref_after_shrink
        assert entry[3] == 0
        # The fresh mark warms on the next fire.
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert calls == 2
        assert CHANNEL not in env["plugin"]._pending
        # The failed warm's write-back no-op'd against the fresh mark, and
        # its warning says so instead of promising a retry of a discarded
        # mark (pass-5 precision fix).
        assert any(
            "newer mark" in r.getMessage()
            for r in caplog.records
            if r.levelno >= logging.WARNING
        )


async def test_writeback_after_restart_skips_new_generation():
    """The identity guard: a warm parked across on_stop → on_start (same
    instance, a fresh _pending dict) must not write its stale mark into the
    new generation. An `is not None` guard sees the fresh dict as writable;
    the identity comparison against the captured _pending generation — the dict the claim came from — skips it, and the new
    generation stays empty."""
    gate = asyncio.Event()
    parked = asyncio.Event()
    calls = 0

    async def slow_chat(messages, **kwargs):
        nonlocal calls
        calls += 1
        parked.set()
        await gate.wait()
        raise RuntimeError("warm boom")

    async with _warm_env(chat_side_effect=slow_chat) as env:
        conv = _window()
        await _compact(env, conv, "shrink")
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        await asyncio.wait_for(parked.wait(), 10)
        # Stop, then start again: a fresh _pending dict and a fresh watch.
        await env["plugin"].on_stop()
        await env["plugin"].on_start(env["config"])
        gate.set()
        # The in-flight callback completes; its failure is contained.
        await fire
        assert calls == 1
        # The stale write-back skipped: the new generation stayed empty.
        assert env["plugin"]._pending == {}


async def test_stop_during_inflight_warm_converges():
    """on_stop while a warm is parked at the chat call: the write-back sees
    the claimed dict is no longer current and stops — no exception replacing
    the contained failure, and no mark resurrected after on_stop. The
    callback is called directly, not through the clock: exceptions that
    escape the plugin propagate to FakeClock, which logs them (idle.py
    _fire), so a fire-task path would pass against a guardless write-back —
    the direct call makes the callback's own exceptions visible."""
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
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        await asyncio.wait_for(parked.wait(), 10)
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
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        fire = asyncio.create_task(env["plugin"]._warm_if_pending(CHANNEL))
        await asyncio.wait_for(parked.wait(), 10)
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
        conv = _window()

        def boom(**kwargs):
            raise RuntimeError("build boom")

        conv.build_prompt = boom
        await _compact(env, conv, "shrink")
        await env["plugin"]._warm_if_pending(CHANNEL)
        assert CHANNEL in env["plugin"]._pending
        assert get_attribution() == {}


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
    cap short-circuits first: warn naming the knob, default period, never
    raise (the parse contract, on the input class that exists to absorb it).
    The huge negative takes the after < 0 branch (int comparisons are exact,
    no conversion) and warns the same way."""
    after, attempts = _parse_warm_config({"cache_warm": {"after": 10**400}})
    assert (after, attempts) == (300.0, 3)
    after2, attempts2 = _parse_warm_config({"cache_warm": {"after": -(10**400)}})
    assert (after2, attempts2) == (300.0, 3)
    assert caplog.text.count("cache_warm.after") == 2


async def test_bool_knobs_warn_and_use_defaults(caplog):
    """bool is an int subclass: after: true / max_attempts: true are
    intended values that did not parse — warn naming each knob and use the
    defaults (True would otherwise arm a 1-second period and a 1-attempt
    cap)."""
    after, attempts = _parse_warm_config(
        {"cache_warm": {"after": True, "max_attempts": True}}
    )
    assert (after, attempts) == (300.0, 3)
    assert "cache_warm.after" in caplog.text
    assert "cache_warm.max_attempts" in caplog.text


async def test_oversized_knobs_warn_and_use_defaults(caplog):
    """The plausibility caps: after=1e13 and max_attempts=10**9 validate as
    types but not as periods/counts — warn and default. A giant int whose
    repr would raise inside logging's record formatting (10**5000, beyond
    sys.get_int_max_str_digits) still warns: the record carries the
    bit_length instead of dying in handleError."""
    after, attempts = _parse_warm_config({"cache_warm": {"after": 1e13}})
    assert (after, attempts) == (300.0, 3)
    assert "cache_warm.after" in caplog.text
    caplog.clear()
    after, attempts = _parse_warm_config({"cache_warm": {"max_attempts": 10**9}})
    assert (after, attempts) == (300.0, 3)
    assert "cache_warm.max_attempts" in caplog.text
    caplog.clear()
    after, attempts = _parse_warm_config({"cache_warm": {"max_attempts": 10**5000}})
    assert (after, attempts) == (300.0, 3)
    assert "cache_warm.max_attempts" in caplog.text
    assert "<int with" in caplog.text  # the truncation rendered, not a lost record
    caplog.clear()
    # A container holding a giant int: repr recurses and raises the same
    # ValueError inside formatting — the warning collapses to a summary.
    after, attempts = _parse_warm_config({"cache_warm": {"after": [10**5000]}})
    assert (after, attempts) == (300.0, 3)
    assert "unrenderable" in caplog.text
    # Boundary intent: exactly the caps are accepted, silently.
    caplog.clear()
    assert _parse_warm_config(
        {"cache_warm": {"after": 1e12, "max_attempts": 1000}}
    ) == (1e12, 1000)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_log_value_absorbs_recursion_error():
    """The probe absorbs any Exception subclass from rendering (pass-7
    bound); drive it with the class the docstring names for deep structures.
    The instrument is a raiser, not a genuinely deep list: a 2000-deep
    container's repr does not raise RecursionError on this interpreter
    (C-level repr recursion is no longer counted — measured while writing
    this test, which failed on the deep-list premise), so the depth path
    is interpreter-dependent and a __repr__ that raises is the
    deterministic witness."""
    class _DeepRaiser:
        def __repr__(self):
            raise RecursionError("simulated depth blowup")

    out = _log_value([_DeepRaiser()])
    assert out.startswith("<list")
    assert "unrenderable" in out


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
        # First fire: attempt 1, flag kept.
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
        total = await _drive_to_quiescence(env)
        assert total == 3
        assert CHANNEL not in env["plugin"]._pending
    # The parse warning's own phrase — the drop warning does not name the
    # knob, so a later record cannot satisfy this (pass-4 finding A).
    assert "is not a positive integer" in caplog.text


async def test_zero_max_attempts_warns_and_uses_default(caplog):
    """max_attempts=0 is invalid, not a disable: a cap of zero would turn
    the attempt knob into a second off-switch. Warn naming the knob, fall
    back to the default cap (behaviorally: 3 fires, then dropped)."""
    async with _warm_env(warm_fails=True, max_attempts=0) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        total = await _drive_to_quiescence(env)
        assert total == 3
        assert CHANNEL not in env["plugin"]._pending
    # The parse warning's own phrase (pass-4 finding A).
    assert "is not a positive integer" in caplog.text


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
        # Nothing armed: a quiet tick past the default period finds nothing
        # to fire and issues no call.
        await env["clock"].advance(DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == 0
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
        # The plugin path, not just the helper: the payload the warm built
        # used the resolved fallback role.
        assert env["client"].chat.await_args.args[0] == conv.build_prompt(
            mid_conversation_system_role="system"
        )
    named = [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and "banana" in r.getMessage()
    ]
    assert named, "no warning naming the offending role value"


async def test_mid_role_nondefault_reaches_payload():
    """The role is read from config, not hardcoded to the fallback: the warm
    calls build_prompt with the configured role. Payload equality is the
    wrong instrument here — build_prompt returns [system_message, *messages]
    and the role argument has no visible effect on a window without
    mid-conversation content, so a hardcoded "system" survived the equality
    form (mutant run, pass-5 pin first attempt). The pin observes the call."""
    async with _warm_env(agent_cfg={"mid_conversation_system_role": "user"}) as env:
        conv = _window()
        calls = []
        orig_build = conv.build_prompt

        def spy(**kwargs):
            calls.append(kwargs)
            return orig_build(**kwargs)

        conv.build_prompt = spy
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        assert {"mid_conversation_system_role": "user"} in calls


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
