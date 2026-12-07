"""CacheWarmPlugin — warm-on-idle prefill after compaction (corvidae issue #993).

Plugin rework of the core implementation (old head 1b818735,
tests/test_agent_cache_warm.py). Schuyler ruled 2026-12-07: the core is meant
to be lean, and the plugin lives in corvidae-cognition, close to the
functionality it supports.

Design commitments carried over from the core version, plus two changes:

- The marker is now a side-effect observer on resolve_compaction (tryfirst,
  returns None — the resolve grammar says who compacts, hooks.py:1418). It
  records (conversation, len, messages-ref, attempts); the footprint verdict
  (did the window actually shrink or rebind?) is deferred to warm-fire time,
  because the observer runs before the compaction chain mutates the window.
  A truthy return from another handler is irrelevant: the footprint is the
  only verdict (the core version's inline shrink comparison, deferred).
- cache_warm.max_attempts bounds retries per compaction — the cap answers the
  unbounded-retry hold on the core version. Default 3; invalid warns and
  defaults.

Knob cache_warm.after: absent -> enabled at the default period of 300 s;
0 -> disabled; invalid -> warn and use the default (log-and-default, never
raise; the corvidae-dev config pattern).

Warm call shape (unchanged from core): client.chat(messages,
extra_body={"max_tokens": 1}) — prefill only. The client comes from
llm.get_client() with no stage (default chat profile, mirroring how the agent
borrows it), which is what keeps the KV prefix identical to the next real
turn. The flag clears only after a successful warm; a failed warm keeps the
flag and retries on the watch's repeat fire until max_attempts drops it.

Inert before on_start; no watch when after=0 or no client resolves.

Harness: plugin-local — a _FakePM (register/get_plugin), the real IdleTracker
on a FakeClock (install_kernel_clock), a real ContextWindow, and an LLMPlugin
mock. The channel is made quiet with note_activity/note_settled (the kernel
normally feeds these from the agent's turn), then time advances past the
watch period.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, NonCallableMagicMock

from _optional_extras import optional_extra
from corvidae.context import ContextWindow
from corvidae.llm_plugin import LLMPlugin

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.cache_warm import CacheWarmPlugin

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
):
    """CacheWarmPlugin on a _FakePM with the real tracker + FakeClock.

    ``after``/``max_attempts`` go into the cache_warm config section; ABSENT
    leaves the key out. ``warm_fails`` makes every chat call raise.
    ``client_none`` makes llm.get_client() return None. ``agent_cfg`` is the
    ``agent:`` section (the mid_conversation_system_role mirror). ``start=False``
    leaves the plugin unstarted (the inert test).
    """
    pm = _FakePM()
    clock, tracker = install_kernel_clock(pm)
    client = MagicMock()
    if warm_fails:
        client.chat = AsyncMock(side_effect=RuntimeError("warm boom"))
    else:
        client.chat = AsyncMock(return_value=None)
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
        "client": client, "config": config,
    }
    try:
        yield env
    finally:
        await plugin.on_stop()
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


async def test_warm_call_after_compaction_shrink():
    """A compaction that shrinks the window marks the channel; the quiet tick
    past the period issues the prefill-only call, and the flag clears so the
    following tick does not re-warm."""
    async with _warm_env() as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
        call = env["client"].chat.await_args
        # messages rides positionally; generation bound in extra_body.
        assert call.kwargs.get("extra_body") == {"max_tokens": 1}
        messages = call.args[0]
        assert isinstance(messages, list)
        assert len(messages) >= 1
        # build_prompt's first row is the leading system message.
        assert messages[0].get("role") == "system"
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
    not. replace_with_summary always rebinds."""
    async with _warm_env() as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "rebind")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1


async def test_inert_before_start():
    """An observer fire on a plugin that never started does not raise and
    marks nothing (the _pending-None guard), and on_stop stays safe."""
    async with _warm_env(start=False) as env:
        conv = _window()
        channel = SimpleNamespace(id=CHANNEL)
        await env["plugin"].resolve_compaction(
            channel=channel, conversation=conv, max_tokens=1000
        )
        assert env["plugin"]._pending is None
        assert env["plugin"]._watch is None


async def test_zero_disables():
    """after=0: no watch is registered, so even a shrink-marked window never
    warms, and the observer stays unmarked."""
    async with _warm_env(after=0) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        assert env["plugin"]._watch is None
        await env["clock"].advance(DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == 0
        assert CHANNEL not in env["plugin"]._pending


async def test_invalid_after_warns_and_uses_default(caplog):
    """A non-numeric period warns naming the knob and falls back to the
    default period (300 s), never raises."""
    async with _warm_env(after="not-a-number") as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 5)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(10)
        assert env["client"].chat.await_count == 1
    assert "cache_warm.after" in caplog.text


async def test_negative_after_warns_and_uses_default(caplog):
    """A negative period is invalid config: warn naming the knob and fall
    back to the default period — never raise, never silently disable."""
    async with _warm_env(after=-5) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 5)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(10)
        assert env["client"].chat.await_count == 1
    assert "cache_warm.after" in caplog.text


async def test_nan_after_warns_and_uses_default(caplog):
    """NaN is not a finite number: warn and default (the isfinite branch),
    so a YAML .nan cannot silently disable or register a broken period."""
    async with _warm_env(after=float("nan")) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 5)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(10)
        assert env["client"].chat.await_count == 1
    assert "cache_warm.after" in caplog.text


async def test_null_after_warns_and_uses_default(caplog):
    """Present-but-null (YAML ``after:`` with no value) reads as None, not
    absence: warn naming the knob and use the default."""
    async with _warm_env(after=None) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 5)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(10)
        assert env["client"].chat.await_count == 1
    assert "cache_warm.after" in caplog.text


async def test_absent_section_uses_default():
    """No cache_warm section at all: enabled at the default period — the
    timing proves 300 and not some other default."""
    async with _warm_env(after=ABSENT) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(DEFAULT_PERIOD - 5)
        assert env["client"].chat.await_count == 0
        await env["clock"].advance(10)
        assert env["client"].chat.await_count == 1


async def test_failed_warm_retries_then_drops_at_cap(caplog):
    """A warm call that raises keeps the flag up to max_attempts (default 3):
    the callback contains the exception (the tracker's re-arm runs), and the
    cap drops the mark with a warning instead of retrying forever — the
    bound the core version's review hold asked for."""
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


async def test_no_client_stays_inert(caplog):
    """llm.get_client() returning None: warn and register no watch — a warm
    that cannot issue its call stays silent instead of failing per tick."""
    async with _warm_env(client_none=True) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        assert env["plugin"]._watch is None
        await env["clock"].advance(DEFAULT_PERIOD + 5)
        assert env["client"].chat.await_count == 0
    assert "no LLM client" in caplog.text


async def test_mid_role_invalid_warns_and_defaults(caplog):
    """The plugin mirrors the agent's resolution of
    agent.mid_conversation_system_role: an unsupported value warns and falls
    back to 'system' (the public MID_CONVERSATION_SYSTEM_ROLES contract),
    and the warm still issues."""
    async with _warm_env(agent_cfg={"mid_conversation_system_role": "banana"}) as env:
        conv = _window()
        _settle(env)
        await _compact(env, conv, "shrink")
        await env["clock"].advance(WATCH_PERIOD + 5)
        assert env["client"].chat.await_count == 1
    assert "mid_conversation_system_role" in caplog.text