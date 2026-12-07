"""CacheWarmPlugin — warm-on-idle prefill after compaction (issue #993).

When a channel's conversation window changes under compaction — it shrinks,
or ``replace_with_summary`` rebinds it — the next real turn pays a
full-window prefill before the first generated token. The plugin marks the
channel at the compaction boundary and, once the channel has been quiet for
``cache_warm.after`` seconds, issues a prefill-only call: the payload the
next turn would build, generation capped to one token, so the provider's KV
cache is warm when the turn arrives.

Payload fidelity is the point. The warm call is byte-identical to the real
turn's: ``build_prompt`` on the marked window object — built late, at fire
time — with the same ``mid_conversation_system_role`` resolution the agent
applies (the public ``MID_CONVERSATION_SYSTEM_ROLES`` contract), a client
from ``llm.get_client()`` with no stage (the default chat profile, the same
borrow the agent makes), and ``extra_body={"max_tokens": 1}`` under the
channel's ``lease_scope``. A warm whose payload differed would reap little
or none of the cache it exists for. The kernel creates ``channel.
conversation`` once (lazy init under ``conversation is None``, agent.py) and
never rebinds it to a different object, so the marked object stays the
channel's window.

Marker design: a side-effect observer on ``resolve_compaction`` (tryfirst;
returns None — the resolve grammar says who compacts, and the hook's own
docstring prescribes this shape). It records
``(conversation, len, messages-ref, attempts)`` before the chain mutates
the window; the footprint verdict — did the window actually shrink or
rebind? — is made at warm-fire time, so a boundary that left the window
unchanged is dropped without a call. The mark is single-slot per channel:
a later compaction supersedes an earlier unwarmed one.

The verdict is an optimization gate, not a correctness gate. The payload is
built late from the marked window object, so a mutation the verdict misses
(an in-place content edit at constant length — the kernel's compactor
rebinds, and ordinary turn activity resets the idle clock anyway) costs a
skipped warm, never a wrong one.

Race semantics: the callback claims its mark (pop) at fire time. A
compaction that lands while a warm is in flight installs a fresh mark, and
the failed warm's write-back uses setdefault — the fresh mark survives, with
its own attempt counter (a full retry budget for the newer event). The
write-back also compares generations by identity: a mark captured before a
stop→restart cycle is never written into the new generation's dict. Two
fires for one channel cannot overlap — the tracker re-arms a watch only
after the callback returns (idle.py _fire), and this plugin registers a
single watch — so an out-of-order write-back across concurrent fires is not
reachable.

The footprint check runs before the try: it reads the marked conversation's
``messages`` — a plain attribute on the kernel's ContextWindow (context.py)
— and ``len`` of a list; an object raising there would escape containment,
and the kernel's window is not that object.

Retries: the flag clears only on success. A failed warm keeps the flag and
retries on the watch's repeat fire until ``cache_warm.max_attempts`` drops
it with a warning — the bound the core version's review asked for. The
callback contains its own exceptions: the tracker re-arms only when the
callback returns. ``asyncio.CancelledError`` propagates by design —
``on_stop`` cancels the watch, and swallowing cancellation would be wrong.

Config:
    cache_warm:
      after: 300          # channel-quiet seconds before the warm fires;
                          # absent -> 300; 0 -> disabled; invalid -> warn
                          # and default (never raise)
      max_attempts: 3     # warm attempts per compaction before the mark is
                          # dropped; invalid (including 0 — the disable knob
                          # is `after`, not this) -> warn and default

Knobs are read once at on_init and the client borrowed once at on_start;
changes need a restart (v1 scope, as the core version had).

Logging:
    - INFO: disabled at start, watching at start, each warm issued (rows
      prefilled)
    - WARNING: invalid knob values, a warm failure with its attempt count,
      the cap dropping a mark, no LLM client at start
"""

from __future__ import annotations

import logging
import math

from corvidae.agent import MID_CONVERSATION_SYSTEM_ROLES
from corvidae.attribution import (
    lease_scope,
    reset_attribution,
    set_attribution,
)
from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl
from corvidae.idle import IdleTracker, IdleWatch
from corvidae.llm import LLMClient
from corvidae.llm_plugin import LLMPlugin

logger = logging.getLogger("corvidae.cache_warm")

#: Default warm period; ``cache_warm.after`` absent -> this, 0 -> disabled.
DEFAULT_AFTER = 300.0

#: Default bound on warm attempts per compaction before the mark is dropped.
DEFAULT_MAX_ATTEMPTS = 3

#: Plausibility cap on ``after`` in seconds (~31,700 years). It bounds the
#: int before ``math.isfinite``'s float conversion, which raises
#: OverflowError on an int too large for a double (a YAML giant integer).
#: int-to-float *comparison* is exact in CPython (probed: 10**400 > 1e12
#: evaluates without converting), so the comparisons short-circuit safely.
_MAX_PLAUSIBLE_AFTER_SECONDS = 1e12

#: Plausibility cap on ``max_attempts``: a cap of 10**9 never drops in
#: practice and would make the drop-warning unreachable; beyond ~1000
#: attempts the knob is an off-switch in all but name.
_MAX_PLAUSIBLE_ATTEMPTS = 1000

#: repr()/str() of an int beyond sys.get_int_max_str_digits (default 4300
#: digits) raises ValueError inside logging's record formatting — the
#: warning would be lost to handleError. bit_length is always safe; 14,000
#: bits (~4,200 digits) stays under the default limit. Assumes the default
#: limit: if set_int_max_str_digits is lowered, a giant int below this
#: threshold reaches the repr probe and gets the generic summary instead —
#: rendering degrades, the warning is still emitted, and nothing is lost
#: unless a warn site bypasses _log_value entirely or formats its output
#: with a conversion other than %s/%r — a collapsed value is a str, and
#: %d raises TypeError inside record formatting, losing it the same way.
_INT_REPR_BIT_LIMIT = 14_000


def _log_value(value):
    """A warning-safe rendering of a knob value: giant ints (whose repr
    raises inside logging) collapse to their bit_length; a container holding
    one collapses to a type summary (repr recurses into the elements and
    raises — ValueError at the digit limit, RecursionError at depth).

    The probe absorbs every Exception subclass, which bounds the contract
    two ways (pass-7): a MemoryError during rendering folds into the
    summary — accepted, because a warning must never be the thing that
    fails startup — while BaseException-derived control flow
    (KeyboardInterrupt, SystemExit, asyncio.CancelledError) escapes
    unabsorbed by design.
    """
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value.bit_length() > _INT_REPR_BIT_LIMIT
    ):
        return f"<int with {value.bit_length()} bits>"
    try:
        repr(value)
    except Exception:
        return f"<{type(value).__name__} with an unrenderable int inside>"
    return value


def _parse_warm_config(config: dict) -> tuple[float, int]:
    """Resolve ``cache_warm.after`` and ``cache_warm.max_attempts``.

    ``config`` is the kernel's loaded mapping; the never-raise contract
    covers knob values within it, not a non-mapping ``config`` itself.
    Absent -> defaults; invalid -> warn naming the knob and use the default
    (log-and-default, never raise: a bad value must not block startup or the
    daemon's turns). bool is an int subclass; True is not a period or a
    count. ``max_attempts: 0`` is invalid rather than a disable — the first
    attempt still happens, and the disable knob is ``after``. A
    present-but-null ``cache_warm:`` section reads as absent (a bare YAML
    key is the friendly spelling of "no configuration"); a present-but-null
    *knob* value warns, because a null there implies an intended value that
    did not parse.
    """
    block = config.get("cache_warm")
    if not isinstance(block, dict):
        if block is not None:
            logger.warning(
                "cache_warm: got %r; expected a mapping such as "
                "'cache_warm: {after: 300}' — using defaults",
                _log_value(block),
            )
        block = {}
    after = block.get("after", DEFAULT_AFTER)
    if (
        isinstance(after, bool)
        or not isinstance(after, (int, float))
        or after < 0
        or after > _MAX_PLAUSIBLE_AFTER_SECONDS
        or not math.isfinite(after)
    ):
        logger.warning(
            "cache_warm.after is invalid (%r): expected a finite "
            "non-negative number of seconds up to %g; using %s",
            _log_value(after),
            _MAX_PLAUSIBLE_AFTER_SECONDS,
            DEFAULT_AFTER,
        )
        after = DEFAULT_AFTER
    attempts = block.get("max_attempts", DEFAULT_MAX_ATTEMPTS)
    if (
        isinstance(attempts, bool)
        or not isinstance(attempts, int)
        or attempts < 1
        or attempts > _MAX_PLAUSIBLE_ATTEMPTS
    ):
        logger.warning(
            "cache_warm.max_attempts is not a positive integer within %d: "
            "%r; using %d",
            _MAX_PLAUSIBLE_ATTEMPTS,
            _log_value(attempts),
            DEFAULT_MAX_ATTEMPTS,
        )
        attempts = DEFAULT_MAX_ATTEMPTS
    return float(after), attempts


def _resolve_mid_role(config: dict) -> str:
    """Mirror of the agent's resolution of ``agent.mid_conversation_system_role``
    (corvidae.agent): an unsupported value warns and falls back to "system",
    so the warm payload keeps matching what the next turn builds. The public
    tuple makes membership total for YAML values — an unhashable or
    container value compares by ==, it cannot raise here. Bounds beyond this
    mirror: an object whose ``__eq__`` raises or returns an array, or a
    non-str element in the public tuple itself (the warning's join), would
    raise; neither is reachable from config or from the kernel's tuple."""
    agent_config = config.get("agent")
    if not isinstance(agent_config, dict):
        agent_config = {}
    role = agent_config.get("mid_conversation_system_role", "system")
    if role not in MID_CONVERSATION_SYSTEM_ROLES:
        logger.warning(
            "agent.mid_conversation_system_role %r is not one of %s; using 'system'",
            _log_value(role),
            ", ".join(MID_CONVERSATION_SYSTEM_ROLES),
        )
        return "system"
    return role


class CacheWarmPlugin(CorvidaePlugin):
    """Marks compacted windows and prefills them while the channel is quiet.

    Attributes:
        _after: Quiet seconds before a warm fires; 0 disables the watch.
        _max_attempts: Warm attempts per compaction before the mark drops.
        _mid_role: The resolved agent.mid_conversation_system_role.
        _idle: The kernel idle tracker, resolved in on_start.
        _client: The default-profile LLM client, borrowed in on_start.
        _watch: The channel idle watch; live only while a warm-capable start
            registered it. The observer marks only while it is set.
        _pending: channel_id -> (conversation, marked_len, marked_ref,
            attempts); None until an active start registers the watch, and
            None again after on_stop (inert before start, converging at stop).
    """

    depends_on = frozenset({"idle", "llm"})

    def __init__(self) -> None:
        self._after: float = DEFAULT_AFTER
        self._max_attempts: int = DEFAULT_MAX_ATTEMPTS
        self._mid_role: str = "system"
        self._idle: IdleTracker | None = None
        self._client: LLMClient | None = None
        self._watch: IdleWatch | None = None
        self._pending: dict[str, tuple] | None = None

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        """Read cache_warm.after, cache_warm.max_attempts, the mid role."""
        await super().on_init(pm, config)
        self._after, self._max_attempts = _parse_warm_config(config)
        self._mid_role = _resolve_mid_role(config)

    @hookimpl
    async def on_start(self, config: dict) -> None:
        """Resolve the tracker and client, register the channel watch.

        ``_pending`` is populated only on the active path, and only after
        the watch is registered: the state model stays two-valued (None =
        not marking, dict = marking) even if ``watch_channels`` raises, and
        a future mark path that checks only ``_pending`` cannot mark in an
        inert mode.
        """
        if self._after <= 0:
            logger.info(
                "cache_warm: disabled (cache_warm.after is %s)", self._after
            )
            return
        self._idle = get_dependency(self.pm, "idle", IdleTracker)
        llm = get_dependency(self.pm, "llm", LLMPlugin)
        self._client = llm.get_client()
        if self._client is None:
            logger.warning(
                "cache_warm: no LLM client for the default profile; staying inert"
            )
            return
        self._watch = self._idle.watch_channels(
            self._after, self._warm_if_pending, name="cache-warm"
        )
        self._pending = {}
        logger.info(
            "cache_warm: watching (after=%ss, max_attempts=%d)",
            self._after,
            self._max_attempts,
        )

    @hookimpl
    async def on_stop(self) -> None:
        """Cancel the watch; discard pending marks.

        Setting ``_pending`` to None converges an in-flight callback: its
        write-back compares generations by identity and skips a dict that
        is no longer the one the mark was claimed from. A cancelled watch
        has no future fires, and the observer marks nothing while unwatched.
        """
        if self._watch is not None:
            self._watch.cancel()
            self._watch = None
        if self._pending is not None:
            self._pending.clear()
            self._pending = None

    @hookimpl(tryfirst=True)
    async def resolve_compaction(self, channel, conversation, max_tokens):
        """Side-effect observer: mark the channel before the compaction chain
        runs. Returning None defers — the resolve grammar says who compacts.
        The footprint verdict (shrink or rebind?) is deferred to warm-fire
        time, when the window is settled.

        The guard is watch-based: no live watch means no mark — pre-start,
        disabled, and no-client starts all leave the map untouched.
        """
        if self._pending is None or self._watch is None:
            return None
        self._pending[channel.id] = (
            conversation,
            len(conversation.messages),
            conversation.messages,
            0,
        )
        return None

    async def _warm_if_pending(self, channel_id: str) -> None:
        """The channel watch callback: warm a marked window, or drop the mark.

        Claim semantics: the mark is popped at fire time, so a compaction
        landing mid-warm installs a fresh mark the write-back cannot clobber
        (setdefault, never overwrite). The write-back is generation-checked
        by identity: after a stop (or a stop→restart), the claimed dict is
        no longer ``self._pending`` and the stale mark is dropped. Never
        raises for a realistic failure: the payload build, the chat call,
        the attribution bookkeeping and the write-back are all inside the
        try, and the tracker re-arms only when the callback returns.
        Cancellation propagates by design (``on_stop`` cancels the watch).
        """
        pending = self._pending
        entry = pending.pop(channel_id, None) if pending else None
        if entry is None:
            return
        conv, marked_len, marked_ref, attempts = entry
        # Footprint check at fire time: the window the observer saw is gone
        # (length changed, or the list rebound) — that is the compaction's
        # signature. Unchanged means no compaction happened; the claim
        # already dropped the mark. This verdict is an optimization gate, not
        # a correctness gate: the payload below is built late from the marked
        # window object, so a missed in-place edit costs a skipped warm,
        # never a wrong one.
        if conv.messages is marked_ref and len(conv.messages) == marked_len:
            return
        token = None
        try:
            token = set_attribution(stage="cache_warm", channel_id=channel_id)
            messages = conv.build_prompt(
                mid_conversation_system_role=self._mid_role,
            )
            with lease_scope(channel_id):
                await self._client.chat(messages, extra_body={"max_tokens": 1})
        except Exception as exc:
            attempts += 1
            if attempts >= self._max_attempts:
                logger.warning(
                    "cache warm failed %d time(s) for channel %s; dropping "
                    "this mark (%s)",
                    attempts,
                    channel_id,
                    exc,
                )
            else:
                if self._pending is pending:
                    fresh = (conv, marked_len, marked_ref, attempts)
                    kept = self._pending.setdefault(channel_id, fresh)
                    if kept is fresh:
                        logger.warning(
                            "cache warm failed for channel %s (attempt %d/%d); "
                            "will retry (%s)",
                            channel_id,
                            attempts,
                            self._max_attempts,
                            exc,
                        )
                    else:
                        logger.warning(
                            "cache warm failed for channel %s (attempt %d/%d); "
                            "a newer mark for this channel retries on its own "
                            "(%s)",
                            channel_id,
                            attempts,
                            self._max_attempts,
                            exc,
                        )
                else:
                    logger.warning(
                        "cache warm failed for channel %s (attempt %d/%d); "
                        "generation changed, mark dropped (%s)",
                        channel_id,
                        attempts,
                        self._max_attempts,
                        exc,
                    )
        else:
            logger.info(
                "cache warm issued for channel %s (%d rows prefilled)",
                channel_id,
                len(messages),
            )
        finally:
            if token is not None:
                reset_attribution(token)
