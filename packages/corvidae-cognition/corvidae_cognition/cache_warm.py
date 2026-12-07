"""CacheWarmPlugin — warm-on-idle prefill after compaction (issue #993).

When a channel's conversation window changes under compaction — it shrinks,
or ``replace_with_summary`` rebinds it — the next real turn pays a
full-window prefill before the first generated token. The plugin marks the
channel at the compaction boundary and, once the channel has been quiet for
``cache_warm.after`` seconds, issues a prefill-only call: the payload the
next turn would build, generation capped to one token, so the provider's KV
cache is warm when the turn arrives.

Payload fidelity is the point. The warm call is byte-identical to the real
turn's: ``build_prompt`` on the live window with the same
``mid_conversation_system_role`` resolution the agent applies (the public
``MID_CONVERSATION_SYSTEM_ROLES`` contract), a client from
``llm.get_client()`` with no stage — the default chat profile, the same
borrow the agent makes — and ``extra_body={"max_tokens": 1}`` under the
channel's ``lease_scope``. A warm whose payload differed would reap little
or none of the cache it exists for.

Marker design: a side-effect observer on ``resolve_compaction`` (tryfirst;
returns None — the resolve grammar says who compacts, and the hook's own
docstring prescribes this shape). It records
``(conversation, len, messages-ref, attempts)`` before the chain mutates
the window; the footprint verdict — did the window actually shrink or
rebind? — is made at warm-fire time, so a boundary that left the window
unchanged is dropped without a call.

Retries: the flag clears only on success. A failed warm keeps the flag and
retries on the watch's repeat fire until ``cache_warm.max_attempts`` drops
it with a warning — the bound the core version's review asked for. The
callback contains its own exceptions: the tracker re-arms only when the
callback returns.

Config:
    cache_warm:
      after: 300          # channel-quiet seconds before the warm fires;
                          # absent -> 300; 0 -> disabled; invalid -> warn
                          # and default (never raise)
      max_attempts: 3     # warm attempts per compaction before the mark is
                          # dropped; invalid -> warn and default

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
from corvidae.llm_plugin import LLMPlugin

logger = logging.getLogger("corvidae.cache_warm")

#: Default warm period; ``cache_warm.after`` absent -> this, 0 -> disabled.
DEFAULT_AFTER = 300.0

#: Default bound on warm attempts per compaction before the mark is dropped.
DEFAULT_MAX_ATTEMPTS = 3


def _parse_warm_config(config: dict) -> tuple[float, int]:
    """Resolve ``cache_warm.after`` and ``cache_warm.max_attempts``.

    Absent -> defaults; invalid -> warn naming the knob and use the default
    (log-and-default, never raise: a bad value must not block startup or the
    daemon's turns). bool is an int subclass; True is not a period or a count.
    """
    block = config.get("cache_warm")
    if not isinstance(block, dict):
        if block is not None:
            logger.warning(
                "cache_warm: got %r; expected a mapping such as "
                "'cache_warm: {after: 300}' — using defaults",
                block,
            )
        block = {}
    after = block.get("after", DEFAULT_AFTER)
    if (
        isinstance(after, bool)
        or not isinstance(after, (int, float))
        or not math.isfinite(after)
        or after < 0
    ):
        logger.warning(
            "cache_warm.after is not a non-negative finite number: %r; using %s",
            after,
            DEFAULT_AFTER,
        )
        after = DEFAULT_AFTER
    attempts = block.get("max_attempts", DEFAULT_MAX_ATTEMPTS)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        logger.warning(
            "cache_warm.max_attempts is not a positive integer: %r; using %d",
            attempts,
            DEFAULT_MAX_ATTEMPTS,
        )
        attempts = DEFAULT_MAX_ATTEMPTS
    return float(after), attempts


def _resolve_mid_role(config: dict) -> str:
    """Mirror of the agent's resolution of ``agent.mid_conversation_system_role``
    (corvidae.agent): an unsupported value warns and falls back to "system",
    so the warm payload keeps matching what the next turn builds."""
    agent_config = config.get("agent")
    if not isinstance(agent_config, dict):
        agent_config = {}
    role = agent_config.get("mid_conversation_system_role", "system")
    if role not in MID_CONVERSATION_SYSTEM_ROLES:
        logger.warning(
            "agent.mid_conversation_system_role %r is not one of %s; using 'system'",
            role,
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
        _watch: The channel idle watch, live from on_start to on_stop.
        _pending: channel_id -> (conversation, marked_len, marked_ref,
            attempts); None until on_start runs (inert before it).
    """

    depends_on = frozenset({"idle", "llm"})

    def __init__(self) -> None:
        self._after: float = DEFAULT_AFTER
        self._max_attempts: int = DEFAULT_MAX_ATTEMPTS
        self._mid_role: str = "system"
        self._idle: IdleTracker | None = None
        self._client = None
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
        """Resolve the tracker and client, register the channel watch."""
        self._pending = {}
        if self._after <= 0:
            logger.info("cache_warm: disabled (cache_warm.after is 0)")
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
        logger.info(
            "cache_warm: watching (after=%ss, max_attempts=%d)",
            self._after,
            self._max_attempts,
        )

    @hookimpl
    async def on_stop(self) -> None:
        """Cancel the watch; clear pending marks."""
        if self._watch is not None:
            self._watch.cancel()
            self._watch = None
        if self._pending is not None:
            self._pending.clear()

    @hookimpl(tryfirst=True)
    async def resolve_compaction(self, channel, conversation, max_tokens):
        """Side-effect observer: mark the channel before the compaction chain
        runs. Returning None defers — the resolve grammar says who compacts.
        The footprint verdict (shrink or rebind?) is deferred to warm-fire
        time, when the window is settled.
        """
        if self._pending is None or self._after <= 0:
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

        Never raises: the tracker re-arms only when the callback returns.
        """
        entry = self._pending.get(channel_id) if self._pending else None
        if entry is None:
            return
        conv, marked_len, marked_ref, attempts = entry
        # Footprint check at fire time: the window the observer saw is gone
        # (length changed, or the list rebound) — that is the compaction's
        # signature. Unchanged means no compaction happened; drop the mark.
        if conv.messages is marked_ref and len(conv.messages) == marked_len:
            self._pending.pop(channel_id, None)
            return
        if self._client is None:
            return
        attribution_token = set_attribution(
            stage="cache_warm", channel_id=channel_id
        )
        try:
            messages = conv.build_prompt(
                mid_conversation_system_role=self._mid_role,
            )
            with lease_scope(channel_id):
                await self._client.chat(messages, extra_body={"max_tokens": 1})
        except Exception as exc:
            attempts += 1
            if attempts >= self._max_attempts:
                self._pending.pop(channel_id, None)
                logger.warning(
                    "cache warm failed %d time(s) for channel %s; dropping "
                    "the mark (%s)",
                    attempts,
                    channel_id,
                    exc,
                )
            else:
                self._pending[channel_id] = (conv, marked_len, marked_ref, attempts)
                logger.warning(
                    "cache warm failed for channel %s (attempt %d/%d); will "
                    "retry (%s)",
                    channel_id,
                    attempts,
                    self._max_attempts,
                    exc,
                )
        else:
            self._pending.pop(channel_id, None)
            logger.info(
                "cache warm issued for channel %s (%d rows prefilled)",
                channel_id,
                len(messages),
            )
        finally:
            reset_attribution(attribution_token)