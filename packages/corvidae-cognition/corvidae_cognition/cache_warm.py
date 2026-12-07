"""CacheWarmPlugin — warm-on-idle prefill after compaction (issue #993).

When compaction rewrites a channel's conversation window, the next real
turn pays a full-window prefill before the first generated token. The
plugin marks the channel when the compactor reports the summary
applied — the ``on_compaction`` broadcast, fired after
``replace_with_summary`` succeeded — and once the
channel has been quiet for ``cache_warm.after`` seconds, issues a
prefill-only call so the provider's KV cache is warm when the turn
arrives.

Payload fidelity is the point. The warm renders the prompt the way the
turn path does: ``build_prompt`` with the same arguments the turn
passes (the channel's pending tool-call ids as a frozenset, the
resolved ``mid_conversation_system_role``), the window's own tool view
schemas as ``tools=`` (``None`` when empty — the same conversion the
turn's request builder makes), a client from ``llm.get_client()`` (the
default chat profile, the same borrow the agent makes), under the
channel's ``lease_scope``. The request body differs in generation
parameters only (``extra_body={"max_tokens": 1}``); the rendered
prefix — messages and tool schemas — matches the turn's, so what the
warm populates is what the next turn reuses; a divergent payload would
replace the cache the next turn needs. ``lease_scope`` carries the attribution
key; it does not serialise — a message arriving mid-warm runs alongside
it, and on a one-slot server the turn queues behind the warm.

Bounds, stated: a warm skips rather than diverge — when the window's
tool view is absent, or its generation differs from the tool registry's,
the turn would build or re-narrow a different view and render a
different prefix, so the warm is skipped on any generation difference
(the registry plugin is a declared dependency, resolved at start).
The watch period is fixed when the watch arms; changing
``cache_warm.after`` (including enabling or disabling) needs a restart,
and a start that went inert for lack of a client stays inert until
restart — a reload does not re-arm the watch. ``on_config_reload``
re-reads the attempt cap live (the only knob that lands without a
restart) and re-borrows the client, mirroring the agent's reload path;
LLMPlugin does not swap clients on reload, so the re-borrow returns the
same object in normal operation; it neither validates nor applies
``cache_warm.after`` — the parsed period is always discarded. Pending tool-call ids are
read at fire time; a result buffered between fire and the next turn
diverges the prefix around the warm — the same divergence any idle-time
state change causes.

Marker design: single-slot per channel — a later compaction supersedes
an earlier unwarmed one. The mark holds ``(channel, attempts)``; the
warm reads the window at fire time (``channel.conversation``), so the
payload reflects the settled window, compaction summary and any reply
rows and all. A torn-down channel (conversation ``None``) drops its
mark.

Race semantics: the callback claims its mark (pop) at fire time. A
compaction that lands while a warm is in flight installs a fresh mark,
and the failed warm's write-back uses setdefault — the fresh mark
survives, with its own attempt budget (a full retry budget for the
newer event). The write-back also compares generations by identity: a
mark claimed before a stop→restart cycle is never written into the new
generation's dict. Two fires for one channel cannot overlap — the
tracker re-arms a watch only after the callback returns, and this
plugin registers a single watch — so an out-of-order write-back across
concurrent fires is not reachable.

Retries: a failed warm keeps the mark and retries on the watch's repeat
fire until ``cache_warm.max_attempts`` drops it with a warning — the
bound that turns a persistently failing warm into a bounded cost
instead of a full-window prefill every period. The callback contains
its own exceptions: the tracker re-arms only when the callback returns.
``asyncio.CancelledError`` propagates by design — ``on_stop`` cancels
the watch, and swallowing cancellation would be wrong.

Config:
    cache_warm:
      after: 300          # channel-quiet seconds before the warm fires;
                          # absent -> 300; 0 -> disabled; invalid -> warn
                          # and default (never raise)
      max_attempts: 3     # warm attempts per compaction before the mark
                          # is dropped; 0 is invalid (the disable knob is
                          # `after`, not this) -> warn and default

Logging:
    - INFO: disabled at start, watching at start, each warm issued (rows
      prefilled)
    - WARNING: invalid knob values (naming the knob and the fallback,
      not the value — the operator reads their own config), a warm
      failure with its attempt count, the cap dropping a mark, no LLM
      client at start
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
from corvidae.tool_collection import ToolCollectionPlugin

logger = logging.getLogger("corvidae.cache_warm")

#: Default warm period; ``cache_warm.after`` absent -> this, 0 -> disabled.
DEFAULT_AFTER = 300.0

#: Default bound on warm attempts per compaction before the mark is dropped.
DEFAULT_MAX_ATTEMPTS = 3

#: Spend guard on ``max_attempts``: the cap is what bounds a persistently
#: failing warm instead of retrying a full-window prefill every period.
_MAX_ATTEMPTS = 1000

#: Period bound in seconds (~31,700 years). A period that long cannot fire
#: within a daemon lifetime, and the bound keeps the ``float()`` conversion
#: (and ``math.isfinite``'s) away from ints too large for a double — YAML
#: integers are arbitrary precision, and converting one would raise
#: OverflowError inside startup. The comparison is exact (int against
#: float, no conversion), so a giant value warns and defaults instead.
_MAX_AFTER_SECONDS = 1e12


def _parse_warm_config(config: dict, validate_after: bool = True) -> tuple[float, int]:
    """Resolve ``cache_warm.after`` and ``cache_warm.max_attempts``.

    ``config`` is the kernel's loaded mapping; the never-raise contract
    covers knob values within it, not a non-mapping ``config`` itself.
    Absent -> defaults; invalid -> warn naming the knob and the fallback,
    and use the default (log-and-default, never raise: a bad value must
    not block startup or the daemon's turns). ``max_attempts: 0`` is
    invalid rather than a disable — the first attempt still happens, and
    the disable knob is ``after``. A present-but-null ``cache_warm:``
    section reads as absent (a bare YAML key is the friendly spelling of
    "no configuration"); a present-but-null *knob* value warns, because
    a null there implies an intended value that did not parse.
    ``validate_after=False`` skips the ``after`` checks and their
    warning entirely: the reload handler discards the parsed period,
    and re-warning a discarded parse on every config change was
    noise — validity is warned at start, and the watcher's
    restart-only warning (#408) covers a changed value.
    """
    block = config.get("cache_warm")
    if not isinstance(block, dict):
        if block is not None:
            logger.warning(
                "cache_warm: unexpected value; expected a mapping such as "
                "'cache_warm: {after: 300}' — using defaults"
            )
        block = {}
    after = block.get("after", DEFAULT_AFTER)
    if validate_after:
        # bool is an int subclass: YAML no/off/yes/on would otherwise
        # reach the numeric checks — ``after: off`` as a silent disable,
        # ``after: on`` as one second. A boolean here is not a number.
        if (
            not isinstance(after, (int, float))
            or isinstance(after, bool)
            or after < 0
            or after > _MAX_AFTER_SECONDS
            or (isinstance(after, float) and not math.isfinite(after))
        ):
            logger.warning(
                "cache_warm.after is invalid: expected a finite non-negative "
                "number of seconds up to %g; using %s",
                _MAX_AFTER_SECONDS,
                DEFAULT_AFTER,
            )
            after = DEFAULT_AFTER
    else:
        # The reload discards the parsed period; return the default so
        # the never-raise conversion at the bottom stays valid.
        after = DEFAULT_AFTER
    attempts = block.get("max_attempts", DEFAULT_MAX_ATTEMPTS)
    if (
        not isinstance(attempts, int)
        or isinstance(attempts, bool)  # YAML on/yes would land as a silent 1
        or attempts < 1
        or attempts > _MAX_ATTEMPTS
    ):
        logger.warning(
            "cache_warm.max_attempts is invalid: expected a positive "
            "integer up to %d; using %d",
            _MAX_ATTEMPTS,
            DEFAULT_MAX_ATTEMPTS,
        )
        attempts = DEFAULT_MAX_ATTEMPTS
    return float(after), attempts


def _resolve_mid_role(config: dict) -> str:
    """The role the agent resolves for ``agent.mid_conversation_system_role``.

    The agent owns that key and warns on an unsupported value; this
    mirror exists so the warm payload falls back the same way the turn's
    does — an unsupported value resolves to "system" here too, parity
    without a second warning for the same config. Membership is against
    the kernel's public tuple; a container value compares by ``==`` and
    cannot raise.
    """
    agent_config = config.get("agent")
    if not isinstance(agent_config, dict):
        agent_config = {}
    role = agent_config.get("mid_conversation_system_role", "system")
    if role not in MID_CONVERSATION_SYSTEM_ROLES:
        return "system"
    return role


class CacheWarmPlugin(CorvidaePlugin):
    """Marks compacted windows and prefills them while the channel is quiet.

    Attributes:
        _after: Quiet seconds before a warm fires; 0 disables the watch.
        _max_attempts: Warm attempts per compaction before the mark drops.
        _mid_role: The role the agent resolves for the mid-conversation
            system prompt; the warm payload mirrors it.
        _idle: The kernel idle tracker, resolved in on_start.
        _llm: The LLM plugin, kept so a config reload can re-borrow the
            client.
        _client: The default-profile LLM client.
        _watch: The channel idle watch; live only while an enabled start
            armed it.
        _pending: channel_id -> (channel, attempts); None until an enabled
            start arms it, None again after on_stop (inert before start,
            converging at stop).
        _started: Whether the watch is armed; a reload re-borrows the
            client only then.
    """

    depends_on = frozenset({"idle", "llm", "tools"})

    #: Only the attempt cap is re-read live: the watch period is fixed when
    #: the watch arms, so a changed ``cache_warm.after`` stays claimed as
    #: restart-only and the config watcher warns on it (#408).
    reloadable_keys = ("cache_warm.max_attempts",)

    def __init__(self) -> None:
        self._after: float = DEFAULT_AFTER
        self._max_attempts: int = DEFAULT_MAX_ATTEMPTS
        self._mid_role: str = "system"
        self._idle: IdleTracker | None = None
        self._llm: LLMPlugin | None = None
        self._tools_registry: ToolCollectionPlugin | None = None
        self._client: LLMClient | None = None
        self._watch: IdleWatch | None = None
        self._pending: dict[str, tuple] | None = None
        self._started = False

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        """Read cache_warm.after, cache_warm.max_attempts, the mid role."""
        await super().on_init(pm, config)
        self._after, self._max_attempts = _parse_warm_config(config)
        self._mid_role = _resolve_mid_role(config)

    @hookimpl
    async def on_config_reload(self, config: dict) -> None:
        """Re-read the attempt cap and the mid role; re-borrow the client.

        The watch period is fixed when the watch arms — changing
        ``cache_warm.after``, including enabling or disabling, needs a
        restart — so this handler neither validates nor applies
        ``after``: its parsed value is always discarded (the armed watch
        keeps its period), and re-warning a discarded parse on every
        config change was noise. Validity is warned at start; a changed value
        is covered by the config watcher's restart-only warning (#408).
        Only the attempt cap lands live. The re-borrow mirrors the
        agent's reload path; LLMPlugin does not swap clients on reload,
        so it returns the same object in normal operation, and a reload
        that cannot produce one keeps the previous client rather than
        leaving the warm without one.
        """
        _, self._max_attempts = _parse_warm_config(config, validate_after=False)
        self._mid_role = _resolve_mid_role(config)
        if self._started and self._llm is not None:
            client = self._llm.get_client()
            if client is not None:
                self._client = client
            else:
                logger.warning(
                    "cache_warm: no LLM client after reload; keeping the "
                    "previous one"
                )

    @hookimpl
    async def on_start(self, config: dict) -> None:
        """Resolve the tracker, the client, and the tool registry; register the channel watch.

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
        self._llm = get_dependency(self.pm, "llm", LLMPlugin)
        self._tools_registry = get_dependency(
            self.pm, "tools", ToolCollectionPlugin
        )
        self._client = self._llm.get_client()
        if self._client is None:
            logger.warning(
                "cache_warm: no LLM client for the default profile; staying inert"
            )
            return
        self._watch = self._idle.watch_channels(
            self._after, self._warm_if_pending, name="cache-warm"
        )
        self._pending = {}
        self._started = True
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
        has no future fires, and the marker fires nothing while unwatched.
        """
        if self._watch is not None:
            self._watch.cancel()
            self._watch = None
        if self._pending is not None:
            self._pending.clear()
            self._pending = None
        self._started = False

    @hookimpl
    async def on_compaction(
        self,
        channel,
        summary_msg: dict,
        retain_count: int,
        compacted_ids: list[int],
    ) -> None:
        """Mark the channel once the compactor has replaced the window.

        The kernel fires this broadcast after ``replace_with_summary``
        succeeded, so the mark exists only when the compaction applied in
        full — a replace that fails cannot leave a mark on the unchanged
        window (the pre-replace ``before_compaction`` hook cannot
        promise that). The observer is side-effect-only: it returns None
        and changes nothing the chain reads. Inert modes (``_pending``
        None: pre-start, disabled, no-client) mark nothing.
        """
        if self._pending is None:
            return
        self._pending[channel.id] = (channel, 0)

    async def _warm_if_pending(self, channel_id: str) -> None:
        """The channel watch callback: warm the marked window, or drop it.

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
        channel, attempts = entry
        conv = channel.conversation
        if conv is None:
            # Torn down between mark and fire; the mark dies with it.
            return
        view = conv.tool_view
        if view is None or view.generation != self._tools_registry.generation:
            # The turn resolves the view through the agent — builds it
            # when absent, re-narrows it when the registry has moved —
            # so a warm on this window would render a prefix the next
            # turn diverges from, and on a one-slot server would spend
            # a prefill it cannot reuse. Skip; the claimed mark dies
            # with the skip — the window stays cold until the next
            # compaction marks it, and a view rebuilt by a later turn
            # does not re-warm this one. The registry is a declared
            # dependency resolved at start (the plugin boundary: kernel
            # plugins are named in depends_on and reached with
            # get_dependency), so the read is strict.
            logger.info(
                "cache_warm: tool view %s for channel %s; skipping warm",
                "absent" if view is None else "stale",
                channel_id,
            )
            return
        token = None
        try:
            token = set_attribution(stage="cache_warm", channel_id=channel_id)
            messages = conv.build_prompt(
                frozenset(channel.pending_tool_call_ids),
                mid_conversation_system_role=self._mid_role,
            )
            tools = view.schemas or None
            with lease_scope(channel_id):
                await self._client.chat(messages, tools=tools, extra_body={"max_tokens": 1})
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
                    fresh = (channel, attempts)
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