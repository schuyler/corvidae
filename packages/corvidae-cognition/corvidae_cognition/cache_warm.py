"""CacheWarmPlugin — warm-on-idle prefill after compaction (#993).

Compaction rewrites a channel's window, so the next real turn pays a
full-window prefill before its first token. The plugin marks the channel
on ``on_compaction`` (fired after ``replace_with_summary`` succeeded) and,
once the channel has been quiet for ``cache_warm.after`` seconds, issues
a one-token ``chat`` call so the provider's KV cache is warm when the
turn arrives.

The warm renders the prompt the way the turn does: ``build_prompt`` with
the channel's pending tool-call ids and the resolved
``mid_conversation_system_role``, and the window's own tool schemas as
``tools=`` (``None`` when empty), under the channel's ``lease_scope``.
Only generation parameters differ (``max_tokens: 1``), so the warm
populates the prefix the turn reuses; a divergent payload would replace
the cache the turn needs on a one-slot server. When the window's tool
view is absent or lags the tool registry, the turn would render a
different prefix, so the warm is skipped. ``lease_scope`` carries the
attribution key; it does not serialise a turn arriving mid-warm.

A mark is single-slot per channel and is claimed (popped) when the watch
fires. A failed warm keeps its mark and retries on the watch's next fire
until ``cache_warm.max_attempts`` drops it, so a window that fails every
attempt costs a bounded number of prefills. A mark made while a warm is
in flight survives the failed warm's write-back. ``on_stop`` cancels the
watch and drops the marks.

Config:
    cache_warm:
      after: 300        # quiet seconds before the warm; 0 disables
      max_attempts: 3   # attempts per compaction before the mark drops

Invalid values log a warning and use the default. ``after`` is fixed when
the watch arms (restart to change); ``max_attempts`` reloads live.
"""

from __future__ import annotations

import logging

from corvidae.agent import MID_CONVERSATION_SYSTEM_ROLES
from corvidae.attribution import lease_scope, reset_attribution, set_attribution
from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl
from corvidae.idle import IdleTracker, IdleWatch
from corvidae.llm import LLMClient
from corvidae.llm_plugin import LLMPlugin
from corvidae.tool_collection import ToolCollectionPlugin

logger = logging.getLogger("corvidae.cache_warm")

DEFAULT_AFTER = 300.0
DEFAULT_MAX_ATTEMPTS = 3


def _block(config: dict) -> dict:
    block = config.get("cache_warm")
    return block if isinstance(block, dict) else {}


def _parse_after(config: dict) -> float:
    after = _block(config).get("after", DEFAULT_AFTER)
    if isinstance(after, bool) or not isinstance(after, (int, float)) or after < 0:
        logger.warning(
            "cache_warm.after is invalid: expected a non-negative number of "
            "seconds (0 disables); using %s",
            DEFAULT_AFTER,
        )
        return DEFAULT_AFTER
    return after


def _parse_max_attempts(config: dict) -> int:
    attempts = _block(config).get("max_attempts", DEFAULT_MAX_ATTEMPTS)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        logger.warning(
            "cache_warm.max_attempts is invalid: expected a positive "
            "integer; using %d",
            DEFAULT_MAX_ATTEMPTS,
        )
        return DEFAULT_MAX_ATTEMPTS
    return attempts


def _resolve_mid_role(config: dict) -> str:
    """The role the agent resolves for ``agent.mid_conversation_system_role``.

    An unsupported value falls back to "system", as the agent does; the
    agent owns the warning.
    """
    agent_config = config.get("agent")
    role = (
        agent_config.get("mid_conversation_system_role", "system")
        if isinstance(agent_config, dict)
        else "system"
    )
    return role if role in MID_CONVERSATION_SYSTEM_ROLES else "system"


class CacheWarmPlugin(CorvidaePlugin):
    """Marks compacted windows and prefills them while the channel is quiet."""

    depends_on = frozenset({"idle", "llm", "tools"})
    reloadable_keys = ("cache_warm.max_attempts",)

    def __init__(self) -> None:
        self._after: float = DEFAULT_AFTER
        self._max_attempts: int = DEFAULT_MAX_ATTEMPTS
        self._mid_role: str = "system"
        self._client: LLMClient | None = None
        self._tools: ToolCollectionPlugin | None = None
        self._watch: IdleWatch | None = None
        # channel_id -> (channel, attempts). None while inert (before
        # start, disabled, no client, after stop).
        self._pending: dict[str, tuple] | None = None

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        self._after = _parse_after(config)
        self._max_attempts = _parse_max_attempts(config)
        self._mid_role = _resolve_mid_role(config)

    @hookimpl
    async def on_config_reload(self, config: dict) -> None:
        self._max_attempts = _parse_max_attempts(config)

    @hookimpl
    async def on_start(self, config: dict) -> None:
        if self._after <= 0:
            logger.info("cache_warm: disabled (cache_warm.after is 0)")
            return
        idle = get_dependency(self.pm, "idle", IdleTracker)
        self._tools = get_dependency(self.pm, "tools", ToolCollectionPlugin)
        self._client = get_dependency(self.pm, "llm", LLMPlugin).get_client()
        if self._client is None:
            logger.warning(
                "cache_warm: no LLM client for the default profile; staying inert"
            )
            return
        self._watch = idle.watch_channels(
            self._after, self._warm_if_pending, name="cache-warm"
        )
        self._pending = {}

    @hookimpl
    async def on_stop(self) -> None:
        if self._watch is not None:
            self._watch.cancel()
            self._watch = None
        # A warm in flight compares this dict by identity before writing
        # back, so dropping it also drops that warm's retry.
        self._pending = None

    @hookimpl
    async def on_compaction(
        self,
        channel,
        summary_msg: dict,
        retain_count: int,
        compacted_ids: list[int],
    ) -> None:
        if self._pending is not None:
            self._pending[channel.id] = (channel, 0)

    async def _warm_if_pending(self, channel_id: str) -> None:
        """Channel watch callback: warm the marked window, or drop the mark.

        Failures are contained: the tracker re-arms only when the callback
        returns. Cancellation propagates (``on_stop`` cancels the watch).
        """
        pending = self._pending
        entry = pending.pop(channel_id, None) if pending else None
        if entry is None:
            return
        channel, attempts = entry
        conv = channel.conversation
        if conv is None:
            return  # torn down between mark and fire
        view = conv.tool_view
        if view is None or view.generation != self._tools.generation:
            logger.info(
                "cache_warm: tool view %s for channel %s; skipping warm",
                "absent" if view is None else "stale",
                channel_id,
            )
            return
        token = set_attribution(stage="cache_warm", channel_id=channel_id)
        try:
            messages = conv.build_prompt(
                frozenset(channel.pending_tool_call_ids),
                mid_conversation_system_role=self._mid_role,
            )
            with lease_scope(channel_id):
                await self._client.chat(
                    messages, tools=view.schemas or None, extra_body={"max_tokens": 1}
                )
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
                logger.warning(
                    "cache warm failed for channel %s (attempt %d/%d); will "
                    "retry (%s)",
                    channel_id,
                    attempts,
                    self._max_attempts,
                    exc,
                )
                if self._pending is pending:
                    # setdefault: a compaction mid-warm already marked fresh.
                    pending.setdefault(channel_id, (channel, attempts))
        else:
            logger.info(
                "cache warm issued for channel %s (%d rows prefilled)",
                channel_id,
                len(messages),
            )
        finally:
            reset_attribution(token)
