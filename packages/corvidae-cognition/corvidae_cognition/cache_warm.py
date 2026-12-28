"""CacheWarmPlugin — warm-on-idle prefill after compaction (#993).

Compaction rewrites a channel's window, so the next real turn pays a
full-window prefill before its first token. The plugin marks the channel
on ``on_compaction`` (fired after ``replace_with_summary`` succeeded) and,
at the first ``on_idle`` once the channel's last logged message is
``cache_warm.after`` seconds old, issues a one-token ``chat`` call so the
provider's KV cache is warm when the turn arrives.

The warm renders the prompt the way the turn does: ``build_prompt`` with
the channel's pending tool-call ids and the agent's current
``mid_conversation_system_role`` (read at warm time, so a reload reaches
it), and the window's own tool schemas as
``tools=`` (``None`` when empty), under the channel's ``lease_scope``.
Only generation parameters differ (``max_tokens: 1``), so the warm
populates the prefix the turn reuses; a divergent payload would replace
the cache the turn needs on a one-slot server. When the window's tool
view is absent or lags the tool registry, the turn would render a
different prefix, so the warm is skipped. ``lease_scope`` carries the
attribution key; it does not serialise a turn arriving mid-warm.

A mark is single-slot per channel and is claimed (popped) when the warm
starts. A failed warm puts its mark back and retries at the next ``on_idle``
while the channel stays quiet, until ``cache_warm.max_attempts`` drops it,
so a window that fails every attempt costs a bounded number of prefills. A
mark made while a warm is in flight survives the failed warm's write-back.
``on_stop`` drops the marks and cancels warms in flight. ``on_idle`` only
starts the warm in a task of the plugin's own, so a warm never delays the
loop's tick. Without the persistence plugin there is no log to measure
quiet from: the plugin logs an ERROR at start and stays inert.

Config:
    cache_warm:
      after: 300        # quiet seconds before the warm; 0 disables
      max_attempts: 3   # attempts per compaction before the mark drops

Invalid values log a warning and use the default. ``after`` is read at
start (restart to change); ``max_attempts`` reloads live.
"""

from __future__ import annotations

import asyncio
import logging

from corvidae.agent import Agent
from corvidae.attribution import lease_scope, reset_attribution, set_attribution
from corvidae.clock import Clock
from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl
from corvidae.llm import LLMClient
from corvidae.llm_plugin import LLMPlugin
from corvidae.persistence import PersistencePlugin
from corvidae.tool_collection import ToolCollectionPlugin
from corvidae_cognition.quiet import last_logged_at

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


class CacheWarmPlugin(CorvidaePlugin):
    """Marks compacted windows and prefills them while the channel is quiet."""

    depends_on = frozenset({"clock", "llm", "tools", "agent"})
    # persistence is the log the quiet is measured from; without it the plugin stays inert.
    optional_depends_on = frozenset({"config_watcher", "persistence"})
    reloadable_keys = ("cache_warm.max_attempts",)

    def __init__(self) -> None:
        self._after: float = DEFAULT_AFTER
        self._max_attempts: int = DEFAULT_MAX_ATTEMPTS
        self._client: LLMClient | None = None
        self._tools: ToolCollectionPlugin | None = None
        self._agent: Agent | None = None
        self._clock: Clock | None = None
        # None until started with persistence loaded.
        self._persistence: PersistencePlugin | None = None
        # channel_id -> (channel, attempts). None while inert (before
        # start, disabled, no client, after stop).
        self._pending: dict[str, tuple] | None = None
        # channel_id -> the warm task running for it.
        self._warms: dict[str, asyncio.Task] = {}

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        self._after = _parse_after(config)
        self._max_attempts = _parse_max_attempts(config)

    @hookimpl
    async def on_config_watcher_reloaded(self, config: dict) -> None:
        self._max_attempts = _parse_max_attempts(config)

    @hookimpl
    async def on_start(self, config: dict) -> None:
        if self._after <= 0:
            logger.info("cache_warm: disabled (cache_warm.after is 0)")
            return
        self._clock = get_dependency(self.pm, "clock", Clock)
        self._tools = get_dependency(self.pm, "tools", ToolCollectionPlugin)
        self._agent = get_dependency(self.pm, "agent", Agent)
        self._client = get_dependency(self.pm, "llm", LLMPlugin).get_client()
        if self._client is None:
            logger.warning(
                "cache_warm: no LLM client for the default profile; staying inert"
            )
            return
        if not self.pm.has_plugin("persistence"):
            logger.error(
                "cache_warm: the persistence plugin is not loaded, so a channel's "
                "quiet can't be measured; staying inert — enable persistence "
                "or set cache_warm.after to 0"
            )
            return
        self._persistence = get_dependency(self.pm, "persistence", PersistencePlugin)
        self._pending = {}

    @hookimpl
    async def on_stop(self) -> None:
        self._pending = None
        warms = list(self._warms.values())
        for task in warms:
            task.cancel()
        await asyncio.gather(*warms, return_exceptions=True)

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

    @hookimpl
    async def on_idle(self) -> None:
        """Start a warm task for each marked channel whose last logged
        message is ``after`` old, and return; a channel with a warm still
        running starts no second one."""
        if not self._pending:
            return
        now = self._clock.now()
        for channel_id in list(self._pending):
            if channel_id in self._warms:
                continue
            last = await last_logged_at(self._persistence.db, channel_id)
            # No row: nothing to measure the quiet from; the mark waits.
            if last is not None and now - last >= self._after:
                task = asyncio.create_task(self._warm_if_pending(channel_id))
                self._warms[channel_id] = task
                task.add_done_callback(
                    lambda _task, cid=channel_id: self._warms.pop(cid)
                )

    async def _warm_if_pending(self, channel_id: str) -> None:
        """Warm the marked window, or drop the mark.

        A failed warm is logged and retried per ``max_attempts``; it never
        propagates out of the task.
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
                mid_conversation_system_role=self._agent.mid_conversation_system_role,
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
