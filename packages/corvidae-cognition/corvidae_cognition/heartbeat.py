"""HeartbeatPlugin — a turn the agent starts on system idle (#134).

When nothing has been logged for ``heartbeat.after`` seconds and the loop
reports that no channel has work, the plugin sends one notification to ``internal:heartbeat``, a
channel no transport owns. The notification is the sections plugins add
through ``on_heartbeat_collect_prompts`` (#1084, #1094) -- the memory plugin's
recent memories and, when goals is loaded, its goals sections and pick rule --
followed by ``heartbeat.prompt``, last. The heartbeat itself adds none. The turn runs
the ordinary notification pipeline with the agent's normal tools, and acts only if the review warrants it
(PRD §3.7 Heartbeat). Nothing it writes reaches a person: that needs a
cross-channel send (PRD §3.5.9), which goes through its own gate.

The trigger is the loop's ``on_idle`` hook, not a timer of its own. The
quiet is measured from the newest logged message (summary rows aside),
from the last beat, and from start, whichever is latest, so a restart waits
a full ``after``: at most one beat per ``after`` seconds of quiet, and none
during traffic. The beat's turn logs rows of its own, which restart the
quiet. Without the persistence plugin there is no log to read: the plugin
logs an ERROR at start and never beats.

Config:
    heartbeat:
      after: 3600    # seconds of system-wide quiet; absent = asleep

The sections' own settings live with their plugins: ``memory.heartbeat_limit``,
``goals.heartbeat_limit`` and ``goals.heartbeat_instruction``
(``heartbeat.memory_limit`` and ``heartbeat.goals_instruction`` still work
for one release, with a warning; ``goals.heartbeat_limit`` never had a
``heartbeat.*`` spelling).

Sleep is durable because it lives in agent.yaml: without
``heartbeat.after`` the plugin registers nothing, at every start.

The beat channel's window grows beat by beat and is bounded by ordinary
compaction, like any other channel's.

Logging:
    - INFO: asleep at start, each beat sent
    - ERROR: awake but no persistence plugin loaded (no beats)
    - WARNING: a contributor raised (logged by the fail-soft hook dispatch;
      its section is skipped and the beat still goes out)
"""

from __future__ import annotations

import logging
import math

from corvidae.agent import Agent
from corvidae.channel import ChannelRegistry
from corvidae.clock import Clock
from corvidae.persistence import PersistencePlugin
from corvidae.prompts import resolve_prompt
from corvidae.task import TaskPlugin
from corvidae.hooks import (
    CorvidaePlugin,
    get_dependency,
    hookimpl,
    hookspec,
)

from corvidae_cognition.quiet import last_logged_at

logger = logging.getLogger("corvidae.heartbeat")

#: The channel beats run on. No transport owns ``internal``, so replies go
#: to sessions.db and the logs only. A persistence key: don't change it.
HEARTBEAT_CHANNEL = "internal:heartbeat"

#: The beat's instruction. prompts/heartbeat.md is the documented copy.
DEFAULT_HEARTBEAT_PROMPT = (
    "This is your heartbeat. It becomes active when nothing else is "
    "occupying your attention. This is your opportunity to decide what to "
    "do next. Nobody reads this channel, and nothing you write here reaches "
    "anyone.\n\n"
    "Review the sections above, if there are any, and ask whether anything "
    "in them needs something from you now: a promise you made and haven't "
    "kept, something you said you would check, a mistake you should "
    "correct.\n\n"
    "If something does, act on it with your tools, then reply with one line "
    "saying what you did and why. If nothing does, say so in one line and "
    "stop. Don't invent work to look busy, and don't redo something you "
    "already did."
)


def _heartbeat_block(config: dict) -> dict:
    """Return the ``heartbeat`` config mapping ({} when absent).

    Raises ValueError, naming the key and the accepted shape, when the key
    holds something other than a mapping.
    """
    block = config.get("heartbeat") or {}
    # A scalar or list under heartbeat: can't hold keys, so fail loudly.
    if not isinstance(block, dict):
        raise ValueError(
            f"heartbeat: got {block!r}; expected a mapping such as "
            "'heartbeat: {after: 3600}' — check agent.yaml"
        )
    return block


def parse_after(config: dict) -> float | None:
    """Return ``heartbeat.after`` in seconds, or None when the heartbeat sleeps.

    Raises ValueError, naming the key, the value and what is accepted, for
    anything but a positive finite number: a zero period would mean
    back-to-back beats.
    """
    value = _heartbeat_block(config).get("after")
    if value is None:
        return None
    # bool is an int subclass; True is not a period. NaN would arm at zero
    # delay (back-to-back beats) and infinity would never beat.
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"heartbeat.after: got {value!r}; expected a positive finite number of "
            "seconds — check agent.yaml, or remove the key to keep the "
            "heartbeat asleep"
        )
    return float(value)


class HeartbeatSpec:
    """Hooks the heartbeat plugin owns."""

    @hookspec
    async def on_heartbeat_collect_prompts(self, channel) -> str | None:
        """Contribute one section of the heartbeat's beat (#1084).

        Called by the beat on ``internal:heartbeat``. Return the section's
        text, or None to add nothing. Sections come in hook order
        (``tryfirst`` first, ``trylast`` last), separated by blank lines,
        and ``heartbeat.prompt`` follows them, last. A raising
        implementation is logged and skipped (observe hooks fail soft).
        """


class HeartbeatPlugin(CorvidaePlugin):
    """Starts a reviewing turn on internal:heartbeat after system-wide quiet.

    Attributes:
        _after: Seconds of quiet before a beat; None while asleep.
        _last_beat_at: Wall time of the last beat, or of start before the first.
    """

    hookspecs = HeartbeatSpec
    depends_on = frozenset({"registry", "clock", "agent"})
    # The log the quiet is measured from; without it the plugin stays inert.
    optional_depends_on = frozenset({"persistence", "task"})
    model_visible_annotations = frozenset({"origin"})

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm
        self._after: float | None = None
        # The kernel ChannelRegistry, resolved in on_start.
        self._registry: ChannelRegistry | None = None
        self._clock: Clock | None = None
        self._agent: Agent | None = None
        # None when the task plugin is not loaded: no background work to wait for.
        self._task: TaskPlugin | None = None
        # None while asleep, or with no persistence plugin: never beats.
        self._persistence: PersistencePlugin | None = None
        self._last_beat_at: float = 0.0

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        """Read heartbeat.after and the prompt override."""
        await super().on_init(pm, config)
        # Validated before the asleep return: a bad value fails startup either way.
        self._after = parse_after(config)
        if self._after is None:
            return
        # Prompt overrides (#411): file, inline, or built-in default.
        self._prompt = resolve_prompt(config, "heartbeat.prompt", DEFAULT_HEARTBEAT_PROMPT)

    @hookimpl
    async def on_start(self, config: dict) -> None:
        """Resolve what a beat needs, unless asleep."""
        if self._after is None:
            logger.info("heartbeat: asleep (no heartbeat.after in config)")
            return
        self._registry = get_dependency(self.pm, "registry", ChannelRegistry)
        self._clock = get_dependency(self.pm, "clock", Clock)
        self._agent = get_dependency(self.pm, "agent", Agent)
        if self.pm.has_plugin("task"):
            self._task = get_dependency(self.pm, "task", TaskPlugin)
        if not self.pm.has_plugin("persistence"):
            logger.error(
                "heartbeat: heartbeat.after is set but the persistence plugin is "
                "not loaded, so the quiet can't be measured; the heartbeat will "
                "not beat — enable persistence or remove heartbeat.after"
            )
            return
        self._persistence = get_dependency(self.pm, "persistence", PersistencePlugin)
        # Start counts as a beat, so a restart waits a full period.
        self._last_beat_at = self._clock.now()

    @hookimpl
    async def on_idle(self) -> None:
        """Beat once nothing has been logged, and no beat sent, for ``after``."""
        if self._persistence is None:
            return
        last = await last_logged_at(self._persistence.db, None)
        quiet_since = max(self._last_beat_at, last or 0.0)
        if self._clock.now() - quiet_since >= self._after:
            await self._beat()

    async def _beat(self) -> None:
        """Gather the beat's sections, re-check for work, notify.

        Never raises for a failed contributor: the fail-soft dispatch logs
        and skips it.
        """
        transport, _, scope = HEARTBEAT_CHANNEL.partition(":")
        channel = self._registry.get_or_create(transport, scope)
        # Each plugin adds its section (None adds nothing); the beat is those
        # sections followed by the prompt, so the instruction comes last.
        contributions = await self.pm.ahook.on_heartbeat_collect_prompts(channel=channel)
        sections = [s for s in contributions if s is not None]
        # The gather awaited; a message may have arrived. Never beat while
        # busy; a skipped beat is retried at the next on_idle.
        if self._agent.waiting_work():
            return
        if self._task is not None and self._task.task_queue.pending_by_channel():
            return
        self._last_beat_at = self._clock.now()
        logger.info(
            "heartbeat: beat", extra={"channel": channel.id, "sections": len(sections)}
        )
        text = "\n\n".join([*map(str, sections), self._prompt])
        await self.pm.ahook.on_notify(
            channel=channel,
            source="heartbeat",
            text=text,
            tool_call_id=None,
            annotations={"origin": "heartbeat"},
        )
