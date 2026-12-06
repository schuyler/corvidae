"""Agent — wires the agent loop into the hook system.

Merged from orchestrator.py, lifecycle.py, and processing.py.
File boundaries now match domain responsibility rather than execution phase.

Agent is the central plugin that:
  - Manages per-channel serial queues
  - Borrows the LLM client from LLMPlugin on startup
  - Borrows the tool registry and max_result_chars from ToolCollectionPlugin on startup
  - Processes inbound messages and notifications through the agent loop

Config:
    agent:
      chars_per_token: 4.0  # optional — deprecated; retained for config compatibility only
      forks:                # background processes as forks of the window (#51)
        enabled: true       # default; see corvidae.fork for the full section

LLM client configuration is owned by LLMPlugin (llm: main:, llm: embedding:).
The tool result cap is owned by ToolCollectionPlugin (tools: max_result_chars:); on_notify
cuts a longer result and spills its full text through the spill service (#575).

Logging:
    - INFO: on_start complete, on_message received, agent response sent
    - ERROR: LLM client not initialized, run_agent_turn failures, missing TaskQueue
    - Latency is tracked via AgentTurnResult.latency_ms
"""

import asyncio
import dataclasses
import itertools
import json
import math
import os
import logging
import time
from typing import TYPE_CHECKING, Any

import aiohttp
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, fields as dc_fields, replace
from enum import Enum
from functools import partial
from pathlib import Path

from corvidae.clock import Clock, Timer
from corvidae.llm import LLMHTTPError, is_backend_unreachable

if TYPE_CHECKING:
    from corvidae.tool_collection import ToolCollectionPlugin
from corvidae.turn import AgentTurnResult, run_agent_turn
from corvidae.attribution import (
    get_attribution,
    lease_scope,
    reset_attribution,
    set_attribution,
)
from corvidae.channel import (
    Channel,
    ChannelConfig,
    ChannelRegistry,
    INFERENCE_KEYS,
    resolve_persisted_channel,
    resolve_system_prompt,
)
from corvidae.context import (
    DEFAULT_CHARS_PER_TOKEN,
    UNSENT_MARKER_LABEL,  # noqa: F401 (re-exported for tests and plugins)
    ContextWindow,
    count_tokens,
    late_check_text,
    late_tool_check_text,
    message_tokens,
    MessageType,
    NO_REASON_GIVEN,
    tool_refusal_text,
    unsent_marker_text,
    well_formed_calls,
)
from corvidae.provenance import PROVENANCE_KEY, ItemMetadata, encode, frame, load_fence_key
# Re-exported: mint_trace_id lives in a leaf module so transports can
# import it without this module; existing imports from here keep working.
from corvidae.trace import mint_trace_id  # noqa: F401
from corvidae.fork import (
    ForkRefused,
    ForkResult,
    ForksConfig,
    ForkUnavailable,
    ViewInputs,
    WindowSnapshot,
    build_fork_prompt,
    fork_body,
    looks_like_tool_call,
    parse_forks_config,
)
from corvidae.idle import IdleTracker, IdleWatch
from corvidae.thinking import apply_reasoning_history
from corvidae.checks import gather, resolve_check_allowance
from corvidae.held import LATE_CHECK_SOURCE, STUB_ANNOTATION, Contribution, HeldContext
from corvidae.hooks import (
    CorvidaePlugin,
    Refusal,
    get_dependency,
    hookimpl,
    resolve_reject_wins,
    resolve_single_result,
)
from corvidae.outbound import (
    OutboundMessage,
    OutboundProgress,
    OutboundThinking,
    OutboundToolStatus,
)
from corvidae.queue import SerialQueue
from corvidae.spill import SPILL_NAME, Cut, NotificationSpill, current_cut
from corvidae.task import Task
from corvidae.tool import (
    DEFAULT_TOOL_TIMEOUTS,
    ToolTimeouts,
    declares_read_only,
    declares_spill_reader,
    declares_untrusted_output,
    dispatch_tool_call,
)
from corvidae.tool_policy import (
    ToolView,
    build_tool_view,
    disabled_on,
    disabling_keys,
    refusal_message,
)

logger = logging.getLogger("corvidae.agent")

# Keys that belong to the framework config layer (ChannelConfig fields).
# Derived at module load time so it stays in sync when new fields are added.
FRAMEWORK_KEYS = {f.name for f in dc_fields(ChannelConfig)}

# User-facing wording: names the failure class in calm language and gives the
# user a concrete next step. The template is private because every call site
# must supply the failure it caught; there is no bare default to send.
_LLM_ERROR_TEMPLATE = (
    "Sorry — {cause}, so I couldn't process your message. "
    "Please try again in a moment."
)
# The unreachable backend is retried by the daemon (#281), so asking the user
# to resend is wrong: the answer arrives when the server is back. Used only
# when a retry was actually armed, never as a promise we cannot keep.
_LLM_RETRY_TEMPLATE = (
    "Sorry — {cause}, so I couldn't process your message yet. "
    "I'll answer as soon as the model server is back."
)
# Note: same text as MAX_ROUNDS_REACHED_MESSAGE in tools/subagent.py — kept in sync.
MAX_TURNS_FALLBACK_MESSAGE = "(max tool-calling rounds reached)"



class GenerationCutOff(Exception):
    """The model's reply was cut off mid-reasoning on both attempts."""

    def __init__(self, channel_id: str) -> None:
        super().__init__(f"reply cut off mid-reasoning twice on channel {channel_id}")
        self.channel_id = channel_id


def _describe_llm_failure(exc: Exception) -> str:
    """Map an LLM failure to a calm, human-readable cause for the user.

    Keeps Python type names out of user-facing text while still telling the
    user which class of failure happened.
    """
    # A repeated cut-off: name what happened and the remedy.
    if isinstance(exc, GenerationCutOff):
        return (
            f"the model's reply on {exc.channel_id} was cut off mid-reasoning "
            "twice (resend or rephrase your message)"
        )
    # A timeout is the most common transient failure: say so plainly.
    if isinstance(exc, TimeoutError):
        return "the model request timed out"
    # Connection failures mean the model server could not be reached at all.
    if isinstance(exc, aiohttp.ClientConnectionError):
        return "I couldn't reach the model server"
    # HTTP failures from the provider are still request failures to the user.
    if isinstance(exc, LLMHTTPError):
        return f"the model server returned an error (HTTP {exc.status})"
    # Anything else: name the class without guessing at a more specific cause.
    return "the model request failed"


def _llm_error_message(exc: Exception, retry_armed: bool = False) -> str:
    """Build the complete user-facing message for a specific LLM failure.

    The exception is required: callers always know which failure happened, so
    omitting the cause is a programming error rather than a supported default.
    ``retry_armed`` says the daemon has scheduled a re-run, which changes the
    remedy from "resend this" to "wait for the server".
    """
    template = _LLM_RETRY_TEMPLATE if retry_armed else _LLM_ERROR_TEMPLATE
    return template.format(cause=_describe_llm_failure(exc))


def _is_refusal(answer: object) -> bool:
    """The before-effect ``stop_on``: a bare False or a ``Refusal`` ends the gather."""
    return answer is False or isinstance(answer, Refusal)


class QueueItemRole(Enum):
    USER = "user"
    NOTIFICATION = "notification"


@dataclass
class QueueItem:
    """A single item in the per-channel processing queue.

    Attributes:
        role: QueueItemRole.USER for inbound messages, QueueItemRole.NOTIFICATION
            for injected events.
        content: The text content to process.
        channel: The Channel this item belongs to.
        sender: For user messages, the sender identity; None for notifications.
        source: For notifications, the origin (e.g. "task"); None for user messages.
            A log label only; the model sees ``metadata``.
        tool_call_id: For deferred tool results (background task completions).
        annotations: Extensible annotations, opaque to core. Plugins stamp their own
            keys (e.g. ``annotations["origin"]``) and read them back downstream.
        trace_id: The trace this item belongs to. None for
            notifications until dequeue-time resolution runs.
        originating: True when this item mints/owns the trace id
            (USER items, and dequeue-minted notifications). False for
            tool-result notifications that inherited an id from a prior
            item. Tracked on the item, never re-derived, so
            on_message_persisted firing discipline stays correct.
        retry: True for the re-run of a turn whose LLM call could not reach
            the backend (#281). The item is a copy of the failed one with
            ``originating=False``; its message is already in the window and
            the log, so steps 2 and 4-6 of processing skip it (the 5b
            budget ceiling still runs).
    """

    role: QueueItemRole
    content: str
    channel: Channel
    sender: str | None = None
    source: str | None = None
    tool_call_id: str | None = None
    annotations: dict = field(default_factory=dict)
    trace_id: str | None = None
    originating: bool = False
    retry: bool = False
    #: What the kernel observed about this item (corvidae/provenance.py); set
    #: only by kernel code, never from a hook argument. None only for items
    #: tests build by hand.
    metadata: ItemMetadata | None = None
    #: Whether this item's turn produced a final, sent or unsent. Kernel-owned
    #: and per item: an annotation would be inherited by every tool-result
    #: notification of the cycle through the attribution contextvar, so the
    #: later hops would never report that they ended with no final (#424).
    final_sent: bool = False


#: Backoff for re-running a turn the backend could not answer (#281): the
#: delay for attempt n is min(BASE * 2**n, MAX) seconds (5, 10, 20, 40, 60...).
TURN_RETRY_BASE_DELAY = 5.0
TURN_RETRY_MAX_DELAY = 60.0


@dataclass
class _TurnRetry:
    """The one pending retry of a channel: its item, attempt number and timer."""

    item: QueueItem
    attempt: int
    timer: Timer



#: Roles agent.mid_conversation_system_role accepts (GitHub issue #49).
MID_CONVERSATION_SYSTEM_ROLES = ("system", "user")

#: Default warm-watch period for daemon.cache_warm_seconds (issue 993);
#: 0 disables the warm watch.
DEFAULT_CACHE_WARM_SECONDS = 300.0


def _resolve_mid_conversation_system_role(agent_config: dict) -> str:
    """Read agent.mid_conversation_system_role, warning on and ignoring an
    unsupported value so a typo degrades to today's behavior."""
    role = agent_config.get("mid_conversation_system_role", "system")
    if role not in MID_CONVERSATION_SYSTEM_ROLES:
        logger.warning(
            "agent.mid_conversation_system_role %r is not one of %s; using 'system'",
            role, ", ".join(MID_CONVERSATION_SYSTEM_ROLES),
        )
        return "system"
    return role


#: The metric every failed turn emits, with ``channel`` and ``exception`` tags.
#: Both the name and the tag keys are the contract core reads (#1060).
AGENT_TURN_FAILED_METRIC = "agent.turn.failed"


class Agent(CorvidaePlugin):
    reloadable_keys = (
        "agent.chars_per_token",
        "agent.request_logprobs",
        "agent.mid_conversation_system_role",
        "agent.forks",
    )

    """Plugin that wires the agent loop into the hook system.

    Attributes:
        pm: Plugin manager instance (untyped due to pluggy limitations)
        _client: LLM client for chat completions (borrowed from LLMPlugin)
        _tools: Dict mapping tool names to async callable functions (from ToolCollectionPlugin)
        _tool_schemas: List of tool schemas for LLM function calling (from ToolCollectionPlugin)
        queues: Per-channel serial queues (dict[channel_id, SerialQueue]).
            Idle detection does not read them: Agent pushes activity and
            settle events to the kernel IdleTracker.
        _registry: ChannelRegistry, resolved in on_start via get_dependency
    """

    depends_on = frozenset({"registry", "task", "llm", "tools", "held"})

    # Class-level default so an Agent built without __init__ (as some tests do)
    # still reads as having no tracker.
    _idle: IdleTracker | None = None
    # Warm-on-idle (issue 993): same convention — an Agent built without
    # __init__ reads as having no warm state and no watch.
    _warm_pending: dict[str, ContextWindow] | None = None
    _warm_watch: IdleWatch | None = None

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm
        self._client = None
        # A per-call discriminator for the stage records (#469): a
        # trace can fork more than once under one stage (a plugin may run one
        # stage several times per trace), so (trace_id, stage) alone cannot
        # pair a start with its done.
        self._fork_seq = itertools.count(1)
        self._tools: dict[str, Callable] = {}
        self._tool_schemas: list[dict] = []
        # The ToolCollectionPlugin and the registry generation the two
        # fields above were read at (#109); None until _start_plugin runs.
        self._tools_plugin: "ToolCollectionPlugin | None" = None
        self._tools_generation: int = 0
        self.queues: dict[str, SerialQueue] = {}
        # (channel_id, tool_call_id) of tool results queued but not yet
        # processed, so deliver_tool_error never adds a second result (#173).
        self._queued_tool_results: set[tuple[str, str]] = set()
        # (channel id, call id) -> (tool name, declared untrusted), recorded at
        # dispatch so a registry change before the result cannot unfence it.
        self._dispatched_calls: dict[tuple[str, str], tuple[str, bool]] = {}
        # Set once the no-clock fallback in _check_clock has logged.
        self._warned_no_clock = False
        self._registry: ChannelRegistry | None = None
        self._max_tool_result_chars: int = 100_000
        # Per-call tool time bounds, copied from ToolCollectionPlugin at start.
        self._tool_call_timeouts: ToolTimeouts = DEFAULT_TOOL_TIMEOUTS
        self._chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
        self._base_dir = None
        # Annotation keys the model may see and the fence key, read in _start_plugin.
        self._annotation_keys: frozenset[str] = frozenset()
        self._fence_key: bytes | None = None
        self._request_logprobs: bool = False
        self._mid_conversation_system_role: str = "system"
        self._forks: ForksConfig = ForksConfig()
        # Kernel idle tracker (registered as "idle"), resolved in _start_plugin;
        # None when the plugin manager was built without one.
        self._idle: IdleTracker | None = None
        # Warm-on-idle (issue 993): pending map and watch, both rebuilt in
        # _start_plugin (None until then).
        self._warm_pending: dict[str, ContextWindow] | None = None
        self._warm_watch: IdleWatch | None = None
        # True between a completed on_start and on_stop; see `started`.
        self._started: bool = False
        # Set when the Agent has started or has stopped; on_message awaits it
        # while no client exists yet (#71). _stopping tells a waiter which.
        self._started_event: asyncio.Event = asyncio.Event()
        self._stopping: bool = False
        # Channel id -> the pending retry of its unreachable-backend turn.
        self._turn_retries: dict[str, _TurnRetry] = {}

    def waiting_work(self) -> dict[str, int]:
        """Accepted, unfinished work per channel id (zero entries omitted).

        Per channel: items on its SerialQueue (queued or in flight) plus
        TaskQueue tasks, queued or running, whose ``Task.channel`` is it.
        """
        # Channel queues: queued items plus the turn in flight.
        counts = {cid: len(q.pending_items()) for cid, q in self.queues.items()}
        # TaskQueue: tasks each channel started, queued or running.
        task_queue = getattr(self.pm.get_plugin("task"), "task_queue", None)
        if task_queue is not None:
            for cid, n in task_queue.pending_by_channel().items():
                counts[cid] = counts.get(cid, 0) + n
        return {cid: n for cid, n in counts.items() if n}

    def waiting_messages(self) -> dict[str, int]:
        """Accepted, unfinished USER items per channel id (zeros omitted)."""
        counts: dict[str, int] = {}
        # Transport messages only: notifications and tool results never count.
        for cid, q in self.queues.items():
            n = sum(1 for i in q.pending_items() if i.role == QueueItemRole.USER)
            if n:
                counts[cid] = n
        return counts

    @property
    def tools(self) -> dict[str, Callable]:
        """Public read-only access to the tool dict."""
        return self._tools

    def _tool_arg_schemas(self) -> dict[str, dict]:
        """Tool name -> its JSON schema, for argument validation (#1161)."""
        out: dict[str, dict] = {}
        for schema in self._tool_schemas:
            fn = schema.get("function") or {}
            name = fn.get("name")
            params = fn.get("parameters")
            if name and params:
                out[name] = params
        return out

    @property
    def tool_schemas(self) -> list[dict]:
        """Public read-only access to tool schemas."""
        return self._tool_schemas

    @property
    def started(self) -> bool:
        """True once on_start has completed, False again after on_stop.

        Runtime broadcasts on_start to every plugin concurrently and only
        then starts Agent, so a producer whose background task begins in
        its own on_start (SchedulerPlugin) can run before the queues have
        a registry and client. Such producers wait for this before
        calling on_notify.
        """
        return self._started

    def _note_activity(self, channel_id: str) -> None:
        """Tell the idle tracker that ``channel_id`` has an inbound item."""
        # No tracker means idle signals are off; nothing to report.
        if self._idle is None:
            return
        self._idle.note_activity(channel_id)

    def _note_settled(self, channel: Channel) -> None:
        """Tell the idle tracker ``channel`` is quiet, if no work remains on it."""
        if self._idle is None:
            return
        # Another queued item means the channel still has work to do.
        queue = self.queues.get(channel.id)
        if queue is not None and not queue.is_empty:
            return
        # Outstanding tool calls (subagent tasks included) are in-flight work;
        # their results arrive via on_notify and settle the channel again.
        # Known edge: ACP's cancel_prompt clears pending_tool_call_ids without
        # processing an item, so that channel stays busy until its next item.
        if channel.pending_tool_call_ids:
            return
        self._idle.note_settled(channel.id)

    async def _resolve_register(
        self, channel: Channel, configured: str | list[str] | None, base_dir: Path
    ) -> str:
        """The register text for a starting conversation on ``channel``.

        A configured ``register_prompt`` (any layer) replaces the owning
        transport's shipped default; an explicit empty one switches it off.
        Unconfigured, the transport's default applies, else none. A file
        that can't be read degrades to no register, with a warning.
        """
        # Not configured anywhere: ask the owning transport for its default.
        if configured is None:
            return await self.pm.ahook.resolve_register_prompt(channel=channel) or ""
        # Explicitly empty: no register, without resolving an empty list.
        if not configured:
            return ""
        try:
            return resolve_system_prompt(configured, base_dir)
        except (OSError, UnicodeDecodeError) as exc:
            # Rescue: start the conversation on the identity alone.
            logger.warning(
                "channel %s: register_prompt %r could not be read (%s: %s); "
                "starting with no register — check the path in agent.yaml "
                "(relative paths resolve against the config directory)",
                channel.id, configured, type(exc).__name__, exc,
                extra={"channel": channel.id},
            )
            return ""

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        agent_config = config.get("agent", {})
        self._chars_per_token = agent_config.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN)
        # Static operator-only flag (not a per-channel runtime tunable, so it
        # does not go through resolve_tunable). Agent retains no config dict —
        # on_init extracts derived scalars only — so step 7 reads this scalar.
        self._request_logprobs = agent_config.get("request_logprobs", False)
        # Role for non-leading system messages at prompt build (issue #49).
        self._mid_conversation_system_role = _resolve_mid_conversation_system_role(agent_config)
        # agent.forks: static operator flags (validated at startup by
        # validate_agent_config, so a bad section never gets this far).
        self._forks = parse_forks_config(agent_config)

    async def on_start(self, config: dict) -> None:
        await self._start_plugin(config)

    @hookimpl
    async def on_message(self, channel, sender: str, text: str, trace_id: str) -> None:
        # The transport mints the id. A missing one would silently break the
        # transport's link between this message and its lifecycle hooks, so
        # fail loudly -- before the readiness check, so a mis-wired transport
        # is caught even while the agent is starting.
        if not trace_id:
            raise ValueError("on_message requires a non-empty trace_id from the transport")

        # A transport can deliver from its own on_start (step 11), before the
        # Agent starts (step 12). Hold here, inside on_message, so every
        # transport is covered at one point and admission still fires before
        # on_message returns once the Agent starts (transports release their
        # typing slot in a finally if it hasn't).
        # Gate on _started, not _client: on_config_reload sets _client even
        # before the Agent has started, while _registry/_tools are still unset.
        if not self._started:
            await self._started_event.wait()
            if self._stopping or not self._started:
                # Agent is stopping or never started: nothing will process this.
                logger.warning(
                    "message on channel %s (trace_id %s) was not processed: "
                    "the agent was stopping or never started; resend it after the "
                    "daemon is running",
                    channel.id, trace_id,
                    extra={"channel": channel.id, "trace_id": trace_id},
                )
                return

        logger.info(
            "on_message received",
            extra={"channel": channel.id, "sender": sender},
        )

        # Hook: should_process_message (broadcast, reject-wins)
        results = await self.pm.ahook.should_process_message(
            channel=channel, sender=sender, text=text, trace_id=trace_id,
        )
        gate_result = resolve_reject_wins(results)
        if gate_result is False:
            logger.info(
                "message rejected by should_process_message hook",
                extra={"channel": channel.id, "sender": sender},
            )
            # Observe hook: fail-soft, logged with the plugin that raised (#1094, #1097).
            await self.pm.ahook.on_message_rejected(
                channel=channel, trace_id=trace_id, sender=sender, text=text,
            )
            return

        # Observe hook, as above (#1094, #1097).
        await self.pm.ahook.on_message_admitted(
            channel=channel, trace_id=trace_id, sender=sender, text=text,
        )

        item = QueueItem(
            role=QueueItemRole.USER,
            content=text,
            channel=channel,
            sender=sender,
            trace_id=trace_id,
            originating=True,
            metadata=ItemMetadata(
                sender=sender,
                sender_name=channel.sender_names.get(sender),
                channel_name=channel.name,
                addressed=channel.addressed,
            ),
        )
        # The gate admitted the item: the channel is busy from here.
        self._note_activity(channel.id)
        queue = self._get_or_create_queue(channel)
        await queue.enqueue(item)

    @hookimpl
    async def on_notify(
        self,
        channel,
        source: str,
        text: str,
        tool_call_id: str | None,
        annotations: dict | None,
    ) -> None:
        """Enqueue a notification item on the channel's queue.

        A tool result (``tool_call_id`` set) over ``tools.max_result_chars``
        is cut here and its full text spilled (#575), so the cut is recorded
        in the row's provenance and the header is rendered from it.
        """
        metadata = self._notification_metadata(channel, tool_call_id)
        # A result that read a spill file back names where it came from (#576).
        if tool_call_id and metadata.untrusted:
            metadata = await self._stamp_spill_source(channel, tool_call_id, metadata)
        if tool_call_id and len(text) > self._max_tool_result_chars:
            text, metadata = await self._cut_tool_result(channel, source, text, metadata)
        item = QueueItem(
            role=QueueItemRole.NOTIFICATION,
            content=text,
            channel=channel,
            source=source,
            tool_call_id=tool_call_id,
            annotations=annotations or {},
            metadata=metadata,
        )
        logger.debug(
            "on_notify received",
            extra={
                "channel": item.channel.id,
                "source": item.source,
                "tool_call_id": item.tool_call_id,
                "content_length": len(item.content),
            },
        )
        # Notifications (scheduler, task completions) are inbound work too.
        self._note_activity(channel.id)
        queue = self._get_or_create_queue(channel)
        await queue.enqueue(item)
        # Remember a queued tool result until it is processed. No await may
        # come before this point: deliver_tool_error relies on the record
        # existing by the time a failed on_notify broadcast returns.
        if tool_call_id:
            self._queued_tool_results.add((channel.id, tool_call_id))

    async def deliver_tool_error(
        self,
        channel,
        tool_call_id: str,
        text: str,
        annotations: dict | None,
        *,
        known_pending: bool = False,
    ) -> bool:
        """Queue an error tool result when on_notify failed to deliver one (#173).

        Enqueues straight onto the channel's serial queue, not through the
        on_notify broadcast that just failed. Does nothing when a result for
        ``tool_call_id`` is already queued (another plugin's hookimpl raised
        after this Agent's succeeded) or the id is no longer pending, so the
        model never sees two results for one call. Returns True if it queued.

        ``known_pending`` is for a caller answering a call the process before
        this one dispatched, which is the restart plugin's case (#1102): a
        fresh channel has an empty ``pending_tool_call_ids`` by construction,
        so the pending check would drop exactly the result that caller came to
        deliver. Only the already-queued check still applies, and it is the one
        that stops a second result.
        """
        if (channel.id, tool_call_id) in self._queued_tool_results:
            return False
        if not known_pending and tool_call_id not in channel.pending_tool_call_ids:
            return False
        item = QueueItem(
            role=QueueItemRole.NOTIFICATION,
            content=text,
            channel=channel,
            source="task",
            tool_call_id=tool_call_id,
            annotations=annotations or {},
            metadata=self._tool_result_metadata(channel, tool_call_id),
        )
        queue = self._get_or_create_queue(channel)
        await queue.enqueue(item)
        self._queued_tool_results.add((channel.id, tool_call_id))
        # The error result is inbound work like any notification.
        self._note_activity(channel.id)
        return True

    async def _stamp_spill_source(
        self, channel, tool_call_id: str, metadata: ItemMetadata
    ) -> ItemMetadata:
        """Stamp the source of the spill file a tool call read onto its result.

        Only a tool that declares it reads spill files is stamped, and the file
        is the one argument that is, whole, a spill-directory path. The source
        is the one recorded on the log row that cut it (#576). Anything less
        certain stamps nothing, because a wrong source is worse than none: no
        spill file in the call, two of them, no row, or a log that cannot be
        read. Those last cases are logged, since the result is then fenced
        without a source line; the lookup is advisory, so it never fails the
        result.
        """
        spill = self.pm.get_plugin("spill")
        if not isinstance(spill, NotificationSpill):
            return metadata
        if not declares_spill_reader(self._tools.get(metadata.tool or "")):
            return metadata
        names = self._spill_files_named_by_call(channel, tool_call_id, spill)
        if len(names) != 1:
            return metadata
        [name] = names
        finder = getattr(self.pm.get_plugin("persistence"), "find_spill_source", None)
        try:
            source = await finder(name) if callable(finder) else None
        except Exception as exc:
            logger.warning(
                "channel %s: looking up the source of spill file %s for tool call %s "
                "failed (%s), so the result is fenced without a source line; check "
                "that the session database is readable",
                channel.id, name, tool_call_id, type(exc).__name__,
                exc_info=True, extra={"channel": channel.id},
            )
            return metadata
        if source is None:
            logger.warning(
                "channel %s: no source is recorded for spill file %s, so the result "
                "of tool call %s is fenced without a source line; the log row that "
                "cut it was pruned, predates source recording, or there is no "
                "persistence service",
                channel.id, name, tool_call_id, extra={"channel": channel.id},
            )
            return metadata
        return dataclasses.replace(metadata, spill_source=source)

    def _spill_files_named_by_call(
        self, channel, tool_call_id: str, spill: NotificationSpill
    ) -> set[str]:
        """The spill files, by name, that the arguments of a tool call are.

        An argument counts only when the whole value is a path directly inside
        the spill directory with a service-written name. Text that merely
        contains such a path (a URL, a longer string, a path with a prefix or
        suffix) does not: the path is shown to the model in the cut header, so
        outside text can carry it.
        """
        conv = channel.conversation
        for msg in reversed(conv.messages if conv is not None else []):
            for call in well_formed_calls(msg):
                if call["id"] != tool_call_id:
                    continue
                function = call.get("function")
                function = function if isinstance(function, dict) else {}
                try:
                    args = json.loads(function.get("arguments") or "{}")
                except (TypeError, ValueError):
                    return set()
                values = [v for v in args.values() if isinstance(v, str)] if isinstance(args, dict) else []
                # abspath is lexical, so it normalises ./ and relative spellings
                # without touching the filesystem.
                paths = [Path(os.path.abspath(v)) for v in values if v]
                return {
                    p.name for p in paths
                    if p.parent == spill.dir and SPILL_NAME.fullmatch(p.name)
                }
        return set()

    async def _cut_tool_result(
        self, channel, source: str, text: str, metadata: ItemMetadata
    ) -> tuple[str, ItemMetadata]:
        """Cut a tool result to the cap, spill its full text, and record the cut."""
        limit = self._max_tool_result_chars
        spill = self.pm.get_plugin("spill")
        if isinstance(spill, NotificationSpill):
            cut = await spill.cut(
                text, limit=limit, source=f"tool result ({metadata.tool or source})",
                can_read=spill.can_read(channel), channel=channel,
            )
        else:
            # The Runtime always registers the service; a bare plugin manager
            # (tests, embedders) still gets the cut and the header.
            logger.warning(
                "channel %s: tool result of %d characters cut to %d with no spill "
                "service registered, so the full text was not saved; register "
                "NotificationSpill as 'spill' to keep it",
                channel.id, len(text), limit, extra={"channel": channel.id},
            )
            cut = Cut(shown=limit, total=len(text))
        return text[:limit], dataclasses.replace(
            metadata,
            cut_shown=cut.shown,
            cut_total=cut.total,
            spill_path=cut.path,
            spill_chars=cut.spilled,
            spill_failed=True if cut.failed else None,
            cut_source=cut.source,
            page_chars=cut.page_chars,
        )

    def _notification_metadata(self, channel, tool_call_id: str | None) -> ItemMetadata:
        """What the kernel can certify about a notification: the attribution of
        the code that called on_notify, or the call a tool result answers."""
        if tool_call_id:
            return self._tool_result_metadata(channel, tool_call_id)
        attribution = get_attribution()
        # A notification the spill service cut carries what it did with it.
        cut = current_cut()
        return ItemMetadata(
            origin_channel=attribution.get("channel_id"),
            origin_trace=attribution.get("trace_id"),
            cut_shown=cut.shown if cut else None,
            cut_total=cut.total if cut else None,
            spill_path=cut.path if cut else None,
            spill_chars=cut.spilled if cut else None,
            spill_failed=True if cut and cut.failed else None,
            cut_source=cut.source if cut else None,
            page_chars=cut.page_chars if cut else None,
        )

    def _tool_result_metadata(self, channel, tool_call_id: str) -> ItemMetadata:
        """The tool and the other registered channel that the call answered by
        ``tool_call_id`` named, from the dispatch-time record and the window.

        The name and the untrusted flag come from the dispatch-time record when
        there is one; without it (a repeat delivery) the name comes from the
        window and the result is not marked untrusted. A call in neither gives
        empty metadata.
        """
        recorded = self._dispatched_calls.get((channel.id, tool_call_id))
        untrusted = True if recorded and recorded[1] else None
        conv = channel.conversation
        for msg in reversed(conv.messages if conv is not None else []):
            for call in well_formed_calls(msg):
                if call["id"] != tool_call_id:
                    continue
                function = call.get("function")
                function = function if isinstance(function, dict) else {}
                try:
                    args = json.loads(function.get("arguments") or "{}")
                except (TypeError, ValueError):
                    logger.warning(
                        "arguments of tool call %s on channel %s are not JSON; "
                        "its result renders without a target",
                        tool_call_id, channel.id, extra={"channel": channel.id},
                    )
                    args = {}
                name = function.get("name")
                target = next(
                    (
                        v for v in (args.values() if isinstance(args, dict) else ())
                        if isinstance(v, str) and v != channel.id and self._registry.get(v)
                    ),
                    None,
                )
                if recorded:
                    name = recorded[0]
                return ItemMetadata(
                    tool=name if isinstance(name, str) else None,
                    target=target, untrusted=untrusted,
                )
        # The call row is gone (compaction): the record alone names the call.
        if recorded:
            return ItemMetadata(tool=recorded[0], untrusted=untrusted)
        return ItemMetadata()

    def _get_or_create_queue(self, channel) -> SerialQueue:
        """Return existing SerialQueue for channel or create and start a new one."""
        channel_id = channel.id
        if channel_id not in self.queues:
            q = SerialQueue()
            q.start(self._process_queue_item)
            self.queues[channel_id] = q
        return self.queues[channel_id]

    def _build_conversation_message(
        self, item: QueueItem
    ) -> tuple[dict, str] | None:
        """Build the conversation message dict and request_text from a QueueItem.

        Returns (conversation_message, request_text), or None if the item role
        is unrecognized (logs an error in that case).
        """
        if item.role == QueueItemRole.USER:
            conversation_message = {"role": "user", "content": item.content}
            request_text = item.content
        elif item.role == QueueItemRole.NOTIFICATION:
            if item.tool_call_id:
                conversation_message = {
                    "role": "tool",
                    "tool_call_id": item.tool_call_id,
                    "content": item.content,
                }
            else:
                conversation_message = {"role": "system", "content": item.content}
            request_text = item.content
        else:
            logger.error("_build_conversation_message: unknown item role %r", item.role)
            return None
        # Only the annotation keys a plugin declared model-visible are stored.
        if item.metadata is not None:
            conversation_message[PROVENANCE_KEY] = encode(item.metadata, {
                k: str(v) for k, v in item.annotations.items() if k in self._annotation_keys
            })
        return conversation_message, request_text

    def _warn_compaction_failed(self, channel: Channel, exc: BaseException) -> None:
        """Log the one WARNING for a compaction attempt that failed (#400).

        Names the channel and the exception type, as PRD §3.3.2 and AGENTS.md
        require: the traceback alone does not say which channel stopped
        compacting, which is what a reader needs when one channel repeats it.
        """
        logger.warning(
            "compaction failed for channel %s (%s); skipping this turn — the "
            "window stays as it is and compaction is retried on a later turn "
            "(see the traceback for where)",
            channel.id, type(exc).__name__,
            exc_info=True,
            extra={"channel": channel.id},
        )

    def _warm_period(self, daemon_cfg: dict) -> float:
        """Resolve daemon.cache_warm_seconds: absent -> default; 0 -> disabled;
        invalid -> warn and use the default (never raise on config)."""
        raw = daemon_cfg.get("cache_warm_seconds", DEFAULT_CACHE_WARM_SECONDS)
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(raw)
        ):
            logger.warning(
                "daemon.cache_warm_seconds is not a finite number: %r; using %s",
                raw, DEFAULT_CACHE_WARM_SECONDS,
            )
            return DEFAULT_CACHE_WARM_SECONDS
        if raw < 0:
            logger.warning(
                "daemon.cache_warm_seconds is negative: %r; using %s",
                raw, DEFAULT_CACHE_WARM_SECONDS,
            )
            return DEFAULT_CACHE_WARM_SECONDS
        return float(raw)

    async def _warm_if_pending(self, channel_id: str) -> None:
        """Prefill-only warm call for a channel whose window shrank under
        compaction (issue 993).

        The window goes out as the next turn would build it, generation capped
        to one token; the flag clears only on success, so a failed warm retries
        on the watch's next repeat fire. Exceptions are contained here because
        the tracker re-arms only when the callback returns. The request takes
        the channel's lease (#363) — a warm extends this channel's prefix, like
        a fork does.
        """
        conv = self._warm_pending.get(channel_id) if self._warm_pending else None
        if conv is None:
            return
        attribution_token = set_attribution(stage="cache_warm", channel_id=channel_id)
        try:
            messages = conv.build_prompt(
                mid_conversation_system_role=self._mid_conversation_system_role,
            )
            with lease_scope(channel_id):
                await self._client.chat(messages, extra_body={"max_tokens": 1})
        except Exception as exc:
            logger.warning(
                "cache warm failed for channel %s; flag kept for retry (%s)",
                channel_id, exc,
            )
        else:
            self._warm_pending.pop(channel_id, None)
            logger.info(
                "cache warm issued for channel %s (%d rows prefilled)",
                channel_id, len(messages),
            )
        finally:
            reset_attribution(attribution_token)

    def _warn_over_budget(
        self, channel: Channel, conv: ContextWindow, max_ctx: int,
        dropped: list[dict], truncated: bool,
    ) -> None:
        """Log the one WARNING for a fit_to_budget application (#308)."""
        # Message_log id range of the dropped rows, when they carry ids.
        ids = [
            m["_db_id"] for m in dropped
            if isinstance(m, dict) and isinstance(m.get("_db_id"), int)
        ]
        if not dropped:
            what = "dropped no rows"
        elif ids:
            what = (
                f"dropped {len(dropped)} oldest rows from memory (message_log "
                f"ids {min(ids)}-{max(ids)}; the log keeps them)"
            )
        else:
            what = (
                f"dropped {len(dropped)} oldest rows from memory (no "
                "message_log ids (rows not saved))"
            )
        if truncated:
            newest_id = conv.messages[-1].get("_db_id")
            what += (
                "; truncated the newest row (message_log id "
                f"{newest_id if isinstance(newest_id, int) else 'unsaved'}) to fit"
            )
        # Still over budget: say so with the numbers, nothing more to remove.
        remedy = "Raise max_context_tokens (agent-wide or this channel's override)"
        if conv.token_estimate() > max_ctx:
            sys_tokens = count_tokens(conv.system_prompt)
            if sys_tokens > max_ctx:
                what += (
                    f"; still over budget: the system prompt alone ({sys_tokens} "
                    f"tokens) exceeds the {max_ctx} budget; sent as is"
                )
                remedy += ", shorten the system prompt"
            else:
                newest_tokens = message_tokens(conv.messages[-1], conv.fence_key) if conv.messages else 0
                what += (
                    f"; still over budget: system prompt {sys_tokens} tokens, "
                    f"newest row {newest_tokens} tokens, budget {max_ctx}; sent as is"
                )
        logger.warning(
            "context window for %s was over the %d token budget after "
            "compaction: %s. %s, or check why compaction did not bring the "
            "window down (see earlier log lines).",
            channel.id, max_ctx, what, remedy,
            extra={"channel": channel.id},
        )


    async def _run_turn(
        self,
        channel: Channel,
        messages: list[dict],
        tool_schemas: list[dict],
        llm_overrides: dict | None,
        item: QueueItem | None = None,
    ) -> AgentTurnResult | None:
        """Call run_agent_turn and handle LLM errors.

        Returns the AgentTurnResult on success, or None on error (error message
        already sent to the channel via the send hook, unless a
        should_send_response gate vetoed the "error" emission). ``item``
        supplies the trace id and annotations for that gate.
        """
        try:
            result = await run_agent_turn(self._client, messages, tool_schemas, extra_body=llm_overrides)
            # A final reply that reopened reasoning after its answer is
            # discarded and re-run once when the main profile's reasoning_reopened is
            # "rerun"; the client already cut and logged it, and a second
            # reopen is simply the cut text (#348).
            if (
                result.reasoning_reopened
                and not result.tool_calls
                and getattr(self._client, "reasoning_reopened", "truncate") == "rerun"
            ):
                logger.warning(
                    "reply on channel %s reopened reasoning after its answer; "
                    "discarding the cut reply and re-running once",
                    channel.id,
                    extra={"channel": channel.id},
                )
                messages.pop()
                result = await run_agent_turn(self._client, messages, tool_schemas, extra_body=llm_overrides)
            # A reply cut off mid-reasoning (no tool calls) is re-run once with
            # the same messages; run_agent_turn appended the failed message, so
            # drop it first. A second cut-off raises into the LLM-error path.
            if result.reasoning_unfinished and not result.tool_calls:
                logger.warning(
                    "reply cut off mid-reasoning on channel %s "
                    "(completion_tokens %s, response %r); re-running once",
                    channel.id,
                    (result.usage or {}).get("completion_tokens"),
                    (result.message.get("reasoning_content") or ""),
                    extra={"channel": channel.id},
                )
                messages.pop()
                result = await run_agent_turn(self._client, messages, tool_schemas, extra_body=llm_overrides)
                if result.reasoning_unfinished and not result.tool_calls:
                    raise GenerationCutOff(channel.id)
        except Exception as exc:
            # One event per failed turn, a failed retry included -- emitted first,
            # so neither the retry branch below nor the error gate can suppress
            # it (#1060). Fail-soft comes from the dispatch: a raising consumer is
            # logged against its plugin and the turn's error handling continues.
            await self.pm.ahook.on_metrics(
                name=AGENT_TURN_FAILED_METRIC,
                value=1.0,
                tags={"channel": channel.id, "exception": type(exc).__name__},
            )
            unreachable = is_backend_unreachable(exc)
            if item is not None and item.retry:
                # A failed retry sends nothing (the fallback went out on the
                # first failure).
                if unreachable:
                    # Still unreachable: back off further; the schedule logs
                    # the one WARNING.
                    self._schedule_turn_retry(channel, item, exc)
                else:
                    # Some other failure ends the retries.
                    logger.warning(
                        "retry of turn on channel %s (trace_id %s) failed with %s; "
                        "not retrying — the user can resend the message",
                        channel.id, item.trace_id, type(exc).__name__,
                        exc_info=True,
                        extra={"channel": channel.id, "trace_id": item.trace_id},
                    )
                    self._turn_retries.pop(channel.id, None)
                return None
            logger.exception("run_agent_turn failed for channel %s", channel.id)
            # Schedule the retry before the error gate: a vetoed fallback
            # returns early below and must not cancel the retry.
            retry_armed = False
            if unreachable and item is not None:
                retry_armed = self._schedule_turn_retry(channel, item, exc)
            # The error hook is optional policy: if it raises, fall back to the
            # default message rather than leaving the user with silence.
            try:
                error_msg = await self.pm.ahook.resolve_llm_error(channel=channel, error=exc)
            except Exception:
                logger.warning(
                    "resolve_llm_error hook failed",
                    exc_info=True,
                    extra={"channel": channel.id},
                )
                error_msg = None
            if error_msg is None:
                # Build a complete message with the human-readable failure class.
                error_msg = _llm_error_message(exc, retry_armed=retry_armed)
            # Per-emission gate: a veto suppresses this unpersisted send and
            # nothing else — no assistant message exists on this path.
            if not await self._gate_send(channel, error_msg, "error", item):
                logger.info(
                    "error fallback not sent: vetoed by should_send_response",
                    extra={"channel": channel.id},
                )
                return None
            try:
                await self.pm.ahook.send(
                    channel=channel,
                    event=OutboundMessage(
                        text=error_msg,
                        trace_id=item.trace_id if item is not None else None,
                    ),
                )
            except Exception:
                logger.warning(
                    "send hook failed on error path",
                    exc_info=True,
                    extra={"channel": channel.id},
                )
            return None
        # Any successful turn makes a pending retry of this channel redundant.
        self._cancel_turn_retry(channel.id)
        return result

    def _cancel_turn_retry(self, channel_id: str) -> None:
        """Drop the channel's pending retry and cancel its timer (no-op if fired)."""
        state = self._turn_retries.pop(channel_id, None)
        if state is not None:
            state.timer.cancel()

    def _schedule_turn_retry(
        self, channel: Channel, item: QueueItem, exc: Exception
    ) -> bool:
        """Arm a timer that re-enqueues ``item`` as a retry after a backoff delay.

        Returns whether a retry is now pending. False means the caller must
        not promise one: the fallback text depends on it.
        """
        # Resolved lazily: test helpers mark the Agent started without _start_plugin.
        # shortcut: hand-built plugin managers omit the clock; make it strict
        # (depends_on) if a non-Runtime entry point appears
        clock = self.pm.get_plugin("clock")
        if not isinstance(clock, Clock):
            logger.warning(
                "turn on channel %s (trace_id %s) will not be retried: "
                "no kernel clock registered (name 'clock'); Runtime registers one",
                channel.id, item.trace_id,
                extra={"channel": channel.id, "trace_id": item.trace_id},
            )
            return False
        state = self._turn_retries.get(channel.id)
        if state is not None and state.item is item:
            # Another failure of the same retry: back off further.
            attempt = state.attempt + 1
            retry_item = state.item
        else:
            # A newer failed turn supersedes any older pending retry; its
            # window already holds the older message.
            if state is not None:
                state.timer.cancel()
            attempt = 0
            retry_item = replace(item, originating=False, retry=True)
        delay = min(TURN_RETRY_BASE_DELAY * 2**attempt, TURN_RETRY_MAX_DELAY)

        async def fire() -> None:
            # Never enqueue after on_stop: the queues are gone and so is the client.
            if not self._started:
                return
            # Enqueue (not call) to keep the channel's serial ordering.
            await self._get_or_create_queue(channel).enqueue(retry_item)
            self._note_activity(channel.id)

        timer = clock.call_later(delay, fire, name=f"turn-retry:{channel.id}")
        self._turn_retries[channel.id] = _TurnRetry(retry_item, attempt, timer)
        logger.warning(
            "turn on channel %s (trace_id %s) could not reach the LLM backend (%s); "
            "retrying in %g s — check that the server at llm.providers.<provider>.base_url is "
            "running and has its model loaded",
            channel.id, item.trace_id, type(exc).__name__, delay,
            extra={
                "channel": channel.id, "trace_id": item.trace_id,
                "attempt": attempt, "delay": delay,
            },
        )
        return True

    async def _gate_send(
        self,
        channel: Channel,
        text: str,
        emission: str,
        item: QueueItem | None,
    ) -> bool:
        """Fire should_send_response; return True when ``text`` may be sent.

        Reject-wins over every implementation. A raising hook fails open:
        an outbound gate that breaks must never silence the agent, so the
        failure is logged and the emission goes out.
        """
        trace_id = item.trace_id if item is not None else None
        annotations = item.annotations if item is not None else {}
        # The final firing runs under the channel's check allowance (#1162).
        if emission == "final":
            return await self._gate_final(channel, text, trace_id, annotations)
        try:
            results = await self.pm.ahook.should_send_response(
                channel=channel, text=text, emission=emission,
                trace_id=trace_id, annotations=annotations,
            )
            verdict = resolve_reject_wins(results)
        except Exception:
            logger.warning(
                "should_send_response hook failed for the %s emission on %s; "
                "sending it anyway",
                emission, channel.id,
                exc_info=True,
                extra={"channel": channel.id, "emission": emission, "trace_id": trace_id},
            )
            return True
        return verdict is not False

    def _check_clock(self) -> Clock:
        """The kernel clock the check allowance runs on.

        shortcut: hand-built plugin managers (tests) register no clock; they
        get a real Clock, whose timers Clock.close never reaches. Runtime
        always registers one, so this is logged at debug, once, rather than
        warning on every test that builds its own manager; make the clock a
        strict dependency if a non-Runtime entry point appears.
        """
        clock = self.pm.get_plugin("clock")
        if isinstance(clock, Clock):
            return clock
        if not self._warned_no_clock:
            self._warned_no_clock = True
            logger.debug(
                "no kernel clock registered (name 'clock'); veto checks run on a "
                "private real-time clock that shutdown does not stop. Runtime "
                "registers one",
            )
        return Clock()

    async def _gate_final(
        self, channel: Channel, text: str, trace_id: str | None, annotations: dict
    ) -> bool:
        """The final firing of should_send_response, under the check allowance.

        Returns True when ``text`` may be sent. Verdicts that arrive in time
        resolve reject-wins, and an in-time refusal ends the wait at once; a
        refusal (``Refusal`` or bare ``False``) that
        arrives later is held for the channel's next turn (the held store).
        """
        assert self._registry is not None
        held = get_dependency(self.pm, "held", HeldContext)

        async def on_late(plugin_name: str, verdict: object) -> None:
            # A late refusal still reaches the channel, a bare False included
            # (it refuses with no reason, #1201); the miss is already counted.
            if verdict is False or isinstance(verdict, Refusal):
                reason = verdict.reason if isinstance(verdict, Refusal) else NO_REASON_GIVEN
                await held.hold_late(
                    channel, LATE_CHECK_SOURCE, late_check_text(text, plugin_name, reason)
                )

        gathered = await gather(
            self.pm, "should_send_response",
            channel=channel,
            kwargs={
                "channel": channel, "text": text, "emission": "final",
                "trace_id": trace_id, "annotations": annotations,
            },
            allowance=resolve_check_allowance(self.pm, self._registry, channel),
            clock=self._check_clock(),
            on_late=on_late,
            phase="before_effect",
            stop_on=_is_refusal,
        )
        return resolve_reject_wins(gathered.results) is not False

    async def check_tool_call(
        self, channel: Channel, tool_name: str, arguments: dict, trace_id: str | None
    ) -> str | None:
        """Offer one validated tool call to should_execute_tool (#148).

        PRD §3.5.12. Every implementation runs under the channel's check
        allowance (``gather``). Returns the refusal text the call's result
        carries when any in-time verdict refuses, else None and the call
        runs. A refusal (``Refusal`` or bare ``False``) that arrives after the
        allowance refuses nothing;
        it is held for the channel's next turn (the held store). Every
        dispatch path passes this as dispatch_tool_call's ``check``.
        """
        assert self._registry is not None
        held = get_dependency(self.pm, "held", HeldContext)

        async def on_late(plugin_name: str, verdict: object) -> None:
            # A late refusal still reaches the channel, a bare False included
            # (it refuses with no reason); the miss is already counted.
            if verdict is False or isinstance(verdict, Refusal):
                reason = verdict.reason if isinstance(verdict, Refusal) else NO_REASON_GIVEN
                await held.hold_late(
                    channel, LATE_CHECK_SOURCE,
                    late_tool_check_text(tool_name, arguments, plugin_name, reason),
                )

        gathered = await gather(
            self.pm, "should_execute_tool",
            channel=channel,
            kwargs={
                "channel": channel, "tool_name": tool_name,
                "arguments": arguments, "trace_id": trace_id,
            },
            allowance=resolve_check_allowance(self.pm, self._registry, channel),
            clock=self._check_clock(),
            on_late=on_late,
            phase="before_effect",
            stop_on=_is_refusal,
        )
        results = gathered.results
        if resolve_reject_wins(results) is not False:
            return None
        # Any refusal wins; name every reason, a bare False as having none.
        reasons = [
            r.reason if isinstance(r, Refusal) else NO_REASON_GIVEN
            for r in results
            if r is False or isinstance(r, Refusal)
        ]
        logger.info(
            "refused tool %s on %s by a should_execute_tool check: %s",
            tool_name, channel.id, "; ".join(reasons),
            extra={"channel": channel.id, "tool": tool_name, "trace_id": trace_id},
        )
        return tool_refusal_text(tool_name, reasons)

    def _can_append(self, channel: Channel) -> bool:
        """Whether text appended to ``channel``'s window now is safe (R3.3).

        True when no call on the channel is waiting for its result: then
        nothing appended can fall between a tool call and its result. The
        dispatched-call record is what is checked, not the pending set: every
        pending call is in it until its result is processed, and ACP's
        cancel_prompt clears the pending set while tools keep running.
        """
        return not any(cid == channel.id for cid, _ in self._dispatched_calls)

    async def _compose_held(
        self, channel: Channel, conv: ContextWindow, item: QueueItem
    ) -> None:
        """Step 6, before compose: gather contributions and admit held text (#1176).

        Every implementation of ``before_compose`` is called under the
        channel's check allowance. On a turn that can append, the held store
        admits what is due plus the in-time contributions. On one that cannot
        (a call is outstanding), the contributions are held for the next turn
        that can, and a held-text stub that arrived mid-call is deferred.
        """
        assert self._registry is not None
        held = get_dependency(self.pm, "held", HeldContext)
        annotations = item.annotations or {}

        async def on_late(plugin_name: str, answer: object) -> None:
            # A late contribution is held for the next turn; it wakes nothing.
            if isinstance(answer, Contribution):
                await held.hold_contribution(channel, answer, trace_id=item.trace_id)
            elif answer is not None:
                logger.warning(
                    "before_compose implementation %s returned %s on channel %s; "
                    "dropped. Return a corvidae.held.Contribution or None",
                    plugin_name, type(answer).__name__, channel.id,
                    extra={"channel": channel.id},
                )

        gathered = await gather(
            self.pm, "before_compose",
            channel=channel,
            kwargs={
                "channel": channel, "trace_id": item.trace_id, "annotations": annotations,
            },
            allowance=resolve_check_allowance(self.pm, self._registry, channel),
            clock=self._check_clock(),
            on_late=on_late,
            phase="before_compose",
        )
        held.hold_stragglers(channel.id, gathered.stragglers)
        # Only a Contribution counts; anything else non-None is a plugin bug.
        contributions = [r for r in gathered.results if isinstance(r, Contribution)]
        stray = [r for r in gathered.results if r is not None and not isinstance(r, Contribution)]
        for answer in stray:
            logger.warning(
                "a before_compose implementation returned %s on channel %s; dropped. "
                "Return a corvidae.held.Contribution or None",
                type(answer).__name__, channel.id, extra={"channel": channel.id},
            )
        origin = annotations.get("origin")
        # A turn that can append admits now (R3.3).
        if self._can_append(channel):
            await held.admit_for_turn(
                channel, conv, trace_id=item.trace_id, origin=origin,
                contributions=contributions,
            )
            return
        # A call is outstanding: nothing may land between it and its result.
        for contribution in contributions:
            await held.hold_contribution(channel, contribution, trace_id=item.trace_id)
        # A held-text stub, recognised by the kernel's key and never by its
        # origin, has spent its wake: have the store re-fire it later.
        if (
            item.role == QueueItemRole.NOTIFICATION
            and not item.tool_call_id
            and STUB_ANNOTATION in annotations
            and origin is not None
        ):
            held.stub_deferred(channel, origin)

    async def _append_unsent_marker(
        self, channel: Channel, emission: str, text: str
    ) -> None:
        """Append and persist the not-sent marker for a vetoed emission.

        A CONTEXT system row, persisted like any other, so it reloads with
        the window and the model never cites the unsent text as said. Core
        appends it directly rather than through a plugin, so every gate's
        veto gets one.
        """
        conv = channel.conversation
        if conv is None:
            return
        marker = {"role": "system", "content": unsent_marker_text(emission, text)}
        conv.append(marker, MessageType.CONTEXT)
        # Hold the window row itself (append stores a tagged copy) before the
        # await below: anything appended to the window while the row persists
        # would otherwise be what `messages[-1]` names when the id comes back,
        # and the marker's log id would land on its neighbour (#517).
        window_row = conv.messages[-1]
        try:
            results = await self.pm.ahook.persist_message(
                channel=channel, message=marker, message_type=MessageType.CONTEXT,
            )
            rowid = resolve_single_result(results, "persist_message")
            if rowid is not None:
                window_row["_db_id"] = rowid
        except Exception:
            logger.warning(
                "persist_message hook failed for the not-sent marker on %s",
                channel.id, exc_info=True, extra={"channel": channel.id},
            )

    async def _resolve_display_text(
        self,
        channel: Channel,
        result: AgentTurnResult,
        fallback: str | None,
    ) -> str:
        """Call transform_display_text hook and resolve the result.

        Returns the transformed text if the hook returns a non-None value,
        otherwise returns the hook input text. If fallback is not None,
        uses fallback when the resolved text is falsy (empty string or None).
        When fallback is None, an empty resolved text is returned as-is.
        """
        try:
            resolved = await self.pm.ahook.transform_display_text(
                channel=channel, text=result.text, result_message=result.message,
            )
        except Exception:
            logger.warning(
                "transform_display_text hook failed",
                exc_info=True,
                extra={"channel": channel.id},
            )
            resolved = result.text
        if resolved is None:
            resolved = result.text
        if fallback is not None:
            return resolved or fallback
        return resolved


    async def _append_suppressed_tool_calls_marker(
        self, channel: Channel, dropped: list[dict]
    ) -> None:
        """Tell the model which tool calls were suppressed this turn (#285).

        A CONTEXT system row, persisted like the not-sent marker, so the
        note survives reload and the model sees the drops it needs to
        re-issue rather than assuming the calls ran.
        """
        conv = channel.conversation
        if conv is None:
            return
        names = ", ".join(c["function"]["name"] for c in dropped)
        marker = {
            "role": "system",
            "content": (
                f"{len(dropped)} tool call(s) from your last response were "
                f"suppressed by max_tool_calls_per_turn and did NOT run: "
                f"{names}. Re-issue them in a later turn."
            ),
        }
        conv.append(marker, MessageType.CONTEXT)
        # Hold the window row itself before the await, as the not-sent marker
        # does: a row appended while this persists would otherwise be what
        # `messages[-1]` names when the id comes back, and the marker's log id
        # would land on its neighbour (#517).
        window_row = conv.messages[-1]
        try:
            results = await self.pm.ahook.persist_message(
                channel=channel, message=marker, message_type=MessageType.CONTEXT,
            )
            rowid = resolve_single_result(results, "persist_message")
            if rowid is not None:
                window_row["_db_id"] = rowid
        except Exception:
            logger.warning(
                "persist_message hook failed for the suppressed tool calls "
                "marker on %s",
                channel.id, exc_info=True, extra={"channel": channel.id},
            )


    async def _handle_response(
        self,
        result: AgentTurnResult,
        channel: Channel,
        max_turns_limit: int,
        request_text: str,
        item: QueueItem | None = None,
        *,
        display_text: str | None = None,
        unsent: bool = False,
        max_tool_calls_per_turn: int | None = None,
    ) -> None:
        """Dispatch tool calls or send text response.

        Implements the decision point at step 10 of _process_queue_item:
        - Tool calls under limit: increment counter, gate and send progress
          text, dispatch, return.
        - Tool calls at limit: NO counter increment, resolve display text
          with MAX_TURNS_FALLBACK_MESSAGE, fire on_agent_response, send message.
        - No tool calls: increment counter, resolve display text, fire
          on_agent_response, send message.

        ``item`` provides the current turn's trace id/annotations (for the
        enriched on_agent_response call and the send gate) and, via
        _dispatch_tool_calls, stamps the tool cycle's Tasks with the same
        trace. ``display_text`` is the text the step-7 final gate already
        resolved and checked (None resolves it here); ``unsent`` is that
        gate's veto, which skips the transport send but still fires
        on_agent_response.
        """
        if result.tool_calls and channel.turn_counter < max_turns_limit:
            channel.turn_counter += 1
            # Show intermediate text (e.g. "Let me look that up...") before
            # dispatching tools, unless the progress gate vetoes it; a veto
            # leaves the row alone and marks the window instead.
            if result.text:
                if await self._gate_send(channel, result.text, "progress", item):
                    try:
                        await self.pm.ahook.send(
                            channel=channel, event=OutboundProgress(text=result.text)
                        )
                    except Exception:
                        logger.warning("send hook failed for progress", exc_info=True, extra={"channel": channel.id})
                else:
                    await self._append_unsent_marker(channel, "progress", result.text)
            tool_calls = result.tool_calls
            # Per-turn parallelism cap (#285): keep the first N — the model
            # ordered them, so the prefix is its own priority — and tell the
            # model what was dropped so it re-issues the rest next turn.
            if max_tool_calls_per_turn is not None and len(tool_calls) > max_tool_calls_per_turn:
                kept, dropped = tool_calls[:max_tool_calls_per_turn], tool_calls[max_tool_calls_per_turn:]
                names = [c["function"]["name"] for c in dropped]
                logger.warning(
                    "max_tool_calls_per_turn=%d: dropping %d tool call(s) "
                    "this turn: %s",
                    max_tool_calls_per_turn, len(dropped), ", ".join(names),
                    extra={"channel": channel.id},
                )
                tool_calls = kept
            await self._dispatch_tool_calls(tool_calls, channel)
            if max_tool_calls_per_turn is not None and len(result.tool_calls) > max_tool_calls_per_turn:
                await self._append_suppressed_tool_calls_marker(
                    channel, result.tool_calls[max_tool_calls_per_turn:]
                )
            # Do NOT send text response; return and wait for tool results
            return
        elif result.tool_calls:
            # Max turns reached — suppress tool dispatch, send fallback text
            logger.warning(
                "max_turns reached, suppressing tool calls",
                extra={"channel": channel.id, "turn_counter": channel.turn_counter},
            )
            display_response = display_text if display_text is not None else (
                await self._resolve_display_text(
                    channel, result, fallback=MAX_TURNS_FALLBACK_MESSAGE
                )
            )
        else:
            # No tool calls — normal text response
            channel.turn_counter += 1
            display_response = display_text if display_text is not None else (
                await self._resolve_display_text(channel, result, fallback=None)
            )

        logger.info(
            "agent response not sent: vetoed by should_send_response"
            if unsent else "agent response sent",
            extra={
                "channel": channel.id,
                "latency_ms": result.latency_ms,
                "tool_calls_count": len(result.tool_calls) if result.tool_calls else 0,
                "turn_counter": channel.turn_counter,
                "pending_tools": len(channel.pending_tool_call_ids),
            },
        )

        trace_id = item.trace_id if item is not None else None
        annotations = item.annotations if item is not None else {}
        # Observe hook: fail-soft, logged with the plugin that raised (#1094, #1097).
        await self.pm.ahook.on_agent_response(
            channel=channel,
            request_text=request_text,
            response_text=display_response,
            trace_id=trace_id,
            annotations=annotations,
            logprobs=result.logprobs,
        )
        # A vetoed final never reaches a transport; the row is UNSENT and the
        # window already carries its marker.
        if unsent:
            return
        try:
            await self.pm.ahook.send(
                channel=channel,
                event=OutboundMessage(
                    text=display_response,
                    latency_ms=result.latency_ms,
                    trace_id=trace_id,
                ),
            )
        except Exception:
            logger.error(
                "send hook failed, response not delivered",
                exc_info=True,
                extra={"channel": channel.id},
            )

    async def _process_queue_item(self, item: QueueItem) -> None:
        """Process one item from the channel queue.

        This method is the center of the agent loop. It is called once per
        user message and once per tool result. The tool-calling cycle is not
        a loop in this code — it is implemented via re-entry through the
        channel's serial queue:

            _process_queue_item (LLM call, tool calls detected)
              → _dispatch_tool_calls (enqueue Tasks on TaskQueue)
              → TaskQueue.run_worker (execute tool in background)
              → _on_task_complete → on_notify (enqueue notification)
              → _process_queue_item again (with tool result)

        This re-entrant design keeps the serial queue unblocked during tool
        execution, allowing user messages to interleave mid-cycle. A literal
        loop (as run_agent_loop uses for subagents) would block the queue
        for the entire tool-calling sequence.
        """
        channel = item.channel
        # The whole body is guarded so a failed or early-returning item still
        # reports the channel as settled.
        try:
            logger.debug(
                "processing queue item",
                extra={
                    "channel": item.channel.id,
                    "role": item.role,
                    "source": item.source,
                    "has_tool_call_id": item.tool_call_id is not None,
                },
            )
            # Coalesce a burst (#398): a USER item that is not a retry takes
            # the plain USER items queued directly behind it into one turn.
            # The last of them owns the turn (R7); the earlier ones are
            # absorbed: persisted in order, but answered by the owner's reply.
            # Tool results and notifications (NOTIFICATION) and retry copies
            # stop the burst, so they keep their place in the queue.
            absorbed: list[QueueItem] = []
            queue = self.queues.get(channel.id)
            if item.role == QueueItemRole.USER and not item.retry and queue is not None:
                following = queue.take_while(
                    lambda q_item: q_item.role == QueueItemRole.USER
                    and not q_item.retry
                )
                if following:
                    absorbed = [item, *following[:-1]]
                    item = following[-1]
            # Trace resolution MUST happen here, before the
            # set_attribution call below, so the widened attribution carries
            # the id into every LLM call in the turn (including tool Tasks
            # created during dispatch, which snapshot the context at creation).
            # If resolution ran inside _process_queue_item_attributed instead
            # (after attribution is set), usage_log.trace_id would be null
            # for the whole turn.
            if item.trace_id is None:
                inherited = item.annotations.get("trace_id") if item.annotations else None
                if inherited is not None:
                    item.trace_id = inherited
                    item.originating = False
                else:
                    item.trace_id = mint_trace_id()
                    item.originating = True

            # One line per coalesced burst, after the owner's trace is known.
            if absorbed:
                logger.info(
                    "coalesced %d queued messages on channel %s into one turn "
                    "(owning trace_id %s)",
                    len(absorbed) + 1, channel.id, item.trace_id,
                    extra={"channel": channel.id, "trace_id": item.trace_id},
                )

            # Attribute all LLM activity in this turn (including tool Tasks
            # created during dispatch, which capture the context at creation)
            # to the turn stage and this channel. Compaction re-labels itself
            # around its own LLM call and restores this attribution after.
            attribution_token = set_attribution(
                stage="turn", channel_id=channel.id,
                trace_id=item.trace_id, annotations=item.annotations,
            )
            try:
                # The turn's model calls lease this channel's queue (#363).
                with lease_scope(channel.id):
                    await self._process_queue_item_attributed(
                        item, channel, absorbed
                    )
            finally:
                reset_attribution(attribution_token)
        finally:
            self._note_settled(channel)
            # A turn that ends with no final leaves any transport-side
            # typing indicator owed forever; tell the hooks the turn is
            # over and nothing will answer it (#424).
            if not item.final_sent:
                try:
                    await self.pm.ahook.on_turn_ended_without_final(
                        channel=channel, trace_id=item.trace_id,
                    )
                except Exception:
                    logger.warning(
                        "on_turn_ended_without_final hook failed on channel %s "
                        "(trace_id %s)", channel.id, item.trace_id, exc_info=True,
                        extra={"channel": channel.id, "trace_id": item.trace_id},
                    )

    async def _append_and_persist_message(
        self,
        channel: Channel,
        conv: ContextWindow,
        item: QueueItem,
        conversation_message: dict[str, Any],
        request_text: str,
    ) -> float:
        """Step 4: append a message to the window, persist it, announce it.

        Returns the seconds spent persisting, for the turn's phase timing.
        """
        # 4. Append message to conversation log and fire persistence event.
        # The resolved rowid attaches to the WINDOW copy: `conv.append` stores a
        # shallow copy, so the local dict would not update the window. Hold that
        # row before the await below, because anything appended while it
        # persists would otherwise be what `messages[-1]` names when the id
        # comes back, and this message's log id would land on its neighbour
        # (#517). The hold survives summary replacement but not a window rebuild
        # in place (`fit_to_budget`), which no caller does between here and the
        # stamp.
        _t_persist_start = time.monotonic()
        conv.append(conversation_message)
        window_row = conv.messages[-1]
        rowid = None
        try:
            results = await self.pm.ahook.persist_message(
                channel=channel,
                message=conversation_message,
                message_type=MessageType.MESSAGE,
            )
            rowid = resolve_single_result(results, "persist_message")
            if rowid is not None:
                window_row["_db_id"] = rowid
        except Exception:
            logger.warning(
                "persist_message hook failed for a message on channel %s "
                "(trace_id %s); it stays in the window but not in the log",
                channel.id, item.trace_id, exc_info=True,
                extra={"channel": channel.id, "trace_id": item.trace_id},
            )
        persist_seconds = time.monotonic() - _t_persist_start

        # 4c. Fire on_message_persisted only when this item originates its
        # trace (USER items, and notification items whose id was
        # minted at dequeue). Mid-exchange tool-result rows, injected
        # CONTEXT, and assistant rows never fire it — per-row firing under
        # one id would overwrite the rowid with each successive row. Fires
        # regardless of persistence outcome (rowid may be None).
        if item.originating and item.trace_id is not None:
            # Observe hook, as above (#1094, #1097).
            await self.pm.ahook.on_message_persisted(
                channel=channel, trace_id=item.trace_id,
                rowid=rowid, text=request_text, annotations=item.annotations,
            )
        return persist_seconds

    async def _process_queue_item_attributed(
        self, item: QueueItem, channel: Channel, absorbed: list[QueueItem]
    ) -> None:
        """Body of _process_queue_item, run with turn attribution set.

        ``absorbed`` holds the earlier messages of a coalesced burst (#398);
        ``item`` is the burst's last message and owns the turn. Empty for
        every other item.
        """
        # A retry only runs while it is still the channel's pending one; a
        # newer successful turn may have dropped it after its timer fired.
        if item.retry:
            state = self._turn_retries.get(channel.id)
            if state is None or state.item is not item:
                logger.debug(
                    "retry superseded on channel %s (trace_id %s)",
                    channel.id, item.trace_id,
                    extra={"channel": channel.id, "trace_id": item.trace_id},
                )
                return
        _t0 = time.monotonic()
        _phases: dict[str, float] = {}
        # One INFO line per item that does real work, at the moment the item
        # starts (#469): "queue item timing" below closes it, and the trace id
        # pairs the two even when two channels' items interleave. A tool result
        # absorbed into a pending batch (step 4b) does no work, so it opens no
        # stage and logs neither record - otherwise every batched result costs
        # two INFO lines (#469). The predicate is computed here, before
        # step 4, so the pair still spans the whole item: the persistence and
        # conversation build inside that span are part of the stage being timed
        # (#469). Retries skip those steps and still open a stage.
        # Read the pending set once and branch on that value in both places.
        # Reading it again at step 4b let the two disagree: the set is cleared
        # from another task (ACP's cancel_prompt, agent.py's own note above), so
        # an item could open no stage here and then find nothing pending there,
        # run a whole turn, and log "queue item timing" with outcome ok and no
        # start (#469).
        _buffered = bool(
            not item.retry
            and item.role == QueueItemRole.NOTIFICATION
            and item.tool_call_id
            and (channel.pending_tool_call_ids - {item.tool_call_id})
        )
        _started = not _buffered
        if _started:
            logger.info(
                "queue item start",
                extra={
                    "channel": item.channel.id,
                    "trace_id": item.trace_id,
                    "role": item.role.value,
                },
            )

        # The outcome the finally below reports when the run stops before
        # the completion record: "failed" unless a path says otherwise, because
        # the only way to reach the finally with `_closed` false is an early
        # return (which sets its own outcome) or an exception (#469).
        _outcome = "failed"
        _closed = False
        # A held stub whose turn ends before _compose_held (an exception) has
        # not been spent; the finally hands it back to the store (#1237). A
        # retry's first attempt already composed.
        _stub_settled = item.retry
        # Bound before the try: the close in the finally reads it, and an early
        # return (no conversation message) leaves before step 1 assigns it.
        conv: ContextWindow | None = None
        try:
            # Build the conversation message based on item role
            msg_result = self._build_conversation_message(item)
            if msg_result is None:
                _outcome = "no_message"
                return
            conversation_message, request_text = msg_result
            # A held stub's row carries the text the store now holds for its
            # pair, which a later batch may have replaced (#1222).
            _origin = item.annotations.get("origin")
            if (
                item.role == QueueItemRole.NOTIFICATION
                and not item.tool_call_id
                and STUB_ANNOTATION in item.annotations
                and _origin is not None
            ):
                _held_text = get_dependency(self.pm, "held", HeldContext).stub_text(
                    item.channel.id, _origin
                )
                if _held_text is not None:
                    conversation_message["content"] = _held_text
                    request_text = _held_text

            # Pick up registry changes (e.g. a reconnected MCP server) before
            # any conversation is initialised or the turn's tools are read.
            self._refresh_tools_if_changed()

            _t_conv_init_start = time.monotonic()

            # 1. Lazy-initialize conversation on the channel
            if channel.conversation is None:
                conv = ContextWindow(channel.id, chars_per_token=self._chars_per_token)
                # Identity first, then the channel's register (#316).
                conv.system_prompt = await self.channel_system_prompt(channel)
                # The tool set is fixed for the conversation, like the system
                # prompt it sits beside at the head of the prompt (principle 2).
                conv.tool_view = self._build_tool_view(channel)
                conv.fence_key = self._fence_key
                history = await self.pm.ahook.resolve_conversation(channel=channel)
                if history:
                    conv.messages = history
                channel.conversation = conv
            conv = channel.conversation
            _phases["conv_init"] = time.monotonic() - _t_conv_init_start

            # 2. Reset turn_counter when this item originates a new trace
            # (USER items, and notifications whose id was minted at dequeue in
            # _process_queue_item) — but only when it starts a cycle. An item
            # arriving while a tool cycle is in flight is charged against that
            # cycle's budget instead (R4), so a chatty channel can't extend
            # max_turns. Keying on `originating` rather than USER role lets a
            # notification-only channel (scheduler reminders, heartbeat) get a
            # fresh per-exchange budget instead of exhausting it permanently.
            if not item.retry and item.originating and not channel.pending_tool_call_ids:
                channel.turn_counter = 0

            # 3. Resolve config and read max_turns_limit
            resolved = self._registry.resolve_config(channel)
            max_turns_limit = resolved["max_turns"]
            max_tool_calls_per_turn = resolved.get("max_tool_calls_per_turn")

            # Steps 4-6 already ran on the first attempt of a retried turn (its
            # output is in the window), so a retry goes straight to the LLM call.
            if not item.retry:
                # 4 + 4c. Absorbed burst messages first, in arrival order, each
                # under its own trace (they are USER items, so each one fires
                # on_message_persisted); then the owner's message.
                # Persist time covers every row the turn writes, burst included.
                persist_seconds = 0.0
                for absorbed_item in absorbed:
                    absorbed_result = self._build_conversation_message(absorbed_item)
                    if absorbed_result is None:
                        continue
                    persist_seconds += await self._append_and_persist_message(
                        channel, conv, absorbed_item, *absorbed_result,
                    )
                persist_seconds += await self._append_and_persist_message(
                    channel, conv, item, conversation_message, request_text,
                )
                _phases["persist"] = persist_seconds

                # 4b. Batch tool results: if this is a tool-result notification and
                # there are still pending tool calls, skip the LLM call.
                # pending_tool_call_ids is unioned across every in-flight dispatch
                # batch (R3), not scoped to one batch — so the LLM call fires after
                # the last result of the last outstanding batch, not the current
                # one. The serial queue ensures results arrive one at a time. User
                # messages can interleave — they don't clear the pending set, so the
                # agent remains responsive while tools run.
                if item.role == QueueItemRole.NOTIFICATION and item.tool_call_id:
                    channel.pending_tool_call_ids.discard(item.tool_call_id)
                    # Same step as the discard: a result is either queued or no
                    # longer pending, never neither (see deliver_tool_error).
                    self._queued_tool_results.discard((channel.id, item.tool_call_id))
                    # The metadata was computed at enqueue; the record is spent.
                    self._dispatched_calls.pop((channel.id, item.tool_call_id), None)
                    # The same value the start decision used, so a pair can
                    # never be half-logged: either this item buffered and opened
                    # no stage, or it opened one and runs to its close (#469).
                    if _buffered:
                        logger.debug(
                            "tool result buffered, pending: %d",
                            len(channel.pending_tool_call_ids),
                            extra={"channel": channel.id, "tool_call_id": item.tool_call_id},
                        )
                        # No outcome to record: an absorbed item opened no
                        # stage, so the finally logs nothing for it. Setting
                        # `_outcome` here was dead (#469).
                        return


                # 5. Compact if approaching context limit
                _t_compact_start = time.monotonic()
                _rows_before_compact = len(conv.messages)
                _window_before = conv.messages
                try:
                    await self.pm.ahook.resolve_compaction(
                        channel=channel, conversation=conv,
                        max_tokens=resolved["max_context_tokens"],
                    )
                except Exception as exc:
                    self._warn_compaction_failed(channel, exc)
                else:
                    # resolve_compaction's return is ignored (hooks.py:1424 —
                    # the resolve grammar says who compacts), so the warm
                    # marker is the compaction's own footprint: any length
                    # change, or a rebind — replace_with_summary always
                    # rebinds, so a net-zero rewrite is caught too (issue
                    # 993). The guard matches _idle's convention: warm state
                    # exists only once _start_plugin has run (the watch
                    # registers there too), and turns driven on a
                    # never-started agent must not raise.
                    if (
                        self._warm_pending is not None
                        and (
                            len(conv.messages) != _rows_before_compact
                            or conv.messages is not _window_before
                        )
                    ):
                        self._warm_pending[channel.id] = conv
                _phases["compact"] = time.monotonic() - _t_compact_start

            # 5b. Hard ceiling (#308, PRD §3.3.2): whatever compaction did or
            # skipped, a window over max_context_tokens loses its oldest rows from
            # memory (message_log keeps them). Not wrapped: fit_to_budget cannot
            # raise on any row the window can hold (§3.1.18.1, #392), so a wrapper
            # here would only hide a defect in that guarantee.
            # Outside the retry guard: a retried turn (#281) is a main-turn call
            # too, and tool results may have joined its window since.
            max_ctx = resolved["max_context_tokens"]
            dropped, truncated = conv.fit_to_budget(max_ctx)
            still_over = conv.token_estimate() > max_ctx
            if dropped or truncated or still_over:
                self._warn_over_budget(channel, conv, max_ctx, dropped, truncated)

            if not item.retry:
                # 6. Let plugins inject context before the LLM call
                _t_before_turn_start = time.monotonic()
                msg_count_before = len(conv.messages)
                # Observe hook, as above (#1094, #1097).
                await self.pm.ahook.before_agent_turn(
                    channel=channel, trace_id=item.trace_id, annotations=item.annotations,
                )
                # Fire persist_message for any messages injected by
                # before_agent_turn. Messages already carrying a _db_id were
                # persisted by their producer — firing again would double-store
                # them. Runs before the held store appends, so message_log
                # order matches window order.
                for msg in conv.messages[msg_count_before:]:
                    if isinstance(msg.get("_db_id"), int):
                        continue
                    mt = msg.get("_message_type", MessageType.MESSAGE)
                    clean = {k: v for k, v in msg.items() if not k.startswith("_")}
                    try:
                        results = await self.pm.ahook.persist_message(
                            channel=channel, message=clean, message_type=mt,
                        )
                        rowid = resolve_single_result(results, "persist_message")
                        if rowid is not None:
                            msg["_db_id"] = rowid
                    except Exception:
                        logger.warning("persist_message hook failed", exc_info=True)
                # Before compose: gather contributions under the check
                # allowance, then admit held text and the in-time answers.
                await self._compose_held(channel, conv, item)
                # The held store has spent or deferred this item's stub (#1237).
                _stub_settled = True
                _phases["before_turn"] = time.monotonic() - _t_before_turn_start

            # 7. Build prompt and call run_agent_turn (single LLM invocation)
            _t_llm_start = time.monotonic()
            messages = conv.build_prompt(
                frozenset(channel.pending_tool_call_ids),
                mid_conversation_system_role=self._mid_conversation_system_role,
            )
            llm_overrides = self._llm_overrides(channel)
            if self._request_logprobs:
                llm_overrides["logprobs"] = True

            result = await self._run_turn(
                channel, messages, self._tool_view(channel).schemas, llm_overrides or None,
                item,
            )
            if result is None:
                _outcome = "no_result"
                return

            # 7b. The persistence-controlling send gate (trap #6). It fires only
            # when this result's tool calls will NOT dispatch — a text result,
            # or the max-turns branch — because hiding an assistant message
            # whose calls dispatch would orphan its tool rows on reload. The
            # dispatch condition is computed once here and _handle_response
            # takes the same branch (turn_counter does not move in between).
            # The gate checks exactly what would be sent: the display text, or
            # the max-turns fallback on that branch.
            will_dispatch = bool(result.tool_calls) and channel.turn_counter < max_turns_limit
            assistant_message = result.message
            display_text: str | None = None
            unsent = False
            if not will_dispatch:
                if result.tool_calls:
                    # Max-turns: these calls never dispatch, so a row that kept
                    # them would dangle on reload. Strip them from the row AND
                    # the window copy (one dict feeds both), whatever the verdict.
                    assistant_message = {
                        k: v for k, v in result.message.items() if k != "tool_calls"
                    }
                    if assistant_message.get("content") is None:
                        assistant_message["content"] = ""
                display_text = await self._resolve_display_text(
                    channel, result,
                    fallback=MAX_TURNS_FALLBACK_MESSAGE if result.tool_calls else None,
                )
                if not result.tool_calls and not (display_text or "").strip():
                    # An empty final is a decline (PRD §3.7 output gate items 5
                    # and 6): withhold it without consulting the gate.
                    unsent = True
                else:
                    unsent = not await self._gate_send(channel, display_text, "final", item)

            # 8. Append assistant message and fire persistence event, attaching
            # the resolved rowid to the window copy (same rule as step 4). A
            # vetoed final persists as UNSENT: in the window, never sent.
            # This turn produced a final, sent or unsent; the response
            # hooks release the transport's typing slot on it, so the
            # turn-end observation below must not fire too (#424).
            item.final_sent = True
            message_type = MessageType.UNSENT if unsent else MessageType.MESSAGE
            conv.append(assistant_message, message_type)
            assistant_in_window = conv.messages[-1]
            try:
                results = await self.pm.ahook.persist_message(
                    channel=channel,
                    message=assistant_message,
                    message_type=message_type,
                )
                rowid = resolve_single_result(results, "persist_message")
                if rowid is not None:
                    assistant_in_window["_db_id"] = rowid
            except Exception:
                logger.warning("persist_message hook failed", exc_info=True)

            # 8b. Send an OutboundThinking event if the LLM produced
            # reasoning_content, unless the thinking gate vetoes it. The marker
            # waits until after step 9, which works on the assistant message.
            unsent_markers: list[tuple[str, str]] = []
            if unsent:
                unsent_markers.append(("final", display_text or ""))
            reasoning_text = result.message.get("reasoning_content")
            # A vetoed final withholds its reasoning with it: the reasoning
            # often carries the answer, and the final marker already covers
            # the whole response, so the thinking gate is not consulted.
            if reasoning_text and not unsent:
                if await self._gate_send(channel, reasoning_text, "thinking", item):
                    try:
                        await self.pm.ahook.send(
                            channel=channel, event=OutboundThinking(text=reasoning_text)
                        )
                    except Exception:
                        logger.warning("send hook failed for thinking", exc_info=True, extra={"channel": channel.id})
                else:
                    unsent_markers.append(("thinking", reasoning_text))

            # 9. Let plugins post-process the in-memory assistant message (e.g., strip reasoning_content)
            # Observe hook, as above (#1094, #1097).
            await self.pm.ahook.after_persist_assistant(channel=channel, message=assistant_in_window)

            # 9b. Mark each vetoed emission in the window (persisted, so the
            # marker reloads beside the row it describes).
            for emission, text in unsent_markers:
                await self._append_unsent_marker(channel, emission, text)
            _phases["llm"] = time.monotonic() - _t_llm_start

            # 10. Dispatch tool calls or send text response
            await self._handle_response(
                result, channel, max_turns_limit, request_text, item,
                display_text=display_text, unsent=unsent,
                max_tool_calls_per_turn=max_tool_calls_per_turn,
            )

            # 11. Log phase timing breakdown
            _total = time.monotonic() - _t0
            _phases["other"] = max(0, _total - sum(_phases.values()))
            # Set before the log: a raise while building `extra` would otherwise
            # reach the finally with the flag still false and close a second
            # time (#469).
            _closed = True
            logger.info(
                "queue item timing",
                extra={
                    "channel": item.channel.id,
                    "trace_id": item.trace_id,
                    "role": item.role.value,
                    "total_ms": round(_total * 1000),
                    **{f"{k}_ms": round(v * 1000) for k, v in _phases.items()},
                    "outcome": "ok",
                    "prompt_tokens": result.usage.get("prompt_tokens") if result.usage else None,
                    "message_count": len(conv.messages) if conv else 0,
                },
            )
        finally:
            # The end of a tool cycle: let the held store re-fire a stub whose
            # turn could not append. Before _note_settled, so the channel is
            # not reported settled just before the stub is queued.
            if _started and self._can_append(channel):
                try:
                    await get_dependency(self.pm, "held", HeldContext).turn_ended(channel)
                except Exception:
                    logger.warning(
                        "held store turn_ended failed on channel %s; a deferred stub "
                        "is retried at the end of the next tool cycle",
                        channel.id, exc_info=True, extra={"channel": channel.id},
                    )
            # A stub this turn never admitted goes back for a re-fire. After
            # turn_ended, so a stub that raises every time re-fires once per
            # later turn rather than in a loop of its own (#1237).
            _stub_origin = item.annotations.get("origin")
            if (
                not _stub_settled
                and item.role == QueueItemRole.NOTIFICATION
                and not item.tool_call_id
                and STUB_ANNOTATION in item.annotations
                and _stub_origin is not None
            ):
                get_dependency(self.pm, "held", HeldContext).stub_dropped(channel, _stub_origin)
            # Every item that starts closes: an early return (an absorbed
            # tool result, a turn that produced no result, no conversation
            # message) or an exception would otherwise leave the start
            # record unpaired, which is exactly what makes duration
            # unmeasurable (#469).
            if _started and not _closed:
                logger.info(
                    "queue item timing",
                    extra={
                        "channel": item.channel.id,
                        "trace_id": item.trace_id,
                        "role": item.role.value,
                        "total_ms": round((time.monotonic() - _t0) * 1000),
                        # The same keys the success record carries, so one
                        # reader handles both shapes (#469).
                        **{f"{k}_ms": round(v * 1000) for k, v in _phases.items()},
                        "outcome": _outcome,
                        "prompt_tokens": None,
                        "message_count": len(conv.messages) if conv else 0,
                    },
                )

    @staticmethod
    def _llm_overrides(channel: Channel) -> dict:
        """The channel's runtime overrides that go into the request body.

        Only INFERENCE_KEYS are forwarded (GitHub issue #206). set_settings
        already refuses other undotted keys; this filter keeps framework
        keys, dotted plugin tunables (see corvidae.tuning), transport
        metadata, and anything else that reaches runtime_overrides out of
        the body. Shared by the main turn and forks; a fork then drops any
        key its stage profile's extra_body also sets (fork_body).
        """
        return {
            k: v
            for k, v in channel.runtime_overrides.items()
            if k in INFERENCE_KEYS
        }

    async def channel_system_prompt(self, channel: Channel) -> str:
        """The channel's identity, then a blank line and its register,
        passed through transform_system_prompt.

        The identity alone when the register is empty. This is the block a
        new conversation starts with, shared with the background views so
        the two cannot drift.
        """
        resolved_cfg = self._registry.resolve_config(channel)
        base_dir = self._base_dir if self._base_dir is not None else Path(".")
        # Identity first, then the channel's register (#316).
        identity = resolve_system_prompt(resolved_cfg["system_prompt"], base_dir)
        register = await self._resolve_register(channel, resolved_cfg["register_prompt"], base_dir)
        composed = f"{identity}\n\n{register}" if register else identity
        # Plugins may add sections; a failing one must not cost the channel
        # its prompt.
        try:
            transformed = await self.pm.ahook.transform_system_prompt(
                channel=channel, text=composed,
            )
        except Exception:
            logger.warning(
                "transform_system_prompt hook failed for channel %s; using the "
                "untransformed system prompt",
                channel.id, exc_info=True, extra={"channel": channel.id},
            )
            return composed
        if transformed is None:
            return composed
        # Guard: a transform must preserve the identity+register as a prefix.
        # Appending is the expected use; rewriting is rejected (#136).
        if not transformed.startswith(composed):
            implementors = sorted(
                name for name, plugin in self.pm.list_name_plugin()
                if hasattr(plugin, 'transform_system_prompt')
            )
            logger.warning(
                'transform_system_prompt modified the identity layer for '
                'channel %s (plugins: %s); append to the prompt instead. '
                'Using the untransformed system prompt.',
                channel.id, ', '.join(implementors) or 'none',
            )
            return composed
        return transformed

    @property
    def mid_conversation_system_role(self) -> str:
        """The parsed ``agent.mid_conversation_system_role`` (read-only)."""
        return self._mid_conversation_system_role

    async def view_inputs(self, channel_id: str) -> ViewInputs:
        """Everything channel-specific a rendered view of ``channel_id`` needs.

        Raises:
            ValueError: ``channel_id`` is not ``transport:scope``.
            ChannelNotReady: the owning transport cannot build the channel
                yet; the caller retries later.
        """
        # Resolve the channel the way the scheduler does (live, restored
        # after a restart, or asked of its transport).
        channel = await resolve_persisted_channel(self.pm, self._registry, channel_id)
        if channel is None:
            raise ValueError(
                f"channel id {channel_id!r} is not transport:scope; "
                "cannot build a view for it; check the channel id recorded "
                "in message_log for this range"
            )
        resolved = self._registry.resolve_config(channel)
        policy = resolved["reasoning_history"]
        # The live conversation's own prompt is the one the agent had (D17).
        conv = channel.conversation
        system_prompt = conv.system_prompt if conv is not None else await self.channel_system_prompt(channel)
        return ViewInputs(
            system_prompt=system_prompt,
            max_tokens=resolved["max_context_tokens"],
            mid_role=self._mid_conversation_system_role,
            apply_reasoning_history=partial(apply_reasoning_history, policy=policy),
            fence_key=self._fence_key,
        )

    def fork_enabled(self, stage: str) -> bool:
        """Whether ``stage`` runs as a fork (agent.forks.enabled and stages)."""
        return self._forks.stage_enabled(stage)

    async def fork(
        self,
        channel: Channel,
        instruction: str,
        *,
        stage: str,
        cut: int | None = None,
        extra_body: dict | None = None,
        snapshot: WindowSnapshot | None = None,
        max_tool_calls: int = 0,
        yield_to_caller: Callable[[], Awaitable[None]] | None = None,
    ) -> ForkResult:
        """Run one fork of the channel's window (GitHub issue #51).

        The prompt is ``build_prompt(window[:cut])`` plus ``instruction`` as
        a user turn, built with exactly what step 7 of the agent loop uses
        (tool schemas, pending ids, mid-conversation role, override filter,
        reasoning effort untouched), so the server reuses the cached prefix
        when the stage's profile shares the main turn's. ``cut`` None forks
        from the whole window. With ``snapshot`` (#628) the prompt is rendered
        from that copy of the window, as it stood when it was taken, instead
        of the live window (compaction's consolidation forks after the turn).

        The request goes to ``stage``'s profile (``llm.stages``, else the
        default chat profile): its endpoint, model and ``extra_body``. A
        runtime override of a key that ``extra_body`` also sets is not sent,
        so the profile wins (see :func:`corvidae.fork.fork_body`). A fork
        also sends ``extra_body`` (a stage's ``response_format``) and a
        ``tool_choice`` applied last so ``set_settings`` can't re-enable tool
        calls: ``"auto"`` while ``max_tool_calls`` calls remain, else
        ``"none"``.

        Mutates nothing, persists nothing, fires no hooks, and dispatches
        only tools declared read-only (``reads_only = True``), and only when
        ``max_tool_calls`` > 0 (the default 0 dispatches none and refuses any
        tool-call reply). Every call counts against the cap, refused or not.
        A call to a tool that is missing, disabled on the channel, or not
        declared read-only gets a refusal result instead of a dispatch. Each
        result reaches the model framed as untrusted data, whatever the tool
        declares, and runs with no hooks (``pm=None``). Attribution gains
        ``mode="fork"`` for the whole loop; the caller sets ``stage``.

        ``yield_to_caller`` is a cooperative yield for a caller that must keep
        the fork off the model while something else needs it (a stage waits
        for a user message on the channel, #1190). It is awaited at each round
        boundary of the tool loop, after the round's tool results and before
        the next model request, outside ``lease_scope``; never before the
        first request (the render and that request have no await between) and
        never after the final reply. The fork continues when it returns; an
        exception it raises propagates out of ``fork`` (``stage done`` then
        logs ``ok=False``). It is a callback, not a hook: the fork still fires
        no hooks.
        ``ForkResult.usage`` is the last request's only; every request is
        metered at the client regardless.

        Raises:
            ForkUnavailable: no live window or no client for ``stage``.
            ForkRefused: the model answered with a tool call it may not make
                (cap reached or 0), a malformed or repeated-id call, or tool
                calls written out as text.
        """
        # The window to render: a snapshot's copy, else the live window.
        conv = snapshot.conv if snapshot is not None else channel.conversation
        if conv is None:
            raise ForkUnavailable(f"no live window on {channel.id} for stage {stage}")
        pending = (
            snapshot.pending_ids if snapshot is not None
            else frozenset(channel.pending_tool_call_ids)
        )

        # The stage's client and profile settings, read from LLMPlugin now.
        llm = self.pm.get_plugin("llm")
        client = llm.get_client(stage) if llm is not None else None
        if client is None:
            raise ForkUnavailable(
                f"no LLM client for stage {stage}; set llm.stages.{stage} or "
                "define a default chat profile"
            )
        profile_body = llm.profile_config(stage).get("extra_body")

        messages = build_fork_prompt(
            conv,
            cut,
            instruction,
            pending,
            self._mid_conversation_system_role,
        )

        # The client was bound above, so a plugin stop that clears LLMPlugin's
        # clients during the await can't change the model this stamp names.
        # Every forked stage passes through here, so this is where each one
        # gets its start line and duration (#469); the kernel must not name
        # them (vocabulary rule), so the records say only `stage`. The trace
        # id is the turn's, taken before the fork's own attribution replaces
        # the mode, so a stage pairs with the turn that caused it.
        trace_id = get_attribution().get("trace_id")
        seq = next(self._fork_seq)
        # Attribution before the start record: a raise in set_attribution would
        # otherwise orphan a start with no close (#469).
        token = set_attribution(channel_id=channel.id, mode="fork")
        started = time.monotonic()
        logger.info(
            "stage start",
            extra={
                "channel": channel.id, "stage": stage,
                "trace_id": trace_id, "seq": seq,
            },
        )
        # ok means the fork produced a result: a refusal is a stage that ran and
        # cost its time without producing one, so it is not ok either.
        ok = False
        try:
            # Calls dispatched or refused so far, whether the cap warning has
            # fired, and every call id seen in this fork (ids must be unique).
            used = 0
            warned = False
            seen_ids: set[str] = set()
            while True:
                # Offer calls while any remain; the request after the cap
                # sends "none" so the fork must give its verdict.
                body = fork_body(
                    self._llm_overrides(channel), profile_body, extra_body,
                    tool_choice="auto" if used < max_tool_calls else "none",
                )
                # A fork extends this channel's prefix, so it takes the
                # channel's key whatever key the caller holds (#363). The
                # lease covers the request only, not tool dispatch.
                with lease_scope(channel.id):
                    # The channel's own schemas: a fork must share the turn's prefix.
                    response = await client.chat(
                        messages,
                        tools=self._tool_view(channel).schemas or None,
                        extra_body=body,
                    )
                message = response["choices"][0]["message"]
                tool_calls = message.get("tool_calls")
                if not tool_calls:
                    break
                # A call while none remain (cap 0, or after the cap) is refused.
                if used >= max_tool_calls:
                    raise ForkRefused(
                        f"fork on {channel.id} answered with "
                        f"{len(tool_calls)} tool call(s)"
                    )
                # The whole reply is checked before any call runs: a malformed
                # call, or an id seen before in this fork, voids the reply.
                for call in tool_calls:
                    fn = call.get("function") if isinstance(call, dict) else None
                    call_id = call.get("id") if isinstance(call, dict) else None
                    if (
                        not isinstance(call, dict)
                        or not isinstance(call_id, str) or not call_id
                        or call_id in seen_ids
                        or not isinstance(fn, dict)
                        or not isinstance(fn.get("name"), str)
                        or not isinstance(fn.get("arguments"), str)
                    ):
                        raise ForkRefused(
                            f"fork on {channel.id} answered with a malformed or "
                            f"repeated tool call (stage {stage})"
                        )
                    seen_ids.add(call_id)
                # The assistant turn goes into the fork's private list only.
                messages.append(message)
                for call in tool_calls:
                    name = call["function"]["name"]
                    view = self._tool_view(channel)
                    if used >= max_tool_calls:
                        # Over the cap: not dispatched.
                        result = "Error: tool-call limit reached in this fork"
                        dispatched = False
                    elif (
                        name in disabled_on(channel)
                        or name not in view.tools
                        or not declares_read_only(view.tools[name])
                    ):
                        # Missing, disabled live, or not declared read-only.
                        result = (
                            f"Error: {name} is not available in a fork; only "
                            "tools declared read-only can be called"
                        )
                        dispatched = False
                    else:
                        # No pm and no task queue: no hooks fire.
                        result = (await dispatch_tool_call(
                            call, view.tools,
                            schemas=self._tool_arg_schemas(),
                            channel=channel,
                            task_queue=None,
                            pm=None,
                            call_timeouts=self._tool_call_timeouts,
                        )).content
                        dispatched = True
                    used += 1
                    logger.info(
                        "fork tool call",
                        extra={
                            "channel": channel.id, "stage": stage,
                            "trace_id": trace_id, "tool": name,
                            "dispatched": dispatched,
                        },
                    )
                    # Frame every result as untrusted data with the main
                    # loop's own renderer, whatever the tool declares.
                    row = {
                        "role": "tool", "tool_call_id": call["id"],
                        "content": result,
                        PROVENANCE_KEY: encode(
                            ItemMetadata(tool=name, untrusted=True), {}
                        ),
                    }
                    messages.append(
                        frame(row, row, channel.id, conv.fence_key)[1]
                    )
                # Say once that the cap was reached.
                if used >= max_tool_calls and not warned:
                    warned = True
                    logger.warning(
                        "fork tool-call limit reached",
                        extra={
                            "channel": channel.id, "stage": stage,
                            "trace_id": trace_id, "max_tool_calls": max_tool_calls,
                        },
                    )
                # Round boundary: hand control to the caller before the next
                # request (it may pause the fork or raise to end it).
                if yield_to_caller is not None:
                    await yield_to_caller()
            if looks_like_tool_call(message.get("content") or ""):
                raise ForkRefused(f"fork on {channel.id} wrote a tool call as text")
            ok = True
        finally:
            reset_attribution(token)
            # One line per fork, whatever it did: a refusal or a transport
            # error still took its time and should be measurable.
            elapsed_ms = round((time.monotonic() - started) * 1000)
            logger.info(
                "stage done",
                extra={
                    "channel": channel.id,
                    "stage": stage,
                    "trace_id": trace_id,
                    "seq": seq,
                    "duration_ms": elapsed_ms,
                    "ok": ok,
                },
            )

        return ForkResult(
            text=message.get("content") or "",
            message=message,
            usage=response.get("usage"),
            # What the request was sent with, so records can be stamped.
            model=client.request_model(body),
            # The fork's one measurement, handed to the corpus with the log
            # line (#1204): NULL latency rows were the observability hole.
            latency_ms=elapsed_ms,
        )

    def _build_tool_view(self, channel: Channel) -> ToolView:
        """The daemon's tools narrowed to ``channel``'s disabled list.

        A per-channel name that matches no loaded tool is logged, since a
        typo there silently disables nothing. An MCP tool whose server has
        not connected yet reads the same way; the warning says so.
        """
        disabled = channel.disabled_tools
        view = build_tool_view(
            self._tools, self._tool_schemas, disabled, self._tools_generation
        )
        unknown = sorted(name for name in disabled if name not in self._tools)
        if unknown:
            # Name the config keys that carry the unknown names: a typo in a
            # transport-wide entry is fixed under its own key, not the channel's.
            keys = sorted({
                key for name in unknown
                for key in disabling_keys(name, channel, expand=False)
            })
            logger.warning(
                "%s names no loaded tool: %s (channel %s); check the spelling "
                "(loaded: %s), or ignore if an MCP server has not connected yet",
                ", ".join(keys), ", ".join(unknown), channel.id,
                ", ".join(sorted(self._tools)),
                extra={"channel": channel.id},
            )
        return view

    def _tool_view(self, channel: Channel) -> ToolView:
        """The conversation's tool view, resolving it on first use for a
        window built outside conversation init (a test, an import)."""
        conv = channel.conversation
        if conv is None:
            return self._build_tool_view(channel)
        if conv.tool_view is None:
            conv.tool_view = self._build_tool_view(channel)
        elif conv.tool_view.generation != self._tools_generation:
            # The registry moved since this view was built: re-narrow the
            # new tool set by the view's own disabled set, not the live
            # config, so a reloaded channels.<id>.tools.disabled still
            # waits for the compaction boundary (#149, #109).
            conv.tool_view = build_tool_view(
                self._tools, self._tool_schemas,
                conv.tool_view.disabled, self._tools_generation,
            )
        return conv.tool_view

    def _snapshot_tools(self, tools_plugin: "ToolCollectionPlugin") -> None:
        """Read the tool dict, schemas and generation from the registry.

        Plain attribute reads with no await between them, so a background
        rebuild_registry cannot tear the three apart.
        """
        self._tools_plugin = tools_plugin
        self._tools, self._tool_schemas = tools_plugin.get_tools()
        self._tools_generation = tools_plugin.generation

    def _refresh_tools_if_changed(self) -> None:
        """Re-read the registry when its generation has moved (#109).

        A no-op while the generation is unchanged, so the schema lists stay
        the same objects turn after turn and the cached prompt prefix holds.
        Each conversation's view is rebuilt lazily by _tool_view.
        """
        tools_plugin = self._tools_plugin
        if tools_plugin is None or tools_plugin.generation == self._tools_generation:
            return
        previous = set(self._tools)
        self._snapshot_tools(tools_plugin)
        current = set(self._tools)
        # One INFO line per change: it alters the head of the prompt.
        logger.info(
            "tool registry changed (generation %d): added [%s], removed [%s]",
            self._tools_generation,
            ", ".join(sorted(current - previous)),
            ", ".join(sorted(previous - current)),
        )

    @hookimpl
    async def on_compaction(
        self,
        channel: Channel,
        summary_msg: dict,
        retain_count: int,
        compacted_ids: list[int],
    ) -> None:
        """Re-resolve the channel's tool set and system prompt at the
        compaction boundary.

        Compaction already rebuilds the KV cache past the system prompt, so
        this is where a reloaded channels.<id>.tools.disabled reaches the
        schemas (issue #149) and the transform_system_prompt hook re-runs
        (#136); between boundaries neither moves. A call dispatched before
        the boundary runs to completion.
        """
        conv = channel.conversation
        if conv is None:
            return
        view = self._build_tool_view(channel)
        previous = conv.tool_view
        if previous is not None and previous.disabled != view.disabled:
            logger.info(
                "tool set changed at compaction boundary",
                extra={"channel": channel.id, "disabled": sorted(view.disabled)},
            )
        conv.tool_view = view
        # Refresh the system prompt at the compaction boundary (#136).
        # Compaction rebuilds the KV cache past the system prompt, so this
        # is where a transform_system_prompt hook re-runs. Between
        # boundaries the prompt is byte-identical (principle 2).
        new_prompt = await self.channel_system_prompt(channel)
        if new_prompt != conv.system_prompt:
            logger.info(
                'system prompt changed at compaction boundary',
                extra={'channel': channel.id},
            )
        conv.system_prompt = new_prompt

    async def _dispatch_tool_calls(
        self, tool_calls: list[dict], channel: Channel
    ) -> None:
        """Enqueue each tool call as a Task on the TaskQueue.

        Each task's work closure calls dispatch_tool_call(), which handles
        JSON parsing, unknown-tool detection, invocation, error wrapping,
        logging, and the transform_tool_result hook. Returns the result
        string; the TaskPlugin delivers it via on_notify.

        Logs an error and delivers an error tool result directly (via
        on_notify) when the TaskQueue is unavailable (TaskPlugin not
        registered), so the model can finish the turn instead of waiting
        forever for a result that will never arrive.

        Stamps each Task with the current turn's trace id/annotations, read
        from the attribution contextvar set by _process_queue_item at
        dequeue (this coroutine runs under that attribution). Every turn of
        a tool cycle inherits its trace this way, however many hops.
        """
        task_queue = getattr(self.pm.get_plugin("task"), "task_queue", None)

        current_attribution = get_attribution()
        trace_id = current_attribution.get("trace_id")
        annotations = current_attribution.get("annotations") or {}

        # Union in this batch's call IDs — a second dispatch while an earlier
        # batch is still outstanding must not clobber its ids (R3). The LLM
        # call fires once the pending set empties, i.e. after the last
        # result of the last outstanding batch.
        channel.pending_tool_call_ids |= {call["id"] for call in tool_calls}

        # Record each call's tool and untrusted declaration as it stands now,
        # before any result can be enqueued for it.
        for call in tool_calls:
            name = call["function"]["name"]
            self._dispatched_calls[(channel.id, call["id"])] = (
                name, declares_untrusted_output(self._tools.get(name)),
            )

        if task_queue is None:
            logger.error(
                "Tool calls %s requested on %s but no task queue is available "
                "— the `task` plugin is registered but has no task_queue: check "
                "that TaskPlugin.on_start ran before dispatch, and that the "
                "plugin registered as 'task' is TaskPlugin",
                [call["function"]["name"] for call in tool_calls],
                channel.id,
                extra={"channel": channel.id},
            )
            # No queue means no TaskPlugin to deliver results; inject an error
            # result per call so the tool cycle can complete.
            for call in tool_calls:
                call_id = call["id"]
                fn_name = call["function"]["name"]
                text = (
                    f"[Task unavailable] Error: tool '{fn_name}' was not "
                    "executed because the task queue is unavailable"
                )
                notify_annotations = {"trace_id": trace_id, **annotations}
                # One call's failed delivery must not stop the rest.
                try:
                    # ahook_raise, not the fail-soft ahook: the except below queues the error directly (#1094).
                    await self.pm.ahook_raise.on_notify(
                        channel=channel,
                        source="task",
                        text=text,
                        tool_call_id=call_id,
                        annotations=notify_annotations,
                    )
                except Exception:
                    logger.warning(
                        "on_notify failed delivering no-task-queue error for "
                        "tool %s call %s on %s; queueing it directly",
                        fn_name, call_id, channel.id,
                        exc_info=True,
                        extra={"channel": channel.id, "tool_call_id": call_id, "tool": fn_name},
                    )
                    # Safe after a partial broadcast: deliver_tool_error
                    # skips ids already queued or no longer pending, so the
                    # model never sees two results for one call.
                    await self.deliver_tool_error(channel, call_id, text, notify_annotations)
            return

        for call in tool_calls:
            call_id = call["id"]
            fn_name = call["function"]["name"]

            async def make_work(call=call):
                """Execute a single tool call via dispatch_tool_call, unless
                the tool is disabled on this channel (issue #149)."""
                # Checked when the task runs, against the conversation's
                # view and the live config: hiding a tool is not access
                # control, since the model can name one it saw earlier or
                # one injected text names.
                name = call["function"]["name"]
                if name in disabled_on(channel):
                    logger.warning(
                        "refused tool %s on %s: disabled by %s",
                        name, channel.id, ", ".join(disabling_keys(name, channel)),
                        extra={"channel": channel.id, "tool": name, "tool_call_id": call["id"]},
                    )
                    return refusal_message(name, channel)
                result = await dispatch_tool_call(
                    call, self._tools,
                    schemas=self._tool_arg_schemas(),
                    channel=channel,
                    task_queue=task_queue,
                    pm=self.pm,
                    call_timeouts=self._tool_call_timeouts,
                    check=self.check_tool_call,
                    trace_id=trace_id,
                )
                return result.content

            # Notify transports that a tool call has been dispatched
            try:
                await self.pm.ahook.send(
                    channel=channel,
                    event=OutboundToolStatus(
                        tool_name=fn_name,
                        status="dispatched",
                        args_summary=call["function"].get("arguments", "")[:200],
                        tool_call_id=call_id,
                    ),
                )
            except Exception:
                logger.warning("send hook failed for tool status", exc_info=True, extra={"channel": channel.id})

            task = Task(
                work=make_work,
                channel=channel,
                tool_call_id=call_id,
                description=f"tool:{fn_name}",
                trace_id=trace_id,
                annotations=annotations,
            )
            await task_queue.enqueue(task)

    async def on_stop(self) -> None:
        # Stop advertising readiness first, so producers stop injecting
        # notifications into queues that are about to be cancelled.
        self._started = False
        # Drop pending turn retries: a timer firing after this would run a
        # turn with no client (#281).
        for state in self._turn_retries.values():
            state.timer.cancel()
        self._turn_retries.clear()
        # Release any message still held waiting for a start that won't come.
        self.release_held_messages()
        # Cancel all channel queue consumers.
        for queue in self.queues.values():
            await queue.stop()

        await self._stop_plugin()

    def release_held_messages(self) -> None:
        """Wake every on_message held for startup so it returns unprocessed.

        Called by on_stop and by Runtime when startup aborts (#71); each
        held caller logs one warning naming its channel and trace id.
        """
        self._stopping = True
        self._started_event.set()

    def _mark_started(self) -> None:
        """Record that the Agent can take work and wake held on_message calls."""
        self._started = True
        self._stopping = False
        self._started_event.set()

    async def _start_plugin(self, config: dict) -> None:
        """Initialize LLM client and tools."""
        from pathlib import Path
        from corvidae.llm_plugin import LLMPlugin
        from corvidae.tool_collection import ToolCollectionPlugin
        self._registry = get_dependency(self.pm, "registry", ChannelRegistry)
        self._tools = {}
        self._tool_schemas = []
        self._base_dir = config.get("_base_dir", Path("."))
        self._fence_key = load_fence_key(self._base_dir)
        self._annotation_keys = frozenset(
            key for plugin in self.pm.get_plugins()
            for key in getattr(plugin, "model_visible_annotations", ())
        )

        # Get the LLM client from LLMPlugin (which owns the lifecycle).
        llm = get_dependency(self.pm, "llm", LLMPlugin)
        self._client = llm.get_client()

        # Get tool registry and config from ToolCollectionPlugin.
        tools_plugin = get_dependency(self.pm, "tools", ToolCollectionPlugin)
        self._snapshot_tools(tools_plugin)
        self._max_tool_result_chars = tools_plugin.max_result_chars
        self._tool_call_timeouts = tools_plugin.call_timeouts

        # The idle tracker is optional: a hand-built plugin manager may lack it.
        # shortcut: hand-built plugin managers omit the idle tracker; make it strict if a non-Runtime entry point appears
        self._idle = self.pm.get_plugin("idle")
        if self._idle is None:
            logger.warning(
                "no idle tracker registered (name 'idle'); idle signals are off — "
                "Runtime registers one, so this plugin manager was built by hand"
            )

        # Warm-on-idle (issue 993): a compaction that shrinks the window marks
        # the channel, and the next quiet tick past the period issues a
        # prefill-only call so the next real turn finds a warm KV cache.
        # daemon.cache_warm_seconds: absent -> default; 0 -> disabled;
        # invalid -> warn and default (never raise on config).
        self._warm_pending = {}
        self._warm_watch = None
        daemon_cfg = config.get("daemon")
        if not isinstance(daemon_cfg, dict):
            daemon_cfg = {}
        period = self._warm_period(daemon_cfg)
        if self._idle is not None and period > 0:
            self._warm_watch = self._idle.watch_channels(
                period, self._warm_if_pending, name="cache-warm"
            )

        # Everything _process_queue_item needs is in place.
        self._mark_started()

        logger.info(
            "on_start complete",
            extra={
                "tool_count": len(self._tools),
                "channel_count": len(self._registry.all()),
            },
        )

    async def _stop_plugin(self) -> None:
        """Release LLM client reference (lifecycle owned by LLMPlugin)."""
        if self._warm_watch is not None:
            self._warm_watch.cancel()
            self._warm_watch = None
        if self._warm_pending is not None:
            self._warm_pending.clear()
        self._client = None

    @hookimpl
    async def on_config_reload(self, config: dict) -> None:
        """Re-read agent config and re-borrow the LLM client from LLMPlugin.

        System prompt changes take effect only on new conversations (existing
        conversations retain their current ContextWindow.system_prompt).
        """
        # Re-read agent config values.
        agent_config = config.get("agent", {})
        self._chars_per_token = agent_config.get("chars_per_token", DEFAULT_CHARS_PER_TOKEN)
        self._request_logprobs = agent_config.get("request_logprobs", False)
        self._mid_conversation_system_role = _resolve_mid_conversation_system_role(agent_config)
        self._forks = parse_forks_config(agent_config)

        # Re-borrow the LLM client from LLMPlugin.
        # Avoids isinstance check so MagicMock(spec=LLMPlugin) works in tests.
        llm = self.pm.get_plugin("llm")
        if llm is not None and hasattr(llm, "get_client"):
            self._client = llm.get_client()

        logger.info("on_config_reload: agent config updated")
