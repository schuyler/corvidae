"""ForkPlugin — forks of a channel's window and the view lookup (#51).

A fork is one LLM call whose prompt is a prefix of the channel's rendered
window plus one appended ``user`` instruction (see :mod:`corvidae.fork`). The
plugin owns the call: it renders the window it is given, sends that window's
own tool view, and takes the client from the stage's profile (``llm.stages``,
#399). Plugins that fork list ``fork`` in ``depends_on`` and resolve it with
``get_dependency``; they ask :meth:`ForkPlugin.fork_enabled` before forking.

Config:
    agent:
      forks:
        enabled: true                 # default; false makes every live-window stage but compaction skip
        stages: null                  # null = every stage; or a list of names

A fork is one model request and dispatches no tool; a caller that offers tools
(``offer_tools``) answers the calls itself.

Stage names are opaque here: core never names the cognition plugins
(tests/test_trace_core.py), so each plugin passes its own stage name to
:meth:`ForkPlugin.fork` and a name nobody uses simply matches nothing.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from itertools import count

from corvidae.agent import Agent
from corvidae.attribution import (
    get_attribution,
    lease_scope,
    reset_attribution,
    set_attribution,
)
from corvidae.channel import Channel, ChannelRegistry, resolve_persisted_channel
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
from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl
from corvidae.llm_plugin import LLMPlugin

logger = logging.getLogger(__name__)


class ForkPlugin(CorvidaePlugin):
    """Runs forks of a channel's window and builds the inputs of a view call."""

    depends_on = frozenset({"agent", "llm", "registry"})
    optional_depends_on = frozenset({"config_watcher"})
    reloadable_keys = ("agent.forks",)

    def __init__(self) -> None:
        self._forks: ForksConfig = ForksConfig()
        # A per-call discriminator for the stage records (#469): a trace can
        # fork more than once under one stage (a plugin may run one stage
        # several times per trace), so (trace_id, stage) alone cannot pair a
        # start with its done.
        self._fork_seq = count(1)

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        # Validated at startup by validate_agent_config, so a bad section
        # never gets this far.
        self._forks = parse_forks_config(config.get("agent", {}))

    @hookimpl
    async def on_start(self, config: dict) -> None:
        self._agent = get_dependency(self.pm, "agent", Agent)
        self._llm = get_dependency(self.pm, "llm", LLMPlugin)
        self._registry = get_dependency(self.pm, "registry", ChannelRegistry)

    @hookimpl
    async def on_config_watcher_reloaded(self, config: dict) -> None:
        self._forks = parse_forks_config(config.get("agent", {}))

    def fork_enabled(self, stage: str) -> bool:
        """Whether ``stage`` runs as a fork (agent.forks.enabled and stages)."""
        return self._forks.stage_enabled(stage)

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
        # The live conversation's own prompt is the one the agent had (D17).
        conv = channel.conversation
        system_prompt = (
            conv.system_prompt if conv is not None
            else await self._agent.channel_system_prompt(channel)
        )
        return ViewInputs(
            system_prompt=system_prompt,
            max_tokens=resolved["max_context_tokens"],
            mid_role=self._agent.mid_conversation_system_role,
            fence_key=self._agent._fence_key,
        )

    async def fork(
        self,
        channel: Channel,
        instruction: str,
        *,
        stage: str,
        cut: int | None = None,
        extra_body: dict | None = None,
        snapshot: WindowSnapshot | None = None,
        continuation: Sequence[dict] = (),
        offer_tools: bool = False,
    ) -> ForkResult:
        """Run one fork of the channel's window: one model request (GitHub
        issue #51).

        The prompt is ``build_prompt(window[:cut])`` plus ``instruction`` as
        a user turn, then ``continuation`` as given, built with what step 7 of
        the agent loop uses (the window's tool schemas, pending ids,
        mid-conversation role, override filter, reasoning effort untouched), so
        the server reuses the cached prefix when the stage's profile shares the
        foreground turn's. ``cut`` None forks from the whole window. With ``snapshot``
        (#628) the prompt is rendered from that copy of the window, as it stood
        when it was taken, instead of the live window (compaction's
        consolidation forks after the turn), and carries the tool schemas that
        window had.

        The window's tool view is sent as it stands: a fork does not refresh
        it against the tool registry and never writes the window, so after a
        registry change a fork keeps the old list until the channel's next
        turn.

        The request goes to ``stage``'s profile (``llm.stages``, else the
        default chat profile): its endpoint, model and ``extra_body``. A
        runtime override of a key that ``extra_body`` also sets is not sent,
        so the profile wins (see :func:`corvidae.fork.fork_body`). A fork
        also sends ``extra_body`` (a stage's ``response_format``) and a
        ``tool_choice`` applied last so ``set_settings`` can't re-enable tool
        calls: ``"auto"`` when ``offer_tools``, else ``"none"``.

        Mutates nothing, persists nothing, fires no hooks and dispatches no
        tool. With ``offer_tools`` a reply that carries tool calls is returned
        in ``ForkResult.message`` for the caller to answer and send back as
        ``continuation``; the calls are not validated here. Attribution gains
        ``mode="fork"`` for the request; the caller sets ``stage``.

        Raises:
            ForkUnavailable: no live window or no client for ``stage``.
            ForkRefused: the model answered with a tool call when none was
                offered, or wrote tool calls out as text.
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
        client = self._llm.get_client(stage)
        if client is None:
            raise ForkUnavailable(
                f"no LLM client for stage {stage}; set llm.stages.{stage} or "
                "define a default chat profile"
            )
        profile_body = self._llm.profile_config(stage).get("extra_body")

        messages = build_fork_prompt(
            conv,
            cut,
            instruction,
            pending,
            self._agent.mid_conversation_system_role,
        ) + list(continuation)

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
            body = fork_body(
                self._agent._llm_overrides(channel), profile_body, extra_body,
                tool_choice="auto" if offer_tools else "none",
            )
            # A fork extends this channel's prefix, so it takes the channel's
            # key whatever key the caller holds (#363).
            with lease_scope(channel.id):
                # The window's own schemas: a fork must share the turn's prefix.
                response = await client.chat(
                    messages,
                    tools=conv.tool_view.schemas or None,
                    extra_body=body,
                )
            message = response["choices"][0]["message"]
            tool_calls = message.get("tool_calls")
            if tool_calls and not offer_tools:
                raise ForkRefused(
                    f"fork on {channel.id} answered with "
                    f"{len(tool_calls)} tool call(s)"
                )
            if not tool_calls and looks_like_tool_call(message.get("content") or ""):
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
