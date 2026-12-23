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

A fork dispatches tools only when its caller passes ``max_tool_calls`` > 0,
and then only tools declared read-only (#1190).

Stage names are opaque here: core never names the cognition plugins
(tests/test_trace_core.py), so each plugin passes its own stage name to
:meth:`ForkPlugin.fork` and a name nobody uses simply matches nothing.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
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
from corvidae.provenance import PROVENANCE_KEY, ItemMetadata, encode, frame
from corvidae.tool import declares_read_only, dispatch_tool_call
from corvidae.tool_collection import ToolCollectionPlugin
from corvidae.tool_policy import disabled_on

logger = logging.getLogger(__name__)


class ForkPlugin(CorvidaePlugin):
    """Runs forks of a channel's window and builds the inputs of a view call."""

    depends_on = frozenset({"agent", "llm", "tools", "registry"})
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
        self._tools = get_dependency(self.pm, "tools", ToolCollectionPlugin)
        self._registry = get_dependency(self.pm, "registry", ChannelRegistry)

    @hookimpl
    async def on_config_reload(self, config: dict) -> None:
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
        max_tool_calls: int = 0,
        yield_to_caller: Callable[[], Awaitable[None]] | None = None,
    ) -> ForkResult:
        """Run one fork of the channel's window (GitHub issue #51).

        The prompt is ``build_prompt(window[:cut])`` plus ``instruction`` as
        a user turn, built with what step 7 of the agent loop uses (the
        window's tool schemas, pending ids, mid-conversation role, override
        filter, reasoning effort untouched), so the server reuses the cached
        prefix when the stage's profile shares the main turn's. ``cut`` None
        forks from the whole window. With ``snapshot`` (#628) the prompt is
        rendered from that copy of the window, as it stood when it was taken,
        instead of the live window (compaction's consolidation forks after the
        turn), and carries the tool schemas that window had.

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
                    self._agent._llm_overrides(channel), profile_body, extra_body,
                    tool_choice="auto" if used < max_tool_calls else "none",
                )
                # A fork extends this channel's prefix, so it takes the
                # channel's key whatever key the caller holds (#363). The
                # lease covers the request only, not tool dispatch.
                with lease_scope(channel.id):
                    # The window's own schemas: a fork must share the turn's prefix.
                    response = await client.chat(
                        messages,
                        tools=conv.tool_view.schemas or None,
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
                    view = conv.tool_view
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
                            schemas={
                                spec["name"]: spec["parameters"]
                                for schema in view.schemas
                                if (spec := schema.get("function")) and spec.get("parameters")
                            },
                            channel=channel,
                            task_queue=None,
                            pm=None,
                            call_timeouts=self._tools.call_timeouts,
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
