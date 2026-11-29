"""Forks — background processes run as branches of the main window (#51).

A fork is one LLM call whose prompt is a prefix of the channel's rendered
window plus one appended ``user`` instruction. Because that prompt is a
strict prefix of something llama-server already holds in its slot, the fork
reuses the cached KV prefix instead of prefilling a separate prompt, and it
sees the agent's own system prompt, so first-person output is written by
the agent it describes (plans/forks.md Part 1).

This module holds the pure pieces: the prompt builder, the tool-block cut
snap, the ``agent.forks`` config parser, and the result/error types. The
call itself is ``Agent.fork`` (agent.py), which owns the inputs the prefix
depends on (tool schemas, build_prompt arguments, runtime override filter,
reasoning effort) and takes the client from the stage's profile
(``llm.stages``, #399). Plugins reach it through :func:`fork_agent`.

Config:
    agent:
      forks:
        enabled: true                 # default; false makes every live-window stage but compaction skip
        stages: null                  # null = every stage; or a list of names

A fork dispatches tools only when its caller passes ``max_tool_calls`` > 0,
and then only tools declared read-only (#1190; ``Agent.fork``).

A fork's reasoning budget, token cap and the like are request parameters of
the profile its stage maps to under ``llm.stages``, not ``agent.forks`` keys.

Stage names are opaque here: core never names the cognition plugins
(tests/test_trace_core.py), so each plugin passes its own stage name
to :func:`fork_agent` and a name nobody uses simply matches nothing.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from corvidae.attribution import reset_attribution, set_attribution
from corvidae.context import ContextWindow, late_result_ids, well_formed_calls

if TYPE_CHECKING:
    from corvidae.agent import Agent
    from corvidae.llm import LLMClient

#: Characters of a message quoted in a fork instruction to name where an
#: exchange or a consolidation range begins.
QUOTE_CHARS = 120

_FORKS_KEYS = frozenset({"enabled", "stages"})


class ForkRefused(Exception):
    """The model answered a fork with a tool call it may not make.

    A fork dispatches only read-only tools and only within its call cap
    (``Agent.fork``'s ``max_tool_calls``, default 0). A tool-call reply once
    no calls remain, or a malformed or repeated-id call, raises this, so the
    caller treats it as a failed fork and falls back.
    """


class ForkUnavailable(Exception):
    """A fork could not be built: no live window or no client for its stage."""


@dataclass(frozen=True)
class ForkResult:
    """What a fork returns.

    Attributes:
        text: The reply's content ("" when the model produced none).
        message: The raw assistant message dict from the response.
        usage: The response's usage envelope, or None.
        model: The model name the fork request was sent with (after any
            ``extra_body`` override), or None when the client can't say.
        latency_ms: Milliseconds of monotonic time for the whole fork, the same
            integer the stage-done line logs. It is ``time.monotonic()`` elapsed
            inside ``Agent.fork``, so it is not anchored to the epoch: do not
            subtract it from a row's ``ts`` or compare it across hosts.
            ``started`` is bound once, after the prompt is built and before the
            request loop, so the window covers every tool-call round, the tool
            dispatch between rounds, the per-channel lease wait and any
            ``yield_to_caller`` wait — the cost of the fork as the caller
            experienced it, not provider time. A fork under half a millisecond
            rounds to 0 (``round``, so 0.6 ms is 1 and 0.4 ms is 0); None means
            the result was built without timing at all (``view_call`` builds one,
            and older fakes do). 0 and NULL are different claims, and the
            recorder logs when it turns a non-None value into NULL, so that
            third route to NULL is visible rather than silent.
            The tests pin the dispatch inclusion, the equality with the log line
            and the 0/NULL distinction; they do not pin the exact binding point
            or that the clock is read once, so read the two lines of `Agent.fork`
            before treating this as measured.
    """

    text: str
    message: dict
    usage: dict | None = None
    model: str | None = None
    latency_ms: int | None = None


@dataclass(frozen=True)
class ViewInputs:
    """Everything channel-specific a rendered view needs, from the Agent.

    Attributes:
        system_prompt: Heads the view (the channel's identity + register).
        max_tokens: The channel's context budget (``max_context_tokens``).
        mid_role: ``build_prompt``'s ``mid_conversation_system_role``.
        apply_reasoning_history: The channel's ``reasoning_history`` policy,
            bound; mutates a message list in place.
        fence_key: The key fenced payloads' nonces derive from.
    """

    system_prompt: str
    max_tokens: int
    mid_role: str
    apply_reasoning_history: Callable[[list[dict]], None]
    fence_key: bytes


@dataclass(frozen=True)
class ForksConfig:
    """Parsed ``agent.forks`` section. Static operator flags, never tunables."""

    enabled: bool = True
    #: None means every stage; otherwise only the named stages fork.
    stages: frozenset[str] | None = None

    def stage_enabled(self, stage: str) -> bool:
        """Whether ``stage`` runs as a fork under this config."""
        return self.enabled and (self.stages is None or stage in self.stages)


def parse_forks_config(agent_config: dict) -> ForksConfig:
    """Parse and validate ``agent.forks`` from the agent config section.

    Raises:
        ValueError: on the removed ``reasoning_budget_tokens`` key, an
            unknown key, a non-boolean ``enabled``, or ``stages`` that is
            neither null nor a list of strings.
    """
    raw = agent_config.get("forks")
    if raw is None:
        return ForksConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"agent.forks must be a mapping; got {raw!r}")

    # The removed budget key: point at its replacement rather than the
    # generic unknown-key error.
    if "reasoning_budget_tokens" in raw:
        raise ValueError(
            "agent.forks.reasoning_budget_tokens was removed (#399); set "
            "reasoning_budget_tokens in the extra_body of the profile each "
            "stage maps to under llm.stages"
        )

    # Unknown keys are rejected so a typo doesn't silently leave forks off.
    unknown = set(raw) - _FORKS_KEYS
    if unknown:
        raise ValueError(f"agent.forks: unknown key(s) {sorted(unknown)}")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"agent.forks.enabled must be true or false; got {enabled!r}")

    stages_raw = raw.get("stages")
    if stages_raw is not None and (
        not isinstance(stages_raw, list) or not all(isinstance(s, str) for s in stages_raw)
    ):
        raise ValueError(
            f"agent.forks.stages must be a list of stage names or null; got {stages_raw!r}"
        )

    return ForksConfig(
        enabled=enabled,
        stages=frozenset(stages_raw) if stages_raw is not None else None,
    )


@dataclass(frozen=True)
class WindowSnapshot:
    """A copy of a channel's window to fork later (#628).

    ``conv`` is never the channel's live window: compaction can replace that
    before the fork runs. It holds the whole message list, not just a
    prefix, because :func:`build_fork_prompt` looks past the cut to tell
    which calls were pending at it.
    """

    conv: ContextWindow
    pending_ids: frozenset


def snapshot_window(conv: ContextWindow, pending_ids: frozenset) -> WindowSnapshot:
    """Copy ``conv`` (each message deep-copied, so later in-place edits to the
    live window don't leak in) with what rendering it needs."""
    copy_conv = ContextWindow(conv.channel_id, chars_per_token=conv.chars_per_token)
    copy_conv.system_prompt = conv.system_prompt
    copy_conv.fence_key = conv.fence_key
    copy_conv.messages = copy.deepcopy(conv.messages)
    return WindowSnapshot(copy_conv, frozenset(pending_ids))


def build_fork_prompt(
    conv: ContextWindow,
    cut: int | None,
    instruction: str,
    pending_ids: frozenset,
    mid_role: str,
) -> list[dict]:
    """``build_prompt(window[:cut])`` plus one appended user instruction.

    Pure: renders a throwaway window holding the first ``cut`` messages, so
    the channel's window is never touched. ``cut`` None means the whole
    window. The render is a prefix of the main turn's render only when no
    tool cycle straddles ``cut`` (see :func:`snap_cut_to_tool_boundary`).

    The pending set is as of the cut: ``pending_ids`` plus the id of every
    call before ``cut`` whose first result sits at or after it. Those calls
    were in flight when the reply at the cut was written, so they render as
    pending, not abandoned, even though the result has since landed (#185).

    Raises:
        ValueError: if ``cut`` is outside ``0..len(conv.messages)``.
    """
    n = len(conv.messages)
    if cut is None:
        cut = n
    if not 0 <= cut <= n:
        raise ValueError(f"fork cut {cut} outside 0..{n}")

    # Same system prompt and the same build_prompt arguments as step 7 of
    # the agent loop; only the message list is truncated.
    prefix = ContextWindow(conv.channel_id, chars_per_token=conv.chars_per_token)
    prefix.system_prompt = conv.system_prompt
    prefix.fence_key = conv.fence_key
    prefix.messages = conv.messages[:cut]
    # Calls before the cut whose first result lands at or after it were
    # pending as of the cut; render them that way, as the main turn did.
    result_at = _first_result_index(conv.messages)
    pending_at_cut = {
        c["id"]
        for m in prefix.messages
        for c in well_formed_calls(m)
        if result_at.get(c["id"], -1) >= cut
    }
    prompt = prefix.build_prompt(pending_ids | pending_at_cut, mid_conversation_system_role=mid_role)
    prompt.append({"role": "user", "content": instruction})
    return prompt


def _first_result_index(messages: list[dict]) -> dict[str, int]:
    """Index of the first result for each tool_call_id (build_prompt's rule)."""
    result_at: dict[str, int] = {}
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        call_id = m.get("tool_call_id")
        if m.get("role") == "tool" and isinstance(call_id, str) and call_id and call_id not in result_at:
            result_at[call_id] = i
    return result_at


def _straddling_result_index(messages: list[dict]) -> dict[str, int]:
    """First-result index of the calls a cut can straddle: late results excluded.

    A late result (#1046) belongs to no cycle: it renders where it arrived,
    so a cut between its call and it splits nothing.
    """
    late = late_result_ids(messages)
    return {k: v for k, v in _first_result_index(messages).items() if k not in late}


def snap_cut_forward(messages: list[dict], cut: int) -> int:
    """Move ``cut`` forward past the last result of every straddling cycle.

    The other way to clear a straddle (see
    :func:`snap_cut_to_tool_boundary`): drop the whole cycle instead of
    keeping it. Moving forward can straddle a later call whose results sit
    further on, so this repeats until stable. A late result (#1046) never
    straddles. May return ``len(messages)``.
    """
    result_at = _straddling_result_index(messages)
    while True:
        new_cut = cut
        for i in range(cut):
            for c in well_formed_calls(messages[i]):
                j = result_at.get(c["id"], -1)
                if j >= new_cut:
                    new_cut = j + 1
        if new_cut == cut:
            return cut
        cut = new_cut


def snap_cut_to_tool_boundary(messages: list[dict], cut: int) -> int:
    """Move ``cut`` back until no tool cycle straddles it.

    For an uninterrupted cycle (only system rows between call and results)
    build_prompt emits the assistant ``tool_calls`` message at the position
    of its last result. If a call sits before ``cut`` and any of its results
    at or after it, the prefix renders the call in place with placeholder
    results while the full window renders it later with the real ones, so
    the two prompts diverge there (and compaction would drop the call while
    keeping its results). Backing up to the call can land inside an earlier
    cycle, so this repeats until stable. A call with no result anywhere
    (in flight or abandoned) renders in place either way and never
    straddles. A late result (user or assistant row between call and
    result, #346) renders framed where it arrived and the call stays in
    place; it belongs to no cycle, so the cut may fall between them (#1046).
    """
    result_at = _straddling_result_index(messages)

    # Back up to the earliest straddling call; repeat to a fixpoint.
    while True:
        new_cut = cut
        for i in range(cut):
            if any(result_at.get(c["id"], -1) >= cut for c in well_formed_calls(messages[i])):
                new_cut = i
                break
        if new_cut == cut:
            return cut
        cut = new_cut


# Function-call markup openers: <function=…>, <function>, <function name=…>,
# <function_call…>, <functions.…> — but not prose like <functional>.
_FUNCTION_TAG = re.compile(r"<functions?(?:[=>\s_.])")


def looks_like_tool_call(text: str) -> bool:
    """Whether a fork's text reply is a tool call written out as text.

    ``tool_choice: "none"`` stops the server emitting structured
    ``tool_calls``, but the tools are still in the prompt and a model can
    write call markup into its content instead. That must not be taken as
    a summary, record or verdict: a bare ``{"name": ..., "arguments": ...}``
    object would even parse as a reply with nothing to report.
    """
    stripped = text.strip()
    if stripped.startswith("<tool_call>") or _FUNCTION_TAG.match(stripped):
        return True
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except ValueError:
            return False
        return isinstance(data, dict) and "name" in data and "arguments" in data
    return False


def window_db_ids(messages: list[dict]) -> set[int]:
    """The ``message_log`` rowids (``_db_id`` tags) present in a window's
    messages (or a slice of them)."""
    return {m["_db_id"] for m in messages if isinstance(m.get("_db_id"), int)}


def quote(text: str | None, limit: int = QUOTE_CHARS) -> str:
    """The first ``limit`` characters of ``text`` on one line, for naming a
    message in a fork instruction."""
    flat = " ".join((text or "").split())
    return flat[:limit] + ("…" if len(flat) > limit else "")


def fork_body(
    overrides: dict,
    profile_body: dict | None,
    stage_body: dict | None,
    tool_choice: str = "none",
) -> dict:
    """The call-level ``extra_body`` a fork sends on top of its client's.

    The client's instance body (the stage profile's ``extra_body``) is merged
    first by ``LLMClient.chat`` and this body wins over it, so a runtime
    override of a key the profile also sets is dropped here: the profile
    beats ``set_settings``. Then the stage's own body (``response_format``),
    then ``tool_choice``, which beats everything so a runtime override cannot
    change it. It is ``"none"`` unless the caller lets the fork call tools
    (``"auto"`` while its read-only tool-call cap has calls left).
    """
    # Overrides the profile also sets are not sent: the profile wins (R8).
    shadowed = profile_body or {}
    body = {k: v for k, v in overrides.items() if k not in shadowed}
    # The stage's own body, then the invariant.
    body.update(stage_body or {})
    body["tool_choice"] = tool_choice
    return body


async def view_call(
    client: "LLMClient",
    channel_id: str,
    messages: list[dict],
    *,
    extra_body: dict | None = None,
) -> ForkResult:
    """Send a rendered view (a :func:`build_fork_prompt` render) on ``client``.

    No tools and no ``tool_choice`` are sent. The caller binds the client
    once (``llm.get_client(stage)``) and has already set the
    attribution stage, channel id and trigger; this sets mode ``standalone``
    around the call.

    Raises:
        ForkRefused: the reply carries structured tool calls or text that
            looks like a tool call. Transport errors propagate.
    """
    # Attribute the call as a standalone (non-fork) request.
    token = set_attribution(mode="standalone")
    try:
        response = await client.chat(messages, tools=None, extra_body=extra_body)
    finally:
        reset_attribution(token)

    # A view never dispatches tools: tool calls, structured or written out,
    # are a failed reply.
    message = response["choices"][0]["message"]
    if message.get("tool_calls"):
        raise ForkRefused(
            f"view call on {channel_id} answered with "
            f"{len(message['tool_calls'])} tool call(s)"
        )
    if looks_like_tool_call(message.get("content") or ""):
        raise ForkRefused(f"view call on {channel_id} wrote a tool call as text")
    return ForkResult(
        text=message.get("content") or "",
        message=message,
        usage=response.get("usage"),
        model=client.request_model(extra_body),
    )


def view_agent(pm) -> "Agent | None":
    """Return the Agent plugin when it can supply view inputs, else None.

    Duck-typed like :func:`fork_agent`, but ignores ``agent.forks``: the
    view call is a plain client call, so it works with forks off.
    """
    if pm is None:
        return None
    agent = pm.get_plugin("agent")
    if not callable(getattr(agent, "view_inputs", None)):
        return None
    return agent


def fork_agent(pm, stage: str):
    """Return the Agent plugin when ``stage`` runs as a fork, else None.

    Duck-typed (``pm.get_plugin("agent")``), the same pattern the
    cognition plugins use for each other, so plugins don't import
    Agent. A disabled agent plugin degrades to a miss: a live-window
    stage skips (PRD §3.8.5); compaction makes the view call on
    a plain client call instead of a fork.
    """
    if pm is None:
        return None
    agent = pm.get_plugin("agent")
    enabled = getattr(agent, "fork_enabled", None)
    if not callable(enabled) or not enabled(stage):
        return None
    return agent
