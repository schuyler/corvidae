"""Tool abstraction for the agent loop.

This module defines the Tool dataclass, ToolRegistry, tool_to_schema(),
execute_tool_call(), dispatch_tool_call(), and ToolCallResult.
These are part of the public API for external plugins.

Public API:
    - Tool: dataclass wrapping a callable with its name and schema
    - ToolRegistry: collection of Tool instances with dict/schema views
    - tool_to_schema(): generate a Chat Completions schema from a typed function
    - ToolContext: context injected into tools that declare a ``_ctx`` parameter
    - ToolCallResult: result of a single dispatched tool call
    - dispatch_tool_call(): parse, dispatch, and wrap a tool call from an LLM response
    - ToolTimeouts: the per-call time bound (default plus per-tool overrides)
    - resolve_own_timeout(): read a tool's declared ``own_timeout`` at dispatch
    - declares_untrusted_output(): read a tool's ``returns_untrusted`` declaration
    - declares_read_only(): read a tool's ``reads_only`` declaration (forks, #1190)
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from jsonschema import Draft202012Validator
from pydantic import create_model

# Maximum characters in a tool result before truncation. Override via agent.max_tool_result_chars in agent.yaml.
MAX_TOOL_RESULT_CHARS = 100_000
# Appended to truncated tool results. Format with original_len=<int>. Uses em-dash (U+2014).

_LOG_TRUNCATION_LENGTH = 200

# Default bound, in seconds, on a single tool call (tools.call_timeout).
DEFAULT_CALL_TIMEOUT: float = 600.0
# Result string for a timed-out call. Format with name=<tool>, bound=<seconds>.
TIMEOUT_RESULT_TEMPLATE = "Error: tool '{name}' timed out after {bound:g}s"
# WARNING when the tool honoured the cancellation.
TIMEOUT_WARNING_HONOURED = (
    "tool %s timed out after %gs on %s (call %s) and was cancelled; "
    "raise tools.timeouts.%s if this tool legitimately runs longer"
)
# WARNING when the tool swallowed the cancellation and its late result was dropped.
TIMEOUT_WARNING_IGNORED = (
    "tool %s timed out after %gs on %s (call %s) but ignored cancellation; "
    "its late result was discarded \u2014 the tool must re-raise CancelledError; "
    "raise tools.timeouts.%s if this tool legitimately runs longer"
)

if TYPE_CHECKING:
    from corvidae.channel import Channel
    from corvidae.task import TaskQueue

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolTimeouts:
    """Per-call time bounds: a default plus per-tool overrides.

    ``None`` means no bound. Config-free: the parser lives with the
    ToolCollectionPlugin, which owns the ``tools.*`` keys.
    """

    default: float | None = DEFAULT_CALL_TIMEOUT
    per_tool: Mapping[str, float | None] = field(default_factory=dict)

    def for_tool(self, name: str) -> float | None:
        """Return the bound for ``name``; an override wins, including None."""
        return self.per_tool[name] if name in self.per_tool else self.default


# Bound applied when a caller passes nothing, so third-party callers of the
# public dispatch_tool_call are bounded too.
DEFAULT_TOOL_TIMEOUTS = ToolTimeouts()

#: The per-call veto check dispatch_tool_call runs before a call (#148):
#: called with (channel, tool name, validated arguments, trace id), it returns
#: the refusal text to give the model, or None to let the call run.
#: ``Agent.check_tool_call`` is the one implementation; every dispatch path
#: passes it.
ToolCheck = Callable[["Channel", str, dict, "str | None"], Awaitable["str | None"]]

# Tool names whose unreadable own_timeout has already been warned about.
_warned_own_timeout: set[str] = set()


def resolve_own_timeout(tool_fn: Callable, name: str | None = None) -> float | None:
    """Read the ``own_timeout`` a tool declares, or None if it declares none.

    ``own_timeout`` is a number or a zero-argument callable returning
    ``float | None``, set as an attribute on the registered callable. It is
    read per call so it tracks live config. A bound method reads its
    function's attribute (a method object forwards ``__dict__`` to its
    function). For a partial or callable instance, set the
    attribute on that object itself; a class-level property is not read.

    A callable that raises, or a value that is not a finite real number,
    is rescued as None (the outer bound then applies) with one WARNING per
    tool name per process.
    """
    # Look up via vars() so Mock/AsyncMock tools cannot invent an attribute.
    try:
        declared = vars(tool_fn).get("own_timeout")
    except TypeError:
        # No __dict__ on this callable, so nothing can be declared.
        return None
    if declared is None:
        return None
    label = name or getattr(tool_fn, "__name__", repr(tool_fn))
    try:
        value = declared() if callable(declared) else declared
    except Exception as exc:
        _warn_own_timeout(label, declared, type(exc).__name__, exc_info=True)
        return None
    if value is None:
        return None
    # bool is an int subclass but never a sensible timeout.
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        _warn_own_timeout(label, value, "invalid value", exc_info=False)
        return None
    return float(value)


def _warn_own_timeout(label: str, value: object, why: str, *, exc_info: bool) -> None:
    """Log (once per tool per process) that own_timeout was unreadable."""
    if label in _warned_own_timeout:
        return
    _warned_own_timeout.add(label)
    logger.warning(
        "tool %s declares an unreadable own_timeout %r (%s); applying the "
        "outer tools.call_timeout instead \u2014 fix the tool's own_timeout",
        label, value, why, exc_info=exc_info,
    )


def _outer_bound(
    fn_name: str, tool_fn: Callable, call_timeouts: ToolTimeouts
) -> float | None:
    """Effective outer bound for a call, skipping it when the tool's own is shorter."""
    bound = call_timeouts.for_tool(fn_name)
    if bound is None:
        return None
    own = resolve_own_timeout(tool_fn, fn_name)
    # R4: the tool's own (<=) timeout fires first and reports itself.
    if own is not None and own <= bound:
        logger.debug(
            "outer call timeout skipped: tool's own timeout is not longer",
            extra={"tool": fn_name, "own_timeout": own, "bound": bound},
        )
        return None
    return bound


def tool_to_schema(fn: Callable) -> dict:
    """Generate a Chat Completions tool schema from a typed function.

    Extracts parameter types from the function signature and generates
    a JSON schema compatible with OpenAI's function calling format.
    The first line of the docstring becomes the tool description.

    Args:
        fn: An async function with type-annotated parameters

    Returns:
        Dict with 'type: function' and 'function' key containing name,
        description, and parameters schema
    """
    sig = inspect.signature(fn)
    fields = {}
    for param_name, param in sig.parameters.items():
        # Explicitly skip _-prefixed parameters — they are injected at
        # call time by dispatch_tool_call, not supplied by the LLM.
        if param_name.startswith("_"):
            continue
        # Variadic parameters are not arguments the model supplies: a **kwargs
        # became a required string property and made every call to such a tool
        # refuse (#1161).
        if param.kind in (
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            continue
        annotation = param.annotation if param.annotation is not inspect.Parameter.empty else str
        # A parameter with a default is optional; marking it required (as this
        # did) told the model to send values it did not need, and now that
        # arguments are validated (#1161) it also refused calls the tool would
        # have accepted.
        if param.default is inspect.Parameter.empty:
            fields[param_name] = (annotation, ...)
        else:
            fields[param_name] = (annotation, param.default)

    model = create_model(fn.__name__, **fields)
    schema = model.model_json_schema()

    # Strip top-level title
    schema.pop("title", None)

    # Strip title from each property
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)

    # Reject keys the tool does not take, so a wrong name is named back to the
    # model instead of reaching the call as a TypeError (#1161). A tool with
    # **kwargs accepts anything, so it keeps the default (permissive).
    if not any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        schema["additionalProperties"] = False

    description = ""
    if fn.__doc__:
        description = fn.__doc__.strip().splitlines()[0]

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": description,
            "parameters": schema,
        },
    }


@dataclass
class Tool:
    """A tool wrapping a callable with its name and schema.

    Attributes:
        name: The tool's name (used as the key in the tools dict)
        fn: The async callable implementing the tool
        schema: The Chat Completions schema dict for LLM function calling
    """

    name: str
    fn: Callable
    schema: dict

    @classmethod
    def from_function(cls, fn: Callable) -> "Tool":
        """Create a Tool from a callable, auto-generating name and schema.

        Args:
            fn: An async callable with type-annotated parameters

        Returns:
            Tool instance with name=fn.__name__ and auto-generated schema

        Raises:
            TypeError: If fn is not a coroutine function (i.e. not async).
        """
        if not asyncio.iscoroutinefunction(fn):
            raise TypeError(
                f"Tool function {fn.__qualname__!r} must be async (a coroutine function)"
            )
        schema = tool_to_schema(fn)
        return cls(name=fn.__name__, fn=fn, schema=schema)


class ToolRegistry:
    """Holds Tool instances. Provides dict and schema list views.

    Plugins append Tool instances (or bare callables) to the registry
    during the register_tools hook. Bare callables are auto-wrapped via
    Tool.from_function() for backward compatibility.
    """

    def __init__(self) -> None:
        self._tools: list[Tool] = []

    def add(self, tool: Tool) -> None:
        """Add a Tool instance to the registry.

        Args:
            tool: The Tool to add
        """
        self._tools.append(tool)

    def as_dict(self) -> dict[str, Callable]:
        """Return a dict mapping tool names to their callables.

        Returns:
            Dict of {name: fn} for all registered tools
        """
        return {t.name: t.fn for t in self._tools}

    def schemas(self) -> list[dict]:
        """Return a list of tool schemas for LLM function calling.

        Returns:
            List of schema dicts in Chat Completions format
        """
        return [t.schema for t in self._tools]

    def exclude(self, *names: str) -> "ToolRegistry":
        """Return a new ToolRegistry without the named tools.

        Args:
            *names: Tool names to exclude

        Returns:
            New ToolRegistry containing all tools except those named
        """
        excluded = set(names)
        new_registry = ToolRegistry()
        for tool in self._tools:
            if tool.name not in excluded:
                new_registry.add(tool)
        return new_registry

    def __len__(self) -> int:
        return len(self._tools)


def check_tool_args(schema: dict | None, args: dict) -> str | None:
    """Return a correction message when ``args`` do not fit ``schema``, else None.

    PRD §3.5.1: a tool call's arguments are validated against the generated
    schema before the call. The message names the key, the value that was sent
    and what the schema says about it, so the model can correct it in one turn
    (AGENTS.md, "On rejected input").

    The wording of what is accepted is ``jsonschema``'s own: it already says
    "not one of ['fast', 'slow']" or "is not of type 'string'", and re-deriving
    that from the schema by hand produced wrong "accepted" answers (#1170). The one thing it does not say is which keys the
    tool takes, so that is added for an unknown key.

    The rejected value goes in the tool result, back to the caller that sent it
    in this same turn. It is not added to this call's log record -- the tool
    result itself is persisted like any other, and the arguments are already
    logged at DEBUG by the dispatch.
    """
    if not schema:
        return None
    validator = Draft202012Validator(schema)
    errors = sorted(
        validator.iter_errors(args),
        # An unknown key is the more useful correction when both are wrong:
        # it is usually a misspelling of a required one.
        key=lambda e: 0 if e.validator == "additionalProperties" else 1,
    )
    if not errors:
        return None

    exc = errors[0]
    where = ".".join(str(p) for p in exc.absolute_path)
    subject = f"{where}: " if where else ""
    takes = ""
    if exc.validator == "additionalProperties":
        # The object the error is on, not the root: the path just printed names
        # that level, so the key list has to belong to it (#1170).
        node = _at(schema, exc.absolute_path, schema)
        keys = sorted(str(k) for k in (node.get("properties") or {}))
        if keys:
            takes = f"; it takes: {', '.join(keys)}"
    detail = exc.message
    if exc.validator == "anyOf" and exc.context:
        # pydantic's shape for every optional parameter: say what each arm said
        # rather than "is not valid under any of the given schemas".
        arms = "; ".join(e.message for e in exc.context)
        detail = f"{detail} ({arms})"
    return (
        f"Error: tool call rejected — {subject}{detail}{takes}. Correct the "
        f"arguments and call again"
    )


def _at(schema: dict, path, start: object | None = None) -> dict:
    """The schema node at ``path``, following ``$ref`` at every step."""
    node: object = _resolve(schema, schema) if start is None else start
    for part in path:
        node = _resolve(node, schema)
        if not isinstance(node, dict):
            return {}
        if isinstance(part, int):
            node = node.get("items", node)
        else:
            node = (node.get("properties") or {}).get(str(part), node)
    node = _resolve(node, schema)
    return node if isinstance(node, dict) else {}


def _resolve(node: object, schema: dict) -> object:
    """Follow a chain of ``$ref`` into ``$defs``, a bounded number of steps."""
    for _ in range(8):
        if not isinstance(node, dict) or "$ref" not in node:
            return node
        name = str(node["$ref"]).rsplit("/", 1)[-1]
        node = (schema.get("$defs") or {}).get(name, node)
    return node


async def execute_tool_call(
    tool_fn: Callable,
    args: dict,
    *,
    channel: "Channel | None" = None,
    tool_call_id: str,
    task_queue: "TaskQueue | None" = None,
) -> str:
    """Invoke a tool function, injecting ToolContext if the function declares ``_ctx``.

    Inspects the function signature for a ``_ctx`` parameter. If present,
    constructs a ToolContext from the provided channel, tool_call_id, and
    task_queue and injects it. Otherwise, calls with args only.

    Does **not** catch exceptions — callers are responsible for error handling
    since the two call sites (Agent and tools.subagent.run_agent_loop) have
    different error-reporting requirements.

    Args:
        tool_fn: The async tool callable to invoke.
        args: Dict of keyword arguments from the LLM (JSON-parsed).
        channel: Channel for ToolContext injection. None when unavailable.
        tool_call_id: The LLM-assigned call ID for this invocation.
        task_queue: TaskQueue for ToolContext injection. None when unavailable.

    Returns:
        str(result) of the tool function's return value, whole: a result
        over tools.max_result_chars is cut when the loop offers it for storage,
        and the rest spilled (#575).
    """
    sig = inspect.signature(tool_fn)
    call_kwargs = dict(args)

    if "_ctx" in sig.parameters:
        call_kwargs["_ctx"] = ToolContext(
            channel=channel,
            tool_call_id=tool_call_id,
            task_queue=task_queue,
        )

    if not asyncio.iscoroutinefunction(tool_fn):
        logger.warning("Tool %s is not async; wrapping in to_thread", tool_fn.__qualname__)
        result = await asyncio.to_thread(tool_fn, **call_kwargs)
    else:
        result = await tool_fn(**call_kwargs)
    return str(result)


def _truncate(s: str, maxlen: int = _LOG_TRUNCATION_LENGTH) -> str:
    """Truncate a string to maxlen characters, appending '...' if truncated."""
    return s[:maxlen] + "..." if len(s) > maxlen else s


@dataclass
class ToolCallResult:
    """Result of executing a single tool call.

    Attributes:
        tool_call_id: The LLM-assigned call ID for this invocation.
        tool_name: The name of the tool that was called.
        content: The result string to return to the LLM (may be an error message).
        latency_ms: Wall-clock time for execute_tool_call in milliseconds, or None
            if the tool was never invoked (JSON parse error, unknown tool).
        error: True when the result is an error message, False on success.
    """

    tool_call_id: str
    tool_name: str
    content: str
    latency_ms: float | None
    error: bool


def _timed_out(
    fn_name: str,
    bound: float | None,
    channel_label: str,
    call_id: str,
    *,
    honoured: bool,
    exc: BaseException | None = None,
) -> str:
    """Log the timeout WARNING and return the error result string."""
    template = TIMEOUT_WARNING_HONOURED if honoured else TIMEOUT_WARNING_IGNORED
    logger.warning(
        template, fn_name, bound, channel_label, call_id, fn_name,
        extra={
            "tool": fn_name,
            "channel": channel_label,
            "tool_call_id": call_id,
            "timeout": bound,
        },
        exc_info=exc,
    )
    return TIMEOUT_RESULT_TEMPLATE.format(name=fn_name, bound=bound)


def _attributed(channel: "Channel | None", **fields: object) -> dict:
    """Log ``extra`` for a record about one tool call, naming its channel.

    R397: a tool line that cannot be attributed is indistinguishable from
    another channel's, which is what made the Signal + heartbeat interleave
    unreadable. A call with no channel leaves the key off rather than
    logging the string "None", so a reader can tell the two apart.
    """
    if channel is not None:
        fields["channel"] = channel.id
    return fields


async def dispatch_tool_call(
    call: dict,
    tools: dict[str, Callable],
    *,
    schemas: dict[str, dict] | None = None,
    channel: "Channel | None" = None,
    task_queue: "TaskQueue | None" = None,
    pm=None,
    call_timeouts: ToolTimeouts = DEFAULT_TOOL_TIMEOUTS,
    check: ToolCheck | None = None,
    trace_id: str | None = None,
) -> ToolCallResult:
    """Parse, dispatch, and wrap a single tool call from an LLM response.

    Handles the full lifecycle of a tool call: JSON parsing, unknown-tool
    detection, invocation via execute_tool_call, error wrapping, logging,
    and firing the transform_tool_result hook.

    The transform_tool_result hook fires ONLY when execute_tool_call was
    invoked (success or exception). Pre-dispatch errors (JSON parse failure,
    unknown tool, rejected arguments, a refusal) return early and skip the hook.

    Args:
        call: A tool call dict from the LLM response with keys 'id' and 'function'.
        tools: Dict mapping tool names to async callable functions.
        schemas: Dict mapping tool names to their generated JSON schemas; when
            given, the parsed arguments are validated against the call's schema
            before the call (PRD §3.5.1, #1161).
        channel: Channel for ToolContext injection. None when unavailable.
        task_queue: TaskQueue for ToolContext injection. When None and ``pm``
            is given, the queue of the plugin registered as ``task``; None
            when there is none.
        pm: pluggy PluginManager for firing transform_tool_result and, when
            ``task_queue`` is None, for finding the task queue. None to skip.
        call_timeouts: Bound on the call (default 600 s, per-tool overrides).
            A timeout cancels the tool and returns an error result; the
            outer bound is skipped when the tool declares a not-longer
            ``own_timeout``.
        check: The per-call veto (should_execute_tool, #148), run once the
            arguments validate and before the call; its text, when it
            returns any, is the call's result and the tool does not run.
            Skipped when ``channel`` is None, since the check needs one.
        trace_id: The trace the call belongs to, offered to ``check``.

    Returns:
        ToolCallResult with the content, error flag, and timing information.
    """
    call_id: str = call["id"]
    fn_name: str = call["function"]["name"]
    raw_args: str = call["function"]["arguments"]

    # Step 1: Parse arguments
    try:
        args = json.loads(raw_args)
    except json.JSONDecodeError:
        logger.warning(
            "malformed tool call arguments",
            extra=_attributed(channel, tool=fn_name, raw_args=_truncate(raw_args)),
        )
        content = f"Error: malformed arguments for tool '{fn_name}'"
        return ToolCallResult(
            tool_call_id=call_id,
            tool_name=fn_name,
            content=content,
            latency_ms=None,
            error=True,
        )

    # Step 2: Log dispatch
    logger.info(
        "tool call dispatched",
        extra=_attributed(channel, tool=fn_name, arg_keys=list(args.keys())),
    )
    logger.debug(
        "tool call arguments",
        extra=_attributed(channel, tool=fn_name, arguments=_truncate(json.dumps(args))),
    )

    # Step 3: Check the tool exists, then that its arguments fit its schema.
    # Validating before the call is PRD §3.5.1: a wrong key used to reach the
    # tool and surface as TypeError inside "tool failed" (#1161). An unknown key
    # is only caught when the schema forbids extras, which tool_to_schema now
    # does for every tool that does not take **kwargs.
    if fn_name not in tools:
        logger.warning(
            "unknown tool called: %s",
            fn_name,
            extra=_attributed(channel, tool=fn_name),
        )
        content = f"Error: unknown tool '{fn_name}'"
        return ToolCallResult(
            tool_call_id=call_id,
            tool_name=fn_name,
            content=content,
            latency_ms=None,
            error=True,
        )

    rejection = check_tool_args((schemas or {}).get(fn_name), args)
    if rejection is not None:
        logger.warning(
            "tool call arguments rejected",
            extra=_attributed(channel, tool=fn_name, arg_keys=list(args.keys())),
        )
        return ToolCallResult(
            tool_call_id=call_id,
            tool_name=fn_name,
            content=rejection,
            latency_ms=None,
            error=True,
        )

    # Step 3b: Offer the validated call to the veto check (PRD §3.5.12). It
    # runs before the call's own time bound starts, under the channel's check
    # allowance; a refusal is the call's result and the tool does not run.
    if check is not None and channel is not None:
        refusal = await check(channel, fn_name, args, trace_id)
        if refusal is not None:
            return ToolCallResult(
                tool_call_id=call_id,
                tool_name=fn_name,
                content=refusal,
                latency_ms=None,
                error=True,
            )

    # Step 4: Execute the tool (ACP / overrides go through ToolBackend; else inline)
    from corvidae.tools.backends import resolve_tool_backend

    if task_queue is None and pm is not None:
        task_queue = getattr(pm.get_plugin("task"), "task_queue", None)

    backend = resolve_tool_backend(
        channel,
        tools,
        tool_call_id=call_id,
        task_queue=task_queue,
    )
    latency_ms: float | None = None
    error = False
    tool_start = time.monotonic()
    channel_label = channel.id if channel is not None else "no channel"
    tool_fn = tools[fn_name]
    # Outer bound (None => no deadline). The scope wraps step 4 only, so a
    # slow transform_tool_result hook is never reported as a tool timeout.
    bound = _outer_bound(fn_name, tool_fn, call_timeouts)
    scope = asyncio.timeout(bound)
    try:
        async with scope:
            if backend is not None:
                content = await backend.run(fn_name, args, channel)
            else:
                content = await execute_tool_call(
                    tool_fn,
                    args,
                    channel=channel,
                    tool_call_id=call_id,
                    task_queue=task_queue,
                )
        latency_ms = round((time.monotonic() - tool_start) * 1000, 1)
        if scope.expired():
            # The tool swallowed the cancel and returned: discard the late result.
            content = _timed_out(fn_name, bound, channel_label, call_id, honoured=False)
            error = True
        else:
            logger.info(
                "tool call result",
                extra=_attributed(
                    channel,
                    tool=fn_name,
                    result_length=len(str(content)),
                    latency_ms=latency_ms,
                ),
            )
            logger.debug(
                "tool call result content",
                extra=_attributed(
                    channel, tool=fn_name, content=_truncate(str(content))
                ),
            )
    except Exception as exc:
        latency_ms = round((time.monotonic() - tool_start) * 1000, 1)
        if scope.expired():
            # Our deadline fired: a TimeoutError means the cancel was honoured,
            # anything else means the tool raised while handling it.
            content = _timed_out(
                fn_name, bound, channel_label, call_id,
                honoured=isinstance(exc, TimeoutError), exc=exc,
            )
        else:
            # Includes a tool's OWN TimeoutError raised before the deadline.
            logger.warning(
                "tool %s raised exception",
                fn_name,
                exc_info=True,
                extra=_attributed(channel, tool=fn_name),
            )
            content = f"Error: tool '{fn_name}' failed"
        error = True

    # Step 5: Fire transform_tool_result hook (only when the tool was invoked)
    if pm is not None:
        hook_result = await pm.ahook.transform_tool_result(
            tool_name=fn_name, result=content, channel=channel,
        )
        if hook_result is not None:
            content = hook_result

    return ToolCallResult(
        tool_call_id=call_id,
        tool_name=fn_name,
        content=content,
        latency_ms=latency_ms,
        error=error,
    )


@dataclass
class ToolContext:
    """Context injected into tools that declare a ``_ctx`` parameter.

    Constructed per tool call by ``dispatch_tool_call``. Tools without
    ``_ctx`` work exactly as before.

    Attributes:
        channel: The channel this tool call is executing on. None when
            dispatch_tool_call is called without channel context (e.g.,
            background task sub-agent loops).
        tool_call_id: The LLM-assigned call ID for this invocation.
        task_queue: The TaskQueue for enqueueing background work. None
            when no TaskPlugin is registered, and for a call whose caller
            passed neither a queue nor a plugin manager.
    """

    channel: Channel | None
    tool_call_id: str
    task_queue: TaskQueue | None


def declares_spill_reader(tool_fn: Callable) -> bool:
    """True when the tool declares ``reads_spill_files = True``."""
    return getattr(tool_fn, "reads_spill_files", False) is True


def declares_untrusted_output(tool_fn: Callable | None) -> bool:
    """True when the tool declares ``returns_untrusted = True``: its results
    carry outside content and reach the model fenced."""
    return getattr(tool_fn, "returns_untrusted", False) is True


def declares_read_only(tool_fn: Callable | None) -> bool:
    """True when the tool declares ``reads_only = True``: it changes nothing,
    so a fork may call it (#1190). Nothing is read-only by default."""
    return getattr(tool_fn, "reads_only", False) is True
