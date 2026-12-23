"""A ``subagent`` or ``fork_self`` tool's background result reaches the calling model (#1498).

The real path: a real ``Agent``, ``TaskPlugin``, ``LLMPlugin`` and the real
``subagent`` and ``fork_self`` tools, with only the HTTP session faked
(``tests/test_lease_integration.py``). The model call the result starts ends
on the result row, so "the next model call sees the result" is asserted on
the last message of a call that starts after the background task finishes.
"""

from __future__ import annotations

import asyncio

import pytest
from helpers import sent_texts
from llm_response_fixtures import (
    _make_text_response,
    _make_tool_call,
    _make_tool_call_response,
)
from test_lease_integration import make_stack, script, send, until  # noqa: F401 (fixture)

from corvidae.outbound import OutboundMessage

LAUNCH = "LAUNCH_BACKGROUND"
WORK = "BACKGROUND_WORK"
RESULT = "BACKGROUND_RESULT_1498"
CALL_ID = "launch-1"

TOOLS = pytest.mark.parametrize(
    ("tool", "args"),
    [
        pytest.param("subagent", {"instructions": WORK, "description": "bg"}, id="subagent"),
        pytest.param("fork_self", {"task": WORK}, id="fork_self"),
    ],
)
CONFIRMATION = {"subagent": "Subagent task ", "fork_self": "Fork task "}


def launch(tool: str, args: dict) -> dict:
    """A model reply that calls ``tool`` under ``CALL_ID``."""
    return _make_tool_call_response([_make_tool_call(CALL_ID, tool, args)])


def result_call(call) -> bool:
    """A model call whose last message is the background result's system row."""
    return call.role == "system" and RESULT in call.text


async def replies(stack, n: int) -> None:
    """Wait until the Agent has sent ``n`` replies."""
    await until(
        lambda: len(sent_texts(stack.plugin.pm, OutboundMessage)) >= n,
        f"{n} replies sent",
    )


@TOOLS
async def test_result_reaches_the_next_model_call_after_the_reply(
    make_stack, tool, args
) -> None:
    """The background task finishes after the exchange's reply: the model
    call its arrival starts ends on a system row carrying the result."""
    stack = await make_stack(None)
    script(stack, {LAUNCH: launch(tool, args), WORK: _make_text_response(RESULT)},
           parked={WORK})

    await send(stack, stack.a, LAUNCH)
    background = await stack.session.started(lambda c: c.text == WORK, "background call")
    await replies(stack, 1)
    background.release.set()

    await stack.session.started(result_call, "system row carrying the result")


@TOOLS
async def test_result_reaches_the_next_model_call_after_a_later_user_message(
    make_stack, tool, args
) -> None:
    """The background task finishes after a later user message has been
    answered: the model call its arrival starts ends on the result."""
    stack = await make_stack(None)
    script(stack, {LAUNCH: launch(tool, args), WORK: _make_text_response(RESULT)},
           parked={WORK})

    await send(stack, stack.a, LAUNCH)
    background = await stack.session.started(lambda c: c.text == WORK, "background call")
    await replies(stack, 1)
    await send(stack, stack.a, "LATER")
    await replies(stack, 2)
    background.release.set()

    await stack.session.started(result_call, "system row carrying the result")


@TOOLS
async def test_result_reaches_the_next_model_call_while_the_exchange_runs(
    make_stack, tool, args
) -> None:
    """The background task finishes while another tool of the same turn is
    still running: a model call ending on the result starts before that
    tool returns."""
    stack = await make_stack(None)
    both = _make_tool_call_response([
        _make_tool_call(CALL_ID, tool, args),
        _make_tool_call("block-1", "block", {"label": "t"}),
    ])
    script(stack, {LAUNCH: both, WORK: _make_text_response(RESULT)})

    await send(stack, stack.a, LAUNCH)
    await asyncio.wait_for(stack.gates.entered["t"].wait(), timeout=5.0)

    await stack.session.started(result_call, "system row carrying the result")
    assert "t" not in stack.gates.finished


@TOOLS
async def test_launching_call_has_one_result_row(make_stack, tool, args) -> None:
    """Once the background task's result is in the window, the launching
    call has exactly one tool row, and it is the tool's confirmation."""
    stack = await make_stack(None)
    script(stack, {LAUNCH: launch(tool, args), WORK: _make_text_response(RESULT)},
           parked={WORK})

    await send(stack, stack.a, LAUNCH)
    background = await stack.session.started(lambda c: c.text == WORK, "background call")
    await replies(stack, 1)
    background.release.set()
    await until(
        lambda: any(RESULT in str(m.get("content")) for m in stack.a.conversation.messages),
        "the result in the window",
    )

    rows = [
        m for m in stack.a.conversation.messages
        if m.get("role") == "tool" and m.get("tool_call_id") == CALL_ID
    ]
    assert len(rows) == 1, rows
    assert CONFIRMATION[tool] in rows[0]["content"] and "enqueued" in rows[0]["content"]
