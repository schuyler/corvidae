"""A background agent's report carries the annotations of the turn that launched it.

The real path: a real ``Agent``, ``TaskPlugin``, ``LLMPlugin``, the real
``subagent`` and ``fork_self`` tools and the real ``held`` store, with only the
HTTP session faked (``tests/test_lease_integration.py``). A recording plugin
keeps every call of the hooks that take a turn's annotations.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable
from dataclasses import dataclass

import pytest
from fake_clock import install_kernel_clock
from helpers import add_kernel_held
from llm_response_fixtures import (
    _make_text_response,
    _make_tool_call,
    _make_tool_call_response,
)
from test_lease_integration import IStack, make_stack  # noqa: F401 (fixture)

from corvidae.hooks import hookimpl
from corvidae.trace import mint_trace_id

WORK = "BACKGROUND_WORK"
RESULT = "BACKGROUND_RESULT"
LAUNCH = "LAUNCH_BACKGROUND"
TURN_HOOKS = {
    "on_message_persisted", "before_agent_turn", "should_send_response",
    "on_agent_response", "before_held_compose",
}

TOOLS = pytest.mark.parametrize(
    ("tool", "args"),
    [
        pytest.param("subagent", {"instructions": WORK, "description": "bg"}, id="subagent"),
        pytest.param("fork_self", {"task": WORK}, id="fork_self"),
    ],
)


@dataclass
class Record:
    hook: str
    trace_id: str | None
    annotations: dict
    text: str = ""
    source: str = ""


class Recorder:
    """Keeps, in call order, each hook's name, trace id and a copy of its annotations."""

    def __init__(self) -> None:
        self.records: list[Record] = []

    @hookimpl
    async def on_notify(self, channel, source, text, tool_call_id, annotations):
        self.records.append(Record("on_notify", None, dict(annotations or {}), text, source))

    @hookimpl
    async def on_message_persisted(self, channel, trace_id, rowid, text, annotations):
        self.records.append(Record("on_message_persisted", trace_id, dict(annotations), text))

    @hookimpl
    async def before_agent_turn(self, channel, trace_id, annotations):
        self.records.append(Record("before_agent_turn", trace_id, dict(annotations)))

    @hookimpl
    async def should_send_response(self, channel, text, emission, trace_id, annotations):
        self.records.append(Record("should_send_response", trace_id, dict(annotations), text))

    @hookimpl
    async def on_agent_response(
        self, channel, request_text, response_text, trace_id, annotations, logprobs
    ):
        self.records.append(Record("on_agent_response", trace_id, dict(annotations)))

    @hookimpl
    async def before_held_compose(self, channel, trace_id, annotations):
        self.records.append(Record("before_held_compose", trace_id, dict(annotations)))

    def report_notify(self) -> Record:
        """The ``task`` plugin's notification carrying the report."""
        hits = [r for r in self.records if r.hook == "on_notify" and r.source == "task"]
        assert len(hits) == 1, f"task notifications: {hits}"
        return hits[0]

    def report_trace(self) -> str | None:
        """The trace of the row that holds the report."""
        hits = [r for r in self.records
                if r.hook == "on_message_persisted" and RESULT in r.text]
        assert len(hits) == 1, (
            f"on_message_persisted records holding the report: {hits}; "
            f"all records: {self.records}"
        )
        return hits[0].trace_id

    def under(self, trace_id: str | None) -> list[Record]:
        return [r for r in self.records if r.hook in TURN_HOOKS and r.trace_id == trace_id]


async def bounded(aw: Awaitable[object], what: str) -> None:
    try:
        async with asyncio.timeout(5.0):
            await aw
    except TimeoutError:
        raise AssertionError(f"timed out after 5 s waiting for {what}") from None


async def calls_queued(stack: IStack) -> None:
    """Every dispatched tool call has queued its result."""
    if stack.plugin._calls:
        await bounded(asyncio.wait(list(stack.plugin._calls)), "dispatched tool calls")


async def tasks_done(stack: IStack) -> None:
    """``on_complete`` has returned for every task, so each report is on its channel's queue."""
    queue = stack.plugin.pm.get_plugin("task").task_queue.queue
    await bounded(queue.join(), "the task queue to finish")


async def drained(stack: IStack) -> None:
    await bounded(stack.plugin.queues[stack.a.id].drain(), f"{stack.a.id}'s queue to drain")


@pytest.fixture
async def held_stack(make_stack):
    """The stack with a kernel clock, the real ``held`` store and a recorder."""
    stack = await make_stack(None)
    pm = stack.plugin.pm
    clock = install_kernel_clock(pm)
    held = await add_kernel_held(pm)
    recorder = Recorder()
    pm.register(recorder, name="recorder")
    yield stack, held, recorder
    await clock.close()


def launch(tool: str, args: dict, call_id: str = "launch-1") -> dict:
    return _make_tool_call_response([_make_tool_call(call_id, tool, args)])


def result_call(call) -> bool:
    """A model call whose last message is the report's system row."""
    return call.role == "system" and RESULT in call.text


def task_id_in(text: str) -> str:
    match = re.match(r"\[Task (\w+)\] ", text)
    assert match, f"report text without a task id: {text!r}"
    return match.group(1)


@TOOLS
async def test_report_of_a_wake_launched_agent_carries_the_wake_annotations(
    held_stack, tool, args
) -> None:
    """A critique wake's turn launches a background agent: the report's
    notification, and every hook of the report's turn, carry the wake's
    annotations and the report's task id, and nothing else."""
    stack, held, recorder = held_stack

    def respond(call):
        if call.role == "system" and "FINDING" in call.text:
            return launch(tool, args)
        if call.role == "user" and call.text == WORK:
            return _make_text_response(RESULT)
        return _make_text_response("ok")

    stack.session.respond = respond
    stack.session.park = lambda call: False

    await held.hold_and_wake(stack.a, "critique", "critique", ["FINDING"], stub_text="WAKE")
    await stack.session.started(result_call, "a call ending on the report")
    await drained(stack)

    wake = next(r for r in recorder.records if r.hook == "on_notify" and r.source == "critique")
    report = recorder.report_notify()
    expected = {
        "origin": "critique",
        "held_stub": wake.annotations["held_stub"],
        "task_id": task_id_in(report.text),
    }
    assert report.annotations == expected
    on_turn = recorder.under(recorder.report_trace())
    assert {r.hook for r in on_turn} == TURN_HOOKS
    assert [r for r in on_turn if r.annotations != expected] == []


@TOOLS
async def test_report_of_an_unannotated_turn_carries_only_its_task_id(
    held_stack, tool, args
) -> None:
    """A person's turn, which has no annotations, launches a background agent:
    every hook of the report's turn sees only the report's task id."""
    stack, _held, recorder = held_stack

    def respond(call):
        if call.role == "user" and call.text == LAUNCH:
            return launch(tool, args)
        if call.role == "user" and call.text == WORK:
            return _make_text_response(RESULT)
        return _make_text_response("ok")

    stack.session.respond = respond
    stack.session.park = lambda call: False

    await stack.plugin.on_message(
        channel=stack.a, sender="alice", text=LAUNCH, trace_id=mint_trace_id()
    )
    await stack.session.started(result_call, "a call ending on the report")
    await drained(stack)

    expected = {"task_id": task_id_in(recorder.report_notify().text)}
    on_turn = recorder.under(recorder.report_trace())
    assert on_turn, f"no turn hook under the report's trace: {recorder.records}"
    assert [r for r in on_turn if r.annotations != expected] == []


async def test_report_launched_on_a_later_hop_starts_its_own_trace(held_stack) -> None:
    """A subagent launched on the second hop of a person's exchange, whose
    annotations hold the loop's trace id: the report's row is persisted once
    under a new trace, every hook of its turn carries that trace, and the
    turn counter starts again."""
    stack, _held, recorder = held_stack

    def respond(call):
        if call.role == "user" and call.text == LAUNCH:
            return launch("echo", {"text": "x"}, "echo-1")
        if call.role == "tool" and "echoed" in call.text:
            return launch("subagent", {"instructions": WORK, "description": "bg"})
        if call.role == "user" and call.text == WORK:
            return _make_text_response(RESULT)
        return _make_text_response("ok")

    stack.session.respond = respond
    stack.session.park = lambda call: call.text == WORK
    minted = mint_trace_id()

    await stack.plugin.on_message(channel=stack.a, sender="alice", text=LAUNCH, trace_id=minted)
    background = await stack.session.started(lambda c: c.text == WORK, "the background call")
    await calls_queued(stack)
    await drained(stack)
    before_report = len(recorder.records)
    background.release.set()
    await tasks_done(stack)
    await drained(stack)

    persisted = [r for r in recorder.records
                 if r.hook == "on_message_persisted" and RESULT in r.text]
    assert len(persisted) == 1, f"report rows persisted: {persisted}"
    report_trace = persisted[0].trace_id
    assert report_trace != minted
    on_turn = [r for r in recorder.records[before_report:] if r.hook in TURN_HOOKS]
    assert [r for r in on_turn if r.trace_id != report_trace] == []
    assert stack.a.turn_counter == 1


async def test_report_does_not_take_a_pending_wake_entries(held_stack) -> None:
    """A wake's turn launches a subagent whose report is queued, behind a busy
    turn, ahead of a second wake for the same origin: the report's turn does
    not take the second wake's entry, which reaches the window after the
    second wake's notification."""
    stack, held, _recorder = held_stack

    def respond(call):
        if call.role == "system" and "FINDING_ONE" in call.text:
            return launch("subagent", {"instructions": WORK, "description": "bg"})
        if call.role == "user" and call.text == WORK:
            return _make_text_response(RESULT)
        return _make_text_response("ok")

    stack.session.respond = respond
    stack.session.park = lambda call: call.text in (WORK, "BUSY")

    await held.hold_and_wake(stack.a, "critique", "critique", ["FINDING_ONE"], stub_text="WAKE_ONE")
    background = await stack.session.started(lambda c: c.text == WORK, "the background call")
    await calls_queued(stack)
    await drained(stack)
    await stack.plugin.on_message(
        channel=stack.a, sender="alice", text="BUSY", trace_id=mint_trace_id()
    )
    busy = await stack.session.started(lambda c: c.text == "BUSY", "the busy turn's call")
    background.release.set()
    await tasks_done(stack)
    await held.hold_and_wake(stack.a, "critique", "critique", ["FINDING_TWO"], stub_text="WAKE_TWO")
    busy.release.set()
    await drained(stack)

    contents = [str(m.get("content")) for m in stack.a.conversation.messages]

    def index(token: str) -> int:
        hits = [i for i, c in enumerate(contents) if token in c]
        assert hits, f"no row holding {token}: {contents}"
        return hits[0]

    index(RESULT)
    assert index("FINDING_TWO") > index("WAKE_TWO"), contents
