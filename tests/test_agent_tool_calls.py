"""The loop runs the model's tool calls itself, under its own bound.

Each test drives a real ``Agent`` with a scripted model and waits on events
its fake tool or fake model sets, never on the task queue.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from corvidae.attribution import get_attribution
from corvidae.context import TOOL_RESULT_ABANDONED
from corvidae.hooks import hookimpl
from corvidae.trace import mint_trace_id

from helpers import build_plugin_and_channel, drain
from llm_response_fixtures import (
    _make_text_response,
    _make_tool_call,
    _make_tool_call_response,
)

#: Bound on every event wait: long enough for any real run, inside the 15 s
#: pytest timeout so a missing event fails by assertion.
WAIT = 5.0


async def _wait(event: asyncio.Event, what: str) -> None:
    """Wait for ``event``; fail naming ``what`` if it is not set in time."""
    try:
        await asyncio.wait_for(event.wait(), WAIT)
    except TimeoutError:
        pytest.fail(f"{what} was not observed within {WAIT}s")


class ScriptedModel:
    """Answers each chat with the next reply in ``replies``.

    ``got_tool_result`` is set when the last message a chat is given is a tool
    row: the result was queued and its turn reached the model.
    """

    def __init__(self, *replies: dict) -> None:
        self.replies = list(replies)
        self.prompts: list[list[dict]] = []
        self.got_tool_result = asyncio.Event()

    async def chat(self, messages, **kwargs):
        self.prompts.append(list(messages))
        if messages and messages[-1].get("role") == "tool":
            self.got_tool_result.set()
        return self.replies.pop(0)


def _install(plugin, model: ScriptedModel) -> None:
    client = MagicMock()
    client.chat = AsyncMock(side_effect=model.chat)
    plugin._client = client
    plugin._mark_started()


def _tool_rows(channel, call_id: str) -> list[dict]:
    return [
        m for m in channel.conversation.messages
        if m.get("role") == "tool" and m.get("tool_call_id") == call_id
    ]


@pytest.fixture
async def agent_env():
    plugin, channel, db = await build_plugin_and_channel()
    yield plugin, channel, db
    await plugin.on_stop()
    task_plugin = plugin.pm.get_plugin("task")
    if task_plugin:
        await task_plugin.on_stop()
    await db.close()


async def test_call_whose_run_raises_gets_one_error_result(agent_env):
    """A call whose arguments are an object, not a JSON string, makes the run
    raise: the call still gets exactly one result, the loop's error text, and
    the model is called again."""
    plugin, channel, _db = agent_env

    async def my_tool(x: str) -> str:
        return x

    plugin._tools = {"my_tool": my_tool}
    call = {"id": "call-obj", "function": {"name": "my_tool", "arguments": {"x": "v"}}}
    model = ScriptedModel(_make_tool_call_response([call]), _make_text_response("done"))
    _install(plugin, model)

    await plugin.on_message(channel=channel, sender="user", text="go", trace_id=mint_trace_id())
    await _wait(model.got_tool_result, "a model call with the tool result")
    await drain(plugin, channel)

    rows = _tool_rows(channel, "call-obj")
    assert len(rows) == 1, rows
    assert rows[0]["content"] == (
        "Error: tool 'my_tool' did not return a result; it may have run, "
        "so check its effects before retrying"
    )


async def test_calls_over_the_bound_wait_for_a_free_slot(agent_env):
    """With the bound at 2 and three calls asked for, two run together and
    the third starts only once one of them has finished."""
    plugin, channel, _db = agent_env
    await plugin.on_init(plugin.pm, {"daemon": {"max_concurrent_tool_calls": 2}})

    names = ("a", "b", "c")
    started = {n: asyncio.Event() for n in names}
    release = {n: asyncio.Event() for n in names}
    order: list[str] = []

    async def step(name: str) -> str:
        order.append(f"start {name}")
        started[name].set()
        await release[name].wait()
        order.append(f"end {name}")
        return f"done {name}"

    plugin._tools = {"step": step}
    model = ScriptedModel(
        _make_tool_call_response(
            [_make_tool_call(f"call-{n}", "step", {"name": n}) for n in names]
        ),
        _make_text_response("all done"),
    )
    _install(plugin, model)

    try:
        await plugin.on_message(channel=channel, sender="user", text="go", trace_id=mint_trace_id())
        await _wait(started["a"], "call a starting")
        await _wait(started["b"], "call b starting")
        assert not started["c"].is_set(), (
            f"call c started while a and b held both slots: {order}"
        )
        release["a"].set()
        await _wait(started["c"], "call c starting after a finished")
        assert order.index("end a") < order.index("start c"), order
    finally:
        for event in release.values():
            event.set()
    await _wait(model.got_tool_result, "a model call with the tool results")
    await drain(plugin, channel)


async def test_tool_calls_leave_no_record_in_the_task_queue(tmp_path):
    """A tool call the model asked for is not a background task: after the
    exchange the task queue's buffer, status and results file hold nothing."""
    plugin, channel, db = await build_plugin_and_channel()
    task_plugin = plugin.pm.get_plugin("task")
    results = tmp_path / "results.jsonl"
    try:
        await task_plugin.on_stop()
        await task_plugin.on_init(
            pm=plugin.pm, config={"daemon": {"task_results_path": str(results)}}
        )
        await task_plugin.on_start(config={})

        async def my_tool(x: str) -> str:
            return f"result:{x}"

        plugin._tools = {"my_tool": my_tool}
        model = ScriptedModel(
            _make_tool_call_response([_make_tool_call("call-1", "my_tool", {"x": "v"})]),
            _make_text_response("done"),
        )
        _install(plugin, model)

        await plugin.on_message(channel=channel, sender="user", text="go", trace_id=mint_trace_id())
        await _wait(model.got_tool_result, "a model call with the tool result")
        await drain(plugin, channel)

        queue = task_plugin.task_queue
        assert list(queue.completed) == []
        assert queue.status() == "No tasks."
        assert not results.exists() or results.read_text() == ""
    finally:
        await plugin.on_stop()
        await task_plugin.on_stop()
        await db.close()


class _TurnRecorder:
    """Records the trace id and annotations each turn starts with."""

    def __init__(self) -> None:
        self.turns: list[tuple[str | None, dict]] = []

    @hookimpl
    async def before_agent_turn(self, channel, trace_id, annotations):
        self.turns.append((trace_id, dict(annotations)))


async def test_tool_body_sees_the_asking_turns_attribution(agent_env):
    """A tool body sees the channel, trace and annotations of the turn whose
    reply asked for it."""
    plugin, channel, _db = agent_env
    turns = _TurnRecorder()
    plugin.pm.register(turns, name="turn_recorder")
    ran = asyncio.Event()
    seen: dict = {}

    async def probe() -> str:
        seen.update(get_attribution())
        ran.set()
        return "ok"

    plugin._tools = {"probe": probe}
    model = ScriptedModel(
        _make_tool_call_response([_make_tool_call("call-p", "probe", {})]),
        _make_text_response("done"),
    )
    _install(plugin, model)

    await plugin.on_notify(
        channel=channel, source="test", text="look", tool_call_id=None,
        annotations={"origin": "x"},
    )
    await _wait(ran, "the tool running")
    await _wait(model.got_tool_result, "a model call with the tool result")
    await drain(plugin, channel)

    asking_trace, asking_annotations = turns.turns[0]
    assert seen.get("channel_id") == channel.id, seen
    assert seen.get("trace_id") == asking_trace, seen
    assert seen.get("annotations") == asking_annotations, seen
    assert asking_annotations.get("origin") == "x", asking_annotations


async def test_shutdown_ends_running_calls_and_restart_reads_them_abandoned(tmp_path):
    """The loop's on_stop cancels a call still running and returns once it has
    ended; no result is logged for it, and after a restart the model sees the
    call as one that did not complete."""
    db_path = str(tmp_path / "sessions.db")
    plugin, channel, db = await build_plugin_and_channel(db_path=db_path)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def forever() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "unreachable"

    plugin._tools = {"forever": forever}
    _install(plugin, ScriptedModel(
        _make_tool_call_response([_make_tool_call("call-f", "forever", {})]),
    ))
    try:
        await plugin.on_message(channel=channel, sender="user", text="go", trace_id=mint_trace_id())
        await _wait(started, "the tool starting")
        await plugin.on_stop()
        assert cancelled.is_set(), "on_stop returned with the tool call still running"
        assert plugin.waiting_work() == {}
        async with db.execute(
            "SELECT message FROM message_log WHERE channel_id = ?", (channel.id,)
        ) as cursor:
            rows = [json.loads(r[0]) for r in await cursor.fetchall()]
        assert not [r for r in rows if r.get("tool_call_id") == "call-f"], rows
    finally:
        task_plugin = plugin.pm.get_plugin("task")
        if task_plugin:
            await task_plugin.on_stop()
        await db.close()

    plugin2, channel2, db2 = await build_plugin_and_channel(db_path=db_path)
    model2 = ScriptedModel(_make_text_response("back"))
    _install(plugin2, model2)
    try:
        await plugin2.on_message(
            channel=channel2, sender="user", text="still there?", trace_id=mint_trace_id()
        )
        await drain(plugin2, channel2)
        assert model2.prompts, "the restarted agent never called the model"
        tool_rows = [
            m for m in model2.prompts[0]
            if m.get("role") == "tool" and m.get("tool_call_id") == "call-f"
        ]
        assert [m["content"] for m in tool_rows] == [TOOL_RESULT_ABANDONED], tool_rows
    finally:
        await plugin2.on_stop()
        task_plugin2 = plugin2.pm.get_plugin("task")
        if task_plugin2:
            await task_plugin2.on_stop()
        await db2.close()
