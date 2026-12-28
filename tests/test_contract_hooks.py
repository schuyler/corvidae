"""The contract hooks on_send, on_register_tools, on_message_logged and
on_turn_ended, driven through a real plugin manager."""

from __future__ import annotations

import json
import logging
import sqlite3
from unittest.mock import AsyncMock, MagicMock

import pytest

from corvidae.context import MessageType
from corvidae.hooks import create_plugin_manager, hookimpl
from corvidae.jsonl_log import JsonlLogPlugin
from corvidae.outbound import OutboundMessage
from corvidae.tool_collection import ToolCollectionPlugin
from corvidae.trace import mint_trace_id

from helpers import build_plugin_and_channel, drain, drain_task_queue
from llm_response_fixtures import (
    _make_text_response,
    _make_tool_call,
    _make_tool_call_response,
)


@pytest.fixture
async def env():
    plugin, channel, db = await build_plugin_and_channel(mock_send=False)
    yield plugin, channel, db
    await plugin.on_stop()
    await plugin.pm.get_plugin("task").on_stop()
    await db.close()


async def _start(plugin, *replies) -> None:
    """Start the Agent on a model that answers with ``replies`` in order."""
    await plugin.on_init(pm=plugin.pm, config={})
    plugin._client = MagicMock()
    plugin._client.chat = AsyncMock(side_effect=list(replies))
    plugin._mark_started()


async def _say(plugin, channel, text: str) -> str:
    """Deliver one user message, run the channel until idle, return its trace id."""
    trace_id = mint_trace_id()
    await plugin.on_message(channel=channel, sender="user", text=text, trace_id=trace_id)
    await drain(plugin, channel)
    await drain_task_queue(plugin)
    await drain(plugin, channel)
    return trace_id


async def _log_rows(db) -> list[tuple[int, dict, str]]:
    async with db.execute(
        "SELECT id, message, message_type FROM message_log ORDER BY id"
    ) as cursor:
        return [(r[0], json.loads(r[1]), r[2]) for r in await cursor.fetchall()]


class _Logged:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    @hookimpl
    async def on_message_logged(self, channel, message, message_type, message_id):
        self.calls.append((channel.id, message, message_type, message_id))


class _TurnEnds:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    @hookimpl
    async def on_turn_ended(self, channel, trace_id, outcome):
        self.calls.append((channel.id, trace_id, outcome))


async def _locked(*args, **kwargs):
    raise sqlite3.OperationalError("database is locked")


async def test_a_failing_on_send_is_logged_and_the_others_still_receive(env, caplog):
    plugin, channel, _db = env
    received: list = []

    class _Receiver:
        @hookimpl
        async def on_send(self, channel, event):
            received.append((channel.id, event))

    class _Broken:
        @hookimpl
        async def on_send(self, channel, event):
            raise ValueError("boom")

    plugin.pm.register(_Receiver(), name="receiver")
    plugin.pm.register(_Broken(), name="broken_sender")
    await _start(plugin, _make_text_response("hi"))

    with caplog.at_level(logging.WARNING):
        trace_id = await _say(plugin, channel, "hello")

    [(channel_id, event)] = received
    assert channel_id == channel.id
    assert isinstance(event, OutboundMessage)
    assert (event.text, event.trace_id) == ("hi", trace_id)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("on_send" in w and "broken_sender" in w for w in warnings), warnings


async def test_on_register_tools_collects_past_a_failing_implementation(caplog):
    async def probe() -> str:
        """Probe."""
        return "ok"

    class _Provider:
        @hookimpl
        async def on_register_tools(self, tool_registry):
            tool_registry.append(probe)

    class _Broken:
        @hookimpl
        async def on_register_tools(self, tool_registry):
            raise ValueError("boom")

    pm = create_plugin_manager()
    tools = ToolCollectionPlugin(pm)
    pm.register(tools, name="tools")
    pm.register(_Provider(), name="provider")
    pm.register(_Broken(), name="broken_provider")

    with caplog.at_level(logging.WARNING):
        await tools.rebuild_registry()

    assert "probe" in tools.get_registry().as_dict()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "on_register_tools" in w and "broken_provider" in w for w in warnings
    ), warnings


async def test_each_logged_message_is_reported_with_its_log_id(env):
    plugin, channel, db = env
    logged = _Logged()
    plugin.pm.register(logged)
    await _start(plugin, _make_text_response("hi"))

    await _say(plugin, channel, "hello")

    rows = await _log_rows(db)
    assert [message["role"] for _id, message, _type in rows] == ["user", "assistant"]
    assert logged.calls == [
        (channel.id, message, MessageType.MESSAGE, row_id)
        for row_id, message, _type in rows
    ]
    assert [m.get("_db_id") for m in channel.conversation.messages] == [
        row_id for row_id, _message, _type in rows
    ]


async def test_a_failed_write_reports_no_logged_message(env, monkeypatch, caplog):
    plugin, channel, _db = env
    logged = _Logged()
    plugin.pm.register(logged)
    persistence = plugin.pm.get_plugin("persistence")
    monkeypatch.setattr(persistence.writer, "write", _locked)

    with caplog.at_level(logging.WARNING, logger="corvidae.persistence"):
        result = await persistence.log_message(
            channel, {"role": "user", "content": "hi"}, MessageType.MESSAGE
        )

    assert result is None
    assert logged.calls == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(channel.id in r.getMessage() and r.exc_info for r in warnings)


async def test_a_compaction_summary_is_reported_with_its_log_id(env):
    plugin, channel, db = env
    logged = _Logged()
    plugin.pm.register(logged)
    summary = {"role": "assistant", "content": "[Summary]"}

    await plugin.pm.ahook.on_compaction(
        channel=channel, summary_msg=summary, retain_count=0, compacted_ids=[]
    )

    [(row_id, _message, _type)] = await _log_rows(db)
    assert logged.calls == [(channel.id, summary, MessageType.SUMMARY, row_id)]


async def test_the_jsonl_mirror_records_what_the_log_wrote(env, tmp_path, monkeypatch):
    plugin, channel, _db = env
    mirror = JsonlLogPlugin(plugin.pm)
    plugin.pm.register(mirror, name="jsonl_log")
    config = {"daemon": {"jsonl_log_dir": "logs"}, "_base_dir": tmp_path}
    await mirror.on_init(pm=plugin.pm, config=config)
    await mirror.on_start(config=config)
    persistence = plugin.pm.get_plugin("persistence")

    await persistence.log_message(
        channel, {"role": "user", "content": "kept"}, MessageType.MESSAGE
    )
    with monkeypatch.context() as broken:
        broken.setattr(persistence.writer, "write", _locked)
        await persistence.log_message(
            channel, {"role": "user", "content": "lost"}, MessageType.MESSAGE
        )
    await plugin.pm.ahook.on_compaction(
        channel=channel,
        summary_msg={"role": "assistant", "content": "[Summary]"},
        retain_count=0,
        compacted_ids=[],
    )
    await mirror.on_stop()

    [transcript] = (tmp_path / "logs").glob("*.jsonl")
    records = [json.loads(line) for line in transcript.read_text().splitlines()]
    assert [(r["type"], r["message"]["content"]) for r in records] == [
        ("message", "kept"),
        ("summary", "[Summary]"),
    ]


async def test_a_tool_cycle_ends_with_continues_then_replied(env):
    plugin, channel, _db = env
    ends = _TurnEnds()
    plugin.pm.register(ends)

    async def probe() -> str:
        """Probe."""
        return "ok"

    plugin._tools = {"probe": probe}
    await _start(
        plugin,
        _make_tool_call_response([_make_tool_call("call-1", "probe", {})]),
        _make_text_response("done"),
    )

    trace_id = await _say(plugin, channel, "go")

    assert ends.calls == [
        (channel.id, trace_id, "continues"),
        (channel.id, trace_id, "replied"),
    ]


async def test_a_turn_with_no_result_ends_with_nothing(env):
    plugin, channel, _db = env
    ends = _TurnEnds()
    plugin.pm.register(ends)
    await _start(plugin, RuntimeError("model call failed"))

    trace_id = await _say(plugin, channel, "hello")

    assert ends.calls == [(channel.id, trace_id, "nothing")]


async def test_a_turn_completes_without_persistence(env):
    plugin, channel, _db = env
    plugin.pm.unregister(name="persistence")
    logged = _Logged()
    ends = _TurnEnds()
    plugin.pm.register(logged)
    plugin.pm.register(ends)
    await _start(plugin, _make_text_response("hi"))

    trace_id = await _say(plugin, channel, "hello")

    assert ends.calls == [(channel.id, trace_id, "replied")]
    assert logged.calls == []
    assert [m["role"] for m in channel.conversation.messages] == ["user", "assistant"]
    assert not any("_db_id" in m for m in channel.conversation.messages)
