"""Another plugin's raising on_notify never costs a tool call its result (#173).

The loop queues a tool call's result on the channel itself. A plugin whose
``on_notify`` raises must not leave the call pending, nor give it a second
result.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from corvidae.hooks import CorvidaePlugin, hookimpl
from corvidae.trace import mint_trace_id

from helpers import build_plugin_and_channel, drain
from llm_response_fixtures import _make_text_response


def _tool_call_response(call_id: str = "call-001") -> dict:
    """An LLM response asking for one my_tool call."""
    return {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": call_id,
                    "function": {"name": "my_tool", "arguments": '{"x": "val"}'},
                }],
            }
        }]
    }


class RaisingNotify(CorvidaePlugin):
    """A third-party plugin whose on_notify always raises."""

    @hookimpl
    async def on_notify(self, channel, source, text, tool_call_id, annotations):
        raise RuntimeError("third-party notify explosion")


async def _run_tool_cycle(plugin, channel) -> MagicMock:
    """Drive one user message through a tool call; return the mock LLM client
    once the model has been called with the tool's result."""

    async def my_tool(x: str) -> str:
        """A simple test tool."""
        return f"result:{x}"

    replies = [_tool_call_response(), _make_text_response("tool done")]
    got_result = asyncio.Event()

    async def chat(messages, **kwargs):
        if messages[-1].get("role") == "tool":
            got_result.set()
        return replies.pop(0)

    plugin._tools = {"my_tool": my_tool}
    client = MagicMock()
    client.chat = AsyncMock(side_effect=chat)
    plugin._client = client
    plugin._mark_started()

    await plugin.on_message(
        channel=channel, sender="user", text="use tool", trace_id=mint_trace_id()
    )
    try:
        await asyncio.wait_for(got_result.wait(), 5)
    except TimeoutError:
        pytest.fail("the model was never called with the tool result")
    await drain(plugin, channel)
    return client


def _tool_messages(client: MagicMock, call_id: str = "call-001") -> list[dict]:
    """The role=tool messages for call_id in the second (post-tool) LLM call."""
    assert client.chat.await_count == 2, (
        f"expected a second LLM call after the tool result; got {client.chat.await_count}"
    )
    call = client.chat.await_args_list[1]
    messages = call.kwargs.get("messages") or call.args[0]
    return [
        m for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id") == call_id
    ]


async def _teardown(plugin, db) -> None:
    """Stop the loop and the task worker, and close the DB."""
    await plugin.on_stop()
    task_plugin = plugin.pm.get_plugin("task")
    if task_plugin:
        await task_plugin.on_stop()
    await db.close()


class TestRaisingNotify:
    async def test_third_party_raise_yields_exactly_one_real_result(self):
        # Another plugin's on_notify raises: the call gets its real result,
        # once, and the exchange continues.
        plugin, channel, db = await build_plugin_and_channel()
        try:
            plugin.pm.register(RaisingNotify(), name="raising_notify")
            client = await _run_tool_cycle(plugin, channel)

            tool_messages = _tool_messages(client)
            assert len(tool_messages) == 1, tool_messages
            assert "result:val" in tool_messages[0]["content"], tool_messages
            assert channel.pending_tool_call_ids == set()
        finally:
            await _teardown(plugin, db)
