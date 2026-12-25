"""Tests for Phase 3 Agent behavior: single-turn dispatch via run_agent_turn.

These tests specify behavior that doesn't exist yet (Red TDD). They fail because:
- Agent still calls run_agent_loop instead of run_agent_turn
- Agent doesn't dispatch tool calls as Tasks
- Channel doesn't have turn_counter
- ChannelConfig doesn't have max_turns
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import pytest

from corvidae.trace import mint_trace_id
from corvidae.turn import AgentTurnResult, run_agent_turn  # noqa: F401 (used in comments/type checking)
from corvidae.channel import ChannelConfig
from corvidae.persistence import init_db
from corvidae.tool import ToolContext

from corvidae.outbound import OutboundMessage, OutboundToolStatus
from helpers import build_plugin_and_channel, drain, drain_task_queue, sent, sent_texts
from llm_response_fixtures import (
    _make_text_response,
    _make_tool_call_response,
    _make_tool_call,
)


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

AGENT_DEFAULTS = {
    "system_prompt": "You are a test assistant.",
    "max_context_tokens": 8000,
}


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _dispatched(plugin) -> list[tuple[object, OutboundToolStatus]]:
    """(channel, event) for every ``dispatched`` tool status sent so far."""
    return [(c, e) for c, e in sent(plugin.pm, OutboundToolStatus) if e.status == "dispatched"]


@pytest.fixture
async def plugin_and_channel(request):
    """Pytest fixture yielding (plugin, channel, db) with TaskPlugin teardown."""
    params = getattr(request, "param", {}) or {}
    plugin, channel, db = await build_plugin_and_channel(
        agent_defaults=params.get("agent_defaults"),
        channel_config=params.get("channel_config"),
    )
    yield plugin, channel, db
    task_plugin = plugin.pm.get_plugin("task")
    if task_plugin:
        await task_plugin.on_stop()
    await db.close()


# ---------------------------------------------------------------------------
# Test 1: a tool call is dispatched
# ---------------------------------------------------------------------------


class TestToolCallDispatched:
    async def test_tool_call_is_dispatched(self, plugin_and_channel):
        """User message -> LLM returns tool call -> a ``dispatched`` status
        for that call and tool is sent on the channel.
        """
        plugin, channel, db = plugin_and_channel

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            return_value=_make_tool_call_response(
                [_make_tool_call("call-001", "my_tool", {"x": "value"})]
            )
        )
        plugin._client = mock_client
        plugin._mark_started()

        # Register a simple tool so the tool call doesn't fail on execution
        async def my_tool(x: str) -> str:
            """A simple test tool."""
            return f"result:{x}"

        plugin._tools = {"my_tool": my_tool}

        await plugin.on_message(channel=channel, sender="user", text="hello", trace_id=mint_trace_id())
        await drain(plugin, channel)

        dispatched = _dispatched(plugin)
        assert [(c, e.tool_call_id, e.tool_name) for c, e in dispatched] == [
            (channel, "call-001", "my_tool"),
        ]


# ---------------------------------------------------------------------------
# Test 2: full tool call round-trip triggers continuation
# ---------------------------------------------------------------------------


class TestToolCallResultTriggersContinuation:
    async def test_tool_call_result_triggers_continuation(self, plugin_and_channel):
        """Full cycle: user -> tool call -> task executes -> notification ->
        second LLM call -> text response -> OutboundMessage sent.
        """
        plugin, channel, db = plugin_and_channel

        async def my_tool(x: str) -> str:
            """A test tool."""
            return f"tool_result:{x}"

        plugin._tools = {"my_tool": my_tool}

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            side_effect=[
                # First call: tool call
                _make_tool_call_response(
                    [_make_tool_call("call-abc", "my_tool", {"x": "data"})]
                ),
                # Second call: text response after tool result arrives
                _make_text_response("Here is the answer."),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        await plugin.on_message(channel=channel, sender="user", text="do the thing", trace_id=mint_trace_id())
        await drain(plugin, channel)

        # Wait for TaskQueue to execute the tool task
        await drain_task_queue(plugin)

        # The task completion triggers on_notify -> new QueueItem -> second LLM turn
        await drain(plugin, channel)

        # After full cycle, one OutboundMessage is sent with the final text
        messages = sent(plugin.pm, OutboundMessage)
        assert len(messages) == 1
        assert messages[0][0] is channel
        assert "answer" in messages[0][1].text.lower()


# ---------------------------------------------------------------------------
# Test 3: multiple tool calls dispatched separately
# ---------------------------------------------------------------------------


class TestMultipleToolCallsDispatched:
    async def test_multiple_tool_calls_dispatched(self, plugin_and_channel):
        """LLM returns 3 tool calls -> each is dispatched."""
        plugin, channel, db = plugin_and_channel

        async def tool_a(x: str) -> str:
            """Tool A."""
            return f"a:{x}"

        async def tool_b(x: str) -> str:
            """Tool B."""
            return f"b:{x}"

        async def tool_c(x: str) -> str:
            """Tool C."""
            return f"c:{x}"

        plugin._tools = {"tool_a": tool_a, "tool_b": tool_b, "tool_c": tool_c}

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            return_value=_make_tool_call_response(
                [
                    _make_tool_call("call-1", "tool_a", {"x": "1"}),
                    _make_tool_call("call-2", "tool_b", {"x": "2"}),
                    _make_tool_call("call-3", "tool_c", {"x": "3"}),
                ]
            )
        )
        plugin._client = mock_client
        plugin._mark_started()

        await plugin.on_message(channel=channel, sender="user", text="do three things", trace_id=mint_trace_id())
        await drain(plugin, channel)

        dispatched = {(e.tool_call_id, e.tool_name) for _c, e in _dispatched(plugin)}
        assert dispatched == {
            ("call-1", "tool_a"), ("call-2", "tool_b"), ("call-3", "tool_c"),
        }


# ---------------------------------------------------------------------------
# Test 4: user message resets turn_counter to 0
# ---------------------------------------------------------------------------


class TestMaxTurnsResetsOnUserMessage:
    async def test_max_turns_resets_on_user_message(self, plugin_and_channel):
        """User message resets channel.turn_counter to 0 before the LLM call."""
        plugin, channel, db = plugin_and_channel

        # Pre-set turn_counter to a non-zero value to confirm reset
        channel.turn_counter = 5

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value=_make_text_response("hello"))
        plugin._client = mock_client
        plugin._mark_started()

        await plugin.on_message(channel=channel, sender="user", text="reset me", trace_id=mint_trace_id())
        await drain(plugin, channel)

        # After a user message with a text response, turn_counter was reset to 0
        # then incremented to 1 (one LLM turn taken, no tool calls).
        assert channel.turn_counter == 1


# ---------------------------------------------------------------------------
# Test 4b: R4 — a user message mid-cycle charges the turn budget instead of
# resetting it (agent.py:553-555); one that starts a fresh cycle still resets.
# ---------------------------------------------------------------------------


class TestMaxTurnsNotResetWhileToolsPending:
    async def test_pending_tools_charge_budget_instead_of_resetting(self, plugin_and_channel):
        """R4: a user message landing while channel.pending_tool_call_ids is
        non-empty is another turn of the running cycle, not a new one — it
        must increment turn_counter, not reset it. A message with no pending
        tools still resets, as before."""
        plugin, channel, db = plugin_and_channel
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value=_make_text_response("ok"))
        plugin._client = mock_client
        plugin._mark_started()

        channel.pending_tool_call_ids = {"x"}
        channel.turn_counter = 3
        await plugin.on_message(channel=channel, sender="user", text="mid-cycle question", trace_id=mint_trace_id())
        await drain(plugin, channel)
        assert channel.turn_counter == 4, (
            "a mid-cycle user message must charge, not reset, the turn budget"
        )

        channel.pending_tool_call_ids = set()
        channel.turn_counter = 3
        await plugin.on_message(channel=channel, sender="user", text="fresh question", trace_id=mint_trace_id())
        await drain(plugin, channel)
        assert channel.turn_counter == 1, (
            "a message starting a fresh cycle (no pending tools) still resets"
        )


# ---------------------------------------------------------------------------
# Test 4c: the reset rule is "originates a new trace and no tool cycle
# is in flight" (#59) — not "is a USER item". A clock-driven notification
# (scheduler reminder, heartbeat) starts its own exchange and gets a fresh
# max_turns budget; a notification inheriting a trace does not.
# ---------------------------------------------------------------------------


class TestMaxTurnsResetsOnOriginatingNotification:
    async def test_originating_notification_resets_counter(self, plugin_and_channel):
        """A notification with no inherited trace id mints its own at
        dequeue (item.originating=True); with no pending tools it resets the
        counter, so a notification-only channel never exhausts max_turns."""
        plugin, channel, db = plugin_and_channel
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value=_make_text_response("ok"))
        plugin._client = mock_client
        plugin._mark_started()

        channel.turn_counter = 10
        await plugin.on_notify(
            channel=channel, source="reminder", text="due",
            tool_call_id=None, annotations={"origin": "reminder"},
        )
        await drain(plugin, channel)
        assert channel.turn_counter == 1, (
            "an originating notification with no cycle in flight must reset"
        )

    async def test_originating_notification_mid_cycle_charges_budget(self, plugin_and_channel):
        """With tools pending, an originating notification is charged to the
        running cycle, the same R4 guard user messages get."""
        plugin, channel, db = plugin_and_channel
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value=_make_text_response("ok"))
        plugin._client = mock_client
        plugin._mark_started()

        channel.pending_tool_call_ids = {"x"}
        channel.turn_counter = 3
        await plugin.on_notify(
            channel=channel, source="reminder", text="due",
            tool_call_id=None, annotations=None,
        )
        await drain(plugin, channel)
        assert channel.turn_counter == 4

    async def test_inherited_trace_notification_does_not_reset(self, plugin_and_channel):
        """A notification carrying annotations['trace_id'] belongs to an
        existing exchange (originating=False) and must not reset."""
        plugin, channel, db = plugin_and_channel
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value=_make_text_response("ok"))
        plugin._client = mock_client
        plugin._mark_started()

        channel.turn_counter = 3
        await plugin.on_notify(
            channel=channel, source="task", text="background done",
            tool_call_id=None, annotations={"trace_id": "abc-123"},
        )
        await drain(plugin, channel)
        assert channel.turn_counter == 4


# ---------------------------------------------------------------------------
# Test 5: notification-triggered turn increments counter
# ---------------------------------------------------------------------------


class TestMaxTurnsIncrementsOnNotification:
    async def test_max_turns_increments_on_notification(self, plugin_and_channel):
        """Notification-triggered turn increments turn_counter."""
        plugin, channel, db = plugin_and_channel

        async def my_tool(x: str) -> str:
            """A tool."""
            return "done"

        plugin._tools = {"my_tool": my_tool}

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            side_effect=[
                # User message -> tool call dispatched (turn_counter -> 1)
                _make_tool_call_response(
                    [_make_tool_call("call-x", "my_tool", {"x": "v"})]
                ),
                # Notification -> text response (turn_counter -> 2)
                _make_text_response("done with it"),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        await plugin.on_message(channel=channel, sender="user", text="go", trace_id=mint_trace_id())
        await drain(plugin, channel)
        assert channel.turn_counter == 1

        await drain_task_queue(plugin)
        await drain(plugin, channel)

        # After notification turn: counter should be 2
        assert channel.turn_counter == 2


# ---------------------------------------------------------------------------
# Test 6: max_turns exceeded suppresses tool calls
# ---------------------------------------------------------------------------


class TestMaxTurnsExceededSuppressesToolCalls:
    async def test_max_turns_exceeded_suppresses_tool_calls(self):
        """With max_turns=1, first tool call is dispatched; second is suppressed."""
        # ChannelConfig(max_turns=1) constructed at runtime to avoid collection
        # errors before the field exists.
        plugin, channel, db = await build_plugin_and_channel(
            channel_config=ChannelConfig(max_turns=1),
        )

        async def my_tool(x: str) -> str:
            """A tool."""
            return "tool result"

        plugin._tools = {"my_tool": my_tool}

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            side_effect=[
                # User message -> tool call (turn 0 -> dispatched, counter -> 1)
                _make_tool_call_response(
                    [_make_tool_call("call-first", "my_tool", {"x": "a"})]
                ),
                # Notification -> LLM returns another tool call, but max_turns=1
                # so this should NOT be dispatched; fallback text sent instead.
                _make_tool_call_response(
                    [_make_tool_call("call-second", "my_tool", {"x": "b"})]
                ),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        try:
            # First turn: user message -> first tool call dispatched
            await plugin.on_message(channel=channel, sender="user", text="go", trace_id=mint_trace_id())
            await drain(plugin, channel)
            assert len(_dispatched(plugin)) == 1

            # The call runs and its result starts the next turn
            await drain_task_queue(plugin)
            await drain(plugin, channel)

            # Second LLM turn hit max_turns -> no second call, but an OutboundMessage sent
            assert len(_dispatched(plugin)) == 1  # still only 1
            assert sent(plugin.pm, OutboundMessage)
        finally:
            task_plugin = plugin.pm.get_plugin("task")
            if task_plugin:
                await task_plugin.on_stop()
            await db.close()


# ---------------------------------------------------------------------------
# Test 7: max_turns exceeded sends fallback text
# ---------------------------------------------------------------------------


class TestMaxTurnsExceededSendsFallbackText:
    async def test_max_turns_exceeded_sends_fallback_text(self):
        """When max_turns hit and LLM produced only tool calls, fallback text sent."""
        # ChannelConfig(max_turns=1) constructed at runtime to avoid collection
        # errors before the field exists.
        plugin, channel, db = await build_plugin_and_channel(
            channel_config=ChannelConfig(max_turns=1),
        )

        async def my_tool(x: str) -> str:
            """A tool."""
            return "tool result"

        plugin._tools = {"my_tool": my_tool}

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            side_effect=[
                # User message -> tool call (dispatched, counter -> 1)
                _make_tool_call_response(
                    [_make_tool_call("call-a", "my_tool", {"x": "a"})]
                ),
                # Notification -> tool call with empty text (max_turns hit -> fallback)
                _make_tool_call_response(
                    [_make_tool_call("call-b", "my_tool", {"x": "b"})]
                ),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        try:
            await plugin.on_message(channel=channel, sender="user", text="go", trace_id=mint_trace_id())
            await drain(plugin, channel)
            await drain_task_queue(plugin)
            await drain(plugin, channel)

            assert len(sent(plugin.pm, OutboundMessage)) == 1
            sent_text = sent_texts(plugin.pm, OutboundMessage)[0]
            assert "max tool-calling rounds reached" in sent_text
        finally:
            task_plugin = plugin.pm.get_plugin("task")
            if task_plugin:
                await task_plugin.on_stop()
            await db.close()


# ---------------------------------------------------------------------------
# Test 8: tool dispatch with ToolContext injection
# ---------------------------------------------------------------------------


class TestToolDispatchWithToolContext:
    async def test_tool_dispatch_with_tool_context(self, plugin_and_channel):
        """Tool with _ctx parameter receives a ToolContext with correct fields."""
        plugin, channel, db = plugin_and_channel

        received_ctx: list[ToolContext] = []

        async def ctx_tool(_ctx: ToolContext) -> str:
            """A tool that receives context."""
            received_ctx.append(_ctx)
            return "context received"

        plugin._tools = {"ctx_tool": ctx_tool}
        plugin._tool_schemas = []  # schemas not needed for this test

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            side_effect=[
                _make_tool_call_response(
                    [_make_tool_call("call-ctx", "ctx_tool", {})]
                ),
                _make_text_response("done"),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        await plugin.on_message(channel=channel, sender="user", text="use ctx tool", trace_id=mint_trace_id())
        await drain(plugin, channel)
        await drain_task_queue(plugin)
        await drain(plugin, channel)

        assert len(received_ctx) == 1
        ctx = received_ctx[0]
        assert isinstance(ctx, ToolContext)
        assert ctx.channel is channel
        assert ctx.tool_call_id == "call-ctx"
        assert ctx.task_queue is plugin.pm.get_plugin("task").task_queue


# ---------------------------------------------------------------------------
# Test 9: unknown tool produces error message
# ---------------------------------------------------------------------------


class TestToolDispatchUnknownTool:
    async def test_tool_dispatch_unknown_tool(self, plugin_and_channel):
        """LLM calls a tool not in self.tools -> task result is error message."""
        plugin, channel, db = plugin_and_channel

        plugin._tools = {}  # No tools registered

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            side_effect=[
                _make_tool_call_response(
                    [_make_tool_call("call-unk", "nonexistent_tool", {"x": "v"})]
                ),
                _make_text_response("I tried."),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        await plugin.on_message(channel=channel, sender="user", text="use missing tool", trace_id=mint_trace_id())
        await drain(plugin, channel)
        await drain_task_queue(plugin)
        await drain(plugin, channel)

        # The task should have completed with an error message, triggering a
        # second LLM call. The conversation should contain a tool result with error.
        conv = channel.conversation
        tool_messages = [m for m in conv.messages if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert "unknown tool" in tool_messages[0]["content"].lower() or \
               "error" in tool_messages[0]["content"].lower()


# ---------------------------------------------------------------------------
# Test 10: tool raises exception -> error message, no crash
# ---------------------------------------------------------------------------


class TestToolDispatchToolRaises:
    async def test_tool_dispatch_tool_raises(self, plugin_and_channel):
        """Tool raises exception -> task result is error message, no crash."""
        plugin, channel, db = plugin_and_channel

        async def failing_tool(x: str) -> str:
            """A tool that always fails."""
            raise RuntimeError("tool explosion")

        plugin._tools = {"failing_tool": failing_tool}

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            side_effect=[
                _make_tool_call_response(
                    [_make_tool_call("call-fail", "failing_tool", {"x": "boom"})]
                ),
                _make_text_response("I see the tool failed."),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        # Should not raise
        await plugin.on_message(channel=channel, sender="user", text="use failing tool", trace_id=mint_trace_id())
        await drain(plugin, channel)
        await drain_task_queue(plugin)
        await drain(plugin, channel)

        # Conversation should have a tool result with an error message
        conv = channel.conversation
        tool_messages = [m for m in conv.messages if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert "error" in tool_messages[0]["content"].lower()


# ---------------------------------------------------------------------------
# Test 12: assistant message with tool_calls persisted in conversation
# ---------------------------------------------------------------------------


class TestAssistantMessageWithToolCallsPersisted:
    async def test_assistant_message_with_tool_calls_persisted(self, plugin_and_channel):
        """When LLM returns tool_calls, the full assistant message
        (including tool_calls array) is persisted in the conversation log.
        """
        plugin, channel, db = plugin_and_channel

        async def my_tool(x: str) -> str:
            """A tool."""
            return "done"

        plugin._tools = {"my_tool": my_tool}

        tool_call = _make_tool_call("call-persist", "my_tool", {"x": "q"})
        mock_client = MagicMock()
        mock_client.chat = AsyncMock(
            side_effect=[
                _make_tool_call_response([tool_call]),
                _make_text_response("finished"),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        await plugin.on_message(channel=channel, sender="user", text="persist test", trace_id=mint_trace_id())
        await drain(plugin, channel)

        conv = channel.conversation
        assistant_messages = [m for m in conv.messages if m.get("role") == "assistant"]
        assert len(assistant_messages) >= 1

        # The first assistant message must include tool_calls
        first_assistant = assistant_messages[0]
        assert "tool_calls" in first_assistant
        assert first_assistant["tool_calls"][0]["id"] == "call-persist"


# ---------------------------------------------------------------------------
# Test 13: OutboundMessage NOT sent when tool calls are dispatched
# ---------------------------------------------------------------------------


class TestNoSendMessageWhenToolCallsDispatched:
    async def test_no_outbound_message_when_tool_calls_dispatched(self, plugin_and_channel):
        """When tool calls are dispatched, no OutboundMessage is sent immediately.

        Under single-turn dispatch (Phase 3), _process_queue_item dispatches
        tool calls as Tasks and returns WITHOUT sending an OutboundMessage. The
        response is deferred until tool results arrive via notification.

        Under the old run_agent_loop, an OutboundMessage IS sent after the full
        loop completes, so this test should FAIL (Red TDD).
        """
        plugin, channel, db = plugin_and_channel

        tool_called = False

        async def my_tool(x: str) -> str:
            """A quick tool."""
            nonlocal tool_called
            tool_called = True
            return "tool result"

        plugin._tools = {"my_tool": my_tool}

        mock_client = MagicMock()
        # First call: tool call. Second call: text response (used by run_agent_loop).
        mock_client.chat = AsyncMock(
            side_effect=[
                _make_tool_call_response(
                    [_make_tool_call("call-1", "my_tool", {"x": "v"})]
                ),
                _make_text_response("done"),
            ]
        )
        plugin._client = mock_client
        plugin._mark_started()

        await plugin.on_message(channel=channel, sender="user", text="use tool", trace_id=mint_trace_id())
        await drain(plugin, channel)

        # Under Phase 3 single-turn dispatch: after the first drain,
        # _process_queue_item dispatches the tool Task and returns.
        # No OutboundMessage should have been sent yet.
        # Under old run_agent_loop: an OutboundMessage IS sent -> test fails.
        assert sent(plugin.pm, OutboundMessage) == []


# ---------------------------------------------------------------------------
# Test 14: compaction failure resilience
# ---------------------------------------------------------------------------


class TestCompactionFailureResilience:
    async def test_compaction_failure_does_not_prevent_response(
        self, plugin_and_channel, caplog
    ):
        """A compaction failure does not prevent run_agent_turn or sending the reply.

        Registers a plugin whose resolve_compaction hookimpl raises RuntimeError,
        simulating a plugin crash. The agent's try/except must catch it, log a
        WARNING, and continue.
        """
        import logging
        from corvidae.hooks import hookimpl

        plugin, channel, db = plugin_and_channel

        # Pre-initialize the conversation so the conversation init path is already
        # done when on_message fires. Without this, the crashing compaction plugin
        # could interfere with conversation init on the first message.
        from corvidae.context import ContextWindow
        channel.conversation = ContextWindow(channel.id)
        channel.conversation.system_prompt = "You are a test assistant."

        mock_client = MagicMock()
        mock_client.chat = AsyncMock(return_value=_make_text_response("response after failed compaction"))
        plugin._client = mock_client
        plugin._mark_started()

        class CrashingCompactionPlugin:
            @hookimpl
            async def resolve_compaction(self, conversation, max_tokens):
                raise RuntimeError("compaction boom")

        plugin.pm.register(CrashingCompactionPlugin(), name="crashing_compaction")

        with caplog.at_level(logging.WARNING, logger="corvidae.agent"):
            await plugin.on_message(channel=channel, sender="user", text="hello", trace_id=mint_trace_id())
            await drain(plugin, channel)

        # Despite compaction failure, run_agent_turn must have been called
        # (evidenced by mock_client.chat being called) and an OutboundMessage must have been sent.
        mock_client.chat.assert_called_once()
        assert len(sent(plugin.pm, OutboundMessage)) == 1
        sent_text = sent_texts(plugin.pm, OutboundMessage)[0]
        assert "response after failed compaction" in sent_text

        # The failure must be logged as a warning, not silently swallowed.
        warning_records = [
            r for r in caplog.records
            if r.levelno == logging.WARNING and "compaction" in r.getMessage().lower()
        ]
        assert warning_records, (
            "Expected a WARNING log about compaction failure; "
            "exceptions must not be silently swallowed"
        )


class TestChannelProfileClient:
    """A channel-scoped profile routes the turn's LLM call to that profile's
    client; the agent-wide main client is untouched for other channels."""

    async def test_turn_uses_channel_profile_client(self, plugin_and_channel, monkeypatch):
        plugin, channel, db = plugin_and_channel

        main_client = MagicMock()
        main_client.chat = AsyncMock(return_value=_make_text_response("main"))
        profile_client = MagicMock()
        profile_client.chat = AsyncMock(return_value=_make_text_response("snap"))
        plugin._client = main_client
        plugin._mark_started()

        channel.config = ChannelConfig(profile="snap")

        fake_llm = MagicMock()
        fake_llm.client_for_profile = MagicMock(return_value=profile_client)
        orig_get_plugin = plugin.pm.get_plugin
        monkeypatch.setattr(
            plugin.pm, "get_plugin",
            lambda name, *a, **kw: fake_llm if name == "llm" else orig_get_plugin(name, *a, **kw),
        )

        await plugin.on_message(
            channel=channel, sender="user", text="hello", trace_id=mint_trace_id())
        await drain(plugin, channel)

        fake_llm.client_for_profile.assert_called_once_with("snap")
        profile_client.chat.assert_awaited_once()
        main_client.chat.assert_not_awaited()

    async def test_unknown_profile_falls_back_to_main_client(self, plugin_and_channel, monkeypatch, caplog):
        plugin, channel, db = plugin_and_channel

        main_client = MagicMock()
        main_client.chat = AsyncMock(return_value=_make_text_response("main"))
        plugin._client = main_client
        plugin._mark_started()

        channel.config = ChannelConfig(profile="turbo")

        fake_llm = MagicMock()
        fake_llm.client_for_profile = MagicMock(return_value=None)
        orig_get_plugin = plugin.pm.get_plugin
        monkeypatch.setattr(
            plugin.pm, "get_plugin",
            lambda name, *a, **kw: fake_llm if name == "llm" else orig_get_plugin(name, *a, **kw),
        )

        await plugin.on_message(
            channel=channel, sender="user", text="hello", trace_id=mint_trace_id())
        await drain(plugin, channel)

        main_client.chat.assert_awaited_once()
        # The consult happened (path pinned, heartbeat-lane adjudication 09:02Z)
        # and the fallback was loud, not silent.
        import logging
        fake_llm.client_for_profile.assert_called_once_with("turbo")
        assert any(
            r.levelno == logging.WARNING and "turbo" in r.getMessage()
            for r in caplog.records
        ), "expected a warning naming the profile"

    async def test_no_llm_plugin_falls_back_to_main(self, plugin_and_channel, caplog):
        """Defensive branch: profile set but the pm has no llm plugin —
        the lookup is impossible, so the turn warns and runs main.
        (Production-unreachable: one process ships the accessor with the
        core that parses the key; an older core rejects `profile:` as an
        unknown key at parse time.)"""
        plugin, channel, db = plugin_and_channel
        assert plugin.pm.get_plugin("llm") is None, "fixture precondition"

        main_client = MagicMock()
        main_client.chat = AsyncMock(return_value=_make_text_response("main"))
        plugin._client = main_client
        plugin._mark_started()
        channel.config = ChannelConfig(profile="snap")

        await plugin.on_message(
            channel=channel, sender="user", text="hello", trace_id=mint_trace_id())
        await drain(plugin, channel)

        main_client.chat.assert_awaited_once()
        import logging
        assert any(
            r.levelno == logging.WARNING and "snap" in r.getMessage()
            for r in caplog.records
        ), "expected a warning naming the profile"

    async def test_llm_without_accessor_falls_back_to_main(self, plugin_and_channel, monkeypatch, caplog):
        """hasattr guard: an llm plugin object predating client_for_profile
        takes the same warn-and-main path instead of raising."""
        plugin, channel, db = plugin_and_channel

        class _LegacyLLM:
            pass

        main_client = MagicMock()
        main_client.chat = AsyncMock(return_value=_make_text_response("main"))
        plugin._client = main_client
        plugin._mark_started()
        channel.config = ChannelConfig(profile="snap")

        orig = plugin.pm.get_plugin
        monkeypatch.setattr(
            plugin.pm, "get_plugin",
            lambda name, *a, **kw: _LegacyLLM() if name == "llm" else orig(name, *a, **kw),
        )

        await plugin.on_message(
            channel=channel, sender="user", text="hello", trace_id=mint_trace_id())
        await drain(plugin, channel)

        main_client.chat.assert_awaited_once()
        import logging
        assert any(
            r.levelno == logging.WARNING and "snap" in r.getMessage()
            for r in caplog.records
        ), "expected a warning naming the profile"

    async def test_default_path_never_consults_llm(self, plugin_and_channel, monkeypatch):
        """profile unset: the resolved-site block is skipped entirely —
        client_for_profile is never called and the main client serves the
        turn, so the default path behaves exactly as before this diff."""
        plugin, channel, db = plugin_and_channel
        assert channel.config.profile is None, "fixture precondition"

        main_client = MagicMock()
        main_client.chat = AsyncMock(return_value=_make_text_response("main"))
        plugin._client = main_client
        plugin._mark_started()

        boom = MagicMock()
        boom.client_for_profile = MagicMock(
            side_effect=AssertionError("default path consulted the llm plugin"))
        orig = plugin.pm.get_plugin
        monkeypatch.setattr(
            plugin.pm, "get_plugin",
            lambda name, *a, **kw: boom if name == "llm" else orig(name, *a, **kw),
        )

        await plugin.on_message(
            channel=channel, sender="user", text="hello", trace_id=mint_trace_id())
        await drain(plugin, channel)

        main_client.chat.assert_awaited_once()
        boom.client_for_profile.assert_not_called()
