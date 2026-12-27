"""Tests for Phase 2 hook dispatch migration.

These tests verify firstresult=True semantics on resolve_agent_compaction,
resolve_conversation, and resolve_agent_turn_error hookspecs, including trylast/tryfirst
ordering and chain-stop behavior.
"""

from __future__ import annotations

import pytest
import apluggy as pluggy

from corvidae.agent import Agent
from corvidae.hooks import create_plugin_manager, hookimpl


# ---------------------------------------------------------------------------
# Test 1: resolve_agent_compaction — trylast handler is fallback
# ---------------------------------------------------------------------------


async def test_resolve_agent_compaction_firstresult_trylast_fallback():
    """A trylast handler runs and its return value is returned directly (not a list).

    With firstresult=False (current), pm.ahook.resolve_agent_compaction returns a list.
    With firstresult=True (target), it returns the single non-None value.

    This test fails now because resolve_agent_compaction lacks firstresult=True,
    so pm.ahook.resolve_agent_compaction returns a list instead of a scalar True.
    """
    call_log: list[str] = []

    class FallbackPlugin:
        # trylast=True marks this as a fallback handler
        @hookimpl(trylast=True)
        async def resolve_agent_compaction(self, channel, conversation, max_tokens):
            call_log.append("fallback")
            return True

    pm = create_plugin_manager()
    pm.add_hookspecs(Agent.hookspecs)
    pm.register(FallbackPlugin(), name="fallback")

    # Dummy channel and conversation objects — the hookimpl does not use them
    result = await pm.ahook.resolve_agent_compaction(
        channel=object(), conversation=object(), max_tokens=8000
    )

    # With firstresult=True: result is True (scalar), not [True] (list)
    assert result is True, (
        f"expected True (scalar firstresult), got {result!r} — "
        "resolve_agent_compaction hookspec needs firstresult=True"
    )
    assert call_log == ["fallback"]


# ---------------------------------------------------------------------------
# Test 2: resolve_agent_compaction — chain stops when default-priority handler wins
# ---------------------------------------------------------------------------


async def test_resolve_agent_compaction_firstresult_chain_stops_on_non_none():
    """A default-priority handler returning True stops the chain before trylast.

    With firstresult=True: the chain stops after the default-priority handler
    returns True. The trylast handler is never called.

    This test fails now because resolve_agent_compaction is a broadcast hook —
    all handlers run regardless of return value.
    """
    call_log: list[str] = []

    class ReplacementPlugin:
        # Default priority — runs before trylast
        @hookimpl
        async def resolve_agent_compaction(self, channel, conversation, max_tokens):
            call_log.append("replacement")
            return True

    class FallbackPlugin:
        @hookimpl(trylast=True)
        async def resolve_agent_compaction(self, channel, conversation, max_tokens):
            call_log.append("fallback")
            return True

    pm = create_plugin_manager()
    pm.add_hookspecs(Agent.hookspecs)
    # Register fallback first; pluggy reverses registration order for execution
    pm.register(FallbackPlugin(), name="fallback")
    pm.register(ReplacementPlugin(), name="replacement")

    result = await pm.ahook.resolve_agent_compaction(
        channel=object(), conversation=object(), max_tokens=8000
    )

    # With firstresult=True: replacement returns True, chain stops, fallback never called
    assert result is True
    assert call_log == ["replacement"], (
        f"expected only ['replacement'], got {call_log!r} — "
        "resolve_agent_compaction needs firstresult=True to stop the chain"
    )


# ---------------------------------------------------------------------------
# Test 3: resolve_agent_compaction — tryfirst returning None does not stop chain
# ---------------------------------------------------------------------------


async def test_resolve_agent_compaction_tryfirst_returns_none_chain_continues():
    """A tryfirst handler returning None does not stop the chain.

    With firstresult=True: tryfirst runs first. If it returns None, the chain
    continues to the trylast handler.

    This test fails now because resolve_agent_compaction is a broadcast hook and
    the result is a list. Checking result is True will fail.
    """
    call_log: list[str] = []

    class ObserverPlugin:
        # tryfirst=True — runs before default-priority and trylast handlers
        @hookimpl(tryfirst=True)
        async def resolve_agent_compaction(self, channel, conversation, max_tokens):
            call_log.append("observer")
            return None  # Does not stop the chain

    class FallbackPlugin:
        @hookimpl(trylast=True)
        async def resolve_agent_compaction(self, channel, conversation, max_tokens):
            call_log.append("fallback")
            return True

    pm = create_plugin_manager()
    pm.add_hookspecs(Agent.hookspecs)
    pm.register(FallbackPlugin(), name="fallback")
    pm.register(ObserverPlugin(), name="observer")

    result = await pm.ahook.resolve_agent_compaction(
        channel=object(), conversation=object(), max_tokens=8000
    )

    # Both handlers must have run; result is True from the fallback
    assert call_log == ["observer", "fallback"], (
        f"expected ['observer', 'fallback'], got {call_log!r} — "
        "tryfirst returning None should not stop the chain"
    )
    assert result is True, (
        f"expected True (from fallback), got {result!r} — "
        "resolve_agent_compaction needs firstresult=True"
    )


# ---------------------------------------------------------------------------
# Test 4: resolve_conversation — single handler returns the list directly
# ---------------------------------------------------------------------------


async def test_resolve_conversation_firstresult_returns_single_value():
    """A handler returning a list is returned directly by pm.ahook.resolve_conversation.

    With firstresult=False (current): pm.ahook.resolve_conversation returns
    [[{"role": "user", "content": "hi"}]] — a list wrapping the returned list.
    With firstresult=True (target): it returns [{"role": "user", "content": "hi"}] directly.

    This test fails now because resolve_conversation lacks firstresult=True.
    """
    history = [{"role": "user", "content": "hi"}]

    class StoragePlugin:
        @hookimpl
        async def resolve_conversation(self, channel):
            return history

    pm = create_plugin_manager()
    pm.register(StoragePlugin(), name="storage")

    result = await pm.ahook.resolve_conversation(channel=object())

    # With firstresult=True: result is the list itself, not wrapped in another list
    assert result == history, (
        f"expected {history!r} directly, got {result!r} — "
        "resolve_conversation hookspec needs firstresult=True"
    )


# ---------------------------------------------------------------------------
# Test 5: resolve_conversation — None fallthrough when no handler returns
# ---------------------------------------------------------------------------


async def test_resolve_conversation_firstresult_none_when_no_handlers_return():
    """When the only handler returns None, pm.ahook.resolve_conversation returns None.

    With firstresult=False (current): returns [] (empty list after filtering Nones).
    With firstresult=True (target): returns None directly.

    This test fails now because resolve_conversation lacks firstresult=True.
    """

    class NoDataPlugin:
        @hookimpl
        async def resolve_conversation(self, channel):
            return None

    pm = create_plugin_manager()
    pm.register(NoDataPlugin(), name="no_data")

    result = await pm.ahook.resolve_conversation(channel=object())

    # With firstresult=True and all-None returns: result is None, not []
    assert result is None, (
        f"expected None, got {result!r} — "
        "resolve_conversation with firstresult=True and all-None returns should be None"
    )


# ---------------------------------------------------------------------------
# Test 6: resolve_agent_turn_error — first non-None return value wins
# ---------------------------------------------------------------------------


async def test_resolve_agent_turn_error_firstresult_first_non_none_wins():
    """First handler returning a non-None string wins; second handler is never called.

    `resolve_agent_turn_error` is declared `firstresult=True`: pluggy stops the chain
    after the first non-None result, so a later handler never runs.
    """
    call_log: list[str] = []

    class FirstPlugin:
        @hookimpl
        async def resolve_agent_turn_error(self, channel, error):
            call_log.append("first")
            return "custom error"

    class SecondPlugin:
        @hookimpl
        async def resolve_agent_turn_error(self, channel, error):
            call_log.append("second")
            return "other error"

    pm = create_plugin_manager()
    pm.add_hookspecs(Agent.hookspecs)
    # Register second first; pluggy reverses registration order
    pm.register(SecondPlugin(), name="second")
    pm.register(FirstPlugin(), name="first")

    exc = RuntimeError("boom")
    result = await pm.ahook.resolve_agent_turn_error(channel=object(), error=exc)

    # With firstresult=True: "first" runs first (registered last), returns "custom error",
    # chain stops, "second" is never called.
    assert result == "custom error", (
        f"expected 'custom error', got {result!r} — "
        "resolve_agent_turn_error needs firstresult=True"
    )
    assert call_log == ["first"], (
        f"expected only ['first'], got {call_log!r} — "
        "second handler should not be called after first returns non-None"
    )


# ---------------------------------------------------------------------------
# Test 7: resolve_agent_turn_error — None fallthrough when no handler returns
# ---------------------------------------------------------------------------


async def test_resolve_agent_turn_error_firstresult_none_fallthrough():
    """When the only handler returns None, pm.ahook.resolve_agent_turn_error returns None.

    With firstresult=False (current): returns [] (empty list).
    With firstresult=True (target): returns None directly.

    This test fails now because resolve_agent_turn_error lacks firstresult=True.
    """

    class PassthroughPlugin:
        @hookimpl
        async def resolve_agent_turn_error(self, channel, error):
            return None

    pm = create_plugin_manager()
    pm.add_hookspecs(Agent.hookspecs)
    pm.register(PassthroughPlugin(), name="passthrough")

    exc = RuntimeError("boom")
    result = await pm.ahook.resolve_agent_turn_error(channel=object(), error=exc)

    # With firstresult=True and all-None returns: result is None, not []
    assert result is None, (
        f"expected None, got {result!r} — "
        "resolve_agent_turn_error with firstresult=True and all-None returns should be None"
    )
