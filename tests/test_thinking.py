"""Tests for corvidae.thinking — ThinkingPlugin and strip_thinking."""

from unittest.mock import MagicMock

from corvidae.thinking import ThinkingPlugin, strip_thinking
from corvidae.agent import Agent
from corvidae.hooks import create_plugin_manager, install_plugin_hookspecs


def _pm_with_agent():
    """A plugin manager holding the Agent, which declares transform_agent_display_text and seeds it."""
    pm = create_plugin_manager()
    pm.register(Agent(), name="agent")
    install_plugin_hookspecs(pm)
    return pm


# ---------------------------------------------------------------------------
# strip_thinking tests
# ---------------------------------------------------------------------------


def test_strip_thinking_removes_tags():
    text = "<think>internal monologue</think>actual response"
    assert strip_thinking(text) == "actual response"


def test_strip_thinking_no_tags():
    text = "plain response without thinking"
    assert strip_thinking(text) == text


def test_strip_thinking_multiline():
    text = "<think>\nline one\nline two\n</think>\nfinal answer"
    assert strip_thinking(text) == "final answer"


def _make_channel():
    channel = MagicMock()
    return channel


class TestTransformDisplayText:
    async def test_transform_agent_display_text_strips_thinking_tags(self):
        """Text containing <think>...</think> blocks is stripped by the
        ThinkingPlugin wrapper. The wrapper receives the seed's return value
        (the input text) and strips <think> tags from it."""
        pm = _pm_with_agent()
        plugin = ThinkingPlugin(pm)
        pm.register(plugin, name="thinking")
        channel = _make_channel()

        text = "<think>internal reasoning</think>clean answer"
        result = await pm.ahook.transform_agent_display_text(
            channel=channel, text=text, result_message={},
        )

        assert result == "clean answer"

    async def test_transform_agent_display_text_no_tags(self):
        """Text without <think> blocks passes through the ThinkingPlugin
        wrapper unchanged — the wrapper returns the seed value as-is."""
        pm = _pm_with_agent()
        plugin = ThinkingPlugin(pm)
        pm.register(plugin, name="thinking")
        channel = _make_channel()

        text = "plain answer with no think tags"
        result = await pm.ahook.transform_agent_display_text(
            channel=channel, text=text, result_message={},
        )

        assert result == text

    async def test_transform_agent_display_text_empty_after_strip(self):
        """Text that is entirely a <think> block yields an empty string after
        stripping. The wrapper returns "" (not the original text)."""
        pm = _pm_with_agent()
        plugin = ThinkingPlugin(pm)
        pm.register(plugin, name="thinking")
        channel = _make_channel()

        text = "<think>only thinking, no answer</think>"
        result = await pm.ahook.transform_agent_display_text(
            channel=channel, text=text, result_message={},
        )

        assert result == ""


class TestGracefulDegradationWithoutThinkingPlugin:
    async def test_no_thinking_plugin_no_crash(self):
        """When no ThinkingPlugin is registered, the system does not crash.

        transform_agent_display_text with firstresult=True and a seed plugin returns the
        input text unchanged when no other hookimpl is registered.
        """
        pm = _pm_with_agent()
        # ThinkingPlugin intentionally NOT registered.

        mock_channel = MagicMock()

        # firstresult=True with seed plugin — returns input text unchanged.
        input_text = "<think>foo</think>bar"
        result = await pm.ahook.transform_agent_display_text(
            channel=mock_channel,
            text=input_text,
            result_message={},
        )
        assert result == input_text
