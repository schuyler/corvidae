"""ThinkingPlugin — strips <think> blocks from display text."""
from __future__ import annotations

import re

from corvidae.hooks import CorvidaePlugin, hookimpl


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from text."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class ThinkingPlugin(CorvidaePlugin):
    """Strips <think>...</think> blocks from a final's display text
    (transform_agent_display_text) before it is sent to the channel."""

    optional_depends_on = frozenset({"agent"})

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm

    @hookimpl(wrapper=True)
    def transform_agent_display_text(self, **kwargs):
        """Wrap the transform_agent_display_text chain to strip <think> tags.

        Receives the chain result (from inner hooks or seed) and strips
        <think>...</think> blocks if present.
        """
        result = yield
        if result is not None:
            return strip_thinking(result)
        return result
