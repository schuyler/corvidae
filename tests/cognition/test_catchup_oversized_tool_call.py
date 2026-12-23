"""A catch-up segment whose newest row is one huge tool call fits (#1045).

The production row that showed the gap: empty content, a short
reasoning_content and a 351 KB tool call. Cutting content only would send
the segment about 13x over budget; the builder truncates the call's
arguments. The render then adds a no-result row for the unanswered call,
which the fit does not count.
"""

import json
import logging

import aiosqlite
import pytest
from _optional_extras import optional_extra

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.memory import (
        DEFAULT_CONSOLIDATION_FORK_PROMPT,
        _measured_size,
        build_catchup_segments,
        logger,
    )

from corvidae.context import TOOL_RESULT_ABANDONED
from corvidae.fork import ViewInputs

pytestmark = pytest.mark.timeout(15)

CHANNEL = "irc:#oversized"
BUDGET = 11_200


async def test_catchup_truncates_an_oversized_tool_call_instead_of_sending_it(caplog):
    """What the fit counts of the segment holding the production-shaped row
    measures within the budget, and the truncation warning names the row."""
    # Production shape: user asks, assistant answers with one huge call.
    rows = [
        {"role": "user", "content": "write the report out to disk"},
        {"role": "assistant", "content": "", "reasoning_content": "x" * 54,
         "tool_calls": [{"id": "c1", "type": "function", "function": {
             "name": "write_file",
             "arguments": json.dumps({"path": "r.md", "text": "data " * 70_000}),
         }}]},
    ]
    db = await aiosqlite.connect(":memory:")
    try:
        await db.execute(
            "CREATE TABLE message_log (id INTEGER PRIMARY KEY, channel_id TEXT, "
            "message TEXT, timestamp REAL, message_type TEXT)"
        )
        await db.executemany(
            "INSERT INTO message_log VALUES (?, ?, ?, ?, 'message')",
            [(i, CHANNEL, json.dumps(m), float(i)) for i, m in enumerate(rows, start=1)],
        )
        inputs = ViewInputs("IDENTITY", BUDGET, "system", b"k" * 32)
        with caplog.at_level(logging.WARNING, logger=logger.name):
            segments = await build_catchup_segments(
                db, CHANNEL, 0, len(rows), inputs, DEFAULT_CONSOLIDATION_FORK_PROMPT
            )
    finally:
        await db.close()

    # Every request fits once the rendered no-result row is set aside.
    def counted(messages: list[dict]) -> list[dict]:
        return [m for m in messages if m.get("content") != TOOL_RESULT_ABANDONED]

    assert all(_measured_size(counted(s.messages)) <= BUDGET for s in segments)
    assert "truncated message id 2" in caplog.text
