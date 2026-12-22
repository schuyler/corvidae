"""When the conversation log last took a message, for plugins acting on quiet.

The loop's ``on_idle`` hook says only that no channel has work. A plugin
that waits for a period of quiet measures it from the newest ``message_log``
row with this helper.
"""

from __future__ import annotations

import logging

import aiosqlite

# The package's convention (tests/cognition/test_logger_names.py).
logger = logging.getLogger("corvidae.quiet")


async def last_logged_at(db: aiosqlite.Connection, channel_id: str | None) -> float | None:
    """Wall time of the newest logged message on ``channel_id``, or on any
    channel when it is None; None when there is none.

    Compaction writes its summary row backdated to just before the oldest
    retained row, so the newest row by id can carry an old timestamp. The
    system read skips summary rows; the per-channel read takes the maximum.
    """
    if channel_id is None:
        sql = (
            "SELECT timestamp FROM message_log WHERE message_type != 'summary' "
            "ORDER BY id DESC LIMIT 1"
        )
        params: tuple = ()
    else:
        sql = "SELECT MAX(timestamp) FROM message_log WHERE channel_id = ?"
        params = (channel_id,)
    async with db.execute(sql, params) as cursor:
        row = await cursor.fetchone()
    return row[0] if row is not None else None
