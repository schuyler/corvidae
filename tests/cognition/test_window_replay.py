"""Tests for harness/window_replay.py (corvidae#322).

Pins the window-side primitives: load_window reconstructs the window as of
a message id (the newest decodable summary at or below it leads, non-summary
rows after its boundary follow, the cap excludes later rows), resolve_cut
is the exclusive end index and strict about unknown ids, and
pending_at_cut flags calls straddling the cut (corvidae#185).

Everything is offline: synthetic message_log fixtures in a tmp sqlite DB.
The live-server run belongs to the campaign, not the unit tests.

The readers under test are the daemon's own (corvidae.persistence's
decodable_summaries + view_rows), so the fixture schema matches the
message_log columns those queries read: id, channel_id, message,
message_type, timestamp.
"""
import json

import aiosqlite
import pytest

CHANNEL = "irc:#s-compact"


def _msg_json(role: str, content=None, tool_calls=None, tool_call_id=None) -> bytes:
    """One message_log.message value, as the queries' CAST AS BLOB yields it."""
    m: dict = {"role": role}
    if content is not None:
        m["content"] = content
    if tool_calls is not None:
        m["tool_calls"] = tool_calls
    if tool_call_id is not None:
        m["tool_call_id"] = tool_call_id
    return json.dumps(m).encode()


async def _make_db(tmp_path, rows) -> aiosqlite.Connection:
    db = await aiosqlite.connect(tmp_path / "snapshot.db")
    await db.execute(
        "CREATE TABLE message_log (id INTEGER PRIMARY KEY, channel_id TEXT, "
        "message BLOB, message_type TEXT, timestamp REAL)"
    )
    await db.executemany("INSERT INTO message_log VALUES (?, ?, ?, ?, ?)", rows)
    await db.commit()
    return db


def _msg(db_id: int, role: str, content: str) -> dict:
    """A window message dict as the readers tag it: _db_id rides along and
    build_prompt strips the _-prefixed internals."""
    return {"_db_id": db_id, "role": role, "content": content}


async def test_load_window_starts_after_the_last_summary(tmp_path):
    from harness.window_replay import load_window

    rows = [
        (10, CHANNEL, _msg_json("user", "first q"), "message", 99.0),
        (11, CHANNEL, _msg_json("assistant", "first a"), "message", 99.5),
        (12, CHANNEL, _msg_json("assistant", "earlier we discussed..."), "summary", 100.0),
        (13, CHANNEL, _msg_json("user", "second q"), "message", 101.0),
        (14, CHANNEL, _msg_json("assistant", "second a"), "message", 102.0),
        (15, CHANNEL, _msg_json("user", "after the target"), "message", 103.0),
        # A newer summary above the target: the boundary must still be 12.
        (18, CHANNEL, _msg_json("assistant", "newer summary"), "summary", 105.0),
    ]
    db = await _make_db(tmp_path, rows)
    try:
        window = await load_window(db, CHANNEL, 14)
    finally:
        await db.close()
    ids = [m.get("_db_id") for m in window]
    assert ids == [12, 13, 14]


async def test_load_window_without_summary_takes_every_row_up_to_the_target(tmp_path):
    from harness.window_replay import load_window

    rows = [
        (10, CHANNEL, _msg_json("user", "first q"), "message", 99.0),
        (11, CHANNEL, _msg_json("assistant", "first a"), "message", 99.5),
        (13, CHANNEL, _msg_json("user", "second q"), "message", 101.0),
        (14, CHANNEL, _msg_json("assistant", "second a"), "message", 102.0),
    ]
    db = await _make_db(tmp_path, rows)
    try:
        window = await load_window(db, CHANNEL, 14)
    finally:
        await db.close()
    ids = [m.get("_db_id") for m in window]
    assert ids == [10, 11, 13, 14]


def test_resolve_cut_is_the_exclusive_end_index():
    from harness.window_replay import resolve_cut

    messages = [
        _msg(13, "user", "and the second question?"),
        _msg(14, "assistant", "the second answer."),
    ]
    # window[:cut] includes the target row's message: cut 1 -> [msg 13],
    # cut 2 -> [msg 13, msg 14].
    assert resolve_cut(messages, 13) == 1
    assert resolve_cut(messages, 14) == 2
    with pytest.raises(ValueError) as excinfo:
        resolve_cut(messages, 99)
    # The failure names what was observed (R8): the missing id and the
    # id range the window does hold.
    assert "99" in str(excinfo.value)
    assert "13" in str(excinfo.value)


def test_pending_at_cut_flags_straddling_calls():
    from harness.window_replay import pending_at_cut

    call_a = {"id": "call_A", "type": "function",
              "function": {"name": "shell", "arguments": "{}"}}
    call_b = {"id": "call_B", "type": "function",
              "function": {"name": "shell", "arguments": "{}"}}
    messages = [
        _msg(10, "user", "q"),
        {"_db_id": 11, "role": "assistant", "content": None,
         "tool_calls": [call_a, call_b]},
        {"_db_id": 12, "role": "tool", "tool_call_id": "call_A", "content": "result A"},
        {"_db_id": 13, "role": "tool", "tool_call_id": "call_B", "content": "result B"},
        _msg(14, "user", "q2"),
    ]
    # Cut right after the issuing turn: both results land at or after it.
    assert pending_at_cut(messages, 2) == frozenset({"call_A", "call_B"})
    # Cut after the first result: call_B straddles, call_A is resolved.
    assert pending_at_cut(messages, 3) == frozenset({"call_B"})
    # Cut past both results: nothing straddles.
    assert pending_at_cut(messages, 4) == frozenset()