"""Tests for harness/window_replay.py (corvidae#322).

Pins the window-side primitives: load_window reconstructs the window as of
a message id (the newest decodable summary at or below it leads, non-summary
rows after its boundary follow, the cap excludes later rows), resolve_cut
is the exclusive end index and strict about unknown ids, and
pending_at_cut flags calls straddling the cut (corvidae#185).

Also pins the replay run (run_window_replay) against an injected fake
client — the request, meta and trials files it writes — and the CLI's
R8 failure paths (missing db, missing channel, unknown message id), which
must name what was observed and exit 1 before any config is read.

Everything is offline: synthetic message_log fixtures and a fake client.
The live-server run belongs to the campaign, not the unit tests.

The readers under test are the daemon's own (corvidae.persistence's
decodable_summaries + view_rows), so the fixture schema matches the
message_log columns those queries read: id, channel_id, message,
message_type, timestamp.
"""
import json
import sqlite3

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


def _make_db_sync(path, rows) -> None:
    """The same fixture built synchronously, for the CLI tests — main()
    runs its own asyncio.run, so it cannot be called inside a running loop."""
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE message_log (id INTEGER PRIMARY KEY, channel_id TEXT, "
        "message BLOB, message_type TEXT, timestamp REAL)"
    )
    db.executemany("INSERT INTO message_log VALUES (?, ?, ?, ?, ?)", rows)
    db.commit()
    db.close()


def _msg(db_id: int, role: str, content: str) -> dict:
    """A window message dict as the readers tag it: _db_id rides along and
    build_prompt strips the _-prefixed internals."""
    return {"_db_id": db_id, "role": role, "content": content}


BASIC_ROWS = [
    (10, CHANNEL, _msg_json("user", "first q"), "message", 99.0),
    (11, CHANNEL, _msg_json("assistant", "first a"), "message", 99.5),
    (12, CHANNEL, _msg_json("assistant", "earlier we discussed..."), "summary", 100.0),
    (13, CHANNEL, _msg_json("user", "second q"), "message", 101.0),
    (14, CHANNEL, _msg_json("assistant", "second a"), "message", 102.0),
    (15, CHANNEL, _msg_json("user", "after the target"), "message", 103.0),
]


async def test_load_window_starts_after_the_last_summary(tmp_path):
    from harness.window_replay import load_window

    rows = BASIC_ROWS + [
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

    rows = [r for r in BASIC_ROWS if r[3] != "summary"]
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


class FakeClient:
    """The run's injected client — the same convention the consolidation
    replay tests use. chat() records the request and returns fixed text."""

    model = "fake-model"
    base_url = "http://fake/v1"

    def __init__(self):
        self.calls = []

    async def start(self):
        pass

    async def stop(self):
        pass

    async def chat(self, messages, **kwargs):
        self.calls.append(messages)
        return {"choices": [{"message": {"content": "the fork's text"}}]}


async def test_run_window_replay_writes_request_meta_and_trials(tmp_path):
    from harness.window_replay import run_window_replay

    db = await _make_db(tmp_path, BASIC_ROWS)
    await db.close()

    client = FakeClient()
    out = tmp_path / "out"
    await run_window_replay(
        db_path=tmp_path / "snapshot.db",
        channel_id=CHANNEL,
        message_id=14,
        instruction="summarize the second question",
        system_prompt="IDENTITY\n\nREGISTER",
        mid_role="system",
        client=client,
        out_dir=out,
        trials=1,
        prompt_path=None,
    )

    # The request: rendered window, the instruction appended last.
    prompt = json.loads((out / "input.txt").read_text())
    assert prompt[-1] == {"role": "user", "content": "summarize the second question"}
    assert prompt[0]["role"] == "system"
    assert prompt[0]["content"].startswith("IDENTITY")
    # No internal tags reach the LLM (bootstrap-mapping §4.8).
    for m in prompt[1:-1]:
        assert not any(k.startswith("_") for k in m)

    # meta pins the replay point.
    meta = json.loads((out / "meta.json").read_text())
    assert meta["message_id"] == 14
    assert meta["cut"] == 3  # window = [summary 12, 13, 14] -> exclusive end 3
    assert meta["window_len"] == 3
    assert meta["pending_ids"] == []
    assert meta["model"] == "fake-model"

    # trials.jsonl carries the raw output.
    trial = json.loads((out / "trials.jsonl").read_text().splitlines()[0])
    assert trial["raw_output"] == "the fork's text"
    assert trial["index"] == 0
    assert len(client.calls) == 1


async def test_run_window_replay_keeps_unlanded_calls_pending(tmp_path):
    from harness.window_replay import run_window_replay

    call_a = {"id": "call_A", "type": "function",
              "function": {"name": "shell", "arguments": "{}"}}
    rows = [
        (10, CHANNEL, _msg_json("user", "q"), "message", 99.0),
        (11, CHANNEL, _msg_json("assistant", None, tool_calls=[call_a]), "message", 99.5),
        (13, CHANNEL, _msg_json("user", "q2"), "message", 101.0),
    ]
    db = await _make_db(tmp_path, rows)
    await db.close()

    client = FakeClient()
    out = tmp_path / "out"
    # Cut at the issuing turn (11): call_A's result never lands in the
    # window, so build_fork_prompt's own straddling computation misses it —
    # the caller-supplied pending set is what renders it pending (#185).
    await run_window_replay(
        db_path=tmp_path / "snapshot.db",
        channel_id=CHANNEL,
        message_id=11,
        instruction="look",
        system_prompt="IDENTITY\n\nREGISTER",
        mid_role="system",
        client=client,
        out_dir=out,
        trials=1,
        prompt_path=None,
    )
    meta = json.loads((out / "meta.json").read_text())
    assert meta["message_id"] == 11
    assert meta["cut"] == 2
    assert meta["pending_ids"] == ["call_A"]


def test_main_fails_loud_on_missing_db(tmp_path, capsys):
    from harness.window_replay import main

    rc = main(["--db", str(tmp_path / "nope.db"), "--channel", CHANNEL,
               "--message-id", "14",
               "--instruction-file", str(tmp_path / "nope.md"),
               "--system-prompt-file", str(tmp_path / "nope.md")])
    assert rc == 1
    assert "db not found" in capsys.readouterr().err


def test_main_fails_loud_on_missing_channel(tmp_path, capsys):
    from harness.window_replay import main

    _make_db_sync(tmp_path / "snapshot.db", BASIC_ROWS)
    (tmp_path / "i.txt").write_text("instr")
    (tmp_path / "s.txt").write_text("IDENTITY\n\nREGISTER")
    rc = main(["--db", str(tmp_path / "snapshot.db"), "--channel", "nope:chan",
               "--message-id", "14",
               "--instruction-file", str(tmp_path / "i.txt"),
               "--system-prompt-file", str(tmp_path / "s.txt")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "nope:chan" in err
    # The failure names the channels the db does hold.
    assert CHANNEL in err


def test_main_names_held_ids_for_unknown_message_id(tmp_path, capsys):
    from harness.window_replay import main

    _make_db_sync(tmp_path / "snapshot.db", BASIC_ROWS)
    (tmp_path / "i.txt").write_text("instr")
    (tmp_path / "s.txt").write_text("IDENTITY\n\nREGISTER")
    rc = main(["--db", str(tmp_path / "snapshot.db"), "--channel", CHANNEL,
               "--message-id", "99",
               "--instruction-file", str(tmp_path / "i.txt"),
               "--system-prompt-file", str(tmp_path / "s.txt")])
    assert rc == 1
    err = capsys.readouterr().err
    # R8: names the missing id and the ids the window holds.
    assert "99" in err
    assert "13" in err