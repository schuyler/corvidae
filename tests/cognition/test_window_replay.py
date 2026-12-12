"""Tests for harness/window_replay.py (corvidae#322).

Pins the window-side primitives: load_window reconstructs the window as of
a message id (the newest decodable summary at or below it leads, non-summary
rows after its boundary follow, the cap excludes later rows, undecodable
summaries are skipped rather than hijacking the boundary), resolve_cut is
the exclusive end index and strict about unknown ids, and pending_at_cut
flags calls straddling the cut (corvidae#185).

Also pins the replay run (run_window_replay) against an injected fake
client — the request, meta and trials files it writes, and that what chat()
received is what input.txt holds — and the CLI's R8 failure paths (missing
db, missing channel, empty window, unknown message id), which must name
what was observed and exit 1. The DB-side-before-config ordering is pinned
by giving those tests a config that does not exist: a config-first CLI
would fail on the config instead.

Everything is offline: synthetic message_log fixtures and a fake client.
The live-server run belongs to the campaign, not the unit tests.

The readers under test are the daemon's own (corvidae.persistence's
decodable_summaries + view_rows), so the fixture schema matches the
message_log columns those queries read: id, channel_id, message,
message_type, timestamp.
"""
import hashlib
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


async def test_load_window_prefers_the_newest_summary_below_the_target(tmp_path):
    """Two summaries below the target: the newer one leads. load_window's
    next() over decodable_summaries is correct only under that reader's
    newest-first order, and this is the fixture that pins it — with one
    summary below the target, an ascending reader would pass too."""
    from harness.window_replay import load_window

    rows = [
        (10, CHANNEL, _msg_json("user", "q"), "message", 99.0),
        (11, CHANNEL, _msg_json("assistant", "summary A"), "summary", 99.5),
        (12, CHANNEL, _msg_json("user", "q2"), "message", 100.0),
        (13, CHANNEL, _msg_json("assistant", "summary B"), "summary", 100.5),
        (14, CHANNEL, _msg_json("user", "q3"), "message", 101.0),
    ]
    db = await _make_db(tmp_path, rows)
    try:
        window = await load_window(db, CHANNEL, 14)
    finally:
        await db.close()
    ids = [m.get("_db_id") for m in window]
    # Boundary is summary 13 (the newest at or below 14): window = [B, 14].
    # An ascending reader would pick A and yield [11, 12, 14].
    assert ids == [13, 14]


async def test_load_window_skips_undecodable_summaries(tmp_path):
    """A corrupt summary row is skipped by decodable_summaries, and view_rows
    excludes it by message_type — it must not hijack the boundary nor leak
    into the window."""
    from harness.window_replay import load_window

    rows = [
        (10, CHANNEL, _msg_json("user", "q"), "message", 99.0),
        (11, CHANNEL, b"not json{", "summary", 99.5),
        (12, CHANNEL, _msg_json("user", "q2"), "message", 100.0),
    ]
    db = await _make_db(tmp_path, rows)
    try:
        window = await load_window(db, CHANNEL, 12)
    finally:
        await db.close()
    ids = [m.get("_db_id") for m in window]
    assert ids == [10, 12]


async def test_load_window_tool_rows_keep_their_keys_end_to_end(tmp_path):
    """pending_at_cut keys on role/tool_call_id; this pins that the readers'
    tagging preserves those keys — resolved calls in-window and straddling
    calls at the cut, both through load_window rather than a synthetic
    window list."""
    from harness.window_replay import load_window, pending_at_cut, resolve_cut

    call_a = {"id": "call_A", "type": "function",
              "function": {"name": "shell", "arguments": "{}"}}
    rows = [
        (10, CHANNEL, _msg_json("user", "q"), "message", 99.0),
        (11, CHANNEL, _msg_json("assistant", None, tool_calls=[call_a]), "message", 99.5),
        (12, CHANNEL, _msg_json("tool", "result A", tool_call_id="call_A"), "message", 100.0),
        (13, CHANNEL, _msg_json("user", "q2"), "message", 101.0),
    ]
    db = await _make_db(tmp_path, rows)
    try:
        # Cut at the issuing turn: call_A's result (row 12) is beyond the
        # cut, so it straddles.
        window_at_cut = await load_window(db, CHANNEL, 11)
        cut = resolve_cut(window_at_cut, 11)
        assert pending_at_cut(window_at_cut, cut) == frozenset({"call_A"})
        # Cut past the result: resolved, nothing straddles.
        window_past = await load_window(db, CHANNEL, 12)
        cut_past = resolve_cut(window_past, 12)
        assert pending_at_cut(window_past, cut_past) == frozenset()
    finally:
        await db.close()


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
    # What chat() received is what input.txt holds — the README's "the
    # request exactly as sent" claim, pinned.
    assert client.calls[0] == prompt

    # meta pins the replay point.
    meta = json.loads((out / "meta.json").read_text())
    assert meta["message_id"] == 14
    assert meta["cut"] == 3  # window = [summary 12, 13, 14] -> exclusive end 3
    assert meta["window_len"] == 3
    assert meta["pending_ids"] == []
    assert meta["model"] == "fake-model"
    # corvidae#1480: the two hashes name what they hash — instruction_sha256
    # over the instruction text, prompt_sha256 over the rendered request's
    # bytes (what input.txt holds). They differ because the rendering is a
    # JSON envelope around the instruction, not the bare text.
    assert meta["instruction_sha256"] == hashlib.sha256(b"summarize the second question").hexdigest()
    assert meta["prompt_sha256"] == hashlib.sha256((out / "input.txt").read_bytes()).hexdigest()
    assert meta["prompt_sha256"] != meta["instruction_sha256"]

    # trials.jsonl carries the raw output.
    trial = json.loads((out / "trials.jsonl").read_text().splitlines()[0])
    assert trial["raw_output"] == "the fork's text"
    assert trial["index"] == 0
    assert len(client.calls) == 1


async def test_run_window_replay_keeps_unlanded_calls_pending(tmp_path):
    from harness.window_replay import run_window_replay

    call_a = {"id": "call_A", "type": "function",
              "function": {"name": "shell", "arguments": "{}"}}
    call_b = {"id": "call_B", "type": "function",
              "function": {"name": "shell", "arguments": "{}"}}
    rows = [
        (10, CHANNEL, _msg_json("user", "q"), "message", 99.0),
        (11, CHANNEL, _msg_json("assistant", None, tool_calls=[call_a, call_b]), "message", 99.5),
        (12, CHANNEL, _msg_json("tool", "result B", tool_call_id="call_B"), "message", 100.0),
        (13, CHANNEL, _msg_json("user", "q2"), "message", 101.0),
    ]
    db = await _make_db(tmp_path, rows)
    await db.close()

    client = FakeClient()
    out = tmp_path / "out"
    # Cut at the issuing turn (11): call_A's result never lands in the
    # window and call_B's lands beyond it, so build_fork_prompt's own
    # straddling computation misses both — the caller-supplied pending set
    # is what renders them pending (#185). The two-element assert also pins
    # meta's sorted order (an unsorted set-derived order would flake).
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
    assert meta["pending_ids"] == ["call_A", "call_B"]


async def test_run_window_replay_hashes_diverge_across_windows(tmp_path):
    """The issue's symptom (corvidae#1480): two replays at different
    message ids over different windows carried one value in the field
    named for the prompt. Same instruction, two windows: the
    instruction hashes match while the prompt hashes differ."""
    from harness.window_replay import run_window_replay

    db = await _make_db(tmp_path, BASIC_ROWS)
    await db.close()

    instruction = "summarize the second question"
    per_run = []
    for message_id, name in ((13, "out13"), (14, "out14")):
        client = FakeClient()
        out = tmp_path / name
        await run_window_replay(
            db_path=tmp_path / "snapshot.db",
            channel_id=CHANNEL,
            message_id=message_id,
            instruction=instruction,
            system_prompt="IDENTITY\n\nREGISTER",
            mid_role="system",
            client=client,
            out_dir=out,
            trials=1,
            prompt_path=None,
        )
        meta = json.loads((out / "meta.json").read_text())
        # Per-run pin: the field names the bytes this run wrote, so the
        # divergence assert compares two on-disk byte strings, not two
        # possibly-stale meta values.
        assert meta["prompt_sha256"] == hashlib.sha256((out / "input.txt").read_bytes()).hexdigest()
        per_run.append((meta["instruction_sha256"], meta["prompt_sha256"]))

    # Same instruction, so the instruction hashes match (a control: both
    # sides hash the same string); the windows differ ([12, 13] vs
    # [12, 13, 14]), so the rendered requests — and their hashes — differ.
    # Against the literal pre-fix source the first per_run.append raises
    # KeyError (no instruction_sha256 key); the divergence assert catches
    # the mutant — the new key present with the old prompt_sha256
    # semantics — though the per-run pin above fails first.
    assert per_run[0][0] == per_run[1][0]
    assert per_run[0][1] != per_run[1][1]


async def test_run_window_replay_is_deterministic_across_runs(tmp_path):
    """The control the divergence test leans on: the same message id across
    runs renders the same request, so prompt_sha256 matches and input.txt's
    bytes match. If the envelope ever embeds per-run state (a timestamp, an
    output path), this fails — and the divergence test's attribution goes
    with it."""
    from harness.window_replay import run_window_replay

    db = await _make_db(tmp_path, BASIC_ROWS)
    await db.close()

    per_run = []
    for name in ("outA", "outB"):
        client = FakeClient()
        out = tmp_path / name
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
        meta = json.loads((out / "meta.json").read_text())
        per_run.append((meta["prompt_sha256"], (out / "input.txt").read_bytes()))

    assert per_run[0][0] == per_run[1][0]
    assert per_run[0][1] == per_run[1][1]


def test_main_fails_loud_on_missing_db(tmp_path, capsys):
    from harness.window_replay import main

    rc = main(["--db", str(tmp_path / "nope.db"), "--channel", CHANNEL,
               "--message-id", "14",
               "--instruction-file", str(tmp_path / "nope.md"),
               "--system-prompt-file", str(tmp_path / "nope.md")])
    assert rc == 1
    assert "db not found" in capsys.readouterr().err


def _cli_common(tmp_path):
    """A db, valid operator files, and a config that does NOT exist — the
    DB-side checks must fire before the config is read, so a config-first
    CLI would fail on the config instead of the named DB-side fault."""
    _make_db_sync(tmp_path / "snapshot.db", BASIC_ROWS)
    (tmp_path / "i.txt").write_text("instr")
    (tmp_path / "s.txt").write_text("IDENTITY\n\nREGISTER")
    return [
        "--db", str(tmp_path / "snapshot.db"),
        "--instruction-file", str(tmp_path / "i.txt"),
        "--system-prompt-file", str(tmp_path / "s.txt"),
        "--config", str(tmp_path / "no-such-config.yaml"),
    ]


def test_main_fails_loud_on_missing_channel(tmp_path, capsys):
    from harness.window_replay import main

    rc = main(["--channel", "nope:chan", "--message-id", "14"] + _cli_common(tmp_path))
    assert rc == 1
    err = capsys.readouterr().err
    assert "nope:chan" in err
    # The failure names the channels the db does hold.
    assert CHANNEL in err


def test_main_fails_loud_on_empty_window(tmp_path, capsys):
    from harness.window_replay import main

    rc = main(["--channel", CHANNEL, "--message-id", "5"] + _cli_common(tmp_path))
    assert rc == 1
    err = capsys.readouterr().err
    assert "no window rows" in err
    assert "message 5" in err


def test_main_names_held_ids_for_unknown_message_id(tmp_path, capsys):
    from harness.window_replay import main

    rc = main(["--channel", CHANNEL, "--message-id", "99"] + _cli_common(tmp_path))
    assert rc == 1
    err = capsys.readouterr().err
    # R8, asserted as whole phrases: the missing id, the held range's own
    # spelling — bare digit substrings would also pass on an echoed path.
    assert "message_id 99" in err
    assert "held _db_ids" in err
    assert "[12, 13, 14, 15]" in err
