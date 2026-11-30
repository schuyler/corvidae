"""fork_log: the content record of a fork (corvidae#1204)."""

from __future__ import annotations

import logging
from datetime import timedelta
from unittest.mock import MagicMock

import pytest
from corvidae_cognition.fork_log import (
    LABELS,
    ForkLog,
    prompt_sha256,
    question_sha256,
)

from tests.cognition.fork_log_store import close_log, open_log

pytestmark = pytest.mark.timeout(30)

MESSAGES = [
    {"role": "system", "content": "you are a test"},
    {"role": "user", "content": "hello"},
]


@pytest.fixture
async def log(tmp_path):
    log = await open_log(tmp_path / "sessions.db")
    await log.open()
    try:
        yield log
    finally:
        await close_log(log)


async def _row(log: ForkLog, fork_id: int):
    db = log.seed_db
    async with db.execute("SELECT * FROM fork_log WHERE id = ?", (fork_id,)) as cur:
        return await cur.fetchone()


async def test_record_writes_the_row_and_its_prompt_hash(log):
    fork_id = await log.record(
        stage="appraisal",
        channel_id="discord:1",
        messages=MESSAGES,
        instruction="is this fine?",
        verdict="ok",
    )
    row = await _row(log, fork_id)
    assert row["stage"] == "appraisal"
    assert row["channel_id"] == "discord:1"
    assert row["instruction"] == "is this fine?"
    assert row["verdict"] == "ok"
    assert bytes(row["prompt_sha256"]) == prompt_sha256(MESSAGES)


async def test_the_hash_follows_the_rendered_text(log):
    a = prompt_sha256(MESSAGES)
    b = prompt_sha256([*MESSAGES, {"role": "user", "content": "more"}])
    assert a != b
    # key order inside a message does not change what was sent
    assert prompt_sha256([{"content": "x", "role": "user"}]) == prompt_sha256(
        [{"role": "user", "content": "x"}]
    )


async def test_the_question_is_stored_with_its_hash(log):
    fork_id = await log.record(
        stage="appraisal",
        channel_id="discord:1",
        messages=MESSAGES,
        question="does this draft commit us to a date?",
    )
    row = await _row(log, fork_id)
    assert row["question_text"] == "does this draft commit us to a date?"
    assert bytes(row["question_sha256"]) == question_sha256(
        "does this draft commit us to a date?"
    )


async def test_no_question_leaves_no_hash(log):
    fork_id = await log.record(
        stage="critique", channel_id="discord:1", messages=MESSAGES
    )
    row = await _row(log, fork_id)
    assert row["question_sha256"] is None


async def test_findings_are_stored_typed(log):
    finding = {
        "lens": "provenance",
        "class": "provenance",
        "text": "the date has no source",
        "referent": "line 3",
        "cited_records": [],
    }
    fork_id = await log.record(
        stage="critique",
        channel_id="discord:1",
        messages=MESSAGES,
        findings=[finding],
    )
    row = await _row(log, fork_id)
    assert finding["text"] in row["findings_json"]
    assert '"class":"provenance"' in row["findings_json"]


async def test_the_system_prompt_is_stored_once_per_version(log):
    for _ in range(3):
        await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=MESSAGES,
            system_prompt="you are a test",
        )
    db = log.seed_db
    async with db.execute("SELECT count(*) AS n FROM fork_block") as cur:
        assert (await cur.fetchone())["n"] == 1


async def test_a_sampled_snapshot_round_trips(log):
    fork_id = await log.record(
        stage="appraisal",
        channel_id="discord:1",
        messages=MESSAGES,
        store_snapshot=True,
    )
    row = await _row(log, fork_id)
    stored = await log.read_block(row["snapshot_sha256"])
    assert stored is not None
    assert "hello" in stored


async def test_labels_are_the_terminal_set_only(log):
    fork_id = await log.record(
        stage="appraisal", channel_id="discord:1", messages=MESSAGES
    )
    await log.set_label(fork_id, "declined", reason="agent said no")
    row = await _row(log, fork_id)
    assert row["label"] == "declined"
    assert row["label_reason"] == "agent said no"
    assert LABELS == {"accepted", "declined", "superseded"}
    with pytest.raises(ValueError, match="unknown label"):
        await log.set_label(fork_id, "ignored")


async def test_counts_report_the_oldest_unlabeled_row(log):
    resolved = await log.record(
        stage="appraisal", channel_id="discord:1", messages=MESSAGES
    )
    await log.record(stage="appraisal", channel_id="discord:1", messages=MESSAGES)
    await log.set_label(resolved, "accepted")
    counts = {(r["label"]): r for r in await log.counts()}
    assert counts["accepted"]["n"] == 1
    assert counts["unlabeled"]["n"] == 1
    assert counts["unlabeled"]["oldest_unlabeled"] is not None


async def test_evict_drops_text_and_never_a_row(log):
    fork_ids = [
        await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=MESSAGES,
            system_prompt="you are a test" * 200,
            store_snapshot=True,
        )
        for _ in range(4)
    ]
    await log.set_label(fork_ids[0], "declined")
    before = await log.bytes_used()
    assert before > 0

    freed = await log.evict(max_bytes=before // 2)

    assert freed > 0
    assert await log.bytes_used() <= before // 2
    db = log.seed_db
    async with db.execute("SELECT count(*) AS n FROM fork_log") as cur:
        assert (await cur.fetchone())["n"] == 4
    row = await _row(log, fork_ids[0])
    assert row["label"] == "declined"
    assert bytes(row["prompt_sha256"]) == prompt_sha256(MESSAGES)


async def _fork(log, blocks, *, parent=None, appended=None):
    """One fork whose full block list is ``blocks``.

    Only the appended tail is stored; ``parent`` supplies the prefix.
    """
    from corvidae_cognition.fork_log import digest_of

    chain_from = 0 if parent is None else len(blocks) - (appended or 1)
    return await log.record(
        stage="appraisal",
        channel_id="discord:1",
        messages=blocks,
        digests=[digest_of(b) for b in blocks[chain_from:]] if parent else [
            digest_of(b) for b in blocks
        ],
        chain_parent=parent,
        chain_from=chain_from,
    )


B = [{"role": "user", "content": t} for t in "abcdefg"]


async def test_a_chain_resolves_to_the_full_block_list(log):
    from corvidae_cognition.fork_log import digest_of

    first = await _fork(log, B[:2])
    second = await _fork(log, B[:3], parent=first, appended=1)

    assert await log.resolve_chain(first) == [digest_of(b) for b in B[:2]]
    assert await log.resolve_chain(second) == [digest_of(b) for b in B[:3]]


async def test_a_window_reset_starts_a_new_chain(log):
    from corvidae_cognition.fork_log import digest_of

    first = await _fork(log, B[:2])
    after_reset = await _fork(log, B[2:4])
    later = await _fork(log, B[2:5], parent=after_reset, appended=1)

    assert await log.resolve_chain(after_reset) == [digest_of(b) for b in B[2:4]]
    assert await log.resolve_chain(later) == [digest_of(b) for b in B[2:5]]
    assert await log.resolve_chain(first) == [digest_of(b) for b in B[:2]]


async def test_an_evicted_ancestor_makes_its_descendants_unreconstructable(log):
    first = await _fork(log, B[:2])
    second = await _fork(log, B[:3], parent=first, appended=1)
    await log.mark_unreconstructable([first])

    assert await log.resolve_chain(second) is None
    assert await log.resolve_chain(first) is None


async def test_a_row_without_digests_cannot_claim_reconstructability(log):
    fork_id = await log.record(
        stage="appraisal", channel_id="discord:1", messages=MESSAGES
    )
    row = await _row(log, fork_id)
    assert row["reconstructable"] == 0
    assert await log.resolve_chain(fork_id) is None


async def test_a_wrong_chain_offset_is_refused(log):
    from corvidae_cognition.fork_log import digest_of

    first = await _fork(log, B[:2])
    with pytest.raises(ValueError, match="does not resolve"):
        await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=B[:3],
            digests=[digest_of(B[2])],
            chain_parent=first,
            chain_from=7,
        )


async def test_digests_that_do_not_describe_the_blocks_are_refused(log):
    from corvidae_cognition.fork_log import digest_of

    first = await _fork(log, B[:2])
    with pytest.raises(ValueError, match="do not describe"):
        await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=B[:3],
            digests=[digest_of("not the block")],
            chain_parent=first,
            chain_from=2,
        )


async def _blocks(log):
    db = log.seed_db
    async with db.execute(
        "SELECT sha256, length(text) AS n FROM fork_block ORDER BY created_at"
    ) as cur:
        return list(await cur.fetchall())


async def test_the_budget_counts_what_eviction_subtracts(log):
    # The budget is stated in stored bytes, independently of bytes_used(): if
    # the loop subtracts a different quantity from the one it measured, one
    # drop frees almost nothing and the loop deletes every block (reported by
    # Lex, 2026-11-23).
    for n in range(3):
        await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=MESSAGES,
            system_prompt=f"version {n}\n" + "a line of a system prompt\n" * 800,
        )
    blocks = await _blocks(log)
    assert len(blocks) == 3
    stored = sum(b["n"] for b in blocks)
    await log.evict(max_bytes=stored - 1)

    assert len(await _blocks(log)) == 2


async def test_only_the_rows_that_named_the_dropped_text_are_stranded(log):
    import os

    from corvidae_cognition.fork_log import digest_of

    ids = [
        await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=MESSAGES,
            digests=[digest_of(b) for b in MESSAGES],
            system_prompt=os.urandom(2048).hex(),
        )
        for _ in range(2)
    ]
    before = {b["sha256"] for b in await _blocks(log)}
    assert len(before) == 2
    await log.evict(max_bytes=sum(b["n"] for b in await _blocks(log)) - 1)

    after = {b["sha256"] for b in await _blocks(log)}
    assert len(after) == 1
    db = log.seed_db
    for fork_id in ids:
        async with db.execute(
            "SELECT system_sha256, reconstructable FROM fork_log WHERE id = ?",
            (fork_id,),
        ) as cur:
            row = await cur.fetchone()
        kept = row["system_sha256"] in after
        assert row["reconstructable"] == (1 if kept else 0)


async def test_a_row_names_the_system_text_it_used(log):
    fork_id = await log.record(
        stage="appraisal",
        channel_id="discord:1",
        messages=MESSAGES,
        system_prompt="you are a test",
    )
    row = await _row(log, fork_id)
    assert row["system_sha256"] is not None
    assert await log.read_block(row["system_sha256"]) == "you are a test"


async def test_the_whole_prompt_list_is_accepted_for_a_chained_row(log):
    from corvidae_cognition.fork_log import digest_of

    first = await _fork(log, B[:2])
    fork_id = await log.record(
        stage="appraisal",
        channel_id="discord:1",
        messages=B[:3],
        digests=[digest_of(b) for b in B[:3]],
        chain_parent=first,
        chain_from=2,
    )
    assert await log.resolve_chain(fork_id) == [digest_of(b) for b in B[:3]]
    db = log.seed_db
    async with db.execute(
        "SELECT count(*) AS n FROM fork_digest WHERE fork_id = ?", (fork_id,)
    ) as cur:
        assert (await cur.fetchone())["n"] == 1  # the tail only, not the prompt


async def test_a_wrong_length_says_length_not_content(log):
    from corvidae_cognition.fork_log import digest_of

    first = await _fork(log, B[:2])
    with pytest.raises(ValueError, match="wrong length"):
        await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=B[:4],
            digests=[digest_of(B[3])],
            chain_parent=first,
            chain_from=2,
        )


async def test_a_table_from_an_older_build_gains_the_new_columns(tmp_path):
    """CREATE TABLE IF NOT EXISTS does nothing to an existing table (corvidae#1204)."""
    import aiosqlite

    path = str(tmp_path / "old.db")
    db = await aiosqlite.connect(path)
    await db.execute(
        "CREATE TABLE fork_log (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " ts REAL NOT NULL, stage TEXT NOT NULL, channel_id TEXT NOT NULL,"
        " prompt_sha256 BLOB NOT NULL)"
    )
    await db.commit()
    await db.close()

    from corvidae_cognition.fork_log import digest_of

    log = await open_log(path)
    await log.open()
    try:
        fork_id = await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=MESSAGES,
            digests=[digest_of(b) for b in MESSAGES],
            point="after-send",
        )
        row = await _row(log, fork_id)
        assert row["point"] == "after-send"
    finally:
        await close_log(log)


async def test_a_refused_record_releases_the_write_lock(log, tmp_path):
    """A record refused after its INSERT rolls back instead of holding the lock (#1211).

    The refusal comes from ``_check_digests``, which runs after the fork row's
    INSERT has opened a write transaction. Left open, that transaction holds
    the database's write lock until this connection's next commit, so every
    other writer on the file -- the conversation log included -- fails with
    ``database is locked`` in the meantime.
    """
    import sqlite3

    from corvidae_cognition.fork_log import digest_of

    first = await _fork(log, B[:2])
    with pytest.raises(ValueError, match="does not resolve"):
        await log.record(
            stage="appraisal",
            channel_id="discord:1",
            messages=B[:3],
            digests=[digest_of(B[2])],
            chain_parent=first,
            chain_from=7,
        )
    # Another connection can take the write lock at once, without waiting.
    other = sqlite3.connect(str(tmp_path / "sessions.db"), timeout=0)
    try:
        other.execute("BEGIN IMMEDIATE")
        other.rollback()
    finally:
        other.close()
    # The refused row is gone for good: the next successful record's commit
    # must not carry it into the table.
    await _fork(log, B[:2])
    db = log.seed_db
    async with db.execute("SELECT count(*) FROM fork_log") as cur:
        (count,) = await cur.fetchone()
    assert count == 2


@pytest.mark.parametrize("bad_yields,good_yields", [(0, 0), (0, 3), (3, 0)])
async def test_a_refused_record_does_not_discard_a_concurrent_one(
    log, bad_yields, good_yields
):
    """A refused record's rollback covers only its own rows (#1211).

    Records share one connection and ``_check_digests`` awaits a read, so a
    second record can INSERT while the first is being refused. The rollback
    must not take that row with it while its caller is told it succeeded.
    """
    import asyncio

    from corvidae_cognition.fork_log import digest_of

    first = await _fork(log, B[:2])

    async def refused():
        for _ in range(bad_yields):
            await asyncio.sleep(0)
        with pytest.raises(ValueError, match="does not resolve"):
            await log.record(
                stage="appraisal",
                channel_id="discord:1",
                messages=B[:3],
                digests=[digest_of(B[2])],
                chain_parent=first,
                chain_from=7,
            )

    async def valid():
        for _ in range(good_yields):
            await asyncio.sleep(0)
        return await log.record(
            stage="appraisal",
            channel_id="discord:2",
            messages=B[:4],
            digests=[digest_of(b) for b in B[2:4]],
            chain_parent=first,
            chain_from=2,
        )

    _, fork_id = await asyncio.gather(refused(), valid())
    assert await _row(log, fork_id) is not None


async def test_a_failed_block_count_repair_does_not_fail_open(tmp_path, caplog, monkeypatch):
    """The repair is its own unit: its failure warns and open still succeeds (#1211)."""

    # The repair raises as a revoked or failed unit would.
    def broken(cur) -> None:
        raise RuntimeError("repair stalled")

    monkeypatch.setattr(ForkLog, "_repair_block_counts", staticmethod(broken))
    log = await open_log(tmp_path / "sessions.db")
    try:
        with caplog.at_level("WARNING", logger="corvidae.fork_log"):
            await log.open()
        # The warning names fork_log and says when the repair is retried.
        assert any(
            "fork_log" in r.getMessage() and "next open" in r.getMessage()
            for r in caplog.records
        )
        # The log is usable: the schema unit had already committed.
        assert await _fork(log, B[:2])
    finally:
        await close_log(log)


@pytest.mark.parametrize(
    "bad", [float("nan"), -5, timedelta(milliseconds=4), 2**63]
)
async def test_a_span_that_is_not_a_duration_stores_null(tmp_path, bad, caplog):
    """corvidae#1204: NULL for a value no reader can average, and say so in the log.

    NaN has no SQLite representation and lands as NULL anyway, so the silent
    version of this bug is a fork that measured 30ms and reads back untimed.
    A negative span is worse than NULL: it survives into goal #260's per-lens mean.
    An int above the rowid width never gets that far — sqlite3 raises at bind
    time and takes the row with it — so it is refused here instead.
    Both must keep the row, and both must be loud — NULL already means "no
    timing here", so a discarded value has to announce itself or a broken
    producer hides behind an honest NULL.
    """
    from types import SimpleNamespace

    from corvidae_cognition.fork_log import ForkRecorder

    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-bad", conversation=None)
        result = SimpleNamespace(
            text="VERDICT", latency_ms=bad,
            usage={"prompt_tokens": 1, "completion_tokens": 1},
        )
        fork_id = await recorder.record(
            channel=channel, stage="critique", point="lens",
            blocks=[{"role": "user", "content": "go"}], instruction="i",
            result=result, lens_id="retention",
        )
        assert fork_id is not None, "a bad latency lost the whole fork row"
        cur = await log.seed_db.execute(
            "SELECT latency_ms IS NULL AS is_null, verdict FROM fork_log WHERE id = ?",
            (fork_id,),
        )
        row = await cur.fetchone()
        assert row["verdict"] == "VERDICT"
        assert row["is_null"] == 1, f"{bad!r} was stored as a duration"
        warned = [r for r in caplog.records
                if "not a duration" in r.getMessage()
                and r.levelno >= logging.WARNING and "fork_log" in r.name]
        assert warned, f"{bad!r} became NULL silently"
    finally:
        await close_log(log)


async def test_a_mock_latency_does_not_lose_the_row(tmp_path, caplog):
    """corvidae#1204: a stub result's Mock latency must not lose the row.

    The recorder exists so a corpus hole never changes what a fork returned, and
    the subtler version of that hole is losing the *row* over one bad field:
    sqlite3 rejects a Mock, so an unguarded pass-through drops the verdict, the
    prompt digest and the chain with it. NULL latency plus a kept row is the
    honest outcome — the corpus says "no timing here", not "no fork happened".
    """
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from corvidae_cognition.fork_log import ForkRecorder

    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-mock", conversation=None)
        # The other fields are real: the point is one bad field, which is what
        # a stub that only scripts `latency_ms` hands the recorder. The counts
        # ride in the usage envelope, where a real result keeps them (#1387).
        result = SimpleNamespace(
            text="VERDICT-TEXT", latency_ms=MagicMock(),
            usage={"prompt_tokens": 3, "completion_tokens": 2},
        )
        fork_id = await recorder.record(
            channel=channel, stage="critique", point="lens",
            blocks=[{"role": "user", "content": "go"}], instruction="i",
            result=result, lens_id="predictive",
        )
        assert fork_id is not None, "a Mock latency lost the whole fork row"
        cur = await log.seed_db.execute(
            "SELECT latency_ms IS NULL AS is_null, verdict FROM fork_log WHERE id = ?",
            (fork_id,),
        )
        row = await cur.fetchone()
        assert row["verdict"] == "VERDICT-TEXT", "the row survived but not its content"
        assert row["is_null"] == 1
        # The bullet this case exists for: a discarded value is loud, so a broken
        # producer cannot hide behind the same NULL an untimed fork writes.
        warned = [r for r in caplog.records
                if "not a duration" in r.getMessage()
                and r.levelno >= logging.WARNING and "fork_log" in r.name]
        assert warned, "a Mock latency became NULL silently"
    finally:
        await close_log(log)


async def test_an_untimed_fork_is_null_and_silent(tmp_path, caplog):
    """corvidae#1204: no timing at all is the quiet NULL, and stays quiet.

    The guard logs when it discards a value, because NULL otherwise means two
    things: "this fork was never timed" and "a producer handed me junk". The
    second is loud and the first must not be — a suite that only ever checked
    the loud half would pass a guard that warned on every NULL, which is how a
    warning turns into noise nobody reads.
    """
    from types import SimpleNamespace

    from corvidae_cognition import fork_log as fork_log_module
    from corvidae_cognition.fork_log import ForkRecorder
    from corvidae_cognition.fork_log import logger as guard_logger

    # Arm before the call, not before the assertion: the capture filters at emit
    # time, so a level raised after `record()` returned cannot see a record the
    # guard made during it. It gets armed on both names the guard's module could
    # emit under -- its logger is `corvidae.fork_log` (`fork_log.py:36`), while a
    # `getLogger(__name__)` would use the module's own
    # `corvidae_cognition.fork_log` -- and the names are read back from those
    # same objects, so arm and filter cannot drift apart. Raising a level also
    # lifts pytest's capture handler, so this sets the width of the capture.
    watched = (guard_logger.name, fork_log_module.__name__)
    for name in watched:
        caplog.set_level(logging.DEBUG, logger=name)
    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-untimed", conversation=None)
        # Probe as close to the call as possible: a DEBUG record from the
        # guard's own logger, emitted just before `record()` and asserted just
        # after it. A capture that is not really armed for this logger at DEBUG
        # loses this record, so the case goes red instead of calling an empty
        # capture a quiet guard -- and the window in which something could
        # disarm the path in between is one call rather than a whole setup.
        control = "fork_log capture-control: a DEBUG record the case emitted"
        probe_start = len(caplog.records)  # this record is at probe_start
        guard_logger.debug(control)
        # Everything the guard emits from here on is a finding; taking the
        # length after the probe counts the probe itself out.
        call_start = len(caplog.records)
        fork_id = await recorder.record(
            channel=channel, stage="critique", point="lens",
            blocks=[{"role": "user", "content": "go"}], instruction="i",
            result=SimpleNamespace(
                text="VERDICT",
                usage={"prompt_tokens": 1, "completion_tokens": 1},
            ),
            lens_id="alignment",
        )
        # Ask about the capture first: an unarmed capture is the finding, and it
        # should not hide behind a lost row or a column failure. The probe is
        # read from `probe_start` onward, so a record with the same text from
        # earlier in the session cannot stand in for the one this call emitted,
        # and it is pinned to DEBUG, so raising the arm and the probe together
        # cannot quietly leave the silence check blind.
        probe_window = caplog.records[probe_start:call_start]
        probe_seen = [(r.name, r.levelno) for r in probe_window if control in r.getMessage()]
        assert any(
            control in r.getMessage()
            and r.levelno == logging.DEBUG
            and r.name == guard_logger.name
            for r in probe_window
        ), (
            f"the capture had no DEBUG record from {guard_logger.name!r} holding the probe "
            f"text in the window [{probe_start}:{call_start}) where the probe was emitted "
            "(an empty list means nothing from that window reached the capture; a non-empty "
            f"one means a different level or name): {probe_seen!r}"
        )
        assert fork_id is not None, "an untimed fork lost its row"
        cur = await log.seed_db.execute(
            "SELECT latency_ms IS NULL AS is_null FROM fork_log WHERE id = ?", (fork_id,)
        )
        row = await cur.fetchone()
        assert row["is_null"] == 1, "a result with no latency wrote something else"
        # Silence, scoped by logger name rather than by message phrase: anything
        # either watched name (or a child of it) emits during the call is an
        # untimed fork announcing itself. Name-scoping is what makes this the
        # case's real claim -- a reworded discard message would dodge a phrase
        # filter, and an unrelated DEBUG record would trip one by accident.
        def _watched(name: str) -> bool:
            return any(name == w or name.startswith(w + ".") for w in watched)

        from_guard = [r for r in caplog.records[call_start:] if _watched(r.name)]
        assert not from_guard, (
            "the untimed path logged through a watched logger: "
            f"{[(r.name, r.levelno, r.getMessage()) for r in from_guard]!r}"
        )
        # The phrase check stays as the wider net for a discard complaint that
        # arrives under some other name, still bounded to the call's window.
        # Renaming the guard's message would need this line updated in step.
        warned = [r for r in caplog.records[call_start:] if "not a duration" in r.getMessage()]
        assert not warned, (
            "an untimed fork had discard(s) logged: "
            f"{[(r.name, r.levelno, r.getMessage()) for r in warned]!r}"
        )
    finally:
        await close_log(log)


async def test_a_measured_zero_stays_a_zero(tmp_path):
    """corvidae#1204: a sub-millisecond fork writes 0, and 0 is not NULL.

    The column is nullable, so a coalesce anywhere in the write path — a
    well-meaning `latency_ms or None` — would fold "measured, faster than the
    clock resolves" into "never measured", and goal #260's average would quietly
    drop the cheapest forks, which is the population whose cost matters most.
    """
    from types import SimpleNamespace

    from corvidae_cognition.fork_log import ForkRecorder

    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-zero", conversation=None)
        fork_id = await recorder.record(
            channel=channel, stage="consolidation", point=None,
            blocks=[{"role": "user", "content": "go"}], instruction="i",
            result=SimpleNamespace(text="t", latency_ms=0),
        )
        assert fork_id is not None
        cur = await log.seed_db.execute(
            "SELECT latency_ms IS NULL AS is_null, latency_ms FROM fork_log WHERE id = ?",
            (fork_id,),
        )
        row = await cur.fetchone()
        assert row["is_null"] == 0, "a measured 0 was stored as NULL"
        assert row["latency_ms"] == 0
    finally:
        await close_log(log)


async def test_the_recorder_stores_the_results_latency(tmp_path):
    """corvidae#1204: result.latency_ms lands in the row — the adapter must not drop it.

    Completed forks now carry latency on the result; this corpus is the only
    durable home anyone reads for per-stage cost, so pass-through is the whole
    meaning of the field — a row with NULL latency is a lost measurement.
    """
    from types import SimpleNamespace

    from corvidae_cognition.fork_log import ForkRecorder

    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-lat", conversation=None)
        fork_id = await recorder.record(
            channel=channel, stage="critique", point="lens",
            blocks=[{"role": "user", "content": "check"}],
            instruction="i",
            result=SimpleNamespace(
                text="t", latency_ms=42,
                usage={"prompt_tokens": 3, "completion_tokens": 2},
            ),
        )
        assert fork_id is not None
        cur = await log.seed_db.execute(
            "SELECT latency_ms FROM fork_log WHERE id = ?", (fork_id,)
        )
        row = await cur.fetchone()
        assert row["latency_ms"] == 42
    finally:
        await close_log(log)


async def test_a_result_without_latency_leaves_the_column_null(tmp_path):
    """The contract the adapter comment states, pinned: absent field, not a crash.

    Older fakes and any future result shape without latency must record
    normally with an honest NULL — a TypeError here would take the corpus
    down with it.
    """
    from types import SimpleNamespace

    from corvidae_cognition.fork_log import ForkRecorder

    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-null", conversation=None)
        fork_id = await recorder.record(
            channel=channel, stage="critique", point="lens",
            blocks=[{"role": "user", "content": "check"}],
            instruction="i",
            result=SimpleNamespace(text="t"),
        )
        assert fork_id is not None
        cur = await log.seed_db.execute(
            "SELECT latency_ms FROM fork_log WHERE id = ?", (fork_id,)
        )
        row = await cur.fetchone()
        assert row["latency_ms"] is None
    finally:
        await close_log(log)


async def test_the_token_counts_come_from_the_usage_envelope(tmp_path):
    """A real result carries `usage`; the attributes the old code read never existed (#1387).

    `ForkResult` has `usage`, not `prompt_tokens`/`completion_tokens`, so the
    columns were NULL on every production row while the suite's fakes defined
    the attributes and kept it green. This drives the real class.
    """
    from types import SimpleNamespace

    from corvidae_cognition.fork_log import ForkRecorder

    from corvidae.fork import ForkResult

    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-tokens", conversation=None)
        fork_id = await recorder.record(
            channel=channel, stage="critique", point="lens",
            blocks=[{"role": "user", "content": "check"}],
            instruction="i",
            result=ForkResult(
                text="t", message={},
                usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            ),
        )
        assert fork_id is not None
        cur = await log.seed_db.execute(
            "SELECT prompt_tokens, completion_tokens, cached_tokens FROM fork_log WHERE id = ?",
            (fork_id,),
        )
        row = await cur.fetchone()
        assert (row["prompt_tokens"], row["completion_tokens"]) == (11, 7)
        # Which key carries the cached count is the owner's ruling (#1387), so
        # the column stays NULL rather than this branch picking one.
        assert row["cached_tokens"] is None
    finally:
        await close_log(log)


async def test_a_result_without_usage_leaves_the_token_columns_null(tmp_path):
    """No envelope, no counts — and the row is still written."""
    from types import SimpleNamespace

    from corvidae_cognition.fork_log import ForkRecorder

    from corvidae.fork import ForkResult

    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-nousage", conversation=None)
        fork_id = await recorder.record(
            channel=channel, stage="critique", point="lens",
            blocks=[{"role": "user", "content": "check"}],
            instruction="i",
            result=ForkResult(text="t", message={}),
        )
        assert fork_id is not None
        cur = await log.seed_db.execute(
            "SELECT prompt_tokens IS NULL AS p, completion_tokens IS NULL AS c"
            " FROM fork_log WHERE id = ?",
            (fork_id,),
        )
        row = await cur.fetchone()
        assert (row["p"], row["c"]) == (1, 1)
    finally:
        await close_log(log)


@pytest.mark.parametrize("bad", [MagicMock(), "11", 11.5, True, -1, 2**63])
async def test_a_count_that_cannot_be_stored_becomes_null_not_a_lost_row(
    tmp_path, bad, caplog
):
    """A broken producer must not cost the row (#1387).

    The envelope is where a real result keeps its counts, so a Mock or a string
    there is one bad field on an otherwise good fork — the same shape the
    latency guard covers. NULL is what an absent count means, so the rejection
    is loud.
    """
    from types import SimpleNamespace

    from corvidae_cognition.fork_log import ForkRecorder

    from corvidae.fork import ForkResult

    log = await open_log(tmp_path / "sessions.db")
    try:
        recorder = ForkRecorder(log._persistence)
        channel = SimpleNamespace(id="c-badcount", conversation=None)
        with caplog.at_level(logging.WARNING, logger="corvidae.fork_log"):
            fork_id = await recorder.record(
                channel=channel, stage="critique", point="lens",
                blocks=[{"role": "user", "content": "go"}],
                instruction="i",
                result=ForkResult(
                    text="VERDICT-TEXT",
                    message={},
                    usage={"prompt_tokens": bad, "completion_tokens": 2},
                ),
            )
        assert fork_id is not None, "one unusable count lost the whole fork row"
        cur = await log.seed_db.execute(
            "SELECT prompt_tokens IS NULL AS p, completion_tokens, verdict"
            " FROM fork_log WHERE id = ?",
            (fork_id,),
        )
        row = await cur.fetchone()
        assert row["p"] == 1, f"{bad!r} was stored as a count"
        assert row["completion_tokens"] == 2, "the good count went missing with it"
        assert row["verdict"] == "VERDICT-TEXT"
        assert any(
            "token count" in r.getMessage() and r.levelno >= logging.WARNING
            for r in caplog.records
        ), "a rejected count became NULL silently"
    finally:
        await close_log(log)
