"""fork_log: the content record of a fork (corvidae#1204)."""

from __future__ import annotations

import zlib

import pytest
from _optional_extras import optional_extra

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.fork_log import (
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


async def _block_text(log: ForkLog, sha: str) -> str:
    async with log.seed_db.execute(
        "SELECT text FROM fork_block WHERE sha256 = ?", (sha,)
    ) as cur:
        return zlib.decompress((await cur.fetchone())["text"]).decode()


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
    assert "hello" in await _block_text(log, row["snapshot_sha256"])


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


async def test_a_row_names_the_system_text_it_used(log):
    fork_id = await log.record(
        stage="appraisal",
        channel_id="discord:1",
        messages=MESSAGES,
        system_prompt="you are a test",
    )
    row = await _row(log, fork_id)
    assert row["system_sha256"] is not None
    assert await _block_text(log, row["system_sha256"]) == "you are a test"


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
