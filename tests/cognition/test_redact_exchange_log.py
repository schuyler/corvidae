"""`corvidae redact` reaches exchange_log (#160).

The scrub is cognition's: outcome_log owns exchange_log and registers its
scrubber under the ``corvidae.redact`` entry-point group, which the kernel
redact CLI runs after tombstoning. These tests go through the real entry
point.

exchange_log holds text copied out of the conversation in
``appraisal.stage2.past_claims`` (claims quoted from the reply, plus search
phrases built from them). Redacting message X in channel C must scrub
past_claims on the exchange that owns X (in C, the largest
message_rowid <= X), keeping the number of claims and queries, and the
detail text in that exchange's outcomes.
"""

import asyncio
import json
import logging
import time

from _optional_extras import optional_extra
from click.testing import CliRunner

from corvidae.commands.redact import (
    redact_command,
    redact_memory_id,
    redact_messages,
)

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.outcome_log import redact_exchange_log

# exchange_log as daemons before #1179 created it. Nothing creates the table
# any more; its rows stay in old databases as history, and this scrubber
# still reaches them.
EXCHANGE_LOG_DDL = """
CREATE TABLE IF NOT EXISTS exchange_log (
    trace_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL,
    origin TEXT,
    message_rowid INTEGER,
    created_at REAL NOT NULL,
    retrieval_top_score REAL,
    retrieval_top_similarity REAL,
    retrieval_hit_count INTEGER,
    probe_score REAL,
    appraisal TEXT,
    outcomes TEXT
)
"""

from cognition.test_redact_cascade import insert_memory, insert_message, make_full_db

CLAIMS = [
    {"claim": "The kestrel nests at Brannan Street", "queries": ["kestrel Brannan", "nest"]},
    {"claim": "Zebulon owes 40 dollars", "queries": ["Zebulon 40"]},
]


async def _add_exchange(
    db, trace_id: str, channel_id: str, message_rowid: int,
    *, claims=CLAIMS,
) -> None:
    """Insert an exchange_log row with stage-2 claims."""
    appraisal = {
        "stage1": {"score": 0.4},
        "stage2": {"valence": 0.1, "correction": False, "past_claims": claims},
    }
    await db.execute(
        "INSERT INTO exchange_log (trace_id, channel_id, origin, message_rowid, "
        "created_at, appraisal) VALUES (?, ?, ?, ?, ?, ?)",
        (trace_id, channel_id, "user", message_rowid, time.time(),
         json.dumps(appraisal)),
    )
    await db.commit()


async def _row(db, trace_id: str) -> dict:
    """Return the appraisal dict for an exchange."""
    async with db.execute(
        "SELECT appraisal FROM exchange_log WHERE trace_id = ?",
        (trace_id,),
    ) as cursor:
        (appraisal,) = await cursor.fetchone()
    return json.loads(appraisal)


def _assert_scrubbed(appraisal: dict) -> None:
    """past_claims keep their shape and counts but none of the original words."""
    claims = appraisal["stage2"]["past_claims"]
    assert [len(c["queries"]) for c in claims] == [len(c["queries"]) for c in CLAIMS]
    text = json.dumps(claims)
    for word in ("kestrel", "Brannan", "Zebulon", "40"):
        assert word not in text, text
    assert all("redacted" in c["claim"] for c in claims), claims
    assert all("redacted" in q for c in claims for q in c["queries"]), claims
    # Other appraisal fields are untouched.
    assert appraisal["stage1"] == {"score": 0.4}
    assert appraisal["stage2"]["valence"] == 0.1
    assert appraisal["stage2"]["correction"] is False


async def _db_with_dialog(path: str | None = None):
    """A full DB with exchange_log: a two-exchange dialog on irc:#a, with an
    irc:#b exchange interleaved before t2's reply (message_log ids are
    global), and a later one on irc:#b. Returns (db, ids)."""
    db = await make_full_db(path)
    await db.execute(EXCHANGE_LOG_DDL)
    await db.commit()
    ids = {}
    ids["u1"] = await insert_message(db, "irc:#a", "user", "where does the kestrel nest")
    ids["a1"] = await insert_message(db, "irc:#a", "assistant", "Brannan Street")
    ids["u2"] = await insert_message(db, "irc:#a", "user", "thanks")
    ids["bx"] = await insert_message(db, "irc:#b", "user", "meanwhile")
    ids["a2"] = await insert_message(db, "irc:#a", "assistant", "any time")
    ids["b1"] = await insert_message(db, "irc:#b", "user", "unrelated")
    await _add_exchange(db, "t1", "irc:#a", ids["u1"])
    await _add_exchange(db, "t2", "irc:#a", ids["u2"])
    await _add_exchange(db, "tx", "irc:#b", ids["bx"])
    await _add_exchange(db, "tb", "irc:#b", ids["b1"])
    return db, ids


class TestPastClaims:
    async def test_redacting_user_message_scrubs_its_exchange(self):
        db, ids = await _db_with_dialog()
        try:
            await redact_messages(db, [ids["u1"]])
            appraisal = await _row(db, "t1")
            _assert_scrubbed(appraisal)
            # The later exchange's claims are its own reply's, not X's.
            later = await _row(db, "t2")
            assert later["stage2"]["past_claims"] == CLAIMS
        finally:
            await db.close()

    async def test_redacting_reply_scrubs_owning_exchange_only(self):
        db, ids = await _db_with_dialog()
        try:
            # a2 is the reply in t2's exchange; t1 is earlier and untouched.
            # tx (irc:#b) sits between u2 and a2 by id but owns nothing in #a.
            await redact_messages(db, [ids["a2"]])
            appraisal = await _row(db, "t2")
            _assert_scrubbed(appraisal)
            earlier = await _row(db, "t1")
            assert earlier["stage2"]["past_claims"] == CLAIMS
            foreign = await _row(db, "tx")
            assert foreign["stage2"]["past_claims"] == CLAIMS
        finally:
            await db.close()


class TestCorruptAppraisalRow:
    """#311: a corrupt appraisal value must not abort the redact cascade.

    The scrubber decodes the appraisal column of every owning exchange; a
    corrupt value (only reachable by out-of-band writes — the daemon's
    writers always produce valid JSON) skips with a WARNING naming the
    trace id, channel and remedy, and the other exchanges still scrub.
    """

    async def test_corrupt_row_skipped_valid_rows_scrubbed(self, caplog):
        db, ids = await _db_with_dialog()
        try:
            await db.execute(
                "UPDATE exchange_log SET appraisal = 'not json{' "
                "WHERE trace_id = 't1'"
            )
            await db.commit()
            with caplog.at_level(
                logging.WARNING, logger="corvidae.outcome_log"
            ):
                # Two owners: the corrupt t1 and the valid t2, so the
                # cascade has a valid row to continue onto after a corrupt
                # one (a break instead of continue would leave t2 unscrubbed).
                result = await redact_messages(db, [ids["u1"], ids["u2"]])
            # Only t2 changes: t1's corrupt appraisal is skipped.
            assert result["scrubbed"]["exchange_log"] == 1
            async with db.execute(
                "SELECT appraisal FROM exchange_log WHERE trace_id = 't1'"
            ) as cursor:
                assert (await cursor.fetchone())[0] == "not json{"
            t2_claims = (await _row(db, "t2"))["stage2"]["past_claims"]
            assert all("redacted" in c["claim"] for c in t2_claims), t2_claims
            for word in ("kestrel", "Brannan", "Zebulon", "40"):
                assert word not in json.dumps(t2_claims), t2_claims
            warnings = [
                r.getMessage() for r in caplog.records
                if r.name == "corvidae.outcome_log"
                and r.levelno >= logging.WARNING
            ]
            assert len(warnings) == 1, warnings
            assert "t1" in warnings[0], warnings[0]
            assert "irc:#a" in warnings[0], warnings[0]
            assert "inspect or correct" in warnings[0], warnings[0]
        finally:
            await db.close()

    async def test_invalid_utf8_appraisal_row_skipped_valid_rows_scrubbed(
        self, caplog
    ):
        db, ids = await _db_with_dialog()
        try:
            # Valid TEXT to sqlite, but refuses to decode as UTF-8: without
            # CAST(appraisal AS BLOB) the fetch raises and aborts the cascade.
            await db.execute(
                "UPDATE exchange_log "
                "SET appraisal = CAST(x'7b22737461676531223a80ff7d' AS TEXT) "
                "WHERE trace_id = 't1'"
            )
            await db.commit()
            with caplog.at_level(
                logging.WARNING, logger="corvidae.outcome_log"
            ):
                result = await redact_messages(db, [ids["u1"], ids["u2"]])
            # Only t2 changes: t1's undecodable appraisal is skipped.
            assert result["scrubbed"]["exchange_log"] == 1
            t2_claims = (await _row(db, "t2"))["stage2"]["past_claims"]
            assert all("redacted" in c["claim"] for c in t2_claims), t2_claims
            warnings = [
                r.getMessage() for r in caplog.records
                if r.name == "corvidae.outcome_log"
                and r.levelno >= logging.WARNING
            ]
            assert len(warnings) == 1, warnings
            assert "t1" in warnings[0], warnings[0]
            assert "inspect or correct" in warnings[0], warnings[0]
        finally:
            await db.close()


class TestFormsAndReporting:
    async def test_memory_form_scrubs_exchange_log(self):
        db, ids = await _db_with_dialog()
        try:
            mem_id = await insert_memory(db, "irc:#a", "kestrel nest", ids["u1"], ids["a1"])
            await redact_memory_id(db, mem_id)
            _assert_scrubbed(await _row(db, "t1"))
        finally:
            await db.close()

    async def test_memory_form_dry_run_counts_exchanges(self):
        db, ids = await _db_with_dialog()
        try:
            mem_id = await insert_memory(db, "irc:#a", "kestrel nest", ids["u1"], ids["a1"])
            result = await redact_memory_id(db, mem_id, dry_run=True)
            # Only t1's claims would change.
            assert result["scrubbed"]["exchange_log"] == 1
            appraisal = await _row(db, "t1")
            assert appraisal["stage2"]["past_claims"] == CLAIMS
        finally:
            await db.close()

    async def test_dry_run_counts_and_writes_nothing(self):
        db, ids = await _db_with_dialog()
        try:
            result = await redact_messages(db, [ids["u1"]], dry_run=True)
            # Only t1's claims would change.
            assert result["scrubbed"]["exchange_log"] == 1
            appraisal = await _row(db, "t1")
            assert appraisal["stage2"]["past_claims"] == CLAIMS
        finally:
            await db.close()

    async def test_result_counts_changed_exchanges(self):
        db, ids = await _db_with_dialog()
        try:
            result = await redact_messages(db, [ids["u1"]])
            assert result["scrubbed"]["exchange_log"] == 1
        finally:
            await db.close()

    def test_cli_reports_exchange_log_rows(self, tmp_path):
        path = str(tmp_path / "s.db")

        async def build() -> int:
            db, ids = await _db_with_dialog(path)
            await db.close()
            return ids["u1"]

        u1 = asyncio.run(build())
        result = CliRunner().invoke(
            redact_command, ["--db", path, "message", str(u1)]
        )
        assert result.exit_code == 0, result.output
        assert "1 exchange_log rows" in result.output, result.output

    async def test_scrub_is_committed(self, tmp_path):
        """The scrubber commits its own writes: the CLI closes the connection
        after the scrubbers run, and a later scrubber's commit can't be relied
        on to persist them. Called directly, so no other scrubber commits."""
        path = str(tmp_path / "s.db")

        # Scrub u1's exchange on a file-backed DB, then close without committing.
        db, ids = await _db_with_dialog(path)
        await redact_exchange_log(db, "irc:#a", [ids["u1"]], False, "[redacted]")
        await db.close()

        # A fresh connection sees t1's claims tombstoned.
        db = await make_full_db(path)
        try:
            _assert_scrubbed(await _row(db, "t1"))
        finally:
            await db.close()

    def test_cli_range_form_reports_exchange_log_rows(self, tmp_path):
        path = str(tmp_path / "s.db")

        async def build() -> tuple[int, int]:
            db, ids = await _db_with_dialog(path)
            await db.close()
            return ids["u1"], ids["a1"]

        start, end = asyncio.run(build())
        result = CliRunner().invoke(
            redact_command, ["--db", path, "range", str(start), str(end)]
        )
        assert result.exit_code == 0, result.output
        assert "1 exchange_log rows" in result.output, result.output

    def test_cli_memory_form_reports_exchange_log_rows(self, tmp_path):
        path = str(tmp_path / "s.db")

        async def build() -> int:
            db, ids = await _db_with_dialog(path)
            mem_id = await insert_memory(db, "irc:#a", "kestrel nest", ids["u1"], ids["a1"])
            await db.close()
            return mem_id

        mem_id = asyncio.run(build())
        result = CliRunner().invoke(
            redact_command, ["--db", path, "memory", str(mem_id)]
        )
        assert result.exit_code == 0, result.output
        assert "1 exchange_log rows" in result.output, result.output


class TestOutcomesDetail:
    """#503: redact must reach outcomes.detail text (docs/redaction.md)."""

    OUTCOMES = {
        "provenance": {
            "claims": 2,
            "candidates": 3,
            "supported": 1,
            "objections": 2,
            "detail": [
                {"claim": "The kestrel nests at Brannan Street",
                 "objection": "No source cited for this claim",
                 "lens": "sourcing"},
                {"claim": "Zebulon owes 40 dollars",
                 "objection": "This is a rumor, not a fact",
                 "lens": "verifiability"},
            ],
        },
    }

    async def _set_outcomes(
        self, db, trace_id: str, outcomes: dict | None,
    ) -> None:
        """Set the outcomes column on an existing exchange."""
        await db.execute(
            "UPDATE exchange_log SET outcomes = ? WHERE trace_id = ?",
            (None if outcomes is None else json.dumps(outcomes), trace_id),
        )
        await db.commit()

    async def _outcomes_row(self, db, trace_id: str) -> dict | None:
        """Return the outcomes dict for an exchange."""
        async with db.execute(
            "SELECT outcomes FROM exchange_log WHERE trace_id = ?",
            (trace_id,),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None or row[0] is None:
            return None
        return json.loads(row[0])

    async def test_redact_scrubs_outcomes_detail(self):
        db, ids = await _db_with_dialog()
        try:
            await self._set_outcomes(db, "t1", self.OUTCOMES)
            await redact_messages(db, [ids["u1"]])
            outcomes = await self._outcomes_row(db, "t1")
            detail = outcomes["provenance"]["detail"]
            # Text is tombstoned
            assert all("redacted" in e["claim"] for e in detail), detail
            assert all("redacted" in e["objection"] for e in detail), detail
            # Original words are gone
            text = json.dumps(detail)
            for word in ("kestrel", "Brannan", "Zebulon", "40"):
                assert word not in text, text
            # Structure is preserved: counts, lens names
            assert outcomes["provenance"]["claims"] == 2
            assert outcomes["provenance"]["objections"] == 2
            assert [e["lens"] for e in detail] == ["sourcing", "verifiability"]
        finally:
            await db.close()

    async def test_redact_does_not_touch_outcomes_without_detail(self):
        db, ids = await _db_with_dialog()
        try:
            # Outcomes without a detail field (count-only run)
            outcomes = {"provenance": {"claims": 0, "objections": 0}}
            await self._set_outcomes(db, "t1", outcomes)
            await redact_messages(db, [ids["u1"]])
            result = await self._outcomes_row(db, "t1")
            assert result == outcomes, result
        finally:
            await db.close()

    async def test_redact_already_scrubbed_stays_tombstoned(self):
        db, ids = await _db_with_dialog()
        try:
            # Pre-scrubbed outcomes with the operator tombstone format
            scrubbed = {
                "provenance": {
                    "claims": 2,
                    "objections": 2,
                    "detail": [
                        {"claim": "[redacted by operator 2026-01-01]",
                         "objection": "[redacted by operator 2026-01-01]",
                         "lens": "sourcing"},
                        {"claim": "[redacted by operator 2026-01-01]",
                         "objection": "[redacted by operator 2026-01-01]",
                         "lens": "verifiability"},
                    ],
                },
            }
            await self._set_outcomes(db, "t1", scrubbed)
            await redact_messages(db, [ids["u1"]])
            result = await self._outcomes_row(db, "t1")
            # Still tombstoned (the scrubber re-tombstones with today's
            # date, but the original words are gone)
            for e in result["provenance"]["detail"]:
                assert "redacted" in e["claim"], e
                assert "redacted" in e["objection"], e
                assert "kestrel" not in e["claim"]
                assert "Brannan" not in e["claim"]
        finally:
            await db.close()

    async def test_dry_run_counts_outcomes_change(self):
        db, ids = await _db_with_dialog()
        try:
            await self._set_outcomes(db, "t1", self.OUTCOMES)
            result = await redact_messages(db, [ids["u1"]], dry_run=True)
            # t1 has both appraisal and outcomes to scrub
            assert result["scrubbed"]["exchange_log"] >= 1
            # Dry run: outcomes unchanged
            outcomes = await self._outcomes_row(db, "t1")
            assert "kestrel" in json.dumps(outcomes["provenance"]["detail"])
        finally:
            await db.close()


class TestProvenanceSnapshot:
    """Tables from before #1001 carry provenance_snapshot, a copy of the
    window's CONTEXT; redact must still clear it on those rows."""

    async def _snapshots(self, db) -> dict[str, str | None]:
        """trace_id -> provenance_snapshot for every exchange."""
        async with db.execute(
            "SELECT trace_id, provenance_snapshot FROM exchange_log"
        ) as cursor:
            return dict(await cursor.fetchall())

    async def test_redact_clears_snapshots_from_the_redacted_id_on(self):
        db, ids = await _db_with_dialog()
        try:
            # Give the table its pre-#1001 shape, with a snapshot on every row
            # that carries the text of a1.
            await db.execute("ALTER TABLE exchange_log ADD COLUMN provenance_snapshot TEXT")
            await db.execute(
                "UPDATE exchange_log SET provenance_snapshot = 'CONTEXT: Brannan Street'"
            )
            await db.commit()

            await redact_messages(db, [ids["a1"]])

            # Any #a window from a1 on may have carried a1 as CONTEXT; t1
            # predates it and irc:#b's windows never held it.
            assert await self._snapshots(db) == {
                "t1": "CONTEXT: Brannan Street",
                "t2": None,
                "tx": "CONTEXT: Brannan Street",
                "tb": "CONTEXT: Brannan Street",
            }
        finally:
            await db.close()


class TestRegistration:
    def test_exchange_log_scrubber_is_registered(self):
        # The kernel finds the scrubber only through the entry point.
        from importlib.metadata import entry_points

        found = {ep.name: ep for ep in entry_points(group="corvidae.redact")}
        assert "exchange_log" in found, sorted(found)
        assert callable(found["exchange_log"].load())

    async def test_db_without_exchange_log_skips_with_notice(self):
        # A DB whose daemon never ran outcome_log has no exchange_log table.
        db = await make_full_db()
        try:
            row_id = await insert_message(db, "irc:#a", "user", "hello there")
            notices: list[str] = []
            result = await redact_messages(db, [row_id], notices=notices)
            assert result["affected_messages"] == 1
            assert result["scrubbed"]["exchange_log"] == 0
            assert any("exchange_log" in n for n in notices), notices
        finally:
            await db.close()
