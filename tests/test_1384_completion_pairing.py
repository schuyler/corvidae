"""corvidae#1384, second half: pair completions to deliveries, so a gap is a query.

``corvidae.reconcile.pair_completions`` reads the durable completion records
(``state/task-results.jsonl``) against the ``role: tool`` rows in ``message_log``
and answers the question I had been answering by inference: which finished calls
never appeared in the conversation. The vacuity guard is the point of these tests
— a reconciliation that returns nothing in both directions is indistinguishable
from one that found nothing to check, so the report carries what it scanned, and
an empty store says so out loud.
"""

import json
import pytest
import pathlib
import sqlite3 as _sqlite3
import sqlite3

from corvidae.reconcile import pair_completions


def _session_db(tmp_path, rows: list[tuple[str, float]], *, name: str = "sessions.db") -> str:
    """A minimal ``message_log`` holding one ``role: tool`` row per (id, ts)."""
    path = tmp_path / name
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE message_log ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " channel_id TEXT NOT NULL,"
        " message TEXT NOT NULL,"
        " timestamp REAL NOT NULL,"
        " message_type TEXT NOT NULL DEFAULT 'message')"
    )
    for tool_call_id, ts in rows:
        conn.execute(
            "INSERT INTO message_log (channel_id, message, timestamp) VALUES (?, ?, ?)",
            (
                "test:scope1",
                json.dumps(
                    {"role": "tool", "tool_call_id": tool_call_id, "content": "ok"}
                ),
                ts,
            ),
        )
    conn.commit()
    conn.close()
    return str(path)


def _session_db_raw(tmp_path, rows: list[tuple[str, float]]) -> str:
    """``message_log`` with one ``role: tool`` row per (message_json, ts).

    ``_session_db`` always writes a ``tool_call_id``, which is the normal case.
    This variant lets a row carry no key, a null, or an empty string, because
    that is the delivery-side half of the join and it can fail on its own.
    """
    path = tmp_path / "sessions.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE message_log ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " channel_id TEXT NOT NULL,"
        " message TEXT NOT NULL,"
        " timestamp REAL NOT NULL,"
        " message_type TEXT NOT NULL DEFAULT 'message')"
    )
    for message, ts in rows:
        conn.execute(
            "INSERT INTO message_log (channel_id, message, timestamp) VALUES (?, ?, ?)",
            ("test:scope1", message, ts),
        )
    conn.commit()
    conn.close()
    return str(path)


def _tool_row(**fields) -> str:
    """A ``role: tool`` message body; pass ``tool_call_id=`` to include the key."""
    body = {"role": "tool", "content": "ok"}
    body.update(fields)
    return json.dumps(body)


def _results_file(tmp_path, records: list[dict]):
    path = tmp_path / "task-results.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return path


BASE = 1_800_000_000.0


def _completion(tool_call_id, *, ts=BASE, task_id="t1", **extra):
    record = {
        "ts": ts,
        "task_id": task_id,
        "channel": "test:scope1",
        "description": "shell",
        "result": "did the thing",
    }
    if tool_call_id is not _NO_KEY:
        record["tool_call_id"] = tool_call_id
    record.update(extra)
    return record


class _NoKey:
    """Sentinel: write the record with no ``tool_call_id`` key at all."""


_NO_KEY = _NoKey()


class TestReconcileCli:
    """The command is what an operator (or a future me) actually runs."""

    def _files(self, tmp_path, records, deliveries):
        results = _results_file(tmp_path, records)
        db = _session_db(tmp_path, deliveries)
        return str(results), db

    def test_a_gap_exits_nonzero_and_names_the_call(self, tmp_path):
        from click.testing import CliRunner

        from corvidae.commands.reconcile import reconcile_command

        results, db = self._files(
            tmp_path,
            [_completion("call-lost", task_id="t-lost", description="shell")],
            [],
        )
        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )
        assert result.exit_code == 1, result.output
        assert "call-lost" in result.output
        assert "MISSING: 1" in result.output

    def test_a_paired_store_exits_zero_and_reports_what_it_saw(self, tmp_path):
        from click.testing import CliRunner

        from corvidae.commands.reconcile import reconcile_command

        results, db = self._files(
            tmp_path, [_completion("call-a")], [("call-a", BASE + 2.0)]
        )
        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )
        assert result.exit_code == 0, result.output
        assert "completions paired: 1" in result.output
        assert "MISSING: 0" in result.output
        assert "VACUOUS" not in result.output

    def test_an_empty_store_exits_with_its_own_code_and_says_it_proved_nothing(
        self, tmp_path
    ):
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_VACUOUS, reconcile_command

        results, db = self._files(tmp_path, [], [])
        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )
        assert "VACUOUS" in result.output, (
            "a clean run over nothing must not read as a clean bill of health"
        )
        assert result.exit_code == EXIT_VACUOUS, result.output

    def test_a_missing_results_file_is_a_refusal_not_a_clean_run(self, tmp_path):
        """The audit file being absent is not the same as it being empty, and the
        old behaviour answered 'no gaps' with exit 0."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        db = _session_db(tmp_path, [])
        result = CliRunner().invoke(
            reconcile_command,
            [
                "tool-results",
                "--results",
                str(tmp_path / "never-written.jsonl"),
                "--db",
                db,
            ],
        )
        assert result.exit_code == EXIT_UNABLE, result.output
        assert "no task-results file" in (result.output + str(result.exception))

    def test_json_carries_the_vacuity_flag_the_text_mode_prints(self, tmp_path):
        """asdict() drops dataclass properties, and a JSON consumer is exactly who
        would act on `if not report["missing"]`."""
        from click.testing import CliRunner
        import json as _json

        from corvidae.commands.reconcile import EXIT_VACUOUS, reconcile_command

        results, db = self._files(tmp_path, [], [])
        result = CliRunner().invoke(
            reconcile_command,
            ["tool-results", "--results", results, "--db", db, "--json"],
        )
        assert result.exit_code == EXIT_VACUOUS, result.output
        payload = _json.loads(result.output)
        assert payload["vacuous"] is True
        assert payload["exit_code"] == EXIT_VACUOUS
        assert payload["missing"] == []

    def test_text_and_json_both_say_a_delivery_row_could_not_be_joined(self, tmp_path):
        """A counter nobody prints is a counter nobody acts on."""
        from click.testing import CliRunner
        import json as _json

        from corvidae.commands.reconcile import EXIT_MISSING, reconcile_command

        results = _results_file(tmp_path, [_completion("call-with-an-id")])
        db = _session_db_raw(tmp_path, [(_tool_row(), BASE + 3.0)])

        text = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )
        assert "UNPAIRABLE-DELIVERIES: 1" in text.output, text.output
        assert "not evidence that a delivery was lost" in text.output, text.output
        assert "MISSING: 1" in text.output, (
            "the gap stays listed: counting the row must not silence it"
        )
        assert "MISSING call-with-an-id task=t1" in text.output, text.output
        assert text.exit_code == EXIT_MISSING, text.output

        as_json = CliRunner().invoke(
            reconcile_command,
            ["tool-results", "--results", results, "--db", db, "--json"],
        )
        payload = _json.loads(as_json.output)
        assert as_json.exit_code == EXIT_MISSING, as_json.output
        assert payload["unpairable_deliveries"] == 1
        assert [m["tool_call_id"] for m in payload["missing"]] == ["call-with-an-id"]
        assert payload["exit_code"] == EXIT_MISSING

    def test_a_stalled_delivery_exits_nonzero_even_with_no_gap(self, tmp_path):
        """A monitor keyed on the exit code has to learn about a stall; only
        `missing` used to move it."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_STALLED, reconcile_command

        results, db = self._files(
            tmp_path, [_completion("call-slow")], [("call-slow", BASE + 400.0)]
        )
        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )
        assert result.exit_code == EXIT_STALLED, result.output
        assert "LATE call-slow" in result.output

    def test_a_bad_window_bound_is_rejected_with_a_clear_message(self, tmp_path):
        from click.testing import CliRunner

        from corvidae.commands.reconcile import reconcile_command

        results, db = self._files(tmp_path, [], [])
        result = CliRunner().invoke(
            reconcile_command,
            [
                "tool-results",
                "--results",
                results,
                "--db",
                db,
                "--since",
                "yesterday",
            ],
        )
        assert result.exit_code != 0
        assert "--since" in result.output


class TestPairCompletions:
    def test_a_completion_with_no_delivery_row_is_reported(self, tmp_path):
        """The vacuity guard the issue asks for: this must be able to say
        'missing', not just return an empty list in every direction."""
        results = _results_file(
            tmp_path,
            [
                _completion("call-lost", task_id="t-lost"),
                _completion("call-ok", task_id="t-ok", ts=BASE + 5),
            ],
        )
        db = _session_db(tmp_path, [("call-ok", BASE + 6)])

        report = pair_completions(results_path=results, session_db=db)

        assert [m.tool_call_id for m in report.missing] == ["call-lost"], (
            "exactly the unpaired completion should be reported; "
            f"missing={[m.tool_call_id for m in report.missing]}"
        )
        assert [d.tool_call_id for d in report.delivered] == ["call-ok"]
        assert report.scanned == 2, "both records carry a tool_call_id to pair"
        # Partitions are mutually exclusive and together cover what was scanned.
        assert report.scanned == len(report.missing) + len(report.delivered)

    def test_a_paired_store_reports_nothing_missing_and_says_what_it_saw(
        self, tmp_path
    ):
        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [("call-a", BASE + 1.5)])

        report = pair_completions(results_path=results, session_db=db)

        assert report.missing == []
        assert [d.tool_call_id for d in report.delivered] == ["call-a"]
        assert report.delivered[0].elapsed == 1.5
        assert report.late == []
        assert report.scanned == 1

    def test_a_delivery_arriving_after_the_threshold_lands_in_late(self, tmp_path):
        """A late handover is not missing, and it is not healthy either."""
        results = _results_file(tmp_path, [_completion("call-slow")])
        db = _session_db(tmp_path, [("call-slow", BASE + 90.0)])

        report = pair_completions(results_path=results, session_db=db, late_after=30.0)

        assert report.missing == []
        assert [d.tool_call_id for d in report.late] == ["call-slow"]
        assert report.delivered == []
        assert report.scanned == 1

    def test_records_without_the_key_are_counted_as_unpairable_not_missing(
        self, tmp_path
    ):
        """Records written before #1384 have no key at all. Reporting them as
        missing would manufacture a gap in old data."""
        results = _results_file(tmp_path, [_completion(_NO_KEY)])
        db = _session_db(tmp_path, [])

        report = pair_completions(results_path=results, session_db=db)

        assert report.missing == []
        assert report.scanned == 0
        assert report.unpairable == 1, (
            "a record with no tool_call_id key is pre-#1384 data: counted, not gapped"
        )

    def test_a_null_key_is_unpairable_too(self, tmp_path):
        """An explicit null means 'this completion answered no tool call' — a
        fact, not a gap."""
        results = _results_file(tmp_path, [_completion(None)])
        db = _session_db(tmp_path, [])

        report = pair_completions(results_path=results, session_db=db)

        assert report.missing == []
        assert report.unpairable == 1
        assert report.scanned == 0

    def test_a_delivery_row_without_the_key_is_counted_not_vanished(self, tmp_path):
        """The delivery side can lose its key too, and it used to disappear.

        A ``role: tool`` row with no ``tool_call_id`` cannot be joined, but it is
        not nothing: it says a delivery landed in this window. Dropping it quietly
        let the completion above it read as a clean gap, so an operator trusting
        this report over a transcript would chase a lost delivery that was in fact
        recorded. It cannot be paired — there is no key to pair on — so the gap
        stays; what changes is that the report now says why it cannot be closed.
        """
        results = _results_file(tmp_path, [_completion("call-keyed")])
        db = _session_db_raw(tmp_path, [(_tool_row(), BASE + 3.0)])

        report = pair_completions(results_path=results, session_db=db)

        assert report.unpairable_deliveries == 1, (
            "a delivery row with no tool_call_id is counted, not dropped"
        )
        assert len(report.missing) == 1, (
            "still a gap by key: the report must not invent a pairing"
        )

    def test_null_and_empty_delivery_keys_join_the_delivery_count(self, tmp_path):
        """Null, empty and blank are the same failure on this side as on that."""
        results = _results_file(tmp_path, [_completion("call-nothing-to-pair")])
        db = _session_db_raw(
            tmp_path,
            [
                (_tool_row(tool_call_id=None), BASE + 1.0),
                (_tool_row(tool_call_id=""), BASE + 2.0),
                (_tool_row(tool_call_id="   "), BASE + 3.0),
            ],
        )

        report = pair_completions(results_path=results, session_db=db)

        assert report.unpairable_deliveries == 3
        assert report.scanned == 1, "the completion side is intact: 1 record read"
        assert report.unpairable == 0, "that completion has a real id to pair on"

    def test_a_clean_pairing_counts_no_unpairable_deliveries(self, tmp_path):
        """The counter must not fire on the ordinary path, or it is noise."""
        results = _results_file(tmp_path, [_completion("call-good")])
        db = _session_db_raw(
            tmp_path, [(_tool_row(tool_call_id="call-good"), BASE + 2.0)]
        )

        report = pair_completions(results_path=results, session_db=db)

        assert report.unpairable_deliveries == 0
        assert report.delivered and report.missing == []

    def test_an_empty_store_is_reported_as_empty_not_as_healthy(self, tmp_path):
        """The other half of the vacuity guard: zero scanned must be visible."""
        results = _results_file(tmp_path, [])
        db = _session_db(tmp_path, [])

        report = pair_completions(results_path=results, session_db=db)

        assert report.scanned == 0
        assert report.missing == []
        assert report.delivered == []
        assert report.is_vacuous is True, "no completions read means nothing was tested"

    def test_a_truncated_line_is_counted_not_silently_skipped(self, tmp_path):
        """A file that outlives a restart can be cut off mid-write; a reader that
        drops it quietly makes the audit look shorter than it is."""
        path = tmp_path / "task-results.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(_completion("call-a")) + "\n")
            fh.write('{"ts": 1, "task_id": "cut", "desc')  # no newline, no close

        db = _session_db(tmp_path, [("call-a", BASE + 1)])
        report = pair_completions(results_path=path, session_db=db)

        assert report.malformed == 1
        assert report.scanned == 1

    def test_the_window_excludes_completions_outside_it(self, tmp_path):
        results = _results_file(
            tmp_path,
            [
                _completion("call-in"),
                _completion("call-before", task_id="t-before", ts=BASE - 500),
            ],
        )
        db = _session_db(tmp_path, [])

        report = pair_completions(
            results_path=results, session_db=db, since=BASE - 10, until=BASE + 10
        )

        assert [m.tool_call_id for m in report.missing] == ["call-in"]
        assert report.scanned == 1

    def test_a_delivery_row_dated_long_before_the_completion_does_not_mask_the_gap(
        self, tmp_path
    ):
        """A row older than the completion by more than the clock tolerance is
        somebody else's delivery. It is also outside the fetched window (``lower``
        reaches back only one tolerance), so this pins the gap being reported
        rather than a stale row being consumed."""
        results = _results_file(tmp_path, [_completion("call-x", ts=BASE)])
        db = _session_db(
            tmp_path,
            [
                ("call-x", BASE - 100),  # before the completion: not its delivery
                ("call-y", BASE + 3),
            ],
        )

        report = pair_completions(results_path=results, session_db=db)

        assert [m.tool_call_id for m in report.missing] == ["call-x"]


class TestReviewRoundOne:
    """The pre-push review loop found these on the branch; each is a wrong answer
    the instrument used to give, not a style preference."""

    def test_a_delivery_past_the_scan_bound_is_late_not_missing(self, tmp_path):
        """The bounded pass fetches a day of deliveries. One that lands 25 hours
        later was outside that window and was reported as never delivered — the
        wrong kind of certainty on the one number an operator acts on."""
        results = _results_file(tmp_path, [_completion("call-very-late")])
        db = _session_db(tmp_path, [("call-very-late", BASE + 90_000.0)])

        report = pair_completions(results_path=results, session_db=db)

        assert report.missing == [], (
            "a delivery that exists is not a gap, however late: "
            f"missing={[m.tool_call_id for m in report.missing]}"
        )
        assert [d.tool_call_id for d in report.beyond_lookahead] == ["call-very-late"]
        assert report.beyond_lookahead[0].elapsed == 90_000.0
        assert report.scanned == len(report.missing) + len(report.delivered) + len(
            report.late
        ) + len(report.beyond_lookahead)

    def test_a_delivery_stamped_slightly_earlier_is_still_the_delivery(self, tmp_path):
        """The two stores stamp with their own ``time()`` calls, and a clock step
        can order them wrongly by a little. Demanding delivered_at >= completed_at
        exactly turned that into a false gap."""
        results = _results_file(tmp_path, [_completion("call-skew")])
        db = _session_db(tmp_path, [("call-skew", BASE - 1.0)])

        report = pair_completions(results_path=results, session_db=db)

        assert report.missing == []
        assert [d.tool_call_id for d in report.delivered] == ["call-skew"]
        assert report.delivered[0].elapsed == -1.0, (
            "the negative elapsed stays visible: it is a clock fact, not tidied away"
        )

    def test_one_delivery_row_answers_one_completion_record(self, tmp_path):
        """A re-persisted completion (a retry, or a record written twice around a
        restart) must not reuse the row that already satisfied one. Provider call
        ids are unique; *records* are not."""
        results = _results_file(
            tmp_path,
            [
                _completion("call-dupe", task_id="t-first"),
                _completion("call-dupe", task_id="t-second", ts=BASE + 1.0),
            ],
        )
        db = _session_db(tmp_path, [("call-dupe", BASE + 2.0)])

        report = pair_completions(results_path=results, session_db=db)

        assert [d.task_id for d in report.delivered] == ["t-first"]
        assert [m.task_id for m in report.missing] == ["t-second"]
        assert report.missing[0].duplicate_of == "t-first", (
            "the gap names whose row it would have taken, so the reader can tell "
            "a duplicate record from a genuine loss"
        )

    def test_the_query_holds_against_the_schema_persistence_actually_creates(
        self, tmp_path
    ):
        """Every mismatch between this module's idea of ``message_log`` and the
        daemon's is misreported as 'no delivery', so the fixture uses the
        production DDL rather than a copy of it written here."""
        import sqlite3 as _sqlite3

        from corvidae.persistence import MESSAGE_LOG_SCHEMA

        path = tmp_path / "sessions.db"
        conn = _sqlite3.connect(path)
        for statement in MESSAGE_LOG_SCHEMA:
            conn.execute(statement)
        conn.execute(
            "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
            "VALUES (?, ?, ?, ?)",
            (
                "test:scope1",
                json.dumps(
                    {
                        "role": "tool",
                        "tool_call_id": "call-real",
                        "tool_call_name": "shell",
                        "content": "ok",
                    }
                ),
                BASE + 3.0,
                "message",
            ),
        )
        conn.commit()
        conn.close()

        results = _results_file(tmp_path, [_completion("call-real")])
        report = pair_completions(results_path=results, session_db=str(path))

        assert [d.tool_call_id for d in report.delivered] == ["call-real"], (
            "the json_extract paths and column names must match "
            "corvidae.persistence.MESSAGE_LOG_SCHEMA and the persisted row shape"
        )
        assert report.missing == []

    def test_a_negative_late_after_threshold_is_refused(self, tmp_path):
        """--late-after 0 makes every pair late, which reads as a stall storm."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import reconcile_command

        # A paired store: with an empty one the assertion below would be
        # satisfied by EXIT_VACUOUS whether or not the option was validated.
        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [("call-a", BASE + 1.0)])
        result = CliRunner().invoke(
            reconcile_command,
            ["tool-results", "--results", results, "--db", db, "--late-after", "-5"],
        )
        assert result.exit_code != 0
        assert "late-after" in result.output
        assert "completions paired" not in result.output, (
            "the run refused to start; it did not pair anything with a nonsense threshold"
        )


class TestReviewRoundTwo:
    """Second pass of the review loop on `dbf151cc`. Each of these is an input
    where the instrument used to give a wrong answer: a fabricated gap, a crash
    that exits with the gap code, or a clean result it had no right to claim."""

    def test_a_torn_line_in_the_body_refuses_the_run(self, tmp_path):
        """Damage in the middle of the audit file is not the same as a half-written
        tail: a record was destroyed, and it might be the undelivered one the whole
        report exists to find. Tolerating it printed `scanned 1, missing 0` — a clean
        bill of health over a hole."""
        import pytest

        from corvidae.reconcile import ResultsFileBroken

        path = tmp_path / "task-results.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("null\n[]\n")
            fh.write(json.dumps(_completion("call-good")) + "\n")
        db = _session_db(tmp_path, [("call-good", BASE + 1.0)])

        with pytest.raises(ResultsFileBroken) as raised:
            pair_completions(results_path=path, session_db=db)
        assert "line 1" in str(raised.value), (
            "the refusal has to say which line is the hole"
        )

    def test_a_half_written_tail_line_is_counted_and_the_run_continues(self, tmp_path):
        """The tolerated case, stated so the body case above cannot quietly absorb
        it: while a daemon appends, the last line of the file is routinely partial."""
        path = tmp_path / "task-results.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(_completion("call-good")) + "\n")
            fh.write('{"ts": 1, "task_id": "mid-write", "tool_call_i')  # no newline
        db = _session_db(tmp_path, [("call-good", BASE + 1.0)])

        report = pair_completions(results_path=path, session_db=db)

        assert report.malformed == 1
        assert report.scanned == 1
        assert report.delivered[0].tool_call_id == "call-good"

    def test_a_record_without_a_numeric_ts_is_malformed_not_dated_1970(self, tmp_path):
        """`ts` missing or written as an ISO string cannot be placed in a window.
        Guessing 0.0 reported the call as undelivered with a 1970 timestamp."""
        no_ts = _completion("call-no-ts")
        del no_ts["ts"]
        path = tmp_path / "task-results.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(no_ts) + "\n")
            fh.write(json.dumps(_completion("call-str-ts", ts="2026-11-29T18:31:00")) + "\n")
        db = _session_db(tmp_path, [])

        report = pair_completions(results_path=path, session_db=db)

        assert report.scanned == 0
        assert report.missing == []
        assert report.malformed == 2
        assert report.unplaced == 2, (
            "both lines carry a tool_call_id, so an operator has to be told these "
            "two completions were never evaluated against any delivery"
        )

    def test_one_row_past_the_bound_still_answers_only_one_completion_record(
        self, tmp_path
    ):
        """The bounded pass consumed its rows; the past-bound lookup handed the
        same late row to every unresolved record, so a duplicate reported itself
        delivered and the module's own invariant was false past the lookahead."""
        results = _results_file(
            tmp_path,
            [
                _completion("call-dupe", task_id="t-first"),
                _completion("call-dupe", task_id="t-second", ts=BASE + 1.0),
            ],
        )
        db = _session_db(tmp_path, [("call-dupe", BASE + 90_000.0)])

        report = pair_completions(results_path=results, session_db=db)

        assert [d.task_id for d in report.beyond_lookahead] == ["t-first"]
        assert [m.task_id for m in report.missing] == ["t-second"]

    def test_a_late_pair_partitions_the_same_way_whatever_else_is_in_the_batch(
        self, tmp_path
    ):
        """The fetch window is bounded by the batch's latest completion. Deciding
        `late` vs `beyond_lookahead` from that window made one pair land
        differently depending on which other records happened to be in the file."""
        db_alone = _session_db(tmp_path, [("call-x", BASE + 90_000.0)])
        alone = pair_completions(
            results_path=_results_file(tmp_path, [_completion("call-x")]),
            session_db=db_alone,
        )
        assert [d.tool_call_id for d in alone.beyond_lookahead] == ["call-x"]

        # Same pair, plus a completion a day later so the fetch window now
        # reaches the row. The partition must not move.
        path2 = tmp_path / "two.jsonl"
        with open(path2, "w", encoding="utf-8") as fh:
            for rec in (
                _completion("call-x"),
                _completion("call-later", task_id="t-later", ts=BASE + 120_000.0),
            ):
                fh.write(json.dumps(rec) + "\n")
        db_two = _session_db(
            tmp_path,
            [("call-x", BASE + 90_000.0), ("call-later", BASE + 120_002.0)],
            name="two.db",
        )

        together = pair_completions(results_path=path2, session_db=db_two)

        assert [d.tool_call_id for d in together.beyond_lookahead] == ["call-x"], (
            "the same completion and delivery must land in the same partition "
            f"regardless of batch; got late={[d.tool_call_id for d in together.late]}"
        )
        assert [d.tool_call_id for d in together.delivered] == ["call-later"]

    def test_a_corrupt_database_file_is_a_refusal_not_a_gap(self, tmp_path):
        """The existence precheck passes for any regular file; the failure comes
        from sqlite, and `sqlite3.DatabaseError` was not the class being caught."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        bogus = tmp_path / "sessions.db"
        bogus.write_bytes(b"this is not a database at all, only bytes")
        results = _results_file(tmp_path, [_completion("call-a")])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", str(bogus)]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "cannot read message_log" in (result.output + str(result.exception))

    def test_a_database_without_message_log_is_a_refusal_not_a_mass_gap(self, tmp_path):
        """An empty database with no `message_log` would otherwise answer every
        completion with `MISSING` and exit 1."""
        import sqlite3 as _sqlite3

        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        path = tmp_path / "other.db"
        conn = _sqlite3.connect(path)
        conn.execute("CREATE TABLE unrelated (id INTEGER)")
        conn.commit()
        conn.close()
        results = _results_file(tmp_path, [_completion("call-a")])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", str(path)]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "MISSING: 1" not in result.output

    def test_json_reports_a_non_empty_report_with_every_partition(self, tmp_path):
        """asdict() recurses into the frozen dataclasses; the vacuity test used
        empty stores, so nothing pinned the shape a monitor actually reads. All
        four partitions carry an entry, because a test that leaves one empty pins
        nothing about it and still says "every partition"."""
        import json as _json

        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_MISSING, reconcile_command

        results = _results_file(
            tmp_path,
            [
                _completion("call-ok", task_id="t-ok"),
                _completion("call-slow", task_id="t-slow", ts=BASE + 1.0),
                _completion("call-gone", task_id="t-gone", ts=BASE + 2.0),
                _completion("call-way-late", task_id="t-late", ts=BASE + 3.0),
            ],
        )
        db = _session_db(
            tmp_path,
            [
                ("call-ok", BASE + 2.0),
                ("call-slow", BASE + 400.0),
                ("call-way-late", BASE + 90_000.0),
            ],
        )

        result = CliRunner().invoke(
            reconcile_command,
            ["tool-results", "--results", results, "--db", db, "--json"],
        )

        assert result.exit_code == EXIT_MISSING, result.output
        payload = _json.loads(result.output)
        assert [d["tool_call_id"] for d in payload["delivered"]] == ["call-ok"]
        assert [d["tool_call_id"] for d in payload["late"]] == ["call-slow"]
        assert [m["tool_call_id"] for m in payload["missing"]] == ["call-gone"]
        assert [d["tool_call_id"] for d in payload["beyond_lookahead"]] == [
            "call-way-late"
        ]
        assert payload["vacuous"] is False
        assert payload["stalled"] is True
        assert payload["scanned"] == (
            len(payload["delivered"])
            + len(payload["late"])
            + len(payload["beyond_lookahead"])
            + len(payload["missing"])
        )

    def test_the_late_threshold_is_exclusive_at_the_boundary(self, tmp_path):
        """`elapsed > late_after`: a delivery that lands exactly on the threshold
        is on time. Pinned because the operator-visible meaning of the flag turns
        on this comparison."""
        results = _results_file(tmp_path, [_completion("call-edge")])
        db = _session_db(tmp_path, [("call-edge", BASE + 30.0)])

        report = pair_completions(results_path=results, session_db=db, late_after=30.0)

        assert [d.tool_call_id for d in report.delivered] == ["call-edge"]
        assert report.late == []

    def test_until_accepts_the_same_iso_form_as_since(self, tmp_path):
        """Only `--since` was pinned; an operator writing a window by hand passes
        both, and a broken `--until` silently widens the scan."""
        from datetime import datetime as _dt
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_VACUOUS, reconcile_command

        iso = _dt.fromtimestamp(BASE - 10).isoformat()
        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [])

        result = CliRunner().invoke(
            reconcile_command,
            ["tool-results", "--results", results, "--db", db, "--until", iso],
        )

        assert result.exit_code == EXIT_VACUOUS, result.output
        assert "completions paired: 0" in result.output


class TestReviewRoundThree:
    """Third pass of the review loop, on `b2ee319e`. All of it is about answers
    the report gave for data it could not actually read."""

    def test_a_non_finite_stamp_is_malformed_rather_than_a_crash_or_a_lie(
        self, tmp_path
    ):
        """`json.loads` accepts the bare tokens `NaN` and `Infinity`, and they are
        floats, so a type check lets them through. `datetime.fromtimestamp(nan)`
        raises while formatting a gap, which exits 1: the gap code."""
        path = pathlib.Path(tmp_path) / "task-results.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('{"ts": NaN, "task_id": "nan", "tool_call_id": "call-nan"}\n')
            fh.write('{"ts": Infinity, "task_id": "inf", "tool_call_id": "call-inf"}\n')
        db = _session_db(tmp_path, [("call-nan", BASE + 1.0)])

        report = pair_completions(results_path=path, session_db=db)

        assert report.malformed == 2
        assert report.unplaced == 2
        assert report.scanned == 0
        assert report.missing == []
        assert report.delivered == [], (
            "a NaN comparison is always False, so an unplaced completion used to "
            "fall through the partition tests into `delivered`"
        )

    def test_a_numeric_string_stamp_pairs_instead_of_vanishing(self, tmp_path):
        """A writer that got the type wrong is not a lost record. Refusing to
        coerce made a file of them read as VACUOUS forever, and one of them mixed
        into clean records read as exit 0 with its gap unreported."""
        rec = _completion("call-str")
        rec["ts"] = f"{BASE:.1f}"
        path = tmp_path / "task-results.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        db = _session_db(tmp_path, [("call-str", BASE + 2.0)])

        report = pair_completions(results_path=path, session_db=db)

        assert report.malformed == 0
        assert [d.tool_call_id for d in report.delivered] == ["call-str"]

    def test_a_tolerance_above_the_scan_horizon_does_not_move_a_pair_to_beyond(
        self, tmp_path
    ):
        """The operator's `late_after` and the module's scan bound are different
        promises. Deciding `beyond_lookahead` from the scan bound alone reported a
        pair the operator had called acceptable as a stall, and failed the run."""
        results = _results_file(tmp_path, [_completion("call-far")])
        db = _session_db(tmp_path, [("call-far", BASE + 45.0)])

        report = pair_completions(
            results_path=results,
            session_db=db,
            late_after=120.0,
            delivery_lookahead=30.0,
        )

        assert [d.tool_call_id for d in report.delivered] == ["call-far"]
        assert report.beyond_lookahead == []
        assert report.late == []

    def test_a_non_finite_delivery_timestamp_is_ignored_not_propagated(self, tmp_path):
        """`Infinity` is a legal REAL in SQLite, and if it became a candidate
        delivery the elapsed time would be `inf` and `--json` would emit a bare
        `Infinity` token — not valid JSON for anything parsing the stream."""
        path = tmp_path / "sessions.db"
        conn = _sqlite3.connect(path)
        conn.execute(
            "CREATE TABLE message_log ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " channel_id TEXT NOT NULL,"
            " message TEXT NOT NULL,"
            " timestamp REAL NOT NULL,"
            " message_type TEXT NOT NULL DEFAULT 'message')"
        )
        conn.execute(
            "INSERT INTO message_log (channel_id, message, timestamp) VALUES (?, ?, ?)",
            (
                "test:scope1",
                json.dumps({"role": "tool", "tool_call_id": "call-inf-delivery"}),
                float("inf"),
            ),
        )
        conn.commit()
        conn.close()

        results = _results_file(tmp_path, [_completion("call-inf-delivery")])
        report = pair_completions(results_path=results, session_db=str(path))

        assert report.delivered == []
        assert [m.tool_call_id for m in report.missing] == ["call-inf-delivery"]

    def test_our_own_sql_mistake_is_not_reported_as_the_operators_file(self, tmp_path, monkeypatch):
        """`sqlite3.ProgrammingError` is a `DatabaseError`, so the broad catch that
        fixed the corrupt-file case would blame a bad binding count on their
        database and send them looking in the wrong place."""
        from click.testing import CliRunner

        from corvidae import reconcile as reconcile_module
        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        def boom(*args, **kwargs):
            raise _sqlite3.ProgrammingError("incorrect number of bindings")

        monkeypatch.setattr(reconcile_module, "_delivery_timestamps", boom)
        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "bug in corvidae.reconcile" in result.output, result.output

    def test_a_damaged_audit_file_exits_as_unable_with_the_line_number(self, tmp_path):
        """The refusal has to reach the exit code, not just the exception: code 4
        is the only answer that means 'this command could not look'."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        path = tmp_path / "task-results.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('{"ts": 1, "task_id": "torn", "tool_cal\n')
            fh.write(json.dumps(_completion("call-a")) + "\n")
        db = _session_db(tmp_path, [])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", str(path), "--db", db]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "is damaged: line 1" in result.output, result.output
        assert "MISSING" not in result.output


class TestReviewRoundFour:
    """Fourth pass of the review loop, on `b115fb32`. Every one of these is a way
    the command could answer `1` — a delivery did not happen — when the real
    problem was that it could not look."""

    def test_a_null_delivery_timestamp_never_enters_the_candidate_set(
        self, tmp_path
    ):
        """SQLite stores a NaN as NULL, so a writer that handed `timestamp` a NaN
        leaves a NULL row. It never reaches the Python loop at all: the window
        query compares `timestamp` against two bounds, and a comparison with NULL
        is never true. Pinned at the behaviour level because the alternative — a
        `float(None)` guard nobody can reach — is the kind of code that reads as
        protection and protects nothing."""
        path = tmp_path / "sessions.db"
        conn = _sqlite3.connect(path)
        conn.execute(
            "CREATE TABLE message_log ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " channel_id TEXT NOT NULL,"
            " message TEXT NOT NULL,"
            " timestamp REAL,"
            " message_type TEXT NOT NULL DEFAULT 'message')"
        )
        conn.execute(
            "INSERT INTO message_log (channel_id, message, timestamp) VALUES (?, ?, ?)",
            ("test:scope1", json.dumps({"role": "tool", "tool_call_id": "call-null"}), None),
        )
        conn.commit()
        conn.close()

        rows = _sqlite3.connect(path).execute(
            "SELECT count(*), typeof(timestamp) FROM message_log"
        ).fetchone()
        assert rows[0] == 1 and rows[1] == "null", (
            "the fixture has to contain the NULL row, or this proves nothing"
        )

        results = _results_file(tmp_path, [_completion("call-null")])
        report = pair_completions(results_path=results, session_db=str(path))

        assert report.delivered == []
        assert [m.tool_call_id for m in report.missing] == ["call-null"]

    def test_an_absurd_but_finite_stamp_is_reported_as_a_gap_not_a_traceback(
        self, tmp_path
    ):
        """`1e18` passes `isfinite`, so it reaches the report as a real gap. The
        pretty-printer then asked `datetime.fromtimestamp` to render it, which
        raises — and the exit code for an unrenderable gap was the gap code."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_MISSING, reconcile_command

        results = _results_file(
            tmp_path, [_completion("call-far-future", ts=1e18)]
        )
        db = _session_db(tmp_path, [])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        assert result.exit_code == EXIT_MISSING, result.output
        assert "call-far-future" in result.output
        assert "out-of-range" in result.output, result.output
        assert result.exception is None or isinstance(result.exception, SystemExit)

    def test_a_record_naming_a_call_it_cannot_place_is_announced(self, tmp_path):
        """A completion with a real `tool_call_id` and an unusable `ts` is a record
        this module cannot evaluate. Counting it only as `malformed` let a run exit
        0 while a delivery for that id had genuinely not been checked."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        broken = _completion("call-unplaceable")
        broken["ts"] = "2026-11-29T18:31:00"
        results = _results_file(
            tmp_path,
            [broken, _completion("call-ok", task_id="t-ok", ts=BASE + 1.0)],
        )
        db = _session_db(tmp_path, [("call-ok", BASE + 2.0)])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "UNPLACED: 1" in result.output, result.output

        json_result = CliRunner().invoke(
            reconcile_command,
            ["tool-results", "--results", results, "--db", db, "--json"],
        )
        payload = json.loads(json_result.output)
        assert payload["unplaced"] == 1
        assert payload["missing"] == [], "the unplaced record is not evidence of a gap"

    def test_a_complete_line_that_is_not_an_object_is_refused_even_as_the_tail(
        self, tmp_path
    ):
        """The tolerated tail is a line *cut off mid-write*. A whole line that
        parses to `null` and ends with its newline is not truncation by an
        append, it is damage, and there is no reason to trust the rest of the
        file's counts."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        path = tmp_path / "task-results.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(_completion("call-a")) + "\n")
            fh.write("null\n")
        db = _session_db(tmp_path, [("call-a", BASE + 1.0)])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", str(path), "--db", db]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "is damaged: line 2" in result.output, result.output

    def test_a_non_finite_option_is_refused_before_it_poisons_the_query(
        self, tmp_path
    ):
        """`click.FloatRange(min=0)` accepts `nan` and `inf`, since `0 > nan` is
        False. A NaN tolerance becomes SQL NULL, `timestamp >= NULL` is never true,
        and a store with no gaps at all reported every completion MISSING."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import reconcile_command

        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [("call-a", BASE + 1.0)])

        for argv in (
            ["--clock-tolerance", "nan"],
            ["--clock-tolerance", "inf"],
            ["--late-after", "nan"],
            ["--late-after", "inf"],
        ):
            result = CliRunner().invoke(
                reconcile_command,
                ["tool-results", "--results", results, "--db", db, *argv],
            )
            assert result.exit_code != 0, f"{argv} was accepted: {result.output}"
            assert "must be finite" in result.output, f"{argv}: {result.output}"
            assert "MISSING" not in result.output, f"{argv}: {result.output}"

        for argv in (["--since", "nan"], ["--until", "inf"]):
            result = CliRunner().invoke(
                reconcile_command,
                ["tool-results", "--results", results, "--db", db, *argv],
            )
            assert result.exit_code != 0, f"{argv} was accepted: {result.output}"
            assert "must be finite" in result.output, f"{argv}: {result.output}"

    def test_a_duplicate_whose_only_delivery_lies_past_the_bound_names_its_claim(
        self, tmp_path
    ):
        """`duplicate_of` is how a second completion for one call id stops looking
        like a lost delivery. Filling the claims only from the bounded fetch meant
        a late delivery proved the first record was delivered and left the second
        reporting a bare gap."""
        results = _results_file(
            tmp_path,
            [
                _completion("call-dupe", task_id="t-first"),
                _completion("call-dupe", task_id="t-second", ts=BASE + 1.0),
            ],
        )
        db = _session_db(tmp_path, [("call-dupe", BASE + 90_000.0)])

        report = pair_completions(results_path=results, session_db=db)

        assert len(report.missing) == 1
        assert report.missing[0].task_id == "t-second"
        assert report.missing[0].duplicate_of == "t-first", (
            "the gap has to name whose row it wanted, or an operator chases a "
            "delivery that exists"
        )

    def test_an_unexpected_failure_refuses_rather_than_exiting_as_a_gap(
        self, tmp_path, monkeypatch
    ):
        """The exit-code chain is a denylist, so anything it misses — a decode
        error on a half-written multi-byte tail, a `TypeError` from a shape nobody
        predicted — exits 1, which is what a monitor reads as 'the tool result
        never reached the conversation'."""
        from click.testing import CliRunner

        from corvidae.commands import reconcile as cli_module
        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        def boom(*args, **kwargs):
            raise UnicodeDecodeError("utf-8", b"\xf0", 0, 1, "unexpected end of data")

        monkeypatch.setattr(cli_module, "pair_completions", boom)
        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "reconcile failed before it could answer" in result.output
        assert "MISSING" not in result.output

    def test_click_control_flow_is_re_raised_not_reported_as_a_failure_to_look(
        self, tmp_path, monkeypatch
    ):
        """The catch-all that turned unexpected failures into refusals also catches
        click's control flow, because `Exit` and `Abort` are `RuntimeError`
        subclasses. The trigger here is synthesized — nothing in the guarded block
        calls `ctx.exit()`, and `pair_completions` does not import click — so this
        pins the guard's shape rather than anyone's Ctrl-C experience: if a future
        edit puts a `ctx.exit()` inside it, the interrupt must still reach click."""
        from click.exceptions import Abort

        from click.testing import CliRunner

        from corvidae.commands import reconcile as cli_module
        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        def boom(*args, **kwargs):
            raise Abort()

        monkeypatch.setattr(cli_module, "pair_completions", boom)
        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        assert "reconcile failed before it could answer" not in result.output
        assert "Aborted!" in result.output, (
            "click has to see its own interrupt: passing it to the catch-all made "
            "Ctrl-C look like a refusal to answer, and letting the handler swallow "
            "it fell through to code that never ran"
        )
        assert result.exit_code != EXIT_UNABLE, (
            "an interrupt must not wear the code that means this command refused "
            "to answer"
        )


class TestReviewRoundFive:
    """Fifth pass of the review loop, on `0a5182bd`. No wrong pairing and no wrong
    partition; what it found was that two of my three new counters were pinned by
    nothing, and that the report's own printing sat outside the guard the previous
    round had built."""

    def test_a_non_finite_stamp_still_refuses_when_a_clean_pair_is_present(
        self, tmp_path
    ):
        """The `isfinite` site of the `unplaced` counter is the one whose removal
        restores a clean exit over an uncounted delivery: the record is dropped,
        the rest of the file pairs, and the run says 0. Pinned at the CLI because
        the exit code is the thing a monitor reads."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        nan = _completion("call-nan", task_id="t-nan")
        results = _results_file(
            tmp_path,
            [
                nan,
                _completion("call-ok", task_id="t-ok", ts=BASE + 1.0),
            ],
        )
        # Force the non-finite path rather than the missing-key path.
        with open(results, "r+", encoding="utf-8") as fh:
            body = fh.read().replace(f'"ts": {BASE}', '"ts": NaN', 1)
            fh.seek(0)
            fh.write(body)
            fh.truncate()
        db = _session_db(tmp_path, [("call-ok", BASE + 2.0)])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "UNPLACED: 1 of 1" in result.output, result.output
        assert "delivered on time: 1" in result.output, result.output

    def test_an_unplaceable_record_is_not_reported_as_vacuous(self, tmp_path):
        """`scanned == 0` has two causes, and the printed sentence named the wrong
        one: a file whose only record carries a call id but no usable stamp did
        carry a call id, and telling the operator otherwise sends them to look for
        an old store instead of a damaged line."""
        from click.testing import CliRunner

        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        broken = _completion("call-unplaceable")
        broken["ts"] = "2026-11-29T18:31:00"
        results = _results_file(tmp_path, [broken])
        db = _session_db(tmp_path, [])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        assert result.exit_code == EXIT_UNABLE, result.output
        assert "VACUOUS" not in result.output, result.output
        assert "UNPLACED: 1 of 1" in result.output, result.output

        json_result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db, "--json"]
        )
        payload = json.loads(json_result.output)
        assert payload["scanned"] == 0
        assert payload["vacuous"] is False, (
            "`scanned == 0` here is caused by an unreadable stamp, not by a store "
            "written before the field existed; the two must not share a flag"
        )

    def test_a_reader_that_walks_away_does_not_rewrite_the_verdict(self, tmp_path, monkeypatch):
        """`corvidae reconcile tool-results ... | head -1` is a mundane way for an
        operator to look at this output. The reader leaves, `click.echo` raises
        `BrokenPipeError`, and that happened outside the guard — so the report said
        MISSING and the process exited 1 for the wrong reason, or, after the
        interpreter's own flush, exited 1 whatever the report said."""
        from click.testing import CliRunner

        from corvidae.commands import reconcile as cli_module
        from corvidae.commands.reconcile import EXIT_STALLED, reconcile_command

        calls = {"n": 0}
        real_echo = cli_module.click.echo

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] > 1:
                raise BrokenPipeError(32, "Broken pipe")
            return real_echo(*args, **kwargs)

        monkeypatch.setattr(cli_module.click, "echo", flaky)
        # A store with nothing wrong in it, deliberately: click's own main() has an
        # EPIPE path that exits 1, and 1 is this command's "there is a gap" code.
        # With a gap in the fixture the click path and the correct verdict are both
        # 1 and the test cannot tell them apart, which is how it passed once with
        # the handler disabled.
        # The verdict is STALLED (2), not CLEAN (0): click exits 0 when a callback
        # simply returns, so a 0 here would also be produced by a handler that
        # swallowed the pipe error and never reached `ctx.exit(code)`. 2 is a code
        # only the report's own verdict produces.
        results = _results_file(tmp_path, [_completion("call-slow")])
        db = _session_db(tmp_path, [("call-slow", BASE + 400.0)])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        assert result.exit_code == EXIT_STALLED, (
            "a reader leaving must not change what was found: "
            f"{result.exit_code} {result.output!r}"
        )
        assert not isinstance(result.exception, BrokenPipeError), result.output

    def test_the_past_horizon_lookup_is_fetched_within_the_scan_bound(
        self, tmp_path, monkeypatch
    ):
        """`late_after` decides what counts as late; it must not decide how far the
        query looks, or asking for a patient verdict asks for an unbounded scan. The
        partition outcome is identical either way — that is what makes this worth
        pinning directly — so the assertion is on the bound that was actually
        handed to the second query."""
        from corvidae import reconcile as reconcile_module

        seen: list[float] = []
        real_lookup = reconcile_module._lookup_beyond

        def spy(conn, ids, after=None):
            # The call site passes the bound positionally; mirror that or the spy
            # is the only thing in the repo that knows the parameter name.
            seen.append(after)
            return real_lookup(conn, ids, after)

        monkeypatch.setattr(reconcile_module, "_lookup_beyond", spy)
        results = _results_file(
            tmp_path, [_completion("call-a", ts=BASE), _completion("call-b", ts=BASE + 10.0)]
        )
        db = _session_db(tmp_path, [("call-a", BASE + 1.0)])

        pair_completions(
            results_path=results,
            session_db=db,
            late_after=90_000.0,
            delivery_lookahead=30.0,
        )

        assert seen, "the past-horizon lookup never ran, so this proves nothing"
        # A tolerance check on the tolerance: `pytest.approx` defaults to rel=1e-6,
        # which at epoch scale is about 1,800 s. `abs=` alone is pure absolute, and this
        # line proves that rather than trusting the pytest manual.
        assert seen[0] != pytest.approx(seen[0] + 5.0, abs=0.5)
        # Equality, not an upper bound: `<=` was satisfied by `_lookup_beyond(..., 0)`,
        # which re-scans the whole table and is the very cost this asserts against.
        assert seen[0] == pytest.approx(BASE + 10.0 + 30.0, abs=0.5), (
            f"the past-horizon query was handed a different bound: {seen[0]!r}"
        )

    def test_a_write_failure_that_is_not_a_broken_pipe_refuses(self, tmp_path, monkeypatch):
        """`| head -1` is one way a write fails. `> /var/log/reconcile.txt` on a full
        filesystem is another, and there the reader never left: the write itself
        failed. That must not answer the gap code either, or a disk problem is
        reported as a tool result that never reached the conversation."""
        import errno

        from click.testing import CliRunner

        from corvidae.commands import reconcile as cli_module
        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        real_echo = cli_module.click.echo

        def enospc(*args, **kwargs):
            # stdout is the disk-full stream; stderr stays writable, otherwise the
            # refusal this asserts on has nowhere to be printed.
            if kwargs.get("err"):
                return real_echo(*args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(cli_module.click, "echo", enospc)
        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [("call-a", BASE + 1.0)])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        # click 8.5 keeps the 2 streams apart in CliRunner (`result.output` is
        # stdout only), and a refusal is written to stderr on purpose.
        written = result.output + (getattr(result, "stderr", None) or "")
        assert result.exit_code == EXIT_UNABLE, written
        assert "could not write the report" in written, repr(written)

    def test_an_empty_call_id_is_not_a_gap(self, tmp_path):
        """The predicate that decides `unplaced` tested truthiness while the one that
        decides candidacy tested `is None`. A writer that put `""` in the field was
        therefore a candidate whose delivery could never match by construction, and
        the report called that a missing tool result."""
        rec = _completion("")
        path = _results_file(tmp_path, [rec])
        db = _session_db(tmp_path, [])

        report = pair_completions(results_path=path, session_db=db)

        assert report.missing == [], (
            "an empty id cannot be paired with anything; reporting it as a gap "
            "sends an operator to look for a delivery that never existed"
        )
        assert report.unpairable == 1
        assert report.unplaced == 0
        assert report.scanned == 0

    def test_a_stream_that_cannot_encode_the_report_refuses(self, tmp_path, monkeypatch):
        """`UnicodeEncodeError` is a `ValueError`, not an `OSError`, so the clause
        that catches a full disk does not catch it. A report carrying a non-ASCII
        description — a filename, a quoted error, half of the reason a tool call
        exists — written to an ASCII stdout would escape and exit 1, the gap code,
        for a description the terminal could not draw."""
        from click.testing import CliRunner

        from corvidae.commands import reconcile as cli_module
        from corvidae.commands.reconcile import EXIT_UNABLE, reconcile_command

        real_echo = cli_module.click.echo

        def unencodable(*args, **kwargs):
            # stderr keeps the real echo, or the refusal this asserts on has nowhere
            # to be written and the assertion silently checks an empty string.
            if kwargs.get("err"):
                return real_echo(*args, **kwargs)
            # The codec argument is a name, not a CodecInfo: passing
            # codecs.lookup("ascii") here raises TypeError inside the stub and the
            # command then exits 1 for a bug in the test.
            raise UnicodeEncodeError(
                "ascii", "réparé", 1, 2, "ordinal not in range(128)"
            )

        monkeypatch.setattr(cli_module.click, "echo", unencodable)
        results = _results_file(tmp_path, [_completion("call-a")])
        db = _session_db(tmp_path, [("call-a", BASE + 1.0)])

        result = CliRunner().invoke(
            reconcile_command, ["tool-results", "--results", results, "--db", db]
        )

        written = result.output + (getattr(result, "stderr", None) or "")
        assert result.exit_code == EXIT_UNABLE, written
        assert "could not write the report" in written, repr(written)
        # Why 2 exception types are named on that clause: an `except OSError` alone
        # cannot catch this, and a reader should not have to trust the comment.
        assert not issubclass(UnicodeEncodeError, OSError)
