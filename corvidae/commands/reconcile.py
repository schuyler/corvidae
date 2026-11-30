"""``corvidae reconcile`` — ask the stores what reached the conversation.

Second-process discipline follows ``corvidae/commands/redact.py``: its own
read-only connection, ``PRAGMA busy_timeout``, no schema creation, and a clear
message instead of a traceback when a surface is missing.

Forms:
    corvidae reconcile tool-results --results state/task-results.jsonl \\
        --db state/sessions.db [--since 2026-11-29T18:31:00] [--until ...] \\
        [--late-after 30] [--clock-tolerance 2] [--json]

Exit codes are part of the contract, because the point of the command is that a
monitor — not just my narration — can act on the answer:
    0  nothing was paired into a gap or a stall
    1  at least one completion has no delivery row
    2  everything was delivered, but something late or beyond the lookahead
    3  VACUOUS: no completion in the window carried a call id, so the run
       proved nothing (a clean exit here would be a false reassurance)
    4  the command could not run: a missing results file, or a session
       database it cannot read

A malformed line is counted and printed but never changes the exit code: while a
daemon is writing, the final line of the results file is routinely mid-write, so
treating one partial line as a failure would make every concurrent run noisy. A
file where nothing could be read at all yields ``scanned == 0``, which is VACUOUS
(code 3) — the run that proves nothing announces itself.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import click

from corvidae.reconcile import (
    DEFAULT_CLOCK_TOLERANCE_SECONDS,
    DEFAULT_LATE_AFTER_SECONDS,
    PairingReport,
    pair_completions,
)

EXIT_CLEAN = 0
EXIT_MISSING = 1
EXIT_STALLED = 2
EXIT_VACUOUS = 3
EXIT_UNABLE = 4


def _parse_time(value: str, *, name: str) -> float:
    """Accept epoch seconds or an ISO-8601 timestamp for a window bound."""
    try:
        return float(value)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError as exc:
        raise click.BadParameter(
            f"{name} must be epoch seconds or ISO-8601, not {value!r}"
        ) from exc


def _format_epoch(seconds: float) -> str:
    return f"{seconds:.3f} ({datetime.fromtimestamp(seconds).isoformat()})"


def _exit_code(report: PairingReport) -> int:
    if report.is_vacuous:
        return EXIT_VACUOUS
    if report.missing:
        return EXIT_MISSING
    if report.is_stalled:
        return EXIT_STALLED
    return EXIT_CLEAN


def _print_report(report: PairingReport) -> None:
    click.echo(f"completions paired: {report.scanned}")
    click.echo(f"  late_after: {report.late_after:g}s")
    click.echo(f"  clock_tolerance: {report.clock_tolerance:g}s")
    click.echo(
        f"  unpairable (no tool_call_id, or written before corvidae#1384): "
        f"{report.unpairable}"
    )
    if report.malformed:
        click.echo(f"  malformed lines skipped: {report.malformed}")
    click.echo(f"  delivered on time: {len(report.delivered)}")
    click.echo(f"  delivered late: {len(report.late)}")
    click.echo(f"  delivered beyond lookahead: {len(report.beyond_lookahead)}")
    click.echo(f"  MISSING: {len(report.missing)}")

    for pair in report.late:
        click.echo(
            f"  LATE {pair.tool_call_id} task={pair.task_id} "
            f"elapsed={pair.elapsed:g}s"
        )
    for pair in report.beyond_lookahead:
        click.echo(
            f"  BEYOND-LOOKAHEAD {pair.tool_call_id} task={pair.task_id} "
            f"elapsed={pair.elapsed:g}s"
        )
    for gap in report.missing:
        suffix = f" duplicate_of={gap.duplicate_of}" if gap.duplicate_of else ""
        click.echo(
            f"  MISSING {gap.tool_call_id} task={gap.task_id} "
            f"completed={_format_epoch(gap.completed_at)} {gap.description!r}{suffix}"
        )
    if report.is_vacuous:
        click.echo(
            "VACUOUS: no completion in this window carried a tool_call_id, so a "
            "clean result here proves nothing about delivery."
        )


@click.group("reconcile")
@click.pass_context
def reconcile_command(ctx) -> None:
    """Cross-check what the durable records claim against what was delivered."""
    ctx.ensure_object(dict)


@reconcile_command.command("tool-results")
@click.option(
    "--results",
    "results_path",
    required=True,
    type=click.Path(dir_okay=False),
    help="The daemon.task_results_path JSONL file.",
)
@click.option(
    "--db", "db_path", required=True, type=click.Path(dir_okay=False), help="sessions.db"
)
@click.option("--since", default=None, help="Epoch seconds or ISO-8601 lower bound.")
@click.option("--until", default=None, help="Epoch seconds or ISO-8601 upper bound.")
@click.option(
    "--late-after",
    default=DEFAULT_LATE_AFTER_SECONDS,
    show_default=True,
    type=click.FloatRange(min=0),
    help="Seconds a delivery may take before it is reported late.",
)
@click.option(
    "--clock-tolerance",
    default=DEFAULT_CLOCK_TOLERANCE_SECONDS,
    show_default=True,
    type=click.FloatRange(min=0),
    help="Seconds a delivery may predate the completion it answers.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the report as JSON.")
@click.pass_context
def tool_results(
    ctx, results_path, db_path, since, until, late_after, clock_tolerance, as_json
):
    """Report tool completions with no matching ``role: tool`` delivery row."""
    since_ts = _parse_time(since, name="--since") if since is not None else None
    until_ts = _parse_time(until, name="--until") if until is not None else None

    def unable(message: str):
        click.echo(message, err=True)
        return ctx.exit(EXIT_UNABLE)

    if not Path(db_path).exists():
        return unable(f"no session database at {db_path}")
    if not Path(results_path).exists():
        # A missing audit file is not an empty one: answering "no gaps" for it
        # would be the exact false reassurance this command exists to prevent.
        return unable(f"no task-results file at {results_path}")

    try:
        report = pair_completions(
            results_path=results_path,
            session_db=db_path,
            since=since_ts,
            until=until_ts,
            late_after=late_after,
            clock_tolerance=clock_tolerance,
        )
    except sqlite3.DatabaseError as exc:
        # DatabaseError is sqlite3's base class: a file that is not a database,
        # a corrupt page, or a missing message_log. Exiting 1 here would report
        # the contract's "there is a gap" for what is really "could not look".
        return unable(
            f"cannot read message_log from {db_path}: {exc} "
            "(is this a corvidae session database?)"
        )
    except OSError as exc:
        return unable(f"cannot read {results_path}: {exc}")

    code = _exit_code(report)
    if as_json:
        payload = asdict(report)
        # is_vacuous and is_stalled are properties, not fields: asdict() drops
        # them, and a JSON consumer is exactly who needs the distinction.
        payload["vacuous"] = report.is_vacuous
        payload["stalled"] = report.is_stalled
        payload["exit_code"] = code
        click.echo(json.dumps(payload, indent=2, default=str))
    else:
        _print_report(report)

    ctx.exit(code)
