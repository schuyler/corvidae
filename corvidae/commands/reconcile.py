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
    4  the command could not look. The causes an operator can act on: a missing or
       unreadable results file, a session database it cannot read, a damaged line
       outside the file's tail, a record naming a call id it cannot time, a report
       it cannot write. Anything else that stops this module answering also exits 4,
       including a bug inside it, and the message names the exception type.

Those are the codes this command *chooses*. Some failure paths exit with click's own
code instead, and those collide with the verdicts: an interrupt (Ctrl-C) exits 1,
which is also MISSING; a usage error (`--late-after -5`, an unknown option) exits 2,
which is also STALLED (`UsageError.exit_code` is 2 on click 8.5.0); `--help` exits 0,
which is also CLEAN. None of them is a claim about a delivery.

In text output the line shapes separate them. Every report this command prints begins
with its count lines and then, only where there is something to report, one item line
per completion: `  MISSING <tool_call_id> task=` against the count counterpart
`  MISSING: <n>`, and `  LATE <id> task=` / `  BEYOND-LOOKAHEAD <id> task=` against
`  delivered late:` / `  delivered beyond lookahead:`. So a 1 is a real gap when an
item line follows the counts, or when a truncated report still shows `  MISSING: <n>`
above zero — unless the same output shows `  UNPLACED:`, which is refused at 4 ahead
of any gap. A 2 is a real stall on the strength of a `  LATE ` or `  BEYOND-LOOKAHEAD `
line. Codes 0 and 3 print no item lines by construction, so CLEAN is told apart from
`--help` by the report being there at all: `--help` never reaches this output. A
reader who pipes to `head` closes the pipe early; the command catches that itself and
still exits with the verdict it computed, so a truncated report is a short report, not
a refusal. Read `--json` by `exit_code` beside the `missing`, `late` and
`beyond_lookahead` arrays, where no line shape is involved. If this paragraph and the
code ever disagree, the code wins and this is a bug.

A torn line is forgiven only at the unterminated tail of the results file, which
is what a daemon mid-append looks like, and is printed as a counted malformed line.
A torn line anywhere else is code 4: a record was destroyed, and the record it
destroyed might be the undelivered one this command exists to go looking for.

``scanned == 0`` (code 3, VACUOUS) means the file was readable and every record in
the window answered no tool call — typically a store written before corvidae#1384.
It does not mean the file could not be read; that is code 4, and the two are never
the same answer.

A record that names a ``tool_call_id`` but carries no usable ``ts`` is counted as
``unplaced`` and answers code 4, ahead of vacuity and of gaps: the counts would be
incomplete, and an incomplete count is not a verdict about anyone's delivery.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import click

from corvidae.reconcile import (
    DEFAULT_CLOCK_TOLERANCE_SECONDS,
    ResultsFileBroken,
    DEFAULT_LATE_AFTER_SECONDS,
    PairingReport,
    pair_completions,
)

EXIT_CLEAN = 0
EXIT_MISSING = 1
EXIT_STALLED = 2
EXIT_VACUOUS = 3
EXIT_UNABLE = 4


def _finite(_ctx, param, value):
    """Refuse ``nan`` and ``inf`` on the float options.

    ``click.FloatRange(min=0)`` lets both through, because ``0 > nan`` is False.
    A non-finite threshold is not a loose threshold: a poisoned bound turns into
    SQL NULL, ``timestamp >= NULL`` is never true, and every completion in the
    file comes back MISSING.
    """
    if value is not None and not math.isfinite(value):
        raise click.BadParameter(f"{param.name} must be finite, not {value!r}")
    return value


def _parse_time(value: str, *, name: str) -> float:
    """Accept epoch seconds or an ISO-8601 timestamp for a window bound."""
    try:
        epoch = float(value)
    except ValueError:
        epoch = None
    if epoch is not None:
        if not math.isfinite(epoch):
            raise click.BadParameter(f"{name} must be finite, not {value!r}")
        return epoch
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError as exc:
        raise click.BadParameter(
            f"{name} must be epoch seconds or ISO-8601, not {value!r}"
        ) from exc


def _format_epoch(seconds: float) -> str:
    try:
        iso = datetime.fromtimestamp(seconds).isoformat()
    except (OverflowError, OSError, ValueError):
        # A finite-but-absurd stamp (1e18) is still a completion that went
        # undelivered, and the report has to say so. Crashing on the pretty-print
        # would answer the gap exit code with a traceback instead of a gap.
        return f"{seconds:.3f} (out-of-range)"
    return f"{seconds:.3f} ({iso})"


def _exit_code(report: PairingReport) -> int:
    if report.unplaced:
        # Ahead of vacuity and of gaps: records that name a call id this module
        # could not place in time mean the counts below are incomplete, and an
        # incomplete count is not a verdict about anyone's delivery.
        return EXIT_UNABLE
    if report.is_vacuous:
        return EXIT_VACUOUS
    if report.missing:
        return EXIT_MISSING
    if report.is_stalled:
        return EXIT_STALLED
    return EXIT_CLEAN


def _emit(report: PairingReport, *, as_json: bool, code: int, unable) -> None:
    """Print the report, or refuse it if it cannot be serialized.

    The `unable` path does not return: it calls `ctx.exit()`, which raises click's
    `Exit`. Declaring an int return here once implied the caller could see a refusal
    coming back as a value, which it never can.
    """
    if not as_json:
        _print_report(report)
        return
    payload = asdict(report)
    # is_vacuous and is_stalled are properties, not fields: asdict() drops them,
    # and a JSON consumer is exactly who needs the distinction.
    # Matches the printed line: with an unplaceable record present, `scanned == 0`
    # has a different cause, and a monitor should not see "vacuous" for it.
    payload["vacuous"] = report.is_vacuous and not report.unplaced
    payload["stalled"] = report.is_stalled
    payload["exit_code"] = code
    try:
        # allow_nan=False: a stray NaN in a report must not become the bare
        # `Infinity` token that json.dumps would emit, because that is not valid
        # JSON and a monitor parsing the stream would die on it.
        click.echo(json.dumps(payload, indent=2, default=str, allow_nan=False))
    except ValueError as exc:
        # A non-finite value in the report means a stamp this module should have
        # rejected, and emitting `Infinity` would hand a monitor invalid JSON.
        unable(f"report contains a non-finite value, refusing JSON: {exc}")


def _print_report(report: PairingReport) -> None:
    click.echo(f"completions paired: {report.scanned}")
    click.echo(f"  late_after: {report.late_after:g}s")
    click.echo(f"  clock_tolerance: {report.clock_tolerance:g}s")
    click.echo(
        "  unpairable (tool_call_id absent, null, or empty, which includes any "
        f"record written before corvidae#1384): {report.unpairable}"
    )
    if report.malformed:
        click.echo(f"  malformed lines skipped: {report.malformed}")
    if report.unplaced:
        click.echo(
            f"  UNPLACED: {report.unplaced} of {report.malformed} unreadable "
            "line(s) name a tool_call_id but carry no usable ts. They are not "
            "evidence of a gap, and no window can exclude them: without a "
            "timestamp there is nothing to scope to. Repair or rotate the "
            "results file to clear this code."
        )
    click.echo(f"  delivered on time: {len(report.delivered)}")
    click.echo(f"  delivered late: {len(report.late)}")
    click.echo(f"  delivered beyond lookahead: {len(report.beyond_lookahead)}")
    click.echo(f"  MISSING: {len(report.missing)}")
    if report.unpairable_deliveries:
        click.echo(
            f"  UNPAIRABLE-DELIVERIES: {report.unpairable_deliveries} role:tool "
            "row(s) in this window carry no usable tool_call_id. The delivery "
            "landed; what is missing is the record of which call it answers. So "
            "this is not evidence that a delivery was lost, and a MISSING above "
            "may be one of these rows: the thing to repair is the writer, not the "
            "transcript."
        )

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
    if report.is_vacuous and not report.unplaced:
        # `not unplaced` matters. With an unplaceable record in the file the
        # reason nothing was scanned is not "no completion carried a call id", and
        # this line would print over a file that did carry ids and could not be
        # read as timed. The UNPLACED line and code 4 are that file's answer.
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
    callback=_finite,
    help="Seconds a delivery may take before it is reported late.",
)
@click.option(
    "--clock-tolerance",
    default=DEFAULT_CLOCK_TOLERANCE_SECONDS,
    show_default=True,
    type=click.FloatRange(min=0),
    callback=_finite,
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
        # A refusal has to be emitted even when the channel it goes to is the thing
        # that broke: a CLI that tracebacks while reporting a write failure would
        # answer the gap code, which is the whole thing this handler exists to stop.
        try:
            click.echo(message, err=True)
        except OSError:
            pass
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
    except ResultsFileBroken as exc:
        # Damage in the body of the audit file: one line of the report is a hole,
        # and the hole could be the missing delivery. Never answer "no gaps".
        return unable(f"{results_path} is damaged: {exc}")
    except sqlite3.ProgrammingError as exc:
        # Our own SQL or binding mistake, not the operator's file. Reporting it as
        # "cannot read" would send them to look at their database.
        return unable(f"bug in corvidae.reconcile, not in {db_path}: {exc}")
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
    except (click.exceptions.Exit, click.exceptions.Abort):
        # Click's own control flow: `ctx.exit()` and an interrupted run. Both are
        # RuntimeError subclasses, so the catch-all below would otherwise report
        # someone pressing Ctrl-C as a failure to look, with the unable code.
        raise
    except Exception as exc:  # noqa: BLE001
        # The last resort has to be a refusal. Anything this command fails to
        # catch would exit 1, and 1 is the code that means "a delivery did not
        # happen" — a monitor cannot tell a traceback from a missing tool result.
        return unable(
            f"reconcile failed before it could answer: {type(exc).__name__}: {exc}"
        )

    code = _exit_code(report)
    try:
        _emit(report, as_json=as_json, code=code, unable=unable)
    except BrokenPipeError:
        # The reader left, which is what `| head -1` does to a long report. The
        # verdict was computed before anyone read it, so their leaving must not
        # rewrite it. Redirecting stdout to devnull is what keeps the interpreter's
        # own flush-at-exit from printing a second error, but it needs a real file
        # descriptor: under a captured stdout there is nothing to redirect, and the
        # attempt must not become a new failure on the way out.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except OSError:
            pass
    except (OSError, UnicodeError) as exc:
        # Not a reader leaving: the write itself failed. `> file` on a full disk, a
        # device error, a quota — none of that is a verdict about anyone's delivery,
        # and escaping would print a traceback and exit 1, which in this contract
        # means "a completion has no delivery row".
        #
        # `UnicodeError` is listed because it is a `ValueError`, not an `OSError`, so
        # the clause above would not catch it. On the reachability: measured at
        # 00:49:56 PST, the console script under `PYTHONIOENCODING=ascii:strict`
        # writes non-ASCII descriptions as raw UTF-8 and never raises here, because
        # click 8.5's writer ignores the declared encoding. So this half of the
        # clause is insurance for a caller that redirects `click.echo` at a stream
        # which does raise, not a fix for a live console path. Its test synthesizes
        # the raise and says so.
        return unable(f"could not write the report: {type(exc).__name__}: {exc}")
    ctx.exit(code)
