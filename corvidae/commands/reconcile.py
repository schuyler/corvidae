"""``corvidae reconcile`` — ask the stores what reached the conversation.

Second-process discipline follows ``corvidae/commands/redact.py``: its own
read-only connection, ``PRAGMA busy_timeout``, no schema creation, and a clear
notice instead of a traceback when a surface is missing.

Forms:
    corvidae reconcile tool-results --results state/task-results.jsonl \\
        --db state/sessions.db [--since 2026-11-29T18:31:00] [--until ...] \\
        [--late-after 30] [--json]

Exit codes: 0 with no missing completion, 1 with at least one. A run that found
nothing to pair exits 0 as well and prints ``VACUOUS`` — a clean result over an
empty store proves nothing, and the point of this command is that nobody has to
read my narration to know whether a delivery happened (corvidae#1384).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import click

from corvidae.reconcile import (
    DEFAULT_LATE_AFTER_SECONDS,
    PairingReport,
    pair_completions,
)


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


def _format_epoch(seconds: float | None) -> str:
    if seconds is None:
        return "unbounded"
    return f"{seconds:.3f} ({datetime.fromtimestamp(seconds).isoformat()})"


def _print_report(report: PairingReport) -> None:
    click.echo(f"completions paired: {report.scanned}")
    click.echo(f"  late_after: {report.late_after:g}s")
    click.echo(
        f"  unpairable (no tool_call_id, or written before corvidae#1384): "
        f"{report.unpairable}"
    )
    if report.malformed:
        click.echo(f"  malformed lines skipped: {report.malformed}")
    click.echo(f"  delivered on time: {len(report.delivered)}")
    click.echo(f"  delivered late: {len(report.late)}")
    click.echo(f"  MISSING: {len(report.missing)}")

    for pair in report.late:
        click.echo(
            f"  LATE {pair.tool_call_id} task={pair.task_id} "
            f"elapsed={pair.elapsed:g}s"
        )
    for gap in report.missing:
        click.echo(
            f"  MISSING {gap.tool_call_id} task={gap.task_id} "
            f"completed={_format_epoch(gap.completed_at)} {gap.description!r}"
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
    type=float,
    help="Seconds a delivery may take before it is reported late.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the report as JSON.")
@click.pass_context
def tool_results(ctx, results_path, db_path, since, until, late_after, as_json):
    """Report tool completions with no matching ``role: tool`` delivery row."""
    since_ts = _parse_time(since, name="--since") if since is not None else None
    until_ts = _parse_time(until, name="--until") if until is not None else None

    if not Path(db_path).exists():
        raise click.ClickException(f"no session database at {db_path}")

    try:
        report = pair_completions(
            results_path=results_path,
            session_db=db_path,
            since=since_ts,
            until=until_ts,
            late_after=late_after,
        )
    except sqlite3.OperationalError as exc:
        # Most likely a database without message_log (a fresh or foreign file).
        raise click.ClickException(
            f"cannot read message_log from {db_path}: {exc}"
        ) from exc
    except FileNotFoundError as exc:
        raise click.ClickException(f"cannot read {results_path}: {exc}") from exc

    if as_json:
        click.echo(json.dumps(asdict(report), indent=2, default=str))
    else:
        _print_report(report)

    ctx.exit(1 if report.missing else 0)
