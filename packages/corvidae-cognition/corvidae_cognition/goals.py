"""GoalsPlugin — the agent's open goals, kept in SQLite and shown to the heartbeat (#133).

Goals are agent-wide. Open goals reach the agent in the heartbeat's beat
and nowhere else (#1091): goals' beat section lists the frontmost
open or in-progress goals, every beat (2026-11-19 beat-size spec).
Retired, blocked and waiting goals stay on the board (list_goals) but off
the beat. Retiring a goal writes a memory record of the conclusion first,
so no goal is retired without its record.

Tools:
  add_goal / update_goal / retire_goal — one per verb, so a channel can
  disable creation alone.

Operator: ``corvidae goals --db PATH seed TEXT`` inserts a goal from a
second process; the daemon reads the table every beat.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite
import click

from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl, hookspec
from corvidae.persistence import PersistencePlugin
from corvidae.session_writer import MAX_WRITE_DEADLINE_S, WriteCursor
from corvidae.tool import Tool, tool_to_schema
from corvidae_cognition.config_keys import read_count, read_prompt
from corvidae_cognition.memory import MemoryPlugin

logger = logging.getLogger("corvidae.goals")

# Importance of a retirement record; at 1.0 it stays above the retention
# floor, so a concluded purpose stays retrievable.
RETIRED_GOAL_IMPORTANCE = 1.0

GOALS_DDL = """
CREATE TABLE IF NOT EXISTS goals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    retired_at REAL,
    memory_id INTEGER,
    status TEXT NOT NULL DEFAULT 'open',
    position REAL NOT NULL DEFAULT 0,
    origin_channel TEXT
)
"""

#: Valid status values for an open goal.
VALID_STATUSES = ("open", "in-progress", "blocked", "waiting")
#: The status a retired goal's row carries. Not in ``VALID_STATUSES``: it is not
#: something ``set_goal_status`` sets, and offering it there would only produce
#: "no open goal #N" after the call had validated (#1119).
RETIRED_STATUS = "retired"


@dataclass(frozen=True)
class Goal:
    """One row of the goals table."""

    id: int
    text: str
    created_at: float
    updated_at: float
    retired_at: float | None
    memory_id: int | None
    status: str = "open"
    position: float = 0.0
    origin_channel: str | None = None


def _collapse(text: str) -> str:
    """Collapse whitespace runs (newlines included) to one space."""
    return " ".join(text.split())


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


#: How many open or in-progress goals a beat shows when
#: ``goals.heartbeat_limit`` is absent (2026-11-19 beat-size spec).
DEFAULT_BEAT_GOAL_LIMIT = 5

#: The pick rule goals adds to every beat (PRD §3.7 Goals and Heartbeat).
#: prompts/heartbeat-goals.md is the documented copy.
GOALS_INSTRUCTION = (
    "Goals are your work queue, and the beat shows the front of it: the "
    "frontmost open or in-progress goals, front of the queue first. Work the "
    "front: if a goal is marked in-progress, resume it; otherwise take the "
    "first listed goal and advance it. If a goal is done, retire it. "
    "Don't take up again a goal you retired unless something new has "
    "changed. Act only when the assessment warrants it — a beat "
    "with nothing to advance is fine."
)


class GoalsSpec:
    """Hooks the goals plugin owns."""

    @hookspec
    async def on_goals_state_changed(
        self,
        goal_id: int,
        kind: str,
        old_status: str,
        new_status: str,
        origin_channel: str | None,
        actor_channel: str,
        conclusion: str | None,
    ) -> None:
        """Fired after a goal state change commits.

        `kind` is "status" or "retired". `conclusion` is None for status
        changes. `origin_channel` is the channel that created the goal.
        `actor_channel` is the channel whose turn made the change.
        """


class GoalsPlugin(CorvidaePlugin):
    """Goals table, the goal tools, and goals' section of the heartbeat's beat."""

    hookspecs = GoalsSpec
    depends_on = frozenset({"persistence", "memory", "clock"})
    # The heartbeat owns the hook spec goals' beat section implements; it is
    # optional so a config without a heartbeat starts quietly (#1079).
    # planning owns resolve_planning_goals, which goals
    # answers; optional for the same reason (#1181).
    optional_depends_on = frozenset({"heartbeat", "planning"})

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm
        self._schema_ready = False
        # Serializes the read-check-write of a goal's state: retire_goal,
        # set_goal_status and update_goal take it from their check through their UPDATE, so two
        # racing calls can't both pass the check (an orphan retirement record, or
        # two changes reporting the same old_status). Hooks fire after release.
        # shortcut: one lock for every goal, and retire_goal holds it across the
        # embedding call in write_record; retirements are rare, so move to a
        # per-goal lock if they ever become frequent.
        self._state_lock = asyncio.Lock()
        self._beat_goal_limit = DEFAULT_BEAT_GOAL_LIMIT
        self._instruction = GOALS_INSTRUCTION

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        # The beat's two goals settings; the heartbeat.* spellings are retired
        # but still read. Validated here so a bad value fails startup.
        self._beat_goal_limit = read_count(
            config,
            "goals.heartbeat_limit",
            "",
            DEFAULT_BEAT_GOAL_LIMIT,
            "goals",
        )
        # The beat's retired-goals review was removed (owner spec, 2026-11-19).
        # Its keys configure nothing - refuse them loudly, per the removed-key
        # precedent (channel.py's _REMOVED_REASONING_KEY).
        for dead in ("goals.heartbeat_retired_limit", "heartbeat.retired_goal_limit"):
            block, _, key = dead.partition(".")
            if isinstance(config.get(block), dict) and key in config[block]:
                raise ValueError(
                    f"agent.yaml: {dead} was removed; the beat no longer reviews "
                    "retired goals. Delete the key."
                )
        self._instruction = read_prompt(
            config,
            "goals.heartbeat_instruction",
            "heartbeat.goals_instruction",
            GOALS_INSTRUCTION,
        )

    @hookimpl(trylast=True)
    async def on_heartbeat_collect_prompts(self, channel) -> str | None:
        """Goals' beat section: the goal list, then the pick rule.

        The list goes out in full every beat, so a stale copy can't outlive
        a change. Only open and in-progress goals, capped at
        ``goals.heartbeat_limit``; retired, blocked and waiting goals stay
        on the board, off the beat (2026-11-19 spec; list_goals shows all).
        """
        parts: list[str] = []
        # Open goals reach the agent here and nowhere else (#1091).
        open_list = await self._goals_list_text()
        if open_list:
            parts.append(open_list)
        parts.append(self._instruction)
        return "\n\n".join(parts)

    @hookimpl
    async def on_start(self, config: dict) -> None:
        """Create the table now, or on first use if the DB isn't open yet."""
        try:
            await self._ensure_schema()
        except Exception:
            logger.warning("goals schema creation deferred", exc_info=True)

    def _memory(self) -> MemoryPlugin:
        return get_dependency(self.pm, "memory", MemoryPlugin)

    def _persistence(self) -> PersistencePlugin:
        """The persistence plugin: writes go through its route, reads on its reader."""
        return get_dependency(self.pm, "persistence", PersistencePlugin)

    async def _ensure_schema(self) -> aiosqlite.Connection | None:
        """Create the table (or migrate it); returns the read connection, or
        None when the store isn't open yet."""
        persistence = self._persistence()
        db = persistence.db
        if db is None or persistence.writer is None:
            return None
        if not self._schema_ready:
            # Schema unit: create the table and add any column an older table
            # lacks, all in one transaction.
            def schema(cur: WriteCursor) -> None:
                cur.execute(GOALS_DDL)
                cols = {row[1] for row in cur.execute("PRAGMA table_info(goals)").rows}
                if "status" not in cols:
                    cur.execute(
                        "ALTER TABLE goals ADD COLUMN status TEXT NOT NULL DEFAULT 'open'"
                    )
                    logger.info("goals: migrated existing table (added status column)")
                if "position" not in cols:
                    # Existing goals keep id order: position = id.
                    cur.execute(
                        "ALTER TABLE goals ADD COLUMN position REAL NOT NULL DEFAULT 0"
                    )
                    cur.execute("UPDATE goals SET position = id WHERE position = 0")
                    logger.info("goals: migrated existing table (added position column)")
                if "origin_channel" not in cols:
                    cur.execute("ALTER TABLE goals ADD COLUMN origin_channel TEXT")
                    logger.info(
                        "goals: migrated existing table (added origin_channel column)"
                    )

            await persistence.write(
                schema, owner="goals", deadline_s=MAX_WRITE_DEADLINE_S
            )
            self._schema_ready = True
        return db

    async def _require_db(self) -> aiosqlite.Connection:
        db = await self._ensure_schema()
        if db is None:
            raise RuntimeError("goals: persistence database is not open")
        return db

    async def _all_goals(self) -> list[Goal]:
        """Every row, open and retired, in queue order (position, then id)."""
        db = await self._require_db()
        async with db.execute(
            "SELECT id, text, created_at, updated_at, retired_at, memory_id, status, "
            "position, origin_channel FROM goals ORDER BY position ASC, id ASC"
        ) as cursor:
            return [Goal(*row) for row in await cursor.fetchall()]

    async def _get(self, db: aiosqlite.Connection, goal_id: int) -> Goal | None:
        async with db.execute(
            "SELECT id, text, created_at, updated_at, retired_at, memory_id, status, "
            "position, origin_channel FROM goals WHERE id = ?",
            (goal_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return Goal(*row) if row else None

    async def _check_open(self, db: aiosqlite.Connection, goal_id: int) -> Goal | str:
        """The open goal, or the error text for an unknown or retired id."""
        goal = await self._get(db, goal_id)
        if goal is None:
            return (
                f"Error: no open goal #{goal_id}; "
                "call list_goals for the open ids"
            )
        if goal.retired_at is not None:
            return (
                f"Error: goal #{goal_id} is already retired; add a new goal instead"
            )
        return goal

    def _now(self) -> float:
        from corvidae.clock import Clock

        return get_dependency(self.pm, "clock", Clock).now()

    async def _fire_state_changed(
        self,
        goal_id: int,
        kind: str,
        old_status: str,
        new_status: str,
        origin_channel: str | None,
        actor_channel: str,
        conclusion: str | None,
    ) -> None:
        """Fire the on_goals_state_changed hook after a state change commits.

        Never raises because a subscriber's Exception failed: observe hooks are
        fail-soft, so PolicyAHook logs it with the plugin that raised and this
        call returns normally (#1094, #1097). Still possible, for example: a
        subscriber's non-Exception such as CancelledError, which is re-raised
        once the others finish; a wrapper registered on this observe hook, which
        dispatch refuses; and the caller's own bug, such as hookspecs that were
        never installed. A subscriber cannot undo the state change either way; it
        is committed before this runs.
        """
        await self.pm.ahook.on_goals_state_changed(
            goal_id=goal_id,
            kind=kind,
            old_status=old_status,
            new_status=new_status,
            origin_channel=origin_channel,
            actor_channel=actor_channel,
            conclusion=conclusion,
        )

    async def open_goals(self) -> list[dict]:
        """Open goals (not retired), front of the queue first. For the heartbeat's
        review and the planning lens (resolve_planning_goals).

        Each is {"id", "age_seconds", "summary", "status"}: the goal's id,
        age since creation on the kernel clock, its text and its status.
        """
        db = await self._require_db()
        now = self._now()
        async with db.execute(
            "SELECT id, text, created_at, status FROM goals "
            "WHERE retired_at IS NULL "
            "ORDER BY position ASC, id ASC"
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            {"id": gid, "age_seconds": max(0.0, now - created_at), "summary": text, "status": status}
            for gid, text, created_at, status in rows
        ]

    @hookimpl
    async def resolve_planning_goals(self) -> list[dict]:
        """Answer the planning lens's request for the open goal list (#1181)."""
        return await self.open_goals()

    @hookimpl
    def register_tools(self, tool_registry: list) -> None:
        plugin = self

        async def add_goal(text: str, position: str = "append", _ctx=None) -> str:
            """Add an open goal with outcome + pointer only; use set_goal_status for state. position: prepend (front of the queue) or append (default).

            position is 'prepend' (front of the queue, high priority) or
            'append' (back, the default). list_goals shows the open goals
            with their ids."""
            text = _collapse(text)
            if not text:
                return "Error: text is empty; say what the goal is"
            if position not in ("prepend", "append"):
                return f"Error: position must be 'prepend' or 'append', got {position!r}"
            await plugin._require_db()
            now = plugin._now()
            origin_channel = (
                _ctx.channel.id if _ctx is not None and _ctx.channel is not None else None
            )
            async with plugin._memory()._db_lock:
                # One INSERT picks the position in a subquery, so no other writer can
                # slip between reading the edge position and inserting at it.
                edge = (
                    "COALESCE((SELECT MIN(position) FROM goals), 0) - 1"
                    if position == "prepend"
                    else "COALESCE((SELECT MAX(position) FROM goals), 0) + 1"
                )

                # One INSERT; its row id is the goal's id.
                def insert(cur: WriteCursor) -> int | None:
                    return cur.execute(
                        "INSERT INTO goals (text, created_at, updated_at, position, origin_channel) "
                        f"VALUES (?, ?, ?, {edge}, ?)",
                        (text, now, now, origin_channel),
                    ).lastrowid

                goal_id = await plugin._persistence().write(insert, owner="goals")
            return f"Goal #{goal_id} added."

        async def update_goal(id: int, text: str, _ctx=None) -> str:
            """Replace the text of an open goal: outcome + pointer only — state belongs to set_goal_status, not the prose.

            list_goals shows the open goals with their ids."""
            text = _collapse(text)
            if not text:
                return "Error: text is empty; say what the goal is now"
            db = await plugin._require_db()
            # Hold the state lock from the open check through the UPDATE, so a
            # concurrent retire_goal can't land between them (lock order: state
            # lock, then memory's db lock, as in retire_goal).
            async with plugin._state_lock:
                checked = await plugin._check_open(db, id)
                if isinstance(checked, str):
                    return checked
                updated_at = plugin._now()

                # One UPDATE of the goal's text.
                def update(cur: WriteCursor) -> None:
                    cur.execute(
                        "UPDATE goals SET text = ?, updated_at = ? "
                        "WHERE id = ? AND retired_at IS NULL",
                        (text, updated_at, id),
                    )

                async with plugin._memory()._db_lock:
                    await plugin._persistence().write(update, owner="goals")
            return f"Goal #{id} updated."

        async def retire_goal(id: int, conclusion: str, _ctx=None) -> str:
            """Retire an open goal and record what you concluded; re-applying
            to a retired goal is a no-op that reports the existing record.
            conclusion is what you concluded and why, in the first person:
            'I concluded X, because Y'. list_goals shows the open goals with
            their ids."""
            if _ctx is None or _ctx.channel is None:
                return "Error: no channel context available"
            conclusion = conclusion.strip()
            if not conclusion:
                return (
                    "Error: conclusion is empty; say what you concluded and why"
                )
            async with plugin._state_lock:
                db = await plugin._require_db()
                checked = await plugin._get(db, id)
                if checked is None:
                    return (
                        f"Error: no open goal #{id}; "
                        "call list_goals for the open ids"
                    )
                if checked.retired_at is not None:
                    # Re-apply safety: a second call after a landed retirement
                    # (or a client timeout that lost the response) reports the
                    # landed state as evidence instead of an error that reads
                    # as failure — the retrying caller's referent re-check,
                    # inside the tool.
                    if checked.memory_id is not None:
                        rec = f"record memory #{checked.memory_id}"
                    else:
                        rec = ("no record row — the goal row says retired with "
                               "no memory_id; a specimen for whoever retries it")
                    return (
                        f"Goal #{id} was already retired "
                        f"({_day(checked.retired_at)}); {rec}; "
                        f"this call was a no-op"
                    )
                channel_id = _ctx.channel.id
                # Link the record to the newest real message on this channel.
                async with db.execute(
                    "SELECT MAX(id) FROM message_log "
                    "WHERE channel_id = ? AND message_type = 'message'",
                    (channel_id,),
                ) as cursor:
                    (msg_id,) = await cursor.fetchone()
                now = plugin._now()
                summary = (
                    f'I retired my goal "{checked.text}" '
                    f"(set {_day(checked.created_at)}). {conclusion}"
                )
                # The record goes first: no goal is retired without its record.
                try:
                    memory_id = await plugin._memory().write_record(
                        channel_id=channel_id,
                        summary=summary,
                        created_at=now,
                        importance=RETIRED_GOAL_IMPORTANCE,
                        msg_id_start=msg_id,
                        msg_id_end=msg_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "retirement record for goal %d failed", id, exc_info=True
                    )
                    return (
                        f"Error: couldn't record the conclusion for goal #{id} "
                        f"({type(exc).__name__}); the goal is still open, try again"
                    )
                # write_record released the lock; take it for the state change only.

                # One UPDATE; its rowcount says whether the goal was still open.
                def retire(cur: WriteCursor) -> int:
                    return cur.execute(
                        # status in the same statement as retired_at: a row that
                        # says retired_at IS NOT NULL while status reads "open" is
                        # the trap #1119 names -- any future query on status
                        # picks it up as live work.
                        "UPDATE goals SET retired_at = ?, updated_at = ?, memory_id = ?, "
                        "status = ? WHERE id = ? AND retired_at IS NULL",
                        (now, now, memory_id, RETIRED_STATUS, id),
                    ).rowcount

                async with plugin._memory()._db_lock:
                    rowcount = await plugin._persistence().write(
                        retire, owner="goals"
                    )
                if rowcount == 0:
                    return (
                        f"Error: goal #{id} is already retired; add a new goal instead"
                    )
            await plugin._fire_state_changed(
                goal_id=id,
                kind="retired",
                old_status=checked.status,
                new_status=RETIRED_STATUS,
                origin_channel=checked.origin_channel,
                actor_channel=channel_id,
                conclusion=conclusion,
            )
            return (
                f"Goal #{id} retired; conclusion recorded as memory #{memory_id}."
            )

        async def list_goals(include_retired: bool = False, _ctx=None) -> str:
            """List goals with their ids and status. Open goals by default;
            pass include_retired=true to also see retired goals with their
            conclusions."""
            db = await plugin._require_db()
            if include_retired:
                query = (
                    "SELECT id, text, created_at, retired_at, memory_id, status "
                    "FROM goals ORDER BY position ASC, id ASC"
                )
            else:
                query = (
                    "SELECT id, text, created_at, retired_at, memory_id, status "
                    "FROM goals WHERE retired_at IS NULL ORDER BY position ASC, id ASC"
                )
            async with db.execute(query) as cursor:
                rows = await cursor.fetchall()
            if not rows:
                if include_retired:
                    return "No goals."
                return "No open goals."
            lines = []
            for row in rows:
                gid, text, created, retired, mem_id, status = row
                # Truncate long goal text for the listing
                if len(text) > 120:
                    text = text[:117] + "..."
                if retired:
                    lines.append(f"#{gid} [retired {_day(retired)}]: {text}")
                else:
                    label = status if status != "open" else f"open since {_day(created)}"
                    lines.append(f"#{gid} [{label}]: {text}")
            return "\n".join(lines)

        async def set_goal_status(id: int, status: str, _ctx=None) -> str:
            """Set the status of an open goal. Status must be one of:
            open, in-progress, blocked, waiting. 'in-progress' means you are
            actively working on it. 'blocked' means the goal cannot be
            pursued until an external dependency is resolved. 'waiting'
            means the goal is complete but awaiting someone's review or
            decision. 'open' means the goal is actively pursuable."""
            if _ctx is None or _ctx.channel is None:
                channel_id = ""
            else:
                channel_id = _ctx.channel.id
            if status not in VALID_STATUSES:
                return (
                    f"Error: status must be one of {', '.join(VALID_STATUSES)}, "
                    f"got {status!r}"
                )
            async with plugin._state_lock:
                db = await plugin._require_db()
                goal = await plugin._get(db, id)
                if goal is None or goal.retired_at is not None:
                    return (
                        f"Error: no open goal #{id}; "
                        "call list_goals for the open ids"
                    )
                now = plugin._now()

                # One UPDATE; a zero rowcount means the goal was retired
                # between the read above and this write.
                def set_status(cur: WriteCursor) -> int:
                    return cur.execute(
                        "UPDATE goals SET status = ?, updated_at = ? WHERE id = ? AND retired_at IS NULL",
                        (status, now, id),
                    ).rowcount

                if await plugin._persistence().write(set_status, owner="goals") == 0:
                    return (
                        f"Error: goal #{id} was retired just now; "
                        "add a new goal instead"
                    )
            # No notify on a no-op (setting the same status).
            if goal.status != status:
                await plugin._fire_state_changed(
                    goal_id=id,
                    kind="status",
                    old_status=goal.status,
                    new_status=status,
                    origin_channel=goal.origin_channel,
                    actor_channel=channel_id,
                    conclusion=None,
                )
            return f"Goal #{id} status set to {status!r}"

        for fn in (add_goal, update_goal, retire_goal, list_goals, set_goal_status):
            tool_registry.append(Tool(name=fn.__name__, fn=fn, schema=tool_to_schema(fn)))

    async def _goals_list_text(self) -> str | None:
        """The beat's goal list: the capped pursuable goals, in full; None
        when no goal was ever added."""
        goals = await self._all_goals()
        if not goals:
            return None
        # The last-change time, not "now": the text changes only when a goal does.
        as_of = _utc(max(g.updated_at for g in goals))
        pursuable = [
            g for g in goals
            if g.retired_at is None and g.status in ("open", "in-progress")
        ]
        shown = pursuable[: self._beat_goal_limit]
        if pursuable:
            lines = [f"Open or in-progress goals as of {as_of} (this list replaces any earlier goals list):"]
            # Queue order is pick order; in-progress goals carry their status
            # so the pick rule resumes the front-runner. Blocked and waiting
            # goals stay on the board, off the beat (2026-11-19 spec).
            lines += [
                f"#{g.id} " + (f"[{g.status}] " if g.status != "open" else "") + g.text
                for g in shown
            ]
            hidden = len(pursuable) - len(shown)
            if hidden:
                lines.append(f"(+{hidden} more pursuable - call list_goals)")
        else:
            # Blocked, waiting and retired goals are not named here either:
            # the beat has nothing to do with them (owner ruling, 2026-11-19).
            lines = [
                f"No open goals as of {as_of} "
                "(this replaces any earlier goals list)."
            ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Operator CLI
# ---------------------------------------------------------------------------


@click.group("goals")
@click.option("--db", "db_path", required=True, help="Path to sessions.db")
@click.pass_context
def goals_command(ctx, db_path):
    """Operator tool for the agent's goals."""
    # Check the path first: aiosqlite would silently create an empty database.
    if not Path(db_path).is_file():
        raise click.ClickException(f"Database not found: {db_path}")
    ctx.ensure_object(dict)
    ctx.obj["db_path"] = db_path


def _mismatch_counts(conn):
    """(retired_at-set-but-not-retired, retired-status-but-open-row) counts."""
    cur = conn.execute(
        "SELECT"
        " SUM(retired_at IS NOT NULL AND status != 'retired'),"
        " SUM(retired_at IS NULL AND status = 'retired')"
        " FROM goals"
    )
    a, b = cur.fetchone()
    cur.close()
    return int(a or 0), int(b or 0)


# How long the repair waits for the daemon's write lock before giving up. A
# module constant so a test can drive the contention path without a 5s wait.
_REPAIR_BUSY_TIMEOUT_MS = 5000


def _rollback_quiet(conn):
    """Best-effort rollback, so a failed repair never reports rows it wrote."""
    try:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
    except sqlite3.Error:
        logger.warning("goals repair-statuses: rollback failed", exc_info=True)


@goals_command.command("repair-statuses")
@click.option("--apply", "do_apply", is_flag=True, help="Write the repairs (default: report only)")
@click.pass_context
def _repair_cmd(ctx, do_apply):
    """Reconcile goal status with the retired_at partition (#205).

    Rows retired before #1119 carry a lying status: retired_at is set but status
    was left at the DDL default 'open'. The beat list filters on
    retired_at (so the board is correct), but direct SQL on status misleads.
    The retired_at column is the ground truth; this command makes status
    agree with it, in both directions. Dry-run unless --apply.
    """
    db_path = ctx.obj["db_path"]

    def _run():
        # isolation_level=None: the transaction is opened explicitly below, so
        # the write lock is held across update -> commit instead of
        # being acquired lazily in the middle of the repair. Counts for the
        # report are taken inside it; the dry-run count is a single SELECT and
        # therefore one snapshot.
        conn = sqlite3.connect(db_path, isolation_level=None)
        try:
            conn.execute(f"PRAGMA busy_timeout = {_REPAIR_BUSY_TIMEOUT_MS}")
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
            if mode != "wal":
                raise click.ClickException(
                    f"Database journal mode is '{mode}' — the goals CLI requires "
                    f"WAL mode; the corvidae daemon sets it on startup ({db_path})"
                )
            columns = {r[1] for r in conn.execute("PRAGMA table_info(goals)")}
            if not {"status", "retired_at"} <= columns:
                raise click.ClickException(
                    f"{db_path} has no goals table with status/retired_at — "
                    "start the corvidae daemon once to create and migrate it"
                )
            if not do_apply:
                stale_retired, stale_open = _mismatch_counts(conn)
                total = stale_retired + stale_open
                click.echo(
                    f"{total} mismatches: {stale_retired} retired rows with an open-"
                    f"family status, {stale_open} 'retired' rows with no retired_at"
                    + (" — pass --apply to repair" if total else "")
                )
                return
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise click.ClickException(
                    f"could not take the write lock within "
                    f"{_REPAIR_BUSY_TIMEOUT_MS / 1000:g}s ({exc}) — the "
                    "corvidae daemon is writing; try again in a moment"
                ) from exc
            try:
                retired = conn.execute(
                    "UPDATE goals SET status = 'retired'"
                    " WHERE retired_at IS NOT NULL AND status != 'retired'"
                ).rowcount
                opened = conn.execute(
                    "UPDATE goals SET status = 'open'"
                    " WHERE retired_at IS NULL AND status = 'retired'"
                ).rowcount
                conn.execute("COMMIT")
            except sqlite3.OperationalError as exc:
                _rollback_quiet(conn)
                raise click.ClickException(
                    f"repair aborted before commit ({exc}); nothing written"
                ) from exc
            finally:
                # No-op after a commit (nothing is open); covers a ClickException
                # raised above if a rollback there ever failed.
                _rollback_quiet(conn)
            click.echo(
                f"repaired {retired + opened} rows ({retired} -> retired,"
                f" {opened} -> open); 0 mismatches remain (status now matches"
                " the retired_at partition)"
            )
        finally:
            conn.close()

    _run()


@goals_command.command("seed")
@click.argument("text")
@click.pass_context
def _seed_cmd(ctx, text):
    """Add an open goal; it appears on every channel at its next turn."""
    db_path = ctx.obj["db_path"]
    text = _collapse(text)
    if not text:
        raise click.ClickException("Goal text is empty; pass the goal as TEXT")

    async def _run():
        conn = await aiosqlite.connect(db_path)
        await conn.execute("PRAGMA busy_timeout = 5000")
        try:
            # A second process needs WAL to write beside the running daemon.
            async with conn.execute("PRAGMA journal_mode") as cursor:
                row = await cursor.fetchone()
            mode = (row[0] if row else "").lower()
            if mode != "wal":
                raise click.ClickException(
                    f"Database journal mode is '{mode}' — the goals CLI requires "
                    f"WAL mode; the corvidae daemon sets it on startup ({db_path})"
                )
            await conn.execute(GOALS_DDL)
            now = time.time()
            # Has the daemon migrated this table yet? An operator may seed first.
            async with conn.execute("PRAGMA table_info(goals)") as cursor:
                columns = {r[1] for r in await cursor.fetchall()}
            if "position" in columns:
                # A seeded goal is an appended one: position is one past the
                # current maximum. Computed in the INSERT itself because the CLI
                # is a second process and the daemon may append at the same time.
                cursor = await conn.execute(
                    "INSERT INTO goals (text, created_at, updated_at, position) "
                    "VALUES (?, ?, ?, COALESCE((SELECT MAX(position) FROM goals), 0) + 1)",
                    (text, now, now),
                )
            else:
                # Rescue: the table predates the queue. Insert as before; the
                # daemon's migration on its next start sets position = id, which
                # puts this goal behind the older ones. Logged so the fallback
                # never hides that the database has not been migrated.
                # shortcut: relies on the migration's position = id rule; drop
                # this branch once no pre-queue database is still in use.
                logger.warning(
                    "goals seed: %s has no position column yet; seeding without "
                    "it — start the corvidae daemon once to migrate the table",
                    db_path,
                )
                cursor = await conn.execute(
                    "INSERT INTO goals (text, created_at, updated_at) VALUES (?, ?, ?)",
                    (text, now, now),
                )
            await conn.commit()
            click.echo(
                f"Seeded goal #{cursor.lastrowid}; "
                "it appears on every channel at its next turn."
            )
        finally:
            await conn.close()

    asyncio.run(_run())
