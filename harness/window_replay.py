"""harness/window_replay.py — window reconstruction for fork-eval replay
(corvidae#322).

Given a snapshot DB, a channel and a message id, this reconstructs the
daemon's window as of that id and pins the cut/pending semantics a fork
request built from it must respect. plans/forks.md 2.1 is the spec; this
module is the window side of it — the live-server run (build_fork_prompt
against a real client, emitting the request plus the fork's text) rides on
top of these primitives.

Reconstruction mirrors PersistenceManager.resolve_conversation
(corvidae/persistence.py:498) with a point-in-time cap, reusing the same
readers (decodable_summaries, view_rows) so offline replay and the daemon
read rows one way.

Fidelity caveat (plans/forks.md 2.1, verbatim): the reconstruction assumes
the window at that time equals the DB rows after the last summary. That
holds except for rows appended by before_agent_turn after a restart, which
is close enough for prompt work and not good enough to claim byte-for-byte
replay.

Comparison rule for evals (corvidae#73 K2): compare a replayed fork's
prompt against the generating turn's prompt or the next turn's prompt,
never against a window that ends with an assistant reply.
"""
from __future__ import annotations

import aiosqlite

from corvidae.persistence import decodable_summaries, view_rows


async def load_window(
    db: aiosqlite.Connection, channel_id: str, message_id: int
) -> list[dict]:
    """The channel's window as of ``message_id``: the newest decodable
    summary row at or below it (tagged, leading), plus the non-summary rows
    after its boundary up to ``message_id``; with no summary at or below it,
    every non-summary row up to ``message_id``.

    Mirrors resolve_conversation's branches (corvidae/persistence.py:498)
    through the same readers — decodable_summaries and view_rows — with the
    point-in-time cap a replay needs. Corrupt rows are skipped by those
    readers with a warning naming the row, as in the daemon.
    """
    summaries = await decodable_summaries(db, channel_id)
    boundary = next(
        ((sid, sts, smsg) for sid, sts, smsg in summaries if sid <= message_id),
        None,
    )
    if boundary is not None:
        _, summary_ts, summary_msg = boundary
        loaded = [
            m for _, m in
            await view_rows(db, channel_id, summary_ts, through_id=message_id)
        ]
        return [summary_msg] + loaded
    return [
        m for _, m in
        await view_rows(db, channel_id, None, through_id=message_id)
    ]


def resolve_cut(messages: list[dict], message_id: int) -> int:
    """The exclusive end index whose ``messages[:cut]`` includes the message
    whose ``_db_id`` is ``message_id``.

    Strict by design: a replay point must be the id asked for. The daemon's
    own cut helper (_cut_after, corvidae_cognition/memory.py:750, #622) is
    lenient — a range endpoint may legitimately fall between messages — but
    an id absent from the window would silently replay a different point in
    time, so this fails loud instead (R8): the error names the missing id
    and the ids the window does hold.
    """
    for i, m in enumerate(messages):
        if m.get("_db_id") == message_id:
            return i + 1
    held = [m.get("_db_id") for m in messages if isinstance(m.get("_db_id"), int)]
    raise ValueError(
        f"message_id {message_id} is not in the reconstructed window; "
        f"held _db_ids: {held or 'none'}"
    )


def pending_at_cut(messages: list[dict], cut: int) -> frozenset[str]:
    """Tool-call ids issued at or below the cut whose result lands at or
    after it (corvidae#185): an assistant message in ``messages[:cut]``
    whose tool_calls have no matching tool result within the same prefix.

    ``build_fork_prompt`` takes this set and renders straddling calls as
    pending rather than abandoned; a call whose result is already inside
    the prefix is resolved and stays out.
    """
    resolved = {
        m.get("tool_call_id")
        for m in messages[:cut]
        if m.get("role") == "tool"
    }
    return frozenset(
        tc.get("id")
        for m in messages[:cut]
        for tc in (m.get("tool_calls") or [])
        if tc.get("id") and tc.get("id") not in resolved
    )