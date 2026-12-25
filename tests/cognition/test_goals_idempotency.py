"""Re-apply safety for the goals tools — the ledger's idempotency contract.

The write-intent ledger (workspace goal: observe-first intent ledger) retries a
mutating call after a client timeout; the retry's referent re-check belongs
inside the tool too. Contract pinned here:

  * retire_goal on an already-retired goal is an evidence no-op — it reports
    the landed state (retired day, record memory id) instead of an error that
    reads as failure when the first call succeeded. State must not move: no
    second memory record, no second state-change fire.
  * retire_goal on an unknown id keeps the exact error shape.
  * set_goal_status on the same status is a quiet no-op (no second fire);
    on a retired goal it stays an error.
"""

import pytest
from _optional_extras import optional_extra

with optional_extra("corvidae_cognition"):
    from tests.cognition.test_goals import add_message, ctx_for, env, rows  # noqa: F401


async def test_retire_reapply_is_evidence_noop(env):
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "kestrel nest evidence")
    await env.tools["add_goal"]("Find the kestrel nest", _ctx=ctx)

    first = await env.tools["retire_goal"](
        1, "I concluded the nest is on Brannan Street.", _ctx=ctx)
    assert first.startswith("Goal #1 retired"), first

    (mem_id, retired_at) = (await rows(
        env, "SELECT memory_id, retired_at FROM goals WHERE id = 1"))[0]
    assert mem_id is not None and retired_at is not None

    env.clock.jump(3600)
    memories_before = (await rows(env, "SELECT COUNT(*) FROM memory"))[0][0]
    fires_before = len(env.state_changes)

    second = await env.tools["retire_goal"](
        1, "I concluded Y instead — a different text on re-apply.", _ctx=ctx)

    # evidence no-op: says what landed, not that the caller was wrong
    assert "already retired" in second, second
    assert "no-op" in second, second
    assert str(mem_id) in second, f"the record id must travel: {second}"

    # state unmoved: same record, same retirement, no second record, no second fire
    (mem_id2, retired_at2) = (await rows(
        env, "SELECT memory_id, retired_at FROM goals WHERE id = 1"))[0]
    assert (mem_id2, retired_at2) == (mem_id, retired_at)
    assert (await rows(env, "SELECT COUNT(*) FROM memory"))[0][0] == memories_before
    assert len(env.state_changes) == fires_before, "a no-op must not re-fire"


async def test_retire_unknown_id_error_shape_unchanged(env):
    ctx = ctx_for(env.channel)
    out = await env.tools["retire_goal"](999, "I concluded nothing.", _ctx=ctx)
    assert out == "Error: no open goal #999; call list_goals for the open ids", out


async def test_set_status_same_status_is_quiet_noop(env):
    ctx = ctx_for(env.channel)
    await env.tools["add_goal"]("Kestrel watch", _ctx=ctx)
    first = await env.tools["set_goal_status"](1, "in-progress", _ctx=ctx)
    assert first.startswith("Goal #1 status set"), first
    fires = len(env.state_changes)

    second = await env.tools["set_goal_status"](1, "in-progress", _ctx=ctx)
    assert second.startswith("Goal #1 status set"), second
    assert len(env.state_changes) == fires, "same status must not re-fire"
    (status,) = (await rows(env, "SELECT status FROM goals WHERE id = 1"))[0]
    assert status == "in-progress"


async def test_set_status_on_retired_goal_is_error(env):
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "x")
    await env.tools["add_goal"]("Kestrel watch", _ctx=ctx)
    await env.tools["retire_goal"](1, "I concluded it.", _ctx=ctx)
    out = await env.tools["set_goal_status"](1, "open", _ctx=ctx)
    assert out.startswith("Error: no open goal #1"), out


async def test_retire_reapply_memory_id_none_is_specimen(env):
    """The crash window (record written, UPDATE never ran): the goal row says
    retired with memory_id NULL — a retrying caller gets the specimen message,
    not a bare error and not an invented record id."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "specimen setup")
    await env.tools["add_goal"]("Find the kestrel nest", _ctx=ctx)
    await env.tools["retire_goal"](1, "I concluded the nest is gone.", _ctx=ctx)
    # the defensive state: a retired row with its record link cleared (manual
    # surgery, partial migration, or a future bug). The crash window proper
    # (record written, UPDATE never ran) leaves retired_at NULL -> legacy path.
    await env.db.execute("UPDATE goals SET memory_id = NULL WHERE id = 1")
    await env.db.commit()
    out = await env.tools["retire_goal"](1, "I concluded the nest is gone.", _ctx=ctx)
    assert "already retired" in out, out
    assert "no-op" in out, out
    assert "no record row" in out, f"the specimen branch must name itself: {out}"


async def test_retire_reapply_blank_conclusion_validates_first(env):
    """Input validation precedes the no-op branch: a retry carrying an empty
    conclusion gets the conclusion error, not an evidence message."""
    ctx = ctx_for(env.channel)
    await add_message(env, env.channel.id, "blank setup")
    await env.tools["add_goal"]("Find the kestrel nest", _ctx=ctx)
    await env.tools["retire_goal"](1, "I concluded the nest is gone.", _ctx=ctx)
    out = await env.tools["retire_goal"](1, "   ", _ctx=ctx)
    assert out.startswith("Error: conclusion is empty"), out