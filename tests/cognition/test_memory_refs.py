"""#1381: a memory keeps the identifiers its prose carried, as data.

The symptom the issue walks is a supersession chain where a live row names a
PR and a commit but not the head the last rewrite ran against: the claim
survives consolidation and the trail to it does not. These tests pin the two
halves of the fix — extraction into a structured column, and the column
surviving a rewrite that drops the pointer from the prose.
"""

from __future__ import annotations

import json

import aiosqlite
import pytest
from _optional_extras import optional_extra

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.memory import MEMORY_DDL, extract_refs, merge_refs

from .test_memory_consolidation import (
    build_consolidation_env,
    entries_reply,
    seed_dialog,
)


def _vec_importable() -> bool:
    """True when the vector path can actually load — the plugin's own test, so
    a package that is present but unimportable counts as absent."""
    try:
        import sqlite_vec  # noqa: F401
    except Exception:
        return False
    return True


# The near-dup merge that replaces one record with another needs the vector
# path; the cognition-fts job runs without it and has no merge to exercise,
# so this skips there rather than passing on a weaker assertion.
needs_vec = pytest.mark.skipif(not _vec_importable(), reason="sqlite-vec unavailable")


async def fetch_refs(db, memory_id: int | None = None) -> list[list[dict]]:
    """Read the refs column, optionally for one row, oldest first."""
    query = "SELECT id, refs FROM memory"
    params: tuple = ()
    if memory_id is not None:
        query += " WHERE id = ?"
        params = (memory_id,)
    query += " ORDER BY id"
    async with db.execute(query, params) as cursor:
        rows = await cursor.fetchall()
    return [json.loads(row[1]) if row[1] else [] for row in rows]


class TestExtraction:
    def test_pulls_the_distinctive_kinds(self):
        refs = extract_refs("I filed #1313 and pushed 104a521 at 08:02:56, not `in progress`")
        assert {"kind": "issue", "id": "1313"} in refs
        assert {"kind": "sha", "id": "104a521"} in refs
        assert {"kind": "time", "id": "08:02:56"} in refs
        assert {"kind": "code", "id": "in progress"} in refs

    def test_repeats_collapse_and_order_is_first_appearance(self):
        refs = extract_refs("#7 then #9 then #7 again")
        assert refs == [{"kind": "issue", "id": "7"}, {"kind": "issue", "id": "9"}]

    def test_prose_with_no_identifiers_yields_nothing(self):
        assert extract_refs("the weather station kept dropping off the wifi") == []

    def test_union_keeps_both_sides(self):
        left = json.dumps([{"kind": "issue", "id": "1313"}])
        right = json.dumps([{"kind": "sha", "id": "104a521"}])
        assert json.loads(merge_refs(left, right)) == [
            {"kind": "issue", "id": "1313"},
            {"kind": "sha", "id": "104a521"},
        ]

    def test_union_tolerates_null_and_garbage(self):
        """Old rows read NULL after the migration, and a hand-edited file can
        hold anything; neither may raise on the write path."""
        assert json.loads(merge_refs(None, "not json", '{"a": 1}')) == []
        assert merge_refs() == "[]"


class TestConsolidationKeepsPointers:
    async def test_a_stored_memory_carries_its_identifiers(self):
        memory, persistence, stub, channel, db = await build_consolidation_env()
        stub.embed_result = [[1.0, 0, 0, 0]]
        stub.chat_text = entries_reply([
            ("I filed #1313 and pushed 104a521", ["wifi"]),
        ])

        await drive_one_consolidation(memory, persistence, channel)

        refs = await fetch_refs(db)
        assert len(refs) == 1
        assert {"kind": "issue", "id": "1313"} in refs[0]
        assert {"kind": "sha", "id": "104a521"} in refs[0]
        await db.close()

    @needs_vec
    async def test_a_rewrite_that_omits_a_pointer_keeps_it_on_the_record(self):
        """The failure the issue walks: the successor's prose drops the sha,
        and nothing else remembers it."""
        memory, persistence, stub, channel, db = await build_consolidation_env()
        stub.embed_result = [[1.0, 0, 0, 0]]
        stub.chat_text = entries_reply([
            ("I filed #1313 and pushed 104a521", ["wifi"]),
        ])
        await drive_one_consolidation(memory, persistence, channel)

        # A second consolidation over a fresh range, summarized without the
        # commit: the same span re-summarized is what the issue measured.
        stub.chat_text = entries_reply([("I filed #1313 and it is done", ["wifi"])])
        await drive_one_consolidation(memory, persistence, channel, offset=10)

        refs = await fetch_refs(db)
        assert len(refs) == 2, "the second consolidation must add a row, or the test is vacuous"
        successor = refs[-1]
        assert {"kind": "issue", "id": "1313"} in successor
        # The merge replaced the first record with the second, so the pointer
        # has to be carried across or it is gone from the record entirely.
        assert {"kind": "sha", "id": "104a521"} in successor, (
            "the identifier the rewrite dropped from the prose must survive "
            "on the record, or the loss is silent again"
        )
        await db.close()


class TestPreRefsDatabase:
    async def test_a_table_from_before_refs_gains_the_column_and_stores(self, tmp_path):
        """A memory.db created before #1381 has no ``refs`` column; schema
        setup must add it, or every consolidation's INSERT fails."""
        path = str(tmp_path / "s.db")
        # The memory table as it stood before #1381: the current DDL without
        # the refs line, and without the comma that preceded it.
        pre_refs_ddl = "\n".join(
            line for line in MEMORY_DDL.splitlines() if "refs TEXT" not in line
        ).replace("DEFAULT 0, -- 1 = holds", "DEFAULT 0 -- 1 = holds")
        async with aiosqlite.connect(path) as raw:
            await raw.execute("PRAGMA journal_mode=wal")
            await raw.execute(pre_refs_ddl)
            await raw.commit()

        memory, persistence, stub, channel, db = await build_consolidation_env(db_path=path)
        try:
            # One consolidation over the old table: its INSERT names refs.
            stub.embed_result = [[1.0, 0, 0, 0]]
            stub.chat_text = entries_reply([("I filed #1313", ["wifi"])])
            await drive_one_consolidation(memory, persistence, channel)

            assert await fetch_refs(db) == [[{"kind": "issue", "id": "1313"}]], (
                "consolidation on a pre-refs memory table must store the memory "
                "with its refs"
            )
        finally:
            await memory.on_stop()
            await db.close()


async def drive_one_consolidation(memory, persistence, channel, offset: int = 0):
    """Seed dialogue at a fresh message range and run the compaction trigger."""
    rowids = await seed_dialog(persistence, channel, [
        ("user", f"turn {offset} — the wifi work"),
        ("assistant", f"turn {offset} — noted"),
    ])
    await memory.on_compaction(
        channel=channel,
        summary_msg={"role": "assistant", "content": "[Summary] wifi"},
        retain_count=0,
        compacted_ids=rowids,
    )
    await memory.wait_for_background_tasks()
