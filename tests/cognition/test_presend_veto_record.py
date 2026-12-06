"""#1406: the hold's outcome record names the lenses that refused the draft.

The `held` record existed before this issue (`presend.py`, since #1221); what it
lacked was which lenses objected and a count, so "did the constrained lens earn
its selections" could only be answered by reading objection text.
"""

from __future__ import annotations

from _optional_extras import optional_extra

with optional_extra("corvidae_cognition"):
    from corvidae_cognition import presend
    from corvidae_cognition.presend import PreSendHold


class Ahook:
    def __init__(self) -> None:
        self.records: list[dict] = []

    async def on_trace_record(self, **kwargs) -> None:
        self.records.append(kwargs)

    async def resolve_trace_origin(self, trace_id):
        return "user"


class PM:
    def __init__(self) -> None:
        self.ahook = Ahook()

    def has_plugin(self, name):
        return name == "held"


class Held:
    def __init__(self) -> None:
        self.wakes: list[tuple] = []

    async def hold_and_wake(self, channel, origin, source, objections, **kwargs):
        self.wakes.append((origin, source, objections))


class Window:
    def __init__(self, messages=None):
        self.messages = messages or []


class Channel:
    id = "chan-1"
    pending_tool_call_ids: set = set()
    conversation = Window()


def build(monkeypatch):
    pm = PM()
    held = Held()
    monkeypatch.setattr(presend, "final_was_unsent", lambda channel: True)
    monkeypatch.setattr(presend, "get_dependency", lambda pm, name, kind: held)
    return PreSendHold(pm, "critique"), pm.ahook, held, Channel()


async def test_a_held_veto_records_its_lenses_and_count(monkeypatch):
    hold, ahook, held, channel = build(monkeypatch)
    await hold.refuse(
        channel, "trace-1", "the draft", {}, ["one", "two"],
        lenses=("constrained",),
    )
    assert await hold.on_final(channel, "trace-1", "the draft", {}) is True

    [record] = ahook.records
    assert record["source"] == "critique"
    assert record["record"]["held"] == {
        "objections": ["one", "two"],
        "objections_count": 2,
        "lenses": ["constrained"],
        "draft_rowid": None,
    }
    assert len(held.wakes) == 1, "the record must not replace the hold"


async def test_a_refusal_that_arrived_late_records_nothing(monkeypatch):
    """The kernel's late path delivers a refusal that arrived after the send;
    nothing was held, so no record is written."""
    hold, ahook, held, channel = build(monkeypatch)
    monkeypatch.setattr(presend, "final_was_unsent", lambda channel: False)
    await hold.refuse(channel, "trace-2", "draft", {}, ["one"], lenses=("lens-a",))
    assert await hold.on_final(channel, "trace-2", "draft", {}) is False
    assert ahook.records == []
    assert held.wakes == []


async def test_the_record_carries_the_withheld_drafts_rowid(monkeypatch):
    """The window tags a persisted row with `_db_id`, so the withheld draft's
    rowid is in hand without a store handle (#1406)."""
    hold, ahook, held, channel = build(monkeypatch)
    channel.conversation = Window([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "the draft", "_db_id": 126843},
    ])
    await hold.refuse(channel, "trace-3", "the draft", {}, ["one"], lenses=("lens-a",))
    await hold.on_final(channel, "trace-3", "the draft", {})
    [record] = ahook.records
    assert record["record"]["held"]["draft_rowid"] == 126843
