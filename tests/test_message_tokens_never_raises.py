"""PRD §3.1.18.1 (#1333): estimating a row never raises.

`message_tokens` sits on the budget path, where a raise aborts the compaction or
truncation that is supposed to make a turn fit. A row it cannot encode is left
out of the count and logged with its id; the caller still gets a number.
"""

import logging

import pytest

from corvidae.context import message_tokens


class _RaisesOnStr:
    def __str__(self) -> str:
        raise RuntimeError("str() is broken")

    def __repr__(self) -> str:
        return "<raises-on-str>"


def test_a_non_scalar_key_is_counted_not_fatal() -> None:
    row = {("not", "a", "string"): "value", "content": "hello"}
    assert message_tokens(row) >= 0


def test_a_value_whose_str_raises_is_counted_not_fatal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    row = {"role": "user", "content": _RaisesOnStr()}
    with caplog.at_level(logging.WARNING):
        tokens = message_tokens(row)
    assert tokens >= 0
    assert any("could not serialize" in r.getMessage() for r in caplog.records)


def test_a_cyclic_row_is_counted_not_fatal(caplog: pytest.LogCaptureFixture) -> None:
    row: dict = {"role": "user"}
    cycle: list = [row]
    row["content"] = cycle
    with caplog.at_level(logging.WARNING):
        tokens = message_tokens(row)
    assert tokens >= 0
    assert any("could not serialize" in r.getMessage() for r in caplog.records)


def test_a_row_that_serializes_normally_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        assert message_tokens({"role": "user", "content": "hello"}) > 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_row_whose_repr_also_raises_is_still_counted() -> None:
    class _Hostile(dict):
        def __repr__(self) -> str:
            raise RuntimeError("repr is broken too")

    row = _Hostile({"content": _RaisesOnStr()})
    assert message_tokens(row) >= 0


def test_deep_nesting_is_counted_not_fatal() -> None:
    cell: object = "leaf"
    for _ in range(20_000):
        cell = [cell]
    assert message_tokens({"role": "user", "content": cell}) >= 0


def test_a_row_that_cannot_be_encoded_is_left_out_and_logged_with_its_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """PRD §3.1.18.1: the row is left out of the count and named in the log."""
    row = {"role": "user", "content": _RaisesOnStr(), "_db_id": 4242}
    with caplog.at_level(logging.WARNING):
        tokens = message_tokens(row)
    assert tokens == 0
    [record] = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "message_log id 4242" in record.getMessage()
    assert "_RaisesOnStr" not in record.getMessage(), "the log must not carry row content"
