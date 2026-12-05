"""#1372: a degraded boot says which call refused and what it cannot read.

The report that opened this issue had 17 occurrences of one warning and no way
to tell a missing Python feature from a package that would not import from a
load the connection refused. These tests pin the three paths apart, and pin
the coverage figure that turns "semantic recall feels weaker" into a number.
"""

from __future__ import annotations

import logging

from _optional_extras import optional_extra

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.memory import MemoryPlugin


class FakeCursor:
    def __init__(self, row):
        self._row = row

    async def fetchone(self):
        return self._row

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class FakeDB:
    """Answers the two count queries; everything else is a load attempt."""

    def __init__(self, memories=10, vectors=4, shadow_error=False):
        self.memories = memories
        self.vectors = vectors
        self.shadow_error = shadow_error
        self.load_extension_calls: list[str] = []
        self.enable_calls: list[bool] = []

    def execute(self, sql, *args):
        if "memory_vec_rowids" in sql:
            if self.shadow_error:
                raise RuntimeError("no such table: memory_vec_rowids")
            return FakeCursor((self.vectors,))
        if "FROM memory" in sql:
            return FakeCursor((self.memories,))
        raise AssertionError(f"unexpected query: {sql}")

    async def enable_load_extension(self, on):
        self.enable_calls.append(on)
        if getattr(self, "_enable_raises", None):
            raise self._enable_raises

    async def load_extension(self, path):
        self.load_extension_calls.append(path)


class TestCoverage:
    async def test_reports_both_counts(self):
        """The string carries the vector count and the memory count, so a
        reader can see that the index is populated and unreadable."""
        text = await MemoryPlugin._vec_coverage(object(), FakeDB(memories=9026, vectors=8247))
        assert "8247" in text
        assert "9026" in text
        assert "cannot be read" in text

    async def test_says_unknown_when_the_shadow_table_is_absent(self):
        text = await MemoryPlugin._vec_coverage(
            object(), FakeDB(memories=12, shadow_error=True)
        )
        assert "unknown" in text
        assert "12" in text


class TestLoadFailuresAreDistinct:
    async def test_compiled_out_extension_loading_is_logged(self, caplog):
        """This branch used to return False without a line — the silent
        disable the issue is about."""
        db = FakeDB()
        db.enable_load_extension = _raiser(AttributeError("no such attribute"))
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is False
        assert "enable_load_extension" in caplog.text
        assert "cannot load" in caplog.text

    async def test_not_authorized_names_the_refusing_call(self, caplog):
        db = FakeDB()
        db.enable_load_extension = _raiser(OSError("not authorized"))
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is False
        assert "enable_load_extension refused" in caplog.text
        assert "not authorized" in caplog.text

    async def test_a_refused_load_names_load_extension(self, caplog, monkeypatch):
        """The refusal branch sits behind the package import, so a job without
        sqlite_vec never reaches it — a fake module puts the import back
        without needing the real extension (#1430).
        """
        import sys
        import types

        monkeypatch.setitem(
            sys.modules,
            "sqlite_vec",
            types.SimpleNamespace(loadable_path=lambda: "/fake/vec0"),
        )
        db = FakeDB()

        async def load_extension(path):
            raise OSError("not authorized")

        db.load_extension = load_extension
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is False
        assert "load_extension" in caplog.text
        assert "not authorized" in caplog.text


def _raiser(exc):
    async def enable(on):
        raise exc

    return enable
