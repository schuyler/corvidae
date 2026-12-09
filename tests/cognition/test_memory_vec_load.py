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
            db.load_extension_calls.append(path)
            raise OSError("not authorized")

        db.load_extension = load_extension
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is False
        assert "load_extension" in caplog.text
        assert "not authorized" in caplog.text


class TestLoadRetry:
    """#1235: a refused load gets one retry after a re-enable attempt,
    because the boot census shows the refusal is intermittent and the
    enable call before it raised nothing. The retry is both the mitigation
    and the probe: its
    outcome records carry the opening exception, the re-enable state and the
    path — literal facts, no claim of cause. The tests pin the mechanism at
    the record level: the enable_calls order proves the re-enable happens
    between the attempts and the re-disable still runs (including on the
    re-enable-raising paths), and each outcome record is asserted as one
    record — a substring shared with another record would leave the payload
    unpinned."""

    async def test_first_refusal_retries_and_succeeds(self, caplog, monkeypatch):
        import sys
        import types

        lp_calls = {"n": 0}

        def loadable():
            lp_calls["n"] += 1
            return "/fake/vec0"

        monkeypatch.setitem(
            sys.modules, "sqlite_vec", types.SimpleNamespace(loadable_path=loadable)
        )
        db = FakeDB()
        calls = {"n": 0}

        async def load_extension(path):
            calls["n"] += 1
            db.load_extension_calls.append(path)
            if calls["n"] == 1:
                raise OSError("opening refusal")
            # The re-enable must have happened before this retry load; the
            # assert is gated to the retry call — the first load
            # legitimately sees [True].
            assert db.enable_calls == [True, True], (
                "re-enable must precede the retry load "
                "(load side: enable_calls at the retry load)"
            )

        db.load_extension = load_extension
        with caplog.at_level(logging.INFO, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is True
        assert calls["n"] == 2
        # The cached path is evaluated exactly once.
        assert lp_calls["n"] == 1
        assert db.load_extension_calls == ["/fake/vec0", "/fake/vec0"]
        # The re-enable happens between the attempts, and the finally-block
        # re-disable still runs: True, True, False.
        assert db.enable_calls == [True, True, False]
        assert [
            r.getMessage() for r in caplog.records if r.levelno == logging.INFO
        ] == [
            "sqlite-vec load_extension was refused (OSError: opening refusal); "
            "the retry succeeded (re-enable: ok; path /fake/vec0) — "
            "vector retrieval is on"
        ]

    async def test_retry_refusal_reports_both_attempts(self, caplog, monkeypatch):
        import sqlite3
        import sys
        import types

        monkeypatch.setitem(
            sys.modules,
            "sqlite_vec",
            types.SimpleNamespace(loadable_path=lambda: "/fake/vec0"),
        )
        db = FakeDB()
        calls = {"n": 0}

        async def load_extension(path):
            calls["n"] += 1
            db.load_extension_calls.append(path)
            if calls["n"] == 1:
                raise OSError("opening refusal")
            # The re-enable must have happened before this retry load; the
            # assert is gated to the retry call — the first load
            # legitimately sees [True].
            assert db.enable_calls == [True, True], (
                "re-enable must precede the retry load "
                "(load side: enable_calls at the retry load)"
            )
            raise OSError("retry refusal")

        db.load_extension = load_extension
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is False
        assert calls["n"] == 2
        # One record carries both exceptions, so the correlation survives
        # any sampling or dedup of the stream; asserted at the record, not
        # as two substrings of the blob.
        assert [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ] == [
            "sqlite-vec cannot load: load_extension(/fake/vec0) refused "
            "(OSError: opening refusal; sqlite %s); retrying once after re-enable"
            % sqlite3.sqlite_version,
            "sqlite-vec cannot load: the retry was refused too "
            "(OSError: retry refusal; opening attempt: OSError: opening refusal; "
            "re-enable: ok; path /fake/vec0; sqlite %s); "
            "vector retrieval is off" % sqlite3.sqlite_version,
        ]
        # Both attempts received the cached path.
        assert db.load_extension_calls == ["/fake/vec0", "/fake/vec0"]
        assert db.enable_calls == [True, True, False]

    async def test_retry_reenable_raising_still_attempts_load(self, caplog, monkeypatch):
        """The re-enable raises; the retry load is attempted anyway, and
        both records are pinned exactly."""
        import sqlite3
        import sys
        import types

        monkeypatch.setitem(
            sys.modules,
            "sqlite_vec",
            types.SimpleNamespace(loadable_path=lambda: "/fake/vec0"),
        )
        db = FakeDB()
        enables = {"n": 0}

        async def enable(on):
            # Records like FakeDB does (append), then raises on the retry
            # re-enable. FakeDB's own append is not delegated to, so the
            # raising call is recorded exactly once. The raise is gated on
            # `on` so a reordering surfaces as a readable assert diff, and
            # the load count must still be 1: the re-enable belongs between
            # the attempts, not after the retry load.
            enables["n"] += 1
            db.enable_calls.append(on)
            if enables["n"] == 2 and on is True:
                assert calls["n"] == 1, (
                    "re-enable must precede the retry load "
                    "(enable side: load count at the re-enable)"
                )
                raise OSError("re-enable boom")

        calls = {"n": 0}
        db.enable_load_extension = enable

        async def load_extension(path):
            calls["n"] += 1
            db.load_extension_calls.append(path)
            if calls["n"] == 1:
                raise OSError("opening refused")
            # The re-enable must have happened before this retry load; the
            # assert is gated to the retry call — the first load
            # legitimately sees [True].
            assert db.enable_calls == [True, True], (
                "re-enable must precede the retry load "
                "(load side: enable_calls at the retry load)"
            )
            raise OSError("retry refused")

        db.load_extension = load_extension
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is False
        # Opening enable, retry re-enable (raised), final re-disable — the
        # sequence, not a count: a bare 3 would pass on any three enables
        # in any order.
        assert db.enable_calls == [True, True, False]
        assert calls["n"] == 2
        # The re-enable-raising path records all three outcomes exactly:
        # the opening refusal, the re-enable failure, then the retry-failure
        # record carrying both exceptions and the state.
        assert [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ] == [
            "sqlite-vec cannot load: load_extension(/fake/vec0) refused "
            "(OSError: opening refused; sqlite %s); retrying once after re-enable"
            % sqlite3.sqlite_version,
            "sqlite-vec retry: enable_load_extension raised "
            "(OSError: re-enable boom); attempting the load anyway",
            "sqlite-vec cannot load: the retry was refused too "
            "(OSError: retry refused; opening attempt: OSError: opening refused; "
            "re-enable: raised; path /fake/vec0; sqlite %s); "
            "vector retrieval is off" % sqlite3.sqlite_version,
        ]

    async def test_reenable_raising_but_retry_succeeding_is_reported(
        self, caplog, monkeypatch
    ):
        """The defensive branch: the re-enable raised, yet the load worked.
        On real CPython a raising enable probably leaves loading off, so the
        field shape is more likely the retry-failure record; this test pins
        the message honesty of the branch regardless of reachability. The
        INFO says the re-enable raised — and the exact-message assert keeps
        it from claiming a successful one in any other wording, or emitting
        a second INFO record. The coupling to the log's wording is
        deliberate: the wording is the contract."""
        import sys
        import types

        monkeypatch.setitem(
            sys.modules,
            "sqlite_vec",
            types.SimpleNamespace(loadable_path=lambda: "/fake/vec0"),
        )
        db = FakeDB()
        enables = {"n": 0}

        async def enable(on):
            # Records like FakeDB does (append), then raises on the retry
            # re-enable. FakeDB's own append is not delegated to, so the
            # raising call is recorded exactly once. The raise is gated on
            # `on` so a reordering surfaces as a readable assert diff, and
            # the load count must still be 1: the re-enable belongs between
            # the attempts, not after the retry load.
            enables["n"] += 1
            db.enable_calls.append(on)
            if enables["n"] == 2 and on is True:
                assert calls["n"] == 1, (
                    "re-enable must precede the retry load "
                    "(enable side: load count at the re-enable)"
                )
                raise OSError("re-enable boom")

        calls = {"n": 0}
        db.enable_load_extension = enable

        async def load_extension(path):
            calls["n"] += 1
            db.load_extension_calls.append(path)
            if calls["n"] == 1:
                raise OSError("opening refusal")
            # The re-enable must have happened before this retry load; the
            # assert is gated to the retry call — the first load
            # legitimately sees [True].
            assert db.enable_calls == [True, True], (
                "re-enable must precede the retry load "
                "(load side: enable_calls at the retry load)"
            )

        db.load_extension = load_extension
        with caplog.at_level(logging.INFO, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is True
        assert calls["n"] == 2
        # The final re-disable runs even when the re-enable raised: the
        # security-relevant invariant on the exception path.
        assert db.enable_calls == [True, True, False]
        info_msgs = [
            r.getMessage() for r in caplog.records if r.levelno == logging.INFO
        ]
        assert info_msgs == [
            "sqlite-vec load_extension was refused (OSError: opening refusal); "
            "the retry succeeded (re-enable: raised; path /fake/vec0) — "
            "vector retrieval is on"
        ]

    async def test_loadable_path_raising_is_guarded_and_disables(
        self, caplog, monkeypatch
    ):
        """A raising loadable_path() must become the named return False —
        and the finally's re-disable must still run: the opening enable has
        already turned extension loading on, so a bypassed disable would
        leave the connection's flag set."""
        import sys
        import types

        def loadable():
            raise OSError("no vec0")

        monkeypatch.setitem(
            sys.modules, "sqlite_vec", types.SimpleNamespace(loadable_path=loadable)
        )
        db = FakeDB()
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is False
        assert any(
            r.levelno == logging.WARNING
            and "loadable_path() raised" in r.getMessage()
            for r in caplog.records
        )
        # The load was never attempted, and the re-disable still ran.
        assert db.load_extension_calls == []
        assert db.enable_calls == [True, False]

    async def test_import_failure_returns_false_and_disables(
        self, caplog, monkeypatch
    ):
        """The import-failure exit must also run the re-disable: the
        opening enable has already turned extension loading on, and a
        `return False` placed above the outer try would leak it. A None in
        sys.modules makes `import sqlite_vec` raise ImportError."""
        import sys

        monkeypatch.setitem(sys.modules, "sqlite_vec", None)
        db = FakeDB()
        with caplog.at_level(logging.WARNING, logger="corvidae.memory"):
            assert await MemoryPlugin._load_vec_extension(object(), db) is False
        assert any(
            r.levelno == logging.WARNING
            and "the package did not import" in r.getMessage()
            for r in caplog.records
        )
        assert db.load_extension_calls == []
        assert db.enable_calls == [True, False]


def _raiser(exc):
    async def enable(on):
        raise exc

    return enable
