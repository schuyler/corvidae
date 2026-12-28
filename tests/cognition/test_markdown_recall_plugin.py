"""Tests for the markdown-folder recall source plugin (#719).

These tests go through the real plugin manager: a folder of markdown files and
a plain user message. The integration is exercised FTS5-only (no embedding
profile configured) — the vector path is covered at the index level; here the
point is the wiring (config, on_init, the startup reconcile, search/render, and
the ``before_held_compose`` contribution, which ``test_recall_contribution.py`` pins
for a folder with hits).
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import aiosqlite
import pytest
from _optional_extras import optional_extra

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.markdown_recall import MarkdownRecallPlugin
    from corvidae_cognition.markdown_recall.index import Hit

from fake_clock import install_kernel_clock

from corvidae.channel import Channel
from corvidae.context import ContextWindow
from corvidae.hooks import create_plugin_manager, install_plugin_hookspecs
from corvidae.persistence import PersistencePlugin, init_db

# These tests force the vector path on, which imports sqlite-vec.
requires_vec = pytest.mark.skipif(
    importlib.util.find_spec("sqlite_vec") is None, reason="sqlite-vec not installed"
)


def write_folder(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (root / name).write_text(content)


async def make(config: dict, root: Path, tmp_path: Path) -> SimpleNamespace:
    """The markdown-recall source on a real plugin manager.

    ``db_path`` is always overridden to ``tmp_path`` so no test can write
    into the checkout's ``state/`` (the ``state_dir_guard`` autouse fixture
    fails on that).
    """
    config = dict(config)
    block = dict(config.get("markdown_recall", {}))
    block["db_path"] = str(tmp_path / "index.db")
    config["markdown_recall"] = block
    db = await aiosqlite.connect(":memory:")
    await init_db(db)
    pm = create_plugin_manager()
    persistence = PersistencePlugin(pm)
    persistence.db = db
    pm.register(persistence, name="persistence")
    # Kernel clock MarkdownRecallPlugin.on_start resolves.
    install_kernel_clock(pm)
    source = MarkdownRecallPlugin()
    pm.register(source, name="markdown_recall")
    install_plugin_hookspecs(pm)
    await source.on_init(pm=pm, config=config)
    channel = Channel(transport="test", scope="recall")
    channel.conversation = ContextWindow(channel.id)
    return SimpleNamespace(
        pm=pm, source=source, channel=channel,
        conv=channel.conversation, db=db,
    )


@pytest.fixture
async def build(tmp_path):
    opened: list[aiosqlite.Connection] = []

    async def _make(config: dict, root: Path):
        env = await make(config, root, tmp_path)
        opened.append(env.db)
        return env

    yield _make
    for db in opened:
        await db.close()


async def turn(env: SimpleNamespace) -> object:
    """The turn's before_held_compose answer from the source."""
    return await env.source.before_held_compose(
        channel=env.channel, trace_id="t", annotations={"origin": "user"}
    )


def user(env: SimpleNamespace, text: str) -> None:
    env.conv.append({"role": "user", "content": text})


async def test_search_returns_ranked_hits_and_render_is_stable(build, tmp_path):
    # The before_held_compose hand-off is the mixin's behavior, covered by
    # test_recall_mixin.py. Here: the
    # wiring — the plugin's search against the index, and render's stable line.
    root = tmp_path / "notes"
    write_folder(root, {
        "radio.md": "# Waterfall\n\nThe waterfall display maps the spectrum over time.",
        "cooking.md": "# Other\n\nUnrelated content about fermentation and cooking.",
    })
    config = {"markdown_recall": {
        "root": str(root), "db_path": str(tmp_path / "index.db"),
    }}
    env = await build(config, root)
    await env.source._reconcile()  # build the index directly (deterministic)
    from corvidae_cognition.recall import RecallContext
    ctx = RecallContext(channel=env.channel, trace_id="t", annotations={})
    hits = await env.source.search("waterfall spectrum", ctx)
    assert hits, "expected at least one hit"
    assert any("waterfall" in h.text.lower() for h in hits)
    line = env.source.render(hits[0])
    assert line.startswith("[") and "waterfall" in line.lower()
    # Deterministic: a second identical search renders the same top line.
    again = await env.source.search("waterfall spectrum", ctx)
    assert env.source.render(again[0]) == line


async def test_reconcile_builds_the_index(build, tmp_path):
    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\nalpha beta gamma content"})
    config = {"markdown_recall": {
        "root": str(root), "db_path": str(tmp_path / "index.db"),
    }}
    env = await build(config, root)
    await env.source.on_start(config)
    await env.source._reconcile_task
    db = env.source._index._db
    async with db.execute("SELECT count(*) AS n FROM manifest") as c:
        assert (await c.fetchone())["n"] == 1
    async with db.execute("SELECT count(*) AS n FROM chunks") as c:
        assert (await c.fetchone())["n"] >= 1


async def test_missing_folder_is_fail_soft(build, tmp_path):
    root = tmp_path / "does-not-exist"
    config = {"markdown_recall": {
        "root": str(root), "db_path": str(tmp_path / "index.db"),
    }}
    env = await build(config, root)
    await env.source.on_start(config)
    await env.source._reconcile_task  # must not raise
    user(env, "anything at all")
    assert await turn(env) is None  # no index, nothing contributed, no crash


async def test_config_validation_names_the_key(build, tmp_path):
    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\ncontent"})
    config = {"markdown_recall": {
        "root": str(root), "db_path": str(tmp_path / "index.db"),
        "max_hits": "five",  # malformed
    }}
    with pytest.raises(ValueError) as exc:
        await make(config, root, tmp_path)
    msg = str(exc.value)
    assert "max_hits" in msg
    assert "five" in msg


def test_render_is_a_stable_line():
    plugin = MarkdownRecallPlugin()
    # The chunker embeds the section prefix into the text; render returns it
    # as-is (adding the prefix again would double it).
    text = "[Waterfall] The waterfall maps the spectrum."
    hit = Hit(
        rowid=1, path="a.md", section_path="Waterfall",
        chunk_index=0, text=text, score=1.0,
    )
    assert plugin.render(hit) == text


async def test_on_stop_closes_the_index(build, tmp_path):
    """#738: on_stop closes the aiosqlite connection so the worker thread
    can exit and the daemon doesn't hang at interpreter shutdown."""
    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\nalpha content"})
    config = {"markdown_recall": {"root": str(root), "db_path": str(tmp_path / "index.db")}}
    env = await build(config, root)
    await env.source._reconcile()  # open the connection
    assert env.source._index._db is not None, "connection should be open"
    await env.source.on_stop()
    assert env.source._index._db is None, "connection should be closed"


async def test_unconfigured_source_is_inert_in_before_compose(tmp_path):
    """#739: an unconfigured plugin (no markdown_recall block) must not raise
    in before_held_compose. The gate is initialized, search returns None, and
    nothing is contributed.

    Bypasses the make() helper, which always injects a markdown_recall block
    for the db_path override.
    """
    db = await aiosqlite.connect(":memory:")
    await init_db(db)
    pm = create_plugin_manager()
    persistence = PersistencePlugin(pm)
    persistence.db = db
    pm.register(persistence, name="persistence")
    # Kernel clock MarkdownRecallPlugin.on_start resolves.
    install_kernel_clock(pm)
    source = MarkdownRecallPlugin()
    pm.register(source, name="markdown_recall")
    install_plugin_hookspecs(pm)
    await source.on_init(pm=pm, config={})  # no markdown_recall block
    channel = Channel(transport="test", scope="recall")
    channel.conversation = ContextWindow(channel.id)

    # The gate must be initialized (not None), or before_held_compose raises.
    assert source._recall_gate is not None, "gate must be initialized"
    # The index must be None (inert).
    assert source._index is None, "index must be None when unconfigured"
    # before_held_compose must not raise, and contributes nothing.
    channel.conversation.append({"role": "user", "content": "hello"})
    assert await source.before_held_compose(
        channel=channel, trace_id="t", annotations={"origin": "user"}
    ) is None
    # on_stop on an inert plugin must not raise.
    await source.on_stop()
    await db.close()


async def test_on_stop_cancels_active_reconcile_task(build, tmp_path):
    """#738 review: on_stop must cancel AND await the startup task before
    closing the index. A cancel() without await leaves the task pending,
    and the reconcile can hit a closed connection."""
    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\nalpha content"})
    config = {"markdown_recall": {"root": str(root), "db_path": str(tmp_path / "index.db")}}
    env = await build(config, root)
    # Start the plugin (creates the startup task).
    await env.source.on_start(config)
    assert env.source._reconcile_task is not None, "startup task should exist"
    # on_stop must cancel and await it.
    await env.source.on_stop()
    assert env.source._reconcile_task.done(), "startup task should be done"
    assert env.source._index._db is None, "connection should be closed"


async def test_roots_list_config(build, tmp_path):
    """markdown_recall.roots (list) is accepted, passed to the index,
    and reconciles correctly."""
    values = tmp_path / "values"
    skills = tmp_path / "skills"
    values.mkdir()
    skills.mkdir()
    (values / "test.md").write_text("# Test")
    (skills / "skill.md").write_text("# Skill")

    env = await build(
        {"markdown_recall": {"roots": [str(values), str(skills)]}},
        values,
    )
    assert isinstance(env.source._root, list)
    assert len(env.source._root) == 2
    # The index received the multi-root config
    assert len(env.source._index._roots) == 2
    # Reconcile works end-to-end through the plugin
    await env.source._index.reconcile()
    async with env.source._index._db.execute(
        "SELECT count(*) FROM manifest"
    ) as cur:
        (count,) = await cur.fetchone()
    assert count == 2
    await env.source.on_stop()


async def test_empty_roots_rejected(build, tmp_path):
    """markdown_recall.roots: [] is rejected with a clear error."""
    import pytest
    values = tmp_path / "values"
    values.mkdir()
    with pytest.raises(ValueError, match="non-empty"):
        await build({"markdown_recall": {"roots": []}}, values)


async def test_single_root_backward_compat(build, tmp_path):
    """markdown_recall.root (single string) still works after the config change."""
    values = tmp_path / "values"
    values.mkdir()
    (values / "test.md").write_text("# Test")

    env = await build(
        {"markdown_recall": {"root": str(values)}},
        values,
    )
    from pathlib import Path
    assert isinstance(env.source._root, Path)
    await env.source.on_stop()


@requires_vec
async def test_a_failed_embedding_leaves_the_file_unsettled(build, tmp_path, monkeypatch):
    """#1203: a file whose vectors failed must not be recorded as settled.

    The manifest hash is what the next reconcile compares, so writing the real
    hash after a failed batch is what made the loss permanent: the file looked
    indexed and its chunks stayed FTS5-only forever.
    """
    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\nalpha beta gamma content"})
    env = await build(
        {"markdown_recall": {"root": str(root), "db_path": str(tmp_path / "index.db")}},
        root,
    )
    await env.source.on_start(
        {"markdown_recall": {"root": str(root), "db_path": str(tmp_path / "index.db")}}
    )
    await env.source._reconcile_task
    index = env.source._index
    db = index._db

    async def failing(texts, kind):
        return [None] * len(texts)

    seen = {}

    async def capture(db_, path, size, mtime_ns, content_hash, chunks, vectors):
        seen["hash"] = content_hash
        seen["vectors"] = vectors

    monkeypatch.setattr(index, "_embed", failing)
    monkeypatch.setattr(index, "_vec_available", True)
    monkeypatch.setattr(index, "_replace_file_chunks", capture)
    await db.execute("CREATE TABLE IF NOT EXISTS chunks_vec (rowid INTEGER PRIMARY KEY, embedding BLOB)")

    data = (root / "a.md").read_bytes()
    st = (root / "a.md").stat()
    await index._reconcile_file(db, "a.md", st.st_size, st.st_mtime_ns, None)

    assert seen["vectors"] and all(v is None for v in seen["vectors"])
    assert seen["hash"] == "", (
        "a failed embedding must leave the file unsettled so the next reconcile "
        "re-embeds it; a real hash here is #1203's permanent loss"
    )


@requires_vec
async def test_a_healthy_reconcile_retries_a_file_whose_batch_failed(
    build, tmp_path, monkeypatch
):
    """#1203 review: the empty hash must actually be read by the next reconcile.

    The settle path compares size and mtime first, so without a guard an
    unchanged file skips `_reconcile_file` entirely and the sentinel is never
    seen: zero embed calls, and the chunks stay un-embedded for good.
    """
    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\nalpha beta gamma content"})
    config = {"markdown_recall": {"root": str(root), "db_path": str(tmp_path / "index.db")}}
    env = await build(config, root)
    await env.source.on_start(config)
    await env.source._reconcile_task
    index = env.source._index
    db = index._db

    calls = {"embed": 0, "hash": []}

    async def capture(db_, path, size, mtime_ns, content_hash, chunks, vectors):
        calls["hash"].append(content_hash)
        # Drop the file's chunk rows, as the real method does: stale vectorless
        # rows left behind would send the repair sweep back to this file.
        await db_.execute("DELETE FROM chunks WHERE path=?", (path,))
        await db_.execute(
            "INSERT OR REPLACE INTO manifest (path, size, mtime_ns, content_hash, "
            "chunk_count) VALUES (?, ?, ?, ?, ?)",
            (path, size, mtime_ns, content_hash, len(chunks)),
        )
        await db_.commit()

    monkeypatch.setattr(index, "_vec_available", True)
    monkeypatch.setattr(index, "_replace_file_chunks", capture)
    await db.execute("CREATE TABLE IF NOT EXISTS chunks_vec (rowid INTEGER PRIMARY KEY, embedding BLOB)")

    async def failing(texts, kind):
        calls["embed"] += 1
        return [None] * len(texts)

    monkeypatch.setattr(index, "_embed", failing)
    (root / "a.md").write_text("# A\n\nalpha beta gamma content, edited once")
    await index.reconcile()
    assert calls["hash"][-1] == "", "the failed batch must leave the file unsettled"

    async def healthy(texts, kind):
        calls["embed"] += 1
        return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr(index, "_embed", healthy)
    before = calls["embed"]
    await index.reconcile()  # no edit, no touch: only the sentinel can trigger it
    assert calls["embed"] == before + 1, (
        "an unchanged file with an empty hash must still be re-embedded"
    )
    assert calls["hash"][-1] != "", "the successful batch settles the file"


@requires_vec
async def test_a_host_with_pre_existing_unembedded_chunks_heals(
    build, tmp_path, monkeypatch
):
    """#1203 review: rows written before the sentinel carry a real hash.

    They satisfy the size/mtime shortcut, so the empty-hash marker cannot find
    them. The sweep keys on the missing vector row instead, which is the only
    thing those hosts have in common with a fresh failure.
    """
    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\nalpha beta gamma content"})
    config = {"markdown_recall": {"root": str(root), "db_path": str(tmp_path / "index.db")}}
    env = await build(config, root)
    await env.source.on_start(config)
    await env.source._reconcile_task
    index = env.source._index
    db = index._db

    calls = {"embed": 0}

    async def capture(db_, path, size, mtime_ns, content_hash, chunks, vectors):
        await db_.execute(
            "INSERT OR REPLACE INTO manifest (path, size, mtime_ns, content_hash, "
            "chunk_count) VALUES (?, ?, ?, ?, ?)",
            (path, size, mtime_ns, content_hash, len(chunks)),
        )
        await db_.commit()

    async def healthy(texts, kind):
        calls["embed"] += 1
        return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr(index, "_vec_available", True)
    monkeypatch.setattr(index, "_replace_file_chunks", capture)
    monkeypatch.setattr(index, "_embed", healthy)
    # The vector table the old host has, with none of this file's rows in it:
    # the manifest still carries the real hash written before #1203.
    await db.execute("CREATE TABLE IF NOT EXISTS chunks_vec (rowid INTEGER PRIMARY KEY, embedding BLOB)")
    await db.commit()
    async with db.execute("SELECT content_hash FROM manifest") as c:
        [(real_hash,)] = await c.fetchall()
    assert real_hash, "the pre-existing row must look settled, as the issue's host does"

    await index.reconcile()
    assert calls["embed"] >= 1, "a settled hash must not protect a chunk with no vector"


async def test_busy_timeout_config_reaches_the_index_connection(build, tmp_path):
    """#1418: daemon.sqlite_busy_timeout_ms must travel through the plugin's
    config pass-through into the index connection's PRAGMA. The index-level
    tests in test_markdown_recall_index.py hand the constructor their own
    number, so a rewire of the plugin's busy_timeout_ms argument would leave
    them green while the configured value never reaches the connection."""
    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\nhello\n"})
    config = {
        "markdown_recall": {"root": str(root)},
        "daemon": {"sqlite_busy_timeout_ms": 4321},
    }
    env = await build(config, root)
    source = env.source
    db = await source._index._connect()
    try:
        async with db.execute("PRAGMA busy_timeout") as cursor:
            row = await cursor.fetchone()
        assert row[0] == 4321, (
            f"daemon.sqlite_busy_timeout_ms=4321 did not reach the index "
            f"connection (PRAGMA busy_timeout read {row[0]})"
        )
    finally:
        await db.close()
        await source.on_stop()


async def test_on_idle_reconciles_in_the_background_one_at_a_time(build, tmp_path):
    """on_idle starts a reconcile and returns without waiting for it; a
    firing while one runs starts no second one; the next firing after it
    finishes starts another."""
    import asyncio

    root = tmp_path / "notes"
    write_folder(root, {"a.md": "# A\n\nalpha"})
    env = await build({"markdown_recall": {"root": str(root)}}, root)
    gate = asyncio.Event()
    calls = []

    async def held_reconcile():
        calls.append(1)
        await gate.wait()

    env.source._index.reconcile = held_reconcile
    await env.source.on_idle()
    await asyncio.sleep(0)
    await env.source.on_idle()
    await asyncio.sleep(0)
    assert calls == [1]

    gate.set()
    await env.source._reconcile_task
    await env.source.on_idle()
    await env.source._reconcile_task
    assert calls == [1, 1]
    await env.source.on_stop()
