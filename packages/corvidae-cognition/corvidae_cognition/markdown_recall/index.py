"""The markdown-folder recall index (#719).

A SQLite file (sqlite-vec vec0 + FTS5) that mirrors a folder of markdown
files. The files are the source of truth; the index is a cheap-to-rebuild
cache.

``reconcile()`` walks the folder, hashes what changed, re-chunks the new/edited
files, embeds the chunk texts that have no stored vector, and replaces each
file's index rows in one transaction.
It is idempotent and safe: an unreadable root, or a walk that finds zero files
while the manifest holds many (an unmounted folder), aborts and keeps the old
index rather than looking like mass deletion.

``search()`` runs vector KNN over ``chunks_vec`` and a keyword search over
``chunks_fts``, fused by reciprocal rank (RRF, C=60) exactly as
``MemoryPlugin`` does, and degrades to FTS5-only when the vec extension cannot
load or the embedding stage is unavailable. Text is canonical; vectors are a
cache.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import aiosqlite

from corvidae.persistence import DEFAULT_BUSY_TIMEOUT_MS
from corvidae_cognition.fts import (
    TOKENIZE_CLAUSE,
    create_fts_table,
    keyword_query,
    keyword_where,
)
from corvidae_cognition.markdown_recall.chunking import chunk_page

logger = logging.getLogger("corvidae.markdown_recall.index")

# Reciprocal rank fusion constant: a candidate earns 1 / (RRF_C + rank) from
# each ranked list it is in. 60 is the value from the original RRF paper, the
# same as memory.py.
RRF_C = 60
# How many rows each side overfetches before fusion, so the fused top-k is
# not starved when the two rankings disagree.
OVERFETCH = 3
# Most texts sent in one document-embedding request, so a request finishes well
# inside the client timeout however large the file (#1488).
EMBED_BATCH_SIZE = 32

# The chunker version stamped into the manifest meta: a change here (a new
# vendored chunker) rebuilds the whole index, like an encoder change.
# otterwiki-2: a merged stub section keeps its heading in the chunk text
# (#863), so every chunk's text is different — reconcile() only re-chunks a
# file whose content hash moved, so without this bump the fix would never
# reach a page nobody edits again.
# otterwiki-3: chunks are sized in UTF-8 bytes and cut as spans of the source
# (#1186), so every chunk boundary moves.
CHUNKER_VERSION = "otterwiki-3"

CHUNKS_DDL = """
CREATE TABLE IF NOT EXISTS chunks (
    rowid INTEGER PRIMARY KEY,
    path TEXT NOT NULL,          -- path relative to the folder root
    section_path TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content_hash TEXT NOT NULL,  -- sha256 of the source file
    text TEXT NOT NULL
)
"""

CHUNKS_FTS_DDL = f"""
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='rowid',
    {TOKENIZE_CLAUSE}
)
"""

# External-content FTS5 sync triggers. A chunk row is replaced (not updated)
# on a reconcile, so delete + insert, no update trigger.
CHUNKS_FTS_INSERT_TRIGGER = """
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END
"""

CHUNKS_FTS_DELETE_TRIGGER = """
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END
"""

MANIFEST_DDL = """
CREATE TABLE IF NOT EXISTS manifest (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    chunk_count INTEGER NOT NULL
)
"""

EMBEDDING_META_DDL = """
CREATE TABLE IF NOT EXISTS embedding_meta (
    encoder TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    document_prefix TEXT NOT NULL DEFAULT '',
    query_prefix TEXT NOT NULL DEFAULT '',
    chunker_version TEXT NOT NULL DEFAULT ''
)
"""


@dataclass(frozen=True)
class Hit:
    """One ranked result: a chunk's identity, text, and fused rank score."""

    rowid: int
    path: str
    section_path: str
    chunk_index: int
    text: str
    score: float


@dataclass(frozen=True)
class _EncoderIdentity:
    """The embedding profile's identity; a change rebuilds the index."""

    model: str
    dimensions: int
    document_prefix: str
    query_prefix: str


class MarkdownIndex:
    """The SQLite index over a folder of markdown files.

    ``root`` is the folder to mirror; ``db_path`` is the index file;
    ``get_client`` returns the embedding client (the ``llm`` stanza's
    ``embedding`` stage); ``get_identity`` returns the encoder identity (or
    None when no embedding profile is configured — the index is then
    FTS5-only).
    """

    def __init__(
        self,
        root: Path | list[Path],
        db_path: Path,
        get_client: Callable[[], Any],
        get_identity: Callable[[], _EncoderIdentity | None],
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> None:
        # Accept a single root (backward compat) or a list of roots.
        if isinstance(root, list):
            if not root:
                raise ValueError("markdown_recall: roots list is empty")
            for r in root:
                if not isinstance(r, (str, Path)) or (isinstance(r, str) and not r.strip()):
                    raise ValueError(
                        f"markdown_recall: root {r!r} is empty; "
                        "use a non-empty path"
                    )
            self._roots = [Path(r) for r in root]
            if len(self._roots) > 1:
                resolved = [r.resolve() for r in self._roots]
                names = [r.name for r in resolved]
                # Same-basename roots collide in the namespaced key space.
                seen = set()
                for n in names:
                    if not n:
                        raise ValueError(
                            "markdown_recall: a root resolves to an empty "
                            "basename (e.g. /); choose a subdirectory"
                        )
                    if n in seen:
                        raise ValueError(
                            f"markdown_recall: duplicate root basename {n!r}; "
                            "roots must have unique directory names"
                        )
                    seen.add(n)
                # Overlapping roots index the same files twice.
                for i, a in enumerate(resolved):
                    for b in resolved[i + 1:]:
                        if a.is_relative_to(b) or b.is_relative_to(a):
                            raise ValueError(
                                f"markdown_recall: roots {a} and {b} overlap; "
                                "one is nested inside the other"
                            )
        else:
            self._roots = [Path(root)]
        # Backward-compat alias: _root is the first root (single-root mode).
        self._root = self._roots[0]
        # Resolve roots once at construction (avoids CWD desync).
        self._roots = [r.resolve() for r in self._roots]
        # Precomputed name→root map for fast _resolve_path lookups.
        self._root_by_name: dict[str, Path] = {
            r.name: r for r in self._roots
        }
        self._db_path = Path(db_path)
        self._get_client = get_client
        self._get_identity = get_identity
        self._db: aiosqlite.Connection | None = None
        self._schema_ready = False
        self._vec_available = False
        self._encoder_mismatch = False
        self._busy_timeout_ms = busy_timeout_ms
        # Guards the shared connection: search and reconcile's database
        # sections serialize on it, never across a document embedding call.
        self._lock = asyncio.Lock()
        # One reconcile at a time (startup task and idle triggers).
        self._reconcile_lock = asyncio.Lock()

    # -- connection + schema ------------------------------------------------

    async def _connect(self) -> aiosqlite.Connection | None:
        """Open the index connection (WAL) or None when unavailable.

        Re-opens a stale closed connection: in the daemon the connection lives
        for the process (one loop, never closed), but a closed handle must not
        poison every later query — the schema is in the file, so re-opening is
        cheap.
        """
        if self._db is not None:
            try:
                await self._db.execute("SELECT 1")
                return self._db
            except Exception:
                self._db = None  # stale/closed: re-open below
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            db = await aiosqlite.connect(self._db_path)
            db.row_factory = aiosqlite.Row
            # Before journal_mode: that statement is itself a write on a
            # database another writer may hold, and until this pragma lands
            # the connection is on sqlite3's inherited 5 s default
            # (corvidae#1211).
            await db.execute(
                f"PRAGMA busy_timeout={self._busy_timeout_ms}"
            )
            await db.execute("PRAGMA journal_mode=WAL")
            self._db = db
            return db
        except Exception:
            logger.warning(
                "markdown recall: could not open the index at %s",
                self._db_path, exc_info=True,
            )
            return None

    async def _ensure_schema(self) -> aiosqlite.Connection | None:
        """Create the index tables; the vector surface only when it can exist.

        Safe to call repeatedly — a no-op once the schema landed. Returns the
        connection, or None when the index file is unavailable.
        """
        db = await self._connect()
        if db is None:
            return None
        if self._schema_ready:
            return db

        await db.execute(CHUNKS_DDL)
        await create_fts_table(db, "chunks_fts", CHUNKS_FTS_DDL)
        await db.execute(CHUNKS_FTS_INSERT_TRIGGER)
        await db.execute(CHUNKS_FTS_DELETE_TRIGGER)
        await db.execute(MANIFEST_DDL)
        await db.execute(EMBEDDING_META_DDL)

        identity = self._get_identity()
        # Always track the chunker version (and the encoder identity when
        # present), so a chunker bump rebuilds even an FTS-only index.
        await self._check_embedding_meta(db, identity)
        # Commit the schema bookkeeping before anything else runs. Stamping
        # embedding_meta is a DML, and this interpreter opens a write
        # transaction on the first DML, so an uncommitted stamp would hold the
        # write lock across the first embedding call of the pass that follows
        # -- including a full rebuild's (corvidae#1211).
        await db.commit()
        # The vector surface exists only with an embedding profile, a loadable
        # sqlite-vec extension, and no identity mismatch; anything else degrades
        # to FTS5-only. Text is canonical; vectors are a cache.
        if (
            identity is not None
            and await self._load_vec_extension(db)
            and not self._encoder_mismatch
        ):
            await db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0("
                f"rowid INTEGER PRIMARY KEY, embedding float[{identity.dimensions}])"
            )
            self._vec_available = True
        else:
            self._vec_available = False

        self._schema_ready = True
        return db

    async def _load_vec_extension(self, db: aiosqlite.Connection) -> bool:
        """Load sqlite-vec into the connection; False (never raises) on failure."""
        try:
            await db.enable_load_extension(True)
        except AttributeError:
            return False
        try:
            import sqlite_vec
            await db.load_extension(sqlite_vec.loadable_path())
            return True
        except Exception:
            logger.warning("markdown recall: sqlite-vec failed to load", exc_info=True)
            return False
        finally:
            try:
                await db.enable_load_extension(False)
            except Exception:
                logger.warning("markdown recall: could not re-disable extension loading")

    async def _check_embedding_meta(
        self, db: aiosqlite.Connection, identity: _EncoderIdentity | None
    ) -> None:
        """Set ``_encoder_mismatch`` when the stored identity differs from now.

        A ``None`` identity (FTS-only) is stored as a sentinel (empty model,
        zero dimensions) so the chunker version is always tracked and compared,
        and a transition to or from an embedding profile is detected. A
        mismatch means the index was built by a different encoder or chunker;
        reconcile() rebuilds everything in that case.
        """
        model = identity.model if identity is not None else ""
        dimensions = identity.dimensions if identity is not None else 0
        doc_prefix = identity.document_prefix if identity is not None else ""
        query_prefix = identity.query_prefix if identity is not None else ""
        async with db.execute(
            "SELECT encoder, dimensions, document_prefix, query_prefix, "
            "chunker_version FROM embedding_meta LIMIT 1"
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            await db.execute(
                "INSERT INTO embedding_meta (encoder, dimensions, document_prefix, "
                "query_prefix, chunker_version) VALUES (?, ?, ?, ?, ?)",
                (model, dimensions, doc_prefix, query_prefix, CHUNKER_VERSION),
            )
            self._encoder_mismatch = False
            return
        stored = (
            row["encoder"], row["dimensions"], row["document_prefix"],
            row["query_prefix"], row["chunker_version"],
        )
        current = (model, dimensions, doc_prefix, query_prefix, CHUNKER_VERSION)
        self._encoder_mismatch = stored != current
        if self._encoder_mismatch:
            logger.warning(
                "markdown recall: encoder/chunker identity changed "
                "(%r -> %r); the index will be rebuilt", stored, current,
            )

    # -- reconcile ----------------------------------------------------------

    def _walk(self) -> dict[str, tuple[int, int]] | None:
        """Map namespaced path -> (size, mtime_ns) for every .md under all roots.

        For a single root, paths are relative to that root (backward compat).
        For multiple roots, paths are prefixed with the root's basename so
        chunks from different roots don't collide (e.g. `values/radio.md`
        vs `skills/radio.md`).

        Returns None when any root is unreadable (the caller keeps the old
        index — a transient failure must not prune a root's rows). Never
        follows a symlink out of a folder.
        """
        multi = len(self._roots) > 1
        files: dict[str, tuple[int, int]] = {}
        for root in self._roots:
            if not root.is_dir():
                logger.warning(
                    "markdown recall: root %s is not a directory; "
                    "keeping the old index to avoid pruning its files",
                    root,
                )
                return None  # any root unreadable: keep the old index
            prefix = root.name if multi else ""
            try:
                for p in root.rglob("*.md"):
                    if p.is_symlink():
                        continue
                    if not p.is_file():
                        continue
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    rel = p.relative_to(root).as_posix()
                    key = f"{prefix}/{rel}" if prefix else rel
                    files[key] = (st.st_size, st.st_mtime_ns)
            except OSError:
                logger.warning(
                    "markdown recall: could not walk %s; "
                    "keeping the old index",
                    root, exc_info=True,
                )
                return None  # any root failure: keep the old index
        return files

    def _resolve_path(self, path: str) -> Path:
        """Resolve a (possibly namespaced) index path to a filesystem path.

        Single-root: path is relative to the root.
        Multi-root: path is <root_basename>/relative; look up the root
        by basename. Validates containment against the matched root to
        prevent path traversal.
        """
        if len(self._roots) == 1:
            matched_root = self._roots[0]
            candidate = matched_root / path
        elif "/" in path:
            prefix, rel = path.split("/", 1)
            matched_root = self._root_by_name.get(prefix)
            if matched_root is None:
                raise FileNotFoundError(
                    f"markdown recall: no root matches prefix {prefix!r} in {path!r}"
                )
            candidate = matched_root / rel
        else:
            raise FileNotFoundError(
                f"markdown recall: multi-root path {path!r} has no root prefix"
            )
        # Containment check (multi-root only; single-root path is unchanged).
        if len(self._roots) > 1:
            resolved = candidate.resolve()
            if not resolved.is_relative_to(matched_root.resolve()):
                raise FileNotFoundError(
                    f"markdown recall: path {path!r} escapes the root directory"
                )
        return candidate

    @staticmethod
    def _hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    async def _embed(
        self, texts: list[str], kind: str
    ) -> list[list[float] | None]:
        """Embed ``texts`` in requests of at most ``EMBED_BATCH_SIZE``.

        A request that fails yields None for its texts only; the rest still run.
        """
        out: list[list[float] | None] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start:start + EMBED_BATCH_SIZE]
            try:
                client = self._get_client()
                out.extend(await client.embed(batch, kind=kind))
            except Exception:
                logger.warning(
                    "markdown recall: embedding failed (%d texts, kind=%s); "
                    "the affected chunks stay un-embedded (FTS5-only for them)",
                    len(batch), kind, exc_info=True,
                )
                out.extend([None] * len(batch))
        return out

    async def reconcile(self) -> None:
        """Rebuild the index to match the folder. Idempotent and safe.

        The walk is the truth. Unchanged files are skipped; new/edited files
        are re-chunked, their new chunk texts embedded outside the connection
        lock, and their rows replaced in one transaction; missing files are
        deleted. An unreadable root, or a zero-file walk while the manifest
        holds many rows, aborts and keeps the old index (an unmounted folder
        must not look like mass deletion).
        """
        async with self._reconcile_lock:
            async with self._lock:
                db = await self._ensure_schema()
                if db is None:
                    return
                files = self._walk()
                if files is None:
                    logger.warning(
                        "markdown recall: no roots readable (%s); kept the old index",
                        self._roots,
                    )
                    return
                async with db.execute("SELECT count(*) AS n FROM manifest") as cursor:
                    row = await cursor.fetchone()
                manifest_count = row["n"] if row else 0
                # An unmounted folder reads as zero files; that is not mass deletion.
                if not files and manifest_count > 0:
                    logger.warning(
                        "markdown recall: walk of %s found no files but the manifest "
                        "holds %d; kept the old index (unmounted folder?)",
                        self._roots, manifest_count,
                    )
                    return

                # Per-root check: a present-but-empty root (transient unmount)
                # must not prune its rows. Collect the set of "frozen" prefixes
                # (manifest has entries, walk found none) and skip pruning for
                # those prefixes while still applying the diff for present roots.
                frozen_prefixes: set[str] = set()
                if len(self._roots) > 1 and manifest_count > 0:
                    walk_prefixes = {
                        p.split("/", 1)[0] for p in files if "/" in p
                    }
                    prefix_counts: dict[str, int] = {}
                    async with db.execute(
                        "SELECT path FROM manifest"
                    ) as cursor:
                        async for r in cursor:
                            mp = r["path"]
                            if "/" in mp:
                                pfx = mp.split("/", 1)[0]
                                prefix_counts[pfx] = prefix_counts.get(pfx, 0) + 1
                    for pfx, cnt in prefix_counts.items():
                        if pfx not in walk_prefixes:
                            logger.warning(
                                "markdown recall: root %r has %d manifest entries "
                                "but zero files in the walk; skipping prune for "
                                "this prefix (transient unmount?)",
                                pfx, cnt,
                            )
                            frozen_prefixes.add(pfx)

                rebuild = self._encoder_mismatch
                # Current manifest: path -> (size, mtime_ns, content_hash).
                current: dict[str, tuple[int, int, str]] = {}
                if not rebuild:
                    async with db.execute(
                        "SELECT path, size, mtime_ns, content_hash FROM manifest"
                    ) as cursor:
                        async for r in cursor:
                            current[r["path"]] = (
                                r["size"], r["mtime_ns"], r["content_hash"]
                            )

            # An encoder/chunker change rebuilds everything.
            if rebuild:
                await self._rebuild_all(db, files)
                return

            for path, (size, mtime_ns) in files.items():
                prev = current.get(path)
                if (
                    prev is not None
                    and prev[0] == size
                    and prev[1] == mtime_ns
                    and prev[2]
                ):
                    # Unchanged: the stat check is a shortcut. An empty hash means
                    # a batch failed before this file's vectors landed, so the
                    # shortcut must not take it -- that skip is what kept #1203
                    # permanent.
                    continue
                await self._reconcile_file(db, path, size, mtime_ns, prev)

            # Missing files: in the manifest, not in the walk.
            # Skip frozen prefixes (transient unmount protection).
            async with self._lock:
                for path in set(current) - set(files):
                    if "/" in path:
                        pfx = path.split("/", 1)[0]
                        if pfx in frozen_prefixes:
                            continue
                    await self._delete_file(db, path)
                await db.commit()
            await self._repair_missing_vectors(db, files)

    async def _repair_missing_vectors(
        self, db: aiosqlite.Connection, files: dict[str, tuple[int, int]]
    ) -> None:
        """Re-embed the chunks that have no vector, then report (#1203).

        The sentinel this module writes only marks batches that fail from now
        on. Rows written before it carry their real hash and their walk stat, so
        they satisfy the shortcut in ``reconcile`` and would never be retried --
        which is exactly the state the issue was filed from (707 chunks, five
        paths, real hashes). Keyed on the vector row, not on the hash, so those
        hosts heal on their next reconcile.
        """
        if not self._vec_available:
            return
        try:
            async with self._lock:
                async with db.execute(
                    "SELECT DISTINCT c.path FROM chunks c LEFT JOIN chunks_vec v "
                    "ON v.rowid = c.rowid WHERE v.rowid IS NULL"
                ) as cursor:
                    paths = [r["path"] for r in await cursor.fetchall()]
        except Exception:
            logger.warning(
                "markdown recall: could not list chunks without a vector; "
                "skipping the repair sweep",
                exc_info=True,
            )
            return
        for path in paths:
            stat = files.get(path)
            if stat is None:
                continue  # not in this walk: the prune already removed it
            # prev None forces a re-chunk; only chunks still without a vector
            # are re-embedded, and a failure writes the sentinel again, so the
            # retry continues next time.
            await self._reconcile_file(db, path, stat[0], stat[1], None)
        await self._warn_missing_vectors(db)

    async def _warn_missing_vectors(self, db: aiosqlite.Connection) -> None:
        """Say how many chunks have no vector; say they are being retried (#1203).

        The degradation is invisible to callers otherwise: those chunks are
        reachable only through the FTS5 half of the search.
        """
        if not self._vec_available:
            return
        try:
            async with self._lock:
                async with db.execute(
                    "SELECT count(*) AS n FROM chunks c LEFT JOIN chunks_vec v "
                    "ON v.rowid = c.rowid WHERE v.rowid IS NULL"
                ) as cursor:
                    row = await cursor.fetchone()
        except Exception:
            logger.warning(
                "markdown recall: could not count chunks without a vector",
                exc_info=True,
            )
            return
        missing = row["n"] if row else 0
        if missing:
            logger.warning(
                "markdown recall: %d chunks have no vector (FTS5-only); they are "
                "re-embedded on a later reconcile",
                missing,
            )

    async def _rebuild_all(
        self, db: aiosqlite.Connection, files: dict[str, tuple[int, int]]
    ) -> None:
        """Drop all rows and reindex every file (encoder/chunker changed).

        The vector surface is dropped and recreated with the current identity's
        dimensions: after a dimension change the old table would reject new
        inserts (rolling back every file), and after a chunker-only change the
        stale rowids would join to different text on the next start.
        """
        logger.info("markdown recall: rebuilding the whole index (identity changed)")
        identity = self._get_identity()
        model = identity.model if identity is not None else ""
        dimensions = identity.dimensions if identity is not None else 0
        doc_prefix = identity.document_prefix if identity is not None else ""
        query_prefix = identity.query_prefix if identity is not None else ""
        async with self._lock:
            # Re-stamp the identity (sentinel when FTS-only) so future reconciles match.
            await db.execute(
                "UPDATE embedding_meta SET encoder=?, dimensions=?, "
                "document_prefix=?, query_prefix=?, chunker_version=?",
                (model, dimensions, doc_prefix, query_prefix, CHUNKER_VERSION),
            )
            self._encoder_mismatch = False
            # Drop + recreate the vector surface with the current dimensions.
            if identity is not None and await self._load_vec_extension(db):
                await db.execute("DROP TABLE IF EXISTS chunks_vec")
                await db.execute(
                    "CREATE VIRTUAL TABLE chunks_vec USING vec0("
                    f"rowid INTEGER PRIMARY KEY, embedding float[{identity.dimensions}])"
                )
                self._vec_available = True
            else:
                await db.execute("DROP TABLE IF EXISTS chunks_vec")
                self._vec_available = False
            # Commit the DDL before any embedding call. With no implicit BEGIN for
            # DDL, aiosqlite's autocommit is off, so the DROP/CREATE above opens a
            # transaction that would otherwise stay open until the first file's
            # commit -- i.e. across this rebuild's first embedding call, which is
            # the hold this change is about (corvidae#1211).
            await db.commit()
        # Reindex every file. No global DELETE FROM chunks / manifest here:
        # this interpreter opens a write transaction on the first DML, so a
        # wipe-then-commit would leave readers on an empty index for the length
        # of the rebuild -- in WAL mode a read-only transaction keeps seeing the
        # pre-transaction snapshot, which is what the uncommitted wipe used to
        # give them -- and _embed() swallows provider failures, so wiping first
        # can empty the index with a broken model and nothing to rebuild from.
        # Each file's rows are dropped and replaced inside its own short
        # transaction by _replace_file_chunks instead.
        for path, (size, mtime_ns) in files.items():
            await self._reconcile_file(db, path, size, mtime_ns, None)
        # Rows for paths the walk no longer yields: the manifest is rewritten
        # per file above, so this is the only place a stale row can still hide.
        kept = list(files)
        marks = ",".join("?" * len(kept))
        async with self._lock:
            await db.execute(f"DELETE FROM chunks WHERE path NOT IN ({marks})", kept)
            await db.execute(f"DELETE FROM manifest WHERE path NOT IN ({marks})", kept)
            await db.commit()
        await self._warn_missing_vectors(db)

    async def _reconcile_file(
        self,
        db: aiosqlite.Connection,
        path: str,
        size: int,
        mtime_ns: int,
        prev: tuple[int, int, str] | None,
    ) -> None:
        """Index one file: hash, and re-chunk only when the hash changed."""
        try:
            full = self._resolve_path(path)
            data = full.read_bytes()
        except OSError:
            logger.warning("markdown recall: could not read %s", path, exc_info=True)
            return
        # Re-stat after reading: skip a file written mid-read.
        try:
            st = full.stat()
        except OSError:
            return
        if st.st_mtime_ns != mtime_ns or st.st_size != size:
            # Changed while we read it (either stat moved); skip, the next
            # reconcile picks up the settled state. `or`, not `and`: a
            # same-size in-place edit must not slip through.
            return
        content_hash = self._hash_bytes(data)
        # Hash unchanged (an mtime-only touch): update the mtime, keep the rows.
        if prev is not None and prev[2] == content_hash:
            async with self._lock:
                await db.execute(
                    "UPDATE manifest SET mtime_ns=? WHERE path=?", (mtime_ns, path)
                )
                # Commit the touch: leaving this DML open would hold the write
                # lock across the next file's embedding call (corvidae#1211).
                await db.commit()
            return
        text = data.decode("utf-8", errors="replace")
        chunks = chunk_page(path, text)
        texts = [c["text"] for c in chunks]
        # Chunk text carries its heading context, so equal text is equal
        # embedding input: a chunk already stored under this path keeps its vector.
        stored: dict[str, bytes] = {}
        if self._vec_available:
            async with self._lock:
                async with db.execute(
                    "SELECT c.text, v.embedding FROM chunks c "
                    "JOIN chunks_vec v ON v.rowid = c.rowid WHERE c.path=?",
                    (path,),
                ) as cursor:
                    stored = {r[0]: r[1] for r in await cursor.fetchall()}
        missing = list(dict.fromkeys(t for t in texts if t not in stored))
        embedded = await self._embed(missing, "document")
        vectors: list[bytes | None]
        if self._vec_available:
            import sqlite_vec

            fresh = {
                t: sqlite_vec.serialize_float32(v)
                for t, v in zip(missing, embedded)
                if v is not None
            }
            vectors = [stored.get(t) or fresh.get(t) for t in texts]
        else:
            vectors = [None] * len(texts)
        if self._vec_available and any(v is None for v in vectors):
            # The chunks are written but their vectors are not, so this file is
            # NOT settled: recording its real hash would let the next reconcile
            # take the mtime-only branch and leave those chunks un-embedded for
            # good (#1203). An empty hash is never a sha256, so the file is
            # re-indexed until an embedding succeeds.
            settled_hash = ""
        else:
            settled_hash = content_hash
        async with self._lock:
            await self._replace_file_chunks(
                db, path, size, mtime_ns, settled_hash, chunks, vectors
            )

    async def _replace_file_chunks(
        self,
        db: aiosqlite.Connection,
        path: str,
        size: int,
        mtime_ns: int,
        content_hash: str,
        chunks: list[dict],
        vectors: list[bytes | None],
    ) -> None:
        """Replace one file's chunk + vec + manifest rows in one transaction.

        ``vectors`` are serialized float32 blobs, one per chunk. The caller
        holds ``_lock``.
        """
        try:
            if self._vec_available:
                async with db.execute(
                    "SELECT rowid FROM chunks WHERE path=?", (path,)
                ) as c:
                    old_rowids = [r[0] for r in await c.fetchall()]
                for rid in old_rowids:
                    await db.execute("DELETE FROM chunks_vec WHERE rowid=?", (rid,))
            await db.execute("DELETE FROM chunks WHERE path=?", (path,))
            rows: list[tuple] = []
            vec_rows: list[tuple] = []
            for i, c in enumerate(chunks):
                cur = await db.execute(
                    "INSERT INTO chunks (path, section_path, chunk_index, "
                    "content_hash, text) VALUES (?, ?, ?, ?, ?)",
                    (
                        path, c["metadata"]["section_path"],
                        c["metadata"]["chunk_index"], content_hash, c["text"],
                    ),
                )
                rowid = cur.lastrowid
                rows.append(rowid)
                v = vectors[i] if i < len(vectors) else None
                if self._vec_available and v is not None:
                    vec_rows.append((rowid, v))
            if vec_rows:
                await db.executemany(
                    "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                    vec_rows,
                )
            await db.execute(
                "INSERT OR REPLACE INTO manifest (path, size, mtime_ns, "
                "content_hash, chunk_count) VALUES (?, ?, ?, ?, ?)",
                (path, size, mtime_ns, content_hash, len(chunks)),
            )
            await db.commit()
        except Exception:
            await db.rollback()
            raise

    async def _delete_file(self, db: aiosqlite.Connection, path: str) -> None:
        """Delete one file's chunk + vec + manifest rows."""
        if self._vec_available:
            async with db.execute(
                "SELECT rowid FROM chunks WHERE path=?", (path,)
            ) as c:
                rowids = [r[0] for r in await c.fetchall()]
            for rid in rowids:
                await db.execute("DELETE FROM chunks_vec WHERE rowid=?", (rid,))
        await db.execute("DELETE FROM chunks WHERE path=?", (path,))
        await db.execute("DELETE FROM manifest WHERE path=?", (path,))

    # -- search -------------------------------------------------------------

    async def search(self, query: str, k: int = 5) -> list[Hit]:
        """Return the top-``k`` chunks for ``query``, in fused rank order.

        Vector KNN + FTS5 fused by RRF when the vec surface is available and
        the query embeds; FTS5-only otherwise. An empty/absent index yields [].
        """
        async with self._lock:
            db = await self._ensure_schema()
            if db is None:
                return []
            vec_rank: dict[int, int] = {}
            fts_rank: dict[int, int] = {}
            fts_ids: list[int] = []
            # FTS side (always attempted; it is the degrade path).
            try:
                fts_ids = await self._fts_ids(db, query, k * OVERFETCH)
                fts_rank = {rid: i for i, rid in enumerate(fts_ids, start=1)}
            except Exception:
                logger.warning("markdown recall: FTS5 search failed", exc_info=True)
            # Vector side (only when the surface exists and the query embeds).
            if self._vec_available:
                qv = await self._embed([query], "query")
                if qv and qv[0] is not None:
                    try:
                        vec_rank = await self._vec_ids(db, qv[0], k * OVERFETCH)
                    except Exception:
                        logger.warning(
                            "markdown recall: vector search failed; "
                            "ranking the FTS side alone", exc_info=True,
                        )
            return await self._fuse(db, vec_rank, fts_rank, k)

    async def _fts_ids(
        self, db: aiosqlite.Connection, query: str, limit: int
    ) -> list[int]:
        """Rowids matching ``query``: bm25 order over 3-character pieces, or
        a LIKE scan (by rowid) for a query of only short terms."""
        q = keyword_query(query)
        if not q.terms:
            return []
        where, params = keyword_where(q, "chunks_fts", "text")
        order = "bm25(chunks_fts)" if q.match is not None else "rowid"
        async with db.execute(
            f"SELECT rowid FROM chunks_fts WHERE {where} ORDER BY {order} LIMIT ?",
            (*params, limit),
        ) as cursor:
            return [row[0] for row in await cursor.fetchall()]

    async def _vec_ids(
        self, db: aiosqlite.Connection, query_vector: list[float], limit: int
    ) -> dict[int, int]:
        """rowid -> 1-based KNN rank for the query vector."""
        import sqlite_vec

        serialized = sqlite_vec.serialize_float32(query_vector)
        async with db.execute(
            "SELECT rowid FROM chunks_vec "
            "ORDER BY vec_distance_cosine(embedding, ?) LIMIT ?",
            (serialized, limit),
        ) as cursor:
            rows = await cursor.fetchall()
        return {row[0]: i for i, row in enumerate(rows, start=1)}

    async def _fuse(
        self,
        db: aiosqlite.Connection,
        vec_rank: dict[int, int],
        fts_rank: dict[int, int],
        k: int,
    ) -> list[Hit]:
        """Fused RRF over the two rank maps, joined to chunk rows."""
        pool = set(vec_rank) | set(fts_rank)
        if not pool:
            return []
        scored = []
        for rid in pool:
            score = 0.0
            if rid in vec_rank:
                score += 1.0 / (RRF_C + vec_rank[rid])
            if rid in fts_rank:
                score += 1.0 / (RRF_C + fts_rank[rid])
            scored.append((score, rid))
        scored.sort(key=lambda t: (-t[0], t[1]))
        top = [rid for _score, rid in scored[:k]]
        if not top:
            return []
        marks = ",".join("?" for _ in top)
        async with db.execute(
            f"SELECT rowid, path, section_path, chunk_index, text FROM chunks "
            f"WHERE rowid IN ({marks})",
            top,
        ) as cursor:
            rows = {row["rowid"]: row for row in await cursor.fetchall()}
        hits = []
        for score, rid in scored[:k]:
            row = rows.get(rid)
            if row is None:
                continue
            hits.append(
                Hit(
                    rowid=rid, path=row["path"], section_path=row["section_path"],
                    chunk_index=row["chunk_index"], text=row["text"], score=score,
                )
            )
        return hits

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None
            self._schema_ready = False
