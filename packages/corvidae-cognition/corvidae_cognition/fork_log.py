"""The content record of every fork: inputs, findings, verdict, label (#1204).

``usage_log`` counts what a fork spent; this table records what it saw and
produced, so a tuning query or a distillation corpus can join the two by
``trace_id``.

Capture is content-addressed, not a snapshot. A fork's prompt is a list of
rendered messages, so the row keeps ``prompt_sha256`` over that list plus a
reference to the window rows it came from; the message text itself is already
durable in ``message_log``. The one rendered input that is not durable -- the
system prompt, which lives only in the live window -- is stored once per
version in ``fork_block``, keyed by its own hash. A sampled fraction of forks
also stores the whole rendered list there, as a check on the reconstruction.

Storage is unbounded: no configuration caps it, and nothing deletes rows or
text, so the log grows until the operator prunes it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import zlib
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

import aiosqlite

from corvidae.session_writer import MAX_WRITE_DEADLINE_S, WriteCursor

if TYPE_CHECKING:
    from corvidae.persistence import PersistencePlugin

logger = logging.getLogger("corvidae.fork_log")

#: One statement per entry: the write route runs a unit's statements one
#: ``execute`` at a time, because ``executescript`` commits the kernel's
#: transaction (#1211).
SCHEMA: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS fork_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    stage TEXT NOT NULL,
    point TEXT,
    channel_id TEXT NOT NULL,
    trace_id TEXT,
    lens_id TEXT,
    profile TEXT,
    model TEXT,
    question_sha256 BLOB,
    question_text TEXT,
    instruction TEXT,
    window_first_rowid INTEGER,
    window_last_rowid INTEGER,
    window_cut INTEGER,
    prompt_sha256 BLOB NOT NULL,
    block_count INTEGER NOT NULL DEFAULT 0,
    renderer_sha TEXT,
    findings_json TEXT,
    verdict TEXT,
    label TEXT,
    label_reason TEXT,
    latency_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cached_tokens INTEGER,
    snapshot_sha256 TEXT,
    system_sha256 TEXT,
    chain_parent INTEGER,
    chain_from INTEGER NOT NULL DEFAULT 0,
    reconstructable INTEGER NOT NULL DEFAULT 1
)""",
    # Only the block digests a fork appends to its parent's list: repeating the
    # whole array per fork costs more than the row (measured, #1204).
    """CREATE TABLE IF NOT EXISTS fork_digest (
    fork_id INTEGER NOT NULL,
    ordinal INTEGER NOT NULL,
    digest BLOB NOT NULL,
    PRIMARY KEY (fork_id, ordinal)
)""",
    # Rendered text that has no durable home elsewhere, compressed, by hash.
    """CREATE TABLE IF NOT EXISTS fork_block (
    sha256 TEXT PRIMARY KEY,
    bytes INTEGER NOT NULL,
    created_at REAL NOT NULL,
    text BLOB NOT NULL
)""",
)

INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS fork_log_ts ON fork_log (ts)",
    "CREATE INDEX IF NOT EXISTS fork_log_stage_ts ON fork_log (stage, ts)",
    "CREATE INDEX IF NOT EXISTS fork_log_label ON fork_log (label, stage)",
)

def prompt_sha256(messages: Sequence[dict]) -> bytes:
    """The hash of a rendered prompt: the messages, in order, as sent.

    Raw 32 bytes, not 64 hex characters: the hex form doubles the field on
    every row, and there is one row per fork (#1204).
    """
    blob = json.dumps(
        messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(blob).digest()


def window_blocks(channel) -> list[dict]:
    """The window a fork renders, as blocks; empty when there is none."""
    conv = getattr(channel, "conversation", None)
    return list(getattr(conv, "messages", None) or [])


def digest_of(block: dict | str) -> bytes:
    """A rendered block's 16-byte digest.

    The whole block, not just its text: two sends can share ``content`` and
    differ in ``role`` or ``tool_calls``, and a digest list that cannot tell
    them apart does not identify the prompt (#1204, found in review).
    """
    if isinstance(block, str):
        payload = block.encode()
    else:
        payload = json.dumps(
            block, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    return hashlib.blake2b(payload, digest_size=16).digest()


def question_sha256(question: str | None) -> bytes | None:
    """The hash of the lens question, so rows join by what asked them (#1128)."""
    if not question:
        return None
    return hashlib.sha256(question.strip().encode()).digest()


def _dumps(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class ForkLog:
    """The fork log: writes go through the persistence plugin's write route,
    reads use its read-only connection; this class opens no connection."""

    def __init__(
        self,
        persistence: Callable[[], "PersistencePlugin"],
        *,
        sample_every: int = 50,
    ) -> None:
        # Resolved lazily: constructors run in on_init, before persistence
        # has opened its store.
        self._persistence = persistence
        self._sample_every = max(1, sample_every)
        self._seen = 0
        #: Forks whose row could not be written. Non-zero means the corpus has
        #: a hole the queries cannot see, so the caller escalates it.
        self.write_failures = 0
        self._opened = False
        #: Held by every write from its chain check to its commit (#1211).
        self._write_lock = asyncio.Lock()

    async def open(self) -> None:
        """Create the tables and indexes once; idempotent."""
        if self._opened:
            return

        # Schema unit: tables and indexes together.
        def schema(cur: WriteCursor) -> None:
            for stmt in SCHEMA:
                cur.execute(stmt)
            for stmt in INDEXES:
                cur.execute(stmt)

        persistence = self._persistence()
        await persistence.write(
            schema, owner="fork_log", deadline_s=MAX_WRITE_DEADLINE_S
        )
        self._opened = True

    async def close(self) -> None:
        """Nothing to close: the connections belong to the persistence plugin."""
        self._opened = False

    async def _reader(self) -> aiosqlite.Connection:
        """The persistence plugin's read-only connection, after the schema exists."""
        await self.open()
        db = self._persistence().db
        if db is None:
            raise RuntimeError(
                "fork_log: the session database is not open; persistence"
                " must start before the fork log is read"
            )
        return db

    async def store_block(self, text: str) -> str:
        """Store rendered text once, by content hash; returns the hash."""
        sha = hashlib.sha256(text.encode()).hexdigest()
        await self.open()
        created, blob = time.time(), zlib.compress(text.encode(), 6)

        # One INSERT: the text is stored once per hash.
        def store(cur: WriteCursor) -> None:
            cur.execute(
                "INSERT OR IGNORE INTO fork_block (sha256, bytes, created_at, text)"
                " VALUES (?, ?, ?, ?)",
                (sha, len(text), created, blob),
            )

        async with self._write_lock:
            await self._persistence().write(store, owner="fork_log")
        return sha

    async def record(
        self,
        *,
        stage: str,
        channel_id: str,
        point: str | None = None,
        messages: Sequence[dict],
        instruction: str | None = None,
        question: str | None = None,
        findings: Iterable[dict] | None = None,
        verdict: str | None = None,
        trace_id: str | None = None,
        lens_id: str | None = None,
        profile: str | None = None,
        model: str | None = None,
        window: tuple[int, int] | None = None,
        cut: int | None = None,
        renderer_sha: str | None = None,
        latency_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cached_tokens: int | None = None,
        system_prompt: str | None = None,
        store_snapshot: bool = False,
        digests: Sequence[bytes] | None = None,
        chain_parent: int | None = None,
        chain_from: int = 0,
    ) -> int:
        """Write one fork row; returns its id.

        ``messages`` is the rendered prompt; only its hash is written unless
        ``store_snapshot`` asks for the text too. ``system_prompt`` is stored
        once per version, deduped by hash, because it is the one rendered
        input with no durable home.
        """
        await self.open()
        # Every Nth fork keeps its rendered prompt: the sampling rate is the
        # only thing that costs text, and nothing else reads it.
        self._seen += 1
        if self._seen % self._sample_every == 0:
            store_snapshot = True
        snapshot_sha = None
        system_sha = None
        if system_prompt:
            system_sha = await self.store_block(system_prompt)
        if store_snapshot:
            snapshot_sha = await self.store_block(
                json.dumps(list(messages), ensure_ascii=False)
            )
        # No digests means the send cannot be identified later: say so on the
        # row instead of letting an empty chain look like an empty prompt.
        reconstructable = 0 if digests is None else 1
        first, last = (None, None) if window is None else window
        return await self._insert_fork(
            (
                time.time(),
                stage,
                point,
                channel_id,
                trace_id,
                lens_id,
                profile,
                model,
                question_sha256(question),
                question,
                instruction,
                first,
                last,
                cut,
                prompt_sha256(messages),
                len(messages),
                renderer_sha,
                _dumps(list(findings) if findings is not None else None),
                verdict,
                None,
                latency_ms,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                snapshot_sha,
                system_sha,
                chain_parent,
                chain_from,
                reconstructable,
            ),
            messages=messages,
            digests=digests,
            chain_parent=chain_parent,
            chain_from=chain_from,
        )

    async def _insert_fork(
        self,
        row: tuple,
        *,
        messages: Sequence[dict],
        digests: Sequence[bytes] | None,
        chain_parent: int | None,
        chain_from: int,
    ) -> int:
        """Insert one fork row and its digests in one unit; returns its id."""
        async with self._write_lock:
            # The chain check reads parent digests on the reader, before the
            # unit: they are written once and never change.
            tail: Sequence[bytes] = ()
            if digests:
                tail = await self._check_digests(
                    messages, digests, chain_parent=chain_parent, chain_from=chain_from
                )

            # One unit: the row and its digests commit together or not at all.
            def insert(cur: WriteCursor) -> int:
                res = cur.execute(
                    """INSERT INTO fork_log (
                        ts, stage, point, channel_id, trace_id, lens_id, profile, model,
                        question_sha256, question_text, instruction,
                        window_first_rowid, window_last_rowid, window_cut,
                        prompt_sha256, block_count, renderer_sha, findings_json, verdict, label,
                        latency_ms, prompt_tokens, completion_tokens, cached_tokens,
                        snapshot_sha256, system_sha256, chain_parent, chain_from,
                        reconstructable
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    row,
                )
                assert res.lastrowid is not None
                fork_id = int(res.lastrowid)
                if tail:
                    cur.executemany(
                        "INSERT OR REPLACE INTO fork_digest (fork_id, ordinal, digest)"
                        " VALUES (?, ?, ?)",
                        [(fork_id, chain_from + i, d) for i, d in enumerate(tail)],
                    )
                return fork_id

            return await self._persistence().write(insert, owner="fork_log")

    async def _check_digests(
        self,
        messages: Sequence[dict],
        digests: Sequence[bytes],
        *,
        chain_parent: int | None,
        chain_from: int,
    ) -> Sequence[bytes]:
        """Check a digest list, returning the tail this row stores."""
        prefix: list[bytes] = []
        if chain_from:
            if chain_parent is None:
                raise ValueError("fork_log: chain_from without a chain_parent")
            parent = await self.resolve_chain(chain_parent)
            if parent is None or len(parent) != chain_from:
                raise ValueError("fork_log: chain_parent does not resolve")
            prefix = parent
        expected = [digest_of(block) for block in messages]
        # Two shapes are legal: the tail this row appends, or the whole list the
        # caller already has. Anything else is a length mistake, not a content
        # mistake, and the two deserve different messages.
        if len(digests) == len(expected):
            digests = digests[chain_from:]
        elif len(digests) != len(expected) - chain_from:
            raise ValueError(
                "fork_log: digests have the wrong length: pass the blocks this"
                f" row appends ({len(expected) - chain_from}) or the whole"
                f" prompt ({len(expected)}), got {len(digests)}"
            )
        if [*prefix, *digests] != expected:
            raise ValueError(
                "fork_log: digests do not describe the rendered blocks"
            )
        return digests

    async def resolve_chain(
        self, fork_id: int, _memo: dict[int, list[bytes]] | None = None
    ) -> list[bytes] | None:
        """The fork's full block list, walked back through its parents.

        None when the chain cannot be rebuilt: a missing parent, a row marked
        ``reconstructable = 0``, or a parent whose length does not match the
        offset this row claims. A partial list would describe a different
        prompt, so it is not returned.
        """
        db = await self._reader()
        memo = {} if _memo is None else _memo
        if fork_id in memo:
            return memo[fork_id]
        async with db.execute(
            "SELECT chain_parent, chain_from, reconstructable FROM fork_log"
            " WHERE id = ?",
            (fork_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None or not row[2]:
            return None
        async with db.execute(
            "SELECT ordinal, digest FROM fork_digest WHERE fork_id = ?"
            " ORDER BY ordinal",
            (fork_id,),
        ) as cur:
            own_rows = list(await cur.fetchall())
        own = [bytes(r[1]) for r in own_rows]
        # The stored ordinals must be contiguous from the offset the row claims:
        # checking only the first would rebuild a short chain out of a gap.
        if own_rows and [r[0] for r in own_rows] != list(
            range(row[1], row[1] + len(own_rows))
        ):
            return None
        base, parent = row[1], row[0]
        if base == 0:
            blocks = [] if parent is None else None
        elif parent is None:
            blocks = None
        else:
            inherit = await self.resolve_chain(parent, memo)
            blocks = None if inherit is None or len(inherit) != base else inherit
        if blocks is None:
            return None
        resolved = [*blocks, *own]
        async with db.execute(
            "SELECT block_count FROM fork_log WHERE id = ?", (fork_id,)
        ) as cur:
            claim = await cur.fetchone()
        if claim is not None and claim[0] != len(resolved):
            return None
        memo[fork_id] = resolved
        return resolved


class ForkRecorder:
    """A plugin's view of the fork log: per-channel chains.

    The chaining state is per recorder because a chain only extends within one
    conversation; the failure counter is here so a caller can escalate.
    """

    def __init__(
        self,
        persistence: Callable[[], "PersistencePlugin"],
        *,
        sample_every: int = 50,
    ) -> None:
        self.log = ForkLog(persistence, sample_every=sample_every)
        self._last: dict[str, tuple[int, list[bytes]]] = {}

    @property
    def write_failures(self) -> int:
        return self.log.write_failures

    async def close(self) -> None:
        await self.log.close()

    async def record(
        self,
        *,
        channel,
        stage: str,
        point: str | None,
        blocks: list[dict],
        lens_id: str | None = None,
        instruction: str,
        trace_id: str | None = None,
        result=None,
        question: str | None = None,
        findings: list[dict] | None = None,
    ) -> int | None:
        """Record one fork; returns the row id, or None when nothing was written.

        Never raises: a corpus hole must not change what the fork returned.
        """
        if not blocks:
            return None
        try:
            own = [digest_of(b) for b in blocks]
            parent_id, parent_blocks = self._last.get(channel.id, (0, []))
            shared = 0
            while (
                shared < len(parent_blocks)
                and shared < len(own)
                and parent_blocks[shared] == own[shared]
            ):
                shared += 1
            chained = bool(parent_blocks) and shared == len(parent_blocks)
            conv = getattr(channel, "conversation", None)
            usage = getattr(result, "usage", None)
            if usage is not None and not isinstance(usage, dict):
                logger.warning(
                    "fork_log: %s got a usage envelope that is not a mapping "
                    "(%s); storing NULL counts and keeping the row",
                    f"{stage}/{point}", type(usage).__name__,
                )
                usage = {}
            usage = usage or {}
            fork_id = await self.log.record(
                stage=stage,
                point=point,
                channel_id=channel.id,
                messages=blocks,
                digests=own,
                chain_parent=parent_id if chained else None,
                chain_from=shared if chained else 0,
                instruction=instruction,
                lens_id=lens_id,
                question=question,
                findings=findings,
                verdict=getattr(result, "text", None),
                trace_id=trace_id,
                # The counts live in the response's usage envelope, not on the
                # result (#1387).
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                # cached_tokens stays unset: providers spell it differently
                # (`prompt_tokens_details.cached_tokens`,
                # `cache_read_input_tokens`, `cached_tokens`), and `usage_log`
                # already reads the first of those. Which key this table may
                # read is unsettled for the fork log and is the owner's ruling,
                # not this branch's.
                # Cost of the fork rides in from ForkPlugin.fork's own measurement
                # (#1204).
                latency_ms=getattr(result, "latency_ms", None),
                system_prompt=getattr(conv, "system_prompt", None),
            )
            self._last[channel.id] = (fork_id, own)
            return fork_id
        except Exception:
            self.log.write_failures += 1
            logger.log(
                logging.ERROR if self.log.write_failures == 1 else logging.WARNING,
                "fork_log: could not record a %s fork for %s, %s write failure(s)"
                " so far (#1204)",
                stage, getattr(channel, "id", "?"), self.log.write_failures,
                exc_info=True,
            )
            return None
