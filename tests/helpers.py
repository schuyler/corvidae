"""Shared async helper functions for integration tests."""

import asyncio
import contextlib

import logging
import re
import time
from pathlib import Path

import pytest
import aiosqlite

from corvidae.agent import Agent
from corvidae.fork_plugin import ForkPlugin
from corvidae.hooks import hookimpl


def sent(pm, kind: type) -> list[tuple[object, object]]:
    """Return (channel, event) for every ``on_send`` of an event of ``kind``.

    Reads the AsyncMock that ``build_plugin_and_channel`` installs as
    ``pm.ahook.on_send``, in call order. ``kind`` is an outbound event class
    from corvidae.outbound, e.g. ``sent(pm, OutboundMessage)``.
    """
    return [
        (call.kwargs["channel"], call.kwargs["event"])
        for call in pm.ahook.on_send.await_args_list
        if isinstance(call.kwargs["event"], kind)
    ]


def sent_texts(pm, kind: type) -> list[str]:
    """Return the ``text`` of every sent event of ``kind``, in call order."""
    return [event.text for _channel, event in sent(pm, kind)]


def fresh_session_db_path() -> str:
    """A new ``sessions.db`` path in a private temp dir (removed at exit).

    For configs that need a ``daemon.session_db`` and have no ``tmp_path``;
    the route refuses ``:memory:``.
    """
    import atexit
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp(prefix="corvidae-test-")
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    return str(Path(tmp) / "sessions.db")


async def attach_store(db: aiosqlite.Connection, *, busy_timeout_ms: int | None = None):
    """Open a reader and writer on the file ``db`` is connected to.

    ``db`` must be a file-backed autocommit connection that already holds the
    schema. Returns ``(reader, writer)`` for ``persistence.db, persistence.writer``.
    Closing ``db`` afterwards also closes both, so existing teardown stays one call.
    ``busy_timeout_ms`` is the writer's wait (None: the daemon's default).
    """
    from corvidae.session_writer import open_session_store

    # The file under ``db`` (PRAGMA database_list: seq, name, file).
    async with db.execute("PRAGMA database_list") as cur:
        path = [row[2] for row in await cur.fetchall() if row[1] == "main"][0]
    reader, writer = await open_session_store(path, busy_timeout_ms=busy_timeout_ms)
    original_close = db.close

    async def close_all() -> None:
        # Close the reader and writer with the seeding connection.
        try:
            await reader.close()
        finally:
            try:
                await writer.close()
            finally:
                await original_close()

    db.close = close_all  # type: ignore[method-assign]
    return reader, writer


async def open_test_store(
    db_path: str | Path | None = None, *, busy_timeout_ms: int | None = None
):
    """A seeded session store for a hand-built persistence plugin.

    Returns ``(db, reader, writer)``: ``db`` is a read-write autocommit seeding
    connection on a file (a fresh temp dir when ``db_path`` is None or
    ``":memory:"``), ``reader`` and ``writer`` come from ``attach_store``;
    ``busy_timeout_ms`` is passed to the writer.
    """
    from corvidae.persistence import init_db

    # No path given: a private temp dir, removed at interpreter exit.
    if db_path is None or str(db_path) == ":memory:":
        db_path = fresh_session_db_path()
    db = await aiosqlite.connect(str(db_path), isolation_level=None)
    await init_db(db)
    reader, writer = await attach_store(db, busy_timeout_ms=busy_timeout_ms)
    return db, reader, writer


async def build_plugin_and_channel(
    agent_defaults=None,
    channel_config=None,
    *,
    mock_send: bool = True,
    mock_on_agent_response: bool = True,
    db_path: str = ":memory:",
    hookspecs: bool = True,
):
    """Assemble plugin graph with an in-memory (or ``db_path`` file) DB.

    Returns (plugin, channel, db). Callers are responsible for teardown:
    task_plugin.on_stop() and db.close().

    Args:
        agent_defaults: Override AGENT_DEFAULTS for channel registry.
        channel_config: Override default ChannelConfig.
        mock_send: If True, replace the outbound ``on_send`` hook with an
            AsyncMock; read what was sent with ``sent()``.
        mock_on_agent_response: If True, replace on_agent_response hook with AsyncMock.
        db_path: The session DB; a file path lets a second connection (e.g.
            a read-only probe) see what the turn persisted.
        hookspecs: If True, install the Agent's own hookspecs, as startup's
            install_plugin_hookspecs does, so the loop can fire its hooks with
            no implementer registered. Pass False when the test runs
            install_plugin_hookspecs itself, which refuses a second spec.
    """
    from unittest.mock import AsyncMock

    from corvidae.agent import Agent
    from corvidae.channel import ChannelConfig, ChannelRegistry
    from corvidae.persistence import PersistencePlugin, init_db
    from corvidae.hooks import create_plugin_manager
    from corvidae.task import TaskPlugin
    from corvidae.thinking import ThinkingPlugin

    _AGENT_DEFAULTS = {
        "system_prompt": "You are a test assistant.",
        "max_context_tokens": 8000,
    }

    if agent_defaults is None:
        agent_defaults = _AGENT_DEFAULTS

    db, reader, writer = await open_test_store(db_path)

    pm = create_plugin_manager()
    registry = ChannelRegistry()
    registry.agent_defaults = agent_defaults
    pm.register(registry, name="registry")

    if mock_send:
        pm.ahook.on_send = AsyncMock()
    if mock_on_agent_response:
        pm.ahook.on_agent_response = AsyncMock()

    task_plugin = TaskPlugin()
    pm.register(task_plugin, name="task")
    await task_plugin.on_init(pm=pm, config={})
    await task_plugin.on_start(config={})

    persistence = PersistencePlugin(pm)
    persistence.db, persistence.writer = reader, writer
    persistence._registry = registry
    pm.register(persistence, name="persistence")

    thinking_plugin = ThinkingPlugin()
    pm.register(thinking_plugin, name="thinking")
    await thinking_plugin.on_init(pm=pm, config={})

    await add_kernel_spill(pm)

    plugin = Agent()
    pm.register(plugin, name="agent")
    if hookspecs:
        pm.add_hookspecs(Agent.hookspecs)
    plugin.pm = pm
    plugin._registry = registry
    plugin._persistence = persistence
    plugin._fence_key = b"k" * 32

    channel = registry.get_or_create(
        "test",
        "scope1",
        config=channel_config or ChannelConfig(),
    )

    return plugin, channel, db


async def drain(plugin, channel):
    """Drain the channel's SerialQueue."""
    if channel.id in plugin.queues:
        await plugin.queues[channel.id].drain()


async def drain_task_queue(plugin):
    """Wait until every tool call the agent dispatched so far has its result on
    its channel's queue, then for the task queue's ``join()``, which
    ``TaskQueue._run_one_worker`` completes when a background task is done."""
    if plugin._calls:
        await asyncio.wait(list(plugin._calls))
    task_plugin = plugin.pm.get_plugin("task")
    if task_plugin and task_plugin.task_queue:
        await task_plugin.task_queue.queue.join()


class FakeForkAgent(ForkPlugin):
    """Stands in for the fork plugin in fork and view tests (GitHub issues
    #51, #380, #388).

    Forks are enabled for ``stages``; each fork is recorded with its
    attribution and answers ``text``, or raises ``error``. ``fail_marker``
    limits the error to instructions containing it.

    ``view_inputs`` returns ``ViewInputs("IDENTITY\n\nREGISTER", max_tokens,
    "system", b"k" * 32)``. ``max_tokens`` is settable per test.
    ``view_calls`` records the channel ids view_inputs was asked about.

    A test registers it under ``"fork"`` (``add_kernel_fork``) before it
    starts the caller. Its ``on_init``, ``on_start`` and ``on_config_watcher_reloaded``
    are plain methods, not hookimpls, so a manager's broadcasts skip it.
    """

    #: The system prompt every fake view starts with.
    SYSTEM_PROMPT = "IDENTITY\n\nREGISTER"

    # The fake resolves nothing, so a manager that holds it needs none of the
    # plugins the real one depends on.
    depends_on = frozenset()

    def __init__(self, stages, text="", error=None, fail_marker=None, model=None,
                 max_tokens=100_000, latency_ms=None):
        super().__init__()
        self.stages = set(stages)
        self.model = model
        # Wall-clock cost of the fork, #1204. The real fork always measures
        # one; left None here so a fake that never heard of the field keeps
        # producing the NULL row the recorder tolerates.
        self.latency_ms = latency_ms
        self.text = text
        self.error = error
        self.fail_marker = fail_marker
        self.calls = []
        self.max_tokens = max_tokens
        self.view_calls: list[str] = []
        # Settable per test (a long prompt makes the system prompt alone
        # exceed a small budget).
        self.system_prompt = self.SYSTEM_PROMPT

    async def on_init(self, pm, config):
        self.pm = pm

    async def on_start(self, config):
        pass

    async def on_config_watcher_reloaded(self, config):
        pass

    def fork_enabled(self, stage):
        return stage in self.stages

    async def view_inputs(self, channel_id):
        """The channel's ViewInputs: a fixed prompt, this fake's budget and
        the system mid role."""
        from corvidae.fork import ViewInputs

        self.view_calls.append(channel_id)
        return ViewInputs(self.system_prompt, self.max_tokens, "system", b"k" * 32)

    async def fork(self, channel, instruction, *, stage, cut=None, extra_body=None,
                   snapshot=None, continuation=(), offer_tools=False):
        import json

        from corvidae.attribution import get_attribution
        from corvidae.fork import ForkResult

        self.calls.append({
            "instruction": instruction, "stage": stage, "cut": cut, "extra_body": extra_body,
            "attribution": dict(get_attribution()), "snapshot": snapshot,
            "continuation": list(continuation), "offer_tools": offer_tools,
        })
        if self.error is not None and (self.fail_marker is None or self.fail_marker in instruction):
            raise self.error
        # A combined critique fork (#1190 PR 2) names each lens in a
        # "## Lens: <name>" section and expects one key per lens in the reply.
        # A test that scripts the flat per-lens shape ({"objections": [...]})
        # has the model give that answer for every lens in the instruction;
        # text that is not that shape, or an instruction with no lens section
        # (every other fork), is returned untouched.
        text = self.text
        names = re.findall(r"^## Lens: (\w+)$", instruction, re.MULTILINE)
        if names:
            try:
                flat = json.loads(text)
            except ValueError:
                flat = None
            if isinstance(flat, dict) and set(flat) == {"objections"}:
                text = json.dumps({name: flat for name in names})
        # ``model`` (issue #299) is the model the fork was sent with; passed
        # only when set so tests that ignore it run on any ForkResult.
        extra = {"model": self.model} if self.model is not None else {}
        if self.latency_ms is not None:
            extra["latency_ms"] = self.latency_ms
        return ForkResult(
            text=text, message={"role": "assistant", "content": text}, **extra
        )


class RecordingClient:
    """An LLMClient stand-in for view calls: records every chat request with
    its attribution, answers ``text`` (or raises ``error``)."""

    def __init__(self, text="", error=None, model="stub-model"):
        self.text = text
        self.error = error
        self.model = model
        self.chat_calls: list[dict] = []

    def request_model(self, extra_body=None):
        """The model a call is sent with, as LLMClient.request_model does."""
        return (extra_body or {}).get("model", self.model)

    async def chat(self, messages, tools=None, extra_body=None):
        from corvidae.attribution import get_attribution

        self.chat_calls.append({
            "messages": messages, "tools": tools, "extra_body": extra_body,
            "attribution": dict(get_attribution()),
        })
        if self.error is not None:
            raise self.error
        return {"choices": [{"message": {"role": "assistant", "content": self.text}}]}

    async def embed(self, texts, kind=None):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


#: Stages the kernel plugins register (compaction, subagent), for fixtures that
#: build an LLMPlugin without on_start and so never run register_llm_stages.
KERNEL_LLM_STAGES = {"compaction": "chat", "subagent": "chat"}


#: A minimal llm: section: one chat profile, no embedding profile.
STUB_LLM_SECTION = {
    "providers": {"main": {"base_url": "http://stub.test/v1"}},
    "profiles": {"main": {"model": "stub"}},
}


def with_chat_llm(config: dict | None = None) -> dict:
    """``config`` with an llm: section added when it has none, so a plugin
    that parses llm: in on_init gets the default chat profile every real
    config has."""
    config = dict(config or {})
    config.setdefault("llm", STUB_LLM_SECTION)
    return config


def stub_llm_config(plugin, llm_section: dict | None = None) -> None:
    """Give an LLMPlugin that never ran on_start its parsed llm: section, so
    get_client resolves the clients a test assigns to ``plugin._clients``."""
    from corvidae.llm_plugin import parse_llm_config

    plugin._config = parse_llm_config(llm_section or STUB_LLM_SECTION)


def collect_llm_stages(plugin, name):
    """The stages ``plugin`` registers through the register_llm_stages hook,
    collected on a real plugin manager as LLMPlugin.on_start does."""
    from corvidae.hooks import create_plugin_manager

    pm = create_plugin_manager()
    pm.register(plugin, name=name)
    stages: dict[str, str] = {}
    pm.hook.register_llm_stages(stages=stages)
    return stages


def recording_llm_plugin(main, background=None):
    """A real LLMPlugin whose ``get_client`` records the stage it is asked for
    (``plugin.stages_requested``) and serves ``main`` and, when given, a
    ``background`` client that no stage resolves to. The core stages are
    registered, as register_llm_stages would on start."""
    from corvidae.llm_plugin import LLMPlugin

    class _RecordingLLMPlugin(LLMPlugin):
        """LLMPlugin that logs each requested stage."""

        def __init__(self) -> None:
            super().__init__()
            self.stages_requested: list[str | None] = []

        def get_client(self, stage: str | None = None):
            self.stages_requested.append(stage)
            return super().get_client(stage)

    plugin = _RecordingLLMPlugin()
    plugin._stages = dict(KERNEL_LLM_STAGES)
    plugin._clients["main"] = main
    llm_section = {
        "providers": dict(STUB_LLM_SECTION["providers"]),
        "profiles": dict(STUB_LLM_SECTION["profiles"]),
    }
    if background is not None:
        plugin._clients["background"] = background
        llm_section["providers"]["background"] = {"base_url": "http://background.test/v1"}
        llm_section["profiles"]["background"] = {"provider": "background", "model": "bg"}
    stub_llm_config(plugin, llm_section)
    return plugin


class LLMResponseRecorder:
    """Plugin recording the profile and attribution of every on_llm_response."""

    def __init__(self) -> None:
        self.responses: list[dict] = []

    @hookimpl
    async def on_llm_response(self, profile, model, attribution):
        self.responses.append({"profile": profile, "model": model, "attribution": attribution})


async def start_llm_plugin(monkeypatch, llm_config: dict, stages: dict, pm=None):
    """A real LLMPlugin, started from ``llm_config``, on ``pm`` (or a fresh one).

    ``stages`` is what an owner plugin registers through register_llm_stages.
    Every client is real, but ``aiohttp.ClientSession`` is replaced for the
    test by a fake that answers each POST with a canned text completion and
    records ``{"url", "json"}`` in the returned ``posts`` list, so a test sees
    which endpoint and body each call reached.

    Returns (plugin, posts). The caller stops the plugin.
    """
    import aiohttp

    from corvidae.hooks import create_plugin_manager
    from corvidae.llm_plugin import LLMPlugin
    from llm_response_fixtures import _make_text_response

    posts: list[dict] = []

    class _Response:
        status = 200
        headers: dict = {}

        def raise_for_status(self):
            pass

        async def json(self):
            return _make_text_response("ok")

        async def text(self):
            return ""

    class _Post:
        async def __aenter__(self):
            return _Response()

        async def __aexit__(self, *exc):
            return False

    class _Session:
        def __init__(self, headers=None):
            self.headers = headers or {}

        def post(self, url, json=None, timeout=None):
            posts.append({"url": url, "json": json})
            return _Post()

        async def close(self):
            pass

    monkeypatch.setattr(aiohttp, "ClientSession", _Session)

    table = dict(stages)

    class _StageOwner:
        @hookimpl
        def register_llm_stages(self, stages):
            stages.update(table)

    if pm is None:
        pm = create_plugin_manager()
    pm.register(_StageOwner(), name="stage_owner")
    plugin = LLMPlugin()
    pm.register(plugin, name="llm")
    config = {"llm": llm_config}
    await plugin.on_init(pm, config)
    await plugin.on_start(config)
    return plugin, posts


def window_of(channel_id, rowids, summary=False, contents=None):
    """A ContextWindow of alternating user/assistant MESSAGE rows tagged with
    ``rowids`` (contents default to "m<rowid>"), optionally after a summary."""
    from corvidae.context import ContextWindow, MessageType

    conv = ContextWindow(channel_id)
    conv.system_prompt = "You are Lex."
    if summary:
        conv.messages.append({"role": "assistant", "content": "[Summary of earlier conversation]\nold",
                              "_message_type": MessageType.SUMMARY})
    for i, rid in enumerate(rowids):
        conv.messages.append({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": contents[i] if contents else f"m{rid}",
            "_db_id": rid, "_message_type": MessageType.MESSAGE,
        })
    return conv


@contextlib.asynccontextmanager
async def acp_agent_env(agent_defaults: dict):
    """An AcpPlugin and CorvidaeAcpAgent over an in-memory sessions DB, with
    a mocked client connection (``conn.session_update`` is an AsyncMock).

    Yields a SimpleNamespace with pm, registry, db, plugin, agent and conn;
    closes the DB on exit. Callers still call ``agent.initialize``.
    """
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from corvidae.channel import ChannelRegistry
    from corvidae_acp.plugin import AcpPlugin, CorvidaeAcpAgent
    from corvidae.hooks import create_plugin_manager
    from corvidae.persistence import PersistencePlugin, init_db

    pm = create_plugin_manager()
    registry = ChannelRegistry(agent_defaults)
    pm.register(registry, name="registry")
    persistence = PersistencePlugin(pm)
    db, reader, writer = await open_test_store()
    persistence.db, persistence.writer = reader, writer
    pm.register(persistence, name="persistence")
    plugin = AcpPlugin()
    pm.register(plugin, name="acp")
    await plugin.on_init(pm=pm, config={"_acp_mode": True})
    agent = CorvidaeAcpAgent(
        agent_info={"name": "corvidae", "title": "Corvidae", "version": "0.0.1"},
        plugin=plugin,
    )
    conn = MagicMock()
    conn.session_update = AsyncMock()
    plugin._conn = conn
    agent.on_connect(conn)
    try:
        yield SimpleNamespace(pm=pm, registry=registry, db=db, plugin=plugin, agent=agent, conn=conn)
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Corrupt message_log rows (#226 set, shared by every reader's tests, #232)
# ---------------------------------------------------------------------------

# (id, SQL expression for the message value, bound params). The expression
# lets a test store bytes no Python str can carry (invalid UTF-8 as TEXT).
CORRUPT_MESSAGES = [
    pytest.param("?", ("{not valid json",), id="invalid-json"),
    pytest.param("CAST(X'FF7B' AS TEXT)", (), id="invalid-utf8-text"),
    pytest.param("X'FF7B'", (), id="invalid-utf8-blob"),
    pytest.param("?", ("null",), id="json-null"),
    pytest.param("?", ("[1]",), id="json-array"),
    pytest.param("?", ("1" * 5000,), id="int-digit-limit"),
]


async def insert_raw_message(
    db, channel_id: str, value_sql: str, params: tuple = (),
    message_type: str = "message", ts: float | None = None,
    drop_fts_trigger: bool = False,
) -> int:
    """Insert a message_log row whose message is the SQL expression value_sql.

    The memory plugin's message_log_ai trigger runs json_extract on the new
    message, which rejects invalid JSON at INSERT time. A corrupt row can only
    reach such a database from outside (hand edits, an older version), so
    drop_fts_trigger=True removes that trigger first to simulate it.
    """
    if drop_fts_trigger:
        await db.execute("DROP TRIGGER IF EXISTS message_log_ai")
    cursor = await db.execute(
        "INSERT INTO message_log (channel_id, message, timestamp, message_type) "
        f"VALUES (?, {value_sql}, ?, ?)",
        (channel_id, *params, ts if ts is not None else time.time(), message_type),
    )
    await db.commit()
    return cursor.lastrowid


def skip_warnings(caplog, row_id: int, channel_id: str) -> list[str]:
    """WARNING texts that name both this row id and this channel."""
    return [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.WARNING
        and re.search(rf"\b{row_id}\b", r.getMessage())
        and channel_id in r.getMessage()
    ]


async def add_kernel_spill(pm):
    """Register the notification spill, unless one is already registered, and
    the tool collection it depends on, unless one is registered as "tools".

    A test that registers its own "tools" afterwards unregisters this one.
    """
    from corvidae.spill import NotificationSpill
    from corvidae.tool_collection import ToolCollectionPlugin

    if pm.get_plugin("tools") is None:
        tools = ToolCollectionPlugin()
        pm.register(tools, name="tools")
        await tools.on_init(pm, {})
    if pm.get_plugin("spill") is None:
        spill = NotificationSpill()
        pm.register(spill, name="spill")
        await spill.on_init(pm=pm, config={})


async def add_kernel_held(pm, *, hookspecs: bool = True):
    """Register the held store (and the spill it cuts through) and return it (#1176).

    ``held`` runs a turn's work from ``before_agent_turn``, so a manager on
    which it does needs a registry and a kernel clock, which may be added
    before or after, and ``HeldSpec`` installed once. Pass ``hookspecs=False``
    when the test goes on to call ``install_plugin_hookspecs``, which refuses a
    second spec. Anything already registered under those names is kept.
    """
    from corvidae.held import HeldContext, HeldSpec

    await add_kernel_spill(pm)
    held = pm.get_plugin("held")
    if held is None:
        held = HeldContext()
        pm.register(held, name="held")
        await held.on_init(pm=pm, config={})
        if hookspecs:
            pm.add_hookspecs(HeldSpec)
    return held


def add_kernel_registry(pm, registry=None):
    """Register a ChannelRegistry as "registry" and return it (#1180).

    A plugin resolves the kernel registry with ``get_dependency``, which
    raises when none is registered, so a test that builds its plugin manager
    by hand registers one here. When ``pm`` already has a "registry", that one
    is returned and nothing new is registered.
    """
    from corvidae.channel import ChannelRegistry

    existing = pm.get_plugin("registry")
    if existing is not None:
        return existing
    registry = registry if registry is not None else ChannelRegistry({})
    pm.register(registry, name="registry")
    return registry


class StubAgent(Agent):
    """An Agent a hand-built manager can hold for a plugin that reads the mid
    role or the waiting messages from it.

    ``waiting`` is what ``waiting_messages`` reports. The Agent's hookimpls are
    plain methods here, so a broadcast on the manager skips the stub.
    """

    def __init__(self, mid_role="system", waiting=None):
        super().__init__()
        self._mid_conversation_system_role = mid_role
        self.waiting = waiting or {}

    def waiting_messages(self):
        return self.waiting

    async def on_init(self, pm, config):
        self.pm = pm

    async def on_message(self, channel, sender, text, trace_id):
        pass

    async def on_notify(self, *args, **kwargs):
        pass

    async def on_compaction(self, channel, summary_msg, retain_count, compacted_ids):
        pass

    async def on_config_watcher_reloaded(self, config):
        pass


def add_kernel_fork(pm, fork=None):
    """Register ``fork`` as "fork" and return it; with none given, return the
    "fork" ``pm`` holds, registering a fork plugin with every stage off when it
    holds none.

    A plugin that forks resolves the fork plugin in ``on_start`` with
    ``get_dependency``, which raises when none is registered, so a test that
    builds its plugin manager by hand registers one before it starts the
    plugin.
    """
    if fork is None:
        existing = pm.get_plugin("fork")
        if existing is not None:
            return existing
        fork = FakeForkAgent(set())
    pm.register(fork, name="fork")
    return fork


def add_kernel_agent(pm, agent=None):
    """Register ``agent`` as "agent" and return it; with none given, return the
    "agent" ``pm`` holds, registering a ``StubAgent`` when it holds none.

    Compaction and critique read the mid role and the waiting messages from
    the Agent they resolve in ``on_start``.
    """
    if agent is None:
        existing = pm.get_plugin("agent")
        if existing is not None:
            return existing
        agent = StubAgent()
    pm.register(agent, name="agent")
    return agent


async def add_kernel_tools(pm):
    """Return the "tools" ``pm`` holds, registering an initialised tool
    collection when it holds none. Critique resolves it in ``on_start`` for
    its tool calls' timeouts."""
    from corvidae.tool_collection import ToolCollectionPlugin

    existing = pm.get_plugin("tools")
    if existing is not None:
        return existing
    tools = ToolCollectionPlugin()
    pm.register(tools, name="tools")
    await tools.on_init(pm, {})
    return tools


def use_fork(plugin, fork):
    """Make ``fork`` the fork plugin ``plugin``'s manager holds and ``plugin``
    uses, in place of the one registered when ``plugin`` started (a caller
    holds the fork it resolved in ``on_start``)."""
    pm = plugin.pm
    if pm.get_plugin("fork") is not None:
        pm.unregister(name="fork")
    pm.register(fork, name="fork")
    plugin._fork = fork
    return fork


async def start_with_fork(plugin, fork=None, agent=None, config=None):
    """Start ``plugin`` (compaction or critique) with ``config`` after
    registering what it resolves in ``on_start``: ``fork`` (default every stage
    off), ``agent`` (default a ``StubAgent``) and ``tools``, unless the manager
    holds them. Returns the fork plugin."""
    pm = plugin.pm
    fork = add_kernel_fork(pm, fork)
    add_kernel_agent(pm, agent)
    await add_kernel_tools(pm)
    await plugin.on_start(config if config is not None else {})
    return fork


async def started_compaction(pm=None, fork=None, agent=None):
    """A started CompactionPlugin on ``pm`` (a new manager by default), with
    the fork plugin and Agent it resolves registered as ``start_with_fork``
    does."""
    from corvidae.compaction import CompactionPlugin
    from corvidae.hooks import create_plugin_manager

    plugin = CompactionPlugin(pm=pm if pm is not None else create_plugin_manager())
    await start_with_fork(plugin, fork, agent)
    return plugin


async def start_fork_plugin(agent):
    """The real fork plugin on ``agent``'s manager, initialised and started.

    The manager holds the plugin's dependencies (the agent, an LLM plugin,
    the registry). Returns the plugin the manager already holds when there is
    one.
    """
    pm = agent.pm
    if pm.get_plugin("fork") is not None:
        return pm.get_plugin("fork")
    fork = ForkPlugin()
    pm.register(fork, name="fork")
    await fork.on_init(pm, {"agent": {"forks": {"enabled": True}}})
    await fork.on_start({})
    return fork


async def memory_turn(memory, channel, trace_id=None, annotations=None):
    """One turn's passive memory retrieval, end to end (#1176).

    Memory contributes through ``before_held_compose``; the held store
    admits what it contributed, through whatever policy is registered, and
    announces the outcome on ``on_held_admitted``. This runs those two steps as
    ``held`` does on a turn that can append: gather memory's answer,
    then ``admit_for_turn`` with it. The test's plugin manager must register
    the held store (``add_kernel_held``) and a registry and clock.
    """
    contribution = await memory.before_held_compose(
        channel=channel, trace_id=trace_id, annotations=annotations or {}
    )
    await memory.pm.get_plugin("held").admit_for_turn(
        channel, channel.conversation, trace_id=trace_id, origin=None,
        contributions=[contribution] if contribution is not None else [],
    )
