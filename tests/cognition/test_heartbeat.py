"""HeartbeatPlugin: a turn the agent starts on system idle (#134).

One test per acceptance criterion in #134's approved requirements (H1, H2's
review input, H3, H5). Every test drives a FakeClock and fires on_idle every
TICK seconds, as the loop does while no channel has work; nothing sleeps
real time. The live act-if-warranted probe (H2's AC) needs a real
llama-server and runs in the harness at acceptance, not here.
"""

from __future__ import annotations

import asyncio
import logging
from importlib.metadata import entry_points
from types import SimpleNamespace

from unittest.mock import NonCallableMagicMock

import aiosqlite
import pytest
from _optional_extras import optional_extra
from helpers import attach_store, fresh_session_db_path, with_chat_llm, add_kernel_fork

from corvidae.agent import Agent
from corvidae.channel import Channel, ChannelRegistry
from corvidae.context import MessageType
from corvidae.hooks import (
    create_plugin_manager,
    hookimpl,
    install_plugin_hookspecs,
    validate_dependencies,
)
from corvidae.llm_plugin import LLMPlugin
from corvidae.persistence import PersistencePlugin, init_db
from corvidae.task import Task, TaskPlugin

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.heartbeat import (
        DEFAULT_HEARTBEAT_PROMPT,
        HEARTBEAT_CHANNEL,
        HeartbeatPlugin,
    )
# The memory section and its header live with the memory plugin (#1079);
# reached as attributes so a missing symbol fails the test that needs it.
with optional_extra("corvidae_cognition"):
    from corvidae_cognition import memory as memory_mod
    from corvidae_cognition.memory import MemoryPlugin
from fake_clock import install_kernel_clock

AFTER = 600
# The loop's default idle interval.
TICK = 30
# Long enough that no plausible default period hides inside it.
THIRTY_DAYS = 30 * 86400


class NotifyRecorder:
    """Records on_notify calls."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    @hookimpl
    async def on_notify(self, channel, source, text, tool_call_id, annotations):
        self.calls.append({
            "channel": channel, "source": source, "text": text,
            "tool_call_id": tool_call_id, "annotations": annotations,
        })


class Env:
    """A started heartbeat with its clock, memory, agent and notify recorder."""

    def __init__(
        self, pm, clock, agent, recorder, memory, heartbeat, db, persistence, task=None
    ) -> None:
        self.pm = pm
        self.task = task
        self.clock = clock
        self.agent = agent
        self.recorder = recorder
        self.memory = memory
        self.heartbeat = heartbeat
        self.db = db
        self.persistence = persistence

    @property
    def beats(self) -> list[dict]:
        """Every heartbeat notification so far."""
        return self.recorder.calls

    async def run(self, seconds: int) -> None:
        """Let ``seconds`` pass with no work anywhere: on_idle every TICK."""
        for _ in range(seconds // TICK):
            await self.clock.advance(TICK)
            await self.heartbeat.on_idle()

    async def log_message(self, age: float, message_type=MessageType.MESSAGE) -> None:
        """Log one message on another channel, ``age`` seconds old."""
        rowid = await self.persistence.persist_message(
            channel=Channel(transport="irc", scope="#busy"),
            message={"role": "user", "content": "hi"},
            message_type=message_type,
        )
        await self.db.execute(
            "UPDATE message_log SET timestamp = ? WHERE id = ?",
            (self.clock.now() - age, rowid),
        )
        await self.db.commit()

    async def seed_memory(self, channel_id, summary, created_at) -> None:
        """Insert one memory record."""
        await self.db.execute(
            "INSERT INTO memory (channel_id, created_at, summary, importance, "
            "msg_id_start, msg_id_end, indexed) VALUES (?, ?, ?, 0.5, 1, 2, 1)",
            (channel_id, created_at, summary),
        )
        await self.db.commit()


@pytest.fixture
async def make_env():
    """Factory: build and start a heartbeat env from a config dict."""
    cleanups = []

    async def make(config: dict, *, with_memory: bool = True, with_task: bool = False) -> Env:
        # Memory parses llm: in on_init, so the config needs a chat profile.
        config = with_chat_llm(config)
        # Session DB and persistence, which memory reads through.
        db = await aiosqlite.connect(fresh_session_db_path(), isolation_level=None)
        cleanups.append(db.close)
        await init_db(db)
        pm = create_plugin_manager()
        persistence = PersistencePlugin()
        persistence.db, persistence.writer = await attach_store(db)
        pm.register(persistence, name="persistence")
        pm.register(ChannelRegistry(), name="registry")

        clock = install_kernel_clock(pm)
        cleanups.append(clock.close)
        # Not callable: apluggy's register() would call it.
        agent = NonCallableMagicMock(spec=Agent)
        agent.waiting_work.return_value = {}
        pm.register(agent, name="agent")
        recorder = NotifyRecorder()
        pm.register(recorder, name="notify_recorder")

        # Memory: schema only, on the kernel clock; its own idle watches
        # are not under test.
        memory = None
        if with_memory:
            # Memory declares llm; the heartbeat path never calls it.
            pm.register(LLMPlugin(), name="llm")
            # Memory reports on the trace protocol plugin's hook; Runtime's
            # install_plugin_hookspecs below installs its specs.
            from corvidae_cognition.trace import TracePlugin
            pm.register(TracePlugin(pm), name="trace")
            add_kernel_fork(pm)
            memory = MemoryPlugin()
            pm.register(memory, name="memory")
            await memory.on_init(pm=pm, config=config)
            memory._clock = clock
            await memory._ensure_schema()

        task = None
        if with_task:
            task = TaskPlugin()
            pm.register(task, name="task")
            await task.on_init(pm=pm, config={})
            await task.on_start(config={})
            cleanups.append(task.on_stop)

        heartbeat = HeartbeatPlugin()
        pm.register(heartbeat, name="heartbeat")
        # Runtime installs each plugin's hookspecs; without it a beat with no
        # contributor has no hook to call (#1079).
        install_plugin_hookspecs(pm)
        # Runtime validates declared dependencies before on_init.
        validate_dependencies(pm)
        await heartbeat.on_init(pm=pm, config=config)
        await heartbeat.on_start(config=config)
        return Env(pm, clock, agent, recorder, memory, heartbeat, db, persistence, task)

    yield make
    for cleanup in reversed(cleanups):
        result = cleanup()
        if hasattr(result, "__await__"):
            await result


AWAKE = {"heartbeat": {"after": AFTER}}


# ---------------------------------------------------------------------------
# H1: its own plugin, registered and disableable
# ---------------------------------------------------------------------------


def test_heartbeat_is_a_corvidae_entry_point():
    """H1: registered as an entry point, so plugins.disabled can name it."""
    eps = {ep.name: ep.value for ep in entry_points(group="corvidae")}
    assert eps.get("heartbeat") == "corvidae_cognition.heartbeat:HeartbeatPlugin"


async def test_asleep_heartbeat_needs_no_memory_plugin(make_env):
    """H1/H3: with no heartbeat.after, the plugin starts and stops without
    memory loaded, so an existing config that disables memory still starts."""
    env = await make_env({}, with_memory=False)
    await env.clock.advance(THIRTY_DAYS)
    await env.heartbeat.on_idle()
    assert env.beats == []


async def test_awake_heartbeat_without_memory_starts_and_beats_prompt_only(make_env):
    """#1079 AC3: heartbeat.after with the memory plugin not loaded starts
    without error, and the beat is the prompt alone (no other plugin adds a
    section here)."""
    env = await make_env(AWAKE, with_memory=False)
    await env.run(AFTER)
    assert [b["text"] for b in env.beats] == [DEFAULT_HEARTBEAT_PROMPT]


async def test_awake_heartbeat_without_persistence_logs_error_and_never_beats(caplog):
    """With no persistence plugin there is no log to measure quiet from: the
    heartbeat starts, logs one ERROR naming persistence and the remedy, and
    never beats."""
    pm = create_plugin_manager()
    pm.register(ChannelRegistry(), name="registry")
    clock = install_kernel_clock(pm)
    agent = NonCallableMagicMock(spec=Agent)
    agent.waiting_work.return_value = {}
    pm.register(agent, name="agent")
    recorder = NotifyRecorder()
    pm.register(recorder, name="notify_recorder")
    heartbeat = HeartbeatPlugin()
    pm.register(heartbeat, name="heartbeat")
    install_plugin_hookspecs(pm)
    try:
        with caplog.at_level(logging.ERROR, logger="corvidae.heartbeat"):
            await heartbeat.on_init(pm=pm, config=AWAKE)
            await heartbeat.on_start(config=AWAKE)
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert "persistence" in errors[0] and "heartbeat.after" in errors[0]
        await clock.advance(THIRTY_DAYS)
        await heartbeat.on_idle()
        assert recorder.calls == []
    finally:
        await clock.close()


# ---------------------------------------------------------------------------
# H1: after the configured quiet, never while busy, at a bounded rate
# ---------------------------------------------------------------------------


async def test_beats_after_configured_quiet_on_internal_channel(make_env):
    """H1 + H5: nothing before `after` seconds of system quiet; then one beat,
    on internal:heartbeat, with the heartbeat origin."""
    env = await make_env(AWAKE)
    await env.run(AFTER - TICK)
    assert env.beats == []
    await env.run(TICK)
    assert len(env.beats) == 1
    beat = env.beats[0]
    assert beat["channel"].id == HEARTBEAT_CHANNEL == "internal:heartbeat"
    assert beat["source"] == "heartbeat"
    assert beat["annotations"] == {"origin": "heartbeat"}
    assert beat["tool_call_id"] is None


async def test_no_beat_until_after_seconds_since_the_last_logged_message(make_env):
    """H1: traffic restarts the count: the beat waits ``after`` seconds from
    the newest logged message, not from start."""
    env = await make_env(AWAKE)
    await env.run(AFTER - TICK)
    await env.log_message(age=0)
    await env.run(AFTER - TICK)
    assert env.beats == []
    await env.run(TICK)
    assert len(env.beats) == 1


async def test_backdated_summary_row_does_not_end_the_quiet_early(make_env):
    """A compaction summary is written backdated; the newest such row must
    not make the log look quiet since its old timestamp."""
    env = await make_env(AWAKE)
    await env.clock.advance(AFTER * 2)
    await env.log_message(age=0)
    await env.log_message(age=AFTER * 10, message_type=MessageType.SUMMARY)
    await env.heartbeat.on_idle()
    assert env.beats == []


async def test_no_beat_when_a_channel_goes_busy_during_the_memory_read(make_env):
    """H1: traffic that arrives while the beat reads memory cancels the beat."""
    env = await make_env(AWAKE)
    real_recent = env.memory.recent

    async def recent_then_traffic(limit):
        # A message lands on another channel while memory is being read.
        env.agent.waiting_work.return_value = {"irc:#busy": 1}
        return await real_recent(limit)

    env.memory.recent = recent_then_traffic
    await env.run(AFTER)
    assert env.beats == []
    # The skipped beat is retried at the next firing once the work is done.
    env.memory.recent = real_recent
    env.agent.waiting_work.return_value = {}
    await env.run(TICK)
    assert len(env.beats) == 1


async def test_no_beat_while_a_background_task_is_running(make_env):
    """A background task on the task queue is work: no beat while it runs,
    and the beat comes once it has finished, though the loop reports none."""
    env = await make_env(AWAKE, with_task=True)
    parked = asyncio.Event()
    release = asyncio.Event()

    async def background():
        parked.set()
        await release.wait()
        return "done"

    queue = env.task.task_queue
    await queue.enqueue(Task(
        work=background, channel=Channel(transport="irc", scope="#busy"),
        description="bg", deliver=False,
    ))
    try:
        await asyncio.wait_for(parked.wait(), 5)
        await env.run(AFTER)
        assert env.beats == []
    finally:
        release.set()
    await asyncio.wait_for(queue.queue.join(), 5)
    await env.run(TICK)
    assert len(env.beats) == 1


async def test_repeats_once_per_period_while_quiet(make_env):
    """H1: through sustained quiet, one beat per `after` seconds, no more."""
    env = await make_env(AWAKE)
    await env.run(AFTER * 5)
    assert len(env.beats) == 5


async def test_memory_read_failure_skips_the_section_not_the_beat(make_env, caplog):
    """H1, #1084, #1079: a failed memory read is logged at WARNING, naming the
    hook and the memory plugin with the traceback, and the beat still goes
    out as the prompt alone; the next beat reads memory again."""
    env = await make_env(AWAKE)
    real_recent = env.memory.recent
    failures = [RuntimeError("database is locked")]

    async def flaky_recent(limit):
        if failures:
            raise failures.pop()
        return await real_recent(limit)

    env.memory.recent = flaky_recent
    with caplog.at_level(logging.WARNING):
        await env.run(AFTER)
    assert [b["text"] for b in env.beats] == [DEFAULT_HEARTBEAT_PROMPT]
    records = [r for r in caplog.records if "on_heartbeat_collect_prompts" in r.getMessage()]
    assert len(records) == 1
    assert "memory" in records[0].getMessage()
    # The log line carries the traceback.
    assert records[0].exc_info is not None
    # The next beat reads memory again, so its section is the full first one.
    await env.run(AFTER)
    assert memory_mod.MEMORY_HEADER in env.beats[1]["text"]


@pytest.mark.parametrize("bad", [0, float("nan")])
async def test_rejects_an_after_that_would_beat_back_to_back(make_env, bad):
    """H1's bounded rate needs a positive finite period: zero, or NaN (which
    arms at zero delay), fails startup naming the key, the value and what is
    accepted."""
    with pytest.raises(ValueError) as exc:
        await make_env({"heartbeat": {"after": bad}})
    message = str(exc.value)
    assert "heartbeat.after" in message
    assert f"got {bad!r}" in message
    assert "positive finite number of seconds" in message


# ---------------------------------------------------------------------------
# H2: the review input
# ---------------------------------------------------------------------------


async def test_beat_carries_prompt_and_recent_memory(make_env):
    """H2: the beat holds the heartbeat prompt and the newest memories of the
    whole memory, every channel's and its own included, in chronological
    order (oldest first, newest at the tail).
    No configuration is needed to reach any channel."""
    env = await make_env({"heartbeat": {"after": AFTER}})
    now = env.clock.now()
    await env.seed_memory("irc:#lex", "I promised kestrel a wiring diagram.", now - 7200)
    await env.seed_memory("irc:#lex", "kestrel said the station reboots at noon.", now - 60)
    await env.seed_memory("signal:alice", "Alice's plans for Friday.", now - 30)
    await env.seed_memory(HEARTBEAT_CHANNEL, "I reviewed my memories.", now - 10)

    await env.run(AFTER)
    assert len(env.beats) == 1
    text = env.beats[0]["text"]
    # #1094: the sections come first and the prompt is the last thing.
    assert text.endswith(DEFAULT_HEARTBEAT_PROMPT)
    # Chronological order (oldest first): the most recent memories are
    # at the tail, next to the call-to-action.
    chronological = [
        text.index("I promised kestrel a wiring diagram."),
        text.index("kestrel said the station reboots at noon."),
        text.index("Alice's plans for Friday."),
        text.index("I reviewed my memories."),
    ]
    assert chronological == sorted(chronological)


# ---------------------------------------------------------------------------
# H3: durable sleep
# ---------------------------------------------------------------------------


async def test_sleep_survives_restart(make_env):
    """H3: beating, then the operator removes heartbeat.after and restarts:
    no beats after the restart."""
    before = await make_env(AWAKE)
    await before.run(AFTER)
    assert len(before.beats) == 1
    # Restart: a new process starts on the edited config.
    after = await make_env({"heartbeat": {}})
    await after.clock.advance(THIRTY_DAYS)
    await after.heartbeat.on_idle()
    assert after.beats == []


# ---------------------------------------------------------------------------
# memory.heartbeat_limit (#1079 AC5, AC6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [-1, 2.5, True, "20"])
async def test_rejects_a_bad_memory_heartbeat_limit(make_env, bad):
    """#1079 AC6: a negative, fractional, boolean or string
    memory.heartbeat_limit fails startup, naming the key, the rejected value,
    what is accepted and where to fix it."""
    with pytest.raises(ValueError) as exc:
        await make_env({"memory": {"heartbeat_limit": bad}})
    message = str(exc.value)
    assert "memory.heartbeat_limit" in message
    assert f"got {bad!r}" in message
    assert "whole number" in message
    assert "0 or more" in message
    assert "agent.yaml" in message


async def test_memory_heartbeat_limit_null_is_default_and_zero_is_accepted():
    """#1079 AC5/AC6: a null memory.heartbeat_limit is the default 5; 0 is a
    valid count."""
    from corvidae.hooks import create_plugin_manager
    from corvidae.llm_plugin import LLMPlugin

    limits = {}
    for label, value in (("null", None), ("zero", 0)):
        pm = create_plugin_manager()
        pm.register(LLMPlugin(), name="llm")
        plugin = MemoryPlugin()
        await plugin.on_init(
            pm=pm, config=with_chat_llm({"memory": {"heartbeat_limit": value}})
        )
        limits[label] = plugin._heartbeat_limit
    assert limits == {"null": 5, "zero": 0}


async def test_beat_reviews_five_memories_by_default(make_env):
    """#1079 AC5: with memory.heartbeat_limit absent, a beat carries the
    newest five memories and not the sixth."""
    env = await make_env(AWAKE)
    now = env.clock.now()
    # Six memories, oldest first; only the oldest should be left out.
    for i in range(6):
        await env.seed_memory("irc:#lex", f"MEM{i} plan.", now - 1000 + i * 10)
    await env.run(AFTER)
    text = env.beats[0]["text"]
    assert "MEM0 plan." not in text
    assert all(f"MEM{i} plan." in text for i in range(1, 6))


async def test_beat_obeys_memory_heartbeat_limit(make_env):
    """#1079 AC5: a beat reviews only the newest ``memory.heartbeat_limit``
    memories: the limit bounds the notification, so it bounds the prompt."""
    config = {"heartbeat": {"after": AFTER}, "memory": {"heartbeat_limit": 2}}
    env = await make_env(config)
    now = env.clock.now()
    await env.seed_memory("irc:#lex", "oldest: the first plan.", now - 7200)
    await env.seed_memory("irc:#lex", "middle: the second plan.", now - 600)
    await env.seed_memory("irc:#lex", "newest: the third plan.", now - 60)

    await env.run(AFTER)
    assert len(env.beats) == 1
    text = env.beats[0]["text"]
    assert "newest: the third plan." in text
    assert "middle: the second plan." in text
    assert "oldest: the first plan." not in text


# --- The memory section and its diff (#716, #1084, #1079) --------------------


def _mem(id_: int, summary: str, age: float = 60) -> dict:
    return {"id": id_, "age_seconds": age, "channel_id": "c1", "summary": summary}


def test_full_memory_section_lists_oldest_first():
    """The first beat lists every memory, the newest nearest the prompt."""
    text = memory_mod.memory_section([_mem(2, "newer", 30), _mem(1, "older", 90)], full=True)
    assert text.startswith(memory_mod.MEMORY_HEADER)
    assert text.index("older") < text.index("newer")


def test_full_memory_section_with_no_memories_says_none():
    """A full first beat with no memories still says so."""
    assert memory_mod.memory_section([], full=True).endswith("(none)")


def test_diff_memory_section_with_nothing_new_is_no_section():
    """Nothing new, so nothing to add (and no 'nothing new' text either)."""
    assert memory_mod.memory_section([], full=False) is None


def test_memory_header_says_oldest_first():
    """Memory header reflects chronological (oldest-first) order."""
    assert "oldest first" in memory_mod.MEMORY_HEADER
    assert "newest first" not in memory_mod.MEMORY_HEADER


async def test_memory_section_is_none_when_nothing_new_and_survives_compaction(make_env):
    """#1079 AC2: the memory plugin's own hook returns the full section
    first, None when nothing is new, and keeps that diff when the beat
    channel compacts (memories are narrative the summary already carries):
    after compaction only a memory added since is returned."""
    env = await make_env(AWAKE)
    now = env.clock.now()
    await env.seed_memory("irc:#lex", "ALPHA the first plan.", now - 60)
    beat_channel = SimpleNamespace(id=HEARTBEAT_CHANNEL)

    first = await env.memory.on_heartbeat_collect_prompts(channel=beat_channel)
    assert memory_mod.MEMORY_HEADER in first and "ALPHA" in first
    assert await env.memory.on_heartbeat_collect_prompts(channel=beat_channel) is None
    # The beat channel compacts, through the real broadcast.
    await env.pm.ahook.on_compaction(
        channel=beat_channel, summary_msg={}, retain_count=0, compacted_ids=[]
    )
    await env.seed_memory("irc:#lex", "BETA the second plan.", now - 30)
    third = await env.memory.on_heartbeat_collect_prompts(channel=beat_channel)
    assert "BETA" in third and "ALPHA" not in third


@pytest.mark.parametrize("owner", ["memory", "goals"])
def test_heartbeat_disabled_logs_no_orphan_warning(owner, caplog):
    """#1079: a config without the heartbeat plugin but with memory or goals
    loaded does not WARN that their on_heartbeat_collect_prompts hookimpl has no
    spec; they declare the heartbeat as an optional dependency."""
    from corvidae_cognition.goals import GoalsPlugin

    from corvidae.hooks import report_orphan_hookimpls

    pm = create_plugin_manager()
    pm.register(MemoryPlugin() if owner == "memory" else GoalsPlugin(), name=owner)
    with caplog.at_level(logging.WARNING):
        report_orphan_hookimpls(pm)
    assert [r.getMessage() for r in caplog.records if "on_heartbeat_collect_prompts" in r.getMessage()] == []
