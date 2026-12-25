"""RED test for the minimal profile (disentangle-buster.md Design §3).

A documented configuration with the cognition plugin set (memory,
memory_tools, funnel, appraisal, critique, outcome_log) disabled must boot,
chat, run the multi-turn tool loop, compact, persist, and survive restart —
all with a real Runtime (real entry-point plugin loading, real
plugins.disabled blocking), a tmp_path agent.yaml, and a fake LLM client.

This is deliberately ONE flow (§3's own framing): each assertion depends on
plugin/channel state built by the previous one, and re-deriving that state
per-test would mean re-running the same boot+turns repeatedly for no
independent value.
"""

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from llm_response_fixtures import (
    _make_text_response,
    _make_tool_call,
    _make_tool_call_response,
)
from corvidae.trace import mint_trace_id
from helpers import drain_task_queue

MINIMAL_DISABLED_PLUGINS = [
    "memory", "memory_tools", "funnel", "appraisal", "critique", "outcome_log",
    "gates", "silence", "skills", "heartbeat", "goals", "trace",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
MINIMAL_EXAMPLE_PATH = REPO_ROOT / "agent.minimal.yaml.example"

pytestmark = pytest.mark.timeout(15)


class TestShippedMinimalExample:
    """R3 acceptance: 'a minimal agent.yaml example ships' (Design §3,
    sibling of agent.yaml.example at repo root)."""

    def test_example_file_exists_with_expected_shape(self):
        assert MINIMAL_EXAMPLE_PATH.exists(), (
            f"{MINIMAL_EXAMPLE_PATH} must exist -- the shipped minimal-profile "
            "example config"
        )
        raw = MINIMAL_EXAMPLE_PATH.read_text()
        config = yaml.safe_load(raw)

        assert "main" in config.get("llm", {}).get("profiles", {}), (
            "llm.profiles.main block required"
        )
        assert "session_db" in config.get("daemon", {}), "daemon.session_db required"
        assert len(config.get("channels", {})) == 1, "exactly one channel"
        assert set(config.get("plugins", {}).get("disabled", [])) == set(
            MINIMAL_DISABLED_PLUGINS
        )
        # A comment naming what the profile gives up.
        assert "memory" in raw.lower()
        assert "appraisal" in raw.lower() or "critique" in raw.lower()


def _write_minimal_config(
    tmp_path, session_db_path, extra_channels=None, disabled=MINIMAL_DISABLED_PLUGINS
):
    config = {
        "agent": {
            "system_prompt": "You are a test assistant.",
            "max_context_tokens": 8000,
        },
        "llm": {
            "providers": {"main": {"base_url": "http://127.0.0.1:1/v1"}},
            "profiles": {"main": {"model": "test-model"}},
        },
        "daemon": {"session_db": str(session_db_path)},
        "plugins": {"disabled": list(disabled)},
    }
    if extra_channels:
        config["channels"] = extra_channels
    config_path = tmp_path / "agent.yaml"
    config_path.write_text(yaml.dump(config))
    return str(config_path)


def _make_fake_chat(marker_path, tool_used: dict):
    """A stand-in LLM: triggers one read_file tool call for the marker
    message, echoes tool results, and otherwise gives a short ack — good
    enough for both ordinary turns and CompactionPlugin's summarizer call
    (which doesn't care about summary content for this test)."""

    async def fake_chat(messages, tools=None, extra_body=None):
        last = messages[-1]
        role = last.get("role")
        content = last.get("content") or ""
        if role == "tool":
            return _make_text_response(f"the file said: {content}")
        if "read the marker file" in content and not tool_used["done"]:
            tool_used["done"] = True
            return _make_tool_call_response(
                [_make_tool_call("call_1", "read_file", {"path": str(marker_path)})]
            )
        return _make_text_response(f"ack: {content[:30]}")

    return fake_chat


async def _drain_once(agent):
    """One drain cycle: channel queues -> pending tasks -> channel queues."""
    for queue in agent.queues.values():
        await queue.drain()
    await drain_task_queue(agent)
    for queue in agent.queues.values():
        await queue.drain()


async def _drain_all(agent, max_iterations: int = 20):
    """Call ``_drain_once()`` until three consecutive passes each end with
    every channel queue empty and the task queue idle; fail after
    ``max_iterations`` passes (mirrors IntegrationHarness.drain_until_stable
    in test_integration.py).
    """
    prev_counts = None
    stable = 0
    for _ in range(max_iterations):
        await _drain_once(agent)
        task_plugin = agent.pm.get_plugin("task")
        tq = task_plugin.task_queue if task_plugin else None
        task_idle = (tq is None or tq.is_idle) and not agent.waiting_work()
        queues_empty = all(q.is_empty for q in agent.queues.values())
        signal = (queues_empty, task_idle)
        if signal == prev_counts:
            stable += 1
            if stable >= 2 and queues_empty and task_idle:
                return
        else:
            stable = 0
        prev_counts = signal
    raise AssertionError("drain did not stabilize")


class TestMinimalProfile:
    async def test_boots_chats_tool_loops_compacts_persists_and_survives_restart(
        self, tmp_path
    ):
        from corvidae.runtime import Runtime
        from unittest.mock import AsyncMock

        session_db = tmp_path / "sessions.db"

        # (a) Runtime.start() succeeds with the disabled list, and none of
        # the six cognition plugins is registered.
        config_path = _write_minimal_config(tmp_path, session_db)
        rt = Runtime(config_path=config_path)
        await rt.start()
        try:
            for name in MINIMAL_DISABLED_PLUGINS:
                assert rt.pm.get_plugin(name) is None, (
                    f"{name!r} must not be registered in the minimal profile"
                )

            agent = rt.pm.get_plugin("agent")
            assert agent is not None

            marker_path = tmp_path / "marker.txt"
            marker_path.write_text("QRT-9083")
            tool_used = {"done": False}
            llm = rt.pm.get_plugin("llm")
            llm.get_client().chat = AsyncMock(
                side_effect=_make_fake_chat(marker_path, tool_used)
            )

            registry = rt.pm.get_plugin("registry")
            main_channel = registry.get_or_create("test", "main")

            # (b) A user message produces a response.
            await rt.pm.ahook.on_message(
                channel=main_channel, sender="user", text="hello there",
                trace_id=mint_trace_id()
            )
            await _drain_all(agent)
            assert main_channel.conversation is not None
            assert main_channel.conversation.messages[-1]["role"] == "assistant"

            # (c) A scripted tool-call-then-final-answer exchange completes
            # (tool loop through TaskQueue re-entry).
            await rt.pm.ahook.on_message(
                channel=main_channel, sender="user",
                text="please read the marker file and report its contents",
                trace_id=mint_trace_id(),
            )
            await _drain_all(agent)
            last_msg = main_channel.conversation.messages[-1]
            assert last_msg["role"] == "assistant"
            assert "QRT-9083" in (last_msg.get("content") or "")

            # (d) With a small max_context_tokens, compaction fires and the
            # window shrinks: a dedicated channel, pre-registered with a
            # tight limit, receives enough filler turns to cross the
            # compaction threshold.
            compact_config_path = _write_minimal_config(
                tmp_path, session_db,
                extra_channels={"test:compact": {"max_context_tokens": 200}},
            )
            # Re-render with the tight-limit channel pre-registered; same
            # running daemon, so reload the channel config directly rather
            # than restarting (restart is exercised separately, below).
            from corvidae.channel import load_channel_config
            with open(compact_config_path) as f:
                reloaded = yaml.safe_load(f)
            load_channel_config(reloaded, registry)
            compact_channel = registry.get("test:compact")
            assert compact_channel is not None

            # Sizing (#308): the over-budget fallback caps the window at 200
            # tokens, so rows must be small enough that min_messages_to_compact
            # (5) + 1 rows fit the budget, or compaction never runs. Measured
            # with corvidae.context.message_tokens/count_tokens: system prompt
            # 6 tokens, a user row 37, the fake reply ("ack: " + 30 chars) 21.
            # Five rows (u a u a u) = 6 + 3*37 + 2*21 = 159 <= 200 and under
            # the 160-token compaction threshold; seven rows when the fourth
            # message arrives = 6 + 4*37 + 3*21 = 217 >= 160, so compaction
            # fires there (6+ rows cross the threshold, 5 stay within 200).
            filler = "the quick brown fox jumps over the lazy dog. " * 2
            for i in range(8):
                await rt.pm.ahook.on_message(
                    channel=compact_channel, sender="user",
                    text=f"filler message {i}: {filler}",
                trace_id=mint_trace_id(),
                )
                await _drain_all(agent)

            persistence = rt.pm.get_plugin("persistence")
            async with persistence.db.execute(
                "SELECT COUNT(*) FROM message_log "
                "WHERE channel_id = ? AND message_type = 'summary'",
                (compact_channel.id,),
            ) as cursor:
                (summary_count,) = await cursor.fetchone()
            assert summary_count >= 1, (
                "compaction never fired: expected at least one summary-type "
                "message_log row for the tight-limit channel"
            )
            pre_compaction_len = len(compact_channel.conversation.messages)
            assert pre_compaction_len < 8 * 2, (
                "compaction should have replaced older messages with a "
                f"summary, but the window still has {pre_compaction_len} messages"
            )
        finally:
            await rt.stop()

        # (e) After Runtime.stop() and a fresh Runtime.start() on the same
        # session_db, resolve_conversation restores history and the channel
        # still answers.
        rt2 = Runtime(config_path=config_path)
        await rt2.start()
        try:
            for name in MINIMAL_DISABLED_PLUGINS:
                assert rt2.pm.get_plugin(name) is None

            agent2 = rt2.pm.get_plugin("agent")
            llm2 = rt2.pm.get_plugin("llm")
            tool_used2 = {"done": True}  # tool already exercised pre-restart
            llm2.get_client().chat = AsyncMock(
                side_effect=_make_fake_chat(marker_path, tool_used2)
            )

            registry2 = rt2.pm.get_plugin("registry")
            main_channel2 = registry2.get_or_create("test", "main")

            await rt2.pm.ahook.on_message(
                channel=main_channel2, sender="user", text="are you still there?",
                trace_id=mint_trace_id()
            )
            await _drain_all(agent2)

            reloaded_contents = [
                m.get("content") for m in main_channel2.conversation.messages
            ]
            assert any(
                c and "hello there" in c for c in reloaded_contents
            ), "restart must reload prior history via resolve_conversation"
            assert main_channel2.conversation.messages[-1]["role"] == "assistant"
        finally:
            await rt2.stop()


class TestWithoutHeld:
    async def test_daemon_starts_and_answers_with_held_and_its_dependents_disabled(
        self, tmp_path
    ):
        """With ``held`` disabled beside the minimal profile's list, which
        already holds every plugin that depends on it (funnel, critique,
        appraisal), startup succeeds and a user message gets its reply."""
        from unittest.mock import AsyncMock

        from corvidae.runtime import Runtime

        config_path = _write_minimal_config(
            tmp_path, tmp_path / "sessions.db",
            disabled=[*MINIMAL_DISABLED_PLUGINS, "held"],
        )
        rt = Runtime(config_path=config_path)
        await rt.start()
        try:
            assert rt.pm.get_plugin("held") is None
            agent = rt.pm.get_plugin("agent")
            rt.pm.get_plugin("llm").get_client().chat = AsyncMock(
                return_value=_make_text_response("hello back")
            )
            channel = rt.pm.get_plugin("registry").get_or_create("test", "main")

            await rt.pm.ahook.on_message(
                channel=channel, sender="user", text="hello there",
                trace_id=mint_trace_id(),
            )
            await _drain_all(agent)

            last = channel.conversation.messages[-1]
            assert last["role"] == "assistant"
            assert last["content"] == "hello back"
        finally:
            await rt.stop()


class TestWithoutTask:
    async def test_tool_calls_run_with_task_and_its_dependents_disabled(self, tmp_path):
        """With ``task`` disabled beside the minimal profile's list, and the
        two tool plugins that need it, startup succeeds and a tool call the
        model asks for runs and its result reaches the next model call."""
        from unittest.mock import AsyncMock

        from corvidae.runtime import Runtime

        config_path = _write_minimal_config(
            tmp_path, tmp_path / "sessions.db",
            disabled=[*MINIMAL_DISABLED_PLUGINS, "task", "subagent", "fork_self"],
        )
        rt = Runtime(config_path=config_path)
        try:
            await rt.start()
        except RuntimeError as exc:
            pytest.fail(f"startup with task disabled raised: {exc}")
        try:
            assert rt.pm.get_plugin("task") is None
            agent = rt.pm.get_plugin("agent")
            marker_path = tmp_path / "marker.txt"
            marker_path.write_text("QRT-9083")
            fake_chat = _make_fake_chat(marker_path, {"done": False})
            got_result = asyncio.Event()

            async def chat(messages, tools=None, extra_body=None):
                if messages[-1].get("role") == "tool":
                    got_result.set()
                return await fake_chat(messages, tools, extra_body)

            rt.pm.get_plugin("llm").get_client().chat = AsyncMock(side_effect=chat)
            channel = rt.pm.get_plugin("registry").get_or_create("test", "main")

            # A channel's first prompt ends with the clock's row, not the
            # user's, and the stand-in model reads only the last row.
            await rt.pm.ahook.on_message(
                channel=channel, sender="user", text="hello there",
                trace_id=mint_trace_id(),
            )
            await agent.queues[channel.id].drain()

            await rt.pm.ahook.on_message(
                channel=channel, sender="user",
                text="please read the marker file and report its contents",
                trace_id=mint_trace_id(),
            )
            try:
                await asyncio.wait_for(got_result.wait(), 5)
            except TimeoutError:
                pytest.fail("the model was never called with the tool result")
            await agent.queues[channel.id].drain()

            last = channel.conversation.messages[-1]
            assert last["role"] == "assistant"
            assert "QRT-9083" in (last.get("content") or "")
        finally:
            await rt.stop()
