"""Compaction as a fork of the dropped prefix (GitHub issue #51, phase 2):
the cut moved off straddling tool cycles without stalling, the
before_compaction hook, the fork summary and its fallback, the background
view call (#380, #388, PRD §3.3.2, §3.8.5)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from corvidae.compaction import CompactionPlugin
from corvidae.context import ContextWindow, MessageType
from corvidae.fork import ForkRefused, build_fork_prompt
from corvidae.hooks import create_plugin_manager, hookimpl, validate_dependencies
from corvidae.tool_policy import ToolView

from helpers import (
    FakeForkAgent, RecordingClient, build_plugin_and_channel, collect_llm_stages,
    recording_llm_plugin, start_fork_plugin, start_with_fork,
)
from llm_response_fixtures import _make_text_response

MAX_TOKENS = 20000


def _msg(role, content, db_id, **extra):
    return {"role": role, "content": content, "_db_id": db_id,
            "_message_type": MessageType.MESSAGE, **extra}


def _call(call_id):
    return {"id": call_id, "function": {"name": "shell", "arguments": "{}"}}


def _straddling_window() -> ContextWindow:
    """Ten messages, ~16.9k tokens. At MAX_TOKENS the retain walk keeps the
    last three, cutting between the large call message (index 6, ~10k
    tokens) and its result (index 7); backing up to keep the cycle leaves
    the window well under the trigger, summary allowance included."""
    conv = ContextWindow("test:scope")
    conv.system_prompt = "You are Lex."
    big = "word " * 1100
    conv.messages = [_msg("user" if i % 2 == 0 else "assistant", big, i + 1) for i in range(6)] + [
        _msg("assistant", "checking " + "word " * 10100, 7, tool_calls=[_call("c1")]),
        _msg("tool", "short", 8, tool_call_id="c1"),
        _msg("assistant", "ok", 9),
        _msg("user", "next", 10),
    ]
    return conv


def _long_span_window(trailing_exchanges: int) -> ContextWindow:
    """A long-running call near the head (db 2), 40 exchanges of chat while
    it runs, its result (db 83), then ``trailing_exchanges`` more."""
    conv = ContextWindow("test:scope")
    big = "word " * 120
    msgs = [_msg("user", "run the long job", 1), _msg("assistant", "", 2, tool_calls=[_call("c1")])]
    msgs += [_msg("user" if i % 2 == 0 else "assistant", big, 3 + i) for i in range(80)]
    msgs.append(_msg("tool", "job done", 83, tool_call_id="c1"))
    msgs += [_msg("user" if i % 2 == 0 else "assistant", big, 84 + i) for i in range(2 * trailing_exchanges)]
    conv.messages = msgs
    return conv


class _Order:
    """Records before_compaction / on_compaction with the window length."""

    def __init__(self, conv):
        self.conv = conv
        self.calls = []

    @hookimpl
    async def before_compaction(self, channel, compacted_ids, cut):
        self.calls.append(("before", list(compacted_ids), cut, len(self.conv.messages)))

    @hookimpl
    async def on_compaction(self, channel, summary_msg, retain_count, compacted_ids):
        self.calls.append(("on", list(compacted_ids), retain_count, len(self.conv.messages)))


async def _compact(conv, agent=None, summary="sum", max_tokens=MAX_TOKENS):
    """Run one compaction with a patched background-view summarizer (the seam
    behind a fork miss); returns (result, order recorder, view mock)."""
    pm = create_plugin_manager()
    order = _Order(conv)
    pm.register(order, name="order")
    plugin = CompactionPlugin(pm=pm)
    await start_with_fork(plugin, agent)
    summarize = AsyncMock(side_effect=summary) if isinstance(summary, Exception) else AsyncMock(return_value=summary)
    channel = MagicMock()
    channel.id = "test:scope"
    with patch.object(plugin, "_view_summary", summarize):
        result = await plugin.resolve_agent_compaction(channel=channel, conversation=conv, max_tokens=max_tokens)
    return result, order, summarize


def _orphans(messages):
    calls = {c["id"] for m in messages for c in (m.get("tool_calls") or [])}
    return [m for m in messages if m.get("role") == "tool" and m["tool_call_id"] not in calls]


# ---------------------------------------------------------------------------
# Where the cut lands
# ---------------------------------------------------------------------------


async def test_short_span_cycle_backs_up_and_hooks_fire_in_order():
    conv = _straddling_window()
    result, order, _ = await _compact(conv)
    assert result
    assert [m.get("_db_id") for m in conv.messages[1:]] == [7, 8, 9, 10]
    # before_compaction sees the whole window; on_compaction the truncated one.
    assert order.calls == [
        ("before", [1, 2, 3, 4, 5, 6], 6, 10),
        ("on", [1, 2, 3, 4, 5, 6], 4, 5),
    ]


async def test_long_span_call_is_dropped_and_its_late_result_kept_as_an_orphan_frame():
    """R3 (#1046): the call c1 near the head has 80 rows of chat before its
    result, so the result is late and the cycle never straddles the cut. The
    cut falls inside the stretch: c1 is compacted away, its result (db 83) is
    kept, and the prompt renders that result as a system orphan frame."""
    conv = _long_span_window(trailing_exchanges=20)
    max_tokens = int(conv.token_estimate() / 0.9)
    result, order, _ = await _compact(conv, max_tokens=max_tokens)
    assert result and conv.token_estimate() < 0.8 * max_tokens
    # The call is dropped; the result and the chat behind it are kept.
    compacted = order.calls[0][1]
    assert 2 in compacted and 83 not in compacted
    kept = [m for m in conv.messages if m.get("_db_id") == 83]
    assert len(kept) == 1 and not any(m.get("tool_calls") for m in conv.messages)
    # The kept result renders framed, with no tool message lacking its call.
    prompt = conv.build_prompt(frozenset())
    assert not any(m["role"] == "tool" for m in prompt)
    frames = [m for m in prompt[1:] if m["role"] == "system" and m["content"].endswith("job done")]
    assert len(frames) == 1


@pytest.mark.parametrize("trailing", [0, 3])
async def test_short_tail_keeps_the_planned_cut(trailing):
    """Backing up would stall compaction and moving forward would keep too
    little: the walk's own cut stands, as before #51."""
    conv = _long_span_window(trailing_exchanges=trailing)
    max_tokens = int(conv.token_estimate() / 0.9)
    result, _, _ = await _compact(conv, max_tokens=max_tokens)
    assert result
    assert 0.3 * max_tokens < conv.token_estimate() < 0.8 * max_tokens


@pytest.mark.parametrize("trailing", [0, 3])
async def test_short_tail_cut_renders_no_unclaimed_tool_message(trailing):
    """#79 case 2: the planned cut drops the call and keeps its result. The
    rendered prompt must still carry no tool message without its call."""
    conv = _long_span_window(trailing_exchanges=trailing)
    max_tokens = int(conv.token_estimate() / 0.9)
    result, _, _ = await _compact(conv, max_tokens=max_tokens)
    assert result
    # The window really is in the orphaned state the render must handle.
    assert any(m.get("tool_call_id") == "c1" for m in conv.messages)
    assert not any(m.get("tool_calls") for m in conv.messages)

    prompt = conv.build_prompt(frozenset())
    seen_calls: set[str] = set()
    for msg in prompt:
        for call in msg.get("tool_calls") or []:
            seen_calls.add(call["id"])
        if msg.get("role") == "tool":
            assert msg["tool_call_id"] in seen_calls, msg
    # The result is reframed, not dropped.
    assert any(m["role"] == "system" and m["content"].endswith("job done") for m in prompt[1:])


async def test_large_system_prompt_does_not_stall_compaction():
    """Repeated rounds with a long-span call behind the summary and a system
    prompt of ~22% of max_tokens: the back-snap has to count the system
    prompt and the summary, or it keeps dropping only the old summary while
    the window climbs toward max_tokens."""
    pm = create_plugin_manager()
    plugin = CompactionPlugin(pm=pm)
    await start_with_fork(plugin)
    conv = ContextWindow("test:scope")
    conv.system_prompt = "w " * 1800
    channel = MagicMock()
    channel.id = "test:scope"
    rounds = []
    for step in range(1, 261):
        if step == 16:
            conv.messages.append(_msg("assistant", "", step, tool_calls=[_call("c1")]))
        elif step == 61:
            conv.messages.append(_msg("tool", "done", step, tool_call_id="c1"))
        else:
            conv.messages.append(_msg("user" if step % 2 else "assistant", "word " * 60, step))
        before, count = conv.token_estimate(), len(conv.messages)
        with patch.object(plugin, "_view_summary", AsyncMock(return_value="s " * 600)):
            if await plugin.resolve_agent_compaction(channel=channel, conversation=conv, max_tokens=8192):
                rounds.append((count - len(conv.messages) + 1, before / 8192))
    assert rounds
    assert all(dropped > 2 for dropped, _ in rounds)
    assert max(ratio for _, ratio in rounds) < 0.9


@pytest.mark.parametrize("summary", ["", "  ", RuntimeError("down")])
async def test_failed_summary_fires_no_hooks(summary):
    conv = _straddling_window()
    if isinstance(summary, Exception):
        with pytest.raises(RuntimeError):
            await _compact(conv, summary=summary)
    else:
        result, order, _ = await _compact(conv, summary=summary)
        assert order.calls == []
    assert len(conv.messages) == 10


# ---------------------------------------------------------------------------
# Fork summary and fallback
# ---------------------------------------------------------------------------


async def test_fork_produces_summary():
    conv = _straddling_window()
    conv.messages[-1] = _msg("assistant", "next", 10)  # no user in tail: #56 role rule
    agent = FakeForkAgent({"compaction"}, text="forked summary")
    result, _, summarize = await _compact(conv, agent)
    summarize.assert_not_called()
    call = agent.calls[0]
    assert (call["instruction"], call["cut"]) == (CompactionPlugin.DEFAULT_FORK_PROMPT, 6)
    assert call["stage"] == "compaction"
    assert call["attribution"]["stage"] == "compaction"
    assert conv.messages[0] == {
        "role": "user", "content": "[Summary of earlier conversation]\nforked summary",
        "_message_type": MessageType.SUMMARY,
    }


async def _view_rig(agent, text="view summary", view_error=None):
    """A started CompactionPlugin on a pm holding the fork ``agent`` and a
    stage-recording LLM plugin; returns (plugin, channel, main client,
    background client, llm). The view call resolves to main; background is configured but unreachable."""
    pm = create_plugin_manager()
    main = RecordingClient(text, error=view_error)
    background = RecordingClient("BACKGROUND SHOULD NOT BE CALLED")
    llm = recording_llm_plugin(main, background)
    pm.register(llm, name="llm")
    plugin = CompactionPlugin(pm=pm)
    await start_with_fork(plugin, agent)
    channel = MagicMock()
    channel.id = "test:scope"
    channel.pending_tool_call_ids = set()
    return plugin, channel, main, background, llm


@pytest.mark.parametrize("agent", [
    pytest.param(FakeForkAgent({"compaction"}, error=ForkRefused("tool call")), id="fork_raises"),
    pytest.param(FakeForkAgent(set(), text="forks off"), id="forks_off"),
])
async def test_fork_miss_summarizes_from_main_view(agent):
    """R1/R2: on a fork miss, or with forks off, the summary is written from
    the same view (system prompt, the window prefix at the cut, the compaction
    fork instruction) as a plain call for the compaction stage with no tools;
    the stage resolves to its kind's default (main), not background."""
    conv = _straddling_window()
    plugin, channel, main, background, llm = await _view_rig(agent, text="view summary")
    # The view the fork would have sent, rendered before the window changes.
    expected = build_fork_prompt(conv, 6, CompactionPlugin.DEFAULT_FORK_PROMPT, frozenset(), "system")

    assert await plugin.resolve_agent_compaction(channel=channel, conversation=conv, max_tokens=MAX_TOKENS)

    [call] = main.chat_calls
    assert call["messages"][0] == {"role": "system", "content": conv.system_prompt}
    assert call["messages"] == expected
    assert call["messages"][-1] == {"role": "user", "content": CompactionPlugin.DEFAULT_FORK_PROMPT}
    assert call["tools"] is None
    assert "compaction" in llm.stages_requested
    assert background.chat_calls == []
    assert (call["attribution"]["stage"], call["attribution"]["mode"]) == ("compaction", "standalone")
    assert conv.messages[0]["content"] == "[Summary of earlier conversation]\nview summary"


def test_compaction_registers_its_stage_as_chat():
    """R1/R3: the compaction plugin owns the ``compaction`` stage, kind chat."""
    assert collect_llm_stages(CompactionPlugin(), "compaction") == {"compaction": "chat"}


def test_startup_fails_naming_compaction_when_fork_is_disabled():
    """With ``fork`` in plugins.disabled and compaction loaded, startup stops
    and names both."""
    pm = create_plugin_manager()
    pm.register(CompactionPlugin(), name="compaction")
    for name in CompactionPlugin.depends_on - {"fork"}:
        pm.register(object(), name=name)
    with pytest.raises(RuntimeError) as excinfo:
        validate_dependencies(pm)
    assert "CompactionPlugin" in str(excinfo.value)
    assert "'fork'" in str(excinfo.value)


@pytest.mark.parametrize("tail_has_user,role", [
    pytest.param(True, "assistant", id="tail_has_user"),
    pytest.param(False, "user", id="tool_only_tail"),
])
async def test_view_summary_role(tail_has_user, role):
    """R5: the role rule is unchanged for a summary written from the view:
    ``assistant``, or ``user`` only when the retained tail has no user
    message (#56). With forks off the main-profile view wrote it."""
    conv = _straddling_window()
    if not tail_has_user:
        conv.messages[-1] = _msg("assistant", "next", 10)
    plugin, channel, main, background, _ = await _view_rig(FakeForkAgent(set()), text="view reply")

    assert await plugin.resolve_agent_compaction(channel=channel, conversation=conv, max_tokens=MAX_TOKENS)

    # One request on main: the view, headed by the system prompt and
    # ending in the compaction fork instruction.
    [call] = main.chat_calls
    assert call["messages"][0]["role"] == "system"
    assert call["messages"][-1]["content"] == CompactionPlugin.DEFAULT_FORK_PROMPT
    assert background.chat_calls == []
    # The persisted summary is that reply, in the rule's role.
    assert conv.messages[0]["content"] == "[Summary of earlier conversation]\nview reply"
    assert conv.messages[0]["role"] == role


async def test_fork_through_real_agent_is_prefix_of_main_render():
    agent, channel, db = await build_plugin_and_channel()
    try:
        await agent.on_init(agent.pm, {"agent": {
            "forks": {"enabled": True}, "compaction_fork_prompt": "Sum it up.",
        }})
        client = MagicMock()
        client.chat = AsyncMock(return_value=_make_text_response("real fork"))
        # A fork's client comes from LLMPlugin, by stage.
        agent.pm.register(recording_llm_plugin(client), name="llm")
        agent._mark_started()
        await start_fork_plugin(agent)
        conv = _straddling_window()
        conv.tool_view = ToolView()
        channel.conversation = conv
        full = conv.build_prompt(frozenset())

        plugin = CompactionPlugin(pm=agent.pm)
        await plugin.on_init(agent.pm, {"agent": {"compaction_fork_prompt": "Sum it up."}})
        await plugin.on_start({})
        assert await plugin.resolve_agent_compaction(channel=channel, conversation=conv, max_tokens=MAX_TOKENS)
        assert client.chat.call_args.args[0] == full[:7] + [{"role": "user", "content": "Sum it up."}]
        assert conv.messages[0]["content"].endswith("real fork")
    finally:
        await db.close()
