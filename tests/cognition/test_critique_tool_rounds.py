"""Critique's after-the-exchange lens run and its read-only tool rounds (#1508).

The run is driven the way the daemon drives it (``on_agent_response``, the
stage-2 listener, then the queued task) over the real ``ForkPlugin`` with a
scripted model client, on a window that carries a fence key and a tool view.
Each ``fork`` call is one model request; the calls between requests (the
read-only checks, dispatch, framing, the cap) are critique's.

"A refusal miss" is one skip warning for the batch whose reason names
``ForkRefused``, and no fork row recorded. A script that expects one ends with
a reply that is valid lens JSON, so a run that wrongly went on would succeed
rather than miss for another reason.
"""

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from helpers import start_fork_plugin, start_llm_plugin, use_fork, window_of
from llm_response_fixtures import _make_text_response, _make_tool_call, _make_tool_call_response

from corvidae.attribution import get_attribution
from corvidae.channel import ChannelConfig
from corvidae.hooks import hookimpl
from corvidae.provenance import PROVENANCE_KEY, ItemMetadata, encode, frame
from corvidae.tool_policy import ToolView
from tests.cognition.test_critique import (
    FakeAppraisal,
    FixedRng,
    _read_outcomes,
    _teardown,
    build_critique,
)
from tests.cognition.test_critique_one_fork import KEYED_PREDICTIVE, PREDICTIVE_ONLY
from tests.cognition.test_critique_vector import _judged_turn, _warnings

REFUSED = "the fork failed or its reply was unusable (ForkRefused)"
FENCE_KEY = b"k" * 32


def _schema(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def _tools(log: list[tuple[str, dict]], on_lookup=None):
    """A read-only ``lookup`` and an undeclared ``writer``; each records its
    name and the attribution seen inside its body in ``log``.
    ``on_lookup()`` runs inside ``lookup``'s body."""

    async def lookup() -> str:
        """Read something."""
        log.append(("lookup", dict(get_attribution())))
        if on_lookup is not None:
            on_lookup()
        return "RAW-LOOKUP-CONTENT"

    lookup.reads_only = True

    async def writer() -> str:
        """Write something (no read-only declaration)."""
        log.append(("writer", dict(get_attribution())))
        return "WROTE"

    return {"lookup": lookup, "writer": writer}


async def _run_env(tmp_path, monkeypatch, replies, *, tools, cap=None):
    """critique over the real fork plugin, whose model answers ``replies`` in
    order; the window (rows 1, 2 the reply, 50) offers ``tools``.

    ``env.requests`` records each request's messages, tools, body and
    attribution; ``env.recorded`` each ``_record_fork`` call.
    """
    config = {"critique": {"max_tool_calls": cap}} if cap is not None else None
    env = await build_critique(
        tmp_path, FakeAppraisal(), chat_text=KEYED_PREDICTIVE, config=config,
        with_held=True, fork=False)
    # Critique's stage resolves to the default chat profile, whose client is
    # the scripted one.
    env.pm.unregister(name="llm")
    llm, _ = await start_llm_plugin(
        monkeypatch,
        {"providers": {"main": {"base_url": "http://main.test/v1"}},
         "profiles": {"main": {"model": "main-m"}}},
        {}, pm=env.pm)
    requests: list[dict] = []
    script = iter(replies)

    async def chat(messages, **kwargs):
        requests.append({
            "messages": [dict(m) for m in messages],
            "tools": kwargs.get("tools"),
            "extra_body": dict(kwargs.get("extra_body") or {}),
            "attribution": dict(get_attribution()),
        })
        return next(script)

    client = MagicMock()
    client.chat = AsyncMock(side_effect=chat)
    client.request_model = lambda extra_body=None: "main-m"
    client.stop = AsyncMock()
    llm._clients["main"] = client

    env.pm.unregister(name="fork")
    fork = await start_fork_plugin(env.plugin)
    use_fork(env.plugin, fork)
    env.fork_agent = fork

    conv = window_of(env.channel.id, [1, 2, 50])
    conv.fence_key = FENCE_KEY
    conv.tool_view = ToolView(tools=dict(tools), schemas=[_schema(n) for n in tools])
    env.channel.conversation = conv
    env.plugin._rng = FixedRng(value=0.99)

    recorded: list[dict] = []
    real_record = env.plugin._record_fork

    async def record(**kwargs):
        recorded.append(kwargs)
        await real_record(**kwargs)

    env.plugin._record_fork = record
    env.requests = requests
    env.recorded = recorded
    env.llm_plugin = llm
    return env


async def _stop(env):
    await env.llm_plugin.on_stop()
    await _teardown(env)


def _framed(env, call_id: str, name: str, content: str) -> dict:
    """A tool result row as it reaches the model: framed as untrusted data."""
    row = {
        "role": "tool", "tool_call_id": call_id, "content": content,
        PROVENANCE_KEY: encode(ItemMetadata(tool=name, untrusted=True), {}),
    }
    return frame(row, row, env.channel.id, FENCE_KEY)[1]


def _reply_message(reply: dict) -> dict:
    return reply["choices"][0]["message"]


def _rows_by_id(request: dict) -> dict[str, str]:
    return {m["tool_call_id"]: m["content"] for m in request["messages"]
            if m.get("role") == "tool"}


async def _assert_refusal_miss(env, caplog, trace_id):
    [text] = _warnings(caplog, "skipped")
    assert "predictive" in text and f"trace {trace_id} " in text, text
    assert REFUSED in text, text
    assert env.recorded == []
    assert "critique" not in (await _read_outcomes(env.recorder, trace_id) or {})


async def _assert_recorded(env, trace_id):
    assert len(env.recorded) == 1
    assert (await _read_outcomes(env.recorder, trace_id))["critique"]["lenses"] == ["predictive"]


# ---------------------------------------------------------------------------
# The request sequence, the cap and its warning
# ---------------------------------------------------------------------------


async def test_cap_limits_calls_and_the_next_request_sends_tool_choice_none(
    tmp_path, monkeypatch, caplog
):
    log: list = []
    live: list = []

    def drop_the_live_head():
        # A turn in the gap drops the window's head in place, as compaction
        # does, without firing before_compaction.
        if len(log) == 1:
            del live[0].messages[0]

    first = _make_tool_call_response([_make_tool_call("c1", "lookup", {})])
    # Two calls in one reply, one call of the cap left: the second is over.
    second = _make_tool_call_response([
        _make_tool_call("c2", "lookup", {}), _make_tool_call("c3", "lookup", {})])
    env = await _run_env(
        tmp_path, monkeypatch, [first, second, _make_text_response(KEYED_PREDICTIVE)],
        tools=_tools(log, on_lookup=drop_the_live_head), cap=2)
    live.append(env.channel.conversation)
    schemas = env.channel.conversation.tool_view.schemas
    caplog.set_level(logging.INFO)
    try:
        await _judged_turn(env, "trace-1190", PREDICTIVE_ONLY)

        r1, r2, r3 = env.requests
        assert r2["messages"] == r1["messages"] + [
            _reply_message(first),
            _framed(env, "c1", "lookup", "RAW-LOOKUP-CONTENT"),
        ]
        assert r3["messages"] == r2["messages"] + [
            _reply_message(second),
            _framed(env, "c2", "lookup", "RAW-LOOKUP-CONTENT"),
            _framed(env, "c3", "lookup", "Error: tool-call limit reached in this fork"),
        ]
        assert [r["tools"] for r in env.requests] == [schemas] * 3
        assert [r["extra_body"]["tool_choice"] for r in env.requests] == ["auto", "auto", "none"]
        assert all("response_format" not in r["extra_body"] for r in env.requests)
        # At most the cap's two invocations across the run.
        assert [name for name, _ in log] == ["lookup", "lookup"]
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING
                    and r.getMessage() == "fork tool-call limit reached"]
        assert len(warnings) == 1
        assert warnings[0].name == "corvidae.critique"
        assert (warnings[0].stage, warnings[0].channel, warnings[0].trace_id) == (
            "critique", env.channel.id, "trace-1190")
        # The head dropped from the live window did not make the run a miss.
        assert _warnings(caplog, "skipped") == []
        await _assert_recorded(env, "trace-1190")
    finally:
        await _stop(env)


async def test_tool_call_in_a_reply_sent_with_tool_choice_none_is_refused(
    tmp_path, monkeypatch, caplog
):
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([_make_tool_call("c1", "lookup", {})]),
        # The request after the cap sent "none"; a call in its reply is refused.
        _make_tool_call_response([_make_tool_call("c2", "lookup", {})]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools([]), cap=1)
    caplog.set_level(logging.WARNING)
    try:
        await _judged_turn(env, "kn1", PREDICTIVE_ONLY)
        await _assert_refusal_miss(env, caplog, "kn1")
    finally:
        await _stop(env)


# ---------------------------------------------------------------------------
# Calls that are answered with a refusal, not dispatched
# ---------------------------------------------------------------------------


async def test_undeclared_tool_is_refused_by_result_and_not_invoked(
    tmp_path, monkeypatch, caplog
):
    log: list = []
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([_make_tool_call("c1", "writer", {})]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools(log), cap=1)
    caplog.set_level(logging.WARNING)
    try:
        await _judged_turn(env, "ku1", PREDICTIVE_ONLY)

        assert log == []
        content = _rows_by_id(env.requests[1])["c1"]
        assert "writer" in content
        assert "not available in a fork" in content
        # A refusal is a tool result too, so it reaches the model framed.
        assert " begins]" in content
        # The refused call counted against the cap of 1.
        assert env.requests[1]["extra_body"]["tool_choice"] == "none"
        await _assert_recorded(env, "ku1")
    finally:
        await _stop(env)


async def test_a_tool_missing_from_the_view_is_refused_by_result(
    tmp_path, monkeypatch, caplog
):
    log: list = []
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([_make_tool_call("c1", "ghost", {})]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools(log), cap=2)
    caplog.set_level(logging.WARNING)
    try:
        await _judged_turn(env, "km1", PREDICTIVE_ONLY)

        assert _rows_by_id(env.requests[1])["c1"] == _framed(
            env, "c1", "ghost",
            "Error: ghost is not available in a fork; only tools declared "
            "read-only can be called")["content"]
        await _assert_recorded(env, "km1")
    finally:
        await _stop(env)


async def test_a_read_only_tool_disabled_on_the_channel_is_refused_by_result(
    tmp_path, monkeypatch, caplog
):
    log: list = []
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([_make_tool_call("c1", "lookup", {})]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools(log), cap=2)
    # Disabled by the channel's live config; the window's view still offers it.
    env.channel.config = ChannelConfig(disabled_tools=frozenset({"lookup"}))
    caplog.set_level(logging.WARNING)
    try:
        await _judged_turn(env, "kx1", PREDICTIVE_ONLY)

        assert log == []
        assert _rows_by_id(env.requests[1])["c1"] == _framed(
            env, "c1", "lookup",
            "Error: lookup is not available in a fork; only tools declared "
            "read-only can be called")["content"]
        await _assert_recorded(env, "kx1")
    finally:
        await _stop(env)


# ---------------------------------------------------------------------------
# Replies that end the run as a miss
# ---------------------------------------------------------------------------


def _calls_with(**override):
    """One call dict, with ``override`` keys replacing the good ones."""
    good = {"id": "c1", "function": {"name": "lookup", "arguments": "{}"}}
    return {**good, **override}


@pytest.mark.parametrize("bad", [
    _calls_with(function={"arguments": "{}"}),
    _calls_with(function={"name": "lookup"}),
    _calls_with(function={"name": "lookup", "arguments": {"a": 1}}),
    _calls_with(function="lookup"),
    _calls_with(id=""),
    _calls_with(id=7),
    "not-a-call",
], ids=[
    "no-name", "no-arguments", "non-str-arguments", "function-not-dict",
    "empty-id", "non-str-id", "call-not-dict",
])
async def test_malformed_call_raises_fork_refused(tmp_path, monkeypatch, caplog, bad):
    log: list = []
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([bad]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools(log), cap=3)
    caplog.set_level(logging.WARNING)
    try:
        await _judged_turn(env, "kb1", PREDICTIVE_ONLY)
        await _assert_refusal_miss(env, caplog, "kb1")
        assert log == []
    finally:
        await _stop(env)


async def test_id_duplicated_across_replies_raises_fork_refused(
    tmp_path, monkeypatch, caplog
):
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([_make_tool_call("dup", "lookup", {})]),
        _make_tool_call_response([_make_tool_call("dup", "lookup", {})]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools([]), cap=3)
    caplog.set_level(logging.WARNING)
    try:
        await _judged_turn(env, "kd1", PREDICTIVE_ONLY)
        await _assert_refusal_miss(env, caplog, "kd1")
    finally:
        await _stop(env)


async def test_id_duplicated_within_a_reply_raises_fork_refused(
    tmp_path, monkeypatch, caplog
):
    log: list = []
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([
            _make_tool_call("dup", "lookup", {}), _make_tool_call("dup", "lookup", {})]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools(log), cap=3)
    caplog.set_level(logging.WARNING)
    try:
        await _judged_turn(env, "kd2", PREDICTIVE_ONLY)
        await _assert_refusal_miss(env, caplog, "kd2")
        # The whole reply is checked before its first call runs.
        assert log == []
    finally:
        await _stop(env)


async def test_a_tool_call_written_as_text_is_a_miss(tmp_path, monkeypatch, caplog):
    # The first request offers tools; the refused reply is the last one asked for.
    env = await _run_env(tmp_path, monkeypatch, [
        _make_text_response('<tool_call>\n{"name": "lookup", "arguments": {}}\n</tool_call>'),
    ], tools=_tools([]), cap=3)
    caplog.set_level(logging.WARNING)
    try:
        await _judged_turn(env, "kt1", PREDICTIVE_ONLY)
        assert env.requests[0]["extra_body"]["tool_choice"] == "auto"
        await _assert_refusal_miss(env, caplog, "kt1")
    finally:
        await _stop(env)


# ---------------------------------------------------------------------------
# Framing, hooks and attribution
# ---------------------------------------------------------------------------


async def test_fork_frames_every_result_as_untrusted_data(tmp_path, monkeypatch):
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([_make_tool_call("c1", "lookup", {})]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools([]), cap=2)
    try:
        await _judged_turn(env, "kf1", PREDICTIVE_ONLY)

        # lookup does not declare returns_untrusted, yet its result is framed.
        content = _rows_by_id(env.requests[1])["c1"]
        assert content == _framed(env, "c1", "lookup", "RAW-LOOKUP-CONTENT")["content"]
        assert "[metadata: result of your own lookup call c1;" in content
        assert "untrusted outside content" in content
        assert " begins]" in content and " ends]" in content
        inside = content.split(" begins]\n", 1)[1].rsplit("\n[payload", 1)[0]
        assert inside == "RAW-LOOKUP-CONTENT"
    finally:
        await _stop(env)


class _Spy:
    """Counts transform_tool_result calls."""

    def __init__(self):
        self.calls = 0

    @hookimpl
    async def transform_tool_result(self, result, **kwargs):
        self.calls += 1
        return result


async def test_fork_tool_calls_fire_no_hooks_and_are_attributed(
    tmp_path, monkeypatch, caplog
):
    log: list = []
    env = await _run_env(tmp_path, monkeypatch, [
        _make_tool_call_response([_make_tool_call("c1", "lookup", {})]),
        _make_text_response(KEYED_PREDICTIVE),
    ], tools=_tools(log), cap=2)
    spy = _Spy()
    # Critique's own manager, the one a dispatch with hooks would fire on.
    env.plugin.pm.register(spy, name="spy")
    caplog.set_level(logging.INFO)
    try:
        await _judged_turn(env, "trace-a7", PREDICTIVE_ONLY)

        assert spy.calls == 0
        # Every model call and the tool body ran under mode=fork and the stage.
        assert len(env.requests) == 2
        for request in env.requests:
            assert request["attribution"]["mode"] == "fork"
            assert request["attribution"]["stage"] == "critique"
        [(name, inside)] = log
        assert name == "lookup"
        assert inside["mode"] == "fork" and inside["stage"] == "critique"
        # One INFO record per tool call naming stage, channel, trace and tool.
        [rec] = [r for r in caplog.records if r.getMessage() == "fork tool call"]
        assert rec.levelno == logging.INFO
        assert rec.name == "corvidae.critique"
        assert (rec.stage, rec.channel, rec.trace_id, rec.tool) == (
            "critique", env.channel.id, "trace-a7", "lookup")
    finally:
        await _stop(env)
