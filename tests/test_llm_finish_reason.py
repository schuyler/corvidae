"""A length-limited completion says so, instead of arriving as a whole reply.

#1429: a reply of 789 characters reached the store as 359, cut mid-clause, with
no warning anywhere in the log. The server had set `finish_reason: "length"` and
nothing in production read it. These pin the read, the warning, and the value on
the response so a caller or the store can see it.
"""

from __future__ import annotations

import copy
import logging

import pytest
from test_llm_hooks import BASE_URL, MODEL, _make_mock_response, _make_mock_session

from corvidae.attribution import reset_attribution, set_attribution
from corvidae.llm import LLMClient

pytestmark = pytest.mark.timeout(15)


def _body(finish_reason, *, content="the answer was going to continue here"):
    body = {
        "id": "chatcmpl-finish",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
        }],
        "usage": {"prompt_tokens": 190577, "completion_tokens": 138, "total_tokens": 190715},
    }
    if finish_reason is not None:
        body["choices"][0]["finish_reason"] = finish_reason
    return body


def _client(body: dict) -> LLMClient:
    client = LLMClient(base_url=BASE_URL, model=MODEL)
    client.raw_reasoning = False
    client.session = _make_mock_session(_make_mock_response(json_body=copy.deepcopy(body)))
    return client


async def test_a_length_limited_reply_is_warned_about(caplog):
    client = _client(_body("length"))
    with caplog.at_level(logging.WARNING, logger="corvidae.llm"):
        response = await client.chat([{"role": "user", "content": "hi"}])

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    matching = [w for w in warnings if "finish_reason" in w]
    assert matching, warnings
    assert "'length'" in matching[0]
    assert "138" in matching[0], "the completion token count is the evidence of the cut"
    assert response["finish_reason"] == "length"


async def test_the_warning_names_the_channel(caplog):
    client = _client(_body("length"))
    token = set_attribution(stage="main", channel_id="internal:heartbeat")
    try:
        with caplog.at_level(logging.WARNING, logger="corvidae.llm"):
            await client.chat([{"role": "user", "content": "hi"}])
    finally:
        reset_attribution(token)

    matching = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.WARNING and "finish_reason" in r.getMessage()
    ]
    assert matching
    assert "internal:heartbeat" in matching[0]


async def test_a_complete_reply_is_silent_but_records_finish_reason(caplog):
    client = _client(_body("stop"))
    with caplog.at_level(logging.WARNING, logger="corvidae.llm"):
        response = await client.chat([{"role": "user", "content": "hi"}])

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert not [w for w in warnings if "finish_reason" in w], warnings
    assert response["finish_reason"] == "stop"


async def test_a_server_that_sends_no_finish_reason_is_not_faulted(caplog):
    """Older or non-conforming servers omit it; the absence is not a cut."""
    client = _client(_body(None))
    with caplog.at_level(logging.WARNING, logger="corvidae.llm"):
        response = await client.chat([{"role": "user", "content": "hi"}])

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert not [w for w in warnings if "finish_reason" in w], warnings
    assert "finish_reason" not in response
