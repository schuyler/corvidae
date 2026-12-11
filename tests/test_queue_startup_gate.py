"""A dequeued item waits for startup instead of running on a half-built agent.

#1371: at boot, queue items reached `_process_queue_item` while
`self._registry` was still None. Every per-channel config read goes through it,
so the turn raised `AttributeError: 'NoneType' object has no attribute
'resolve_config'`, logged, and then ran anyway — the item was neither held nor
failed. These pin the gate that replaced that.
"""

import asyncio
import logging

from corvidae.agent import Agent, QueueItem
from corvidae.channel import Channel, ChannelConfig
from corvidae.trace import mint_trace_id


def _agent(started: bool, stopping: bool = False) -> Agent:
    agent = object.__new__(Agent)
    agent._started = started
    agent._stopping = stopping
    agent._started_event = asyncio.Event()
    return agent


def _item() -> QueueItem:
    channel = Channel(transport="test", scope="boot", config=ChannelConfig())
    return QueueItem(
        role="user",
        content="hello at boot",
        channel=channel,
        sender="alice",
        source=None,
        trace_id=mint_trace_id(),
    )


async def test_a_started_agent_takes_the_item_without_waiting():
    agent = _agent(started=True)
    assert await agent._await_started_or_drop(_item()) is True


async def test_an_item_drained_before_startup_waits_for_it():
    """The #1371 window: the item is dequeued, the agent is not started yet."""
    agent = _agent(started=False)
    item = _item()
    task = asyncio.create_task(agent._await_started_or_drop(item))
    await asyncio.sleep(0)
    assert not task.done(), "the item must be held, not run against a None registry"

    agent._started = True
    agent._started_event.set()
    assert await task is True


async def test_an_item_held_through_a_start_that_never_completes_is_dropped():
    """Startup aborts: the item must be reported, not run."""
    agent = _agent(started=False)
    task = asyncio.create_task(agent._await_started_or_drop(_item()))
    await asyncio.sleep(0)
    agent._stopping = True
    agent._started_event.set()
    assert await task is False


async def test_the_wait_is_logged_once_per_item(caplog):
    """A boot that never completes shows what it held, not just an exception."""
    caplog.set_level(logging.INFO, logger="corvidae.agent")
    agent = _agent(started=False)
    item = _item()
    task = asyncio.create_task(agent._await_started_or_drop(item))
    await asyncio.sleep(0)
    assert any(
        "waiting for the agent to finish starting" in record.getMessage()
        for record in caplog.records
    ), [r.getMessage() for r in caplog.records]
    agent._started = True
    agent._started_event.set()
    await task


async def test_processing_an_item_before_startup_touches_nothing_built_yet():
    """The regression itself: on a bare agent (no registry, no tools), the
    entry point must not reach the body that reads them."""
    settled: list[str] = []
    agent = _agent(started=False)
    agent._note_settled = lambda channel: settled.append(channel.id)
    task = asyncio.create_task(agent._process_queue_item(_item()))
    await asyncio.sleep(0.01)
    assert not task.done(), "the body ran on an agent with no registry"

    agent._stopping = True
    agent._started_event.set()
    assert await task is None, "a dropped item returns quietly"
    assert settled == ["test:boot"], (
        "a dropped item must still report its channel settled, or the idle "
        "tracker keeps it busy forever"
    )


async def test_a_boot_that_stalls_drops_the_item_instead_of_pinning(monkeypatch, caplog):
    """The startup wait is bounded: a boot that never posts the event drops the
    item with a warning rather than holding the consumer forever (#1371)."""
    from corvidae import agent as agent_module

    monkeypatch.setattr(agent_module, "STARTUP_WAIT_S", 0.05)
    caplog.set_level(logging.WARNING, logger="corvidae.agent")
    agent = _agent(started=False)
    settled: list[str] = []
    agent._note_settled = lambda channel: settled.append(channel.id)
    assert await agent._process_queue_item(_item()) is None
    assert any(
        "did not finish starting" in record.getMessage() for record in caplog.records
    ), [r.getMessage() for r in caplog.records]
    assert settled == ["test:boot"]
