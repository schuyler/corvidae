"""#1363: the background drain gives up with a message instead of hanging.

The red `full` on `main` that opened the issue had no `FAILED` line: pytest's
global timeout killed the run inside `wait_for_background_tasks`, and every
verdict after it was discarded. These tests pin the deadline.
"""

from __future__ import annotations

import asyncio

import pytest
from _optional_extras import optional_extra

with optional_extra("corvidae_cognition"):
    from corvidae_cognition.memory import MemoryPlugin


def make_plugin() -> MemoryPlugin:
    """A plugin with only the task set the drain reads."""
    plugin = object.__new__(MemoryPlugin)
    plugin._tasks = set()
    return plugin


class TestBoundedWait:
    async def test_no_tasks_returns_at_once(self):
        plugin = make_plugin()
        await asyncio.wait_for(plugin.wait_for_background_tasks(timeout=1.0), 2.0)

    async def test_a_finishing_task_drains(self):
        async def quick():
            await asyncio.sleep(0)

        plugin = make_plugin()
        task = asyncio.create_task(quick())
        plugin._tasks.add(task)
        task.add_done_callback(plugin._tasks.discard)
        await asyncio.wait_for(plugin.wait_for_background_tasks(timeout=5.0), 6.0)
        assert not plugin._tasks

    async def test_a_task_that_never_finishes_raises_and_names_it(self):
        """The case that killed the run: it must fail here, in one test, with
        the task's name in the message."""
        async def never():
            await asyncio.Event().wait()

        plugin = make_plugin()
        task = asyncio.create_task(never(), name="stuck-backfill")
        plugin._tasks.add(task)
        with pytest.raises(TimeoutError) as caught:
            await plugin.wait_for_background_tasks(timeout=0.05)
        assert "stuck-backfill" in str(caught.value)
        assert "0.05s" in str(caught.value)
        # The deadline cancels the tasks: `gather` propagates the cancellation
        # from the drain, so they do not keep running detached after the raise
        # (#1363, measured — an earlier guess that they survived was wrong).
        assert task.cancelled() is True

    async def test_none_waits_for_a_task_that_outlives_the_default(self):
        """`timeout=None` means wait, not skip: a task slower than any deadline
        is still awaited to completion. `scripts/eval_memory.py` is the caller
        that asks for this."""
        async def slow():
            await asyncio.sleep(0.2)

        plugin = make_plugin()
        task = asyncio.create_task(slow(), name="slow-consolidation")
        plugin._tasks.add(task)
        task.add_done_callback(plugin._tasks.discard)
        await plugin.wait_for_background_tasks(timeout=None)
        assert task.done()
        assert not task.cancelled()

    async def test_several_stuck_tasks_are_all_named_and_all_cancelled(self):
        """The deadline has to reach every tracked task, not just the first
        one the drain happened to await (#1363)."""
        async def never():
            await asyncio.Event().wait()

        plugin = make_plugin()
        tasks = [asyncio.create_task(never(), name=f"stuck-{i}") for i in range(3)]
        plugin._tasks.update(tasks)
        with pytest.raises(TimeoutError) as caught:
            await plugin.wait_for_background_tasks(timeout=0.05)
        message = str(caught.value)
        for task in tasks:
            assert task.get_name() in message
            assert task.cancelled() is True

    async def test_the_message_names_only_tasks_still_running(self):
        """A task that finished normally before the deadline is not named as
        still running."""
        async def never():
            await asyncio.Event().wait()

        plugin = make_plugin()
        for name, coro in (("fast", asyncio.sleep(0)), ("stuck", never())):
            task = asyncio.create_task(coro, name=name)
            plugin._tasks.add(task)
            task.add_done_callback(plugin._tasks.discard)
        with pytest.raises(TimeoutError) as caught:
            await plugin.wait_for_background_tasks(timeout=0.05)
        assert str(caught.value).endswith("after 0.05s: stuck")

    async def test_a_task_spawned_during_the_drain_is_cancelled_too(self):
        """The escape #1435 reports: the drain gathers a snapshot, so a task
        added to ``_tasks`` while it is awaited was never in the cancelled
        gather and outlived the deadline. Deterministic: the first task adds
        the second while the drain waits on it."""
        async def late():
            await asyncio.Event().wait()

        created: list[asyncio.Task] = []

        async def first(plugin):
            spawned = asyncio.create_task(late(), name="late")
            created.append(spawned)
            plugin._tasks.add(spawned)
            await asyncio.Event().wait()

        plugin = make_plugin()
        head = asyncio.create_task(first(plugin), name="head")
        plugin._tasks.add(head)
        with pytest.raises(TimeoutError) as caught:
            await plugin.wait_for_background_tasks(timeout=0.05)
        message = str(caught.value)
        assert "late" in message
        assert "head" in message
        assert head.cancelled() is True
        # The late spawn is the point: tracked during the drain, so it was in
        # no gather, and it must still end cancelled rather than outlive us.
        assert created[0].cancelled() is True

    async def test_a_task_that_declines_cancellation_does_not_hang_the_handler(
        self, monkeypatch
    ):
        """Yvette's probe on the PR: a leftover that swallows CancelledError
        left the handler pending past its deadline (#1435). The grace wait is
        bounded, so the raise still happens."""
        monkeypatch.setattr(
            "corvidae_cognition.memory.CANCEL_GRACE_S", 0.05, raising=False
        )

        async def stubborn():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(0.3)  # declines to die for a while

        plugin = make_plugin()
        task = asyncio.create_task(stubborn(), name="stubborn")
        plugin._tasks.add(task)
        with pytest.raises(TimeoutError) as caught:
            await asyncio.wait_for(
                plugin.wait_for_background_tasks(timeout=0.05), 2.0
            )
        assert "stubborn" in str(caught.value)

    async def test_a_task_that_raises_is_collected_not_hung(self):
        """`return_exceptions=True` is kept: the drain returns, and the failure
        is reported by the task's own done callback instead of here."""
        async def boom():
            raise RuntimeError("backfill failed")

        plugin = make_plugin()
        task = asyncio.create_task(boom())
        plugin._tasks.add(task)
        task.add_done_callback(plugin._tasks.discard)
        await asyncio.wait_for(plugin.wait_for_background_tasks(timeout=5.0), 6.0)
        assert task.done()
        assert isinstance(task.exception(), RuntimeError)
