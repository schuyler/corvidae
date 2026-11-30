"""corvidae#1384, the record half: the durable completion record names the call it answers.

``state/task-results.jsonl`` is where I went when asked whether a finished tool
result ever reached the conversation, and it could not answer: its records carried
``channel, description, result, task_id, ts`` and nothing tied them to a tool call
(measured 2026-11-29 21:06 over the whole file). Pairing a completion to the
delivered ``role: tool`` row is only possible once the record carries the key, so
the key ships first; the reconciliation command that consumes it is parked as the
second half of corvidae#1384.
"""

import asyncio
import json

from corvidae.channel import Channel, ChannelConfig
from corvidae.task import Task, TaskQueue


def _channel() -> Channel:
    return Channel(transport="test", scope="scope1", config=ChannelConfig())


def _const_result(value: str):
    async def work():
        return value

    return work


async def _drain(queue: TaskQueue, tasks: list[Task], timeout: float = 2.0) -> None:
    """Run the worker until every task has fired its completion callback.

    The callback fires only after the worker's post-completion work, which
    includes persistence, so waiting on it is deterministic — no sleep settling.
    """
    all_done = asyncio.Event()
    completions = 0

    async def on_complete(task, result):
        nonlocal completions
        completions += 1
        if completions == len(tasks):
            all_done.set()

    worker = asyncio.create_task(queue.run_worker(on_complete))
    for task in tasks:
        await queue.enqueue(task)
    await asyncio.wait_for(all_done.wait(), timeout=timeout)
    worker.cancel()
    try:
        await worker
    except asyncio.CancelledError:
        pass


def _read_records(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class TestCompletionRecordCarriesThePairingKey:
    """The durable record has to name the call it answers or nothing can join."""

    async def test_record_carries_the_tool_call_id(self, tmp_path):
        results_file = tmp_path / "task-results.jsonl"
        queue = TaskQueue(max_workers=1, results_path=results_file)
        task = Task(
            work=_const_result("paired result"),
            channel=_channel(),
            description="a tool call",
            tool_call_id="call-paired-1",
        )
        await _drain(queue, [task])

        records = _read_records(results_file)
        assert len(records) == 1
        assert records[0]["tool_call_id"] == "call-paired-1", (
            "the completion record must carry the tool_call_id it answers; "
            f"record keys: {sorted(records[0])}"
        )

    async def test_each_record_names_its_own_call_not_the_last_one_seen(
        self, tmp_path
    ):
        """A writer that reads a shared 'current call' variable passes the
        single-task test above. Two tasks with different ids, joined by their
        distinct results, is what makes a mis-paired record fail here."""
        results_file = tmp_path / "task-results.jsonl"
        queue = TaskQueue(max_workers=1, results_path=results_file)
        first = Task(
            work=_const_result("result-of-first"),
            channel=_channel(),
            description="first call",
            tool_call_id="call-alpha",
        )
        second = Task(
            work=_const_result("result-of-second"),
            channel=_channel(),
            description="second call",
            tool_call_id="call-beta",
        )
        await _drain(queue, [first, second])

        records = _read_records(results_file)
        assert len(records) == 2
        by_result = {rec["result"]: rec.get("tool_call_id") for rec in records}
        assert by_result == {"result-of-first": "call-alpha", "result-of-second": "call-beta"}, (
            "each record must carry the id of the call it answers; got "
            f"{by_result}"
        )

    async def test_record_writes_an_explicit_null_when_there_is_no_call(self, tmp_path):
        """Absent vs null matters to the join: an unpaired completion is a fact,
        a pre-#1384 record is unknown. Write the key with null and let the
        reader tell them apart."""
        results_file = tmp_path / "task-results.jsonl"
        queue = TaskQueue(max_workers=1, results_path=results_file)
        task = Task(
            work=_const_result("unpaired result"),
            channel=_channel(),
            description="not from a tool call",
        )
        await _drain(queue, [task])

        records = _read_records(results_file)
        assert "tool_call_id" in records[0], (
            "an unpaired completion must still write the key, as null"
        )
        assert records[0]["tool_call_id"] is None
