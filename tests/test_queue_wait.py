"""The queue-wait join (#1369): arithmetic pinned on synthetic journal lines.

The real journal is the operator's, so the join is tested against lines shaped
like the ones `corvidae.task` writes, not against a fixture copied from a live
log.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "queue_wait.py"


def load_script():
    spec = importlib.util.spec_from_file_location("queue_wait", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_log(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "corvidae.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# Two spaces before the first extra, as StructuredFormatter writes them
# (``corvidae/logging.py:47``). A one-space fixture passed while production
# matched nothing (#1369).
def enqueued(stamp: str, task_id: str) -> str:
    return (
        f"{stamp} INFO corvidae.task: task enqueued  "
        f"task_id='{task_id}' channel='c' description='x'"
    )


def started(stamp: str, task_id: str) -> str:
    return f"{stamp} INFO corvidae.task: task started  task_id='{task_id}' description='x'"


class TestParse:
    def test_wait_is_the_gap_between_the_two_lines(self, tmp_path):
        script = load_script()
        path = write_log(tmp_path, [
            enqueued("2026-12-04 00:04:14", "aaa1"),
            started("2026-12-04 00:04:19", "aaa1"),
        ])
        waits, never_started = script.parse(path)
        assert waits == [5.0]
        assert never_started == 0

    def test_a_task_that_never_started_is_counted_not_dropped(self, tmp_path):
        """The tail the issue cares about: a join on matches alone loses it."""
        script = load_script()
        path = write_log(tmp_path, [
            enqueued("2026-12-04 00:06:00", "ccc3"),
            enqueued("2026-12-04 00:06:01", "ddd4"),
            started("2026-12-04 00:06:02", "ddd4"),
        ])
        waits, never_started = script.parse(path)
        assert waits == [1.0]
        assert never_started == 1

    def test_unrelated_lines_are_ignored(self, tmp_path):
        script = load_script()
        path = write_log(tmp_path, [
            "2026-12-04 00:04:14 INFO corvidae.agent: something else entirely",
            enqueued("2026-12-04 00:04:14", "eee5"),
            "2026-12-04 00:04:15 WARNING corvidae.task: task started without an id field",
            started("2026-12-04 00:04:16", "eee5"),
        ])
        waits, never_started = script.parse(path)
        assert waits == [2.0]
        assert never_started == 0

    def test_a_captured_line_with_padded_level_parses(self, tmp_path):
        """A real line from the operator's journal, verbatim, with its padded
        level and its two-space extra separator."""
        script = load_script()
        path = write_log(tmp_path, [
            "2026-12-04 00:04:14 INFO     corvidae.task: task enqueued  "
            "task_id='09772e69' channel='c' description='x'",
            "2026-12-04 00:04:16 INFO     corvidae.task: task started  "
            "task_id='09772e69' description='x'",
        ])
        waits, never_started = script.parse(path)
        assert waits == [2.0]
        assert never_started == 0

    def test_second_resolution_is_all_the_journal_offers(self, tmp_path):
        """Two tasks a second apart both read 1 s: the coarseness the issue
        names as the reason to store a real duration instead."""
        script = load_script()
        path = write_log(tmp_path, [
            enqueued("2026-12-04 00:00:00", "f1"),
            started("2026-12-04 00:00:01", "f1"),
            enqueued("2026-12-04 00:00:01", "f2"),
            started("2026-12-04 00:00:02", "f2"),
        ])
        waits, _ = script.parse(path)
        assert waits == [1.0, 1.0]
