"""Tests for corvidae.tools.task_pipeline."""

import sys

import pytest

from corvidae.tools.task_pipeline import (
    _detect_cycle,
    _parse_value,
    _parse_yaml,
    _topological_sort,
)


# --- YAML parsing tests ---


class TestParseYaml:
    def test_basic_tasks(self):
        yaml_def = """
tasks:
  - name: build
    command: "make all"
    depends_on: []
  - name: test
    command: "make test"
    depends_on: [build]
"""
        result = _parse_yaml(yaml_def)
        assert isinstance(result, dict)
        assert "tasks" in result
        assert len(result["tasks"]) == 2
        assert result["tasks"][0]["name"] == "build"
        assert result["tasks"][1]["depends_on"] == ["build"]

    def test_empty_tasks(self):
        yaml_def = "tasks:\n  - name: a\n    command: echo hi\n    depends_on: []"
        result = _parse_yaml(yaml_def)
        assert len(result["tasks"]) == 1

    def test_inline_list_value(self):
        yaml_def = """
tasks:
  - name: deploy
    depends_on: [build, test]
"""
        result = _parse_yaml(yaml_def)
        assert result["tasks"][0]["depends_on"] == ["build", "test"]

    def test_non_task_yaml_returns_empty(self):
        """YAML without a 'tasks' key returns empty tasks list."""
        yaml_def = "other_key: value"
        result = _parse_yaml(yaml_def)
        assert result == {"tasks": []}


class TestParseValue:
    def test_quoted_string(self):
        assert _parse_value('"hello world"') == "hello world"
        assert _parse_value("'single quotes'") == "single quotes"

    def test_integer(self):
        assert _parse_value("42") == 42

    def test_boolean_true(self):
        assert _parse_value("true") is True

    def test_boolean_false(self):
        assert _parse_value("false") is False

    def test_null(self):
        assert _parse_value("null") is None
        assert _parse_value("~") is None

    def test_list(self):
        assert _parse_value("[a, b, c]") == ["a", "b", "c"]

    def test_plain_string(self):
        assert _parse_value("hello world") == "hello world"
        assert _parse_value("hello world # comment") == "hello world"


# --- Cycle detection tests ---


class TestDetectCycle:
    def test_no_cycle(self):
        tasks = [
            {"name": "a", "depends_on": []},
            {"name": "b", "depends_on": ["a"]},
            {"name": "c", "depends_on": ["b"]},
        ]
        assert _detect_cycle(tasks) is None

    def test_direct_cycle(self):
        tasks = [
            {"name": "a", "depends_on": ["b"]},
            {"name": "b", "depends_on": ["a"]},
        ]
        assert _detect_cycle(tasks) is not None

    def test_three_node_cycle(self):
        tasks = [
            {"name": "a", "depends_on": ["c"]},
            {"name": "b", "depends_on": ["a"]},
            {"name": "c", "depends_on": ["b"]},
        ]
        assert _detect_cycle(tasks) is not None

    def test_no_cycle_with_unknown_dep(self):
        tasks = [
            {"name": "a", "depends_on": ["missing"]},
            {"name": "b", "depends_on": ["a"]},
        ]
        assert _detect_cycle(tasks) is None


# --- Topological sort tests ---


class TestTopologicalSort:
    def test_linear(self):
        tasks = [
            {"name": "a", "depends_on": []},
            {"name": "b", "depends_on": ["a"]},
            {"name": "c", "depends_on": ["b"]},
        ]
        order = _topological_sort(tasks)
        assert order == ["a", "b", "c"]

    def test_diamond(self):
        tasks = [
            {"name": "a", "depends_on": []},
            {"name": "b", "depends_on": ["a"]},
            {"name": "c", "depends_on": ["a"]},
            {"name": "d", "depends_on": ["b", "c"]},
        ]
        order = _topological_sort(tasks)
        assert order.index("a") < order.index("b")
        assert order.index("a") < order.index("c")
        assert order.index("b") < order.index("d")
        assert order.index("c") < order.index("d")

    def test_raises_on_cycle(self):
        tasks = [
            {"name": "a", "depends_on": ["b"]},
            {"name": "b", "depends_on": ["a"]},
        ]
        with pytest.raises(ValueError, match="Cycle"):
            _topological_sort(tasks)

    def test_single_task(self):
        tasks = [{"name": "solo", "depends_on": []}]
        assert _topological_sort(tasks) == ["solo"]


class TestPipelineExecutionErrors:
    async def test_failure_names_the_task_and_command(self, monkeypatch):
        """A failing task names the task and the command that failed."""
        import importlib

        from corvidae.tools.task_pipeline import TaskPipelinePlugin

        async def failing_run_shell(command, timeout=30):
            raise RuntimeError("boom")

        # The pipeline reads the exit code from run_shell, so that is the
        # function to fail (#105).
        shell_module = importlib.import_module("corvidae.tools.shell")
        monkeypatch.setattr(shell_module, "run_shell", failing_run_shell)

        plugin = TaskPipelinePlugin(None)
        registry: list = []
        await plugin.on_register_tools(registry)
        tool = next(t for t in registry if t.name == "task_pipeline")

        definition = """
tasks:
  - name: build
    command: "make all"
    depends_on: []
"""
        result = await tool.fn(definition)

        assert "build" in result
        assert "make all" in result
        assert "boom" in result

    async def test_non_zero_exit_marks_the_task_failed(self, monkeypatch):
        """#105 item 3: a command that exits non-zero is a failed task.

        `shell()` returns "Exit code: N" in its output rather than raising, so
        the pipeline's `except Exception` never fired and every task was marked
        `done` -- dependents then ran after a command that had failed.
        """
        import importlib

        from corvidae.tools.task_pipeline import TaskPipelinePlugin

        async def failing_run_shell(command, timeout=30):
            # Mirrors the real run_shell: a non-zero code is in the text too.
            return "some output\nExit code: 3", 3

        shell_module = importlib.import_module("corvidae.tools.shell")
        # The pipeline reads the exit code from run_shell, which is the only
        # function it calls; patching `shell` as well would be dead.
        monkeypatch.setattr(shell_module, "run_shell", failing_run_shell)

        plugin = TaskPipelinePlugin(None)
        registry: list = []
        await plugin.on_register_tools(registry)
        tool = next(t for t in registry if t.name == "task_pipeline")

        definition = """
tasks:
  - name: build
    command: "make all"
    depends_on: []
  - name: deploy
    command: "make deploy"
    depends_on: [build]
"""
        result = await tool.fn(definition)

        # The run state is local to the call, so the result text is the record.
        assert "build: failed" in result, (
            f"a non-zero exit must fail the task: {result}"
        )
        assert "deploy: failed" in result, (
            f"a dependent of a failed task must not run: {result}"
        )
        assert "blocked" in result.lower(), result
        assert "Exit code: 3" in result, f"the exit code must be reported: {result!r}"


# --- Issue #94: cancellation kills the running step's process ---


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX sh and signals")
async def test_task_pipeline_cancel_kills_step_process(tmp_path):
    """R5: the call timeout cancelling task_pipeline kills the step's process."""
    import asyncio
    import json
    import os
    import signal
    import time

    from corvidae.tool import ToolTimeouts, dispatch_tool_call
    from corvidae.tools.task_pipeline import TaskPipelinePlugin

    reg: list = []
    await TaskPipelinePlugin(None).on_register_tools(reg)
    fn = {t.name: t.fn for t in reg}["task_pipeline"]

    pidfile = tmp_path / "pid"
    marker = tmp_path / "marker"
    # Same command shape as the shell test: record pid, linger, side effect.
    definition = json.dumps({"tasks": [{
        "name": "step",
        "command": f"echo $$ > {pidfile}; sleep 1; echo hi > {marker}",
        "depends_on": [],
    }]})
    call = {"id": "c1", "function": {"name": "task_pipeline", "arguments": json.dumps({"definition": definition})}}

    start = time.monotonic()
    try:
        r = await asyncio.wait_for(
            dispatch_tool_call(
                call, {"task_pipeline": fn},
                call_timeouts=ToolTimeouts(600, {"task_pipeline": 0.3}),
            ),
            5,
        )
        assert r.content == "Error: tool 'task_pipeline' timed out after 0.3s"
        assert time.monotonic() - start < 2.0

        assert pidfile.exists(), "pipeline step never wrote its pid file"
        pid = int(pidfile.read_text().strip())
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert not alive, f"pipeline step process {pid} survived the call timeout"

        await asyncio.sleep(1.2)
        assert not marker.exists()
    finally:
        # Clean up the step's process if the assertions above failed.
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text().strip()), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass


class TestConcurrentPipelines:
    """Overlapping task_pipeline calls keep their own run state (#650)."""

    async def test_overlapping_pipelines_count_only_their_own_steps(self, monkeypatch):
        """Two calls in flight at once, with a step name in common, each report
        only their own steps in the header."""
        import asyncio
        import importlib

        from corvidae.tools.task_pipeline import TaskPipelinePlugin

        # Each command blocks on its own gate, so the test fixes the
        # interleaving instead of relying on sleeps.
        gates = {c: asyncio.Event() for c in ("ax", "ay", "bx", "bz")}
        started = {c: asyncio.Event() for c in gates}

        async def gated_run_shell(command, timeout=30):
            started[command].set()
            await gates[command].wait()
            return "ok", 0

        monkeypatch.setattr(
            importlib.import_module("corvidae.tools.shell"), "run_shell", gated_run_shell
        )

        # One plugin instance, as ShellToolPlugin registers it.
        plugin = TaskPipelinePlugin(None)
        registry: list = []
        await plugin.on_register_tools(registry)
        tool = next(t for t in registry if t.name == "task_pipeline")

        pipeline_a = (
            "tasks:\n"
            "  - name: x\n    command: ax\n    depends_on: []\n"
            "  - name: y\n    command: ay\n    depends_on: [x]\n"
        )
        pipeline_b = (
            "tasks:\n"
            "  - name: x\n    command: bx\n    depends_on: []\n"
            "  - name: z\n    command: bz\n    depends_on: [x]\n"
        )

        # A finishes its first step and is waiting on its second.
        run_a = asyncio.create_task(tool.fn(pipeline_a))
        await started["ax"].wait()
        gates["ax"].set()
        await started["ay"].wait()

        # B starts while A is mid-run, and runs to the end.
        run_b = asyncio.create_task(tool.fn(pipeline_b))
        await started["bx"].wait()
        gates["bx"].set()
        await started["bz"].wait()
        gates["bz"].set()
        result_b = await run_b

        # A finishes last.
        gates["ay"].set()
        result_a = await run_a

        assert result_a.startswith("Pipeline complete: 2 tasks, 2 succeeded, 0 failed"), result_a
        assert result_b.startswith("Pipeline complete: 2 tasks, 2 succeeded, 0 failed"), result_b
