---
name: write-corvidae-plugin
description: Use when adding or changing a corvidae plugin (a tool, a hook implementation, a producer of channel work, a transport helper). Gives a short checklist of placement rules, conventions and traps that fail silently. Written for small, fast agents: follow it in order, and stop and ask the owner where it says to.
---

# Plugin checklist

A short, ordered checklist for adding or changing a corvidae plugin, written
for small, fast agents. Follow the steps in order, and stop and ask the owner
where it says to. The traps in step 4 fail **silently** (no error, the plugin
just does nothing or reads the wrong value), so read them before you write code.

Depth lives in `docs/plugin-guide.md`. Requirements live in `docs/prd.md`. This
file is the short path; it does not replace either.

## 1. Before you write anything

1. Read `docs/prd.md` principles 1, 5, 9 and 12 (§2, the numbered list near the top, roughly lines 62–220).
2. If the work comes from an issue or a plan, compare it with the PRD (its
   opening paragraph, "What this document governs", says where it binds).
   Sort every difference:
   - **Wait for the owner** if "Who decides" in `docs/kernel-contract.md`
     sends the change to the owner. Do not pick a side.
   - **Proceed** otherwise. Where the PRD is silent about behaviour inside
     your plugin (its tools, config keys, prompts, storage, tuning), mark it
     "plugin-defined" and document it in step 6.

   Either way, **post the comparison and your plan as a comment on the issue**
   before you write code. If anything is in the first group, wait for the owner.
3. Decide where the code goes. Default: **a plugin, never the kernel.**
   - Principle 1: every capability is an optional plugin. The kernel is only the
     agent loop, queues, context window, channels, hooks, tools, LLM client,
     clock and persistence.
   - If the feature needs a change that "Who decides" in
     `docs/kernel-contract.md` sends to the owner, **stop and ask the
     owner.** Say what you tried first and what you could not express with
     existing hooks. A plugin that adds a kernel queue role, API method or
     renderer for its own use is almost always the wrong design.
   - To put work on a channel's queue, call the `on_notify` hook (the scheduler
     and the task queue do). Do not add a method to `Agent`.

## 2. Layout (follow the cognition precedent)

A new optional capability is its own distribution, laid out like
`packages/corvidae-cognition`:

```
packages/<name>/pyproject.toml          # entry point + [tool.uv.sources] corvidae = { workspace = true }
packages/<name>/<package>/__init__.py   # the plugin class
tests/<package>/__init__.py             # tests live here, like tests/cognition/
tests/<package>/test_<thing>.py
```

Wiring, all of it, or CI breaks or the plugin never loads:

- `pyproject.toml` of the package: `[project.entry-points.corvidae]
  <name> = "<package>:<Class>"`. **Without this the plugin is never loaded and
  nothing is logged.** The entry-point name is what `plugins.disabled` matches.
- Root `pyproject.toml`: an optional extra that names the package, and
  `<name> = { workspace = true }` under `[tool.uv.sources]`. Then run `uv lock`
  and commit `uv.lock` (CI syncs with `--locked`).
- `.github/workflows/tests.yml`: the `base` job runs
  `pytest --ignore=tests/cognition`; add `--ignore=tests/<package>`. The `full`
  job installs every extra. The base install must install and boot, and
  the base suite pass, **without** your plugin.
- `corvidae scaffold <name>` generates a standalone project: the step 3
  skeleton, its test, and a pytest timeout. Use it as the starting point,
  then adapt it to the layout above.

## 3. The plugin skeleton (this runs; tested against the real plugin manager)

`corvidae scaffold echo` writes exactly these two files, and
`tests/test_scaffold.py::TestGeneratedProjectContents` compares them against
this section, so the doc and the generator cannot drift apart. Start from them
rather than from empty hooks: they read their own config section, validate it
loudly, and register a tool the agent can call.

The plugin module:

```python
"""Corvidae plugin: echo."""

from __future__ import annotations

import logging

from corvidae.hooks import CorvidaePlugin, hookimpl
from corvidae.tuning import config_value

logger = logging.getLogger(__name__)

DEFAULT_MAX_CHARS = 200


class EchoPlugin(CorvidaePlugin):
    """Registers the `echo` tool."""

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)  # stores self.pm and self.config
        # config is the WHOLE agent.yaml dict: read your own section.
        raw = config_value(config, "echo.max_chars", DEFAULT_MAX_CHARS)
        if type(raw) is not int or raw < 1:  # malformed: loud, names key + value
            raise ValueError(
                f"Config error: echo.max_chars must be a positive "
                f"integer, got {raw!r} — check agent.yaml"
            )
        self._max_chars = raw

    @hookimpl
    async def on_register_tools(self, tool_registry: list) -> None:
        tool_registry.append(self.echo)  # bare async callables are auto-wrapped

    async def echo(self, text: str) -> str:
        """TODO: say what this tool does.

        Args:
            text: TODO: say what this argument is.
        """
        # TODO: do the work here. Until then it echoes its input, which is
        # enough to show the wiring (config read, registration) works.
        if len(text) > self._max_chars:
            # Says what failed, which limit, and the next step.
            return (
                f"Could not echo: text is {len(text)} chars, the limit "
                f"is {self._max_chars}; shorten it."
            )
        return text
```

The test. It goes through the real plugin manager, because a test that only
constructs the class cannot catch hook-binding or registration bugs:

```python
"""Tests for echo: the skeleton loads through the real plugin manager."""

from __future__ import annotations

import pytest

from corvidae.hooks import create_plugin_manager
from corvidae.tool import Tool

from echo import EchoPlugin


async def test_registers_tool_through_the_real_pm():
    pm = create_plugin_manager()
    pm.register(EchoPlugin(), name="echo")
    await pm.ahook.on_init(pm=pm, config={})
    registry: list = []
    await pm.ahook.on_register_tools(tool_registry=registry)
    assert [Tool.from_function(f).name for f in registry] == ["echo"]


async def test_malformed_config_names_the_key_and_the_remedy():
    pm = create_plugin_manager()
    pm.register(EchoPlugin(), name="echo")
    # The message must name the key, the rejected value and the remedy.
    with pytest.raises(
        ValueError,
        match=r"Config error: echo\.max_chars must be a positive "
        r"integer, got 0 — check agent\.yaml",
    ):
        await pm.ahook.on_init(
            pm=pm, config={"echo": {"max_chars": 0}}
        )
```

If the plugin writes files, make the path a config key and set it to
`tmp_path` in every test that reaches the write. A default under `state/`
otherwise lands in the checkout, and `tests/state_dir_guard.py` fails the test.

For an in-repo plugin (step 2) the same code goes in
`packages/<name>/<package>/__init__.py`, and the test in
`tests/<package>/test_<thing>.py`.

## 4. Traps that fail silently

0. **`annotations` are invisible to the model.** A key reaches the prompt only
   if the plugin class lists it in `model_visible_annotations` (read once at
   startup; only `origin` is declared today), and then only for short
   plugin-chosen text, never payload.

1. **Not registered** in the package's entry points: never loaded. Check by
   starting the daemon and reading the `"plugins loaded"` log line (`loaded` and
   `blocked` lists).
2. **Config is the whole dict.** `config.get("max_hops")` reads a *top-level*
   key. Your keys live under your own section (`config_value(config,
   "<name>.<key>", default)`). Test that a top-level key with the same name is
   ignored. No block at all: stay silent and use defaults. Malformed block:
   raise in `on_init`, naming the key and the rejected value.
3. **Hook params with defaults are silently dropped by pluggy.** In your
   `@hookimpl` signatures, never give a default to a param the hookspec requires.
   When you *call* a hook (`pm.ahook.on_notify(...)`), pass **every** parameter
   by keyword. `tests/test_hook_arg_binding.py` is the guard.
4. **No-argument constructors.** `pm` and config arrive in `on_init`. Never
   resolve another plugin in `__init__`; entry-point load order is not
   deterministic.
5. **Dependencies.** Hold a reference only to a kernel plugin: name it in
   `depends_on = frozenset({"name"})` and resolve it with
   `get_dependency(self.pm, "name", Type)` in `on_init` or `on_start`. Reach
   every other plugin through hooks, and name in `depends_on` the owner of
   any plugin-owned hook you fire. For a plugin whose hooks you implement but
   can work without, `optional_depends_on`. Never `self.pm.get_plugin(...)`,
   and never add an entry to the allowlist in
   `tests/test_plugin_boundary.py`, which fails on a new call (plugin-guide,
   "Plugin boundaries").
6. **Tools** are `async def` with type-annotated parameters; the first docstring
   line is the description the LLM sees. Parameters named `_something` are
   injected, not supplied by the LLM (`_ctx: ToolContext` gives the channel and
   tool call id). Never call blocking code (`requests`, `time.sleep`, a sync DB
   driver) from a tool: wrap it in `asyncio.to_thread`. Do not swallow
   `CancelledError`; clean up and re-raise.
7. **Inject channel work with `on_notify`**, passing `tool_call_id=None`. If you
   cut the text first, call `spill.notify` (`depends_on = frozenset({"spill"})`)
   instead: it cuts, writes the full text to a file, and the kernel marks the
   header, so a cut payload never reaches the model without saying so
   (plugin-guide, "Spilling a long notification"). To hand text to the model
   as framed CONTEXT instead of a notification, use the held-text store
   (plugin-guide, "Contributing text for the next turn"). Origin
   is a convention in `annotations["origin"]`, and cognition plugins key on it (critique,
   gates, funnel, appraisal, outcome log): when you introduce a new origin,
   read those consumers and say in your plugin docstring what each does with it.
   **Do not put `trace_id` in `annotations` unless you mean to inherit the sender's
   trace**: the kernel then keeps `originating=False`, skips the per-exchange
   `turn_counter` reset and does not mint a new trace. Use another key (for
   example `source_trace_id`) to record where it came from.
8. **Provenance comes from code, not from the model.** Derive the sending
   channel from `corvidae.attribution.get_attribution()`, never from a tool
   argument.
9. **Prefer the kernel modules the bundled plugins already use**: the table in
   `docs/plugin-guide.md`, "What the kernel exports to plugins". Before a
   formal release nothing is a stable API, and nothing checks your imports; a
   module outside the table is more likely to change, and that is your
   plugin's risk to carry. The kernel never imports a plugin.
10. **Channel ids are persistence keys** (`transport:scope`). Never derive them
    from names or reformat them.
11. **Transports** (anything that owns channels) subclass `TransportPlugin` and
    every inbound hookimpl opens with `if not self.owns(channel): return`. See
    "Writing a transport" in the guide before starting one.
12. **Write `sessions.db` only through the write route.** Resolve persistence
    with `get_dependency(self.pm, "persistence", PersistencePlugin)` and call
    `.write(fn, owner="<plugin>")` with a synchronous unit; `persistence.db` is
    read-only, and a plugin that wants its own write connection uses its own
    file. See "Writing to sessions.db" in the guide.
13. **A kwargs param receives an empty mapping, beside named params or not.** pluggy delivers
    hookspec arguments only to positional-or-keyword parameters declared
    by name (corvidae's kernel call sites pass argument names, measured):
    a `**kwargs` param stays empty even beside named params, so
    `kwargs.get("channel")` returns None with no error (measured), and
    keyword-only params are never delivered — measured 2026-12-21 through
    corvidae's machinery: a required keyword-only param raises (the
    transform wrapper's and the resolve firstresult hook's TypeErrors
    reached the caller — both measured; in a fail-soft observe hook the
    exception is logged against the plugin and the impl is skipped, so
    the result list carries on without it — empty if it was the only
    impl) and a defaulted one silently took the default value. A
    positional-only param (marked `/`) receives nothing either — the
    keyword call raises TypeError (measured). Declare what you read; the
    transform hookspec examples and the plugin-guide wrapper example model
    the named form, and `tests/test_hookspec_example_shape.py` pins the
    hookspec source (hooks.py, agent.py, held.py) and the guide: no star
    parameter in any hook example, and the transform examples' param names
    tied to the spec (#1487).

## 5. Conventions (AGENTS.md; reviewers check these)

- Red/green TDD: write the failing test first and watch it fail. A **guard**
  test is the other shape: it pins behaviour the change must not break, so it
  passes on the parent commit and goes red only under a mutation of the
  change. Say which kind a test is; see AGENTS.md, "Code".
- Every pytest run is under a timeout (the repo sets `timeout = 15`; do not
  raise or disable it; mark the one slow test).
- Never `except Exception: pass`. Log with the traceback, pass through, or
  re-raise.
- Type hints on everything. Comments state a non-obvious constraint or reason;
  they don't narrate the code or carry process history.
- **Error text** has two audiences. The human sees what failed and what to do
  next, and **names the identifier** (the path, channel, tool, config key).
  The log line carries the exception type and traceback. Try the cheap rescue
  first (retry, fall back, skip the bad record) and log it at WARNING.
- **Test the message, not just the raise**: assert the identifier and the
  remedy appear in the text.
- On rejected input, name the key, the rejected value and the accepted values.

## 6. Docs (same change, not a follow-up)

- `docs/configuration.md` and `agent.yaml.example` (commented out): every new
  or changed key and its default.
- `docs/plugin-guide.md`: anything another plugin author needs to know.
- `docs/design.md`: architecture, hook specs, schemas.
- `docs/threat-model.md`: required when untrusted text can now reach somewhere
  new, or a tool can do something new (PRD principle 9).
- `docs/ci-triage.md`: if you added a CI job, describe it under "What CI
  runs".
- Do not edit `docs/kernel-contract.md` unless the owner asked; changes to it
  go through the owner.

## 7. Verify before you say it is done

```bash
uv sync --all-extras
uv run pytest tests/<package>                               # your tests, red then green
uv run pytest --ignore=tests/cognition --ignore=tests/<package>  # the base suite, without you
uv run pytest                                               # everything, with every extra
uv run ruff check . ; uv run ruff format --check .          # advisory today; do not add new findings
```

Done means:

- [ ] The owner approved each change that "Who decides" in `docs/kernel-contract.md` sends to the owner.
- [ ] The base suite passes with your plugin **absent** (only `--extra dev --extra acp`).
- [ ] `plugins.disabled: [<name>]` removes your tools and changes nothing else.
- [ ] The `"plugins loaded"` log line lists your plugin when it is enabled.
- [ ] `uv.lock` is committed and `uv sync --locked` succeeds.
- [ ] Every error path has a test that asserts the identifier and the remedy.
- [ ] The docs in step 6 are updated.
- [ ] You compared the work with the PRD and the kernel contract, and flagged to the owner what "Who decides" sends there.
