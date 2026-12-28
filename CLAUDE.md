@AGENTS.md

## Environment

Dependencies are installed by `.claude/hooks/session-start.sh` in Claude Code on
the web. If an import fails, run `uv sync --all-extras`: the full suite needs
every extra, and the `dev` dependency group (pytest-timeout), which the pytest
config needs. The base job installs `--extra dev --extra acp`, and no module
under `corvidae/` may import `corvidae_cognition`
(`tests/test_kernel_boundary.py`).
The `cognition` extra includes `sqlite-vec` through the distribution's `vec`
sub-extra; leave it out to exercise the FTS5-only path (`docs/cognition.md`).

```sh
uv sync --all-extras             # everything
uv run pytest                    # full suite
uv run pytest tests/test_foo.py  # one file
uv run pytest --run-eval         # include live-LLM eval tests (deselected by default)
uv run ruff check .              # lint
uv run ruff format --check .     # formatting
uv run basedpyright              # type check
uv run corvidae                  # run the daemon; reads ./agent.yaml
```

The base suite is the `pytest` command of the `base` job in
`.github/workflows/tests.yml`: everything outside the directories it passes
to `--ignore`. Without `vision` the vision tests skip, so the base suite
collects that directory rather than ignoring it, which keeps the skip tested.
`docs/ci-triage.md` says what each CI job runs.

Lint, formatting and type checks are **advisory**: CI runs them with
`continue-on-error`, so they report but do not fail a run. The tree is not
clean yet (445 ruff findings, 218 files that would reformat, 113 type
errors). Cleaning it and making the checks fail is #455; do not flip them
before then.

`agent.yaml` is gitignored. Copy `agent.yaml.example` to create one.

`uv.lock` is committed and pins every dependency, including the apluggy git
commit (`pyproject.toml` tracks its `main` branch). Upgrade deliberately and
commit the lock change: `uv lock --upgrade-package apluggy` for one package,
`uv lock --upgrade` for all. After editing dependencies in `pyproject.toml`,
run `uv lock`; CI syncs with `--locked` and fails on a stale lock.

`tool.pytest.ini_options` sets a global `timeout = 15`. Every async test inherits
it — this is the hang safety net AGENTS.md calls for, so don't disable it. If a
test legitimately needs longer, mark that test rather than raising the global.

The timeout covers tests and their fixtures, not interpreter shutdown. An aiosqlite
connection left open by the last test to fail would hang pytest at exit
(its worker thread is non-daemon), so `tests/aiosqlite_guard.py`, imported by
`tests/conftest.py`, closes every connection a test opened through
`aiosqlite.connect` at teardown (#64). Prefer `async with` or the `db`
fixture anyway; the guard is a backstop.

Plugins default their output to relative paths under `state/` (attachments,
spill files), so a test that doesn't point that config at `tmp_path` writes
into the checkout. `tests/state_dir_guard.py`, also imported by
`tests/conftest.py`, fails any test that adds files under the working
directory's `state/`, naming the files. Run the daemon from another directory
while the suite runs, or its own writes there will trip it.

## Architecture pointers

Three layers: an apluggy plugin system, the agent loop, and transport plugins.
`docs/kernel-contract.md` is what binds the kernel; `docs/prd.md` documents the
plugins; `docs/design.md` describes
how the tree does it; `docs/plugin-guide.md` is the how-to.

Things that are easy to get wrong and won't fail loudly:

- **A new plugin must be registered** in `[project.entry-points.corvidae]` in
  `pyproject.toml` (the root one for kernel plugins,
  `packages/corvidae-cognition/pyproject.toml` for cognition plugins).
  Without it the plugin is simply never loaded — no error.
- **Transports subclass `TransportPlugin`** (`corvidae/hooks.py`), which
  filters outbound `on_send` events for them. Inbound hooks
  (`should_process_message`, `on_message_admitted`, `on_message_rejected`,
  `on_trace_started`) still reach every transport, so a transport's inbound hookimpls must open
  with `if not self.owns(channel): return`. Omitting it makes one transport
  act on another's messages.
- **Declare dependencies** with `depends_on = frozenset({"registry"})` and
  resolve them via `get_dependency(self.pm, "registry", ChannelRegistry)`.
  Entry-point load order is not deterministic.
- **Channel IDs are persistence keys.** `transport:scope` is what `sessions.db`,
  the jsonl logs, and memory are keyed on. Changing how a scope is derived
  orphans existing history.
- Hook params with defaults can be silently dropped by pluggy — see
  `tests/test_hook_arg_binding.py` for the guard.
- **Plugins can be switched off** via `plugins.disabled` in `agent.yaml`.
  `agent.minimal.yaml.example` uses it to run the core loop without the
  cognition set (memory, appraisal, critique, funnel, outcome_log, goals),
  which is the fastest config to reproduce a core-loop bug against.

`harness/` drives the agent end-to-end over local IRC against a real
llama-server and greps mechanical pass criteria out of the replies and
`sessions.db` (`harness/README.md`). Behavior that only shows up across a
restart, a compaction, or two interleaved messages is proven there, not in
pytest.

## Claude Code on the web

The container is ephemeral and the repo is cloned fresh, so nothing survives
unless it is committed and pushed. There is no `gh` CLI — use the GitHub MCP
tools. Always open a pull request when work is complete, so it can be
reviewed and merged even if the session goes idle before that happens.

Do NOT sign commits as "Claude Code" or anything like it.

## Responding to the owner

The owner often reads on a phone and needs replies short enough to take
in at a glance.

- Keep every reply under 150 words.
- Handle one point per reply. If there is more to say, end with a line
  saying so, and wait to be asked.
- Don't repeat a question you have already asked. Hold open questions
  until the owner asks whether you have any.
