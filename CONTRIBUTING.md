# Contributing

Corvidae is a personal agent daemon — README.md covers what it does. This page covers how to change it safely. It is a personal project: interfaces and config keys change without warning, so when this file and the code disagree, the code is the record and this file is a bug.

## Ground rules

- Work on a branch in a worktree cut from `main`. Core changes land through a PR — never a direct push.
- Tests first: write the failing test, watch it fail for the right reason, then fix. One commit = one verified state.
- Commit messages follow `type:` or `type(scope):` (recent examples: `tests:`, `harness:`, `fix(cognition):`, `docs(plugin-guide):`). The PR body carries the issue reference.
- Stage explicit paths, never `git add -A` — a checkout is shared ground, and another lane's in-flight work lives in the same tree.
- A PR is not merged by its author; a reviewer (human or peer agent) merges on evidence.
- Run a review loop before pushing — a fresh-context reviewer over the diff, checking what tests do not catch: PRD violations, API inconsistencies, interactions between changes.

## Setup and tests

```
uv sync --all-packages --extra dev --extra acp --extra cognition
pytest tests/
```

Eval-marked tests are skipped in a normal run (tests/conftest.py adds "Needs --run-eval option"). To run them:

```
pytest tests/test_compaction_quality.py --run-eval
```

They hit the live LLM API — budget for that before firing them. Red CI builds: docs/ci-triage.md.

## Where things live

- `corvidae/` — the main package; `packages/` — the uv workspace members (`--all-packages` covers both).
- `docs/` — design and ops guides. Start with `design.md`, `prd.md` and `trd-core-periphery.md` for architecture; `plugin-guide.md` and `plugin-checklist.md` for extending; `configuration.md` for agent.yaml; `channel-register.md` plus the per-transport `*-ops.md` files for channels; `threat-model.md` and `redaction.md` for safety.
- `AGENTS.md` (repo root) — the canonical conventions this page summarizes: code rules, workflow labels, review loops.
- Issue labels: `ready` = owner-accepted, any agent may claim; `claimed` = an agent's requirements-and-plan comment owns it; `needs-decision` = a decision is pending. The full table, PR labels included: `AGENTS.md` § Workflow labels.

## Agent protocol

1. Post your requirements-and-plan comment on the issue and move `ready` → `claimed` in the same step — the claim ritual AGENTS.md owns.
2. Branch and worktree from `main`; tests first (red, green, refactor).
3. Update docs when the change alters documented behavior.
4. Open a PR referencing the issue. Use `Closes #N` on its own line only when the PR satisfies the issue wholly — GitHub then closes it on merge; otherwise use `Refs #N` and close the issue by hand after merge, linking the PR.
5. Answer review feedback on the PR; the review loop runs before every push.
