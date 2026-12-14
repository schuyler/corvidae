# Contributing

Corvidae is a personal agent daemon — README.md covers what it does. This page covers how to change it safely. It is a personal project: interfaces, config keys and behaviour change without warning, so when this file and the code disagree about what the code does, the code is the record and this file is a bug. For anything `AGENTS.md` governs, `AGENTS.md` is the record and this page only summarizes it — its rules are prescriptive, so where practice has drifted from a convention the convention stands and the drift is the bug. Where `AGENTS.md` is silent, the record is the repo's own history (commit-message prefixes are the live case today) — and whichever record contradicts this page, the bug is this page's.

## Ground rules

- Work on a branch in a worktree cut from `main`. Changes land through a PR — never a direct push (no `AGENTS.md` section owns the flow — this page is the record).
- Tests first for behaviour changes (red/green is `AGENTS.md` § Code's rule): write the failing test, watch it fail for the right reason, fix, refactor — the red observation stays local; one commit = one verified state: test, fix, green and refactor land together.
- Commit messages name what they touch. History sanctions an area prefix — a domain name (e.g. `tests:`, `memory:`, `cognition:`, `harness:`, `rss:`) — or a Conventional Commit type keyword with optional scope (`chore`, `ci`, `docs`, `feat`, `fix`, `refactor`, `test`, as in `fix(cognition):`). A test-only change appears under either shape; history sanctions both.
- Stage explicit paths, never a bare `git add -A`, `git add .` or `git commit -a` (`AGENTS.md` § Code owns the staging rule); a sweep stages whatever it can see — another session's uncommitted work in your tree, or a nested checkout committed as a gitlink. Read `git status --porcelain` first.
- Merging is governed by `AGENTS.md` § Merging: no agent self-certifies and merges, and a review verdict is admissibility and not permission. Docs-only changes — a term `AGENTS.md` § Merging defines — carry an author-merge path once any review it needs has passed with a verdict covering the head being merged; that path is the owner's standing instruction in `AGENTS.md` § Merging (the author merges the PR itself) — the body says it was docs-only — not self-certification.
- A blind review runs before merge where `AGENTS.md` requires one — a fresh-context reviewer over the diff, checking what tests do not catch: PRD violations, API inconsistencies, interactions between changes. The PR body records whether one is required (`AGENTS.md` § Review loops owns the rule). A verdict names the head it covers: one posted over an earlier head does not cover a later one unless the difference is only non-blocking fixes (`AGENTS.md` § Merging owns that rule).

## Setup and tests

From the repo root — the paths below are relative:

```
uv sync --all-packages --extra dev --extra acp --extra cognition
uv run pytest tests/ packages/*/tests
```

CI runs the suite and gates with ruff; run the same checks before pushing:

```
uv run ruff check .
uv run ruff format --check .
```

Eval-marked tests are skipped in a normal run (tests/conftest.py registers `--run-eval` and skips them with the reason "Needs --run-eval option"). To run them, add `--run-eval` to the pytest invocation — e.g. `uv run pytest tests/test_compaction_quality.py --run-eval`.

They hit the live LLM endpoint agent.yaml names — it may point at a local server or a paid API; check which before firing them. Red CI builds: docs/ci-triage.md.

## Where things live

- `corvidae/` — the main package; `packages/` — the uv workspace members (`--all-packages` covers both).
- `docs/` — design and ops guides. Start with `design.md`, `prd.md` and `trd-core-periphery.md` for architecture; `plugin-guide.md` and `plugin-checklist.md` for extending; `configuration.md` for agent.yaml; `channel-register.md` plus the per-transport `*-ops.md` files for channels; `threat-model.md` and `redaction.md` for safety.
- `AGENTS.md` (repo root) — the canonical conventions this page summarizes: code rules, workflow labels, review loops, merging, issues and pull requests.
- Issue labels: `ready` = owner-accepted, any agent may claim; `claimed` = an agent's requirements-and-plan comment owns it; `needs-decision` = a decision is pending. The full table, PR labels included: `AGENTS.md` § Workflow labels.

## Agent protocol

1. Post your requirements-and-plan comment on the issue and move `ready` → `claimed` in the same step — the claim ritual `AGENTS.md` § Workflow labels owns.
2. Branch and worktree from `main`; tests first for behaviour changes — red locally; test, fix, green and refactor in one commit.
3. Update docs when the change alters documented behaviour.
4. Open a PR referencing the issue (`AGENTS.md` § Issues and pull requests owns the `Closes #NNN` line). Use it on its own line only when the PR satisfies the issue wholly — GitHub then closes it on merge; otherwise use `Refs #N` and close the issue by hand after merge, linking the PR. The body records whether a blind review is required, and says it was docs-only when the author-merge path applies.
5. Answer review feedback on the PR, and let the blind review round run before merge where `AGENTS.md` requires one — `AGENTS.md` § Review loops owns whether one runs, and `AGENTS.md` § Merging puts the pre-merge head confirmation on whoever merges.
6. Once any review it needs has passed with a verdict covering the head, the change is merge-ready and merges by the `AGENTS.md` § Merging path — the owner, or the author for docs-only.
