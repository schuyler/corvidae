# CI triage

Recipes for telling an environmental CI failure from a real one. AGENTS.md
"Continuous integration" has the rules; this file says what CI runs and has
the commands.

## What CI runs

CI (`.github/workflows/tests.yml`) runs four jobs on every push to `main` and
every PR: `base` (`--extra dev --extra acp`; checks that sqlite-vec, the
Discord SDK, `corvidae_cognition` and `corvidae_core_periphery` are absent, then runs everything outside its `--ignore` list),
`full` (every extra; checks sqlite-vec, the Discord
SDK and transport, `emoji` and `corvidae_vision` load, then runs the whole suite), `cognition-fts` (the base job's install plus
`packages/corvidae-cognition` without sqlite-vec; checks it is absent, then runs `tests/cognition/` on the
FTS5 path), and `web-smoke` (the base job's install plus the context panel and a
pinned Playwright and Chromium; runs `tests/test_web/test_web_render_smoke.py` and
`tests/test_context_panel/test_render_smoke.py` and fails
if it skips). It doesn't run the harness or `--run-eval`.

A fifth workflow, `.github/workflows/image.yml`, builds the container image on
PRs whose paths match its filter and publishes it to GHCR from `main` and `v*`
tags. Its build job is read-only and runs once per commit, and only PR runs
cancel each other. Publishing is a separate job that only runs off pull
requests and is serialised per ref in one concurrency group. GitHub keeps one
running and one pending job per group and replaces the pending one when
another queues, so when three pushes to `main` land during one publish, the
middle commit is never published and gets no `sha-<commit>` tag.

## Registry flake

`image` dies in under a minute with a `ghcr.io ... 503` line from a
`COPY --from=` step. Rerun it; do not touch the pin.

## Runner contention

Check these two symptoms before suspecting your diff: the same job failing on
two attempts with *different* signatures (an assertion in a file your diff does
not touch, or a `pytest-timeout` dump with the main thread parked in
`selectors.poll`) while recent `main` pushes are green on that job.

`gh api "repos/<owner>/<repo>/actions/workflows/tests.yml/runs?branch=main"`
gives that history. Ask for the branch: the unfiltered endpoint interleaves
every branch, so a green history read that way can be green on someone else's
work.

## Rerun at one sha

`gh run rerun <run-id> --repo <owner>/<repo> --failed`. Same sha, same job,
tree unchanged, red on one attempt and green on the next: that flip is what
"environmental" means, and it means only that your diff did not cause it. A
failure that repeats at the same sha, or a test that flakes on its own file, is
a real defect and gets an issue, not a rerun.

## Reading job logs

Do not read a step's status out of `gh run view <run-id> --log-failed`. Its
output can lack step attribution or cover only a single step, so a step missing
from it proves neither that it passed nor that it ran. Write what the excerpt
held, and read the step itself with `gh run view <run-id> --job <databaseId> --log`.

The handle is the job's `databaseId`, which
`gh run view <run-id> --json jobs --jq '.jobs[] | {name, databaseId}'` prints
beside its name. Passing the name instead is an HTTP 404.
