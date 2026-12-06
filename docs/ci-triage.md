# CI triage

Recipes for telling an environmental CI failure from a real one. AGENTS.md
"Continuous integration" has the rules; this file has the commands.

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
