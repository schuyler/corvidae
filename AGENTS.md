# Before you start

* Read `docs/kernel-contract.md` before implementing anything. It names the kernel files and is what binds them, and its "Who decides" section says whether a change goes to the owner. The rest of `docs/prd.md` is plugin documentation, which a plugin's maintainer may change; read what it says about the plugin you are touching ("What this document governs").
* Compare what you were asked for against the contract:
  * **Flag it to the owner and wait** when "Who decides" sends the change to the owner.
  * **Proceed** otherwise. List behaviour the PRD is silent about inside one plugin (its tools, config keys, prompts, storage, tuning) as "plugin-defined" in your plan comment and record it in the plugin's docs.
  * Don't treat an issue's older wording as a requirement the PRD has since dropped.
* Adding or changing a plugin: read `docs/plugin-checklist.md` first.
* An agent with a `rule-of-two` skill uses it in place of "The author" and "Rounds" below. "Launching a review", "The reviewer" and "Severity" still govern any review it runs, and everything else in this file applies.

# Code

* Packages are managed with uv. Idiomatic, type-hinted Python.
* Red/green TDD. A test of new or fixed behaviour fails on the parent commit; a guard test fails under a mutation of the change. Run it; don't reason about it.
* pytest has a global `timeout = 15`. A test that needs longer carries `@pytest.mark.timeout(N)`; a `timeout=` argument longer than the test's own limit never fires.
* Never swallow an exception: log it, pass it through, or re-raise. `except Exception: return` with no log line is a bug.
* Stage files by path (`git add <path>`); never `git add -A`, `git add .` or `git commit -a`. Worktrees sit beside the main tree, and a sweep commits them as gitlinks. Read `git status --porcelain` first.
* A claim about code, config or runtime state names the command that produced it and the tree it ran against.

## Least mechanism

Build the simplest thing that meets the requirement. A reviewer rates each of these Important:

* A branch, guard, retry or fallback for a value no real source delivers (see "Severity"). Values from the kernel are what their types say: don't check them for a Mock, a bool posing as an int, NaN, overflow or a non-mapping. Validate where untrusted or operator-written data enters (config, the wire, tool arguments), against the types YAML or the protocol actually yields.
* A `try`/`except` around calls that can't raise on real input. If only a test that injects the fault reaches a handler, delete the handler.
* A public method, hook parameter, table column or config key with no production caller in the same change.
* Product code added to accommodate tests: a guard for a stub, a path for a manager only tests build. Fix the test instead. A product signal that is wrong (it reports done, idle or ready before that is true) is a product defect, not an accommodation: fix it in the product, even when a test is the only thing that noticed.
* Code a comment calls "defensive", "belt and braces" or "not a live path". If it isn't live, delete it.
* A second helper that does what an existing one does. Reuse the existing one.

This doesn't forbid the rescues under "Error messages": those are for failures that happen on real input.

## Comments, docstrings and docs

Comments state a non-obvious constraint or reason. They don't narrate what the code does. Docstrings and docs describe what the code does now.

* No process history in code or tests: review rounds, verdict or finding ids, requirement or plan numbers (`R473.3`, `WP2.7`), dates, "verified against", "previously". An issue number that explains *why* (`(#553)`) is fine.
* No file:line references, and no pointers to documents that don't exist.
* A guarantee in a docstring or doc ("bounded", "always", "one pass suffices", "a config that passes can boot") holds for every input the code accepts, or it isn't written.
* A value derived from a config key reads the configured value, not the key's default.

## Data and schemas

* Adding a column to a table that has already shipped on `main` adds its migration (`add_column_if_missing_sync` or equivalent) in the same change, with a test that opens a database built with the previous schema and writes to it. A table created in the same change needs no migration.
* Dropping or renaming a column, or changing what a table stores, says in the PR what happens to rows already on disk.

## New surface

A new transport, tool, plugin or config key lands, in the same PR, with its `docs/configuration.md` entry, its design or plugin docs, and a `docs/threat-model.md` entry if untrusted text can reach somewhere new or a tool can do something new. Shipped defaults and prompts carry nothing specific to one deployment: no home paths, agent names, or sections of a particular SOUL.md.

## Tests

Test product behaviour. A reviewer rates these Important, because they are not tests of the product:

* tests of test helpers, fixtures, skip machinery or the import ledger's own bookkeeping;
* tests whose literal only restates the file they read. A test that reads two artifacts to catch drift between them (CI extras vs the session hook, for example) is a real test;
* tests that a removed name is gone, or that Python rejects an unknown keyword argument;
* a test that re-proves what another test already proves. Past 3:1 (test lines to non-test lines in the PR), the reviewer looks for these.

For each new behavioural test, the PR body names a mutation of the change that turns it red on the assertion carrying its claim. One mutation per claim is the proof; don't keep hardening a test against hypothetical fabricated constants.

## Error messages

A failure has two readers: a human (terminal or chat) and whoever reads the log.

* Human text says what failed and what to do next, in plain language: `Config error: <detail> — check /etc/corvidae/agent.yaml`. Exception text and tracebacks go in the log line, which names the exception type and identifier and carries the traceback.
* Name the identifier: the path, URL, tool, server, task, channel, record id or config key. On rejected input, name the key, the rejected value and the accepted values.
* State the remedy, or say that only a retry helps.
* Exhaust the cheap rescue first (retry a transient, skip the corrupt record, return a partial result), log it at warning with the reason, and report what was reduced. Mark a known limit `shortcut: <limit>, <when to upgrade>`.
* Test the message: assert the identifier and remedy appear, not just that it raised.

# Docs

Docs are current before work is complete. Usually one or more of: `docs/design.md` (architecture, hooks, schemas), `docs/configuration.md` (every `agent.yaml` key), `docs/plugin-guide.md`, `docs/cognition.md`, `docs/threat-model.md` (anything that changes what untrusted text can reach or what a tool can do), `agent.yaml.example` (new keys, commented out).

# Issues and pull requests

* **Opener:** two to four plain sentences, no headings or bullets: what was wrong or missing, and what the change does. If you can't compress it to four sentences, you don't yet know what the change is. A screenshot helps when the change is visible.
* **Everything else** goes in `<details><summary>Agent details (Name)</summary>` — requirements, PRD comparison, plan, what you ran, failures, rejected alternatives, follow-ups. Name the agent, not the model. The detail block is complete, not thin.
* **Review verdicts take the same shape:** the verdict and its one-sentence reason first (`NEEDS-CHANGES — the label is wider than it reserves`); every blocking finding's reason in the opener; probes and file:line references in the details.
* The PR body closes its issue with `Closes #NNN`.

# Workflow labels

One stage label at a time. Whoever moves an item to the next stage removes the old label and adds the new one in the same step.

| Label | On | Meaning | Set by |
|---|---|---|---|
| `needs-decision` | issue | A decision is pending; never also `ready`. | anyone |
| `ready` | issue | The owner accepted the requirements; any agent may claim it. | owner |
| `claimed` | issue | An agent posted its requirements-and-plan comment. The first plan comment owns the claim. Stays until the issue closes. | agent |
| `needs-review` | PR | Author swept it; waiting for a blind round. | author |
| `needs-revision` | PR | Last round ended `NEEDS-CHANGES`, or the loop stopped for the owner. Removes `needs-review` in the same step. | reviewer |
| `merge-ready` | PR | The loop ended and a verdict covers the head (or the change is exempt). Admissible, not permission to merge. | reviewer, on a clean verdict (`SOUND` or `APPROVE WITH FOLLOW-UPS`) covering the current head; the author, when the loop ends with findings disclosed as skipped, or for a change the loop exempts |
| `loop-stopped` | PR | Beside `needs-revision`: no further round until the owner answers. | author |

* Don't start an issue that isn't `ready` unless the owner sent you to it. Before starting, read its comments and open PRs that mention it; if someone has claimed it, stop and ask.
* Claim by posting the requirements, PRD comparison and plan as an issue comment (opener plus details) before writing code, and move `ready` → `claimed`.
* When a PR carries `needs-revision`, the author's latest PR comment says whether it is being fixed or waiting on the owner.
* Whoever merges removes `claimed` from each issue the PR closes. Labels on a merged PR stay as history.

# Review loops

A change that could alter behaviour, or anything a reader or another plugin acts on (code, config, prompts, documented contracts, docs readers act on), gets a blind review before merge. A typo, a broken link or a comment that was wrong about unchanged code doesn't. The PR body says which.

## The author

* Sweep the change yourself with the reviewer's checklist before handing it over.
* Run the full suite before each round, docs-only changes included, and give the count. A change confined to files no test opens (grep `tests/` and `packages/*/tests/` for each basename) may rely on CI.
* Drive the real path: acceptance tests run the hook order the agent runs, on data shaped the way production writes it, or say why they're equivalent.
* Fix the class, not the example; the reviewer's instance is a lower bound.
* Skip non-blocking findings unless the fix is a line or two: every addition is new surface for the next round. (Prose findings are the exception; see "Rounds".)
* Skip honestly: skipping accepts the rating and defers the fix. List skipped findings in the PR body, file a follow-up issue for any that isn't cosmetic, and name a skipped critical in the opener.
* If you disagree with a critical or important rating, say so on the PR and take it to the owner. You don't overrule a rating yourself.
* Don't adopt a reviewer's larger problem to be agreeable. Scope grows by a decision recorded on an issue.
* A fix round ends with evidence: a cold re-review saying the finding is gone, or a check that fails on the parent and passes on the fix. "Fixed at `<sha>`" is a claim, and a critical or important finding marked fixed stays open until that evidence is in the PR body.
* The PR body describes the design that ships.

## Launching a review

Whoever launches the review (the author or an orchestrating agent) uses a separate agent that didn't write the change, as a subagent where the tooling allows, and gives it only:

* the diff;
* the requirement as written: the issue or the owner's words, never the author's paraphrase. If none states it, write it on an issue first, never into the reviewer's prompt;
* the PR body, as claims to check;
* the "Code" section, "The reviewer" and "Severity", verbatim;
* any owner rulings, as settled. Disagreement goes to the owner and doesn't change the verdict;
* on a re-review, the earlier findings and their outcomes.

No reasoning beyond what the PR body states, and no argument for or against a finding.

## The reviewer

Read the connected code, not only the diff.

Check, in order:

1. **Scope:** does the change do what the requirement asks, no less and no more?
2. **Mechanism:** anything from "Least mechanism"?
3. **Claims:** does the PR body, a docstring, a comment or a doc say something the code doesn't do?
4. **Data:** schema changes carry migrations; rows already on disk are handled.
5. **Tests:** each new test can fail under a mutation and tests product behaviour ("Tests").
6. **Surface:** docs, config and threat-model entries are present; nothing deployment-specific ships.

Each finding gives its severity, the file:line, the concrete input or scenario, and the requirement or rule it breaks. Verify a finding by reading the code or running it before you report it; one you couldn't reproduce says so.

Don't ask for: handling of a value no real source can deliver (see "Severity"); more tests of behaviour already tested; tests of test helpers; rewording of prose that is already true. A larger problem you notice gets a one-line follow-up issue, not a finding.

A re-review is cold: check that the fixes landed, mark a finding that comes back as a recurrence, and don't reopen the rest.

When the thing reviewed is a PR:

* Review only PRs labeled `needs-review`; ask before touching any other.
* Set the outcome label with the verdict: `merge-ready` only on a clean verdict (`SOUND`, `APPROVE WITH FOLLOW-UPS`) covering the current head; a PR that fails review gets `needs-revision` and a verdict comment saying what to fix. Remove the old stage label in the same step.
* Your review counts as the blind round only if you are an agent other than the author and worked only from what "Launching a review" lists. It never counts as the owner's permission to merge; say so in the verdict.
* Record every review and label change on GitHub as soon as it is decided: post the verdict comment and the label change together. A review that is not on the PR did not happen.

## Severity

Rated by consequence, not by how likely the input is (PRD principle 12). A finding needs an input a real source can deliver: config, the wire, tool arguments, data on disk, kernel output. A value only a test can fabricate (a Mock, a type no producer writes) is not an input, so there is nothing to rate.

* **Critical:** on an input you name, the change causes a security hole, data loss, a hang or crash, or a wrong result the user sees.
* **Important:**
  * the change deviates from scope in either direction (too much implementation is a deviation; a regression test for the bug being fixed is always in scope);
  * anything under "Least mechanism", or a non-test under "Tests";
  * a test the change adds that no mutation of the change makes fail, or whose claim rests on values neither the test nor the code under test sets;
  * a claim the change makes (PR body, docstring, doc) that its own code contradicts.
* **Non-blocking:** everything else, including stale prose and a path no test reaches. The author decides whether to fix these, except prose findings, which are always fixed.
* **Verdicts:** `SOUND` (no findings), `APPROVE WITH FOLLOW-UPS` (non-blocking only), `NEEDS-CHANGES` (a critical or important finding).

## Rounds

* The loop ends when every critical and important finding is fixed or disclosed as skipped, and nothing has changed since the last round except fixes for non-blocking findings.
* A non-blocking prose finding is always fixed and doesn't open a round; record the fix in a comment naming the finding and the sha. A finding whose text claims behaviour the code lacks is Important, not prose.
* When a finding recurs or a second round ends `NEEDS-CHANGES`, stop fixing. Sweep the whole change for the class behind the findings and post a diagnosis on the PR — flawed design, flawed remedy, reviewer noise, or scope creep — and take it to the owner unless the loop is converging.
* A fourth round ending `NEEDS-CHANGES` stops the loop. Post the meta-review, set `loop-stopped` beside `needs-revision`, and wait for the owner. Any owner answer that resolves the stop clears the label. Only the owner's words in a live session continue it; a new review doesn't restart it.

## Merging

* No agent self-certifies and merges. Merging needs the owner's permission for that change, or a standing instruction the owner wrote; the merge message says which. Agents act under the owner's account, so the author field proves nothing: permission is the owner's words in a live session, or a comment the owner points to from one.
* Merge only a PR that carries `merge-ready`. Before every merge, quote the PR's current labels and the sha of the verdict that covers its head.
* `merge-ready` is admissibility, not permission: the agent that reviewed a change does not also merge it without the owner's permission for that change.
* A docs-only change (docs/, READMEs, and no test opens a changed file) may be merged by its author once any review it needs has passed, unless "Who decides" in `docs/kernel-contract.md` sends it to the owner; the PR body says it was docs-only.
* Before merging, confirm the last verdict names the PR's current head, or an earlier head that differs only by non-blocking fixes. Green checks say nothing about review.
* An owner instruction such as "merge what passes review" adds to these rules and replaces none of them.
* An emergency merge without the loop needs the owner's agreement recorded first, says so at the top of the PR body, and is reviewed immediately afterwards.
* The PR body says what was reviewed: rounds, any meta-review, skipped findings.

# Continuous integration

The test jobs (`base`, `full`, `cognition-fts`, `web-smoke`) gate every PR on a self-hosted runner; `image` gates only PRs matching its path filter, so a docs-only PR sees 4 checks and shouldn't wait for a 5th. A red check is a claim to check, not a verdict:

* The instrument is a rerun at the same sha. Red then green at one sha means only that your diff didn't cause it. A failure that repeats at one sha, or a test that flakes on its own file, is a defect and gets an issue.
* A log ending in a `+++ Timeout +++` stack dump with no `FAILED` line is a pytest-timeout kill, not a test failure, and hides every test after the hang. A green rerun of this shape says the hang is intermittent; it doesn't prove the failing sha innocent. Reproduce the last frame in our code with that one test, and cure it with a bounded wait plus an explicit assertion.
* Report the evidence (job, each attempt's signature, the sha, what it printed), not the conclusion.

Triage recipes (registry flakes, runner contention, reading job logs with `gh`): `docs/ci-triage.md`.
