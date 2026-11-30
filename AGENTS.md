# Coding conventions

* Package management in this project is done with uv.
* Use red/green test-driven development on this project. A guard test goes red under a mutation of the change rather than on the parent commit (see "Process instructions").
* This project relies on asyncio, so all pytest runs need to employ timeouts to prevent hangs.
* Always log exceptions, pass through, or re-raise -- never swallow exceptions with bare `except Exception: pass`.
* Use idiomatic Python with proper type hinting.
* Comment every block of code with a description of its purpose so that humans can tell what's going on.
* Stage files by path: `git add <path>`. Never `git add -A`, `git add .` or `git commit -a`. Worktrees are checked out beside the main tree, so a sweep stages each one as a gitlink and commits a directory of empty repositories. Read `git status --porcelain` first, then stage what you changed.

# Error handling and messages

A failure has two audiences, and each gets different text from the same exception: a human reading a terminal or a chat reply, and whoever reads the log afterwards.

* Human-facing text says what failed and what to do next, in plain language: `Config error: <detail> — check /etc/corvidae/agent.yaml`. Exception text and tracebacks belong in the log line, which names the exception type, the identifier, and carries the traceback.
* Name the identifier in every message: the path, URL, tool, MCP server, task, channel, record id, config key or field that failed. `Error: search failed` is unfinished; `Search failed for "foo" (QueryError); try a simpler query` is finished.
* State the remedy. When the caller can fix it, say how; when only a retry helps, say so.
* Exhaust the cheap rescue before failing: retry a transient, fall back to a simpler path, skip the corrupt record and return the rest, degrade to a partial result. Then report what was reduced.
* Log every rescue at warning level with the reason it was needed, so a fallback never hides a break. Where a fallback has a known edge, mark it `shortcut: <limit>, <when to upgrade>`.
* On rejected input, name the key, the rejected value, and the accepted values.
* Test the message, not just the raise. Assert that the identifier and the remedy appear; `pytest.raises` alone proves nothing about what the user reads.

# Issues and pull requests

A PR is the unit of work and the issue is where its requirements live, so both are read by someone deciding whether to spend attention on them. An agent-written body is accurate and complete, and completeness is what makes it expensive to read: a reader who sees six paragraphs before the first fact stops reading. Write both in two layers.

**The opener is your judgement, in a few sentences.** Before any detail, one short paragraph -- two to four sentences -- saying what was wrong or missing and what the change does about it, in plain language, with no headings and no bullet list. If the change is visible, a screenshot after the opener says more than a paragraph of description. This paragraph is a promise that the rest is worth reading; it is the only part most readers will read, so it must be written, not generated: if you cannot compress the change into four sentences, you do not yet know what the change is.

**Everything else goes inside `<details><summary>`.** The requirements, the PRD comparison, the implementation plan, what you ran, the failure output, the alternatives you rejected, the follow-ups you left: all of it below the opener, collapsed. The summary names the agent that wrote it, in the form `<summary>Agent details (Alfred)</summary>`, so a reader can tell agent prose from the author's own summary and can go back to that agent with a question. Name the agent rather than the model behind it: a fixed format does not go stale when the model changes under it, and the agent is the party a reader can ask. A human-written PR can use the same shape with their own name, or leave the block out entirely. `<details><summary>` is GitHub Markdown; it renders in issues, PR bodies, comments and reviews, and the order is details-summary -- `<summary>` is the line that summarises, and `<details>` wraps everything else.

```markdown
The poster row drew more avatars than the width it measured could hold, so the
last one was drawn under the forward arrow. It now budgets the count label from
the string it will print.

<details><summary>Agent details (Alfred)</summary>

### What was measured
...
</details>
```

**Same shape for review feedback.** A review comment or verdict opens with the verdict and its one-sentence reason -- `NEEDS-CHANGES -- the budget is real now, but the label is wider than it reserves` -- and puts the probes, the numbers, the file and line references and the suggested patch inside a `<details>`. A blocking finding always gets its reason in the opener, never only in the collapsed part: a reader who expands nothing must still know what is being asked of them.

**The two-layer rule does not license vagueness.** The opener is short because it is selected, not because the detail is thin. Everything a reviewer needs to check the work is still written down, in the detail block, and a body whose detail block is empty has failed this section rather than complied with it.

# Rule of two

An agent with a `rule-of-two` skill in its environment uses it in place of the implementation and review workflow below ("Review loops" and "Process instructions"). The skill's gates stand in for the author's sweep, the blind review and the rounds; the coding conventions, error-handling rules and PR format above still apply. An agent without the skill follows the workflow below.

# Workflow labels

An issue's label says what stage it is in, so an agent looking for work and the owner looking for what waits on them can each find it with one label query instead of reading every thread. Six labels mark the stages. The first two describe the requirements and go on the **issue**: `ready` and `claimed`. The rest describe the change and go on the **PR**: `needs-review`, `needs-revision`, `merge-ready` and `loop-stopped`. An issue or PR carries at most one stage label (`loop-stopped` rides beside `needs-revision`). Whoever moves one to the next stage removes the old label and adds the new one in the same step, because a stale label sends the next reader to the wrong place.

* **`ready`** -- the owner has accepted the requirements, in whatever form they are posted on the issue. The rest is up to the agent: the PRD comparison, the plan and the implementation. Only the owner's acceptance makes an issue `ready`, and the label is the signal that any agent may claim it: an agent does not claim an issue on its own initiative without it. Work the owner hands an agent directly needs no label first. An issue that carries `needs-decision` is never `ready`: a pending decision means the requirements are not settled, so `ready` is added only once the decision is recorded on the issue, and whoever adds it removes `needs-decision` in the same step; whoever adds `needs-decision` to a `ready` issue removes `ready`.
* **`claimed`** -- an agent has posted the requirements and plan comment ("Process instructions") and is working on it. Add it with that comment and remove `ready`. The label is an index, not a lock: the claim belongs to the first agent to post requirements to the issue, so an agent that finds an earlier plan comment than its own withdraws its own. The issue keeps the label until it closes; the PR's labels carry the review stages.
* **`needs-review`** -- the PR is open, the author has swept it ("The author's side"), and it is waiting for a blind review round. The author sets it on the PR on handing over, and again after pushing fixes for a re-review, removing `needs-revision`.
* **`needs-revision`** -- a review round ended `NEEDS-CHANGES`. Either the author is fixing the findings, or "Rounds" has stopped the loop for the owner (a meta-review, or a fourth round ending `NEEDS-CHANGES`), and the author's latest PR comment says which. The author sets it when the verdict lands, removing `needs-review`.
* **`merge-ready`** -- every required review has passed: the loop's end condition in "Rounds" holds, and the change is ready for merge pending owner acceptance. A change the loop exempts reaches it without passing through `needs-review`. The author sets it on the PR, removing whichever stage label the PR carries. It rests on a posted verdict that covers the PR's current head sha, or an earlier head that differs from it only by fixes for non-blocking findings -- except where the loop exempts the change, which needs no verdict: green checks, and a verdict on an older head that differs by anything else, say nothing about the head being merged. The label says the change is admissible; it is not permission to merge ("Merging"). The issue leaves the workflow when the owner merges and it closes. So that the merge closes it, the PR body names the issue with a closing keyword, `Closes #NNN`; a bare `#NNN` in the title or commit message does not close anything. Labels on a merged PR stay as history. Closing leaves the issue's `claimed` in place, so whoever merges removes it from each issue the PR closes in the same step.
* **`loop-stopped`** -- "Rounds" stopped the loop for the owner: a fourth round ended `NEEDS-CHANGES`, or a meta-review took the change to the owner. No further round runs until the owner answers. The author sets it when the stop happens, beside `needs-revision`, and any answer from the owner that resolves the stop clears it -- "merge it", "stop", or "continue" alike.

# Review loops

* **Every non-trivial change gets a review loop before it is merged.** The criterion is whether behaviour, or something a reader or another plugin acts on, could change, not the file type: a config key, a prompt, a documented contract, a docs page readers act on, a one-line code fix and a refactor all count. What can change neither does not (a typo, a broken link, a comment that was wrong about unchanged code), and the PR body says which case it is.
* **The review is blind.** The reviewer gets the diff; the requirement as written -- the issue or the owner's words, never the author's paraphrase; the PR body, as claims to check; the severity rules below, verbatim; any owner rulings, as settled (disagreement goes to the owner and does not change the verdict); and on a re-review, the earlier findings with their outcomes. Nothing else: no reasoning beyond what the PR body states, no argument for or against a finding. It reads the connected code, not only the diff. Use a subagent where the tooling allows. If no issue or owner's words state the requirement, write it on an issue first; never write it into the reviewer's prompt.

## Severity

Findings are rated by consequence, not reachability (PRD principle 12).

* **Critical:** on an input the reviewer names, the change causes a security hole, data loss, a hang or crash, or a wrong result the user sees.
* **Important:**
  * the change deviates from scope in either direction. Too much implementation is as much a deviation as too little (an option nobody asked for, an abstraction with one caller, a config key with no user), and so is a test suite past its use-by: tests that re-prove behaviour another test already proves. Past 3:1 (test lines against the non-test lines changed in the same PR), the reviewer checks for exactly that. **A regression test for the bug being fixed is always in scope.**
  * a test the change adds that no mutation of the change makes fail, or whose claim rests on values neither the test nor the code under test set.
  * a claim the change makes that its own code contradicts: the PR body, or a docstring or doc it writes, says the change does something it does not.
* **Everything else is non-blocking**, including a documentation nit (a doc, docstring or comment the change leaves stale, or one it should have updated and did not) and a path the change adds that no test reaches. Both count as cosmetic, and the author decides whether to fix them.
* **Verdicts:** `SOUND` (no findings), `APPROVE WITH FOLLOW-UPS` (non-blocking findings only), `NEEDS-CHANGES` (a critical or important finding). The verdict opens the review, as "Issues and pull requests" asks.

## The author's side

* **Sweep before you hand it over.** Apply the review's checks to the whole change yourself first. Review is for what you could not see, not a substitute for looking.
* **Show your tests can fail.** The PR body gives, for each new behavioural test, a mutation of the change that makes it fail on the assertion carrying its claim.
* **Drive the real path.** Acceptance tests run the hook order the agent runs, on data shaped the way production writes it. A test that does not says why it is equivalent.
* **Run the full suite before answering a round**, docs-only changes included -- tests read docs too -- and give the count. The exception is a change confined to files no test opens, which may rely on CI's run instead; find what tests open by grepping `tests/` and `packages/*/tests/` for each changed file's basename, since tests often join a path from parts.
* **A fix round ends with evidence, not with a claim.** "Fixed at `<sha>`" is the author's word. Close the round with a cold re-review that says the finding is gone, or with a check in the PR body that fails on the parent commit and passes on the fix. A critical or important finding marked fixed is still open until one of those exists.
* **Fix the class, not the example.** Name the finding's class and fix every instance the change covers; the reviewer's instance is a lower bound.
* **Triage honestly and disclose what you skip.** Fix the findings that land against the requirement. List the ones you skip in the PR body, file a follow-up issue for any that is not cosmetic, and name a skipped critical in the opener. Skip non-blocking findings unless the fix is a line or two: every addition is new surface for the next round.
* **The PR body describes the design that ships**, not the draft and not one an earlier round rejected.

## Rounds

* **Severity sets the verdict; the author's triage ends the loop.** The loop ends when every critical and important finding is fixed or disclosed as skipped, and nothing has changed since the last round except fixes for non-blocking findings.
* **Re-review is cold, never a conversation with the first reviewer.** The new reviewer checks that the fixes landed, marks a finding that comes back as a recurrence, and does not reopen the rest.
* **Meta-review when findings recur.** When a finding recurs or a second round ends `NEEDS-CHANGES`, stop fixing and sweep the whole change for the class behind the findings. Post the diagnosis on the PR -- a flawed design, a flawed remedy, reviewer noise, or scope creep -- and take it to the owner unless the loop is converging.
* **The loop stops after the fourth round.** A fourth round ending `NEEDS-CHANGES` stops it: no fifth round runs until the owner says to continue. A stopped loop needs a meta-review (previous bullet), posted on the PR before it goes to the owner, so the owner decides on a diagnosis and not on a pile of findings. **A stopped loop is flagged: the PR carries `loop-stopped`, and it stays there until the owner says to continue.** A stop recorded only in a comment is invisible on the board, which is how #1141 sat stopped for a day while the owner asked whether anyone was working it -- Schuyler, 2026-11-22.
* **A documentation nit is fixed, and does not open a round.** A prose finding the round rates non-blocking -- a stale doc, docstring or comment, a sentence the change should have updated -- is always fixed rather than triaged away, and the change may go to `merge-ready` at the fix's sha with no further blind round. That is the stated exception to two rules above: *the author decides whether to fix them* and *Skip non-blocking findings unless the fix is a line or two* both yield for prose, which is cheap to fix and expensive to argue about. Nothing else moves: a round whose findings are all prose ends the loop only because non-blocking fixes are what it is allowed to contain, and the four-round stop and `loop-stopped` are untouched. A finding whose text claims behaviour the code does not have is Important, not a nit, and keeps the loop it would otherwise have -- the exemption is for words about words. The author records the fix in a comment naming the finding and the sha. The owner's reason (2026-11-23): "I don't want multiple review rounds that nitpick the docs."
* **The reviewer does not expand scope.** It may name a larger problem it noticed as a one-line follow-up with its own issue; it may not fold that problem in, and the author does not adopt one to be agreeable. Scope grows by a decision recorded on an issue.

## Merging

* **No agent self-certifies and merges.** A finished loop makes a change admissible, not accepted: merging needs the owner's permission, either for that change or as a standing instruction the owner wrote, and the message says which. **A docs-only change does not wait on the owner:** where the change touches nothing but documentation (`docs/`, READMEs, this file's prose) and no test opens a changed file, the author may merge once any review it needs has passed, and the PR body says it was docs-only. A review written under the author's own account is not a second party and never counts as permission. Because agents act under the owner's account, the author field proves nothing: permission is the owner's words in a live session, or a comment the owner points to from one.
* **Check the verdict covers the head you are merging.** Read the PR's last verdict and confirm the sha it names is the PR's current head, or an earlier head that differs from it only by fixes for non-blocking findings. A `NEEDS-CHANGES` followed by the author's "fixed at `<sha>`" and a green run is not a finished loop; merging it is the author self-certifying with extra steps.
* **An emergency merge without the loop** needs the owner's agreement recorded before it happens; it says so at the top of the PR body and is reviewed immediately afterwards, before anything else starts.
* **Say what was reviewed in the PR body:** the rounds it took, any meta-review, and the findings skipped.

# Continuous integration

The test jobs -- `kernel`, `full`, `cognition-fts`, `web-smoke` -- gate every PR and run on a self-hosted runner. `image` gates only PRs whose paths match the filter in `image.yml`, so a docs-only PR sees 4 checks and should not wait for a 5th. A red check is a claim to check, not a verdict to accept.

* Registry flake: `image` dies in under a minute with a `ghcr.io ... 503` line from a `COPY --from=` step. Rerun; do not touch the pin.
* Runner contention, the 2 symptoms to check before your diff: the same job failing on 2 attempts with *different* signatures -- an assertion in a file your diff does not touch, or a `pytest-timeout` dump with the main thread parked in `selectors.poll` -- while recent `main` pushes are green on that job. `gh api "repos/<owner>/<repo>/actions/workflows/tests.yml/runs?branch=main"` gives that history; ask for the branch, because the unfiltered endpoint interleaves every branch -- one 8-item page held runs from 4 of them -- so a green history read that way can be green on someone else's work.
* The instrument is a rerun at one sha: `gh run rerun <run-id> --repo <owner>/<repo> --failed`. Same sha, same job, tree unchanged, red on one attempt and green on the next -- that flip is what "environmental" means, and it means only that your diff did not cause it. A failure that repeats at the same sha, or a test that flakes on its own file, is a real defect and gets an issue, not a rerun.
* No `FAILED` line and no short test summary at all, ending instead in a `+++++++++++ Timeout +++++++++++` stack dump, is a `pytest-timeout` kill (`timeout = 15` in `pyproject.toml`), not a test failure. The kill discards every test that would have run after the hang, so "the rest of the suite passed" is not readable from that log, and neither is the opposite. Take the last frame in our code as the suspect, reproduce it with that one test, and treat the cure as a bounded wait plus an explicit assertion -- `5aea5b89` did exactly that for `test_cli_sigint` (#898). A green rerun of this shape says the hang is intermittent: it does not prove the sha that failed was innocent, and it does not make the next red a different flake.
* The PR gets the evidence, not the conclusion: the job, each attempt's signature, the sha the rerun ran, and what it printed. Do not read a step's status out of `gh run view <run-id> --log-failed`: across 2 failing attempts of the `kernel` job it returned 548 lines with no step attribution at all, then 114 lines covering a single step, so a step missing from that output proves neither that it passed nor that it ran. Write what the excerpt held, and read the step itself with `gh run view <run-id> --job <databaseId> --log` -- the handle is the job's `databaseId`, which `gh run view <run-id> --json jobs --jq '.jobs[] | {name, databaseId}'` prints beside its name; passing the name instead is an HTTP 404.

# Process instructions

* Read `docs/prd.md` before implementing anything. The PRD is the reference for what must be true; issues, plans, design docs and the existing code derive from it.
* Compare what an issue (or plan, or request) asks for against the PRD before implementing. The PRD's opening paragraph "What this document governs" says where it binds and where it leaves behaviour to a plugin. Sort each difference into one of two kinds:
  * **Flag it to the owner and wait** when the issue contradicts or rules out a PRD requirement, omits one, or weakens a principle; or when the PRD is silent about something that is not one plugin's own business: the kernel (anything under `corvidae/`), a hook or other contract that other plugins rely on, or a new transport (who may reach the agent). Don't silently follow either side, and don't treat an issue's older wording as a requirement the PRD has since dropped.
  * **Proceed** when the PRD is silent about behaviour inside one plugin: its tools, config keys, prompts, storage, tuning. List these in the issue comment as "plugin-defined" with the issue as their provenance, and record them in the plugin's docs (`docs/plugin-checklist.md` step 6). If untrusted text can now reach somewhere new or a tool can do something new, the change still needs a `docs/threat-model.md` entry (PRD principle 9).
* If you are solving a GitHub issue, post the requirements, the PRD comparison above, and the implementation plan as a comment on the issue before implementing -- opened with the short summary the section above asks for, with the lists inside one `<details>` block.
* Check @docs/ before your work is complete and make sure the documentation is updated.
* If you are adding or changing a plugin, read `docs/plugin-checklist.md` first. It covers placement (a plugin, not the kernel), the package layout and CI wiring, and the traps that fail silently. `docs/plugin-guide.md` has the depth.
* **The plan comment is the claim.** Before starting on an issue, read its comments and the open PRs that mention it; if someone has claimed it, stop and ask. If it is not `ready` and the owner did not send you to it, it is not yours to start. Otherwise post the plan comment above before writing code -- that comment is what the next agent checks for -- and move the issue from `ready` to `claimed` ("Workflow labels").
* A claim about code, config or runtime state names the command that produced it and the tree it ran against. A worktree, the live checkout and the installed package are three different answers to the same import.
* A new test has to fail before it counts as a test: a test of new or fixed behaviour fails on the parent commit; a guard test, which pins behaviour the change must not break, fails under a mutation of the change. Run it, not only in your head.
* Comment every block with its purpose, as the coding conventions say. `docs/plugin-checklist.md` asks for the shorter "why it is there"; that is a compression of this rule, not a different one, and this file wins.
