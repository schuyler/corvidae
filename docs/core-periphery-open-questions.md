# Core/periphery supplement: open questions, contradictions and gaps

Companion to `docs/prd-core-periphery-supplement.md`. Nothing here is a
requirement. It holds three kinds of business the supplement left
unfinished, kept out of the supplement so the supplement stays a
statement of what is required. Most of it has since been decided (see
"Decisions" below):

- **Contradictions** (§1): places where the supplement, as written,
  disagrees with the base PRD (`docs/prd.md`) without listing the
  disagreement as an amendment in its §4. All nine are resolved.
- **Open questions** (§2): design questions the TRD must answer,
  numbered as the supplement cites them.
- **Gaps and ideas** (§3, §4): problems found in review, and design
  ideas discussed while looking at them. The gaps were decided on
  2026-11-16, except gap 12 (withdrawn); the
  ideas are not decided as written, though the decisions took up
  several of them (§4). The fuller
  drafts of the ideas are in the history of #527's branch,
  `claude/clever-darwin-4b33xi` (commits `b133a2a` through `8d8bce2`).
- **Decisions of the TRD session** (§5): design calls the items above
  left to the TRD, settled by the owner while the TRD was drafted.
- **Decisions on the main channel** (§6): the owner's decisions of
  2026-12-31 to 2027-01-02, which renamed the supplement's central
  context and moved it into the base PRD.

**Terms.** Entries dated before 2026-12-31 stand as they were decided.
In them "the core" is what the documents now call the main channel, and
a "peripheral" or "the periphery" is a transport channel under the
strategy when channel-bound and a subagent when task-bound (§6, M1).

Section numbers like §3.5 refer to the supplement; references to the
base PRD say "base".

**Decisions.** The owner settled the open questions and gaps in a live
session on 2026-11-16. The exceptions are open question 4, decided on
2026-11-07; open question 12 and gap 10, on which the owner had no
opinion and directed the agent to apply its own judgment; and gap 12,
which was withdrawn. Each open question and gap below ends
with a short statement of its outcome. For the items decided that
day, the full record, with the reasoning and what was checked, is in
the owner-decision comments of 2026-11-16 on the item's design issue: #979 (scheduling, paging and forks; two
comments), #980 (periphery and escalation), #981 (trust and
provenance) and #982 (memory, goals and cognition).

The decisions are inputs to the TRD, not requirements. A requirement
in the supplement stands as written until the supplement itself is
edited. On the owner's instruction (2026-11-16) the supplement was
edited in the places review had found its text disagreeing with a
decision here:

- §3.1.3 and §3.3.6 named VRAM, RAM and disk; they now say resident or
  paged out to saved state (questions 1 and 6).
- §3.6.1 listed every open goal and §3.6.5 warned when the block
  passed its bound; the block now leaves out what does not fit, says
  how many, and the warning fires then. Each line also shows the goal's
  state and how long it has been in it (gap 6).
- §3.5.6 forbade the periphery to respond while a fork works its
  channel; it now describes pass-through and lets a turn already in
  flight finish (gap 5).
- §3.2.4 had a rewrite take effect at the next compaction boundary; it
  now stays pending until critique's verdict, and the core's edits are
  allowed by default (gap 7).
- §3.5.7 let a blocking wait last until the join; the strategy now
  ends it past a bound (gap 3).
- §3.1.1 left a user-facing transport for the core open; it now allows
  the CLI as an operator option, off by default (question 8).
- §3.7.1, §3.7.3 and §3.1.10 had consolidation run for every context;
  it no longer runs for a task-bound peripheral (question 17).
- §4 listed a conditional amendment to base §3.3.8 for a compressed
  identity; it is removed, the full identity having been chosen
  (question 9).
- §3.12 had no requirement on internal work; item 2 now states the
  admission seam and the hop count (question 21, gap 1).
- §3.12's implementation note (explanatory) offered a total inbound
  cap across channels; it now says caps are per channel (gap 9). Idea
  2 below still lists the total cap, as it was discussed.

That list is what review noticed, not an audit: the TRD should still
check each decision against the supplement. Explanatory text in the
supplement was brought up to date as well, among it principle 20's
rationale and Appendix A.2 to A.4.

Two decisions are cross-cutting rather than any one item's. Identifiers a plugin owns follow
`<plugin>:<component>:<uid>`, channel ids included (questions 8 and 10).
For a channel, that is the base PRD's `transport:scope` id, with
nothing to reconcile: the strategy's transport plugin is named `core`, and
`<component>:<uid>` is its scope (owner, 2026-11-16). *Since
(2027-01-01):* the plugin is `main` and the main channel's id is the
constant `main:stream`; forks and tasks keep the pattern (§6, M8). It
is not a transport (M20).
And the kernel supplies seams, not verdicts: where an answer needs a
policy, a plugin holds it (question 21, gaps 3 and 4).

## 1. Contradictions with the base PRD

1. **Latency-bound yield.** *Resolved:* the yield stays. The
   strategy's ordering of active queues is a replacement lease order
   (supplement §3.3.7), and base §3.13.7 holds every replacement order
   to the latency bound; a queue past its bound is also reported to the
   core. Original finding:
   supplement §3.3.7 drops base §3.13.5's
   yield at a latency bound between active queues. Base principles 3
   and 13 (and §3.1.16) rely on that yield so upkeep and idle work
   can't be starved by traffic, and the supplement's preamble says
   those principles still bind. On a one-head provider, one chatty
   peripheral could starve consolidation indefinitely.

2. **Who may speak to users.** *Resolved:* principle 21 now states
   outcomes only (exact wording arrives unaltered; everything said on a
   channel reaches its peripheral context), so base principle 14 is
   untouched. Original finding: principle 21 made the periphery own the
   user-facing seam. Base principle 14 and §3.5.9 let any turn speak on
   any channel, the core's included, and framework-generated error and
   status text (base principle 5) is neither the core's nor a
   peripheral's.

3. **Retiring the heartbeat.** *Resolved:* the core takes over the
   heartbeat's role and every base requirement on it, except that its
   idle-started turns are critiqued (supplement §3.1.2). Original
   finding: supplement §3.1.2 retired the heartbeat,
   but base §3.7 Goals has the heartbeat review and retire goals
   (reading retired-goal records so the agent can't re-adopt a purpose
   it concluded), base §3.7 Commitments routes endogenous goal
   candidates to it, and base §3.7 Critique 3 exempts the `heartbeat`
   origin. None of these has a new owner or origin, and the heartbeat's
   latency bound and durable sleep aren't carried over. It is also
   unstated whether idle notifications fire on system idle or per
   channel (base §3.1.16 has both). *Since (2026-12-31):* the base PRD
   has the idle beat land on the main channel, with the heartbeat's own
   channel as the fallback when the main channel is disabled, so the
   supplement no longer amends the base here (§6, M6).

4. **The agent pausing itself.** *Resolved:* the framework must not let
   the agent's own actions leave the core unable to receive work
   (supplement §3.3.7). Original finding: base §3.13.7 guarantees the
   agent can't pause itself into a state no turn can leave. Supplement
   §3.3.7 makes pauses last until the core lifts them, and nothing stops
   the core's own queue being paused.

5. **Detached forks and leases.** *Resolved:* every fork, of either
   kind and blocking or not, shares its parent's lease, as base §3.13.4
   says; a long-lived fork takes a lease of its own only once it no
   longer shares its parent's prefix (supplement §3.5). Original finding:
   supplement §3.5.7 made a detached fork wait for its own lease; base
   §3.13.4 runs a fork under the lease holding its prefix.

6. *Resolved:* the plugin's decisions must be cheap enough for every
   call boundary, how is left open (supplement §3.3.6). Original
   finding: **the slot-management plugin calls no model** (supplement
   §3.3.6); base §3.13.7 allows a replacement scheduler to call one.
   Unlisted narrowing.

7. **Task-bound peripheral tools.** *Resolved:* never more than the
   launcher's tools, and the core may give fewer (supplement §3.2.8,
   listed in §4). Original finding: supplement §3.2.8 gives a task-bound
   peripheral "the tools its task needs"; base §3.5.7 gives a subagent
   the calling channel's tool set minus itself.

8. **Compressed identity.** *Resolved:* identity unity is intent,
   measured by tone continuity; §3.2.5 keeps only the shared-memory
   requirement, §4 softens base principle 14 for this strategy and lists
   the conditional amendment to base §3.3.8. Original finding:
   open question 9 contemplates a compressed identity for peripheries;
   base §3.3.8 says no setting replaces the identity. *Since
   (2026-11-16):* open question 9 settled on the full identity, so the
   conditional amendment was dropped from §4 and base §3.3.8 stands.

9. **Scope of the inbound caps.** *Resolved:* the caps became one
   candidate under a general, all-strategies requirement to guard
   against unbounded CPU, memory and disk use (supplement §3.12).
   Original finding: supplement §0 scopes §3 to the core/periphery
   strategy, but the inbound caps in §3.3.7 are kernel behaviour and §4
   amends base §3.4.8 without scoping. It's unclear whether they hold
   under the base topology too.

## 2. Open questions for the TRD

1. **KV swap policy.** What triggers a page-in/page-out? How much to keep
   in RAM vs disk? Swap costs need measuring before the policy is set.

   *Decided (owner, 2026-11-16):* the simple rule ships. Page a lease in
   when work arrives for its queue or the core directs attention to it;
   page out only at a call boundary, least recently directed first; never
   evict the core's lease except on the core's direction. The tiers are
   slots and saved slot files (question 6). Which KV state survives when
   a fork and its parent share a lease is left to the TRD. Recorded on
   #979.

2. **Escalation detection.** How is the escalation boundary detected and
   calibrated? A.3's rules-plus-confidence design is one candidate; the
   outcome log's miss and false-alarm rates (§3.4.5) are the measure.

   *Decided (owner, 2026-11-16):* the periphery model's own judgment, as
   an `escalate` tool call in its ordinary response. The default prompt
   leans toward over-escalating, because misses are undercounted, and
   the check before the model runs prefers structural rules (an
   attachment, a first-time sender, a message's length) to text
   patterns. Logprob confidence waits for labels to calibrate against.
   Recorded on #980.

3. **System One prompt design.** The initial prompt needs to be written.
   The telegraphic thinking research (Sketch-of-Thought, token budgets)
   will inform it.

   *Decided (owner, 2026-11-16):* an ordinary prompt key and file under
   the existing mechanism (`docs/configuration.md`, "Prompt key
   format"), with the escalation criteria as a key of their own. The
   supplement adds two things to that mechanism: a revision history, and
   a rewrite that applies at a compaction boundary without a restart
   (gap 7 adds the critique condition). The wording stays out of the TRD. Recorded on #980.

4. **Tone continuity test.** Empirical comparison of 4B and 27B outputs
   on the same telegraphic instructions. If the 4B's output is clearly
   "less Lex," the options are: improve the prompt, use a larger
   periphery model (9B), or have the core dictate more replies.

   *Decided (owner, 2026-11-07):* an operator concern, not a framework
   one. The supplement measures rather than requires it (§3.8.2), the
   operator picks the periphery model and judges the seam, and the
   supplement's §4 softens base principle 14 for this strategy to say
   so.

5. **Periphery context size.** How much context does the periphery need?
   If it's small (last few messages + identity files), the KV cache is
   tiny. If it needs the full conversation history, the KV cache grows.

   *Decided (owner, 2026-11-16):* an operator decision. The peripheral
   holds its channel's window, and the per-channel `max_context_tokens`
   already sets its budget. Recorded on #980.

6. **Model server levers.** How the tiers and operations in A.2 map onto
   llama-server's features (A.4), as the slot-management plugin's
   operations (§3.3.6).

   *Decided (owner, 2026-11-16):* `--cache-ram` is off, so the plugin
   controls every placement. A context in a slot is resident, a saved
   slot file is paged out, and a checkpoint is a save that keeps its
   slot. No lever has been exercised on the pinned build; #1009 checks
   them, the router-mode ones in particular, and blocks neither the TRD
   nor the implementation. Recorded on #979.

7. **Channel-to-peripheral mapping.** One peripheral per channel, or can
   a peripheral serve multiple channels?

   *Decided (owner, 2026-11-16):* one peripheral per channel, for now.
   Recorded on #980.

8. **Core channel registration.** The core's transport is the internal
   notification bus (principle 17). Open questions: does the core also
   get a user-facing transport (CLI, a dedicated channel)? What is its
   channel ID? Does it appear in the channel registry alongside the
   peripherals?

   *Decided (owner, 2026-11-16):* the core's channel is
   `core:main:<uid>`, following the identifier pattern
   `<plugin>:<component>:<uid>`. The uid is minted once at first start
   and persisted, because a channel id is a persistence key. The channel
   is registered at startup. Attaching the CLI to it is an operator-only
   option, off by default. The owner accepted the uid rule "for now".
   Recorded on #981.

   *Revisited (owner, 2027-01-01):* the main channel's id is
   `main:stream`, fixed, with no uid. The reason recorded for the uid
   was that a channel id is a persistence key, and a constant is as
   stable as a stored uid without the path that mints or reads one.
   Nothing was on disk under `core:`. Registration at startup and the
   CLI option stand (§6, M8). Recorded on #1535.

9. **Identity files for peripheries.** Full files or compressed version?
   The full files are large; a compressed version would be cheaper but
   might lose nuance.

   *Decided (owner, 2026-11-16):* the full identity. No compressed
   option is built. Recorded on #980.

10. **Long-lived fork mechanics.** §3.5 defines the two kinds of fork,
    the blocking choice, and their outcomes. Open: how a long-lived fork
    maps onto the kernel's existing primitives (its own queue, its rows in
    `message_log` hidden from the parent, the join report as a one-shot
    fork of its window).

    *Decided (owner, 2026-11-16):* a fork is a channel, `core:fork:<uid>`,
    with its own queue and log rows and its parent stored as data. A join
    or abandonment report carries a list of the fork's effects built from
    the log, beside the model's summary. The TRD says which per-channel
    machinery runs on fork channels. Recorded on #979.

    *Revisited (owner, 2027-01-01):* the id is `main:fork:<uid>` (§6,
    M8). The rest stands.

11. **Failure modes.** What happens when the periphery fails to
    escalate, escalates unnecessarily, the core is busy, a peripheral's
    context is corrupted, or a fork produces a bad outcome?

    *Decided (owner, 2026-11-16):* the provisional list on #980 is the
    harness probe list, with three fixes. The core's queue gets a default
    latency bound, so a waiting escalation can be reported overdue. A
    corrupted context's saved file is discarded and the context
    prefills from the log, with no "safe mode". A case is added for a core model that cannot be reached:
    the periphery tells the user and the escalation stays queued.
    Recorded on #980.

12. **In-process message provenance.** How do we attest that a
    notification came from a specific plugin, not from a compromised
    context? Complementary to the source-channel trust boundary.
    Deferred to post-architecture-redesign.

    *Decided (2026-11-16, by the agent's judgment at the owner's direction):*
    cryptographic provenance stays deferred (#507). Inside one process,
    a notification's origin, in both `source` and
    `annotations["origin"]`, is set by plugin code and never taken from
    a tool argument. Work a tool creates on the model's behalf gets an
    origin that says so, and that origin is never exempt from critique.
    #814 is a prerequisite for the strategy. Recorded on #981.

13. **Editor sessions and the core.** Should an editor session reach the
    daemon's core as a peripheral? That needs communication between
    processes, which the base PRD does not provide.

    *Decided (owner, 2026-11-16):* no, for the first TRD. The intended
    direction is a pass-through peripheral for the editor (gap 5). That
    needs `corvidae acp` to become a relay to the daemon, which is a base
    PRD change outside this strategy. Recorded on #981.

14. **Overlap between core and peripheral memories.** Each context
    consolidates its own window (§3.7.1), so a peripheral exchange and
    the core's decision about it are consolidated separately. Do the two
    yield near-duplicate memories that base PRD §3.7 Memory's merge
    would fold together? Two separate memories are the default; the
    expectation is that they will not overlap much, since core
    consolidation is slower and covers more conceptual and temporal
    ground than peripheral consolidation. Measure before changing that
    default.

    *Decided (owner, 2026-11-16):* two memories stay the default. The
    measure is co-retrieval, how often both records of one exchange come
    back together, not the merge rate. Recorded on #982.

15. **Safe mode.** What safe mode covers beyond skipping cache restore
    (A.4), and when it applies: after a model or template change, a crash
    loop, or a cache suspected of being stale.

    *Decided (owner, 2026-11-16):* no mode. Every saved slot file carries
    a stamp (model, chat template, server build, compaction boundary) and
    is restored only on a match. Otherwise it is discarded with a warning
    and its context prefills from the log: fail soft but loud. One
    operator switch skips all restores, and the existing crash-loop boot
    also starts cold. Recorded on #979.

16. **Consolidation trigger criteria.** §3.7.1 names consolidation as a
    cognition all contexts perform, but the operational rule for "when
    does a raw log entry become narrative memory" is unspecified. Is it
    time-based (end of session), count-based (N messages), or
    signal-based (a compaction boundary, an idle period)? The dream
    plugin currently runs on a timer; the TRD needs to decide whether
    that's the right trigger or whether consolidation should be
    event-driven.

    *Decided (owner, 2026-11-16):* keep the memory plugin's three
    triggers (end of a turn, compaction, channel idle), with idle
    consolidation as upkeep under the lease rules. The dream plugin this
    question mentions has been removed. Recorded on #982.

    *Amended (owner, 2026-11-16):* peripheral channels gain a fourth
    trigger, the age of the oldest un-consolidated message (§5, D3).

17. **Peripheral state lifecycle.** Channel-bound peripherals have
    persistent conversation history; task-bound peripherals are
    ephemeral (§3.2.9). But what about the peripheral's *plugin state*
    (memory writes, goal updates, KV cache entries) when the peripheral
    is paged out or discarded? Is the peripheral's state owned by the
    peripheral or by the core? If the core owns it, the periphery is
    purely a cognitive mode with no persistent identity of its own. If
    the periphery owns it, discarding a task-bound peripheral must
    clean up its state explicitly.

    *Decided (owner, 2026-11-16):* a channel-bound peripheral has no
    state of its own. A task-bound one writes no memory or goals, and
    discarding it removes its context and saved slot files, not its log
    rows. Recorded on #980.

18. **Instruction fidelity.** §3.1.8 says the core sends telegraphic
    instructions and the periphery expands them. How is fidelity
    verified? If the periphery misexpands an instruction (wrong tone,
    missing a constraint, adding content the core didn't intend), who
    catches it? Options: (a) the core reads the periphery's output
    before it's sent (adds a round-trip), (b) the critique plugin
    checks periphery outputs post-hoc, (c) trust the periphery and
    rely on user feedback. The TRD needs to pick a default and specify
    when the override (core reads before send) is warranted.

    *Decided (owner, 2026-11-16):* critique reviews afterwards, and the
    core supplies exact wording when precision matters. Reading before
    sending is not built. A failed expansion notifies the core, and which
    model critiques is the operator's choice. Recorded on #980.

19. **Escalation summary format.** §3.4.3 says escalation carries a
    summary to the core. What is the shape of that summary? Free text,
    structured fields (message type, confidence, key entities), or both?
    The format determines how much context the core gets without paging
    the peripheral in. A too-thin summary forces page-ins; a too-thick
    summary defeats the purpose of the periphery filtering.

    *Decided (owner, 2026-11-16):* a framework-stamped envelope plus a
    capped summary. A short triggering message is included verbatim, and
    the reason tag is an argument of the `escalate` tool call. Recorded
    on #980.

20. **Empty goal block behavior.** §3.6.4 says the goal block is the
    core's answer to "what should I be doing?" during idle. What
    happens when the goal block is empty (no open goals)? Does the core
    do nothing, generate its own goals, or signal to the operator that
    it's idle? The current system has the heartbeat prompt "what should
    I do?" which is explicitly rejected here; the TRD needs a
    replacement behavior for the no-goals case.

    *Decided (owner, 2026-11-16):* the core has an idle prompt, an
    ordinary prompt key, and the strategy subsumes the heartbeat module.
    The default prompt requires an outcome for the goal at the front of
    the queue. Whether a core with no goals rests or sets new ones is the
    operator's choice of prompt. This reverses the rejection described
    above. Recorded on #982.

    *Amended (owner, 2026-12-31):* the idle beat is
    the main channel's, in a base install too, and the heartbeat plugin
    stays as the fallback for an install that disabled the main channel
    (§6, M5 and M6).

21. **Bounding internal work in the write-ahead log.** The inbound caps
    §3.12 names as candidates bound transport messages, but tool
    results, task completions, notes and escalations are never dropped
    and so are not capped. A runaway producer (a fork or task loop that
    keeps generating work) could still grow the log. Should internal
    items have a hard cap too, and if so, what does refusal mean for the
    producer?

    *Decided (owner, 2026-11-16):* yes, with a ceiling on the log and a
    hop count. A plugin gives the verdict through a new admission hook
    for internal work; the kernel decides nothing. Work that is starting
    may be refused, and a result that is arriving never is. Recorded on
    #979.

## 3. Gaps found in review

1. **Loops between the core and peripherals.** Nothing bounds a cycle of
   core, instruction, periphery, escalation, core. Base `max_turns`
   resets on any item that starts a new trace (base §3.1.3), and the
   supplement doesn't say whether escalations and instructions start
   one. The same question decides which origin a turn on a new link
   carries, and so whether critique judges it (base §3.7 Critique 3).

   *Decided (owner, 2026-11-16):* each link starts a fresh trace and
   turn budget and carries a chain id. The hop count bounds the chain.
   Each link has an origin of its own, which critique does not exempt.
   Recorded on #980.

2. **Trust passing through the core** (base principle 9). An
   instruction written after the core read an untrusted escalation has
   no trust rule; nor do fork reports, task-bound peripheral results,
   or memories consolidated from the core's own window (whose channel
   has no participants for the trust plugin to judge). An escalation
   summary takes the trust of the message that triggered it, which an
   attacker can sidestep by waiting one turn.

   *Decided (owner, 2026-11-07):* supplement §3.4.7 states the outcome:
   each of these carries a trust level no higher than the lowest-trust
   content it was written from, stamped by the framework, with
   lowest-in-window since the last compaction as the fallback.

   *Decided for the mechanism (owner, 2026-11-16):* the fallback rule
   alone. The instruct tool takes no citation, since the model would
   choose it. Nothing is built until the trust plugin exists (#138).
   Recorded on #981.

3. **Fork lifecycle.** When a long-lived fork counts as done; what
   happens to items queued for it but unhandled at join or abandonment;
   who can end a detached fork; where a task's result goes if it
   arrives after its fork has joined; what stops a yield-mode fork
   keeping the core paused.

   *Decided (owner, 2026-11-16):* leftovers and late results go to the
   parent. A blocking wait has a bound held by the strategy, and past it
   the fork becomes non-blocking. An idle fork is reported to the core,
   not joined silently. Recorded on #979.

4. **Restarts.** What happens to an active fork, a running task-bound
   peripheral, and pause state across a restart (base §3.4.8).

   *Decided (owner, 2026-11-16):* forks replay like channels. The
   strategy plugin persists its stops and re-applies them at startup,
   with a warning naming each. On a graceful shutdown the slot manager
   saves resident contexts and restores each when it is next granted a
   slot. Recorded on #979.

5. **Working a channel in a fork** (§3.5.6). Whether the channel's
   inbound messages go to the fork, and what happens to a periphery
   turn already in flight when the fork takes over.

   *Decided (owner, 2026-11-16):* the channel becomes pass-through while
   the core is in control. It records what arrives, does not respond,
   and hands a copy to the fork, which replies through the exact-wording
   path. A periphery turn already in flight finishes. Recorded on #979.

6. **Goal block.** Listing every goal (§3.6.1) can conflict with the
   size bound (§3.6.5). "Commitment floor" collided with the base PRD's
   Commitment records, which are a different thing; the supplement no
   longer uses the term.

   *Decided (owner, 2026-11-16):* one line per goal, showing its state
   and how long it has been in it. Past the bound, the highest-priority
   lines and "and K more". Recorded on #982.

7. **Judgment-prompt rewrites.** Whether critique gates a rewrite or
   reviews it afterwards (base critique only reviews afterwards);
   whether the prompt can include the identity; one per peripheral or
   shared. Because the core's window usually holds untrusted text, a
   rewrite is a standing injection path into every peripheral; locking
   rewrites by default is one answer.

   *Decided (owner, 2026-11-16):* rewrites are on by default and
   lockable. A rewrite is pending until the peripheral's next compaction
   boundary and is applied only with a critique verdict that is not bad.
   One prompt per peripheral. Recorded on #982.

8. **Miss labelling** (§3.4.5) reads two ways: the listed sources are
   the only ones allowed, or each must produce a label.

   *Decided (owner, 2026-11-16):* each listed source labels when it
   fires, and the list is not exclusive. Recorded on #980.

9. **Operator lockout.** Non-lapsing pauses plus the total inbound cap
   can fill the cap with held messages and reject everyone's messages,
   the operator's included.

   *Decided (owner, 2026-11-16):* no bypass by sender. Inbound caps are
   per channel only, and the operator's guarantee is the out-of-band
   resume of §3.3.7. Recorded on #979.

10. **Notification provenance.** `on_notify` takes a caller-supplied
    `source` string (`corvidae/hooks.py`), so today a model can't choose
    a notification's origin only because no tool passes one through.
    Critique's exemption by origin is meant to be "unbypassable by tool
    use" (base §3.7 Critique 3).

    *Decided (2026-11-16, by the agent's judgment at the owner's direction):*
    as open question 12. Recorded on #981.

11. **Requirements on model-written content.** Some requirements bind
    what a model writes ("same values", an escalation "with its
    context", a join report that "covers" what the fork did), which no
    code can guarantee.

    *Decided (owner, 2026-11-16):* each becomes a framework obligation
    plus a measurement. Recorded on #982.

12. **#364's acceptance test assumed critique blocks.** *Withdrawn.*
    The finding asked #364's one-head test to treat critique's blocking
    as a default and add a non-blocking case. #364 builds no per-stage
    blocking switch and no non-blocking mode (owner, ruling 3 on #364,
    2026-11-15), and critique is non-blocking while sharing its parent's
    lease (supplement §3.5), so there is nothing to add to #364's test.

## 4. Ideas discussed

The text below is as it was discussed, before the decisions of
2026-11-16. Those took up idea 1 (gap 1 and question 21), the
per-channel capacity and the log ceiling in idea 2 but not its total
cap (gap 9, question 21), idea 4
as a recommendation without a ruling (question 12), and idea 5's rule
(gap 2).

1. **A hop count for loops** (gap 1). Each item that crosses between
   contexts carries a count one lower than the item that caused it,
   stored with the item so restarts don't reset it. Every item a turn
   causes would need to carry the turn's count, not just crossings, or
   task completions and notices reset it; only clock-driven items start
   at the maximum. At zero, cross-context sends are suppressed and the
   user gets a status reply.

2. **Resource limits** (candidates under supplement §3.12). A per-
   channel inbound capacity with rejection at the gate (the owner's
   earlier decision, now an implementation note); a total inbound cap
   across channels; a ceiling on the write-ahead log that stops new
   chains starting while running ones drain; a per-response tool-call
   cap; larger turn budgets for forks and task peripherals.

3. **Provider rate limits.** Declared per profile (requests, input and
   output tokens per window), with optional shared limit groups for
   profiles on one key; waiting calls ordered by latency class; waits
   on 429s metered. Base §3.13 defers this to #296.

4. **Notification source.** The framework lets model output choose a
   notification's destination and content through tool arguments, but
   never its source or origin, which the creating plugin sets from its
   own code. An HMAC with an internal secret adds nothing inside one
   process; it helps across a process boundary (open question 13) or
   for storage treated as tamperable.

5. **Instruction trust.** An instruction carries no more trust than the
   least-trusted content in the core's window, and a low-trust one is
   quarantined as a low-trust note is. Likely to make many instructions
   low-trust; per-row provenance would be finer but needs the core to
   cite its sources.

## 5. Decisions of the TRD session (2026-11-16)

While `docs/trd-core-periphery.md` was drafted, the agent listed the
design calls the items above had left to the TRD, proposed an answer to
each, and the owner accepted the proposals in the live session ("I
accept your proposals"; then, for the second set, "I will adopt your
judgment on all counts"). They are recorded here because no issue holds
them. The TRD cites them by the labels below and gives each its
mechanism. *Since (2027-01-01):* a strategy phase's mechanism is
specified in the issue that builds it (#1540). The owner can overturn
any of them.

**Unaddressed by the earlier record (C).**

- **C1. Strategy selection.** The kernel has no concept of a strategy.
  A strategy is a distribution of plugins that does nothing without its
  config block. A peripheral is the existing per-channel agent loop
  with settings the strategy supplies. Startup aborts if the strategy
  is configured and the heartbeat plugin is loaded. *Since
  (2026-12-31):* the abort is gone (§6, M6).
- **C2. Links and the base PRD.** Gap 1's decision (a fresh budget and
  an origin of its own for each link) contradicted base §3.1.3 and
  §3.5.10. The owner accepted an amendment, now in the supplement's §4.
  `escalate` and `instruct` are the strategy's own tools, not built on
  `notify_other_channel`, whose sends pass the admission seam so one
  count sees every crossing. Critique's eligibility has to change, or
  every new origin is exempt.
- **C3. Task-bound peripherals.** They are the existing `subagent`
  tool, extended with a narrowing `tools` argument, appended prompt
  text and log rows. The `tools` argument exists under every topology.
- **C4. Revision history.** An append-only table in `sessions.db`. The
  live criteria text stays in a file, written when a revision is
  applied.
- **C5. Bounding rewrites.** The core writes only a per-channel
  override of the criteria. The operator can freeze all channels or
  listed ones, and cap the text's length.
- **C6. #366.** A stop never lapses; a deferral is the pause that does.
  Stop and resume are enough for the phases before the slot manager,
  which needs #366's order hook.

**Left to the TRD by the earlier record (A).**

- **A1. KV state under a shared lease.** Paging saves what the slot
  holds, which is the last caller's sequence. The other context reuses
  the common prefix.
- **A2. A fork's own lease key.** Its channel id.
- **A3. Machinery on fork channels.** Log rows, compaction, critique
  and memory retrieval run. Consolidation and idle-started turns do
  not, and a fork is not in `list_channels`.
- **A4. The §3.5.4 checkpoint.** A position in the log: the parent
  channel and its row id at the fork point. A saved slot file is an
  optimisation on top of it.
- **A5. The operator's resume.** A subcommand that writes a request to
  `sessions.db`, which the strategy applies on a timer.
- **A6. Editor sessions.** The strategy does nothing under
  `corvidae acp`.
- **A7. The admission seam.** A veto hook, `should_start_work`, whose
  refusal carries the limit and the remedy.
- **A8. Slot pinning.** The first build pages only on a provider
  declared with one head.
- **A9. Exact wording.** It is base §3.5.9's send. An instruction is a
  notification on the peripheral's queue.
- **A10. Limits.** One plugin holds the per-channel inbound cap, the
  ceiling on waiting work and the hop count. No per-response tool-call
  cap is built.
- **A11. The audit** this document's "Decisions" paragraph asks for is
  the TRD's table of requirements to sections. *Since (2027-01-01):*
  the TRD has no such table (#1540).

**Defaults (B).** Every number the decisions left open ships as a
commented best guess in operator config (base principle 7), listed in
the TRD's configuration section. *Since (2027-01-01):* that section
lists the main channel's keys; a strategy key's default is specified in
the issue that builds it (#1540).

**Prerequisites the earlier record did not list.** #318 (the
write-ahead log), #234 (speaking on any channel), #235 (reading another
channel) and #365 (latency bounds) are open, and the strategy stands on
each. The owner accepted the first three as prerequisites in session;
#365 was found afterwards, while drafting. #366 (the order hook) is
unlisted too and is C6's subject.

**Kernel contracts.** The owner approved the TRD's kernel changes K2 to
K6, K8 and K9 in session on 2026-11-16 ("I approve K2–K6, K8 and K9").
K1 and K7 follow A7 and C3.

**After the TRD merged (2026-11-16).** Four more decisions, taken in
the live session that merged the draft.

- **D1. The slot manager is deferred.** TRD phase 6 is not on the path
  for now: "the current arrangement with llama CPP and its
  cache ram setting will handle workloads adequately for now. The main
  piece is having a central dispatcher that can maintain a common
  awareness between different channels." The owner named phase 6;
  phase 7 needs it and waits with it, which is the agent's inference.
- **D2. Bounded awareness.** The core learns what peripherals handled
  themselves through their memories: "Frequent and relatively cheap
  consolidations on the periphery, so that what the core sees is
  essentially a bounded eventual consistency." The memories are
  delivered at the tail of the core's window ("tail delivery of
  course"), with no turn started. Supplement §3.1.13.
- **D3. The bound is a time.** "I think a time bound would be more
  relevant because I think a content bound would be redundant with a
  peripheral instruction to bump complex topics upstairs." This adds a
  fourth consolidation trigger for peripheral channels and so amends
  the decision on question 16, which kept three. Supplement §3.7.4.
- **D4. K2's rule for forks.** "I approve the K2 extension." For a
  channel that names a profile, a stage the operator has not mapped
  forks on that channel's profile, so a peripheral's consolidation and
  critique run on the model that holds its window. A kernel contract.

**The TRD is accepted (2026-11-17).** In a live session, after #1021's
seventh review round: "I approve completing 1021 and accepting the
TRD". Conformance to the supplement is checked from then. The items in
TRD §15.1 stay open for the owner.

## 6. Decisions on the main channel (2026-12-31 to 2027-01-02)

The supplement presented the agent's single deliberative context as
part of an optional strategy and called it "the core". In live sessions
on 2026-12-31 and 2027-01-01 the owner reframed it as the main channel.
#1535 holds the record with its reasoning; the labels below are its
item numbers, and the TRD cites them.
The owner can overturn any of them.

- **M1. Name.** "The main channel" replaces "the core". "Peripherals"
  become plain channels, described by how they relate to the main
  channel. "Core/periphery" names only the optional strategy
  (escalation, forks, slot paging).
- **M2. "Foreground turn" replaces "main turn"**, which would have
  collided with "main channel" (#1537).
- **M3. Where it lives.** The idea is a principle in the base PRD,
  beside pluggability. The mechanism stays a replaceable plugin. The
  supplement describes one strategy.
- **M4. Default.** A stock install comes up with a main channel.
  Opting out is `plugins.disabled: [main]`.
- **M5. Packaging.** A workspace package, `corvidae-main`, holds the
  main channel plugin (the channel, the idle beat, observables) and is
  listed in the root `dependencies`, as the transports are.
  `packages/corvidae-core-periphery` keeps the strategy and `limits`,
  and stays an extra. The idle-trigger module shared with the heartbeat
  lives in the base package, because cognition is an extra and nothing
  under `corvidae/` may import it. Goals and memory sections reach the
  idle beat through a hook (#1080). *Since (2027-01-01):* the main
  channel's beat has no goals section (M19).
- **M6. Heartbeat.** When a main channel exists, the idle beat lands
  there. `internal:heartbeat` is the fallback for installs that
  disabled the main channel. C1's startup abort goes: with the main
  channel on by default it would stop a stock install from booting.
- **M7. Continuous mode** is an option; idle pacing stays the default.
  It is the idle beat with a different pacing rule, not a second
  mechanism. Each turn ends by naming its next wake: now, a time, or an
  event (a task finishing, a message arriving). The framework adds a
  budget cap and nothing else; there is no "rest" concept. Self-started
  turns must give way to a waiting chat channel, so it waits for #365
  and runs in its agency class.
- **M8. Channel ids.** `main:stream` for the main channel, fixed, with
  no uid; `main:fork:<uid>` and `main:task:<uid>` for forks and tasks.
  This revisits open questions 8 and 10. `cp_state` leaves TRD phase 2;
  its other tenant, `digest_memory_id`, arrives in phase 3.
- **M9. Channel defaults stay absolute.** Transport channels keep
  their defaults and remain full agents; the strategy layers its own
  through TRD K3. Writing base defaults relative to the main channel
  was rejected: channels would stop standing alone, unset keys would
  change meaning on upgrade, and thin defaults only make sense when the
  optional strategy is loaded.
- **M10. A base install, with no strategy loaded.** The main channel
  knows and can act; the strategy adds channels that defer to it.
  Awareness is the digest of TRD §10.5, reach is base §3.5.9 (#234),
  and its own turn is the idle beat. The known weak point is that the
  digest is built from memories, and memory is in the cognition extra,
  so a base install without cognition has reach and the idle turn but
  no awareness.
- **M11. Config block.** The main channel's keys are a top-level
  `main:` block, named for the plugin, with the key names TRD §12 had
  under `core_periphery.core`.
- **M12. Two keys stay with the strategy.** `error_threshold` and
  `request_poll` remain under `core_periphery:`, because the strategy
  package reads them. The strategy counts the main channel's failed
  turns from the failed-turn metric (TRD K10). Each key sits with the
  package that reads it.

M13 to M19 were decided in session on 2027-01-01, after the first
review of the document pass. They are items 13 to 19 of #1535, in a
later comment on it.

- **M13. The idle beat is asleep by default.** *Decided (owner,
  2027-01-01):* the main channel's idle beat is asleep until
  `main.idle_after` is set, so a stock install starts no idle turn.
- **M14. No config block.** *Decided (owner, 2027-01-01):* the main
  channel exists with no config block and is opted out by
  `plugins.disabled: [main]`. "We are reframing Corvidae around the
  existence of the main channel (even if it is pluggable)."
- **M15. Base principle 5.** *Decided (owner, 2027-01-01):* the
  sentence "A plugin with no config block is silent" is removed from
  base principle 5. Base §3.2 item 1 ("No config block: inert") stands
  for transports, with the main channel's plugin as its exception.
  *Since (2027-01-02):* the main channel's plugin is not a transport,
  and item 1 has no exception (M20).
- **M16. Goals outside the beat.** *Decided (owner, 2027-01-01):* the
  base decision "Goals enter the window only in the heartbeat's beat"
  is removed, and "and in no other turn" is cut from base §3.7 Goals.
  The base PRD does not forbid goals elsewhere in the window.
- **M17. The goal block in a base install.** *Decided (owner,
  2027-01-01):* with the goals plugin loaded, the main channel carries
  the pinned goal block in a base install. It stays in TRD phase 2
  (#1064).
- **M18. Anomaly notices wake the main channel.** *Decided (owner,
  2027-01-01):* `main`'s anomaly notices start a turn on the main
  channel by default, in a stock install with no config. M13 is about
  the idle turn only.
- **M19. Goals in the beat.** *Decided (owner, 2027-01-01):* on the
  main channel, open goals are in the pinned goal block and the idle
  beat carries no goals section. Base §3.7 Goals'
  capped list in the beat applies to the fallback heartbeat, for
  installs that disabled the main channel.

M20 was decided in session on 2027-01-02, after the fourth review of
the document pass. It is item 20 of #1535.

- **M20. The main channel's plugin is not a transport.** *Decided
  (owner, 2027-01-02):* "No, it's a channel but it doesn't transport
  anywhere." `main` is an ordinary plugin that registers `main:stream`.
  No transport owns that channel, `main:fork:<uid>` or
  `main:task:<uid>` unless the CLI is attached to it, and the CLI
  attaches to the main channel as built (#1059). This replaces the clause of item 5 that made the plugin a
  transport; M5's packaging stands.

**Inferred by the agent, not decided.** With `main` loaded, an existing
`heartbeat:` block stops beating, and `heartbeat` logs a warning naming
its block and the `main:` keys to move to. This is read from M6 and
M13.

**Not decided.** How a turn names its next wake in continuous mode, and
the unit of the budget cap. Whether base awareness should exist without
cognition: M10's weak point is accepted as stated, not solved. TRD
§15.1 lists these with what the document pass found the decisions do
not settle.
