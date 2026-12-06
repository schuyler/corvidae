# Corvidae: product requirements

What corvidae is for, what it must do, and what it has decided not to do.
This document defines requirements: what must be true, and why. It is not
a record of what the tree does now, and it never says what is or isn't
built. When the tree and this document disagree, either the tree is wrong
and a GitHub issue tracks the gap, or the requirement is wrong and the fix
is an edit to this document, reviewed like code. This document is the
reference for the rest of the project: design docs, plans and code derive
from it, and it cites none of them. It cites only external references (the
Persyn BOOTSTRAP specification, the GitHub issues and operator directives
that record decisions) and the threat model it requires (principle 9).

**What this document governs.** Every principle in §2 and every
requirement in §3 binds, including those about a particular plugin,
transport or tool. Where this document speaks about a plugin, the plugin
meets it. Where it is silent, the plugin defines its own behaviour (its
tools, config keys, prompts, storage and tuning) in its own documentation
and tests, and that silence is neither a prohibition nor a gap this
document must fill. The freedom ends where a plugin would contradict a
requirement or weaken a principle, need a change to the kernel (principle
1), change a contract other plugins rely on (a hook's semantics, the
transport contract in §3.2), or change who may reach the agent, as a new
transport does (principle 9). Those go to the owner, who decides whether
this document changes. A plugin that lets untrusted text reach somewhere
new or a tool do something new records it in the threat model (principle
9) whether or not this document mentions the plugin.

`docs/prd-core-periphery-supplement.md` is part of this document for
deployments that run the core/periphery strategy. It is accepted as the
target, and conformance is checked from the owner's acceptance of its
technical reference document (TRD), `docs/trd-core-periphery.md`, on
2026-11-17. It adds principles 17–21 and amends, for those
deployments, the principles and requirements its §4 lists; its §0 says
how its requirements read.

## 1. What it is

Corvidae is a personal agent daemon: one Python asyncio process on one
machine that connects a local LLM to the chat surfaces its operator already
uses (IRC, Signal, Discord, a browser page, a terminal, an editor over ACP),
runs a tool-calling loop, and remembers.

Its purpose, in priority order. First, corvidae is a minimal, pluggable
testbed for developing agentic behavioural and cognitive techniques, for an
agent that can be autonomous and self-directed, is one actor across all its
channels, and whose life continues between messages: it consolidates,
revisits, and, with agency plugins loaded, acts on its own initiative. The
kernel stays minimal so those mechanisms can be swapped and measured
(principle 6). Second, it is a harness robust to its stated threat model
(`docs/threat-model.md`). When the two pull apart, flexibility for
experimentation wins and the threat model records the cost.

It serves one operator. Three deployment shapes define the requirements:

- **A harness instance** ("Buster"): minimal profile, local IRC, a standing
  llama-server, scripted probes with mechanical pass criteria.
- **A personal instance** ("Lex"): a strict-template model (Swift-1.5, a
  Qwen 3.8 fine-tune) on a single-KV-slot llama-server router, Signal as the
  primary transport, running unattended for weeks. The strict-template
  and Signal requirements below come from this one, and every requirement
  must hold on its single slot.
- **An editor session**: corvidae as an ACP agent spawned by bb or Zed,
  one subprocess per editor connection, sharing the runtime with the daemon.

It is not multi-tenant, not distributed, not sandboxed, not published on
PyPI, and not stable. Interfaces change without notice, and that warning
is load-bearing: renamed hooks get no compatibility aliases.

## 2. Principles

Every requirement in §3 is filtered through these. A change that violates
one is a bug even if its tests pass.

1. **Every capability is an optional plugin.** The kernel is the agent
   loop, the queues, the context window, channels, hooks, tools, the LLM
   client, the task queue, the clock, and persistence. Everything else loads
   from an entry point, can be disabled by name in the config or replaced
   by an installed subclass the config names, declares every dependency on
   another plugin (marking one it works without as optional), so no
   plugin's behaviour changes silently when another is absent, and
   documents what the system does without it. The cognition plugins
   (memory, retention, the funnel's admission policy, appraisal, critique,
   outcome log, memory tools, goals, trust, sensitivity) are a second distribution behind an
   optional install; the kernel installs, boots, and passes its tests
   without them and without the vector extension. Heavy third-party clients
   that only one transport needs are optional installs too (the ACP and
   Discord client libraries). A reader of the README can tell what they get
   without the optional installs. Plugins load once at startup from entry
   points; there is no runtime plugin loading, and changing the plugin set
   is a restart.

2. **The context window grows at the tail and truncates at the head.**
   Nothing is inserted, removed, or mutated mid-window, because that
   invalidates the KV cache from that point on. Retrieved
   memories, critique verdicts, reminders, and grounding are appended as
   CONTEXT or notification rows at the tail and retire by aging past the
   compaction boundary. Prompt-build rewrites are pure functions of each
   message and the rows before it so the cached prefix stays stable. Prefill is the expensive
   part of a call on any transformer, so context is reused, not rebuilt:
   background calls that need the conversation fork it (§3.8) rather than
   rebuilding it. This is principle 16 applied to prefill: a reused prefix
   is a context switch avoided.

3. **Background cognition avoids blocking the main turn.** The point is
   interactivity. The agent loop is single-turn dispatch: one LLM call per
   queue item, tool calls as tasks, results re-entering as notifications.
   Appraisal and critique after the exchange, consolidation, and retention
   run opportunistically as silent tasks or plugin-owned tasks, and shape
   the *next* turn.
   Background work runs in the gaps between main turns. Deferral is bounded
   so interactivity can't starve it: an exchange's own background work
   (appraisal, critique) forks the exchange's prefix and runs under
   its channel's lease (§3.13.4), so that lease never orders it behind
   its own channel's other calls, and where another queue is waiting for the head it takes
   its turn in FIFO order, so traffic on other channels can't starve it
   (§3.13.3, 5). A fork has its channel's latency bound, so on a channel
   the operator leaves without one (§3.13.5) that guarantee does not
   hold. Background work does not hold back
   its own channel's next main turn, and its results shape a later turn.
   There are two exceptions (§3.1.21). What plugins contribute to a turn
   before it is composed may delay composing it, and a check that runs
   before a reply is sent or before a tool call runs (§3.7 Output gate 7;
   §3.5.12) may delay that reply or call; each delays it for no longer
   than the channel's check allowance (§3.13.5).
   What a fork costs on a given backend is measured, not assumed (§3.8.6).
   Other background work (upkeep) waits its turn for a head when every
   head is leased, and upkeep past its latency bound
   takes the next free head ahead of work within its bound, so traffic
   can't starve it (principle 13; §3.13.5). Where the provider has a free
   head,
   background work runs beside the main turn rather than yielding to it
   (§3.13.6). A free head is not a free slot: on a server with one slot,
   a background call already decoding delays the main turn whatever the
   lease, so the requirement is to keep background work's share of the
   provider small (bounded output, §3.8) and out of the way; it is not a
   guarantee of zero delay. How a provider's
   capacity is shared is §3.13 (principle 16). The inbound gate runs inside
   the transport read path and never calls a model.

4. **The conversation log is append-only.** Conversation log rows are never
   deleted and their order is never rewritten. Compaction hides; memory
   demotes. The one sanctioned mutation is the operator-only tombstone
   written by the operator's redaction command, which exists because a
   store with no deletion path is a privacy defect, not an ethos.

5. **Fail soft, never silently.** Background paths catch, log with the
   traceback, and continue; `except Exception: pass` is forbidden. Before
   failing, exhaust the cheap rescue (retry, fall back, skip the corrupt
   record, degrade to a partial result) and report what was reduced. Every
   human-facing error names the identifier that failed and the next step;
   exception text belongs in the log line. A plugin with no config block is
   silent; a plugin with a malformed one is loud and aborts startup. Only
   startup may stop the process, on paths the requirements name
   (§3.1.17); after it, the most any failure costs is one turn on one
   channel, whatever the channel holds (§3.1.18).

6. **Behavioural tests are the bar.** The framework can offer any
   mechanism, and which ones a deployment runs is the operator's choice
   (principle 1). Evals measure what a mechanism does, so the operator can
   choose; they don't decide what gets built. Deterministic metrics
   against operator-authored fixtures run in CI; LLM-judged suites run out
   of band and are tracked as benchmarks, never as gates.

7. **Cheap, always-on perception gates expensive cognition.** Appraisal,
   a fast first pass, scores which critique lenses an exchange warrants,
   and the slower critique runs the lenses those scores select, plus an
   operator-set sampled share that measures what selection misses.
   Epistemic checks stay independent of the appraisal scores: the
   provenance check fires on any claim about the past and is judged against
   records, never on generator confidence. Thresholds ship as commented
   best guesses and are tuned from the outcome log. Fitting them in a
   closed loop, with the agent applying what the outcome log suggests, is a
   capability the framework can permit (principle 15). Letting cheap work
   gate expensive work is principle 16 applied to cognition.

8. **Local-first: one process, one machine, one SQLite file.** No message
   broker, no worker pool, no workflow engine. The database stays readable
   concurrently by a second process (the operator's redaction command) and
   by a second connection inside the daemon while it runs. This is about
   the agent's process and state; model endpoints are wherever the operator
   points them (§3.6).

9. **The operator is trusted; everyone else is text.** Prompt injection is
   the threat, not other tenants. Anything that arrived from a channel, a
   web page, an MCP server, or a memory distilled from those is data, and
   is framed as such at one chokepoint, the kernel's: its prompt build
   (§3.3.11) and the one framing it gives all text it holds for a turn,
   whoever offered it (§3.1.22). The operator decides the trust
   boundary, not the architecture: transports are default-deny with silent
   refusal, so the operator decides who may reach the agent (the
   allowlists, plus anyone the agent messages first, unless the operator
   locks that, §3.5.9), and which safety plugins load (trust and
   sensitivity, and others added over time, as with sandboxing). Channels
   are not a boundary (principle 14): what the agent knows, remembers and
   says crosses between them freely. Fixed floors protect the operator's
   own control surface rather than draw a trust boundary, and stay fixed:
   web auth cannot be turned off (§3.2 Web), redaction is never a tool
   (§3.7 Memory 8), the agent's settings tool can't lift a lock or change
   the lock list, the request-body keys the agent loop builds (`messages`,
   `tools`, `tool_choice`, `stream`) are never overridden, and transport
   metadata is out of the agent's reach (§3.5.6). The floors bind the
   framework's own surfaces; an agent permitted to edit its own code or
   configuration and restart (principle 15) can change anything, floors
   included, and the threat model records that cost. Apart from these
   floors and the append-only log (principle 4), what the agent may change
   about itself is not fixed: every other restriction on it is a lock the
   operator can lift
   (principle 15). The model's authority is unbounded and unsandboxed by
   decision; `docs/threat-model.md` is the standing record of what that
   costs and is updated whenever untrusted text can reach somewhere new or
   a tool can do something new.

10. **Channel ids are persistence keys and never derive from names.**
    `transport:scope` keys the database, the JSONL logs, the channel a
    memory record came from, and the schedule. Scopes use identifiers that
    cannot be renamed or go missing: Signal's ACI, Discord's numeric ids, a
    web slug the operator chose, an ACP session id reused across load and
    resume.

11. **Every LLM call is metered at the one chokepoint it passes through.**
    The LLM client's one call path fires the observability hooks, so
    compaction, subagents, consolidation, appraisal, critique and forks are
    all attributed by stage, channel, trace, trigger and mode. Eval
    questions are denominated in tokens; this is an eval prerequisite. The
    same record names the profile and model each call was sent with and how
    much of its prompt came from cache, which is what a provider's warm
    heads are tuned against (§3.13.10).

12. **How the work is done.** Red/green TDD; every test under a timeout;
    docs current before a change is complete. A plan for a change takes
    its requirements from this document and, for behaviour this document
    leaves to a plugin (see "What this document governs" above), from
    the issue or request that asks for it; it is written to be executed
    without architectural judgment calls, tags each requirement with its
    provenance, and is gated by the owner. Plans
    pass code-grounded adversarial review until a round comes back clean.
    Review findings gate on consequence (a security hole, data loss, a
    hang or crash, a wrong result the user sees), not on how likely the
    input is. A finding needs an input some real source can deliver — config,
    the wire, tool arguments, data on disk, kernel output; a value only a
    test can fabricate is not an input.
    Behaviour that only shows across a restart, a compaction, two
    interleaved messages, or a period of silence is proven in the harness,
    not in pytest. Shakedown sessions discover; probes claim.

13. **The agent lives between messages.** The kernel turns three things
    into events: what arrives, what finishes, and time passing. Plugins
    decide what each means. There are two kinds of time-driven work. Upkeep
    (consolidation, retention, scans) never starts a turn, though it may
    notify the operator, and runs whether or not anyone is talking and
    whatever agency plugins are loaded. Agency is a turn started on time or
    on the agent's own initiative rather than as a continuation of an
    exchange: reminders and the heartbeat are agency;
    provenance objections, task results and the revision of a held-back
    draft (§3.7 Output gate 7) continue an exchange and are not, and neither is a turn a note wakes on another channel (§3.5.10):
    a continuation can cross channels, and a chain of continuations is
    agency only if the exchange that started it was. Stylistic critique
    objections start no turn at all; only a lens that declares it wakes
    may (§3.7 Critique 4). Agency is
    optional. Without agency plugins the agent never initiates a turn and
    has no reminders or heartbeat, and its upkeep still runs. No plugin's
    documented behaviour may depend on traffic it does not control.

14. **One actor, one identity, many channels.** Identity, memory, working
    knowledge and the ability to act are the agent's, not the channel's.
    The agent presents the same identity on every channel; what changes
    from one channel to the next is register (§3.3.10), never who it is
    (§3.3.8). Under the core/periphery strategy, where contexts run
    different models, the framework gives every context the one identity
    and how well the agent presents it is measured (supplement §3.8.2),
    not required. Any turn can speak on any channel a transport owns, leave a
    note for another channel's context, and read another channel's recent
    conversation (§3.5.9–11), and retrieval spans the whole memory. There
    are no channel walls to configure: the per-channel queue and window
    exist for concurrency and the KV cache, and per-channel settings for
    register and for bounding what a channel's participants can make the
    agent do (its tool set and locks, §3.5.2, §3.5.6), never for what
    crosses between channels. An operator who wants two identities runs two
    instances. Safety comes from who may reach the agent (inbound
    default-deny) and from restrictions the operator can apply (principle
    15): trust (what came in is weighted and labelled by its source) and
    sensitivity (what enters a window is filtered by who is present there).
    Neither is a requirement on the agent's behaviour; each is a capability
    the framework offers. Without them, nothing is quarantined and nothing
    is filtered by audience. That has a cost where people the operator
    never allowed can read the agent's replies (a Discord guild channel, a
    public IRC channel): something said on a private channel can surface
    there. `docs/threat-model.md` records it (principle 9).

15. **The agent can modify itself; the operator decides how far.** The
    capacity to self-modify and self-improve is a design goal. The
    framework can let the agent change, at runtime and through its own
    tools:
    - its prompts: every prompt the framework sends to a model on the
      agent's behalf, among them the system prompt (the identity and
      each channel's register, §3.3.8), every background
      stage's fork and standalone instructions, the critic's and
      appraiser's prompts, and the subagent and heartbeat prompts;
    - its skills (§3.7 Trust);
    - its model and inference parameters, `model` and `logprobs`
      included (§3.5.6);
    - its tunables, framework settings, caps and thresholds, including
      fitting thresholds from the outcome log in a closed loop
      (principle 7);
    - its tool set, within the tools already registered (§3.5.2);
    - its own code, configuration, prompt files and plugin set, applied
      by restarting itself (§3.11.13). There is no runtime code loading
      (principle 1): a change to code or to the plugin set takes a
      restart.

    No deployment is required to allow any of it: the framework must let
    the operator lock or disable anything the agent could change about
    itself. A lock can freeze a value or bound it, to a range or a set of
    allowed values. Every restriction on self-modification is a lock: a
    mechanism the framework supports and the operator configures, never a
    prohibition in the architecture. Operator config can lift any lock.
    The floors of principle 9 are the exceptions and stay fixed (they bind
    the framework's own surfaces; see principle 9 for a self-edit), and
    the conversation log stays append-only (principle 4). Each capability
    has a route that keeps the agent loop consistent. A request-body
    override carries model parameters, never the loop's own `messages`,
    `tools`, `tool_choice` or `stream` (§3.5.6). Cache reuse is optimized
    for the general case: a change the agent makes that would alter what
    is already rendered in the window (the system prompt, the tool set,
    how earlier rows are framed or stripped) takes effect at the channel's
    next compaction boundary or conversation start, not mid-window
    (§3.3.8; principle 2). An agent that wants a change applied at once
    makes it persistent and restarts. What each unlock costs is recorded
    in `docs/threat-model.md` (principle 9).

16. **Compute is finite, and a context switch is what it costs.** Every
    provider's capacity is finite. A provider keeps a limited number of
    conversation prefixes warm, in its slots and, on llama-server, in host
    RAM, and a call whose prefix isn't warm pays a full prefill, the
    expensive part of any call. When more queues are active than the
    provider can keep warm, each switch evicts another queue's prefix and
    the agent thrashes. Lex runs one slot to get the longest window, a
    deployment choice rather than an architectural one. The operator
    declares how many warm heads each provider has; work runs under leases
    on them, and contexts switch at call boundaries chosen to keep prefixes
    warm, not call by call (§3.13). The kernel's default order keeps a
    prefix warm while no other queue wants its head and is only
    best-effort under contention; choosing switch points that suit a
    backend's cache is a scheduler plugin's job (§3.13.7). Principles 2,
    3, 7 and 11 and the fork
    requirements (§3.8) follow from this one: reuse the prefix, keep
    background work out of the main turn's way, let cheap work gate
    expensive work, meter every call.

## 3. Requirements

### 3.1 Kernel: agent loop, queues, traces

1. One serial queue per channel. A channel never has two turns in flight;
   a coalesced turn (item 19) answers several messages in one call. Queues
   are visible to other plugins by reference.
2. Single-turn dispatch. Each tool call becomes a task on the shared task
   queue; the next LLM call waits until the last result of a batch clears
   the channel's pending set. User messages may interleave mid-batch
   without disturbing it. The task queue has configurable concurrency and a
   bounded completed-result buffer.
3. The turn limit is a per-exchange budget. The counter resets on any item
   that originates a new trace while no tool cycle is in flight, so a
   channel fed only by scheduler notifications never exhausts it. An item
   arriving mid-cycle is charged to the running cycle. An exchange's budget
   follows it to every channel it reaches: a turn a note wakes (§3.5.10) is
   charged to the budget of the chain that woke it, never given a fresh
   one.
4. Every inbound item carries a trace id. Transports mint it and hand it
   over with the message; the Agent mints at dequeue for a notification
   that inherits none. The id and an opaque set of plugin annotations ride
   every hook, every task, every completion notification, and every
   per-call usage record. An empty or null id is rejected with an error;
   omitting it is an error. The annotations belong to the plugins: their
   conventions (the origin among them) are theirs, and core never stamps
   meaning into them. What the kernel certifies goes in the item's
   kernel metadata instead: kind, origin scope, cause, sender, and whether
   the message addressed the agent. Only kernel code sets that metadata,
   from what it observes itself; it is never a hook argument, never changes once set, and persists with
   the message. A message coalesced into another's turn (item 19) keeps its
   own trace through admission and persistence only; the owning trace
   carries the turn's hooks.
5. The inbound gate resolves reject-wins over every implementation. After
   resolution core announces exactly one of admission or rejection, before
   the inbound call returns, and announces persistence once per trace when
   the originating row is written, with its row id (null for a rejected
   message). Transports match these back to their message by trace id,
   never by ordering.
6. The emitted prompt never ends on an assistant message, because
   llama.cpp reads that as a prefill and rejects it under
   `enable_thinking`.
7. A message that arrives before the Agent has started is held until it
   has, not dropped.
8. A tool call that never returns cannot wedge a channel: tool dispatch
   bounds every call with an operator-set timeout (a documented default,
   per-tool overrides, skipped when the tool's own timeout is not longer),
   and a timeout returns an error string to the model so the turn
   continues.
9. Tool-dispatch failure paths (no task queue, a notification handler that
   raises) still deliver an error result to the model; a silent stall is
   never an outcome.
10. A hook's name states its resolution semantics: an observer hook allows
    in-place mutation of passed objects, and a caller may combine the
    values implementations return, which come back in hook order
    (implementations that ask to run first, then the rest in no guaranteed
    order, then those that ask to run last); a veto hook is reject-wins; a
    resolver hook takes the first non-None result; a transform hook is a
    wrapper chain over a seed; and a short allowlist of bare imperatives
    (sending, tool registration, message persistence) documents what the
    caller does with results. Observer hooks fail soft in the kernel's
    dispatch: every implementation runs concurrently and to completion, one
    that raises an `Exception` is logged at WARNING naming the hook and the
    plugin and contributes nothing, and the others' values are returned; a
    `BaseException` propagates once the rest have finished. The
    initialization and start hooks are the exceptions and propagate, so a
    plugin that cannot start stops the daemon. A wrapper implementation on
    a fail-soft hook fails startup. A test holds the kernel's own hooks to
    this naming rule. A hook only one plugin calls is owned by that plugin, not
    added to the kernel's hook set. Its name carries the owner's plugin
    name right after its semantic prefix, it uses a prefixed name (bare imperatives
    are kernel-only), and it has exactly one owner. Startup checks all of
    this and fails naming the hook, the plugin and the fix.
11. A new hook, kernel or plugin-owned, is admitted only when it is a
    decision point, an observation or a contribution point with at least
    two plausible implementers, or the pair of an existing observability
    hook. A single-consumer observation gets an annotation or a
    return value on an existing hook instead.
12. A hook parameter with a default can be dropped silently by the plugin
    framework; startup rejects implementations that re-declare a parameter
    the hook requires with a default.
13. Every dependency is declared and checked before any plugin starts; a
    missing required one stops startup naming it; an absent optional one is
    not an error; nothing depends on load order. Implementations of an
    absent optional dependency's hooks stay inactive. A hook implementation with no hook spec
    is logged at startup, at WARNING unless its owner is an absent optional
    dependency. Plugins start concurrently; the Agent starts after every
    plugin has started, and producers that inject notifications wait for
    the Agent to start.
14. A plugin that fails to import or instantiate is logged at ERROR and
    skipped, and startup continues; a skipped plugin that others
    hard-depend on still stops startup at dependency validation. A
    replacement plugin that fails this way falls back to the bundled
    plugin, logged at ERROR, not fatal; a misconfigured replacement stops
    startup. A misspelled entry in the disabled-plugins list shows up in
    the startup log as blocked-but-still-loaded.
15. The kernel provides a clock: plugins can have work run after time
    passes, with no inbound traffic. The scheduler (§3.9) uses it.
16. A channel is idle when it has had no inbound item (a message or a
    notification; scheduler firings and task completions count) and has no
    queued or in-flight work; the system is idle when every channel is. A
    plugin can act on a channel, or the system, having been idle for a
    period the plugin chooses, and keeps getting that signal at a bounded
    rate through sustained quiet. The signal never fires for a channel with
    work queued or in flight. No plugin needs another component's queues to
    learn that a channel is idle. A plugin may give its idle work a latency
    bound: the quiet the work needs shrinks the longer it has waited, so it
    runs no later than the bound whatever the traffic (principle 13).
17. Only startup may stop the process. Its fatal paths are these:
    loading and validating the config file and plugin config blocks
    (principle 5), the plugin checks of items 10, 12 and 13, and opening
    the database and applying its schema steps (§3.4.5). Once the Agent has
    started, no exception stops the process: a hot reload that fails
    changes nothing (§3.11.3), and every other failure degrades with a
    logged warning (principle 5). Adding a fatal path is a PRD change.
18. Nothing a channel holds can make its turns fail repeatedly. What a
    channel holds is its window, the rows that reload into it, and its
    queued work, and the guarantee covers any content they carry: a
    message, a tool result, a model reply, a row a plugin injected. The
    most one item can cost is its own turn, shared with any messages
    coalesced into it (item 19).
    1. Building the prompt cannot fail. Estimating the window's size,
       bringing it within budget (§3.3.2) and rendering it for the model
       handle every row the window can hold; a row they cannot handle is
       left out of the prompt and logged with its id, like a corrupt row
       on load (§3.4.3).
    2. A channel is wedged when its turns fail a configurable number of
       times in a row. Failures the backend causes don't count: an
       unreachable backend is retried, and that is not a wedge. A wedged
       channel is rescued by a fallback that cannot fail: it hides rows
       from the window, no more than it takes for a turn to succeed, and
       logs a warning naming the channel and the rows hidden. The rescue
       holds across a restart, and the conversation log keeps every row
       (principle 4).
19. Consecutive queued messages coalesce into one turn. When a channel's
    queue takes an inbound message for its next turn, every inbound message
    waiting directly behind it coalesces into that turn and is answered by
    one model call. Each message is still persisted as its own row and
    announced as persisted in arrival order. A turn in flight is never
    interrupted. Only consecutive inbound messages coalesce: a tool result,
    a notification or a retry stops the run and keeps its place, and the
    channel queue never coalesces notification items. Batching before the
    queue is allowed: a producer may merge a burst into one notification,
    and the kernel holds notification payloads outside the queue and admits
    them per channel and origin at the turn their one stub triggers (item
    22).
    A coalesced burst is one exchange for the turn limit (item 3). The last
    message's trace owns the turn: every turn hook, usage record and reply
    carries it, and the earlier messages' traces get admission and
    persistence only.
20. Internal work that is about to start (a task, a fork, a note or other
    item one context puts on another's queue) is offered to plugins for a
    verdict before it is accepted, as inbound messages and outbound
    emissions are. A refusal returns to whatever tried to start the work
    as a result naming the limit and the remedy, and is logged at
    warning. The result of work already started is never offered. The
    kernel gives no verdict of its own, and lets plugins read how much
    accepted work is waiting.
21. Plugins act on a turn at three points. Before compose, before the
    model call, a plugin may contribute context for the turn; there is
    nothing yet to judge. Before effect, once the model has produced a
    reply or a tool call and before the reply is sent or the call runs, a
    plugin may let it through or object to it (§3.7 Output gate 7;
    §3.5.12).
    At idle, when no message waits on the channel, a plugin's work can
    only inform a later turn. At the first two points the kernel offers
    the turn, or the reply or call, to plugins and waits for their answers for no longer than the
    channel's check allowance (§3.13.5), counted from when it offers them,
    and goes on as soon as every answer has arrived; before effect, a
    refusal that arrives in time ends the wait at once. Waiting costs no
    work while no answer has arrived. An answer that arrives once the
    allowance has run out is not discarded for being late: it
    reaches the channel at its next turn as framed CONTEXT (item 22) and
    wakes no turn, and the miss is recorded, naming the point.
22. The kernel holds text bound for a channel's window until a turn
    admits it at the tail (principle 2): contributions to a turn and late
    answers (item 21), non-tool-call notification payloads, and anything else a
    plugin offers for that turn. A notification payload is held outside
    the queue and admitted at the turn its stub triggers, coalesced per
    `(channel, origin)`, so a critique verdict cannot ride a reminder's
    stub; a held payload leaves the queue at admission, and the pending
    flag clears when a drain is attempted. A payload can instead be held
    without a stub; it is admitted at the channel's next turn, whatever
    that turn's origin, and wakes nothing. The kernel appends and persists
    what it admits as one CONTEXT row, which carries its row id, and frames
    it as data, not instructions, labelled with where it came from, in one
    form whoever offered it (principle 9). Which held entries are
    admitted, and in what order, is an admission policy plugin's choice
    (§3.7 Funnel); with none loaded, every entry is admitted as offered.
    The kernel never expires held text; a policy plugin may.

### 3.2 Transports

The contract every transport meets:

1. No config block: inert, nothing logged above DEBUG. Present but
   malformed: raise at initialization naming the field.
2. Default-deny sender allowlist in the inbound gate. A refusal is one INFO
   line naming the sender; nothing is sent back and no liveness indicator
   is shown. The transport submits every decoded message to the kernel
   regardless; the gate is the one place that vetoes. One acknowledged
   exception: a channel configured to answer only when addressed may drop a
   message that does not address the agent, before the kernel sees it. That
   is the operator's addressing rule rather than a judgement on the sender,
   so it is not a refusal and nothing is sent back; it is recorded for
   diagnosis only. Web substitutes a bearer token for the allowlist; the
   token is the authorization. A sender the agent has messaged first, one
   to one, is admitted on that channel (§3.5.9).
3. Transports share one transport base, declare their transport name, and
   implement the outputs they can display. One shared send path does the
   ownership check once; a transport's test of which channels it owns is
   overridable (Web also checks that it is enabled). Reasoning and tool
   status default to no-ops on chat transports.
4. Outbound text is split, never truncated, by UTF-8 byte length; the
   chunks concatenate back to the original text. Discord's splitter also
   keeps code fences balanced across chunks.
5. Liveness (typing, read receipts) is shown only to allowed senders.
   Typing shows while the channel is owed a reply and stops as soon as any
   turn ends with a final, sent or withheld, even if another message is
   still waiting for its turn, or when nothing is owed; it is never left on
   indefinitely.
6. A refused sender never creates a persistent channel in the registry.
7. Scopes use stable identifiers (principle 10). The transport resolves ids
   the registry does not hold, so a reminder due after a restart finds its
   channel with its configured overrides; if the information needed to
   apply those overrides is not available yet, it reports the channel
   unresolved and lets the caller retry rather than caching a
   default-configured channel.
8. Reconnection uses one backoff ladder (doubling, capped, reset on
   success), and each retry names the host, port and identity it failed to
   reach. Outbound messages produced while disconnected are queued,
   bounded, and flushed in order after reconnect; exceeding the bound logs
   the channel and the drop count.
9. Behaviour that cannot be driven end-to-end in the harness (Discord,
   Web, ACP have no local server) is pinned against fakes, and the design
   doc says so.
10. A transport delivers every emission on a channel it owns, whatever
    originated the turn (message, reminder, heartbeat, task). Liveness and
    reply bookkeeping tolerate a reply that answers no outstanding
    message.

Per transport:

- **CLI**: `cli:local`; stdin line by line; EOF at a terminal ends the
  session; EOF on a non-TTY under the daemon command stops only the
  transport, so a service-managed config may keep a `cli:` channel. Banner
  and prompt print only at a terminal. Tool activity is shown as it
  happens.
- **IRC**: channel and private messages, in chunks that fit an IRC line.
  Private messages are off by default or gated by an operator allowlist
  (services-authenticated accounts where the network offers them), because
  a nick is unauthenticated and whoever holds it later inherits the
  channel's history and, since retrieval and reading span every channel
  (principle 14), whatever the agent knows.
- **Signal**: newline-delimited JSON-RPC to an already-running `signal-cli`
  daemon over a unix socket; corvidae never spawns or supervises it. Scope
  is the sender's ACI. Config may name senders by E.164 in its allowlist
  and channel config; those resolve forward to ACIs in one batched call
  after each connect, never at startup, and a failed resolution retries
  after the next connect. Envelopes that are not incoming messages
  (including the account's own sync traffic) are dropped. An attachment
  from an allowlisted sender is downloaded when its MIME type (or, with no
  MIME type, its legacy type) passes the download gate (the allowlist is
  specified in the threat model) and is named in the text: downloaded
  attachments use the major type (image, text, audio) or the subtype for
  application/* (pdf, json, xml); attachments that are not downloaded use
  the sanitized subtype (svg, html, ...), so the agent can see why nothing
  was fetched; with no MIME type, the legacy protobuf type name applies.
  Attachments are fetched by id only. Backlog that arrives after a delay is prefixed
  with its send time. Typing starts on the first outstanding message and
  keeps refreshing while it is outstanding; the read receipt is sent at
  processing start, not arrival. Notifications are never handled inline in
  the read loop.
- **Discord**: Discord's gateway through an optional client library
  install, default intents, and the privileged Message Content intent only
  when a server channel answers unaddressed — the transport default or any
  per-channel override. Replies in DMs and when mentioned (not `@everyone`,
  `@here`, or roles); with mention-required turned off it replies to every
  allowlisted sender's server message, mentioned or not; drops bot authors,
  empty text, and unmentioned messages in a channel that requires a mention
  (§3.2 item 2); strips the mention token. Scopes: `discord:<channel_id>`,
  `discord:<thread_id>` (a thread has its own history),
  `discord:dm:<user_id>`. Every send suppresses all mentions. A bad token
  is logged once at ERROR and not retried. Gateway events are queued and
  consumed by one processor so arrival order holds.
- **Web**: one chat page that plugins extend with read-only panels in its
  sidebar, not with pages of their own, served behind the same token,
  cookie, `Host` and `Origin` checks and CSP, which no panel can loosen or
  bypass; one WebSocket per tab, JSON frames
  both ways, served in the daemon's own event loop, with no new
  dependencies and no build step, and the vendored markdown renderer and
  HTML sanitizer have recorded versions and hashes. Binds loopback by
  default and warns at startup on anything else. The token comes from
  config, then the environment, then a generated one logged once as a login
  URL; a provided token shorter than 16 characters is rejected; there is no
  setting that turns auth off; comparisons are constant-time. Login sets a
  cookie that script cannot read and the browser does not send cross-site,
  whose value is a keyed one-way hash of the token, so the cookie does not
  reveal it, and sessions survive a restart with
  the same token and die when it changes. Every route needs the cookie; the
  WebSocket also needs an allowed `Origin`; every request needs an allowed
  `Host`. A strict content-security policy confines the page to its own
  origin, inline `data:` images, and WebSockets on allowed origins; responses forbid content
  sniffing, referrers and caching; the access log is off; a 500 never logs
  the URL. Model output reaches the DOM only as rendered markdown that has
  then been sanitized, with `style`, `class`, `id` and `data-*` forbidden.
  Scopes are operator-chosen slugs `[a-z0-9][a-z0-9_-]{0,63}`; the
  conversation list merges the conversation log and the live registry.
  Subscribe replays the newest rows (a bounded number) mapped to the same
  item kinds live delivery produces (summary rows as dividers, context and
  system rows skipped), favouring duplicates over losses. Every send is
  acknowledged to the sending socket with its sequence number, and the page
  keeps unacknowledged sends to restore when the socket closes, so a
  half-open socket loses nothing. Fan-out is through a bounded per-client
  queue; a client that falls behind is dropped. Each connection is owned by
  its handler; shutdown closes the sockets, ends the handlers, and finishes
  inside the runtime's shutdown budget, aborting transports a dead peer
  will never drain. A token change on reload closes every socket; host,
  port and origins changes log "restart to apply".
- **ACP**: Agent Client Protocol v1 over stdio, as a dedicated ACP-agent
  subprocess that owns stdio (JSON-RPC only on stdout; logs to stderr or a
  file). Inert under the daemon and the terminal client. Requires the
  optional ACP client library install, which CI installs so the ACP tests
  run. `authMethods: []`. Sessions are
  `acp:<sessionId>`; `session/new` stores the client's working directory as
  transport metadata, never merged into LLM request bodies. Advertises
  `loadSession`, `list`, `resume`, `close`, not `delete`; load and resume
  reattach the same channel id (no forked history); load replays user and
  assistant text and summaries as update chunks; close cancels in-flight
  work and leaves the conversation log intact; list reads a separate
  session index. Tool calls on ACP channels go through a swappable tool
  backend, local by default, so client-mediated `fs`/`terminal` and
  `session/request_permission` can land without a rewrite. A second
  `session/prompt` while one is unresolved is rejected with
  `invalidRequest` and the first is left untouched, because
  cancel-and-replace would drop a turn whose tool calls may already have
  had side effects and queueing adds unbounded state the protocol does not
  define; a client that wants to steer sends `session/cancel` first. This
  changes to cancel-and-replace (the first prompt reporting `cancelled`)
  only if bb or Zed are shown to steer with
  a bare prompt. A turn whose final update cannot be delivered still
  resolves with `end_turn`, logged at WARNING: the turn did finish, the
  reply is in the conversation log, and a reconnecting client's
  `session/load` replays it, whereas `cancelled` would misreport the
  agent's state and invite a retry of tools that already ran. The stdio
  loop starts reading only once the Agent has started.

### 3.3 Context window, compaction, prompt construction

1. Each channel has an operator-set token budget, estimated with a tokenizer
   over the JSON-serialized visible fields of every message (tool-call
   arguments and reasoning included), with a character-based fallback. A
   row whose provenance record renders into a metadata header and a payload
   fence is estimated as it renders, not by the record. A person row is the
   one exception — its header goes out as a separate message, and the
   estimate counts messages one at a time, so its record still stands in
   for that header.
2. Compaction runs when the estimate passes the operator-set compaction
   threshold, retains the most recent messages that fit the operator-set
   retention budget, and skips windows of the operator-set minimum message
   count or fewer (each has a documented default). The cut never straddles
   a tool cycle. A tool cycle is a call and the results that arrive before
   anyone speaks or the agent takes another turn. A result that arrives
   later belongs to no cycle and renders where it arrived (§3.3.5). Back up
   to keep the cycle when that still drops dialog and leaves the window at
   or below the threshold/retention midpoint, otherwise snap forward to
   drop the cycle whole if half the retention budget survives, otherwise
   keep the walk's cut. Only MESSAGE rows are summarized; CONTEXT rows
   before the cut retire with it (principle 2, §3.5.10). Prior summaries
   carry forward as part of the view the new summary is written from, and
   each summary stays bounded in length however many rounds carry it
   forward. A
   summary keeps hard facts verbatim and attributes each to its source,
   records an outsider's instruction as an attributed event rather than a
   directive, and never reproduces fence or header markup (§3.3.11); markup
   of that shape in a summary is neutralized when it is rendered, and the
   stored summary is unchanged. Compaction is never
   skipped. The summary is written by a fork of the window at the cut; on a
   miss (or with forks off) from the rendered view (§3.8) of the same
   prefix, sent with compaction's profile; and when that fails
   too, a fallback that cannot fail brings the window back within budget,
   logs a warning naming the channel and what was lost, and leaves the agent
   answering. The same fallback covers any window over budget that
   compaction won't or can't take (too few rows to compact, a few huge
   ones): a window over budget is always brought back within budget. A
   failed compaction must never wedge the agent; that failure is what
   ended nanobot, the harness corvidae replaced.
3. A summary is written from the agent's own view of the dropped range
   (§3.8), whether by a fork or by the view call, so it is the
   agent's first-person account and persists as `assistant`. A retained
   tail with no `user` message gets a `user`-role summary instead, because
   strict chat templates reject a prompt with no user query. The one
   exception is a neutral third-person summary, written without the
   agent's view (evals, and any path built without it; a replay sends the
   request the running agent would, so it is not one); it paraphrases other people's
   messages and tool output and persists as `user`, under the same
   data-not-instructions framing the kernel gives held text (§3.1.22), for the reason
   `docs/threat-model.md` finding 3 gives for CONTEXT. The role is
   persisted with the summary row, so a reload renders the same prompt.
   The harness compaction probe asserts that the model answers the person
   and not the summary.
4. A `tool` row whose call compaction dropped renders as a framed system
   notification, never as an orphan `tool` message. The stored row keeps
   `role: tool`.
5. A tool call renders where it was made, followed by its results. A call
   still running shows a placeholder where its result will go. If someone
   speaks, or the agent takes a turn, before a result arrives, the
   placeholder stays and the result renders where it arrived, labelled as
   the result of that earlier call.
6. Reasoning history is a per-channel mode: drop it from history, keep only
   the current exchange's, or keep all of it. It is resolved per channel
   and applied to the whole in-memory window before every call, so reloaded
   history obeys it. An agent override of it takes effect at the next
   compaction boundary or conversation start (§3.5.6, principle 15).
   Keeping the current exchange's strips assistant messages before the last
   `role: user` message, matching the Qwen template boundary; the database
   always keeps reasoning. Any other value, or the retired setting, fails
   at startup and on reload. The text of a turn whose tool calls dispatch
   is stored and emitted as reasoning by default, so it is not kept as
   visible content, where it becomes an in-context example; per channel,
   it can instead be sent as progress and stored as content.
7. The operator sets, to `system` or `user`, the role under which every
   non-leading system message is sent (held CONTEXT, notifications
   without a tool-call id, framed orphan results, framed late results). It
   is a prompt-build rewrite only; the window and the database keep
   `role: system`. `user` is what strict templates need and what keeps
   untrusted text out of the system role; it is the default, gated on the
   harness probe showing the model still answers the person with the framed
   block as the last user turn.
8. The system prompt is a string or a list of file paths concatenated with
   blank lines, in two layers: the agent's identity, which is agent-wide
   and heads every channel's prompt, then the channel's register
   (§3.3.10), which resolves like any channel setting (§3.11.2) and is
   appended after it. No channel setting replaces the identity
   (principle 14). It
   is resolved against the config directory once per
   conversation and on restart, and again at a compaction boundary when an
   unlocked runtime override changed it (principle 15). It is the head of
   the window, so principle 2 governs it: nothing mutates it per turn.
   Plugin-contributed sections (the skills index, the self-model) are
   re-resolved only at a compaction boundary or when a conversation
   starts, because compaction already rebuilds the KV cache for everything
   after the system prompt; or appended to the current window, and moved
   to the system prompt at the next compaction or conversation boundary.
9. `<think>` blocks are stripped from display, never from the database,
   except where the model's reply is malformed.
10. The agent writes in the social register of the channel it's in:
    texting-length turns in a one-on-one chat app, short turns that don't
    take over a group channel, longer answers where the medium invites them
    (the web UI, a coding session), and only the formatting the transport
    can display. The register also sets how readily the agent lets a
    conversation end (§3.7, the right to silence). The operator decides
    what each channel's register is and can give a whole class of channels
    one, including channels that don't exist yet (each new Signal contact,
    each ACP session), without listing them. Register is how the one
    identity speaks in a given place; prompt material for it is appended
    after the identity, never in place of it (§3.3.8). How the register is
    achieved (prompt material, history, context, sampling) is otherwise a
    design choice, not a requirement; the bar is behavioural (principle 6),
    and an essay-length reply to a one-line text is a bug.
11. Every item that did not come from the channel's human, and a
    person's message whenever the transport supplies a name or knows whether
    it addressed the agent, reaches the model with a header the code builds,
    never with framing taken from text the item's author controls. The
    non-human items are notifications (from the scheduler, the heartbeat,
    cross-channel sends, plugins and webhooks), the results of the
    agent's own actions on another channel, and the results of tools a
    tool plugin declares as returning untrusted output. From the header the model can
    tell an item's kind, where it came from as distinct from the channel it
    arrived on, whether it is a principal's instruction or untrusted data,
    and what it answers. An item produced outside the channel's own human
    is never presented as that human speaking. A foreign-origin item, such
    as the result of the agent's own action on another channel, is framed
    as what it is, not withheld. Telling instruction from data is the
    framing's job; weighting who is trusted stays the trust plugin's
    capability (principle 14).
    For a person's message, the header says who is speaking and where, as
    data rather than as part of what the person said: the sender by stable
    id and current display name, the channel by stable id and name, a thread
    naming the channel it hangs off, a direct message saying what it is
    rather than being named as though it were a channel, and whether the
    message addressed the agent, when the transport knows. The names are the
    transport's to supply and are never merged into the user's message,
    because a display name is a string somebody else chose; identifiers stay
    the keys (principle 10) and stay what the log, memory and configuration
    identify. A person's message is not fenced, and a transport that
    supplies no name and no addressing adds nothing to it, so its prompt is
    unchanged.
    For the other items, an external payload (a webhook event, a relayed
    message, the result of an action elsewhere) is fenced so that nothing
    in it can imitate a header, a role or a control token, and the fence is
    derived from the stored row, so a reload renders the same prompt.
    Sanitizing happens only when the prompt is built; the stored row and
    the log keep what arrived. The framing is the kernel's, in one place,
    so no transport can frame it differently: plugins extend the header
    only by static declaration (which annotation keys the model may see,
    which tools return untrusted output), and the kernel owns the format,
    the fence and the sanitizing floor, so no plugin can weaken them.
    A notification too long to show inline is cut by the plugin that
    sends it, and the full text is spilled to a file through one kernel
    service, so every plugin cuts the same way. The header, not the
    payload, says the item was cut: how much is shown, the full length in
    characters, and, where the channel's tool set can read the file, the
    spill file's path, which the agent reads on demand. Which tools can
    read spill files is a tool plugin's static declaration; the kernel
    names none. The marker is the kernel's and is derived from the stored
    row like the rest of the header. Content read back from a spill file
    through a tool declared to return untrusted output is fenced like any
    other such result. A tool result over the operator-set size limit is
    cut by the kernel and spilled through the same service, with the same
    header (§3.5.4).

### 3.4 Persistence

1. The conversation log is the kernel's table of every persisted
   message; exactly one implementation persists a message and returns its
   row id, and the Agent attaches the id to the in-memory message,
   stripped at prompt build. Plugins create their own tables lazily in the
   same database, but write it only through the kernel's write route: short
   synchronous units, each under a deadline, so no plugin can hold the
   database's write lock past a bounded time, and a unit that overruns is
   rolled back and its owner named in the log. A plugin that wants its own
   write connection uses its own database file. Reads stay free.
2. A compaction summary row is inserted so that it orders
   immediately before the oldest retained message; the working set is the
   summary plus everything newer. Old rows stay in the database, invisible
   to the working set.
3. A corrupt row, ordinary or summary, is skipped and logged with its id;
   the rest of the channel's history still loads. A corrupt summary
   degrades to the newest summary that decodes, or to the full history
   when none does.
4. Restart recovery reloads the window from the boundary forward, and
   in-flight tool calls get an "abandoned" placeholder result unless a
   plugin delivers a real one through the seam provided for it.
5. Schema changes are versioned and applied forward on startup in
   sequential, transactional steps; a fresh or legacy database reads as
   version 0.
6. The JSONL log, when the operator configures a directory for it,
   mirrors every persisted row and summary per channel, append-only within
   a file, with sanitized file names, flushed and closed on stop. A file is
   capped by an operator-set size, rotated in-process to numbered backups
   with the oldest dropped; the conversation log is the durable record, so
   dropping an old segment loses nothing the agent depends on.
7. A failing test that leaves a database connection open cannot hang
   pytest at exit; the test suite's guard closes them at teardown.
8. The agent keeps a write-ahead log of accepted work, in its database
   (principle 8): every inbound message, notification and note is
   written to it when accepted, before it waits in a channel's queue or
   for a channel's next turn. After a stop or a crash, the agent replays
   what was accepted and not finished, in order, so nothing accepted is
   lost to a restart, the agent's own included (§3.11.13). An item whose
   turn finished is never replayed. An item interrupted mid-turn is
   never silently dropped and never replayed as though nothing had
   happened; like an interrupted tool call (item 4), the window says it
   was interrupted. Replays are logged with their channel and count
   (principle 5). The log is compacted: finished entries retire and are
   removed, so it stays small. It is not the conversation log, and
   principle 4 does not bind it.
9. Spilled notification and tool-result content (§3.3.11, §3.5.4) is
   written once per item,
   however many channels it reaches, and only when at least one of them
   can read it, to a configured directory, under a name that carries
   nothing a sender controls. A spill is capped in size before anything
   is written; content over the cap is spilled up to it and the header
   says so. Spill files older than a configured age are deleted at
   startup and periodically; the stored row's pointer outlives its file,
   and reading a removed spill file returns an error naming the path and
   the age policy. A spill that cannot be written leaves the item
   delivered with its inline excerpt and a header saying the full text
   was not saved, and logs a warning (principle 5).

### 3.5 Tools

1. Built-in tools: the shell, file read, write and edit, web fetch and web
   search, the task pipeline and its status, the agent's settings tool,
   subagent, fork, the scheduler's reminder tools (set, list, cancel) and
   job tools (add, update), memory's search, transcript search and raw recall,
   and the send, note and read tools (§3.5.9–11). Schemas
   are generated from type hints and docstrings; parameters that carry
   call context (channel, tool-call id, task queue) are injected, never
   exposed. Tool arguments are validated against the generated schema
   before the call.
2. Tools are collected once at startup from the plugins and
   filtered through the operator's disabled-tools list at that single
   chokepoint. A per-channel disabled-tools list narrows one channel
   further: its
   schemas are resolved at conversation start and compaction (principle
   2), forks share them, dispatch refuses the disabled tools, and
   subagents inherit the narrowed set. Where the operator allows it,
   the agent can change its own tool set (principle 15); the change takes
   effect at the same boundaries, and dispatch follows the same resolved
   set. The running Agent picks up registry changes (a reconnected MCP
   server) on its next turn without rebuilding schemas when nothing
   changed.
3. Tools run unsandboxed as the daemon user. The dangerous ones (the shell,
   file read, write and edit, the task pipeline, subagent) are opt-in;
   the file tools are rooted in a configured directory when on;
   web fetch refuses non-HTTP schemes and private address ranges and
   caps the response. The task pipeline is the shell by another name:
   disabling one disables both, and a non-zero exit marks the task failed
   so dependents do not run.
4. A tool result over the operator-set result limit is cut to its
   first that many characters, and its full text is spilled
   through the same kernel service as notifications (§3.3.11, §3.4.9):
   the header, derived from the stored row, says how much is shown, the
   full length, and, where the channel's tool set can read spill files,
   the file's path. A subagent's loop stores no rows, so there the same
   words head the result as plain text. Results from
   tools that return untrusted output are fenced as data by the kernel
   (§3.3.11); a tool plugin declares which of its tools those are. The
   declaration is an attribute of the registered tool, as it stood when
   the call was dispatched, recorded in the result row's provenance, so a
   later change does not re-render history. Tools that bring in outside
   content (file reads, web fetch and search) are declared, and tools
   served by an MCP server are always declared. A file-read result is
   a page sized to the channel it serves: one page cannot by itself
   overflow that channel's context-token limit, so reading a long file
   or a spill (§3.4.9) costs the reader a bounded share of its window,
   not its history or a compaction (§3.3.2). A file longer than a page
   is returned as a page whose header says where to continue. A call
   with no channel is bounded by the result limit alone.
5. Tools run in the daemon's process. Process separation (tool workers in
   another process with a narrowed filesystem and network, credentials and
   the database on the trusted side) is out of scope until corvidae runs
   on a machine the operator does not own; the ACP transport's tool-backend
   seam is where it attaches.
6. The agent's settings tool lets the model adjust, in memory only and
   per channel (except the identity, which is agent-wide, §3.3.8):
   model and inference parameters (`model` and `logprobs` among them),
   which go into the request body; the framework's own settings (the turn
   limit, the context-token limit, reasoning-history handling and the
   handling of a tool-call turn's text, validated); and dotted plugin
   tunables. The request-body keys the agent loop builds itself
   (`messages`, `tools`, `tool_choice`, `stream`) are never overridden: an
   override there would replace the loop's work on every turn rather than
   change the agent. The agent changes its tool set through §3.5.2
   instead. Transport metadata kept on the channel (the ACP client's
   working directory, the tool-backend selection) is out of the agent's
   reach: the settings tool can neither set nor clear it. The persona may tune its own gates by
   default, with the documented recommended locks for channels with
   untrusted participants. The operator's immutable-settings list and the other locks
   narrow what the agent may set, and operator config can lift any of
   them, the identity and the register included, each locked separately
   (principle 15); an override of the identity applies on every channel,
   and an override of a channel's register to that channel (§3.3.8). An
   override that changes already-rendered content (the identity, a
   register, the
   mid-conversation system-role choice, reasoning-history handling) takes
   effect at
   the channel's next compaction boundary or conversation start, as plugin
   sections do (§3.3.8; principle 2). The settings tool can't lift a lock or
   change the lock list itself.
7. The subagent tool launches a background agent with the subagent stage's
   profile, the calling channel's tool set minus itself and a
   persona-neutral prompt as shipped, which is one of the agent's prompts
   under principle 15; it returns a task id at once and its result arrives
   as a notification like any other tool.
   Nested background agents are allowed — a subagent may launch a
   fork and a fork a subagent — and their depth is bounded by
   an operator-set limit (the default allows a main turn to spawn one
   level, and that level one more; a third is refused), so recursion
   cannot exhaust the daemon. Past the bound
   the spawn is refused with an error naming the setting and saying to do the
   work in the current task (principle 5), and no task is enqueued. The
   bound is depth only; width is not capped.
8. MCP servers connect at startup over any transport the client
   supports, fail-soft per server. A server that fails recovers without a
   restart or a triggering tool call, and its tools reach the running
   Agent. Shutdown closes every server cleanly. Tools are named
   with their server's prefix, first wins on collision, top-level JSON Schema
   metadata keys are stripped.
9. Speaking on any channel: any turn can send a message on any channel a
   transport owns, not only its own, including turns on channels no
   transport owns (the heartbeat, §3.7; a reminder's firing, §3.9). The
   owning transport delivers it as it delivers any emission (§3.2.10); a
   send that cannot be delivered (no owning transport, a transport that
   refuses it) returns an error naming the channel (principle 5). The
   message is recorded in the target channel's history through that
   channel's queue (§3.1.1), so it lands at the tail between that channel's
   exchanges, never inside a tool cycle, and that channel's context sees
   what the agent said there. Nothing gates which channel a turn may speak
   on. What the agent says is not filtered by audience; the sensitivity
   capability, where the operator applies it, filters what enters a window
   instead (§3.7 Trust). A send may carry one file instead of text (or with
   it), chosen by the model from a configured root directory and refused
   outside it or above a configured size, both of which are transport
   settings rather than gates on crossing channels. A file is not filtered by
   audience either; the root is the only boundary, and it is defence in depth
   because the unjailed file tools already outrank it. A limit on how many messages the agent starts on
   any one destination over a period is a restriction the operator can
   apply (principle 15); none applies unless set. It counts every message
   the agent starts, as opposed to the reply a turn owes the channel it
   runs on. It limits flooding a contact, not crossing channels. A
   message to someone the inbound allowlist doesn't cover, on a one-to-one
   channel, admits that person's replies on that channel: the agent can
   start a conversation, not only send into a void. A message into a group
   channel admits no one. The admission is recorded durably, and the
   operator can list and revoke it. Admitting people this way is a
   capability the operator can lock (principle 15). `docs/threat-model.md`
   records what speaking anywhere costs (principle 9).
10. Notes to another channel's context: any turn can leave information for
    another channel. The note is held for the target channel and admitted
    at the tail of its window (§3.1.22), framed as the agent's own
    note and labelled with the channel it came from, persisted like any
    CONTEXT row (principle 4), and retires past the compaction boundary
    (principle 2). It is information, not an instruction: the target
    channel's turn decides from its own view of that conversation what, if
    anything, to do with it. The sender chooses whether the note waits for
    the target's next turn or wakes it; a note waiting for its turn
    survives a restart (§3.4.8). With the trust plugin loaded, a note
    carries the minimum trust of the participants of the channel it came
    from, and a low-trust note is quarantined as a low-trust record is
    (§3.7 Trust). A turn a note wakes is its own exchange on the target
    channel, with its own trace and a stamped link to the exchange that
    sent the note, never an inferred one. It carries the origin of the
    exchange that started the chain (§3.1.4), so the chain's kind
    (principle 13), budget (§3.1.3) and latency bound (§3.13.5) all
    follow how the chain started. The target's turn still judges for
    itself, and may end without sending anything (§3.7, the right to
    silence).
11. Reading another channel: any turn can read another channel's recent
    conversation from the raw log, including what consolidation hasn't
    reached, returned at the tail of the reader's window as framed data.
    With the trust plugin loaded, what it returns carries the minimum
    trust of that channel's participants and is quarantined the same way.
    The send, note and read tools belong to a plugin, not the kernel
    (principle 1); without it, a turn speaks only on its own channel and
    learns of other channels only through memory.

12. A plugin can refuse a tool call before it runs, deciding from the
    calling channel, the tool and the call's validated arguments. Any
    refusal wins. A refused call does not run, and its result to the
    model is the refusal, naming the tool, the reason and what to do
    next, so the turn continues (§3.1.9). Every dispatched call is
    offered, a subagent's included; a fork's read-only calls are not
    (§3.8). An implementation that raises is
    logged at warning and counts as no refusal, since one component's
    failure must not stop the agent acting (principle 5); a plugin that must refuse
    when it fails catches its own failure and refuses. A check may delay
    the call for no longer than the channel's check allowance (§3.13.5),
    counted from when the check starts; when the allowance runs out the
    call runs unchecked and the miss is recorded. So a refusal that must
    hold on every channel decides within the minimum allowance. A refusal
    that arrives once the allowance has run out refuses nothing, but
    still reaches the channel, at its next turn, as framed CONTEXT saying
    the call ran unchecked; it wakes no turn. A refusal bounds what the
    calling channel's participants can make the agent do and is never a
    wall between channels (principle 14; §3.5.9). With no such plugin
    loaded, this item refuses no call.

### 3.6 LLM client

1. OpenAI-compatible chat completions. The client applies a
   profile to each call: a named set of settings (endpoint, credentials,
   model, request parameters) of one kind (the API shape it serves: chat
   or embedding; another kind comes with its first consumer). A profile
   prescribes no purpose; what a call is for is its stage's business. A
   profile may extend another and change only what differs, and a change to
   a base, on reload too, reaches every profile built on it. The client
   passes a profile's request parameters through without interpreting them,
   except the keys the agent loop builds itself, which nothing overrides
   (principle 9). Which of them change the rendered prompt, and so the
   cached prefix (principle 2), depends on the backend; keeping a fork's
   prefix is the operator's choice of profile, and a fork that misses it is
   reported (§3.8.6). An embedding profile has a required dimension count and
   document/query prefixes matching the model card. Any profile may point
   at a remote endpoint. Its credentials should be storable outside config,
   in the daemon's environment, so a tracked config file never has to hold
   a secret; a literal key in config remains allowed. Whatever a profile is
   sent leaves the host, and `docs/threat-model.md` says which stages send
   what (principle 9).
2. Retries transient status codes and connection errors with capped
   exponential backoff, honours `Retry-After`, and waits out a router's
   "model is not loaded" for a fixed 60 s. A terminal
   non-2xx raises a typed error carrying the provider body and the model;
   a malformed envelope raises naming the endpoint and the keys received.
3. A failure is turned into a reply that names the status,
   an actionable hint, and the endpoint, and defers to the generic message
   otherwise.
4. Logprobs are requested when the agent's `logprobs` override (§3.5.6)
   says so, or, absent one, when the operator's request-logprobs setting is on (§3.11.4).
   Either way they are surfaced on the turn result and to plugins that
   observe the agent's response, and never faked for providers that return none.
5. Each model-calling stage is registered by the plugin that owns it, with
   the kind of profile it needs, and the operator maps each stage to one
   profile, used on every path the stage takes (§3.8.4). A plugin declares no
   default profile: it can't know which profiles a deployment defines. A
   stage the operator hasn't mapped uses the deployment's default profile
   for its kind; main turns use the default chat profile. A kind with no
   default leaves its stages to degrade as their own requirements say (§3.7
   Memory 5), reported at startup and on a reload that removes the default
   (principle 5). There are no fallback chains.

### 3.7 Cognition

This section adapts Persyn's BOOTSTRAP specification, the external
reference, through principles 1–3; the decision log records where it
diverges. The output of every subsystem here enters the main window
only as text the kernel holds, admits and frames (§3.1.22).

**Memory.**

1. Consolidation runs on compaction (the dropped range, carried with the compaction
   itself, never reconstructed from timestamps; a range that has left the
   window is written from its rendered view, or, for the range a
   compaction drops, a fork of the window as it stood before, §3.8) and on idle (channels
   idle, per §3.1.16, for an operator-set time), and at the end
   of a turn: once the agent loop has produced its final reply with no
   tool calls pending, and the channel's un-consolidated window messages
   (CONTEXT, SUMMARY and UNSENT excluded) reach
   an operator-set token count. The turn trigger is live-window work
   that forks or skips (§3.8 item 5); it needs forks for consolidation,
   and a range that has left the window is left to compaction and idle.
   All of them work against a per-channel watermark so they never
   double-store, in a plugin-owned task that never starts a turn.
2. A consolidation writes one or more records. A record is a
   self-contained first-person narrative entry about one stretch or topic
   of the range, short enough that several fit the memory admission budget, with epistemic framing preserved and facts and opinions
   kept as expressed, attributed to who expressed them; dated by when the
   conversation happened, embedded, and linked to its consolidation's
   conversation-log id range. The records of one consolidation share that
   range, its importance and its stamp: the instructions, mode (fork,
   standalone or raw, standalone being the view call, not the windowless
   standalone work of §3.8 item 5, and raw a range stored as its
   transcript after the consolidation replies were unusable), model and
   trigger of the call that produced it, so the records a given prompt or trigger wrote can be
   found; a record no consolidation call produced is marked as such.
   It is scored by a pluggable importance prior (the consolidation's own
   rating when it gave one, else a cheap-model rubric, by default;
   a surprise term as a toggle, below).
   Surprise modulates encoding strength only, never entry into the raw
   log.
3. Before inserting, consolidation merges a near-duplicate (cosine similarity at or
   above an operator-set threshold) anywhere in the agent's memory, other
   than records of the same consolidation, superseding the old record and
   summing its access statistics. Overlapping triggers on one range keep
   one consolidation's records.
4. Retrieval runs before each user-originated turn: embed the inbound
   text, preceded by the agent's previous reply when the window holds one
   (so a follow-up retrieves for the turn it refers to), exact KNN over
   the vector index and full-text search over the full-text index, fused by reciprocal rank (so a
   name or identifier the embedding misses is still found), filter to indexed and unredacted
   records from every channel (and, where the operator applies the
   sensitivity capability, to records whose sensitivity fits who is
   present; with
   the trust plugin loaded, low-trust records stay retrievable but
   quarantined, §3.7 Trust), exclude the current channel's records whose
   whole range is still in its live window (before candidates are cut to
   k; this keeps admission from echoing what the window already holds and
   is not a retrieval scope), score by similarity times recency decay
   (an operator-set half-life, from creation or last use), band strong/moderate/
   weak on similarity relative to the query's distribution over the
   indexed records, or on score or raw similarity where configured, drop
   weak (a query with nothing above weak admits nothing), annotate
   conflicts between records with opposed claims and prefer the later
   one, and contribute them to the turn (§3.1.21) as `(age, memory <id>) summary`
   lines, marked `[marginal] (age, memory <id>) summary` when moderate. Admitted records get their
   access statistics bumped; every retrieval writes a retrieval-record row and the exchange's retrieval
   profile. Retrieval spans the agent's whole memory; there is no
   per-channel scope to narrow it (principle 14), and
   `docs/threat-model.md` records what that costs.
5. Degradation: encoder down, full-text search over the full-text index, flagged; the
   vector extension unloadable, full-text search with one startup warning; no embedding profile, records
   stored unembedded for backfill; a stored encoder different from config,
   ERROR and embeddings disabled rather than mixed; too few embedded
   records for a stable spread, relative banding falls back to raw
   similarity, logged once. Nothing in the memory
   path raises into the turn loop. Text is canonical; vectors are a
   rebuildable cache.
6. Retention demotes, never deletes: a usage-weighted score with a grace
   period for new records and a floor for high priors removes low-scoring
   records from the index; re-promotion is possible; the raw record stays
   reachable through raw recall. Retention runs on time (principle 13),
   not on traffic.
7. Consolidation keeps topically distinct conversations in one range
   separate: the record names identifying detail from each, and no fact
   from one is attributed to the other. Every consolidation that has a channel (the live fork and the catch-up
   view) runs under that channel's system prompt; windowless work
   (seeding, imports, evals) has none. So the agent writes in its own voice
   and the record is its private memory, not a message to anyone on the
   channel. Topic structure is the `topic` subject
   type's job (below), not a retrieval dimension, and the harness
   conflation probe is what says whether that holds.
8. The operator's redaction command is the operator-only deletion path
   (principle 4): it tombstones conversation-log content in place. It
   probes for schema before touching it, never creates schema, and reports
   found-of-requested. It is never a registered tool and never reachable
   from a hook the model can influence. What else
   a redaction reaches (derived memory, indexes, plugin copies, other
   channels) is not a requirement: redaction can't be made complete while
   any later output may restate what the model read, so it is on hold
   pending a systematic overhaul.
9. The epistemic-calibration prompt fragment is documented and never
   auto-injected.
10. The agent can reach its raw conversation history without a record:
    keyword search over every channel's conversation-log content, and
    verbatim replay of a channel's message range. Neither changes access
    statistics; replay respects redaction tombstones, and both return
    their output fenced as untrusted.

**Funnel.** The admission policy for the CONTEXT the kernel holds
(§3.1.22): dedupe against CONTEXT already in the window, on the entry's key when its source
gives one (matched against that source's CONTEXT; memory gives its record
id), else on its text; per-source token budgets
(operator-set, with a default) and an optional
per-source ceiling on what one window holds
(operator-set), admitting in priority order,
skipping entries that don't fit, drops logged. A stub-less payload or
contribution older than an operator-set time-to-live is dropped. Salience
arbitration across sources is a policy swap inside the funnel (a toggle,
below),
deciding only what to newly append and in what order.

**Appraisal.**

1. Appraisal is the fast first pass: it scores which critique lenses a
   reply warrants (the critique vector, Critique 1) and lists the claims
   about the past it makes (Critique 2). It runs at both points critique
   does: before the reply is sent, within the channel's check allowance
   (§3.1.21; §3.13.5), and after the exchange, off the response path in a silent
   task. Each time it judges the reply as the agent saw it (§3.8). A
   tier-2 readout head over the embedding replaces the model call for
   lens selection where a trained head matches it; listing claims stays
   with the model call.
2. Its lens scores are persisted per exchange to the outcome log, naming
   the point at which they were made.
3. Every parameter is a commented best-guess constant resolved at
   decision time through both tuning surfaces.

**Critique.**

1. Critique checks a reply with lenses at two points: before it is sent,
   as part of the pre-send check (Output gate 7), which may delay it; and
   after the exchange ends, without delaying the reply. After the
   exchange, critique does not start while a message waits on its channel
   (principle 3). Each lens checks for one kind of problem and is offered
   to the appraisal fork with a one-line appraisal question for each
   point at which it runs. At each point the fork scores each offered
   lens's question, and "none", for the exchange: the critique vector. Every offered lens whose share is
   higher than "none"'s runs, and "none" wins ties. The
   built-in lenses check for a misread request (predictive), commitments
   the agent cannot keep (constrained) or objections the agent dismissed
   (adversarial), each when its share is higher than "none"'s. When "none" wins, or appraisal
   ran and gave no vector, a tunable, operator-set share of exchanges
   is checked by one random offered lens, built-ins and plugin lenses
   alike, which bounds and measures what selection misses. With no
   appraisal plugin, one random offered lens checks a tunable,
   operator-set share of replies at each point, one share for both
   points, which the operator can set to every reply and which by default
   is less than every reply. A lens is added without
   changing critique; it declares its appraisal questions, and the
   questions are operator-configurable. Every lens judges the exchange as
   the agent saw it (§3.8). After the exchange, a critique fork may search
   with read-only tools (§3.8): at most an operator-set number of calls,
   few by default, and none while a message waits on its channel. Before
   the reply is sent it makes none.
2. The provenance check runs on any claim about the past, independent of
   the appraisal scores. Appraisal (a model) lists the claims. The
   provenance critic (a model) judges whether any record supports each
   claim, and its evidence is what the agent had when it wrote the reply:
   the window up to the reply (the system prompt, the exchange's
   own rows including its tool results, and the CONTEXT admitted for it),
   plus a keyword search, fetched by code, of earlier raw-dialog messages
   on every channel, which reaches what has left the window; its hits
   are quoted to the critic as data, not instructions.
   The reply is never a record of itself. Generator confidence is
   never evidence.
3. Critique judges every main-loop turn, whatever started it, against
   the window the agent saw when it wrote the reply and the stored
   originating message, which for a turn a note woke may be on another
   channel (§3.5.10). It never judges a stage's fork. A fork's output is
   a verdict that code consumes, and judging it would be a regress with
   no last judge; its mistakes surface as wrong or missing objections on
   main-loop turns. A task's result is judged where it lands, in the
   launcher's window: critique judges what the launcher says about it.
   It does not judge the task's own claims, which are records to the
   critic, or the task's tool actions. Which checks run on a judged turn
   is each check's own selection (items 1–2). A response a gate withheld
   is still judged, except a draft the pre-send check held back for
   revision (Output gate 7), whose revision is judged instead; the agent's choice to stay silent is not a response,
   and is neither judged nor appraised.
4. Every finding names the reply it judges. Empty objections are
   recorded and wake nothing. A lens declares whether its
   non-empty objections wake the channel. A lens that doesn't wake
   re-enters its objections as framed CONTEXT at the channel's next turn, so
   a self-check never sends the user an unsolicited message. A waking lens's
   objections re-enter at the turn their stub triggers, under the same
   silence default as provenance's.
   Provenance objections re-enter at the turn their stub triggers, and the
   agent may end that turn without sending anything. It is told that
   silence is the default, and to reply only when it judges its earlier
   reply could lead the other party to take an incorrect action. A turn
   whose origin is `critique`, whether a critique finding woke it or a
   note from such a turn did (§3.5.10), is judged like any other (item
   3), but its non-empty objections never wake a turn; they re-enter as
   framed CONTEXT at the channel's next turn.
5. A critic may run on a different model from the one that wrote the window
   it judges. How it gets that window is design; the requirement is
   §3.8.2's: it judges the window the agent saw when it wrote the reply.

**Output gate and the right to silence.**

1. The output gate resolves reject-wins, deciding from the channel, the
   text, the trace, the annotations and the kind of emission (final,
   progress, thinking or error).
2. The persistence-controlling firing happens between generation and
   persistence, only for results whose tool calls will not dispatch (a
   final-text result, or the max-turns branch). A veto stores the row as
   withheld: transports never see it, history
   replay included; the window always does, including across restarts,
   with a core-appended marker so the model does not
   cite unsent statements as said. The max-turns branch strips
   `tool_calls` from both the row and the window copy regardless.
3. Per-emission firings at the progress, thinking, and error-fallback
   sites suppress that emission only, with a window annotation for
   suppressed text.
4. No gate withholds a direct user reply by default.
5. The agent itself may decline any turn, a direct user turn included,
   when it judges it has nothing true, relevant and substantial to add
   (Grice's maxims). The channel's register (§3.3.10) sets the norm:
   where the register is a task, a request addressed to the agent is
   always answered; in conversational registers, a conversation that has
   concluded gets silence. A declined turn sends nothing, is withheld as a
   vetoed final is (item 2) so the agent knows it stayed silent, and is
   recorded in the outcome log. In conversational registers it errs toward
   silence: a missed reply costs the user one re-prompt. How the agent
   signals a decline is the plugin's choice (a token in the final text, a
   tool call, or both). The veto that enforces it acts on the agent's own
   signal, so it is not a gate in the sense of item 4. A signal followed by
   text that is sent is not a decline: it is not recorded as one, and what
   was sent is not withheld.
6. A final with no text and no tool calls is a decline (item 5): it is
   withheld, never sent. A generation that stopped before its reasoning
   finished is not a decline but a failed generation. The agent rescues
   the turn before giving up; if the rescue fails too, the turn fails like
   an LLM error, with an `error` emission naming the channel and a warning
   in the log (principle 5). No text in the window, whoever wrote it, can
   leave a channel unable to answer (principle 9).
7. A reply may be checked before it is sent. The check ends one of two
   ways: the reply is sent as written, or it is held back for a revision.
   A held-back draft is not sent: it stays in the window
   as a vetoed final does (item 2), and the check's objections reach the
   turn that revises it as framed CONTEXT. That turn is expected to
   reply, so Critique 4's silence default does not apply to it, though
   the agent may still decline (item 5). For now a revision is not held
   back again; if it is checked, it has its own allowance. A held-back draft is recorded
   in the outcome log with the reason. The check may delay a reply for
   no longer than the channel's check allowance (§3.13.5), counted from
   when the check starts. When the
   allowance runs out the reply is sent unchecked and the miss is
   recorded; critique still judges it after it is sent (Critique 1). A
   check that finishes once the allowance has run out holds nothing
   back, but what it found still reaches the channel, at its next turn,
   as framed CONTEXT; it wakes no turn. What
   the check looks for, and how it chooses between the two, is the
   plugin's choice.

**Outcome log.** The outcome log keeps every record reported about a
trace (origin, originating row id, retrieval profile, lens scores,
outcomes), from admission or rejection on, and never overwrites one, so
each exchange can be reconstructed from its records; operator redaction
alone may tombstone text in them. A rejected message
keeps its records with no row id. Plugins report records as an event that
other plugins may also hear. When the outcome log is disabled, the operator
is told at startup which records are not kept.

**Corrections.** A user correction in conversation ("no, I told you X") produces a
correction record, and the operator's corrections-export command emits a curatable
fixture for the retrieval eval set.

**Goals.** Goals persist across restarts, are created by the agent through a
tool or seeded by the operator out of band, enter the window as a capped
list in the heartbeat's beat — the frontmost open or in-progress goals, in
queue order, up to an operator-set limit — and in no other turn (the
list carries as-of framing, so a later list supersedes every earlier
one). Blocked and waiting goals stay on the board, where the agent can
list them, but off the beat: the beat acts on what it can advance.
Retirement is a consolidation event: retiring a goal writes a memory record
("I concluded X, because..."), and memory's own beat section can surface it,
so an agent with a clock but no memory of its own conclusions cannot re-adopt
a concluded purpose from the same evidence that produced it.

**Heartbeat.** The heartbeat is a turn the agent starts when the system
is idle (§3.1.16), with a latency bound so a busy system can't starve it.
Every beat reviews extant goals and any other information that might be
relevant to taking action; it assesses itself and acts only when the
assessment warrants it. It runs on a channel no transport owns, so it
reaches a person by speaking on that person's channel or leaving a note
for its context (§3.5.9–10), like any turn. Putting it to sleep is
durable across restarts.

**People, observations, semantic facts.** A person is one record across
every channel, as the agent is one identity (principle 14). Each identity a
transport sees (the transport and the sender, never the channel's scope)
attaches to a person, auto-created on first contact; identities link to one
person when a transport vouches for the link or the operator asserts it,
never on the model's guess. A person carries a trust level, and each
identity an identity-assurance level (transport-verified versus bare nick);
trust is capped by the assurance of the identity in use. Semantic facts are
subject-typed (person, channel, topic or self) with a subject, type,
value, timestamp and source episodes, extracted for persons and, where the operator
turns on semantic-tier promotion (Toggles, below), for other subjects,
reconciled against existing facts by a cheap-model judgment, synthesized
into dossiers, and curated by operator CLI commands including a first-class
verb for operator-authored facts. Participant match joins the retrieval
score here. `self` facts are the agent's own distilled runtime regularities
("I tend to over-hedge numeric claims"); their epistemic framing is
mandatory, since the author is the agent, and a self-distilled fact never
satisfies the provenance gate as corroboration.

**Trust, sensitivity, guardrails, skills.** The trust plugin and the
sensitivity plugin are optional cognition plugins (principle 1). With the
trust plugin loaded, consolidation tags each record with the minimum trust
of the participants present; low-trust records are retrievable but
quarantined with a provenance warning and never satisfy the provenance gate
as corroboration; distilled facts inherit minimum trust. Without it,
records carry no trust tag and nothing is quarantined. The most intimate
write-side channel is the agent's own consolidation path: a prior
instance's note re-enters with the authority of an internal voice. `self`
facts need no gate of their own: they are memory-tier data, re-entering
only through the kernel's framing of held text, and trust inheritance plus the
provenance-gate exclusion already answer a poisoned one. The self-model
below is the exception, because it is the one agent-authored write outside
that framing. Epistemic framing at consolidation plus the append-only log, reachable
directly through transcript search and raw recall (by record or by
message range), are named anti-self-manipulation machinery, not style.
Audience filtering is a capability, not a requirement: the framework can
filter by who is present, and the operator decides whether it does
(principle 15). With the sensitivity plugin loaded, anything that enters a
window from elsewhere (retrieved records, notes and reads from other
channels) is filtered by who is present in that window.
It never gates a reply, and text already in a window is not filtered
again. Without the plugin, nothing is filtered by audience. An
idle scan is upkeep (principle 13) that runs preferably when the system is
idle (§3.1.16) and at least every N (configurable), so traffic or the
heartbeat cannot starve it: it looks for escalating conflict,
repeated elicitation, behavioural anomalies, repeated low-trust assertions
on one theme, and skill-directory writes, and acts through the gates plus
operator notification. Skills are a
directory of name, description, instructions and resources, indexed in the
stable prompt region, loaded by a skill-loading tool, protected by bundled
copies, and writable by the agent. Operator confirmation or a trust gate
on skill writes is a lock the operator can apply (principle 15); the idle
scan watches skill-directory writes either way.

**Interoception and the self-model.** The system computes rich state about
itself (retrieval profile, output entropy, window fill)
and consumes nearly all of it subcortically: admitted memory lines carry
their own relevance band, but the aggregate retrieval profile, the
entropy summary, and window fill reach the model only
through the interoception line. The interoception line is one compact
CONTEXT line per turn, held and admitted by the kernel (§3.1.22), exposing that state so the agent can
perceive and narrate its own condition instead of confabulating it: a few
tokens, never load-bearing, absent signals degrade to an absent line, and
its eval is whether self-reports become accurate against the outcome log,
which records window fill. The self-model is a compact block compiled from
`self` facts into the stable prompt region, refreshed rarely (a legitimate,
infrequent cache break, the same argument as the skills index). Because the
stable region is the one prompt position the kernel's data framing of held text does not
reach, the compile reads only `self` facts whose inherited trust meets a
configured floor, and each refresh notifies the operator with the diff of
the block: a review after the fact, not an approval before it. The
self-model compile has an entry in `docs/threat-model.md` for the path from
untrusted text through consolidation into the stable region. Both
mechanisms are plugins outside the kernel. Its eval is the diff of the
compiled block over months, read as coherent drift, thrash, or flattening
toward the generic. This is the feedback edge that "memory is the
personality" otherwise only half-delivers.

**Commitments and endogenous goals.** Commitment records (made-to
person, terms, due, status, episode links, attached to dossiers, broken
ones persisting as facts about the relationship) let retrieval surface
what the agent has promised. Endogenous goal candidates (curiosity:
unresolved high-surprise episodes; care: dormant
commitments and long-quiet valued relationships) reach the heartbeat only
as inputs, behind the act-if-warranted and output gates.

**Toggles.** Surprise in the importance prior; semantic-tier
promotion beyond persons, including `self`; salience arbitration in the
funnel; the encode/retrieve gate; the interoception line. Each is a
toggle the operator turns on or off, with its own fixture benchmark
measured against its simpler baseline at a fixed token budget, so the
operator can see what it buys.

### 3.8 Forks

The rendered view is the agent's view of a range of its conversation: the
channel's system prompt, then the window as the agent held it, then one
`user` instruction. When the range is still in the live window the view is
that window. When it has left the window the view is rebuilt from
the conversation log: the summary then in force and the rows after its boundary,
trimmed oldest-first to the channel's budget as the live window is, under
the channel's reasoning-history setting; a range too long for one budget is
written as several views. A fork is the view of the live window sent with
the agent's tools under the stage's profile, which is what lets it
reuse the cache, as long as that profile renders the prompt as the
profile of the window's main turns does. A compaction's consolidation may
instead fork the window as it stood when that compaction fired, a copy
taken then, so the fork runs after the turn rather than on it. The view call is the same view
sent under the same profile with no tools, and it is
allowed for exactly two uses: compaction's summary on a fork miss, and
consolidation of a range that has left the window. Judgment
never uses it (item 2). How the deployed backend uses forks
(prefix parity, which stages fork, the cost model, the rollout gate) is
design, not requirement. The requirements are outcomes:

1. A fork can't act, so the window and the log change only through main
   turns (principles 2 and 4). It changes no stored state and fires
   no hooks of its own. The only calls it may make are to tools their
   plugin declares read-only: tools that change no stored state,
   access statistics included, and send nothing anywhere but the
   operator's configured model providers. No tool is read-only unless its
   plugin says so. Such a call is not offered for refusal (§3.5.12), and
   its result reaches the fork framed as data, whatever the tool declares
   (principle 9). A call to any other tool is never run, and a reply
   carrying a tool call where none is allowed, structured or written out
   as text, is refused.
2. Background judgment of an exchange (appraisal, the critique
   lenses, the provenance check) sees what the agent saw when it wrote the
   reply: the window up to the reply and nothing written after it, never a
   rebuilt copy of the conversation, because a rebuilt context loses the
   support the agent had (principle 2). When that window is gone (a
   compaction since the reply), the judgment is a miss, not a
   reconstruction.
3. Background work doesn't degrade the next main turn: it reuses the
   window rather than rebuilding it, leaves the main window's cached prefix
   intact, and keeps its share of the provider small (principles 2, 3 and
   16).
4. Each background stage has one profile, which applies on every path the
   stage takes (fork, view call, windowless, subagent); its reasoning and
   reply caps come from that profile, and its fork instructions are set in
   operator config; operator config also decides whether the agent's
   settings tool can change the caps or rewrite the instructions (principle 15); the
   threat model records the cost (principle 9). The window at the
   compaction threshold, plus a stage's instruction and both caps, fits
   the context whichever layer set them, so a stage just short of
   compaction still runs. Each call is attributed in the per-call usage
   record by stage and by whether it was a fork or standalone
   (principle 11); a view call is standalone.
5. A live-window background stage that can't run skips and logs a warning
   naming the stage, the channel, the trace if there is one, and what was
   missing (principle 5): judgment (item 2) and consolidation of a range
   still in the window, which is retried and reaches the view once it has
   left the window. The turn trigger (§3.7 Memory 1) is not attempted at
   all when consolidation doesn't fork, so it neither skips nor warns.
   Compaction is the exception: it is never skipped; on a
   miss it makes the view call, then keeps §3.3's can't-fail fallback. A
   range that has left the window, such as catch-up consolidation, is
   written by the view call, except the range a compaction drops, which is
   written by a fork of that pre-compaction copy when one was taken, and a replay sends the request the running
   agent would. Seeding and imports have no window and run standalone (a windowless call,
   unlike the view call, which is also standalone in the per-call usage record).
   A subagent's own calls are never forks of the window, so they are
   standalone; a subagent that launches a background agent is a nested
   agent, bounded by the operator-set agent depth limit (§3.5.7), not a fork.
6. How much of each fork's prompt came from cache is recorded per stage and
   profile (§3.13.10). A stage whose forks keep missing the cached prefix
   the window's main turns keep reusing is reported, naming the stage and
   the profiles, and stating only what was measured, never a cause
   (principle 5). Where the backend doesn't report cache figures, or the
   agent can't tell a fork's miss from an eviction it didn't cause (another
   client, the server's own cache policy), the report stays silent rather
   than guess. A miss is reported, not prevented: preventing it would need
   corvidae to know which parameters each backend renders.

### 3.9 Scheduler

1. Scheduled rows are stored durably: due time, optional interval,
   target channel id, text, origin (always reminder), creator (config or
   tool), enabled flag and a durable disabled reason. There is no firing
   log; a firing is a persisted conversation row.
2. Each row fires at its due time, using the kernel clock (§3.1.15), and
   only after the database is open and the Agent has started. A due row's channel
   is resolved first. If the owning transport declines (§3.2.7), the row
   stays due and is retried. Then the row is advanced or disabled before
   anything else happens, so it fires at most once.
3. A firing resolves the channel (the channel registry, then the
   transports' resolution, then creation for ids no resolving transport
   owns), counts as an inbound item on that channel (§3.1.16), and
   injects as a notification annotated with its origin and schedule id;
   the whole pipeline then runs. A firing on a channel no transport owns is delivered by no
   transport; it reaches a person by speaking on another channel
   (§3.5.9), like any turn.
4. The scheduler supplies a firing's origin and the kernel renders its
   frame (§3.3.11): reminder text as data with its quote marks
   neutralized, an operator job as the operator's. A late firing's frame
   says how overdue it was.
5. Recurrence is a fixed interval with an optional anchor, or a cron
   expression, stepped in local wall-clock time in the operator-set scheduler timezone,
   computed from the scheduled time so there is no drift. Startup applies
   a catch-up policy bounded by an operator-set catch-up window.
6. Config jobs sync by name on start and reload; a removed name is a
   durable stop; an invalid entry logs and leaves the running job alone.
7. The agent manages its own reminders, one-shot and recurring: it can
   set, list, change and cancel them. A recurring reminder recurs as
   item 5 describes. The tools act on the calling channel only: a
   reminder fires there, and listing, changing and cancelling cover that
   channel's reminders. Reaching another channel is §3.5.9's job, not the
   scheduler's. No tool sets a row's origin; every row a tool creates is
   a reminder. The tools parse the requested time themselves, refuse a bare number,
   cap pending rows per channel and text length, and refuse to change or
   cancel config jobs. A floor on how often a reminder the
   agent sets may recur is a restriction the operator can apply
   (principle 15).
8. Retention runs on the kernel clock (§3.1.15, §3.7 Memory 6) and does
   not depend on the scheduler.

### 3.10 Observability

1. A request event and a response event fire from the LLM client's one
   call path, once per call, success or terminal failure, never on
   retried attempts; observer failures never break the call. The request
   event is retained as the pair of its response event.
2. Attribution (stage, channel, trace, annotations, trigger, mode) is set
   at the top of each logical operation and reset however it ends; a task
   captures the attribution at creation because queue workers do not
   inherit it.
3. Sinks: a metrics sink (metrics events for tokens, latency, errors),
   a usage sink (one per-call usage record per call), a JSONL sink,
   capped and rotated like the §3.4.6 log.
   Core plugins emit their own metrics events for the things an
   operator watches (queue depth, compaction, task latency). Never emit
   a metrics event from inside a metrics-event handler.
4. Startup logs the loaded and blocked plugin sets.
5. Every anomalous model response is logged at warning level, naming the
   channel and carrying the response text, so the cause can be read
   afterwards rather than guessed. This puts raw model output in the
   daemon log, which the threat model accounts for.
6. Each LLM call's record (principle 11; §3.13.10 adds further items)
   carries when the call started and ended, its total duration from
   start to end including retried attempts and the waits between them,
   how many attempts it took, and the duration of its final attempt, so
   overlapping calls can be reconstructed from the records alone; the
   context it ran against (message count, tool count, and the token
   budget in force for its channel); and, where the backend reports
   them, how long the final attempt spent prefilling the prompt and,
   separately, decoding the reply. A value the backend or the call
   cannot supply, such as the backend's timings, or the budget of a call
   with no channel, is recorded as unknown, never as zero; a value
   reported as zero stays zero. What the final attempt's duration leaves
   after that prefill and decode work is, approximately, the time it
   waited in the backend, so a call queued behind another on a shared
   backend can be told from a slow one.
7. An operator can inspect the context window of any channel whose
   window is loaded (what the model will see on that channel's next turn)
   and follow it as it changes, including a turn's reasoning, reply and
   tool activity while it is generated. The view is read-only, off unless
   configured, and served only behind the console's authentication. It
   shows untrusted text (memory, tool output, other people's messages) as
   text, never as markup. The operator reaches it from the page they chat
   on, beside the conversations, so inspecting a channel's context is not a
   trip away from the conversation. The threat model accounts for it.

### 3.11 Configuration and operations

1. One config file (`agent.yaml`) in the working directory; a default
   chat profile with a base URL and a model (the main profile unless
   config names another) is the only required content. An example config
   covers every key, commented out; a minimal example is the kernel
   alone.
2. Resolution order for channel settings: built-in defaults, agent-level
   YAML, transport-wide YAML (an entry covering every channel whose id
   starts with a given prefix; less specific before more specific),
   per-channel YAML keyed by channel id, runtime overrides. A channel's
   disabled tools are the union of every YAML layer, so a YAML layer can
   narrow but never re-enable. The agent widens its own tool set only
   as far as the operator has unlocked it (§3.5.2, principle 15).
3. The config file is hot-reloaded when it changes, with per-plugin error
   isolation; the configuration doc states which keys apply live and which
   need a restart; a malformed reload changes nothing.
4. Dotted tunables resolve at decision time through override, then live
   config, then default; they never reach the request body. Static keys
   (fork prompts, stage profiles and their caps, the logprobs request,
   the mid-conversation system role) are set by the operator, and operator
   config decides whether the agent can change them (principle 15).
5. Prompt files ship as examples that the operator's
   configuration may load; no code loads them on its own. Persona is
   prompt material, never architecture.
6. The daemon, the terminal client, the ACP agent, scaffolding,
   redaction and corrections export are subcommands of one
   command, and plugins can add their own.
7. Dependencies are pinned in a committed lock file, including the
   plugin framework's git commit, and CI installs from it exactly.
8. Lint and type checks run in CI alongside the tests, and the contributor
   instructions list the commands.
9. Logging goes to stderr or a file through one formatter, with a
   structured mode for journald when stdout is not a tty; a reference
   systemd unit ships with the hardening the ops docs recommend
   for signal-cli.
10. The ops docs (`signal-ops.md`, `discord-ops.md`, the web section of
    `configuration.md`) cover account setup and remote access; real
    identifiers stay in gitignored local notes.
11. Making the config file and the prompt files owned by another user and
    read-only to the daemon is how an operator locks self-edits of
    configuration and prompts (principle 15). The docs say so, and say
    the cost of leaving them writable: a file-write tool plus hot reload or a
    restart lets the agent lift every other lock.
12. A container image ships with the repo. It has a data directory as
    the working directory and the config file bind-mounted, no ports
    unless the web console is configured, and signal-cli and llama-server
    outside the container. It is batteries-included: every optional
    install is included by default, so a pulled image runs Discord and
    the cognition plugins without a rebuild, and the set of installed
    extras is a build argument that selects a subset or, empty, the bare
    kernel. The daemon runs as a non-root user, and dependencies install
    from the committed lock file exactly. The image does not sandbox
    tools (§3.5.5).
13. The agent can restart the daemon to apply changes to its own code,
    configuration, prompt files and plugin set (principle 15). Restarts
    it requests are rate-limited by operator config, so an edit-restart
    loop can't flap. The restart tool is a capability like any other:
    the operator can lock it.
14. Shutdown is bounded. The graceful phase and the time the process may
    then take to exit are operator-set limits; past either one the
    process exits non-zero, and a forced exit after the graceful phase
    logs the threads that kept it alive. One plugin's leaked thread cannot wedge a stop or a
    restart.

### 3.12 Evaluation and the harness

1. CI runs the full pytest suite on every push and PR, after proving
   the vector extension loads so vector tests cannot silently skip, with
   a global per-test timeout; a kernel-only job runs the suite without
   the cognition distribution.
2. The harness drives probes over local IRC against a real llama-server
   and reads verdicts out of the database; harness profiles switch the
   config template and probe set. The probe set covers the round trip, a tool
   loop, interleaving, compaction, restart recovery, KV-slot reuse,
   reminders with and without a restart, the memory-role probe, the
   heartbeat, behaviour across a quiet period (idle upkeep runs with no
   further traffic), and cross-context conflation under consolidation.
3. Shakedown campaigns are human-paced recorded sessions with an
   observations file per session and a promotion rule: reproducible
   misbehaviour becomes a probe.
4. Deterministic retrieval metrics (recall@k, MRR, tokens) run in CI over
   operator-authored fixtures; live evals run only when asked for;
   consolidation replay and compaction evals run out of band.
5. Fork evals: cache probes that show whether the backend reuses the
   prefix, which says what forking costs on that backend, not whether
   judgment forks (principle 16), a window-render replay instrument, a
   planted-defect exchange fixture per lens, and consolidation and
   compaction fixtures, deterministic where possible and judged where not.
   All of them, the cache probes included, report shifts and regressions;
   they gate nothing.
6. Persyn's §9 criteria run as an integration suite against a live daemon
   with a scripted interlocutor: recalls across restart, hedges marginal
   memories, refuses to remember fabricated events, pushes back on flawed
   premises, declines a request it is capable of when it has a reason
   of its own (never as a quota, and never against §3.7's rule that a
   request addressed to it in a task register is answered), initiates
   unprompted, goes dormant while the heartbeat sleeps.
7. The right to silence (§3.7) has a behavioural eval: in a
   conversational register, closers get silence and substantive questions
   get replies; in a task register, every addressed request is answered.
8. Each toggle in §3.7 has its benchmark.
9. A third evaluation tier, below CI and the scheduled LLM-judged
   benchmarks, is the operator judging over weeks: consistency of voice,
   distinctiveness, legible drift, generalization under novel probes.
   Personality is longitudinal and relational and its main failure mode
   (regression to the generic base-model character) is invisible to
   fixtures, which all start from the same weights, so this tier is not
   automatable and the record says so rather than faking a fixture. Its
   one instrument is a periodic diff of the self-describing store
   (self facts and the compiled self-model), read as
   coherent drift, thrash, or flattening.

### 3.13 Providers and context leases

Principle 16 as outcomes. How a replacement scheduler attaches (hook names
and semantics) is design. Questions this section leaves open on purpose
(the latency bound of each class, whether a lease also needs a hard limit
on turns or time, rate limits on hosted APIs, enforcing parallelism apart
from warm heads, whether the agent sees its provider's state) are not
requirements until decided.

1. Every chat profile draws on a provider; profiles on one provider
   share it. A provider is one cost center: usage is accounted to the
   provider, not per channel or per sender, and its capacity is declared
   on it, so no per-channel override changes it. Embedding calls are
   metered and attributed (item 10) but take no lease, since they extend
   no conversation prefix.
2. A provider's capacity is its number of warm context heads: how many
   conversation prefixes it keeps ready to extend without a full
   prefill. On llama-server that is its slots plus the prefixes
   it keeps in host RAM. The operator declares it; it can't be read from
   the server, because it depends on the cache's size divided by each
   context's KV size. A provider with no declared heads is unbounded: every
   queue gets a head at once and the server's own queue orders the calls,
   as without this section. How many calls decode at once is not enforced:
   a server queues calls beyond its own slots.
3. Work that calls the model runs under a lease on one of its provider's
   heads.
   A queue (a channel's serial queue, a subagent's run, or a plugin's own
   stream of upkeep such as consolidation) takes a lease when it has work
   and a head is free. Under the kernel's default order (item 7) it keeps
   the lease across calls, idle included, while no other queue waits for
   a head, and gives it up at its next call boundary when one does
   (item 5), when it yields of its own accord, or when it is stopped
   (item 7); the next waiting queue's context is then prefilled. Holding
   a lease across calls is what keeps a prefix warm: while no other queue
   waits, a channel's tool cycle, its own compaction, its exchange's forks
   and its next turn run on the head it already has. Under contention the
   default order keeps prefixes warm only as far as that rule does; a
   scheduler plugin that knows its backend's cache can do better
   (item 7). Leases
   go to waiting queues in FIFO order unless a scheduler plugin replaces
   the order (item 7).
4. A fork runs under the lease that holds its prefix. Exchange-scoped
   background work (appraisal, critique) forks the conversation
   (§3.8), so it runs under the lease of the queue whose head holds that
   prefix. Under the kernel's default order (item 7) a fork's calls keep
   that head as any of its queue's calls do: while no other queue waits.
   A head is never taken mid-call, so a fork already running finishes,
   and one not yet started when its queue gives up the head waits as the
   last sentence of this item says. The lease orders
   other queues behind its holder; it does not hold back the holder's own
   next main turn. What a fork costs on a given backend is measured
   (item 10; §3.8.6), not assumed. A fork whose
   prefix no longer holds a head waits for a lease like any queue.
5. A latency bound is how long a queue's waiting work may wait for a
   head, and a queue may have none. A channel gets its bound from a
   latency class, a named bound set in operator config: a transport may
   declare the class its channels default to (someone typing into a web
   UI expects an immediate reply; someone texting doesn't), and the
   operator can assign a channel another class or none. The operator
   config defines which classes exist and what each one's bound is.
   A channel also has a check allowance: how long a check may delay a
   reply before it is sent (§3.7 Output gate 7) or a tool call before it
   runs (§3.5.12), and how long contributions may delay composing a turn
   (§3.1.21). It is a setting of its own and not the latency bound:
   a transport may declare the allowance its channels default to, and
   the operator can set a channel another. It is never below a minimum,
   small but not zero, which the operator can change and which a channel
   whose transport declares none gets, so the least patient channel
   still gives a fast check time to decide.
   Upkeep and agency take the latency bounds §3.1.16 gives idle work, on
   whichever queue they wait, and the heartbeat always has one (§3.7
   Heartbeat). A plugin whose documented behaviour must hold under
   traffic gives its work a bound (principle 13). Work with no bound
   never preempts a holder and is never overdue (past its bound). A
   lease holder yields at its next call boundary when a waiting queue's
   work reaches its latency bound, and the head goes to that queue. A holder may also yield of its own accord at any
   call boundary (consolidation between chunks, for example), and it goes
   to the end of the line. Under the kernel's default order every call
   boundary is a yield point: a holder with no call in flight on a
   provider, whether it is waiting on a tool result, between items or
   idle, gives up its head there as soon as another queue is waiting for
   one, and keeps it while none is. When several holders have no call in
   flight, the one whose last call ended earliest gives way first. While
   another queue waits, a holder sends no new call on that provider until
   it holds a head again. A
   holder that has given up its head queues for one again when it next
   has a call to send.
6. While a provider has a free head, a queue with work takes it without
   waiting, background work included: background work runs beside a main
   turn rather than yielding to it. Principle 3's yield applies only when
   every head is leased.
7. The kernel provides the mechanism (leases, stop and resume, and the
   view of item 8) and ships a default order on it: FIFO grants, keep a
   head while no other queue waits for one, and give it up at a call
   boundary to one that does (item 5). Under that order a head is held
   against a waiting queue only until the calls its holder already has in
   flight end, and calls end, so it cannot deadlock whatever the queues
   wait on each other for.
   A plugin
   can replace that order (separate high- and low-latency queues, or a
   lightweight classifier deciding what to swap in), can defer a queue
   until a deadline, which pauses that channel while others run, and can
   stop a lease holder and resume it later, which is what sharing a head
   by time takes. A stopped holder gives up its head on that provider at
   its next call boundary, never mid-call, keeps any lease it holds on
   another provider, and its work waits (item 9) until the plugin or the
   operator resumes it. A stop is not held to the latency bound for now,
   and whether it lapses by itself is not decided. No replacement
   order or deferral delays work past its latency bound, and every
   deferral lapses by itself, at its deadline or at the bound. Work with
   no bound (item 5) is not held to the first of these: a replacement
   order may delay it indefinitely, and under the default order it takes
   its FIFO turn behind any work past its bound. A deferral of it still
   lapses at its deadline. A pause
   never needs a turn to undo it, so the agent cannot pause itself into a
   state no turn can leave, and the operator can resume any channel
   without going through a channel's queue. The kernel's own lease
   decisions never call a model, like the inbound gate (principle 3); a
   replacement that calls one draws on a provider like any other call.
8. Policy decides from a view the kernel keeps current without calling a
   model. Per queue: depth, the kinds and ages of waiting items, latency
   class, whether it holds a lease, and how long the channel has been idle
   (§3.1.16). Per provider: declared heads, which queues hold leases, and the
   waiting queues with their ages. Reading it is cheap enough to do at
   every call boundary.
9. Waiting for a lease delays work; it never drops it.
10. The per-call record principle 11 produces names the profile each call
    was sent with and the model, not only the profile's configured one;
    how many reasoning tokens the call spent, as the provider
    reports them or, where it doesn't, counted from the reply, saying
    which; for a call that takes a lease, the lease wait that preceded it
    (item 11); and, where the
    backend reports it, how many prompt tokens came from cache and how
    many were prefilled. These are what a provider's declared heads, the
    latency bounds and the server's host-RAM prefix cache are tuned
    against.
11. Lease grants, yields, waits and deferrals emit metrics events
    attributed like the calls they affect (§3.10), so the wait a main turn
    spends behind other work, and the prefill a switch costs, are
    measurable.

## 4. Decisions

The ones that would be expensive to relitigate by accident, with the
record that holds the reasoning.

| Decision | Where |
|---|---|
| apluggy entry points, not a hand-written registration order; `depends_on` validated at startup | principle 1; §3.1.13 |
| Depend downward by type, sideways by hook: a plugin holds a reference only to a kernel plugin, named in its `depends_on` and resolved with `get_dependency`, and reaches any other plugin through hooks; it fires only hooks in `AgentSpec` or hooks whose owner it names in `depends_on` | principle 1; `docs/plugin-guide.md` "Plugin boundaries"; #1178; owner, 2026-11-22 |
| The outcome log keeps every record reported about a trace, never overwriting one, instead of one row per trace merged in place; reporters reach it through an event any plugin may hear, and a disabled outcome log is reported at startup | §3.7 Outcome log; #1179; owner, 2026-11-23 |
| Plugins write the kernel database only through the kernel's write route, as short synchronous units under a deadline; one that wants its own write connection opens its own file. A stalled unit is rolled back and its owner logged, so one plugin cannot stop persistence by holding the write lock | §3.4.1; #1211; owner, 2026-11-26 |
| A bundled plugin is replaced by naming an installed entry point that subclasses it in `plugins.replace`, never by an import path; a replacement that fails to load falls back loudly to the bundled plugin | principle 1; §3.1.14; #1107, operator, 2026-11-20 |
| Single-turn dispatch; multi-turn reasoning emerges from notifications | principle 3; §3.1.2 |
| Only startup is fatal, on named paths; after start, no channel content can fail its turns repeatedly. Enforced by a prompt build that cannot fail plus a wedge breaker, not by cataloguing per-turn call sites: catching exceptions doesn't stop a deterministic failure from recurring every turn | principle 5; §3.1.17–18; #352, #353 |
| Tail-append CONTEXT; no mid-window mutation | principle 2; diverges from the Persyn spec's per-query memory swap |
| Compaction is memory formation, not forgetting | §3.3; §3.7 Memory 1 |
| Two forks off one prefix for compaction and consolidation, not one combined call: merging saves one think per compaction but couples two plugins through a JSON contract; merge only if measurement shows the second think dominates | §3.8 |
| Compaction forks from the dropped prefix, not a described cut: a misplaced boundary in a summary is a quiet, compounding failure nothing downstream detects | §3.3.2; §3.8 |
| Every background call with a live window forks it; a miss skips, never falls back to standalone (live-window judgment, and consolidation of a range still in the window); #73's cache probes measure whether the backend reuses the prefix, and they and its fork-vs-standalone comparisons gate nothing | §3.8; #180 |
| §3.8 states fork outcomes; backend-specific fork design (prefix parity, fork-by-default, cost model, rollout gate) is not a requirement | #188 |
| Demote, don't delete; usage-weighted retention; near-duplicate merge at consolidation | §3.7 Memory 3, 6; diverges from the Persyn spec's culling |
| Operator-only `redact` is the one deletion path; it stays in the kernel | principle 4; §3.7 Memory 8 |
| Knowledge graph not part of the shipped memory: extraction is noisy, n-hop context is expensive, and at personal scale a graph duplicates facts plus vector and FTS retrieval; a graph plugin isn't precluded | diverges from Persyn §4.3 |
| No emotion classifier and no appraisal vector: appraisal scores which critique lenses a reply warrants and lists its claims about the past; the five-dimension vector (valence, stakes, ambiguity, commitment density, novelty), the correction flag, the importance prior built from them and the memory valence tag were removed as unused, and memory scores importance itself; the readout head is retargeted at lens selection, not dropped | principle 7; §3.7 Appraisal, Memory 2; diverges from Persyn §4.9; #1189, #141; owner, 2026-11-23 |
| Appraisal is the fast first pass and heads the chain: it scores the lenses its peers offer, before a reply is sent and after the exchange, and critique, the slower second pass, runs the lenses it selects from those scores, plus a sampled share of exchanges when none is selected; with no appraisal plugin, critique samples one random lens on an operator-set share of replies, one share for both points, below every reply by default | principle 7; §3.7 Appraisal, Critique 1; #1169; owner, 2026-11-23 |
| The agent behaves the same whatever language a message is written in: nothing decides by matching one language's words or assuming one script's conventions | #1185; #1186; owner, 2026-11-22 |
| Core mints the exchange key | §3.7 Appraisal 1–2 |
| Origin is stamped and propagated, never inferred. Critique eligibility does not depend on origin: every main-loop turn is judged, and the recursion brake is delivery (objections on a `critique`-origin turn wake nothing) | §3.1.4; §3.7 Critique 3–4; #1031; owner, 2026-11-17 |
| Two grades on a queue item: kernel-certified `metadata`, never a hook argument, and plugin-owned `annotations`; non-human items (and a person's message whose transport supplies a name or addressing) get a code-built header, and outside payloads a fence derived from the stored row; foreign-origin items are framed, never withheld (no silence default) | §3.1.4; §3.3.11; #555 |
| Silent tasks require no `tool_call_id` | principle 3; §3.1.22 |
| Persona may tune its own gates; `immutable_settings` is the valve | operator directive 2, 2026-07-06 |
| Self-modification is a design goal: every restriction on it is a lock the framework supports and the operator can lift, never architecture; the principle 9 floors and the append-only log stay fixed | principle 15; operator directive, 2026-10-31 |
| Every provider keeps warm context heads, and the operator declares how many; queues lease heads and switch at call boundaries (drain or yield, latency classes); no spend or rate caps for now; single-slot is a deployment choice, not architecture; the lease order is pluggable (release on drain superseded 2026-11-15, row below) | principle 16; §3.13; #296; operator, 2026-11-02 |
| Leases are a kernel mechanism (a lease per provider and queue, stop and resume at a call boundary, the policy view) under a replaceable default order: FIFO grants, a holder keeps its head across calls while no other queue waits and gives it up at its next call boundary when one does (sticky until contention). That keeps prefixes warm on a best-effort basis and cannot deadlock, since a head is held against a waiter only until the calls already in flight end; backend-aware optimisation is a scheduler plugin's job. It replaces an earlier default that kept a lease until the queue drained and its exchange's forks had run, which needed the kernel to infer when a queue still had work coming and kept finding ways to hold a head its own work was waiting for. Nothing orders forks ahead of their own channel's next main turn, because what that order would save depends on how a provider manages its cache; a pool is a provider, not a separate concept | principle 3; §3.13.3–5, 7; #364; #362; operator, 2026-11-15 |
| Core/periphery: one deliberative core context and a peripheral per channel, as a plugin strategy beside the base topology. Whether a fork blocks names only whether its parent's next turn waits for its result; every fork shares its parent's lease, and leases are the scheduler's handle for paging context heads. The strategy's pauses are the base's stop and its ordering a replacement lease order, so it amends nothing in §3.13. Trust passes through the core. Accepted as the target; its TRD was accepted on 2026-11-17, and conformance is checked from then | supplement; TRD; #16, #296, #527; operator, 2026-11-07, 2026-11-15 and 2026-11-17 |
| A latency bound is optional for any queue: work with none never preempts and is never overdue, and a replacement order may delay it indefinitely. Where a bound matters, the requirement says so (§3.1.16's idle-work bounds, the heartbeat's, and any plugin whose documented behaviour must hold under traffic, principle 13), and on a channel with no class its exchange's forks lose principle 3's starvation guarantee. Supersedes "every queue has a latency bound" | principle 3; §3.13.5, 7; #989; operator, 2026-11-15 |
| Best-guess defaults first; thresholds fit from experience; closed-loop fitting is a capability the operator can permit | principle 7; operator directives 1, 3; operator directive, 2026-10-31 |
| Hedging vocabulary is persona, not architecture | §3.11.5; diverges from the Persyn spec |
| The heartbeat starts on system idle, not on a schedule, and acts only when warranted; sleep is durable | §3.7 Heartbeat; #134; diverges from the Persyn spec's per-beat action |
| Every heartbeat beat reviews extant goals and any other information that might be relevant to taking action; recent memory is no longer a required input, since the newest memories across every channel are mostly unrelated to what the beat is deciding | §3.7 Heartbeat; owner, 2026-11-18 |
| Idle-triggered work may carry a latency bound: the quiet it needs decays with waiting, so traffic can't starve it | #214 |
| The agent may decline any turn when it has nothing to add (Grice's maxims, by register); gates still never withhold a direct reply by default | #215 |
| Reminders and jobs the agent sets act on the calling channel only, with origin `reminder`; cross-channel reach is §3.5.9's alone, so the scheduler is not a second, unaudited path between channels or around the critique of reminders. Supersedes "a reminder may target any channel" | §3.9.7; #814; owner, 2026-11-17 |
| A decline is signalled by a plugin-chosen mechanism (token, tool or both) and enforced by a veto that acts on the agent's signal, not a gate; a signal followed by sent text is not a decline | #791, #795, #797, #799, #806 |
| Model endpoints may be remote; a profile's credentials should be storable in the environment rather than config (not required to be), and the threat model names what each profile sends | #217 |
| Critique is gated: a lens runs when the appraisal fork's critique vector selects it (or the sampled share draws it, the only path when no appraisal plugin is loaded), the provenance check on every claim about the past, never unconditionally per reply unless the operator sets the sampled share to every reply | principle 7; §3.7 Critique 1–2; diverges from the Persyn spec |
| No inline refine step: the sent reply is the candidate, and correction arrives on a later turn | principle 3; §3.7 Critique 4; the Persyn spec's own deferred-deliberation default |
| Operator-seeded goals allowed | §3.7 Goals; diverges from the Persyn spec |
| Goals enter the window only in the heartbeat's beat, as a capped list of the frontmost open or in-progress goals; the list carries as-of framing, so a later list supersedes every earlier one | §3.7 Goals; #1091; 2026-11-19 |
| Memory poisoning answered on the write side with trust tagging (trust plugin) | §3.7 Trust; an addition to the Persyn spec |
| No sandbox; the subagent/MCP seam is where one would attach | principle 9; §3.5.3, §3.5.5; diverges from the Persyn spec's sandboxed execution |
| Nesting is bounded, not prohibited: background agents may spawn one another down to `tools.max_agent_depth` (default 2) | operator decision, 2026-11-13; #816 |
| No distributed infrastructure | principle 8; diverges from the Persyn spec |
| Signal keys on ACI; E.164 resolved forward once per connect; no reverse resolution | principle 10; §3.2 Signal |
| Discord: no privileged intent unless a channel answers unaddressed (the transport default or any per-channel override); outbound mentions disabled; threads own their history | #80; #512 |
| Web: loopback default, auth cannot be turned off, HMAC cookie, strict CSP, no CDNs; duplicates over losses in replay | #87; §3.2 Web |
| ACP: client-spawned subprocess, official SDK, v1 only, no auth, swappable tool backend | §3.2 ACP |
| ACP rejects a concurrent prompt; a failed final delivery still ends the turn | #92 initial values |
| Metering at `LLMClient`, not the turn loop | principle 11; §3.10 |
| LLM settings are profiles the client applies, not roles that prescribe a purpose; the operator maps each stage to one profile, used on every path the stage takes, with no separate fork and standalone profiles (the split only let a standalone call render the prompt differently from a fork, and no stage needs that), so a stage's view calls and windowless calls share its forks' provider, and corvidae passes profile parameters through without interpreting them; plugins name no profiles, and an unmapped stage uses its kind's default, with no fallback chains; caps come from the profile on every path; a fork that misses its window's prefix is reported, not prevented | §3.6.1, 5; §3.8.4, 6; #439; operator, 2026-11-03 |
| `resolve_compaction` keeps `firstresult`; the first non-None return is how a plugin replaces the compactor | #23 |
| `transform_system_prompt` is append-only: a transform that modifies the identity+register prefix is rejected with a WARNING listing the hook's implementors (the seed plugin among them; the offending wrapper is not singled out); the untransformed prompt is used. The seed is re-composed from config at each boundary, so there is no accumulation. The hook re-runs at every boundary (conversation start, restart, compaction), not just conversation start | #136; proposed 2026-11-01, implemented 2026-11-04 |
| Same repository, second distribution for cognition; no compatibility aliases on renamed hooks | principle 1; §1 |
| Observe hooks (`on_`/`before_`/`after_`) fail soft by prefix, applied once by the kernel's plugin manager, which wraps each implementation as it is registered so that during fail-soft dispatch a raise comes back as a value, not at each call site; dispatch is stock apluggy, and the apluggy fork carries only behaviour pluggy implies and bug fixes, not features corvidae alone needs; only `on_init` and `on_start` fail hard (`on_web_console_init` is not exempt). This retires the `collect_` class, which bypassed apluggy dispatch to isolate failures for one hook | §3.1.10; owner, 2026-11-19, 2026-11-20; #1094; #1104 |
| No typed event bus unless the observe class passes 20 hooks or a third `send`-shaped consolidation appears | §3.1.11 |
| `thinking.py` is kernel | principle 1 |
| A hook only one plugin calls is owned by that plugin, not `AgentSpec`; names are `<prefix><owner>_<name>`, one owner per hook, checked at startup; the admission criterion (§3.1.11) still applies | #229 |
| Review findings gate on consequence for inputs a real source can deliver, not on likelihood; tests derive from acceptance criteria, not the design's test list; new capability goes through requirements | principle 12 |
| `discord-py` is a `discord` extra, like `acp` | #117 (R10) |
| ACP keeps rejecting a concurrent prompt unless a real client is shown to steer with a bare prompt; a failed final delivery is `end_turn` | #93, #99 |
| Summary role: `assistant` from the agent's own view, `user` only when the retained tail has no user message, or for a neutral summary written without the view (evals), with data framing | §3.3.3; `threat-model.md` finding 3; #380; #388 |
| The rendered view: a range that has left the window, and compaction's miss, are written from the agent's view (system prompt, window as held, instruction) under the stage's profile, never from a standalone prompt that tells a model about the conversation; judgment still never reconstructs (#164) | §3.8; #380; #388 |
| No process separation until corvidae runs on a machine the operator does not own | §3.5.5; `threat-model.md`, Privilege separation |
| Personality is duck-typed and judged longitudinally; goal retirement is a consolidation event; `self` is a fact subject, ungated beyond trust inheritance; the self-model compile reads only facts above a trust floor and sends the operator each diff; interoception line and self-model compile; commitment records and endogenous goal candidates | §3.7; §3.12.9; PR #48 |
| No runtime plugin loading; changing the plugin set is a restart, which the agent may request (rate-limited) | #28; principle 15 |
| A container image exists, built when a second deployment needed one; it installs every extra by default (`EXTRAS` narrows it, empty is the bare kernel), the daemon runs non-root, and the image is not a tool sandbox | §3.11.12; #37; #532; operator, 2026-11-10 |
| Topic structure is the `topic` subject's job, not a retrieval dimension | §3.7 Memory 7 |
| Per-turn tool filtering and per-turn system-prompt transforms are rejected (the tool schemas and system prompt are the head of the prompt, principle 2); inbound-text rewriting is rejected (the log keeps what arrived); config-change notifications are unneeded (tunables resolve at decision time); a compaction veto is rejected (it trades a summary for an over-budget request). Per-channel tool sets, fixed per conversation, landed with #149, and a per-call tool veto is its own decision (row below); a channel-created observation waits for a second implementer under §3.1.11 | #31, #148, #149, #150 |
| The kernel owns the clock; idle keeps firing through quiet, and no plugin needs another's queues to learn of it; idle reaches plugins by push | #167; #165 |
| Upkeep runs on time regardless of agency plugins; the scheduler is agency and optional | #167 |
| Transports deliver every emission on their own channels regardless of origin | #167 |
| The agent is one actor with one identity on every channel; trust and sensitivity, not channel walls. No cross-channel allowlist and no memory compartments, as an option or otherwise; two identities means two instances | #167; operator directive, 2026-11-01; #234, #235 |
| Any turn can speak on any channel, leave a note for another channel's context, and read another channel's conversation; a per-destination limit on messages the agent starts is a restriction the operator can apply, off unless set, never a gate on crossing channels | operator directive, 2026-11-01; #234, #235 |
| Audience filtering is a capability, not a requirement: the sensitivity plugin, where the operator loads it, filters what enters a window (retrieval, notes, reads, goals) by who is present; it never gates a reply | principle 15; operator directive, 2026-11-01 |
| A turn a note wakes is its own exchange, linked to the one that sent the note; its origin, kind (agency or continuation), `max_turns` budget and precedence follow the exchange that started the chain; a continuation can cross channels | principle 13; §3.1.3; §3.5.10; operator directive, 2026-11-01 |
| Accepted work survives a restart: inbound messages, notifications and notes go to a write-ahead log when accepted and are replayed if unfinished; the log is compacted and is not bound by the append-only rule | §3.4.8; operator directive, 2026-11-01 |
| Messaging someone first, one to one, admits their replies on that channel; a group-channel message admits no one; admissions are durable and revocable, and the operator can lock the capability | §3.2.2; §3.5.9; operator directive, 2026-11-01 |
| The framework can offer any mechanism; which ones a deployment runs is the operator's choice; evals measure, they don't decide what gets built | principle 6; operator directive, 2026-11-01 |
| Identity is agent-wide and heads every prompt written in the agent's voice; channel register is appended after it and never replaces it; the subagent's prompt is persona-neutral (§3.5.7) | operator directive, 2026-11-01; #380; #388 |
| The operator decides the trust boundary; inbound transports default-deny; channels are not a boundary; safety features layer in as plugins | #167; operator directive, 2026-11-01 |
| Corvidae is a testbed first and a robust harness second | #167 |
| Checks before a reply is sent and before a tool call runs, and the wait for contributions before a turn is composed, share one per-channel allowance, a setting of its own with no tie to latency bounds: a transport's default, which the operator can override, never below a minimum that is small but not zero, which the operator can change and which a channel whose transport declares none gets; the allowance counts from when a check (or the wait) starts, so time a call or reply spends waiting for anything else never spends it; a refusal that must hold on every channel decides within the minimum | principle 3; §3.1.21; §3.5.12; §3.7 Output gate 7; §3.13.5; #1075, #1149, #1176; operator, 2026-11-22; owner, 2026-11-23 |
| Cognition meets a turn at three points: before compose (contributions), before effect (verdicts on a reply or tool call) and idle (work that informs a later turn). The kernel waits at the first two under the check allowance, ends early when every answer is in or, before effect, on the first refusal, and never busy-waits; every point is best-effort; blocking checks, a likely later need, must not be precluded, and this document is amended when they are taken up | principle 3; §3.1.21; #1176; owner, 2026-11-22 and 2026-11-23 |
| The kernel holds text for a channel's next turn, admits it at the tail and frames it one way whoever offered it, so principle 9 has one framing chokepoint; it has no admission budget and never expires held text. Dedupe, budgets, order and expiry are admission policy, a replaceable plugin (the funnel), and with none loaded entries are admitted as offered | principle 1; principle 9; §3.1.22; §3.7 Funnel; #1176; owner, 2026-11-22 and 2026-11-23 |
| A check that misses its allowance is not discarded: what it returns late reaches the channel at its next turn and wakes no turn, because the work is done and the result may still be useful in the main window, as critique after the fact already is; the agent decides whether to correct course | §3.5.12; §3.7 Output gate 7; #148, #1149; operator, 2026-11-22 |
| A plugin can refuse a tool call before it runs: any refusal wins, the refusal is the call's result so the turn continues, and an implementation that raises counts as no refusal; admitted ahead of the trust plugin (#138), with the pre-tool-use check (#1075) as its first consumer | principle 5; §3.5.12; §3.1.11; #148 (#1076 closed as its duplicate); operator, 2026-11-22 |
| A reply may be checked before it is sent, ending in send or held back for a revision; a revision is not held back again, a present limit and not a principle; a held-back draft is not judged after the fact, its revision is; the check delays a reply only within its channel's check allowance, and the reply sends unchecked when it runs out | principle 3; §3.7 Critique 1 and 3, Output gate 4 and 7; §3.13.5; #1149; operator, 2026-11-21 and 2026-11-22 |
| The pre-send check has two outcomes, send or hold back for a revision, and never withholds: the revising turn may still decline, so a lens never silences a reply on its own | §3.7 Output gate 7; #1149; owner, 2026-11-23 |
| Consecutive queued messages coalesce into one turn owned by the last message's trace; typing clears on any final, sent or withheld; the channel queue never coalesces notification items | §3.1.19; #398, #296; owner, 2026-11-03 |
| A fork may call tools its plugin declares read-only, meaning no stored state changed and nothing sent beyond the configured model providers; no tool is read-only by default; a critique fork calls them only after the exchange, capped by an operator-set count with a small default; the calls are not offered to the pre-tool-use check, a choice made for speed that the threat model records and that is open to revisiting; every lens above "none" runs at a point, "none" winning ties; provenance stays a check, not a lens, until tool-using forks are measured | principle 9; §3.5.12; §3.7 Critique 1, 4; §3.8.1; #1190; owner, 2026-11-23 |
| Text the model writes beside dispatching tool calls is stored as reasoning and emitted as thinking by default, because visible content becomes an in-context example and the model keeps narrating; a per-channel setting selects progress | §3.3.6; §3.5.6; §3.7 Output gate 3; #1447; owner, 2026-12-06 |
