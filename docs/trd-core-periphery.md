# Corvidae: technical reference — core/periphery strategy

**Status: accepted (owner, 2026-11-17).**
`docs/prd-core-periphery-supplement.md` ("the supplement") says what
must be true under the core/periphery strategy, and base §3.14 what
must be true of the main channel the strategy is layered on. This
document says how the main channel meets its outcomes, what the
strategy asks of the kernel, and in what order both are built.
Conformance to the supplement is checked from this document's
acceptance. That acceptance does not settle what TRD §15.1 leaves open
for the owner, nor design what TRD §15.2 leaves out. `docs/prd.md` is
"base".

Section numbers written "§3.5" are the supplement's; "base §3.5" is the
base PRD's; "TRD §5" is this document's.

## 1. Inputs and conventions

### 1.1 Inputs

- The supplement and `docs/core-periphery-open-questions.md`, on `main`
  at `23490ae`.
- The owner's decisions of 2026-11-16 on #979, #980, #981 and #982.
- The owner's decisions in the TRD session of 2026-11-16, recorded in
  `docs/core-periphery-open-questions.md` §5. This document cites them as
  "TRD decision A1" to "A11" and "C1" to "C6", and those taken after
  the draft merged as "D1" to "D4".
- The owner's decisions of 2026-12-31 to 2027-01-02 on the main
  channel (#1535), recorded in `docs/core-periphery-open-questions.md`
  §6. This document cites them by their labels there, "M4" to "M20".
- The tree. Every statement about current code names a file, and was
  read at `23490ae`. Nothing here was run: no statement about
  llama-server is verified on the pinned build (#1009).

### 1.2 What this document fixes and what it leaves

It fixes the contracts that span phases: the kernel changes, the main
channel, storage and restarts, and the build order. Of a strategy
phase's tools, tables and config keys it fixes what TRD §5 to §11
state; the rest, and each strategy key's default, it leaves to the
issue that builds the phase. It leaves prompt wording to the prompt
files (open question 3) and function bodies to the implementation.

Numbers given as defaults are commented best guesses (base principle 7).
Each is an operator config key, and none has been measured.

### 1.3 Identifiers

Identifiers a plugin owns follow `<plugin>:<component>:<uid>` (owner,
2026-11-16), except the main channel's, which is a constant (M8). For a
channel that is the base `transport:scope` id: the main channel's plugin
is named `main`, and what follows the first colon is its scope. The
kernel splits a channel id at the first colon only
(`corvidae/channel.py`, `resolve_persisted_channel`).

| Identifier | Names |
|---|---|
| `main:stream` | the main channel |
| `main:fork:<uid>` | a long-lived fork's channel |
| `main:task:<uid>` | the log rows of a subagent |

A channel id is a persistence key (base principle 10), and a constant is
as stable as a stored uid, so nothing mints or stores an id for the main
channel. A uid is 12 lowercase hex characters from
`secrets.token_hex(6)`, minted when its fork or task starts.

### 1.4 Terms

- **Crossing**: an item one context causes on another context's queue. An
  escalation, an instruction, a join report and a note are crossings. A
  tool result returning to the turn that called the tool is not.
- **Chain**: the crossings that follow from one starting item, sharing a
  `chain_id`.
- **Resident**: a context whose KV state is in a server slot.
- **Paged out**: a context whose KV state is in a saved slot file.

## 2. What has to exist first

The supplement names its prerequisites as #16, #362, #363, #364 and
#367, all closed. The decisions of 2026-11-16 added #814 and #138.
Reading the tree for this document found five more that no list names.
The decision of 2026-11-17 on #1031 adds one more.

| Needed | Issue | State | What stands on it |
|---|---|---|---|
| Write-ahead log of accepted work (base §3.4.8) | #318 | open | the stored hop count, the ceiling on waiting work, forks replaying after a restart (TRD §9, §11) |
| Speaking on any channel (base §3.5.9) | #234 | open | exact wording, contact the main channel starts, a fork working a channel (TRD §5.4, §7) |
| Reading another channel (base §3.5.11) | #235 | open | tail import (TRD §5.5) |
| Latency bounds on leases (base §3.13.5) | #365 | open; a channel's bound, and the class a plugin names for a queue that is no channel, order grants; no overdue report | the main channel queue's bound, every "overdue" report (TRD §5.5) and continuous mode (TRD §5.3) |
| Pluggable lease order (base §3.13.7) | #366 | open | the slot manager's ordering (TRD §8) |
| Origin never taken from a tool argument | #814 | closed (2026-11-17) | every origin in TRD §5.2 |
| Trust plugin | #138 | open | trust stamping (TRD §9) |
| Critique judges every main-loop turn (base §3.7 Critique 3–4) | #1031 | decided, not built | every "Critiqued: yes" in TRD §5.2 |

Evidence, each read at `23490ae`:

- **No write-ahead log.** `corvidae/agent.py` and
  `corvidae/persistence.py` have no replay path for queued items.
- **No send or read across channels.** The cross-channel-send package
  registers `notify_other_channel` and `list_channels` only.
- **No order hook.** The grant order is fixed in
  `ProviderLeases._grant` (`corvidae/lease.py`).
- **Origin is a tool argument today.** #981 records that `add_job` and
  `update_job` pass a model-chosen `origin` into the notification.

Latency bounds (#365) are partly built: a channel's bound orders grants in
`corvidae/lease.py`, and a lease key that is no channel takes the class its
plugin names for it, but nothing reports a queue past its bound.

Critique judges every main-loop turn whatever its origin (#1031), so
the origins of TRD §5.2 need no registration.

## 3. Components

### 3.1 What a strategy is (TRD decision C1)

The kernel has no concept of a strategy, and none of a main channel.

The main channel is a distribution of its own, `packages/corvidae-main`,
listed in the root `dependencies` as the transports are (M5). Its one
plugin, `main`, acts with no config block, on the defaults of TRD §12
(M4, M14), and `plugins.disabled: [main]` switches it off.

The core/periphery strategy is a second distribution,
`packages/corvidae-core-periphery`, behind a `core-periphery` extra. Its
plugins, `limits` aside (TRD §3.2), do nothing without a
`core_periphery:` block in `agent.yaml`. The base topology is what runs
when the block is absent or the plugins are in `plugins.disabled`. Changing
strategy is a restart (base principle 1) and migrates no data, because
nothing is keyed to a transport channel's being under the strategy
(open question 17).

Under the strategy a transport channel keeps the kernel's existing
per-channel agent loop, with settings the strategy supplies. No second
loop is written.

### 3.2 Plugins

| Entry-point name | Package | For | Depends on |
|---|---|---|---|
| `main` | `packages/corvidae-main` | The main channel: its channel, idle beat, observables and digest (TRD §5, §10.5). Not a transport (M20): no transport owns a `main:*` channel unless the CLI is attached to it (K9). | `registry`, `clock`, `llm`, `agent`; optional `persistence`, `memory`, `funnel`, `cli` |
| `core_periphery` | `packages/corvidae-core-periphery` | What the strategy adds to the main channel (TRD §5.4 to §5.6), queue holds (TRD §8), and the operator's requests (TRD §11). | `registry`, `clock`, `llm`; optional `main`, `persistence` |
| `periphery` | `packages/corvidae-core-periphery` | Transport channels under the strategy (TRD §6). | `core_periphery`, `registry`; optional `main` |
| `forks` | `packages/corvidae-core-periphery` | Long-lived forks (TRD §7). | `core_periphery`, `registry`; optional `main` |
| `slots` | `packages/corvidae-core-periphery` | The slot manager (TRD §8). | `core_periphery`, `llm`; optional `main`; #366 |
| `limits` | `packages/corvidae-core-periphery` | Verdicts at the inbound gate and the admission seam (TRD §9). Has its own `limits:` config block, so it runs under either topology. | `agent`, `clock` |

The strategy's plugins, `limits` aside, depend on `main` optionally
(base principle 1), because without a `core_periphery:` block they do
nothing. With that
block present and `main` not loaded, startup fails with a config error
naming `core_periphery` and `plugins.disabled`.

Each is registered in `[project.entry-points.corvidae]` of its
package's `pyproject.toml`, and CI gains a job as
`docs/plugin-checklist.md` describes.

### 3.3 Existing plugins

| Plugin | Change |
|---|---|
| `heartbeat` (cognition) | The fallback for an install that disabled `main` (M6): it beats on `internal:heartbeat` when `main` is not loaded. When `main` is loaded it enqueues no beat, and if `agent.yaml` has a `heartbeat:` block it logs one warning naming that block and the keys that replace its own, `main.idle_after` for `heartbeat.after` and `main.idle_prompt` for `heartbeat.prompt` (the agent's reading of M6 and M13). It depends on `main` optionally. Its trigger and diff logic are a shared module that `main` imports too (TRD §5.3). |
| `subagent` (kernel tool) | Extended with K7's arguments (TRD §6). |
| `fork_self` tool (kernel) | Unchanged but for its call to the admission seam (K1). It starts from a fresh window (`corvidae/tools/fork_tool.py`), so it is neither of §3.5's two forks. |
| cross-channel-send | Optional. `notify_other_channel` calls the admission seam and carries the chain (TRD §9). |
| `goals` | Renders the goal block on the main channel (TRD §10.1). It depends on `main` optionally. |
| `memory`, `critique`, `appraisal`, `outcome_log` | Changed in the strategy's phases (TRD §6, §10). |

## 4. Kernel changes

The kernel changes below are contracts other plugins rely on, so each
needs the owner's approval before it is built (AGENTS.md, "Before
you start"). K1 was agreed in session on 2026-11-16, with a refusal
that carries its reason (TRD decision A7). K7 follows TRD decision
C3. K2 to K6, K8 and K9 are new in this document, and the owner
approved them on 2026-11-16 ("I approve K2–K6, K8 and K9"), and K2's
rule for forks later the same day (TRD decision D4). K10 was added
while splitting phase 2, and the owner approved it on 2026-11-18
(#1058, ruling 4).

### K1. Admission seam for internal work (§3.12 item 2)

```python
@dataclass(frozen=True)
class WorkRefusal:
    limit: str    # the config key that was reached, e.g. "limits.max_waiting"
    remedy: str   # what the caller can do, in plain language

@hookspec
async def should_start_work(
    self,
    channel: Channel,          # the queue the work would land on
    kind: str,                 # "task" | "fork_self" | "instruction" | "escalation" | "note"
    source_channel: str | None,
    trace_id: str | None,
    annotations: dict,
) -> WorkRefusal | None:
    """Veto. None is no opinion; the first WorkRefusal wins."""
```

- **Who calls it.** The tool that starts the work, before it enqueues
  anything: `subagent`, `fork_self`, the strategy's `escalate` and `instruct`,
  the tool that starts a long-lived fork (TRD §7), and
  `notify_other_channel`. The Task that carries
  an ordinary tool call (base §3.1.2) is not offered.
- **What is never offered.** The result of work already started: a
  notification carrying a `tool_call_id`, a fork's join or abandonment
  report, and an item moved to a parent as late. §3.12 item 2 forbids
  refusing those.
- **A refusal** becomes the starting tool's result,
  `Not started: <limit> reached — <remedy>`, and is logged at warning
  with the kind, both channels and the limit.
- **An exception** in an implementation is logged and treated as no
  opinion, as `should_send_response` fails open
  (`corvidae/hooks.py`).
- **Why not `bool`.** The existing veto hooks return `bool | None`,
  which cannot carry the limit and remedy §3.12 item 2 requires. This
  adds one result type to the veto grammar.
- **Depth.** `Agent.waiting_work() -> dict[str, int]` returns the count
  of accepted items not yet finished, per channel id: items queued on
  the channel's queue, the item in flight, and the tool calls the channel
  dispatched that have not ended. Tasks queued or running on the
  TaskQueue are counted by `TaskQueue.pending_by_channel()` (owner, 2026-11-17: a
  subagent or `fork_self` run sits on the TaskQueue until it finishes, and its
  result can never be refused, so a count of channel queues alone never
  sees fan-out from one turn). It reads the queues until #318 lands and
  the write-ahead log after.

Base PRD text, added as §3.1 item 20 when this was built (#1050):

> Internal work that is about to start (a task, a fork, a note or other
> item one context puts on another's queue) is offered to plugins for a
> verdict before it is accepted, as inbound messages and outbound
> emissions are. A refusal returns to whatever tried to start the work
> as a result naming the limit and the remedy, and is logged at
> warning. The result of work already started is never offered. The
> kernel gives no verdict of its own, and lets plugins read how much
> accepted work is waiting.

### K2. A channel's foreground turn can name its profile (§3.2.7, §3.8.1)

`ChannelConfig` (`corvidae/channel.py`) has `profile: str | None`. When
it is set, `Agent` runs the channel's foreground turns on that profile's client,
from `LLMPlugin.client_for_profile` (`corvidae/llm_plugin.py`). The rest of
K2, below, is not built.

A fork of a channel's window takes its client from
`llm.get_client(stage)` today (`corvidae/agent.py`), which resolves a
stage through `llm.stages` or its kind's default profile and never
through the channel. For a channel that names a profile that changes
(TRD decision D4):

- a stage that `llm.stages` maps runs on the mapped profile, as now;
- a chat stage it does not map forks on the forked channel's profile,
  in place of the kind's default.

The same profile serves the stage's other work for that channel, such
as a consolidation written from the rendered view (base §3.7 Memory
item 1), so the
stage still has one profile on every path it takes for a channel. The
owner's approval named forks; the other paths follow from base §3.8
item 4 and are listed in TRD §15.1. Work with no channel is unchanged.

That amends base §3.6 item 5 and §3.8 item 4, and §4 of the supplement
lists it. Proposed base text for §3.6 item 5, in place of "A stage the
operator hasn't mapped uses the deployment's default profile for its
kind": "A stage the operator hasn't mapped uses the deployment's
default profile for its kind, or, for a chat stage's work on a channel
that names a profile, that channel's." And for §3.8 item 4, in place of "Each
background stage has one profile": "Each background stage has one
profile for a given channel".

A channel with no profile is unchanged, and so is the base topology.
Without the rule, on a deployment with two models every fork of a
transport channel's window (critique, consolidation, compaction) would run on
the default profile and prefill that window from cold.

### K3. Plugin defaults for channel settings (§3.2.8)

A plugin can give its own channels a config through
`ChannelRegistry.get_or_create(transport, scope, config)`, but cannot
set defaults for channels a transport owns:
`set_wide_entries` replaces the operator's entries whole.

`ChannelRegistry.set_plugin_defaults(source: str, config: ChannelConfig,
tunables: dict[str, object], applies: Callable[[str], bool])` adds a
layer beneath every operator entry.

- **Settings** in `config` apply where no operator entry sets the field.
- **Tools.** `Channel.disabled_tools` is a union of every layer
  (`corvidae/channel.py`), so a default that joined the union could
  never be undone. The plugin layer's `disabled_tools` applies only to a
  channel for which no operator entry, its own or a matching wide one,
  has a `tools` key. An operator who sets `tools.disabled` for a
  transport channel replaces the default list (§3.2.8).
- **Tunables.** `resolve_tunable` (`corvidae/tuning.py`) reads
  `channel.runtime_overrides`, then global config. It gains the plugin
  layer between the two, so a plugin can default a dotted tunable for a class of channels. A
  plugin default therefore outranks the global value in `agent.yaml`.
  For the defaults set this way (TRD §10), the global key does
  not reach those channels; a channel's `runtime_overrides` still does.

### K4. A queue can be held (§3.5.7)

`SerialQueue` (`corvidae/queue.py`) has no hold. A lease stop cannot
serve: a blocking fork shares its parent's lease, and §3.5.7 says
routing does not stop that lease.

`SerialQueue.hold(reason: str)` and `release()` are added. A held queue
accepts items and starts none. A hold is in memory; the plugin that set
it re-applies it after a restart. `release()` needs no turn, so a hold
cannot leave a state no turn can leave (base §3.13.7).

### K5. A channel can record without responding (§3.5.6)

`Channel.record_only: bool`. While it is set, the Agent persists an
admitted inbound message at the tail of the channel's window, fires
`on_trace_started`, and makes no model call. A turn already in
flight is not interrupted.

### K6. A channel can take its window's head from another (§3.5)

At conversation init the Agent resolves a channel's system prompt and
tool view for that channel's own id (`corvidae/agent.py`, where
`channel.conversation is None`), outside `resolve_conversation`. A fork
channel would get a head built for itself, with no goal block, and
share no prefix with its parent.

`Channel.head_from: str | None`. When it names a channel with a live
conversation, the Agent copies that conversation's `system_prompt` and
`tool_view` in place of resolving its own. If the named channel has no live
conversation, as after a restart, the Agent initialises it first. At
the channel's first compaction the head is resolved for the channel
itself, as for any channel.

### K7. `subagent` arguments (§3.2.8, §3.2.9; TRD decision C3)

`subagent(instructions, description, tools=None, append_prompt=None)`.

- `tools` is a list of tool names. The subagent gets the intersection
  with the set it would have had, so the argument only narrows. An
  unknown name is refused, naming it and the accepted names.
- `append_prompt` is appended after the persona-neutral prompt.
- The loop's messages are persisted to `message_log` under
  `main:task:<uid>`, and the uid is in the tool's result. The id is a log key only: it is
  written under every topology and needs no `main` plugin.

The arguments exist under every topology. That widens §4's "fewer
tools" amendment from this strategy to the base; the owner accepted it
(TRD decision C3). Proposed base text for §3.5.7: "A caller may give a
subagent fewer tools than its own set, never more."

### K8. A channel can run under another's lease key (§3.5)

The Agent wraps each turn of a channel, and each one-shot fork of its
window, in `lease_scope(channel.id)` (`corvidae/agent.py`), and no hook
lets a plugin name another key. A fork channel would always lease as
itself, never under its parent's key.

`Channel.lease_key: str | None`. When it is set, the Agent uses it in
place of the channel's id at both sites, as does the kernel `fork_self` tool
at its own (`corvidae/tools/fork_tool.py`), and reads it at each model
call, so a change takes effect at the channel's next call. `forks` sets
it when a fork starts and clears it when the fork takes a key of its
own (TRD §7).

### K9. The CLI can be attached to another channel (base §3.14 item 2)

With no channel attached, `CLIPlugin` routes stdin to `cli:local`
(`corvidae_cli/plugin.py`, `_read_loop`), and `TransportPlugin.owns`
matches a transport's own channels only (`corvidae/hooks.py`), so the
CLI neither reads for a `main:*` channel nor writes to one.

`CLIPlugin.attach(channel: Channel)`: stdin goes to that channel in
place of `cli:local`, and the CLI also delivers that channel's outbound
events. It is refused for a channel another transport owns. The
channel keeps its id, so its history stays the main channel's.

### K10. A failed turn is a metric (base §3.14 item 4, §3.1.11)

When `run_agent_turn` raises, `Agent` (`corvidae/agent.py`) logs and
calls `resolve_agent_turn_error`, a firstresult hook that picks the error text
and stops at the first answer, so no plugin can count failed turns.
Observables' errors in the last hour (TRD §5.5) needs that count, and
so does the strategy's count of the main channel's and a transport
channel's failed turns (`error_threshold`; M12).

`Agent` emits one `on_metrics` event, `agent.turn.failed`, tagged with
the channel id and the exception type, on every failed turn, a failed
retry included. It emits before `resolve_agent_turn_error` is called, so a
failure in the error path cannot suppress it, and a consumer that
raises is logged at warning without stopping the user's error message.
The exact tag keys are fixed by #1060 and documented in
`docs/design.md`.

### Changes other issues already carry

#318, #234, #235, #365, #366 and #814 have their own issues (TRD §2);
#234 and #235 are plugin work (base §3.5.11). This document adds nothing to their scope except one
ruling on #366: a stop never lapses, and a deferral is the pause that
does (owner, 2026-11-16; TRD decision C6). Proposed base text for
§3.13.7, replacing "whether it lapses by itself is not decided": "A stop
does not lapse; it ends when the plugin or the operator resumes it."

## 5. The main channel

TRD §5.1 to §5.3 and the observables of TRD §5.5 are `main`'s and run
in a base install. The rest of this section is what the strategy's
plugins add to the main channel.

### 5.1 The channel (base §3.14 items 1 and 2, §3.1.1, open question 8)

`main.on_start` calls `registry.get_or_create("main", "stream",
config)`. The config comes from the `main:` block.
`main.main_channel() -> Channel` is the lookup, and while notifications
are routed to a fork (TRD §7) it returns the fork's channel.

`main.attach_cli: false` is the default. Set true, `main.on_start`
attaches the CLI transport to the main channel (K9), and startup fails
naming the key if that transport is not loaded. No other transport can
be attached.

### 5.2 Origins and what the main channel receives

Every item `main` or the strategy enqueues goes through `on_notify`,
with `source` and `annotations["origin"]` set by plugin code (open
question 12). None of their tools takes either as an argument.

| Origin | Enqueued by | On | Critiqued |
|---|---|---|---|
| `escalation` | `periphery` | the main channel | yes |
| `instruction` | `core_periphery` | a transport channel | yes |
| `idle` | `main` | the main channel | yes (base §3.7 Critique 3) |
| `fork_join` | `forks` | the parent: the notification's text is the join or abandonment report (TRD §7), and it wakes a turn | yes |
| `anomaly` | `main`, `core_periphery`, `periphery`, `forks` (TRD §5.5, §6) | the main channel | yes |
| `fork` | `forks` | a new fork (its task) | yes |
| `late` | `forks` | the parent, for an item left on an ended fork's queue | yes |

Task completions and scheduler firings keep the origins they have.

### 5.3 Idle (base §3.7 Heartbeat, base §3.14 item 5, principle 20, open question 20)

`main.idle_after` has no default. Unset, `main` enqueues no idle beat:
the beat is asleep, and because the key is config the sleep holds
across restarts, as base §3.7 Heartbeat requires (M13). Set, `main`
implements `on_idle` as the heartbeat does (`heartbeat.py`): at a
firing, once nothing has been logged and no idle beat sent for
`idle_after` seconds, it enqueues one `idle` notification on the main
channel. The quiet it waits for has no latency bound (base §3.1.16;
TRD §15.1). The beat is made of:

1. new memories since the last beat from `main:` channels; the
   transport channels' come by the digest (TRD §10.5);
2. the idle prompt, from the key `main.idle_prompt`,
   resolved by `resolve_prompt` (`corvidae/prompts.py`).

The memory section reaches the beat through a hook `main` fires
(#1080), so `main` imports nothing from the cognition distribution (M5).
The beat has no goals section; goals are in the goal block (TRD §10.1;
base §3.7 Goals; M19). The
diff state is the heartbeat's, moved to `corvidae/idle_beat.py` in the
base package, where both plugins can import it. The repeat while the
system stays idle comes from the loop firing `on_idle` on every tick of
`daemon.idle_interval`.

With `main` loaded the beat is `main`'s alone: `heartbeat` enqueues
none and warns if its block is present (TRD §3.3), and no start is
refused for having both (M6).

Base §3.7 Commitments routes dormant commitments and long-quiet
relationships to the heartbeat as goal candidates. Nothing implements
that feed today (#982), and this document does not add it.

**Continuous mode (base §3.14 item 7; M7).** An option, not designed
here. It is this beat under a different pacing rule: each turn ends by
naming its next wake (now, a time, or an event), and the framework adds
a budget cap and nothing else. It waits for #365 and runs in its agency
class. How a turn names its next wake and the cap's unit are open (TRD
§15.1).

### 5.4 Reaching a user (§3.1.6, §3.1.8, §3.1.9, §3.9, principle 21)

Two tools, on the main channel and on forks:

- `instruct(channel_id, text)`, which `core_periphery` registers,
  enqueues an `instruction` notification on the transport channel's
  queue. That channel's turn composes and sends. If the channel is
  stopped, `instruct` resumes it first and removes its `cp_stops` row
  (§3.9.1).
- **Exact wording** is base §3.5.9's send tool (#234), unchanged. It
  records the message in the target channel's history through that
  channel's queue, so the transport channel's context holds it
  (principle 21), and it passes `should_send_response`, so §3.9.4's
  limits apply.

A reply a transport channel composes from an instruction is that
channel's ordinary final emission, so it passes the same gate.

The strategy builds no send path of its own (TRD decision A9).

### 5.5 Observables, anomalies and tail import (base §3.14 item 4, §3.1.11, §3.1.12)

`observables()` is `main`'s tool, on the main channel. It returns, per
channel: queue depth, messages in the last hour, errors in the last
hour (counted from K10), and residency, reported as not managed until
the slot manager exists (TRD §8). Reading it starts nothing.

`main` samples the same values every `observables_period` (60 s). It
logs a warning and enqueues an `anomaly` notification for:

- a queue whose depth has grown over three samples with nothing served;
- a queue past its latency bound (needs #365).

The notification starts a turn on the main channel, in an install with
no `main:` block too (M18).

Under the strategy the tool is on forks too, and the observables also
carry, per channel, whether it is stopped or pass-through, and for a
fork its parent, age and blocking state (§3.1.11). Each sample is
logged at info (§3.10.5). The strategy's plugins log a warning and
enqueue an `anomaly` notification for:

- a transport channel with `error_threshold` failed turns in a row,
  which `core_periphery` counts from K10's metric;
- a fork with an empty queue and nothing in flight for `fork.idle_after`
  (gap 3), which `forks` watches.

One notice per kind and channel per `anomaly_interval` (900 s).

Phase 2 builds the tool, the sampler, the pacing, and the fields and
anomaly `main` can compute: queue depth, messages and errors in the
last hour, residency reported as not managed, and the
queue-growth anomaly. The rest arrives with the
feature it watches (owner, 2026-11-18; #1058, ruling 3): the
`error_threshold` anomaly with `core_periphery` in phase 3; the stopped and
pass-through fields, the fork fields and the fork-idle anomaly with
forks in phase 5; residency other than not managed with slots in phase 6; the latency-bound
anomaly with #365. How a strategy plugin's fields join the tool `main`
serves, and which `anomaly_interval` paces the strategy's notices, are
open (TRD §15.1).

`import_tail(channel_id, n)`, which `core_periphery` registers, is base
§3.5.11's read (#235) aimed at a transport channel: the last `n` rows of
its window, appended at the main channel's tail framed as data from
that channel. It writes nothing to the transport channel.

### 5.6 Work that ends (§3.10.1)

The task queue keeps the last `daemon.completed_task_buffer` results
(100, `corvidae/task.py`). `core_periphery` records every escalation,
instruction, fork and subagent in `cp_work` (TRD §11) when it starts
and when it ends, with how it ended. `work_status(id=None)` reads it.

The main channel declines an escalation with
`decline_escalation(row_id, reason)`, which sets the row's outcome to
`declined` and logs one info line naming the channel and the reason
(§3.5.5).

`cp_work`, `work_status` and `decline_escalation` are built in phase 3,
with escalation, the first kind they record (TRD §13).

## 6. Transport channels

This section is `periphery`'s work on transport channels (§3.2, §3.4):
the strategy's settings and prompt sections, the `escalate` tool, the
structural rules and the eval switch (§3.11.1), escalation labels, criteria
rewrites, and the anomaly notice for a reply that failed critique after
an instruction. A subagent is the `subagent` tool with K7's arguments.

A transport channel is the supplement's (Terminology). The test is the
transport part of the channel's id (`Channel.transport`,
`corvidae/channel.py`), not `TransportPlugin.owns`, which is true of
the main channel for the CLI while it is attached (K9). So `cli:local`
is a transport channel, and `main:stream` is not in either state.

- **Kernel.** K2 (a transport channel's profile), K3 (the strategy's
  defaults, beneath the operator's entries) and K7. An escalation is
  offered to the admission seam (K1). The failed turns behind
  `error_threshold` are counted from K10.
- **Build order.** Phase 3, except the `subagent` arguments and criteria
  rewrites, which are phase 4 (TRD §13).
- **Decisions.** M9 and M12; TRD decisions C3, C4 and C5; open
  questions 2, 3, 5, 7, 9, 11, 17, 18 and 19; gaps 7 and 8.

Under the strategy the main channel's queue has a default latency
bound, so that a waiting escalation can be reported overdue (open
question 11). How the strategy layers it is open (TRD §15.1), and its
value is specified in the issue that builds escalation.

Its tables are in TRD §11. Its tools and config keys are specified in
the issue that builds each.

## 7. Long-lived forks

This section is `forks`' work (§3.5). The main channel, or a fork,
forks its window onto a channel `main:fork:<uid>` that runs until it
joins or is abandoned, and the join or abandonment report goes to its
parent. A fork can block its parent for a bounded wait, take the main
channel's notifications while it blocks (routing, during which
`main_channel()` returns the fork's channel), be retaken from its fork
point, or work a transport channel that is set pass-through
(`work_channel`).

- **Kernel.** K4 (a blocked parent's queue is held), K5 (pass-through),
  K6 (a fork's head is its parent's) and K8 (a fork runs under its
  parent's lease key until it takes its own). A fork's start is offered
  to the admission seam (K1).
- **Build order.** Phase 5 (TRD §13).
- **Decisions.** M8; TRD decisions A1, A2, A3 and A4; open question 10;
  gaps 3, 5 and 11.

Its tables are in TRD §11. Its tools and config keys are specified in
the issue that builds it.

## 8. The slot manager

**Deferred (TRD decision D1).** The owner judges llama-server's RAM
prompt cache adequate for the workload for now, so this section and
phase 6 are not on the path. Phase 7 needs phase 6 and waits with it;
the owner named only phase 6. `hold_queue` and `resume_queue`
are not deferred.

Everything in this section waits for #366, except `hold_queue` and
`resume_queue`, which `core_periphery` builds in phase 5 on the
kernel's stop and resume (TRD decision C6). No lever in it has been run
on the pinned build (#1009).

`slots` orders leases and pages contexts between a server slot and
saved slot files, at the main channel's direction (§3.3). `hold_queue`
and `resume_queue` stop and resume a channel's lease key. `hold_queue`
refuses the main channel while `slots` is not loaded, because nothing
would then resume the main channel's own queue (§3.3.6, §3.3.7).

- **Kernel.** #366's order hook, and the stop and resume the kernel
  has (`corvidae/lease.py`). No K-numbered change.
- **Build order.** Phase 5: `hold_queue` and `resume_queue`. Phase 6:
  `slots` on one head. Phase 7: more heads and router mode (TRD §13).
- **Decisions.** TRD decisions D1, C6, A1 and A8; open questions 1, 6,
  15 and 16; gap 4.

Its tools, tables and config keys are specified in the issue that
builds each.

## 9. Limits and trust

`limits` gives verdicts at the inbound gate and at the admission seam
(§3.12): a cap on each channel's accepted and unfinished messages, a
ceiling on waiting internal work, and a hop count on each chain.
`notify_other_channel` calls the seam and carries the chain. Trust
stamping (§3.4.6, §3.4.7) waits for the trust plugin (#138).

- **Kernel.** K1: the seam and the count of waiting work. The inbound
  gate is the base's `should_process_message`. The hop count holds
  across a restart once #318 stores annotations with accepted items.
- **Build order.** Phase 1, which is built and described in
  `docs/configuration.md` and `docs/design.md`: the inbound cap and the
  ceiling. Phase 3: chains and hops. Phase 5: stopped channels and the
  ceiling (TRD §15.1). Phase 8: trust (TRD §13).
- **Decisions.** TRD decisions A7, A10 and C2, with the amendment of
  base §3.1.3 and §3.5.10 that §4 of the supplement lists (owner,
  2026-11-16). Phase 1 sends no notice to a rejected sender; the notice
  waits on a transport-declared one-to-one flag (owner, 2026-11-17;
  #1051). Messages from users are left out of the ceiling, because the
  inbound cap bounds them per channel (owner, 2026-11-17, #1052). Open
  question 21; gaps 1, 2 and 9.

What is not built yet is specified in the issue that builds it.

## 10. Cognition by context

The goal block (TRD §10.1) and the digest (TRD §10.5) are built with
the main channel and run in a base install. The rest of this section is
the strategy's (§3.7, §3.1.10): per-channel switches for consolidation
and appraisal, and a consolidation trigger by age for transport
channels (§3.7.4).

- **Kernel.** K3's tunables layer carries the switches and the age. K2
  puts an unmapped stage's work for a channel on that channel's
  profile.
- **Build order.** Phase 2: the goal block. Phase 3: the appraisal
  switch, the age trigger and the digest. Phase 5: the consolidation
  switch. Phase 6: consolidation's yield (TRD §13).
- **Decisions.** M10, M17 and M19; TRD decisions D2, D3 and D4; the
  decision on #1031 (TRD §2); open questions 14, 16 and 17; gap 6.

The switches' and the age trigger's keys are specified in the issue
that builds each.

### 10.1 Goal block (base §3.14 item 8, §3.6, principle 20, gap 6)

`goals` implements `transform_system_prompt` for the main channel
and renders the block there, with the strategy or without it (M17).
Base §3.3.8 re-resolves plugin sections
only at a compaction boundary or conversation start, which gives the
pinning and the byte stability of §3.6.2–3.

- One line per open goal, in `position` order: the text collapsed to
  one line, `status`, and the age of that status.
- `Goal` (`goals.py`) has `status` and `updated_at`. A
  `status_changed_at` column is added, so editing a goal's text does
  not reset the age.
- When the block would pass `goals.block_share` (5%) of the main channel's
  `max_context_tokens`, it lists the lines that fit and ends
  `and K more`. One warning names K and the key.
- A goal created, changed or retired between boundaries is appended as
  a CONTEXT row at the main channel's tail.

### 10.5 Bounded awareness (base §3.14 item 3; TRD decision D2)

The main channel learns what other channels handled themselves through
their memories, admitted at its tail. This is `main`'s and runs in a
base install, over whatever memories the base triggers wrote (M10).
Under the strategy the age trigger (TRD §10) adds to those.

`main` implements `before_agent_turn`
(`corvidae/hooks.py`) for `main:stream` and no other channel, and
acts only with the memory and funnel plugins loaded. That hook fires
before each model call, tool-result turns included, except the re-run
of a turn after an unreachable backend (`corvidae/agent.py`,
`if not item.retry`).

- **Reading.** `MemoryPlugin.since(after_id: int, limit: int,
  exclude_prefix: str) -> list[dict]` is new: the indexed
  memories with an id above `after_id`, oldest first, leaving out those
  whose channel id starts with `exclude_prefix`. `main` passes `main:`,
  so the main channel's own memories and its forks' are not echoed back, and a
  `limit` of 20, a constant of the plugin; more than that wait for the
  next call. Each dict has what `MemoryPlugin.recent` returns today
  (`id`, `summary`, `channel_id`, `age_seconds`) and one more,
  `oldest_age_seconds`: the age of the first message the record's own
  consolidation covered. Memory stores that time with the record when it
  is written, in a new `memory.range_started_at` column; a record no
  consolidation wrote (`write_record`) carries its `created_at` there.
  The stored range will not do, because a near-duplicate merge widens
  the stored range back to the older record's start (`memory.py`,
  `_insert_record`) and would make a new exchange look as old as the one
  it resembles. `age_seconds` is counted from the last (`memory.py`,
  `source_timestamp`), and §3.7.4's lag is counted from the oldest.
- **Admitting.** The memories go in through the funnel, as base §3.7
  requires of every subsystem's output: `main` calls
  `funnel.admit_detailed` (`funnel.py`) with source `digest` and one
  line per memory, oldest first: a marker naming the memory's id, its
  channel id, `oldest_age_seconds` and its summary. The funnel frames
  them as data, appends and persists the CONTEXT row, and applies the
  source's budget (`funnel.budgets.digest`, else
  `funnel.default_budget`). That budget is base §3.14 item 3's bound on what one
  call is given.
- **The key.** The funnel finds a duplicate by looking for the key's
  text in the source's rows, so the key has to be in the line. Each
  line's key is its marker, in a form no other id's marker contains, as
  memory's own `memory <id>)` is (`memory.py`).
- **The watermark.** `digest_memory_id` in `cp_state` (TRD §11) is the
  highest id up to which every memory was admitted or dropped as a
  duplicate,
  both of which `admit_detailed` reports. `main` stores it after the
  call returns. An entry the budget left out stops it, so that entry
  and the ones after it are offered again on the next call; those
  already in the window are dropped by their key. A line that alone is
  over the budget is cut to fit, so no memory can hold the watermark
  for good, short of a window cap the operator sets
  (`funnel.window_budgets.digest`), which holds entries until a
  compaction makes room. The funnel reports an entry admitted even when persisting
  its row failed (`funnel.py`), so such a row is in the live window and
  lost at a restart. At `main`'s first start the
  watermark is the highest memory id there is, so history is not
  replayed into the main channel.
- **Duplicates.** The funnel matches a key against the same source's
  rows only. A memory the main channel's own retrieval admitted under source
  `memory` can therefore also arrive once under `digest`.
- **Logging.** Each admission is logged at info with its count and the
  largest `oldest_age_seconds` in it: the measured lag of §3.7.4. When
  any are left out, or `since` returned a full page, one warning per
  `anomaly_interval` names the count
  and the funnel keys that limit the source (`funnel.budgets.digest`,
  `funnel.window_budgets.digest`).
- **No turn.** Nothing is enqueued. A main channel with no call to make is told
  at its next call. Where `main.idle_after` is set, the idle beat
  (TRD §5.3) is one: its notification starts a turn and so a call.

**What the rows cost.** A CONTEXT row is never summarised, and it
leaves the window when a compaction's cut passes it (`docs/design.md`).
After that the memory is reached by retrieval, like any other. Base
§3.7 Memory item 1 leaves CONTEXT rows out of the count of
un-consolidated messages, so a digest row does not by itself start a
consolidation in the main channel.

## 11. Storage and restarts

All tables are in `sessions.db` (base principle 8), created by the
plugin that owns them.

| Table | Owner | Columns |
|---|---|---|
| `cp_state` | `main` | `key`, `value` (holds `digest_memory_id`) |
| `cp_forks` | `forks` | `uid`, `parent`, `fork_point`, `blocking`, `route`, `wait_started`, `own_lease`, `state`, `ended_at` |
| `cp_stops` | `core_periphery`, `forks` | `channel_id`, `kind` (`stop` or `pass_through`), `set_at`, `set_by` |
| `cp_prompt_revisions` | `periphery` | `id`, `channel_id`, `text`, `trace_id`, `chain_id`, `state`, `verdict_ok`, `verdict_reason`, `created_at`, `applied_at` |
| `cp_work` | `core_periphery` | `id`, `kind`, `channel_id`, `chain_id`, `started_at`, `ended_at`, `outcome` |
| `cp_requests` | `core_periphery` | `id`, `command`, `argument`, `created_at`, `applied_at` |
| `slot_saves` | `slots` | specified with phase 6 (TRD §8) |
| `outcome_labels` | `outcome_log` | `trace_id`, `channel_id`, `kind`, `source`, `reason`, `created_at` |

**At startup:**

- `main` registers the main channel, and `forks` every fork in state
  `running`, with its `head_from` and `lease_key` as recorded; each
  replays from the log like any channel (gap 4), and
  queued items return once #318 lands.
- `forks` re-holds the queue of each parent still inside its wait
  bound, and applies the bound at once to any past it.
- Each `cp_stops` row is re-applied, and one warning per row names the
  channel and how long it has been stopped.

**The operator's path (§3.3.7, gap 9; TRD decision A5).** The strategy
registers two subcommands in the `corvidae.commands` entry-point group:

- `corvidae resume <channel-id|--all>`
- `corvidae fork end <fork-uid>`

Each writes a `cp_requests` row from a second process. `core_periphery` reads the table every
`request_poll` with `Clock.call_later` (`corvidae/clock.py`) and
applies each row; a resume removes the `cp_stops` row. No channel queue
is involved.

**Editor sessions (open question 13; TRD decision A6).** `main`, and every plugin in the
strategy's distribution except `limits`, returns from `on_init` without acting when `config["_acp_mode"]`
is set, which `corvidae acp` does (`packages/corvidae-acp`), and
logs one info line saying so. An editor session runs the base topology
with no main channel of its own. `corvidae
serve` and `corvidae cli` both run `main`, and the strategy where it is
configured.

## 12. Configuration

```yaml
main:                          # the `main` plugin's block (M11); absent = these defaults
  profile: null                # K2; an LLM profile's name; unset = the agent-wide default chat profile
  idle_after: null             # seconds of system idle before an idle beat; unset = no idle beat (M13)
  idle_prompt: null            # unset = the built-in prompt; prompts/main-idle.md is its documented copy
  attach_cli: false
  latency_bound: null          # seconds; unset = no bound of its own; needs #365 (TRD §15.1)
  observables_period: 60
  anomaly_interval: 900
# funnel:
#   budgets:
#     digest: 512              # tokens of other channels' memories per main-channel call; absent = funnel.default_budget
goals:
  block_share: 0.05            # share of the main channel's max_context_tokens
```

The strategy owns two top-level blocks: `core_periphery:`, with
`error_threshold`, `request_poll` (M12) and the sub-blocks `periphery`,
`fork` and `slots`; and `limits:`. Their defaults, and the keys this
document does not name, are specified in the issue that builds each
(TRD §6 to §10), and those built are in `docs/configuration.md`.

Every key is validated at startup; a bad value aborts with the key, the
value and the accepted values (base principle 5). Each is documented in
`docs/configuration.md` and `agent.yaml.example` in the phase that adds
it.

## 13. Build order

Each phase leaves a system that runs, and ends with harness probes
(`harness/README.md`) whose pass criteria are read from `sessions.db`
or the log. Phases 1 to 5 run with the main channel and transport channels on one
model and one head (§3.8.4, §3.8.6), on the kernel's default lease
order.

| Phase | Builds | Needs | Probe |
|---|---|---|---|
| 1 | K1; `limits` (TRD §9) | #814 | a task started at `max_waiting` returns the refusal text and a warning is logged; a tool result at the same depth is accepted |
| 2 | K9, K10; `main`: channel, `attach_cli`, idle beat, observables (TRD §5.5, the phase-2 part); goal block | #1031, #1080, phase 1 | the main channel's id is `main:stream` before and after a restart; with `main.idle_after` set, an idle period produces one `idle` row on it and, with `heartbeat` loaded, none on `internal:heartbeat`; with it unset, an idle period produces none on either; the system prompt's hash is equal on every call between two compactions while a goal changes |
| 3 | K2, K3; the per-channel appraisal switch (TRD §10); `core_periphery`: `instruct`, `cp_work`, `work_status` and `decline_escalation` (TRD §5.6), the `error_threshold` anomaly; `periphery`: settings, sections, `escalate`, structural rules, the eval switch, exact wording, labels, chains, the `notify_other_channel` change of TRD §9; the age trigger, and the digest in `main` with `cp_state` (TRD §10.5) | #234, phase 2 | with the eval switch (§3.11.1) set to always escalate, a message produces an `escalation` row on the main channel and a reply on the channel; set to never, none; a forced loop stops at the hop limit (TRD §9) with the user told; the main channel's exact text is byte-equal in the transport channel's window; a transport channel message that is not escalated is in a CONTEXT row at the main channel's tail by the main channel's first call after the age trigger's period (§3.7.4) and the consolidation's duration, and no main-channel turn was started for it; with the transport channel on a second profile and the `consolidation` stage unmapped, that consolidation's request goes to the transport channel's profile |
| 4 | K7; tail import; criteria rewrites | #235, phase 3 | a subagent given `tools=["read_file"]` has no other tool in its request; a rewrite is absent from the transport channel's prompt before its next compaction and present after (gap 7); a rewrite for a channel the operator froze is refused (TRD decision C5) |
| 5 | K4, K5, K6, K8; `forks`: long-lived forks, blocking, routing, bound, join, abandon, refork, pass-through, restart, `hold_queue` and `resume_queue` in `core_periphery` (TRD §8, on the kernel's stop and resume), the per-channel consolidation switch (TRD §10), `cp_requests` with `corvidae resume` and `corvidae fork end`, the operator's setting that makes a background stage's forks block (§3.5.7) | #318, phase 3 | a blocking routed fork that never joins: after the bound on the blocking wait (§3.5.7) an escalation is handled by the main context; a join appends one row to the parent that names the message the fork sent; a restart mid-fork leaves the fork running and the wait still bounded; under pass-through an inbound message is in the transport channel's window with no model call on that channel; `hold_queue` on the main channel returns the refusal text and stores no `cp_stops` row; after `hold_queue` on a fork that shared its parent's lease, the parent's next call is granted |
| 6 | `slots` on one head: order, paging, stamped saves, shutdown save, the slot tools (TRD §8); consolidation's yield | #366, #365, phase 5; deferred (D1) | after a page-out and page-in the next call's `cache_n` is within 5% of the prompt length; a file with a changed stamp is deleted with a warning and the call prefills; a slot tool called on a hosted provider reports that it had no effect (§3.3.8) |
| 7 | Two models on separate providers, more heads, router mode: not designed | #1009's report, phase 6; deferred with it | alternating a main-channel call and a transport channel's loads neither model twice (§3.8.5) |
| 8 | Trust stamping | #138 | an instruction written after an untrusted escalation carries the untrusted level |

K3, K4, K5, K6 and K8 were in phase 1 until the owner moved each to
the phase that first uses it (2026-11-17): built earlier, each would
have shipped with no caller. `cp_work`, `work_status` and
`decline_escalation` moved from phase 2 to phase 3 for the same reason
(owner, 2026-11-18; #1058, ruling 2): every kind `cp_work` records is
first built in phase 3 or later. `cp_state` is built in phase 3 too,
with the digest, the one value it holds (M8). Phases 6 and 7 are deferred (TRD decision D1). Phase 7 is not designed here. Until #1009 reports, all that exists is
the README's account of router mode.

Each phase updates `docs/design.md`, `docs/configuration.md`,
`docs/plugin-guide.md` and `docs/threat-model.md` for what it adds. The
threat-model entries known now: `escalate` and `instruct` (untrusted
text reaches the main channel and comes back out), criteria rewrites, on by
default (gap 7), `work_channel`, the two subcommands, and the digest
(TRD §10.5): memories made from users' messages reach the main channel's window
without the main channel asking for them, and a summary that contains another
memory's marker makes the funnel drop that memory as a duplicate, as
source `memory` already allows.

## 15. Open, and not in this document

### 15.1 Open for the owner

- **Compaction of a subagent.** §3.7.1 says compaction
  runs for every context and excepts only consolidation. The
  `subagent` loop has no compaction and is bounded by
  `subagent.max_turns`. Either §3.7.1 gains the exception or K7 gains
  the mechanism. This document builds neither and recommends the
  exception: a task that outgrows its window is better split by its
  launcher. Critique is settled (#1031): a task's result is critiqued
  where it lands, and the loop itself is not.
- **K8 leaves one edge undesigned.** The owner approved K2 to K6, K8
  and K9 as kernel contracts on 2026-11-16 (TRD §4). The edge: a fork's call already waiting under
  the shared key when that key is stopped waits with it, and the fork
  takes its own key (TRD §7) from its next call.
- **#365** was not among the prerequisites accepted in session
  (TRD §2).
- **A consolidation of very little.** The age trigger consolidates a
  range however small (§3.7.4), so a channel with one short message
  per period writes one memory per message. Whether such a range
  should be held for the next is not decided; the measured lag and
  the memories written are the evidence.
- **Phase 7 is deferred with phase 6** (TRD §8). The owner named
  phase 6; phase 7 needs it.
- **The age trigger's period** (§3.7.4; TRD §10): no default has been
  measured.
- **The digest's default budget is small.** At `funnel.default_budget`
  (512 tokens) and memory's entry target (256), one or two memories go
  in per main-channel call. `funnel.budgets.digest` is unmeasured like the
  other defaults.
- **D4 beyond forks.** The owner approved the rule for forks; K2 also
  applies it to a stage's other work for the same channel, so that
  base §3.8 item 4's one profile per stage holds per channel.
- **Trust on a digest row** (TRD §10.5) waits for #138 like the rest
  of TRD §9: the row would carry the lowest trust level of its
  memories.
- **Stopped channels and the ceiling.** From phase 5 the ceiling on
  waiting work (TRD §9) leaves out what a stopped channel holds, so
  that items waiting for a resume do not refuse other contexts' work.
  No decision states this rule; it is the agent's judgment.
- **A hold on a provider with no heads has no effect.** `hold_queue`
  stops a lease key (TRD §8), and a provider with no heads has no
  leases (`corvidae/lease.py`). The
  kernel has no stop there, and §3.3.7's "keep a paused channel
  stopped" is then met only as §3.3.8's no-effect report. K4's queue
  hold could serve instead, if the owner wants pausing to hold on
  hosted providers. Where only some providers declare heads, a channel
  served by one that does not is recorded as stopped while nothing
  holds it.
- **TRD decision C4 calls the revision table append-only**, and
  `cp_prompt_revisions` (TRD §11) has a `state` that changes after a
  row is written. Either the wording or the design gives way.
- **Continuous mode** (TRD §5.3; M7): how a turn names its next wake,
  and the unit of the budget cap, are not decided. Whether either
  needs a change to `docs/kernel-contract.md` or a loop file is
  unchecked.
- **Awareness without cognition.** The digest is built from memories,
  so a base install without the memory and funnel plugins has reach and
  the idle beat and no awareness (base §3.14 item 3). M10 accepts that
  as stated and does not solve it.
- **What the strategy's plugins need from `main`.** Four things M5
  and M12 do not settle across the package boundary: how their fields
  join `observables()`, and how the tool reaches forks (TRD §5.5);
  which plugin writes the log of samples §3.10.5 requires (TRD §5.5);
  how `forks` changes what `main_channel()` returns while it routes
  (TRD §5.1, §7); and whether their anomaly notices are paced by
  `main.anomaly_interval` or a key of their own, since M12 puts each
  key with the package that reads it.
- **What `main` needs from cognition for the digest.** M5 puts the
  idle beat's sections through a hook (#1080). It does not say how `main`
  reaches `MemoryPlugin.since` and `funnel.admit_detailed` (TRD §10.5)
  without importing the cognition distribution.
- **Goals' section and the main channel's beat.** The main channel's
  beat has no goals section (M19), and `goals` gives the fallback
  heartbeat's beat one (`goals.py`, `on_heartbeat_collect_prompts`).
  How goals' section stays out of the main channel's beat through
  #1080's hook is open.
- **The idle beat without `persistence`.** The beat's trigger is that
  nothing has been logged for `idle_after` seconds (TRD §5.3), and
  `persistence` is an optional dependency of `main` (TRD §3.2). Without
  it `heartbeat` logs an ERROR at startup and never beats
  (`docs/configuration.md`). What `main` does is not decided.
- **No idle actor in an editor session.** `main` does not act under
  `corvidae acp` (TRD §11) and `heartbeat` does not beat while `main`
  is loaded (TRD §3.3), so an editor session beats only with `main`
  disabled. That is the agent's reading of M6, not a decision.
- **The turns the main channel starts for itself have no latency
  bound.** Base §3.13.5 has agency take the bounds base §3.1.16 gives
  idle work, and base §3.7 Heartbeat gives the beat one so a busy
  system cannot starve it. `main:stream` is a channel key, so a latency
  class (#365) can bound its wait for a context head; with no class on
  it and `main.latency_bound` unset (the item below) the beat and the turn an
  anomaly notice starts (TRD §5.5) wait for one with no bound. The beat
  also lacks base §3.1.16's bound on its trigger: it fires only after
  `idle_after` seconds of quiet (TRD §5.3), so steady traffic holds it
  off, as it does the heartbeat's (`heartbeat.py`). The requirement is
  unmet, and no bound is designed here.
- **`main.latency_bound` as seconds.** It is unset by default, so the
  main channel's queue has no bound of its own (TRD §12); under the
  strategy it has a default one (open question 11; TRD §6). K3 layers
  a plugin's defaults for `ChannelConfig` and tunables, and
  `main.latency_bound` is a `main:` key, so how the strategy sets that
  default is open. #365 gives a channel its
  bound through a named latency class (`llm.latency_classes`, and
  `latency_class` on a channel; `docs/configuration.md`). Whether the
  main channel's key stays a number of seconds or names a class is the
  owner's.

### 15.2 Not designed here

- **The editor as a pass-through transport channel.** It needs `corvidae acp`
  to relay to the daemon, a base PRD change (open question 13).
- **Cryptographic provenance** (#507).
- **Logprob confidence** for escalation, which waits for labels (open
  question 2).
- **One context serving several transport channels** (open question 7).
- **Consolidating before a page-out**, which waits for measurement
  (open question 16).
- **Continuous mode** (TRD §5.3; M7), which waits for #365.
- **The commitments feed** to idle turns (TRD §5.3).
- **Tone continuity**, which the operator judges (open question 4).
