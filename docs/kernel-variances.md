# Kernel variances

How the tree is laid out around `docs/kernel-contract.md`: which modules
under `corvidae/` are plugins, which are undecided, and which hooks the
contract does not list. The contract names the kernel files and the loop
files. Every other Python file under `corvidae/` is in section 1 or 2.

## 1. Plugins that live in `corvidae/`

No kernel or loop file imports these. Each loads by entry point, runs as a
command (`scaffold.py`), or is a helper those import.
They are plugins.

- `channels/split.py`, `channels/stale.py`, `channels/_registers.py`,
  `attachments.py`: helpers transports import. The cognition package's
  markdown recall also imports `channels/split.py`.
- `mcp_client.py`: MCP servers' tools.
- `scheduler.py`, `cron.py`, `scheduler_file.py`, `scheduler_watch.py`: the
  scheduler.
- `task.py`: the `task` plugin. It runs background work (subagent and
  `fork_self` runs, appraisal's and critique's silent tasks) on a worker queue,
  answers `task_status` and `task_result`, and delivers a result with
  `on_notify`. The loop does not look it up.
- `compaction.py`: answers `resolve_agent_compaction`.
- `held.py`: the `held` plugin. It keeps text for a channel until a turn can
  take it, then appends it as a framed context row. It works from
  `before_agent_turn` and `on_agent_response`, declares `before_held_compose`,
  `transform_held_admission` and `on_held_admitted`, and can be disabled.
- `fork_plugin.py`: the `fork` plugin, which runs forks of a channel's window
  and builds the inputs of a view call.
- `config_watcher.py`: reloads `agent.yaml`.
- `metrics.py`: usage log and metric sinks.
- `jsonl_log.py`, with `jsonl_rotate.py`: the JSONL mirror of the log.
- `scaffold.py`: the plugin scaffold command.
- `tools/settings.py`, `tools/fork_tool.py`: tool plugins.

## 2. Undecided

The owner settles each of these by naming its file among the contract's
kernel or loop files. This list decides nothing: a change to
one of these modules proceeds as the contract says.

Features `agent.py` imports and calls on the dispatch path:

- `provenance`: what the loop observed about an item, and the values a
  plugin's answer to `on_agent_notify_received` supplies (the cut's record and a
  read-back's source), stored with its row and
  rendered as a header in the prompt. The loop sets it on every item it builds.
- `attribution`: a context variable naming the stage, channel and trace of the
  running call. The loop sets it around every item so that the tool calls it
  starts and the model calls carry the trace id.
- `checks`: calls a hook's implementations concurrently and waits no longer
  than a channel's allowance. The loop uses it for `should_execute_tool` and
  the final `should_send_response`, and waits for each; `held` uses it for
  `before_held_compose`. A check's refusal that arrives after the wait reaches
  the loop's `on_late`, which announces it with `on_agent_check_refused_late`
  and does nothing else with it.

Every other module under `corvidae/`, none of which the contract names: `llm`,
`llm_plugin`, `fork` (the pure helpers the window's budget cut, `channel`, `compaction`,
the `fork` plugin and the cognition plugins import; `fork.py` is not a plugin), `lease`, `tool`, `tool_collection`, `tool_policy`,
`tools/` (shell, files, web, subagent, `task_pipeline`, backends), `context`,
`channel`, `clock`, `spill` (cuts an over-long tool result in its implementation of
`on_agent_notify_received`, and cuts a notification a plugin sends through
`spill.notify` before `on_notify` fires, the hook carrying that cut's record, and
keeps the source of each file it writes in a table of its own;
the loop imports nothing from it),
`outbound`, `trace`, `admission`, `prompts`, `thinking`,
`shutdown`, `runtime`, `plugin_loader`, `main`, `commands/serve`, `logging`,
`envref`, `system_locale`, `tuning`, and the package `__init__` files.

## 3. Hooks

Hooks in `hooks.py` that the contract does not list:

- `should_start_work`: offers a task, a fork or a note for a verdict before it
  starts. The tools that start the work fire it.
- `before_compaction`: `compaction` fires it before it drops rows.
- `register_llm_stages`: `llm_plugin` fires it.
- `on_metrics`: any plugin fires it; the loop fires it on a failed turn.
- `resolve_channel`: transports answer it, and `channel` fires it.
- `on_compaction`: `compaction` fires it with the summary that replaced a
  window's oldest rows. Persistence stores the summary from it, and the loop
  refreshes the channel's system prompt and tool set.
- `send`, `register_tools`, `persist_message`, `on_message_persisted`,
  `on_turn_ended_without_final`: the contract lists what replaces each. See
  the "Hooks" entries under Known gaps.

One plugin fires each of `before_compaction`, `on_compaction` and
`register_llm_stages`, so by the contract's rule each belongs to that plugin.
`on_compaction` stays here because persistence writes the summary from it.
`register_llm_stages` stays because it is synchronous and an implementation
that raises stops `llm`'s start, while the contract says an `on_` hook fails
soft.

Hooks slated to go, since only one component can answer each
(`resolve_conversation` is declared in `hooks.py`, `resolve_agent_compaction` in
`corvidae/agent.py`):

- `resolve_conversation`: returns a channel's stored history. A caller asks
  persistence directly, as a declared dependency.
- `resolve_agent_compaction`: shortens a window near its budget. Compaction runs
  from a general hook that fires before the model call and before the
  loop's trim.

## 4. Known gaps

Guarantees of the contract, and of PRD principle 1, that the code does not
meet. The list is not complete, and nothing depends on it being so.

- PRD principle 1: the runtime registers `registry`, `clock` and `spill`
  itself. None of them loads from an entry point, naming one in
  `plugins.disabled` leaves it loaded without a warning, and
  `plugins.replace` refuses them. The code calls them kernel objects; the
  contract names none of their files.
- Loop 1: a reply cut off in its reasoning is re-run once, and with
  `reasoning_reopened: rerun` on the LLM profile a reply that reopens
  reasoning after its answer is re-run once too, so a turn can make two model
  calls by default and three with that setting.
- Loop 3, one result: with `max_tool_calls_per_turn` set on a channel, the
  calls past the cap stay in the stored assistant row and get no result, only
  a context row that names them.
- Loop 3, one result: at the channel's turn limit (`max_turns`) the tool
  calls in the model's reply are removed from it and get no result, and the
  exchange ends with a reply.
- Loop 3, a later model call sees it: when the turn after an exchange's last
  result fails and is not retried, no model call is made until another item
  arrives on the channel.
- Loop 3, time limit: `tools.call_timeout: null` or `0`, or the same under
  `tools.timeouts.<name>`, removes the limit. A call that never returns then
  keeps its exchange waiting and one of the `daemon.max_concurrent_tool_calls`
  slots, which every channel shares.
- Loop 4: rows a plugin appends in `before_agent_turn`, held text included,
  enter the window after it is cut to the limit. A system prompt over the limit, or
  a newest row that cannot be cut to fit, is sent as it is with a warning.
- Loop 5: the record that carries the exception has the channel and no trace
  id; the trace id is on the item's `queue item timing` record. An exception
  outside the model call sends the channel no notice.
- Loop 7: a message coalesced into a later message's turn keeps its trace id
  through admission and `on_message_persisted`; the reply and every later hook
  carry the last message's id, and nothing closes the earlier ones.
- Loop 8, reload: a window rebuilt from the log can differ from the window it
  replaces. The loop rebuilds one after a restart, and after an ACP
  `session/close` followed by `session/load` or `session/resume`. Messages
  dropped to fit since the newest summary come back at the head of the
  window, after that summary if there is one; a message cut in memory to fit
  is whole; and a message whose log write failed is gone.
- Loop 14, rows in the log: the header and the fence are rendered from a
  record the loop stores with the row. A notification whose row has no
  record, and a notification or a declared tool's result whose record does
  not decode, are rendered with no header and no fence. A record that does not
  decode is logged with the row's id. A result stored before its tool
  declared outside content is rendered as the result of a tool that declared
  nothing.
- Loop 14, a result with no declaration held: the loop reads a tool's
  declaration when it dispatches the call, keeps it until it handles the
  call's first result, and does not keep it across a restart. A result queued
  for a call whose declaration it does not hold is stored as the result of a
  tool that declared nothing.
- Loop 14, a late result: a declared tool's result that arrives once a later
  inbound message or model output is in the window is rendered under a line
  that names its tool, above the header and outside the fence. The line carries the tool's
  name unchanged, so a name with a line break in it adds lines above the
  header. An MCP server chooses the names of its tools.
- Queue 2: a `should_process_message` implementation that raises leaves the
  message neither admitted nor rejected. A message that arrives while the
  daemon is stopping, or before a start that then fails, is logged and
  returned with neither.
- Queue 3 and Loop 12: an exception raised before an admitted message is
  appended to its window consumes the message. With `agent.system_prompt`
  naming a missing file, every message on a new channel is lost this way.
- Queue 4 and Loop 12: a notification put on a queue before the loop has
  started fails in `channel_system_prompt`, is logged and is consumed.
  `on_notify` does not wait for the start as `on_message` does.
- Queue 5: no handler registers with the kernel. `Agent`, in a loop file,
  creates each channel's queue and starts it with its own processor.
- The kernel and the loop: intake lives in a loop file (`Agent.on_message`
  runs admission and enqueues; `Agent.on_notify` enqueues). `hooks.py`, a
  kernel file, declares the loop's hooks. The loop reaches kernel objects
  beyond what "The kernel" states, for example `pending_items` on a queue.
- The loop, its hooks: `tool_collection` fires `register_tools` and `tool`
  fires `transform_tool_result`. Neither is a loop file.
- Persistence 5: a write whose statement cannot be interrupted is abandoned
  and may still commit; one whose rollback fails twice leaves its transaction
  open. Either way every later write is refused until restart
  (`WriteAbandoned`). The goals plugin's `_seed_cmd` and `_repair_cmd` write
  the database from a second process, with no deadline.
- Hooks, `should_`: `should_execute_tool` and the final `should_send_response`
  wait no longer than the channel's check allowance, so a refusal that arrives
  later does not win. The other `should_send_response` firings lose every
  verdict when one implementation raises.
- Hooks, names: `hooks.py` declares `on_send` as `send`, `on_register_tools`
  as `register_tools` and `on_trace_started` as `on_message_persisted`.
- Hooks, `on_send`: `send` is not dispatched as an observe hook, so an
  implementation that raises raises to the caller.
- Hooks, `on_message_logged`: not declared. The loop fires
  `persist_message` for each message but a summary. Persistence writes the
  message from its implementation and returns the id, and `jsonl_log`
  implements it too, so the JSONL mirror gets a message whether or not the
  write to the log succeeded. Persistence and `jsonl_log` write a summary from
  their `on_compaction` implementations.
- Hooks, `on_turn_ended`: declared as `on_turn_ended_without_final`, which
  carries no outcome and fires only where the outcome would be `nothing`.
- Hooks, `on_register_tools`: an implementation of `register_tools` that
  raises stops the ones after it from running.
- Who decides: modules the contract does not name keep some of its
  guarantees: `context` the window limit, `tool_collection` the tool time
  limits, `provenance` and `context` the header and fence of Loop 14. A
  change to one of them does not go to the owner.
- Hooks, load order: tool schemas reach the model, and `before_agent_turn`
  rows enter the window, in entry-point order. `held`'s rows land after its
  `transform_held_admission` policy answers. `silence` and `skills` both wrap
  `transform_system_prompt`, and wrappers apply in registration order, so the
  order of their text in the prompt follows entry-point order.
