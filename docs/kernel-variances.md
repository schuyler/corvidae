# Kernel variances

How the tree is laid out around `docs/kernel-contract.md`: which modules
under `corvidae/` are plugins, which are undecided, and which hooks the
contract does not list. The contract names the kernel files and the loop
files. Every other Python file under `corvidae/` is in section 1 or 2.

## 1. Plugins that live in `corvidae/`

No kernel or loop file imports these. Each loads by entry point, runs as a
command (`commands/redact.py`, `scaffold.py`), or is a helper those import.
They are plugins.

- `channels/split.py`, `channels/stale.py`, `channels/_registers.py`,
  `attachments.py`: helpers transports import. The cognition package's
  markdown recall also imports `channels/split.py`.
- `mcp_client.py`: MCP servers' tools.
- `scheduler.py`, `cron.py`, `scheduler_file.py`, `scheduler_watch.py`: the
  scheduler.
- `compaction.py`: answers `resolve_compaction`.
- `config_watcher.py`: reloads `agent.yaml`.
- `metrics.py`: usage log and metric sinks.
- `jsonl_log.py`, with `jsonl_rotate.py`: the JSONL mirror of the log.
- `commands/redact.py`: the offline redaction command.
- `scaffold.py`: the plugin scaffold command.
- `tools/settings.py`, `tools/fork_tool.py`: tool plugins.

## 2. Undecided

The owner settles each of these by naming its file among the contract's
kernel or loop files. This list decides nothing: a change to
one of these modules proceeds as the contract says.

Features `agent.py` imports and calls on the dispatch path:

- `task`: runs each tool call on a worker queue and returns its result with
  `on_notify`. The loop needs it for every tool dispatch.
- `fork`: a background model call over a prefix of a channel's window
  (`Agent.fork`). No turn needs it; the window's budget cut uses its
  tool-block snap.
- `held`: keeps text for a channel until a turn can take it, then appends it as
  a framed context row. The loop calls it before each model call except a
  retried turn's and an in-turn re-run's, at the end of each item, and for a
  held notification's text.
- `spill`: cuts an over-long tool result or notification and writes the full
  text to a file. The loop calls it for every tool result over the cap.
- `provenance`: what the loop observed about an item, stored with its row and
  rendered as a header in the prompt. The loop sets it on every item it builds.
- `attribution`: a context variable naming the stage, channel and trace of the
  running call. The loop sets it around every item so that tool tasks and model
  calls carry the trace id.
- `checks`: calls a hook's implementations concurrently and waits no longer
  than a channel's allowance. The loop uses it for `should_execute_tool`, the
  final `should_send_response` and `before_compose`.
- `thinking`: handles the model's reasoning text. A turn reaches it through
  hooks; the loop imports its reasoning-history function for fork views.

Every other module under `corvidae/`, none of which the contract names: `llm`,
`llm_plugin`, `lease`, `tool`, `tool_collection`, `tool_policy`,
`tools/` (shell, files, web, subagent, `task_pipeline`, backends), `context`,
`channel`, `clock`, `outbound`, `trace`, `admission`, `prompts`, `shutdown`,
`runtime`, `plugin_loader`, `main`, `commands/serve`, `logging`, `envref`,
`system_locale`, `tuning`, and the package `__init__` files.

## 3. Hooks

Hooks in `hooks.py` that the contract does not list:

- `before_compose`, `transform_held_admission`, `on_held_admitted`: serve
  `held`. The loop fires the first; `held` fires the other two.
- `should_start_work`: offers a task, a fork or a note for a verdict before it
  starts. The tools that start the work fire it.
- `transform_display_text`, `after_persist_assistant`: the loop fires both;
  `thinking` is the only implementer.
- `before_compaction`: `compaction` fires it before it drops rows.
- `register_llm_stages`, `on_llm_request`, `on_llm_response`: `llm_plugin`
  fires them.
- `resolve_llm_error`: the loop fires it for a failed turn's notice;
  `llm_plugin` is the only implementer.
- `on_metrics`: any plugin fires it; the loop fires it on a failed turn.
- `resolve_channel`, `resolve_register_prompt`: transports answer them.
  `channel` fires the first; the loop fires the second.
- `on_config_reload`: `config_watcher` fires it.
- `on_compaction`: `compaction` fires it with the summary that replaced a
  window's oldest rows. Persistence stores the summary from it, and the loop
  refreshes the channel's system prompt and tool set.
- `send`, `register_tools`, `persist_message`, `on_message_persisted`,
  `on_turn_ended_without_final`: the contract lists what replaces each. See
  the "Hooks" entries under Known gaps.

Hooks slated to leave `hooks.py`, since only one component can answer each:

- `resolve_conversation`: returns a channel's stored history. A caller asks
  persistence directly, as a declared dependency.
- `resolve_compaction`: shortens a window near its budget. Compaction runs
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
  keeps its exchange waiting and one of the `daemon.max_task_workers` workers,
  which every channel shares.
- Loop 4: rows a plugin appends in `before_agent_turn`, and held text, enter
  the window after it is cut to the limit. A system prompt over the limit, or
  a newest row that cannot be cut to fit, is sent as it is with a warning.
  A fork sends its whole window prefix plus an instruction, fitted to no limit.
- Loop 5: the record that carries the exception has the channel and no trace
  id; the trace id is on the item's `queue item timing` record. An exception
  outside the model call sends the channel no notice.
- Loop 7: a message coalesced into a later message's turn keeps its trace id
  through admission and `on_message_persisted`; the reply and every later hook
  carry the last message's id, and nothing closes the earlier ones.
- Loop 8, `reasoning_history: drop`: `thinking` removes the reasoning text
  from each reply in `after_persist_assistant`, after the reply has entered
  the window and been handed to the log. In `before_agent_turn` it removes it
  from every assistant message in the window, which changes messages, for
  instance, when the window was rebuilt from the log or the setting has just
  become `drop` (a config reload, or the agent's `set_settings`).
- Loop 8, `reasoning_history: exchange`: in `before_agent_turn`, `thinking`
  removes the reasoning text from the assistant messages before the last
  message with the `user` role. An inbound message that arrives mid-exchange
  is such a message, so a reply whose tool calls are still running loses its
  reasoning text too.
- Loop 8, reload: a window rebuilt from the log can differ from the window it
  replaces. The loop rebuilds one after a restart, and after an ACP
  `session/close` followed by `session/load` or `session/resume`. Messages
  dropped to fit since the newest summary come back at the head of the
  window, after that summary if there is one; a message cut in memory to fit
  is whole; a message whose log write failed is gone; and each assistant
  message has the reasoning text it was logged with.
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
  beyond what "The kernel" states, for example `find_spill_source` on the
  persistence plugin and `pending_items` on a queue.
- The loop, its hooks: `tool_collection` fires `register_tools` and `tool`
  fires `transform_tool_result`. Neither is a loop file.
- Persistence 5: a write whose statement cannot be interrupted is abandoned
  and may still commit; one whose rollback fails twice leaves its transaction
  open. Either way every later write is refused until restart
  (`WriteAbandoned`). The goals plugin's `_seed_cmd` and `_repair_cmd` write
  the database from a second process, with no deadline, and so does
  `corvidae redact` when the daemon is running.
- Hooks, `should_`: `should_execute_tool` and the final `should_send_response`
  wait no longer than the channel's check allowance, so a refusal that arrives
  later does not win. The other `should_send_response` firings lose every
  verdict when one implementation raises.
- Hooks, names: `hooks.py` declares `on_send` as `send`, `on_register_tools`
  as `register_tools` and `on_trace_started` as `on_message_persisted`.
- Hooks, `on_send`: `send` is not dispatched as an observe hook, so an
  implementation that raises raises to the caller.
- Hooks, `on_message_logged`: not declared. The loop and `held` fire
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
  limits, `task` tool dispatch and results. A change to one of them does not
  go to the owner.
- Hooks, load order: tool schemas reach the model, and `before_agent_turn`
  rows enter the window, in entry-point order. `silence` and `skills` both wrap
  `transform_system_prompt`, and wrappers apply in registration order, so the
  order of their text in the prompt follows entry-point order.
