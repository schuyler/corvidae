# Kernel contract

This document is everything that binds the Corvidae kernel. The kernel is four
things: the agent loop, the per-channel queue, persistence, and the hook list.
Everything else is a plugin, whatever directory its file is in.

Each guarantee below is an outcome a test or a harness probe can check. How
the kernel achieves it is not part of the contract.

`docs/kernel-variances.md` describes the rest of `corvidae/` and lists the
hooks outside this document. It decides nothing: a file is kernel only when
this document names it.

## Who decides

The kernel files are `corvidae/agent.py`, `corvidae/queue.py`,
`corvidae/persistence.py`, `corvidae/session_writer.py`, `corvidae/hooks.py`
and `corvidae/turn.py`.

A change goes to the owner when it does either of these:

1. Edits this document.
2. Edits a kernel file, unless all it does is make a guarantee in "The loop",
   "The queue" or "Persistence" hold.

A guarantee the code does not meet is a bug.

## The loop

A turn is one model call for one channel. An exchange starts with an item that
arrives while the channel has no tool calls outstanding, and ends with a reply.

1. A turn makes one model call. The tool calls the model asks for run outside
   the turn.
2. A channel keeps taking messages while its tools run: a message that arrives
   mid-exchange gets its turn without waiting for them.
3. Every tool call the model makes gets exactly one result in the channel's
   window: its output, an error, a refusal or a timeout. A later model call
   sees it. A tool call that runs past its time limit is ended, and its result
   is the timeout.
4. An exchange dispatches tool calls on no more turns than the channel's turn
   limit. At the limit the calls are dropped and the exchange ends with a
   reply. Each exchange starts a fresh count.
5. No model call carries a window larger than the limit configured for it.
   Rows dropped from the window to fit stay in the conversation log.
6. A turn that fails leaves a log record that carries the exception, the
   channel and the trace id, and the channel is sent a notice of the failure
   unless a plugin refuses the notice. The
   channel's later turns and every other channel run normally.
7. Once the daemon has started, no `Exception` raised by a turn, a tool or a
   hook implementation stops the process.
8. Every item carries one trace id from arrival to reply, and every hook that
   takes a trace id receives that one. A message delivered without one is
   refused with an error. A notification that inherits none is given one when its turn
   starts.

## The queue

1. A channel runs one turn at a time, in arrival order. Turns on different
   channels may overlap.
2. For every message, the kernel announces exactly one of admission or
   rejection before `on_message` returns. One rejection rejects.
3. Nothing admitted is dropped while the process runs. A message that arrives
   before the loop has started waits for it and is then processed.
4. Messages waiting consecutively on a channel when a turn starts are answered
   by that one turn. Each is still persisted as its own row, in arrival order.
   Only messages coalesce: a notification or a tool result ends the run and
   keeps its place.
5. A plugin can put a notification on any channel's queue. It takes its turn in
   order, as a message does. Tool results come back the same way.

## Persistence

1. Every row that enters a channel's window (a message, a tool result, a reply,
   a row a plugin injected) is written to the conversation log when it enters,
   in window order, as one row with one row id. A write that fails is logged
   and the turn continues.
2. The kernel never changes or deletes a conversation log row.
3. After a restart a channel's window is rebuilt from the log: the newest
   summary and every row after it, in order. A tool call left with no result
   reads as not completed.
4. A row that cannot be decoded is skipped and logged with its id, and the rest
   of the channel's history loads. A summary that cannot be decoded falls back
   to the newest one that can, or to the full history.
5. Plugins keep their own tables in the same database. Every write to it, the
   kernel's or a plugin's, has a deadline. A write that overruns changes
   nothing and is logged with its owner, and no write keeps another waiting
   past its own deadline.

## The hooks

A hook's prefix states how its results resolve:

- `on_`, `before_`, `after_` observe. Every implementation runs. One that
  raises is logged with the hook and the plugin, and the others are unaffected.
  `on_init` and `on_start` are the exception: a failure there stops startup.
- `should_` vetoes. Every implementation runs and any one refusal wins.
- `resolve_` takes the first answer that is not None.
- `transform_` passes a value through a chain of wrappers.
- `send`, `register_tools` and `persist_message` have no prefix. Every
  implementation runs. `send` and `register_tools` return nothing the caller
  reads; `persist_message` returns the row id, from one implementation.

An implementation receives the caller's value for every parameter it declares.
A plugin declares the plugins it depends on; a missing required one stops
startup with its name, and nothing depends on load order. A hook that only one plugin fires
belongs to that plugin, carries its name, and is not part of this list.

| Hook | Semantics |
|---|---|
| `on_init` | Every plugin is registered; read config and find other plugins. |
| `on_start` | The daemon is starting; create runtime resources. |
| `on_stop` | The daemon is stopping; release them. |
| `register_tools` | Add tools to the list the loop offers the model. |
| `on_message` | A transport delivers an inbound message, with its trace id. |
| `should_process_message` | Admit or reject an inbound message. |
| `on_message_admitted` | The message was admitted; fires once. |
| `on_message_rejected` | The message was rejected; fires once. |
| `on_notify` | Put a notification or a tool result on a channel's queue. |
| `persist_message` | Store a row that entered a window. |
| `on_message_persisted` | Storing the row that starts a trace finished; fires once, with the row id, or None if it was not stored. |
| `transform_system_prompt` | Extend a channel's system prompt. |
| `before_agent_turn` | A model call is about to be made; a plugin may append context rows. |
| `should_execute_tool` | Allow or refuse one tool call; a refusal becomes the call's result. |
| `transform_tool_result` | Rewrite a tool's result before it enters the window. |
| `should_send_response` | Allow or refuse an outbound emission; a refused reply stays in the log, marked unsent. |
| `on_agent_response` | A turn produced a final reply, sent or not; fires before the send. |
| `send` | Deliver an outbound event to the transport that owns the channel. |
| `on_turn_ended_without_final` | A queue item finished and no reply or tool call came of it. |
