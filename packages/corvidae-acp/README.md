# corvidae-acp

The ACP transport for corvidae: `AcpPlugin` and the `corvidae acp` command. It
is part of every install; the SDK it imports (`agent-client-protocol`) comes
with `--extra acp`. Client setup is in [docs/acp-clients.md](../../docs/acp-clients.md),
config keys in [docs/configuration.md](../../docs/configuration.md#acp--acp-stdio-transport),
and the design in [docs/design.md](../../docs/design.md#acp-packagescorvidae-acp).

## Requirements

These sit beside the transport requirements every transport meets
(`docs/prd.md` §3.2).

- Agent Client Protocol v1 over stdio, as a dedicated ACP-agent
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

## Decisions

| Decision | Where |
|---|---|
| ACP: client-spawned subprocess, official SDK, v1 only, no auth, swappable tool backend | the Requirements above |
| ACP rejects a concurrent prompt; a failed final delivery still ends the turn | #92 initial values |
| ACP keeps rejecting a concurrent prompt unless a real client is shown to steer with a bare prompt; a failed final delivery is `end_turn` | #93, #99 |
