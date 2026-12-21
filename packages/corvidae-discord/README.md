# corvidae-discord

The Discord transport for corvidae. It installs with `--extra discord`, which
brings in discord-py with it. Setup is in
[docs/discord-ops.md](../../docs/discord-ops.md), config keys in
[docs/configuration.md](../../docs/configuration.md#discord--discord-transport),
and the design in [docs/design.md](../../docs/design.md#discord-packagescorvidae-discord).

## Requirements

These sit beside the transport requirements every transport meets
(`docs/prd.md` §3.2).

- Discord's gateway through an optional client library install, default
  intents, and the privileged Message Content intent only when a server
  channel answers unaddressed — the transport default or any per-channel
  override.
- Replies in DMs and when mentioned (not `@everyone`, `@here`, or roles);
  with mention-required turned off it replies to every allowlisted sender's
  server message, mentioned or not; drops bot authors, empty text, and
  unmentioned messages in a channel that requires a mention (PRD §3.2 item
  2); strips the mention token.
- Scopes: `discord:<channel_id>`, `discord:<thread_id>` (a thread has its own
  history), `discord:dm:<user_id>`.
- Every send suppresses all mentions.
- The splitter keeps code fences balanced across chunks.
- A bad token is logged once at ERROR and not retried.
- Gateway events are queued and consumed by one processor so arrival order
  holds.
- Discord has no local server, so the transport's behaviour is pinned against
  fakes (PRD §3.2 item 9).

## Decisions

| Decision | Where |
|---|---|
| No privileged intent unless a channel answers unaddressed (the transport default or any per-channel override); outbound mentions disabled; threads own their history | #80; #512 |
| `discord-py` is installed only by the `discord` extra, like `acp` | #117 (R10) |
