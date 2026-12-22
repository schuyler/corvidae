# corvidae-irc

The IRC transport for corvidae. The root `corvidae` package depends on it, so a
plain `uv sync` installs it, with pydle. Config keys are in
[docs/configuration.md](../../docs/configuration.md#irc--irc-transport) and
the design in [docs/design.md](../../docs/design.md#irc-packagescorvidae-irc).

## Requirements

These sit beside the transport requirements every transport meets
(`docs/prd.md` §3.2).

- Channel and private messages, in chunks that fit an IRC line. Private
  messages are off by default or gated by an operator allowlist
  (services-authenticated accounts where the network offers them), because
  a nick is unauthenticated and whoever holds it later inherits the
  channel's history and, since retrieval and reading span every channel
  (PRD principle 14), whatever the agent knows.
