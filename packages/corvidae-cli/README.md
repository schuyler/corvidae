# corvidae-cli

The terminal transport for corvidae, and the `corvidae cli` command. It is part
of the base install: the `corvidae` package depends on it, so a bare `uv sync`
includes it. The design is in
[docs/design.md](../../docs/design.md#cli-packagescorvidae-cli).

## Requirements

These sit beside the transport requirements every transport meets
(`docs/prd.md` §3.2).

- `cli:local`; stdin line by line; EOF at a terminal ends the session; EOF on
  a non-TTY under the daemon command stops only the transport, so a
  service-managed config may keep a `cli:` channel. Banner and prompt print
  only at a terminal. Tool activity is shown as it happens.
