# corvidae-signal

The Signal transport for corvidae. It is part of the base install. Its
reaction check judges emoji against the `emoji` table, which installs with
`--extra signal`. Setup is in [docs/signal-ops.md](../../docs/signal-ops.md),
config keys in
[docs/configuration.md](../../docs/configuration.md#signal--signal-transport),
and the design in [docs/design.md](../../docs/design.md#signal-packagescorvidae-signal).

## Requirements

These sit beside the transport requirements every transport meets
(`docs/prd.md` §3.2).

- Newline-delimited JSON-RPC to an already-running `signal-cli`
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
  Attachments are fetched by id only. Backlog that arrives after a delay is
  prefixed with its send time. Typing starts on the first outstanding
  message and keeps refreshing while it is outstanding; the read receipt is
  sent at processing start, not arrival. Notifications are never handled
  inline in the read loop.

## Decisions

| Decision | Where |
|---|---|
| Signal keys on ACI; E.164 resolved forward once per connect; no reverse resolution | PRD principle 10 |
