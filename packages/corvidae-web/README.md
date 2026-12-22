# corvidae-web

The Web transport and the Webhook ingress for corvidae: a browser chat console
served over aiohttp, and the `POST /hook/<endpoint>` ingress that webhook
plugins subscribe to. Both are in the base install; the root package depends on this one. Config
keys are in [docs/configuration.md](../../docs/configuration.md#web--browser-chat-ui) and
[docs/configuration.md](../../docs/configuration.md#webhook--webhook-ingress),
the design in [docs/design.md](../../docs/design.md#web-packagescorvidae-web),
and what an attacker can do with the listeners in
[docs/threat-model.md](../../docs/threat-model.md).

## Requirements

These sit beside the transport requirements every transport meets
(`docs/prd.md` §3.2).

- **Web**: one chat page that plugins extend with read-only panels in its
  sidebar, not with pages of their own, served behind the same token, cookie,
  `Host` and `Origin` checks and CSP, which no panel can loosen or bypass; one
  WebSocket per tab, JSON frames both ways, served in the daemon's own event
  loop, with no new dependencies and no build step, and the vendored markdown
  renderer and HTML sanitizer have recorded versions and hashes. Binds
  loopback by default and warns at startup on anything else. The token comes
  from config, then the environment, then a generated one logged once as a
  login URL; a provided token shorter than 16 characters is rejected; there is
  no setting that turns auth off; comparisons are constant-time. Login sets a
  cookie that script cannot read and the browser does not send cross-site,
  whose value is a keyed one-way hash of the token, so the cookie does not
  reveal it, and sessions survive a restart with the same token and die when
  it changes. Every route needs the cookie; the WebSocket also needs an
  allowed `Origin`; every request needs an allowed `Host`. A strict content-
  security policy confines the page to its own origin, inline `data:` images,
  and WebSockets on allowed origins; responses forbid content sniffing,
  referrers and caching; the access log is off; a 500 never logs the URL.
  Model output reaches the DOM only as rendered markdown that has then been
  sanitized, with `style`, `class`, `id` and `data-*` forbidden. Scopes are
  operator-chosen slugs `[a-z0-9][a-z0-9_-]{0,63}`; the conversation list
  merges the conversation log and the live registry. Subscribe replays the
  newest rows (a bounded number) mapped to the same item kinds live delivery
  produces (summary rows as dividers, context and system rows skipped),
  favouring duplicates over losses. Every send is acknowledged to the sending
  socket with its sequence number, and the page keeps unacknowledged sends to
  restore when the socket closes, so a half-open socket loses nothing. Fan-out
  is through a bounded per-client queue; a client that falls behind is
  dropped. Each connection is owned by its handler; shutdown closes the
  sockets, ends the handlers, and finishes inside the runtime's shutdown
  budget, aborting transports a dead peer will never drain. A token change on
  reload closes every socket; host, port and origins changes log "restart to
  apply".

## Decisions

| Decision | Where |
|---|---|
| Web: loopback default, auth cannot be turned off, HMAC cookie, strict CSP, no CDNs; duplicates over losses in replay | #87 |
