"""WhatsApp transport: corvidae's side of the Baileys sidecar (#1220).

The sidecar links to WhatsApp as a second client and speaks newline-delimited
JSON-RPC 2.0 over a unix socket; this plugin is the corvidae half. It connects
to an already-running sidecar, turns its ``message`` notifications into channel
messages, and sends replies with ``send_text``.

The seam was agreed on #1220: the plugin never touches WhatsApp itself, and the
sidecar never knows what a channel is.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import re
import time
from pathlib import Path

from corvidae.channel import Channel, ChannelConfig, ChannelRegistry
from corvidae.hooks import TransportPlugin, get_dependency, hookimpl
from corvidae.outbound import OutboundMessage
from corvidae.trace import mint_trace_id

from .sidecar import NOT_CONNECTED, NOT_LINKED, SidecarClient, SidecarError

logger = logging.getLogger("corvidae.whatsapp")

#: Seconds between reconnect attempts. The sidecar may be started after the
#: daemon, or restarted under it, so a refusal is never fatal.
RECONNECT_DELAY = 5.0

#: Distinct WhatsApp message ids remembered for de-duplication. A reconnect
#: replays unacked messages, so the same id can arrive twice; the window only
#: has to cover a replay, not the channel's history.
SEEN_LIMIT = 512

#: Seconds between WARNINGs while the sidecar stays unreachable. Logging every
#: attempt at WARNING trains the operator to skip WARNING lines; the first
#: failure warns at once and the rest drop to DEBUG until this elapses.
RECONNECT_WARN_INTERVAL = 300.0

#: "Session is fine, no bytes" -- not_found / no_media / too_large / unsafe_path.
MEDIA_UNAVAILABLE = -32003

#: Default directory the sidecar writes inbound media into. The plugin refuses
#: any path outside it, so a sidecar bug cannot turn into an arbitrary read.
DEFAULT_MEDIA_DIR = "state/whatsapp-media"

#: The sidecar caps inbound media at 25 MiB; the outbound tool uses the same
#: number so one limit governs both directions.
MAX_MEDIA_BYTES = 25 * 1024 * 1024

_NUMBER = re.compile(r"^\+?([0-9]+)")


def _bare_number(value: str) -> str:
    """Reduce a WhatsApp JID or phone number to its digits.

    ``15551234567@s.whatsapp.net``, ``+15551234567`` and ``15551234567`` are the
    same person, so the allowlist compares digits rather than whole JIDs.
    """
    match = _NUMBER.match(value.strip())
    return match.group(1) if match else value.strip().lower()


#: A WhatsApp group JID: digits, then the group suffix. Nothing else is a group.
_GROUP_JID = re.compile(r"^[0-9]+@g\.us$")


def _group_key(value: str) -> str:
    """Normalize a group JID so entry spelling cannot decide admission."""
    return value.strip().lower()


#: Default root the outbound tool may read files from.
DEFAULT_SEND_ROOT = "state/whatsapp-outbox"

#: Default directory the sidecar keeps its auth state in. It holds the LID to
#: phone-number mapping the transport resolves against (#1459).
DEFAULT_AUTH_DIR = "state/whatsapp-auth"


class WhatsAppPlugin(TransportPlugin):
    """The WhatsApp transport.

    Inert unless ``agent.yaml`` has a ``whatsapp:`` block, the same rule the
    other transports follow: absence means no connection and nothing logged
    above DEBUG, while a present block with a bad field raises at startup
    naming the key.
    """

    transport = "whatsapp"
    latency_class = "conversational"
    conversational = True

    def __init__(self) -> None:
        self._socket_path: str | None = None
        self._media_root: Path = Path(DEFAULT_MEDIA_DIR)
        self._send_root: Path = Path(DEFAULT_SEND_ROOT)
        #: Default-deny: a number not named here never reaches the agent.
        self._allow: frozenset[str] = frozenset()
        #: Group JIDs whose discussions reach the agent regardless of sender.
        self._allow_groups: frozenset[str] = frozenset()
        self._client: SidecarClient | None = None
        self._connect_task: asyncio.Task | None = None
        self._session_state: str = "unknown"
        self._registry: ChannelRegistry | None = None
        #: Message ids already handed to the agent, oldest first.
        self._seen: collections.OrderedDict[str, None] = collections.OrderedDict()
        #: LID digits -> resolved phone digits, successes only (#1459).
        self._lid_cache: dict[str, str] = {}
        #: Consecutive failed connect attempts, and when the last one warned.
        self._connect_failures: int = 0
        self._last_connect_warn: float = 0.0

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        """Read the whatsapp: block; raise on a present-but-malformed one."""
        await super().on_init(pm, config)
        block = config.get("whatsapp")
        if block is None:
            return
        if not isinstance(block, dict):
            raise ValueError("whatsapp: config block must be a mapping")
        socket_path = block.get("socket")
        if not socket_path or not isinstance(socket_path, str):
            raise ValueError(
                "whatsapp: config field 'socket' must be a non-empty path, "
                f"got {socket_path!r}"
            )
        media_dir = block.get("media_dir", DEFAULT_MEDIA_DIR)
        if not isinstance(media_dir, str) or not media_dir:
            raise ValueError(
                "whatsapp: config field 'media_dir' must be a non-empty path, "
                f"got {media_dir!r}"
            )
        self._socket_path = socket_path
        send_root = block.get("send_media_root", DEFAULT_SEND_ROOT)
        if not isinstance(send_root, str) or not send_root:
            raise ValueError(
                "whatsapp: config field 'send_media_root' must be a non-empty path, "
                f"got {send_root!r}"
            )
        allow = block.get("allow", [])
        if isinstance(allow, str):
            allow = [allow]
        if not isinstance(allow, list) or any(not isinstance(a, str) or not a for a in allow):
            raise ValueError(
                "whatsapp: config field 'allow' must be a list of numbers or JIDs, "
                f"got {allow!r}"
            )
        self._allow = frozenset(_bare_number(a) for a in allow)
        allow_groups = block.get("allow_groups", [])
        if isinstance(allow_groups, str):
            allow_groups = [allow_groups]
        if not isinstance(allow_groups, list) or any(not isinstance(a, str) or not a.strip() for a in allow_groups):
            raise ValueError(
                "whatsapp: config field 'allow_groups' must be a list of group JIDs, "
                f"got {allow_groups!r}"
            )
        for entry in allow_groups:
            if "," in entry:
                raise ValueError(
                    "whatsapp: config field 'allow_groups' entry contains a comma; "
                    "each entry must be one JID -- use a YAML list, not a comma "
                    f"string, got {entry!r}"
                )
            if not _GROUP_JID.match(_group_key(entry)):
                # A wrong suffix used to warn and then admit a chat with exactly
                # that id, bypassing the sender door for it: a config typo
                # became a bypass (#1463). Fail closed, as the LID path does.
                raise ValueError(
                    "whatsapp: config field 'allow_groups' entry is not a group JID "
                    f"(digits@g.us), got {entry!r}"
                )
        self._allow_groups = frozenset(_group_key(a) for a in allow_groups)
        if not self._allow:
            if self._allow_groups:
                logger.warning(
                    "whatsapp: whatsapp.allow is empty; no sender will be admitted by"
                    " digits -- only chats named in whatsapp.allow_groups will reach"
                    " the agent",
                )
            else:
                logger.warning(
                    "whatsapp: whatsapp.allow is empty, so every message will be refused;"
                    " name the numbers that may talk to this account",
                )
        auth_dir = block.get("auth_dir", DEFAULT_AUTH_DIR)
        if not isinstance(auth_dir, str) or not auth_dir:
            raise ValueError(
                "whatsapp: config field 'auth_dir' must be a non-empty path, "
                f"got {auth_dir!r}"
            )
        self._media_root = Path(media_dir)
        self._send_root = Path(send_root)
        self._auth_dir = Path(auth_dir)

    @hookimpl
    async def on_start(self, config: dict) -> None:
        """Resolve the registry always; connect only when configured."""
        self._registry = get_dependency(self.pm, "registry", ChannelRegistry)
        if self._socket_path is None:
            return
        self._connect_task = asyncio.create_task(self._connection_loop())

    @hookimpl
    async def on_stop(self) -> None:
        """Stop the connection loop and close the socket."""
        task, self._connect_task = self._connect_task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    async def _connection_loop(self) -> None:
        """Connect, serve until the socket drops, then retry — never give up.

        The sidecar is a separate process the operator starts, so its absence
        is normal. The first failed attempt warns, naming the socket, the
        attempt number and the start command; later ones log at DEBUG with the
        count, and a fresh WARNING comes every RECONNECT_WARN_INTERVAL so a long
        outage stays visible without burying the log.
        """
        assert self._socket_path is not None
        while True:
            client = SidecarClient(self._socket_path, on_notification=self._on_notification)
            try:
                await client.connect()
            except (FileNotFoundError, ConnectionError, OSError) as exc:
                self._connect_failures += 1
                now = time.monotonic()
                # First failure, and one every RECONNECT_WARN_INTERVAL after it,
                # at WARNING; everything between at DEBUG with the count, so a
                # sidecar that stays down does not bury the log.
                if self._last_connect_warn == 0.0 or now - self._last_connect_warn >= RECONNECT_WARN_INTERVAL:
                    self._last_connect_warn = now
                    logger.warning(
                        "whatsapp: cannot reach the sidecar socket %s (%s); retrying every %.0fs"
                        " (attempt %d). Start it with: node packages/corvidae-whatsapp/sidecar/index.js",
                        self._socket_path, type(exc).__name__, RECONNECT_DELAY,
                        self._connect_failures,
                    )
                else:
                    logger.debug(
                        "whatsapp: sidecar still unreachable at %s (attempt %d, %s)",
                        self._socket_path, self._connect_failures, type(exc).__name__,
                    )
                await asyncio.sleep(RECONNECT_DELAY)
                continue
            self._connect_failures = 0
            self._last_connect_warn = 0.0
            self._client = client
            logger.info("whatsapp: connected to the sidecar at %s", self._socket_path)
            try:
                await self._report_status()
                await client.wait_until_closed()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "whatsapp: the sidecar connection dropped; reconnecting in %.0fs",
                    RECONNECT_DELAY, exc_info=True,
                )
            finally:
                self._client = None
                await client.close()
            await asyncio.sleep(RECONNECT_DELAY)

    async def _report_status(self) -> None:
        """Ask the sidecar where the link stands and say so in the log."""
        if self._client is None:
            return
        try:
            status = await self._client.call("status")
        except SidecarError as exc:
            self._log_sidecar_error("status", exc)
            return
        state = (status or {}).get("state", "unknown")
        self._session_state = state
        if state == "loggedOut":
            # The session notification's re-pair WARNING fires only on a
            # transition, so a link already logged out when the plugin connects
            # would never warn at all — the connect-time state suppressed it
            # (corvidae#1247 criterion 4, round-3 review of corvidae#1233).
            logger.warning(
                "whatsapp: the link is logged out and the sidecar has stopped "
                "retrying; re-pair it — until then nothing is sent or received"
            )
        else:
            logger.info("whatsapp: sidecar link state is %s", state)

    def _log_sidecar_error(self, what: str, exc: SidecarError) -> None:
        """One operator-facing line per sidecar error, naming the fix."""
        if exc.code == NOT_LINKED:
            logger.warning(
                "whatsapp: %s failed because the link is logged out; %s",
                what, exc.fix,
            )
        elif exc.code == NOT_CONNECTED:
            logger.info("whatsapp: %s skipped, the link is not ready: %s", what, exc.fix)
        else:
            logger.warning("whatsapp: %s failed: %s; %s", what, exc, exc.fix)

    async def _on_notification(self, method: str, params: dict) -> None:
        """Handle one unprompted message from the sidecar."""
        if method == "message":
            await self._on_incoming(params)
        elif method == "session":
            # The seam on #1220 carries {linked, reason}, not a state string:
            # `reason` is `open` or `loggedOut`. Reading a `state` key here
            # silently turned every notification into "unknown", so a
            # logged-out link never produced the WARNING R5 asks for.
            # Since #1256 the frame also carries `marker` (`written`, `removed`
            # or `failed`, with `marker_error`): the sidecar's session record,
            # not the link. A failure there means this process works and the
            # next start will believe the wrong thing, so it is never a debug
            # line.
            marker = params.get("marker")
            if marker == "failed":
                logger.warning(
                    "whatsapp: the session marker was not %s (%s); the link "
                    "itself is unaffected, but the next start will read the "
                    "wrong session state",
                    "written" if params.get("linked") else "removed",
                    params.get("marker_error") or "no detail reported",
                )
            linked = bool(params.get("linked", False))
            reason = params.get("reason") or ("open" if linked else "unknown")
            if reason != self._session_state:
                if not linked and reason == "loggedOut":
                    # The connect-time twin of this warning lives in
                    # _report_status; the two sentences differ only in tense
                    # ("was" vs "is") — keep them in sync.
                    logger.warning(
                        "whatsapp: the link was logged out and the sidecar has "
                        "stopped retrying; re-pair it — until then nothing is "
                        "sent or received"
                    )
                else:
                    logger.info("whatsapp: link state changed to %s", reason)
            self._session_state = reason
        else:
            logger.debug("whatsapp: ignoring notification %s", method)

    def _resolve_lid(self, jid: str) -> str | None:
        """The phone-number digits behind an ``@lid`` sender, or None.

        WhatsApp hands out LIDs (linked IDs) as sender privacy identifiers, and
        the allowlist holds phone numbers, so a LID sender was refused however
        well its number was configured (#1459). The sidecar writes the mapping
        at pairing time, ``lid-mapping-<lid>_reverse.json``, holding the phone
        JID; this reads it. An unreadable or missing file resolves to None and
        the caller keeps refusing -- an unresolvable LID must never be admitted.
        """
        digits = _bare_number(jid)
        cached = self._lid_cache.get(digits)
        if cached is not None:
            return cached
        path = self._auth_dir / f"lid-mapping-{digits}_reverse.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        resolved: str | None = None
        if isinstance(data, str) and data.strip():
            resolved = _bare_number(data)
        elif isinstance(data, dict):
            for key in ("jid", "phone_jid", "pn"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    resolved = _bare_number(value)
                    break
        if resolved:
            # Cache successes only: a mapping written after pairing was first
            # attempted must be picked up on the next message.
            self._lid_cache[digits] = resolved
        return resolved

    async def _on_incoming(self, message: dict) -> None:
        """Turn one inbound WhatsApp message into a channel message."""
        if message.get("from_me"):
            return
        # Default-deny, and before anything else: a stranger's message must
        # neither create a channel nor trigger a media download. Two doors: a
        # sender named in whatsapp.allow, or a chat named in whatsapp.allow_groups
        # (a tracked group discussion -- every member's message reaches the agent).
        # A sender arriving as @lid is resolved to its phone number against the
        # sidecar's mapping before the digits door is judged (#1459).
        sender_jid = message.get("sender_jid") or ""
        chat_jid = message.get("chat_jid") or ""
        admitted_chat = bool(chat_jid) and _group_key(chat_jid) in self._allow_groups
        # main's combined-JID semantics (#1461): the resolution trigger and the
        # digits both read sender_jid falling back to chat_jid, so a merge must
        # not narrow the trigger to the sender alone.
        origin_jid = sender_jid or chat_jid
        sender_digits = _bare_number(origin_jid)
        if (not admitted_chat and sender_digits not in self._allow
                and origin_jid.endswith("@lid")):
            resolved = self._resolve_lid(origin_jid)
            if resolved is not None and resolved in self._allow:
                logger.info(
                    "whatsapp: resolved LID sender %s to allowlisted number %s",
                    origin_jid, resolved,
                )
                sender_digits = resolved
        if not admitted_chat and sender_digits not in self._allow:
            logger.warning(
                "whatsapp: refused a message from %s in %s; the sender is not in"
                " whatsapp.allow and the chat is not in whatsapp.allow_groups",
                sender_jid or "(unknown sender)", chat_jid or "(unknown chat)",
            )
            return
        # A reconnect replays unacked messages, so the same wamid can arrive
        # twice; the second copy must not start a second turn.
        wamid = message.get("id")
        if wamid and wamid in self._seen:
            logger.info("whatsapp: duplicate message %s in %s; ignored", wamid,
                        message.get("chat_jid"))
            return
        text = message.get("text") or ""
        if not chat_jid:
            logger.warning("whatsapp: message without a chat_jid; dropping")
            return
        # Media is fetched on demand and named in the text, the way the Signal
        # transport does it: the agent gets a path it can open with its own tools.
        note = await self._describe_media(message, chat_jid)
        if note:
            text = f"{note}\n{text}" if text.strip() else note
        if not text.strip():
            logger.info(
                "whatsapp: message in %s carries neither text nor media;"
                " nothing was sent to the agent", chat_jid,
            )
            return
        if self._registry is None:
            logger.warning("whatsapp: message arrived before the registry resolved; dropping")
            return
        channel = self._registry.get_or_create("whatsapp", chat_jid, config=ChannelConfig())
        sender = message.get("sender_jid") or chat_jid
        await self.pm.ahook.on_message(
            channel=channel, sender=sender, text=text, trace_id=mint_trace_id(),
        )
        # Remember the id only once the message has been handed over: a message
        # dropped above (no text, no registry) keeps its id, so a replay of it
        # is still delivered. Delivery is at-most-once: corvidae's hook guard
        # (hooks.py#guarded) swallows a raising implementation, so this line runs
        # even when the hand-over failed and a replay is then suppressed. That is
        # the deliberate direction -- a duplicate turn is worse than a lost one,
        # and an implementation that raised has usually seen the message.
        if wamid:
            self._seen[wamid] = None
            while len(self._seen) > SEEN_LIMIT:
                self._seen.popitem(last=False)

    async def _describe_media(self, message: dict, chat_jid: str) -> str:
        """Fetch this message's media and render it as a text prefix.

        One line per outcome, always naming the kind, so the agent can tell a
        missing file from a refused one. The sidecar's ``path`` is untrusted
        input one hop later: anything outside the media root is refused here,
        before it can reach a tool that opens files.
        """
        items = message.get("media") or []
        if not items or self._client is None:
            return ""
        wamid = message.get("id")
        kind = items[0].get("kind") or "file"
        if not wamid:
            # The seam needs the id to name the file. A notification without one
            # is the sidecar's bug, not ours; name it rather than sending null.
            logger.warning("whatsapp: media notification without an id; cannot fetch it")
            return f"[{kind}: unavailable (no id)]"
        extra = f" (+{len(items) - 1} more)" if len(items) > 1 else ""
        try:
            reply = await self._client.call(
                "get_media", {"chat_jid": chat_jid, "id": wamid},
            )
        except SidecarError as exc:
            if exc.code == MEDIA_UNAVAILABLE:
                logger.info(
                    "whatsapp: media in %s unavailable (%s); %s",
                    chat_jid, exc.state, exc.fix,
                )
                return f"[{kind}{extra}: unavailable ({exc.state})]"
            self._log_sidecar_error(f"get_media on {chat_jid}", exc)
            return f"[{kind}{extra}: fetch failed]"
        path = (reply or {}).get("path")
        if not path:
            logger.warning(
                "whatsapp: get_media for %s answered without a path; treating it as a miss",
                wamid,
            )
            return f"[{kind}{extra}: fetch failed]"
        if not self._within_media_root(path):
            logger.warning(
                "whatsapp: sidecar returned a media path outside %s; refusing it",
                self._media_root,
            )
            return f"[{kind}{extra}: refused, path outside the media root]"
        return f"[{kind}{extra}: {path}]"

    def _within_media_root(self, path: str) -> bool:
        """True only for a path that resolves inside the configured media root."""
        try:
            return Path(path).resolve().is_relative_to(self._media_root.resolve())
        except OSError:
            return False

    # Outbound files ---------------------------------------------------------

    @hookimpl
    async def on_register_tools(self, tool_registry: list) -> None:
        """Offer the agent one way to send a file, when this transport is configured.

        An inert plugin has no sidecar to send through, so it registers nothing.
        """
        if self._socket_path is not None:
            tool_registry.append(self.send_whatsapp_media)

    async def send_whatsapp_media(
        self, channel_id: str, path: str, caption: str = "",
    ) -> str:
        """Send a file to a WhatsApp chat, with an optional caption.

        Args:
            channel_id: The target chat in "whatsapp:<jid>" form.
            path: The file to send, relative to whatsapp.send_media_root (or an
                absolute path inside it). Paths outside that root are refused.
            caption: Optional text to send with the file. Pass "" for none.

        Returns:
            A confirmation naming the file and chat, or an error saying what was
            wrong and what to do next.
        """
        if not isinstance(channel_id, str) or not channel_id:
            return "Could not send: channel_id must be a non-empty string."
        if not isinstance(path, str) or not path.strip():
            return "Could not send: path must be a non-empty string."
        if caption is None:
            caption = ""
        if not isinstance(caption, str):
            return "Could not send: caption must be a string."
        if self._registry is None:
            return (
                f"Could not send: the channel registry is not available for "
                f"{channel_id!r}; retry once corvidae has finished starting."
            )
        if channel_id.partition(":")[0] != self.transport:
            return (
                f"Could not send: {channel_id!r} is not a WhatsApp channel; "
                f"the target must be 'whatsapp:<jid>'."
            )
        channel = self._registry.get(channel_id)
        if channel is None:
            return (
                f"Could not send: {channel_id!r} is not a known WhatsApp chat; "
                f"only a chat that has messaged this account is known."
            )
        if self._client is None:
            return (
                "Could not send: the sidecar is not connected; start it and "
                "retry once WhatsApp shows as linked."
            )

        root = self._send_root.resolve()
        try:
            target = Path(path)
            candidate = (root / target) if not target.is_absolute() else target
            target = candidate.resolve()
            if not target.is_relative_to(root):
                return (
                    f"Could not send: {path!r} is outside the allowed root {root}; "
                    f"put the file there or set whatsapp.send_media_root."
                )
            if not target.is_file():
                return (
                    f"Could not send: {target} is not a file; check it exists "
                    f"under {root}."
                )
            size = target.stat().st_size
        except (OSError, ValueError) as exc:
            return (
                f"Could not send: cannot read {path!r} ({type(exc).__name__}); "
                f"check the path and its permissions."
            )
        if size > MAX_MEDIA_BYTES:
            return (
                f"Could not send: {target.name} is {size} bytes, over the "
                f"{MAX_MEDIA_BYTES} byte limit the sidecar accepts."
            )
        try:
            await self._client.call("send_media", {
                "chat_jid": channel.scope, "path": str(target), "caption": caption,
            })
        except SidecarError as exc:
            if exc.code == MEDIA_UNAVAILABLE:
                return f"Could not send: {target.name} was not accepted ({exc.state})."
            self._log_sidecar_error(f"send_media on {channel_id}", exc)
            return f"Could not send: {target.name} to {channel_id} failed; see the log."
        return f"Sent {target.name} to {channel_id}."

    # Outbound ---------------------------------------------------------------

    async def send_message(self, channel: Channel, event: OutboundMessage) -> None:
        """Send a final reply through the sidecar, logging why when it cannot."""
        if self._client is None:
            logger.warning(
                "whatsapp: cannot reply on %s: the sidecar is not connected;"
                " start it and the link will resume", channel.id,
            )
            return
        try:
            await self._client.call(
                "send_text",
                {"chat_jid": channel.scope, "text": event.text, "reply_to": None},
            )
        except SidecarError as exc:
            self._log_sidecar_error(f"send on {channel.id}", exc)
