"""Kernel provenance: what the kernel observed about a queue item, rendered
into the prompt as a code-built header, and external payloads fenced.

The kernel sets an ``ItemMetadata`` on every item it builds, stores it with
the row under ``PROVENANCE_KEY``, and ``frame`` renders it at prompt-build
time. Nothing a plugin supplies can change the header wording or the fence;
plugins declare which annotation keys the model may see
(``CorvidaePlugin.model_visible_annotations``) and answer ``on_agent_notify_received``
with the cut's numbers, the spill file's path, the page size and the source's
name, which ``frame`` cleans as it renders them.

Logging:
    - WARNING: a stored provenance record that does not decode (row id, channel)
    - WARNING: the fence key file is unreadable or too short; a process-only key is used
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import logging
import os
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

PROVENANCE_KEY = "corvidae_provenance"
#: Longest sender or channel name rendered, in characters; ids are never cut.
NAME_MAX = 64
KEY_FILE = "provenance.key"
_NOT_HUMAN = "not from this channel's human"


@dataclass(frozen=True)
class ItemMetadata:
    """What the loop observed about a queue item, and the values a plugin
    answered ``on_agent_notify_received`` with (the fields of ``NotifyAnswer``
    other than ``text``). Which fields apply follows the
    row's role: user / system (notification) / tool."""

    # role user: the transport's sender id and the names it supplied at admission
    sender: str | None = None
    sender_name: str | None = None
    channel_name: str | None = None
    addressed: bool | None = None
    # role system (notification): the attribution context of the code that called on_notify
    origin_channel: str | None = None
    origin_trace: str | None = None
    # role tool: the dispatched call's name, and the registered channel other
    # than this one that its arguments named
    tool: str | None = None
    target: str | None = None
    # role tool: True when the tool declared its output untrusted at dispatch
    # (True or absent)
    untrusted: bool | None = None
    # role system (notification) and role tool: how the text was cut (a plugin's answer),
    # and where the full text went (spill_failed is True or absent)
    cut_shown: int | None = None
    cut_total: int | None = None
    spill_path: str | None = None
    spill_chars: int | None = None
    spill_failed: bool | None = None
    # Where spilled content came from (#576). ``cut_source`` is on the row of
    # the item that was cut: who produced it. ``spill_source`` is on a result
    # that read a spill file back: the cut row's ``cut_source``, stamped when
    # the result was stored so a reload renders the same bytes after the file
    # and the row are swept. Only ``spill_source`` is rendered.
    cut_source: str | None = None
    spill_source: str | None = None
    # The cut row or result too: the read_file page size that fits the channel's
    # budget, so the model pages through the file instead of asking for it whole
    # (#579). Recorded, not recomputed: the budget can change between the cut and
    # the render, and a reload has to render the same bytes.
    page_chars: int | None = None


_FIELDS = frozenset(f.name for f in dataclasses.fields(ItemMetadata))
_BOOL_FIELDS = frozenset({"addressed", "spill_failed", "untrusted"})
_INT_FIELDS = frozenset({"cut_shown", "cut_total", "spill_chars", "page_chars"})


def _well_typed(name: str, value: object) -> bool:
    """Whether ``value`` has the type ItemMetadata field ``name`` stores."""
    if name in _BOOL_FIELDS:
        return isinstance(value, bool)
    if name in _INT_FIELDS:
        # type() is int, not isinstance: True is not a length.
        return type(value) is int
    return isinstance(value, str)


def encode(metadata: ItemMetadata, annotations: Mapping[str, str]) -> dict:
    """The row's stored record: set fields only, annotations when there are any."""
    record = {k: v for k, v in dataclasses.asdict(metadata).items() if v is not None}
    if annotations:
        record["annotations"] = dict(annotations)
    return record


def decode(value: object) -> tuple[ItemMetadata, dict[str, str]] | None:
    """The record ``encode`` wrote, or None when ``value`` is not one."""
    if not isinstance(value, dict):
        return None
    annotations = value.get("annotations", {})
    fields = {k: v for k, v in value.items() if k != "annotations"}
    if (
        not isinstance(annotations, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in annotations.items())
        or not fields.keys() <= _FIELDS
        or not all(_well_typed(k, v) for k, v in fields.items())
    ):
        return None
    return ItemMetadata(**fields), annotations


def load_fence_key(base_dir: Path) -> bytes:
    """The stable fence key in ``base_dir``, created (mode 0600) when absent.

    shortcut: an unreadable key file degrades to a process-only key, so nonces
    change every restart; upgrade if that path is ever routine.
    """
    path = Path(base_dir) / KEY_FILE
    try:
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(os.urandom(32))
        key = path.read_bytes()
        if len(key) >= 32:
            return key
        problem = f"holds {len(key)} bytes, fewer than 32"
    except OSError as exc:
        problem = f"cannot be read or created ({type(exc).__name__})"
    logger.warning(
        "fence key file %s %s; using a key that lasts until restart, so payload "
        "fences change on the next start — fix the file's permissions or delete it",
        path, problem,
    )
    return os.urandom(32)


def clean_value(s: str, max_len: int | None = None) -> str:
    """``s`` as one short header-safe line: no control, format or bracket characters."""
    s = unicodedata.normalize("NFKC", s).replace(";", " ")
    # Characters are dropped before whitespace collapses, so none leave doubled spaces.
    s = "".join(
        c for c in s
        if c not in "<>[]" and unicodedata.category(c) not in ("Cc", "Cf")
    )
    s = " ".join(s.split())
    s = s[:max_len].strip() if max_len is not None else s.strip()
    return s or "?"


def clean_payload(s: str) -> str:
    """``s`` without control or format characters, newline and tab excepted."""
    return "".join(
        c for c in s
        if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf")
    )


def _nonce(msg: dict, content: str, fence_key: bytes | None) -> str:
    """The fence nonce: HMAC of the stored row id, or of the text for an unsaved row."""
    row_id = msg.get("_db_id")
    subject = f"message_log:{row_id}" if isinstance(row_id, int) else f"text:{content}"
    # surrogatepass: an unsaved row's text may hold a lone surrogate (JSON "\ud83d").
    return hmac.new(fence_key, subject.encode(errors="surrogatepass"), hashlib.sha256).hexdigest()[:16]


def sent_form(msg: dict, fence_key: bytes | None) -> dict | None:
    """``msg`` as it goes to the model when that is not its stored form (#577).

    The token estimate counts a row's stored fields, and PRD §3.3.1 said the
    provenance record stands in for the header and fence it renders into. It
    does not: the record is about 20 tokens and a fenced tool result's framing
    about 60, so a window full of small untrusted results was under-counted.
    This returns the rendered row — header line, fence and content — for the
    rows whose rendering differs from what is stored, so the estimate can count
    what is actually sent.

    Returns None when the row's rendering is its stored form (no record, a
    record that does not decode, or a record that only says where the row came
    from), and for a person row, whose header is a separate message the caller
    estimates as it always has.

    ``fence_key`` only sets the nonce's bytes; the count does not depend on its
    value beyond the few tokens any 16 hex characters cost, so a None key (an
    estimate taken before the runtime has one) still gives a faithful count.
    """
    if not isinstance(msg, dict) or PROVENANCE_KEY not in msg:
        return None
    if decode(msg[PROVENANCE_KEY]) is None:
        return None
    rendered = {k: v for k, v in msg.items() if not k.startswith("_")}
    header, framed = frame(msg, rendered, "", fence_key or b"")
    if header is not None:
        return None
    if framed.get("content") == rendered.get("content"):
        return None
    return framed


def _person_header(meta: ItemMetadata, channel_id: str) -> str | None:
    """The #513 wording behind a ``metadata:`` label, or None with no names
    and no addressing."""
    if not meta.sender_name and not meta.channel_name and meta.addressed is None:
        return None
    sender_id = clean_value(meta.sender or "")
    sender = (
        f"sender: {clean_value(meta.sender_name, NAME_MAX)} (id {sender_id})"
        if meta.sender_name else f"sender: id {sender_id}"
    )
    scope = channel_id.split(":", 1)[-1]
    if scope.startswith("dm:"):
        where = f"channel: direct message (id {clean_value(scope)})"
    elif meta.channel_name:
        where = f"channel: {clean_value(meta.channel_name, NAME_MAX)} (id {clean_value(channel_id)})"
    else:
        where = f"channel: id {clean_value(channel_id)}"
    # Fixed words: no transport text reaches the clause.
    addressed = "" if meta.addressed is None else f"; addressed: {'yes' if meta.addressed else 'no'}"
    return f"[metadata: {sender}; {where}{addressed}]"


def cut_text(
    shown: int, total: int, path: str | None, spilled: int | None, failed: bool,
    page: int | None = None,
) -> str:
    """The words saying a text was cut and where the rest is, without brackets.

    Shared by the kernel's ``metadata:`` line and the plain-text marker a
    subagent loop puts on a cut tool result, so both say the same thing.
    ``page`` names the ``read_file`` size that fits this channel's budget, when
    the caller worked one out: the rest of a spill is usually read back in
    pages, and asking for it whole cuts and spills it again (#579). The words
    name ``length``, which the registered tool takes — ``max_chars`` is an
    implementation keyword of ``corvidae.tools.files.read_file`` that a model
    calling the tool cannot pass (#579).
    """
    text = f"cut to the first {shown} of {total} characters"
    if path:
        shown_path = clean_value(path)
        if spilled == total:
            text += f"; the full text is in {shown_path}"
        else:
            text += f"; the first {spilled} characters are in {shown_path}"
        if page:
            text += f"; read it back with read_file length={page}"
    elif failed:
        text += "; the full text was not saved"
    return text


def _cut_line(meta: ItemMetadata) -> str:
    """The ``metadata:`` line saying an item was cut and where the rest is."""
    # Callers check cut_total; a record missing cut_shown says the whole length.
    total = meta.cut_total or 0
    shown = meta.cut_shown if meta.cut_shown is not None else total
    words = cut_text(
        shown, total, meta.spill_path, meta.spill_chars,
        bool(meta.spill_failed), meta.page_chars,
    )
    return f"[metadata: {words}]"


def frame(
    msg: dict, rendered: dict, channel_id: str, fence_key: bytes | None
) -> tuple[dict | None, dict]:
    """Render the stored row ``msg``'s provenance.

    ``rendered`` is the caller's rendering of ``msg``. Returns a header message
    to place before the row (person rows only) and the row as it goes to the
    model, with the stored provenance key removed.
    """
    rendered = {k: v for k, v in rendered.items() if k != PROVENANCE_KEY}
    if PROVENANCE_KEY not in msg:
        return None, rendered
    decoded = decode(msg[PROVENANCE_KEY])
    if decoded is None:
        row_id = msg.get("_db_id")
        logger.warning(
            "channel %s: the provenance record on %s does not decode; rendering "
            "the row without it (inspect the row)",
            channel_id,
            f"message_log id {row_id}" if isinstance(row_id, int) else "an unsaved row",
            extra={"channel": channel_id},
        )
        return None, rendered
    meta, annotations = decoded
    role = msg.get("role")
    if role == "user":
        header = _person_header(meta, channel_id)
        lines = [header] if header else []
    elif role == "system":
        if meta.origin_channel:
            trace = f" (trace {clean_value(meta.origin_trace)})" if meta.origin_trace else ""
            what = f"notification from your own activity on {clean_value(meta.origin_channel)}{trace}"
        else:
            what = "notification"
        lines = [f"[metadata: {what}; {_NOT_HUMAN}]"]
        if meta.cut_total is not None:
            lines.append(_cut_line(meta))
    elif role == "tool" and meta.untrusted:
        # A declared-untrusted result names the call (read from the stored
        # row, so a reload renders the same bytes) and labels its content.
        call_id = msg.get("tool_call_id")
        on = f" on {clean_value(meta.target)}" if meta.target else ""
        lines = [
            f"[metadata: result of your own {clean_value(meta.tool or '')} call "
            f"{clean_value(call_id if isinstance(call_id, str) else '')}{on}; "
            f"untrusted outside content, {_NOT_HUMAN}]"
        ]
        # A read of a spill file names where the content came from. The source
        # can be sender-chosen (a webhook origin), so it is cleaned like the
        # path in the cut line.
        if meta.spill_source:
            lines.append(f"[metadata: content spilled from {clean_value(meta.spill_source, NAME_MAX)}]")
        if meta.cut_total is not None:
            lines.append(_cut_line(meta))
    elif role == "tool" and meta.target:
        lines = [
            f"[metadata: result of your own {clean_value(meta.tool or '')} action on "
            f"{clean_value(meta.target)}; {_NOT_HUMAN}]"
        ]
        if meta.cut_total is not None:
            lines.append(_cut_line(meta))
    elif role == "tool" and meta.cut_total is not None:
        # A trusted result that was cut (#575): the cut line heads the
        # content, which is not outside text and so is not fenced.
        return None, {
            **rendered,
            "content": f"{_cut_line(meta)}\n{rendered.get('content') or ''}",
        }
    else:
        return None, rendered
    if lines and annotations:
        shown = ", ".join(
            f"{clean_value(k)}={clean_value(v)}" for k, v in sorted(annotations.items())
        )
        lines.append(f"[annotations: {shown}]")
    if role == "user":
        return ({"role": "system", "content": "\n".join(lines)} if lines else None), rendered
    # Notifications and cross-channel results carry a code-built header and a
    # fenced payload in one message, so a call and its result stay adjacent.
    content = clean_payload(str(rendered.get("content") or ""))
    nonce = _nonce(msg, content, fence_key)
    lines += [f"[payload {nonce} begins]", content, f"[payload {nonce} ends]"]
    return None, {**rendered, "content": "\n".join(lines)}
