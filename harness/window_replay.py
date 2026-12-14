"""harness/window_replay.py — window reconstruction and fork-request replay
(corvidae#322).

Given a snapshot DB, a channel and a message id, this reconstructs the
daemon's window as of that id, renders the fork request through
build_fork_prompt, and runs it against a live server — emitting the
request plus the fork's text, so a prompt variant replays on identical
input (plans/forks.md 2.1).

Reconstruction mirrors PersistenceManager.resolve_conversation
(corvidae/persistence.py:498) with a point-in-time cap, reusing the same
readers (decodable_summaries, view_rows) so offline replay and the daemon
read rows one way.

Fidelity caveat (plans/forks.md 2.1, verbatim): the reconstruction assumes
the window at that time equals the DB rows after the last summary. That
holds except for rows appended by `before_agent_turn` after a restart,
which is close enough for prompt work and not good enough to claim
byte-for-byte replay.

Comparison rule for evals (corvidae#73 K2): compare a replayed fork's
prompt against the generating turn's prompt or the next turn's prompt,
never against a window that ends with an assistant reply.

Usage:
    python -m harness.window_replay --db SNAP.db --channel irc:#s-compact \
        --message-id 163 --instruction-file FORK.md \
        --system-prompt-file SYSTEM.md [--base-url URL --model ID] \
        [--config agent.yaml] [--trials N] [--out DIR]
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite

from corvidae.agent import _resolve_mid_conversation_system_role
from corvidae.context import ContextWindow
from corvidae.fork import build_fork_prompt
from corvidae.llm import LLMClient
from corvidae.llm_plugin import parse_llm_config
from corvidae.persistence import decodable_summaries, view_rows

from harness.consolidate_replay import (
    _LLM_CLIENT_KEYS,
    _distinct_channels,
    _load_config,
    open_source_db,
)


async def load_window(
    db: aiosqlite.Connection, channel_id: str, message_id: int
) -> list[dict]:
    """The channel's window as of ``message_id``: the newest decodable
    summary row at or below it (tagged, leading), plus the non-summary rows
    after its boundary up to ``message_id``; with no summary at or below it,
    every non-summary row up to ``message_id``.

    Mirrors resolve_conversation's branches (corvidae/persistence.py:498)
    through the same readers — decodable_summaries and view_rows — with the
    point-in-time cap a replay needs. Corrupt rows are skipped by those
    readers with a warning naming the row, as in the daemon.
    """
    summaries = await decodable_summaries(db, channel_id)
    boundary = next(
        ((sid, sts, smsg) for sid, sts, smsg in summaries if sid <= message_id),
        None,
    )
    if boundary is not None:
        _, summary_ts, summary_msg = boundary
        loaded = [
            m for _, m in
            await view_rows(db, channel_id, summary_ts, through_id=message_id)
        ]
        return [summary_msg] + loaded
    return [
        m for _, m in
        await view_rows(db, channel_id, None, through_id=message_id)
    ]


def resolve_cut(messages: list[dict], message_id: int) -> int:
    """The exclusive end index whose ``messages[:cut]`` includes the message
    whose ``_db_id`` is ``message_id``.

    Strict by design: a replay point must be the id asked for. The daemon's
    own cut helper (_cut_after, corvidae_cognition/memory.py:750, #622) is
    lenient — a range endpoint may legitimately fall between messages — but
    an id absent from the window would silently replay a different point in
    time, so this fails loud instead (R8): the error names the missing id
    and the ids the window does hold.
    """
    for i, m in enumerate(messages):
        if m.get("_db_id") == message_id:
            return i + 1
    held = [m.get("_db_id") for m in messages if isinstance(m.get("_db_id"), int)]
    raise ValueError(
        f"message_id {message_id} is not in the reconstructed window; "
        f"held _db_ids: {held or 'none'}"
    )


def pending_at_cut(messages: list[dict], cut: int) -> frozenset[str]:
    """Tool-call ids issued at or below the cut whose result lands at or
    after it (corvidae#185): an assistant message in ``messages[:cut]``
    whose tool_calls have no matching tool result within the same prefix.

    ``build_fork_prompt`` takes this set and renders straddling calls as
    pending rather than abandoned; a call whose result is already inside
    the prefix is resolved and stays out. The set is a union by design:
    build_fork_prompt recomputes the straddling subset over the full
    window itself, and a call whose result never lands in the window at
    all defaults to "no result" inside its helper — this caller-supplied
    set is what keeps such an in-flight call rendered as pending.
    """
    resolved = {
        m.get("tool_call_id")
        for m in messages[:cut]
        if m.get("role") == "tool"
    }
    return frozenset(
        tc.get("id")
        for m in messages[:cut]
        for tc in (m.get("tool_calls") or [])
        if tc.get("id") and tc.get("id") not in resolved
    )


def _build_main_client(
    config: dict,
    config_path: Path,
    base_url: str | None = None,
    model: str | None = None,
) -> LLMClient:
    """The client for the profile the daemon's foreground turn resolves to —
    ``stage=None`` (agent.py:2863's get_client()), i.e. the chat default —
    because fork prompts ride foreground turns. Mirrors consolidate_replay's
    _build_client parse with that stage.

    ``base_url``/``model`` override the profile's values when given: the
    live-server convention plans/forks.md 2.1 names (--base-url is the
    llama-server router, --model an id the router lists, as cache_swap.py
    takes them).
    """
    try:
        llm_config = parse_llm_config(config.get("llm"))
    except ValueError as e:
        raise ValueError(f"{config_path}: {e}") from e
    profile = llm_config.profile_for(None, "chat")
    if profile is None:
        raise ValueError(
            f"{config_path}: no chat-profile default; fork replay needs the "
            "foreground-turn client (llm.defaults)"
        )
    cfg = dict(llm_config.profiles[profile])
    if base_url is not None:
        cfg["base_url"] = base_url
    if model is not None:
        cfg["model"] = model
    kwargs = {k: cfg[k] for k in _LLM_CLIENT_KEYS if k in cfg}
    return LLMClient(**kwargs)


async def run_window_replay(
    *,
    db_path: Path,
    channel_id: str,
    message_id: int,
    instruction: str,
    system_prompt: str,
    mid_role: str,
    client: LLMClient,
    out_dir: Path,
    trials: int = 1,
    prompt_path: str | None = None,
) -> None:
    """Reconstruct the window, render the fork request, run ``trials``
    chat() calls, and write input.txt/meta.json/trials.jsonl into out_dir.

    A chat() failure propagates uncaught — infrastructure, not a trial
    outcome. Window/cut failures raise ValueError from load/resolve before
    any call (R8: each names what was observed).
    """
    db = await open_source_db(db_path)
    try:
        window = await load_window(db, channel_id, message_id)
    finally:
        await db.close()
    if not window:
        raise ValueError(
            f"channel {channel_id!r} has no window rows at or below "
            f"message {message_id}"
        )
    cut = resolve_cut(window, message_id)
    pending = pending_at_cut(window, cut)

    conv = ContextWindow(channel_id)
    conv.system_prompt = system_prompt
    # Offline replay has no daemon key file; same convention as
    # consolidate_replay.view_inputs_from_config — prompts are not compared
    # across runs, so a per-run nonce loses nothing.
    conv.fence_key = os.urandom(32)
    conv.messages = window

    prompt = build_fork_prompt(conv, cut, instruction, pending, mid_role)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The rendered request — one serialization feeds input.txt and
    # prompt_sha256, so the hash matches the file's bytes by construction.
    # (chat() takes the prompt object; the wire body is the client's own
    # serialization, not necessarily these bytes.)
    request_bytes = json.dumps(prompt, indent=2).encode("utf-8")
    (out_dir / "input.txt").write_bytes(request_bytes)

    meta = {
        "channel": channel_id,
        "message_id": message_id,
        "cut": cut,
        "window_len": len(window),
        "pending_ids": sorted(pending),
        "prompt_path": prompt_path,
        # corvidae#1480: each hash names what it hashes — the instruction's
        # own raw text (input.txt holds the escaped envelope, so this hash
        # is not directly hashable from the file's bytes; recovering the
        # instruction requires parsing the envelope), and the rendered
        # request's bytes (what input.txt holds).
        "instruction_sha256": hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
        "prompt_sha256": hashlib.sha256(request_bytes).hexdigest(),
        "model": client.model,
        "base_url": client.base_url,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    await client.start()
    try:
        with (out_dir / "trials.jsonl").open("w") as f:
            for i in range(trials):
                start = time.monotonic()
                response = await client.chat(prompt)
                latency_s = time.monotonic() - start
                text = response["choices"][0]["message"]["content"]
                f.write(json.dumps(
                    {"index": i, "latency_s": latency_s, "raw_output": text}
                ) + "\n")
    finally:
        await client.stop()


# ---------------------------------------------------------------------------
# CLI (R8 — each failure names what was observed)
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replay a fork request from a window snapshot.")
    p.add_argument("--db", required=True, help="path to a read-only snapshot database")
    p.add_argument("--channel", required=True, help="channel_id, e.g. irc:#s-compact")
    p.add_argument("--message-id", type=int, required=True,
                   help="the replay point: the window up to this row, the cut includes it")
    p.add_argument("--instruction-file", required=True,
                   help="the fork instruction appended to the rendered window")
    p.add_argument("--system-prompt-file", required=True,
                   help="the channel's resolved identity + register (heads the view)")
    p.add_argument("--base-url", default=None,
                   help="live-server convention (cache_swap.py): the llama-server router URL, "
                        "with the /v1 suffix the profile carries")
    p.add_argument("--model", default=None, help="the model id the router lists")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--out", default="harness/replay_out")
    p.add_argument("--config", default="agent.yaml")
    return p.parse_args(argv)


async def _main_async(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"db not found: {db_path}", file=sys.stderr)
        return 1

    if args.trials < 1:
        print(f"--trials must be >= 1, got {args.trials}", file=sys.stderr)
        return 1

    # Operator files: named failures before anything else runs. The decode
    # is explicit utf-8, not the locale default: the same file could hash
    # differently under another reader's locale, and instruction_sha256 and
    # the system prompt feed the replay's attribution (sibling fix, #1484).
    # The catch joins UnicodeDecodeError to OSError: with the decode explicit,
    # a file a permissive locale would have decoded now raises, and the
    # named-failure promise covers that path too — #1484's (OSError, ValueError)
    # covers it by subclass; this try body is reads-only, so the subclass
    # names it precisely.
    try:
        instruction = Path(args.instruction_file).read_text(encoding="utf-8")
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        print(
            f"cannot read the operator files ({type(e).__name__}: {e}); check "
            f"--instruction-file {args.instruction_file} and "
            f"--system-prompt-file {args.system_prompt_file}",
            file=sys.stderr,
        )
        return 1

    # DB-side checks first: they don't need a working LLM config, and
    # ordering them first lets a bad --channel/--message-id surface without
    # also demanding a valid --config (consolidate_replay's ordering, R8).
    # The outer wrap mirrors consolidate_replay's DB-side catch, widened
    # with sqlite3.Error: a corrupt snapshot's OperationalError belongs to
    # the same name-what-was-observed family.
    try:
        db = await open_source_db(db_path)
        try:
            channels = await _distinct_channels(db)
            if args.channel not in channels:
                print(
                    f"channel {args.channel!r} not found in {db_path}; "
                    f"channels present: {channels}",
                    file=sys.stderr,
                )
                return 1
            window = await load_window(db, args.channel, args.message_id)
            if not window:
                print(
                    f"channel {args.channel!r} has no window rows at or below "
                    f"message {args.message_id}",
                    file=sys.stderr,
                )
                return 1
            try:
                resolve_cut(window, args.message_id)
            except ValueError as e:
                print(str(e), file=sys.stderr)
                return 1
        finally:
            await db.close()
    except (OSError, ValueError, sqlite3.Error) as e:
        print(f"{type(e).__name__} reading {db_path}: {e}", file=sys.stderr)
        return 1

    try:
        config = _load_config(Path(args.config))
        client = _build_main_client(
            config, Path(args.config), base_url=args.base_url, model=args.model
        )
        mid_role = _resolve_mid_conversation_system_role(config)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1

    out_dir = Path(args.out) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        await run_window_replay(
            db_path=db_path,
            channel_id=args.channel,
            message_id=args.message_id,
            instruction=instruction,
            system_prompt=system_prompt,
            mid_role=mid_role,
            client=client,
            out_dir=out_dir,
            trials=args.trials,
            prompt_path=args.instruction_file,
        )
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1
    except Exception as e:
        # Mirrors the sibling CLI's catch: a chat()/client failure names the
        # server and the error instead of leaking a bare traceback.
        print(
            f"replay against {client.base_url} failed: {type(e).__name__}: {e}",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_main_async(_parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
