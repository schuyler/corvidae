import asyncio
import logging
import os
import signal
import sys
import threading

import click

from corvidae.channel import Channel, ChannelRegistry
from corvidae.hooks import TransportPlugin, final_was_unsent, get_dependency, hookimpl
from corvidae.outbound import (
    OutboundMessage,
    OutboundProgress,
    OutboundThinking,
    OutboundToolStatus,
)
from corvidae.runtime import Runtime, run_daemon
from corvidae.trace import mint_trace_id

logger = logging.getLogger("corvidae.channels.cli")


class CLIPlugin(TransportPlugin):
    """Transport plugin for stdin/stdout interaction.

    Implements on_start and on_stop, and displays every outbound event
    kind. Only active when at least one cli channel is configured.
    """

    transport = "cli"
    latency_class = "interactive"
    # Veto checks may delay a reply this long (#1162): a person at an interactive client expects a quick reply.
    check_allowance = 10

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm
        self._task: asyncio.Task | None = None
        self._registry: ChannelRegistry | None = None
        # True under `corvidae cli`: EOF ends the session even on a non-TTY
        # stdin (`corvidae cli < script.txt`). `serve` leaves it False so a
        # service-managed daemon survives /dev/null stdin (#53).
        self._exit_on_eof = False
        # Whether stdin is a terminal; the banner and "> " prompts are only
        # for a person typing, not a journal or a pipe.
        self._interactive = False
        # Lines from stdin, filled by a daemon reader thread (#759).
        self._lines: asyncio.Queue[str] | None = None
        # The channel stdin is attached to, when the CLI is attached to one
        # (#1059). None means the default cli:local.
        self._attached: Channel | None = None

    @hookimpl
    async def on_start(self, config: dict) -> None:
        """Start the stdin read loop if any cli channels are configured."""
        # ACP owns stdin/stdout exclusively - never compete with the JSON-RPC agent.
        if config.get("_acp_mode"):
            logger.debug("CLIPlugin: _acp_mode set, skipping CLI stdin loop")
            return
        self._registry = get_dependency(self.pm, "registry", ChannelRegistry)
        self._exit_on_eof = bool(config.get("_cli_exit_on_eof", False))
        if not self._registry.by_transport("cli"):
            logger.debug("CLIPlugin: no cli channels configured, skipping read loop")
            return
        # Some service managers start the process with fd 0 closed, which
        # leaves sys.stdin None. The CLI transport has nothing to read, but
        # the other transports still run (#53).
        if sys.stdin is None:
            logger.warning("CLIPlugin: no stdin; cli transport disabled, daemon continues")
            return
        self._start_reader()
        self._task = asyncio.create_task(self._read_loop(), name="cli-read-loop")

    def _start_reader(self) -> None:
        """Start the daemon thread that turns stdin lines into a queue.

        Not ``run_in_executor``: an executor thread blocked in ``readline``
        is non-daemon, so both ``asyncio.run``'s executor shutdown and
        interpreter exit wait for it — a SIGINT at a TTY or an open pipe
        then exits 1 after ``daemon.exit_timeout`` with a watchdog WARNING
        naming the worker (#759). A daemon thread cannot hold the process
        open: it stays blocked in ``readline`` and dies with the process,
        which is the correct shape for a read that has no cancel.
        """
        self._lines = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _read() -> None:
            """Hand every line to the loop until EOF or the loop closes."""
            while True:
                try:
                    line = sys.stdin.readline()
                except (ValueError, OSError):
                    # A closed or unreadable stdin is EOF: nothing more will
                    # arrive, and re-raising here would only kill a daemon
                    # thread nobody joins.
                    line = ""
                try:
                    loop.call_soon_threadsafe(self._lines.put_nowait, line)
                except RuntimeError:
                    # The loop is closed: the process is going away.
                    return
                if not line:
                    return

        threading.Thread(target=_read, name="cli-stdin-reader", daemon=True).start()

    def attach(self, channel: Channel) -> None:
        """Attach stdin to ``channel`` and claim it for display (#1059).

        The CLI then reads for that channel instead of ``cli:local`` and writes
        every outbound event for it, so a person at the terminal sees the core's
        conversation. Attaching a second channel replaces the first, and
        ``detach()`` gives the terminal back.

        Refused when another transport already owns ``channel``: ``owns`` is the
        broadcast filter, and two owners make the extras that read it (silence's
        conversational test, outbound-cap's transport check) see the wrong one.
        A channel no transport owns — the core's — is what this is for.

        Raises:
            ValueError: naming the transport that already delivers there.
        """
        for plugin in self.pm.get_plugins():
            if plugin is self or not isinstance(plugin, TransportPlugin):
                continue
            if plugin.owns(channel):
                raise ValueError(
                    f"cannot attach the CLI to {channel.id!r}: the "
                    f"{plugin.transport!r} transport already delivers there, and "
                    f"two transports owning one channel makes the plugin "
                    f"extras read the wrong one"
                )
        self._attached = channel
        logger.info("CLI attached to %s (#1059)", channel.id)

    def detach(self) -> None:
        """Stop reading for, and displaying, the attached channel (#1059)."""
        self._attached = None

    def owns(self, channel: Channel) -> bool:
        """Also true for the attached channel (#1059).

        Guard: without attach this is exactly the transport match, so the CLI
        never takes an outbound event it did not before.
        """
        if self._attached is not None and channel.id == self._attached.id:
            return True
        return super().owns(channel)

    async def _read_loop(self) -> None:
        """Read lines from stdin and dispatch as on_message events.

        Routes to the attached channel when one is set (#1059), otherwise to
        cli:local. CLI is single-user/single-scope by design — only one channel
        receives stdin input.
        """
        # on_start starts the reader; a direct caller (a test driving the
        # loop) gets it here, so the queue is never read from unstarted.
        if self._lines is None:
            self._start_reader()
        default_channel = self._registry.get_or_create("cli", "local")
        self._interactive = sys.stdin.isatty()
        if self._interactive:
            print("Agent ready. Type a message, or Ctrl-D to quit.\n")

        # Print initial prompt — subsequent prompts appear in send_message
        # after each response, since on_message is now fire-and-enqueue
        # and returns immediately before the agent loop runs.
        self._prompt()

        lines = self._lines
        while True:
            line = await lines.get()
            if not line:
                # EOF at an interactive terminal (Ctrl-D), or anywhere under
                # `corvidae cli`, means quit: trigger graceful shutdown by
                # sending SIGINT to ourselves, reusing the signal handler in
                # main().
                if self._interactive or self._exit_on_eof:
                    logger.info("EOF received, initiating shutdown")
                    os.kill(os.getpid(), signal.SIGINT)
                    return
                # EOF on a non-interactive stdin (/dev/null under systemd,
                # a closed pipe) ends only the CLI transport; the daemon and
                # its other transports keep running (#53).
                logger.warning(
                    "CLIPlugin: stdin is not a terminal and reached EOF; "
                    "cli transport stopped, daemon continues"
                )
                return
            text = line.strip()
            if not text:
                self._prompt()
                continue
            # Resolve after the line arrives, not once at start: an attach that
            # lands while the loop is waiting must move stdin too, not only
            # display (#1059).
            channel = (
                self._attached if self._attached is not None else default_channel
            )
            await self.pm.ahook.on_message(
                channel=channel,
                sender="user",
                text=text,
                # Transport-minted id; the Agent uses it verbatim (#95).
                trace_id=mint_trace_id(),
            )

    @hookimpl
    async def on_agent_response(
        self,
        channel,
        request_text: str,
        response_text: str,
        trace_id: str | None,
        annotations: dict,
        logprobs: dict | None,
    ) -> None:
        """Release per-turn state for an unsent final (it never reaches
        send_message); a sent final is released there, so exactly once."""
        if not self.owns(channel):
            return
        # An unsent final never reaches send_message, so release here, in
        # the same synchronous step as the check (before any await).
        try:
            unsent = final_was_unsent(channel)
        except Exception:
            logger.warning(
                "%s: could not tell whether the final on %s was left unsent; "
                "releasing nothing (the turn may stay open until the next final)",
                type(self).__name__,
                channel.id,
                exc_info=True,
                extra={"channel": channel.id, "trace_id": trace_id},
            )
            return
        if unsent:
            self._prompt()

    async def send_message(self, channel, event: OutboundMessage) -> None:
        """Print agent response to stdout.

        If latency_ms is provided, appends a dim ANSI-formatted timing line
        (e.g. `(32.5s)`). Prints the next `>` prompt after the response so
        timing is correct now that on_message is fire-and-enqueue.
        """
        text, latency_ms = event.text, event.latency_ms
        if latency_ms is not None:
            print(f"\n{text}\n\033[2m({latency_ms / 1000:.1f}s)\033[0m\n")
        else:
            print(f"\n{text}\n")
        self._prompt()

    def _prompt(self) -> None:
        """Print the "> " input prompt, only when a person is typing."""
        if not self._interactive:
            return
        sys.stdout.write("> ")
        sys.stdout.flush()

    async def send_thinking(self, channel, event: OutboundThinking) -> None:
        """Display reasoning/thinking content in bright blue."""
        text = event.text
        print(f"[94m{text}[0m")
        sys.stdout.flush()

    async def send_tool_status(self, channel, event: OutboundToolStatus) -> None:
        """Display tool call status in dim yellow."""
        tool_name, status = event.tool_name, event.status
        args_summary, result_summary = event.args_summary, event.result_summary
        if status == "dispatched":
            args_display = ""
            if args_summary:
                # Try to pretty-print JSON args, truncate
                try:
                    import json

                    parsed = json.loads(args_summary)
                    args_display = " " + json.dumps(parsed, ensure_ascii=False)[:120]
                except (json.JSONDecodeError, ValueError):
                    args_display = " " + args_summary[:120]
            print(f"\033[95m⚙ {tool_name}{args_display}\033[0m")
        elif status == "completed":
            result_display = ""
            if result_summary:
                result_display = f" → {result_summary[:80]}"
            print(f"\033[95m✓ {tool_name}{result_display}\033[0m")
        sys.stdout.flush()

    async def send_progress(self, channel, event: OutboundProgress) -> None:
        """Display intermediate assistant text in grey before tool dispatch."""
        text = event.text
        print(f"\033[90m{text}\033[0m")
        sys.stdout.flush()

    @hookimpl
    async def on_stop(self) -> None:
        """Cancel the read loop and await its cancellation."""
        # Cleared before the early return below: the loop may never have
        # started (acp mode, no cli channel configured), and display rights
        # still must not outlive the transport (#1059).
        self._attached = None
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("CLIPlugin read loop raised unexpected exception")
        self._task = None


@click.command("cli")
@click.option("--config", default="agent.yaml", help="Path to config file")
def cli_command(config):
    """Start corvidae with an interactive CLI session."""
    runtime = Runtime(
        config_path=config,
        overrides={
            "channels": {"cli:local": {}},
            "logging": {"file": "corvidae.log"},
            # An interactive session ends when its input does, pipe or not.
            "_cli_exit_on_eof": True,
        },
    )
    run_daemon(runtime)
