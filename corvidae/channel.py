"""Channel abstraction for conversation scoping.

This module provides the channel registry that maps transport:scope identifiers
to Channel objects. Each channel has its own conversation history and config
overrides. Channels are created on-demand when messages arrive, or pre-registered
from the config file.

Logging:
    - INFO: channel registered from config
    - INFO: a live channel's transport-wide entries changed on reload
    - WARNING: invalid channel key format
    - DEBUG: channel config resolved
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import TYPE_CHECKING

from corvidae.fork import parse_forks_config
from corvidae.llm_plugin import parse_llm_config
from corvidae.prompts import read_prompt_files
from corvidae.tool_policy import parse_channel_tools
# Transport/session metadata parked on Channel.runtime_overrides — never
# merge into resolved ChannelConfig or forward to the LLM request body.
RUNTIME_META_KEYS = frozenset({"cwd", "tool_backend"})

# The inference parameters set_settings may change and the agent forwards
# into the LLM request body (GitHub issue #206). An allowlist, because the
# body accepts keys that replace the conversation (messages), repoint the
# server (model) or rewrite the tool list (tools, tool_choice), and no
# blocklist can name every key a given server honors.
INFERENCE_KEYS = frozenset({
    "temperature",
    "top_p",
    "top_k",
    "frequency_penalty",
    "presence_penalty",
    "max_tokens",
    "seed",
})

if TYPE_CHECKING:
    from corvidae.context import ContextWindow

logger = logging.getLogger(__name__)
_prompt_logger = logging.getLogger("corvidae.prompt")


class ToolTurnText(str, enum.Enum):
    """What happens to the text of a turn whose tool calls will dispatch.

    PROGRESS: sent to the channel as a progress message; stored as content.
    REASONING: stored after the turn's reasoning_content and emitted as
        thinking; content is left empty.
    """

    PROGRESS = "progress"
    REASONING = "reasoning"


def parse_tool_turn_text(value: object) -> ToolTurnText:
    """Return ``value`` as a ToolTurnText, or raise ValueError."""
    if isinstance(value, str):
        try:
            return ToolTurnText(value)
        except ValueError:
            pass
    choices = ", ".join(m.value for m in ToolTurnText)
    raise ValueError(f"tool_turn_text must be one of {choices}; got {value!r}")


def _check_tool_turn_text(section: dict, where: str) -> None:
    """Reject an invalid tool_turn_text in a config section (the ``agent``
    block or one ``channels`` entry)."""
    if section.get("tool_turn_text") is not None:
        try:
            parse_tool_turn_text(section["tool_turn_text"])
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc


def validate_agent_config(agent: dict) -> None:
    """Validate the ``agent`` config section before it becomes agent_defaults.

    Raises:
        ValueError: on an invalid tool_turn_text value or an invalid
            agent.forks section.
    """
    _check_tool_turn_text(agent, "agent")
    _check_register_prompt(agent.get("register_prompt"), "agent.register_prompt")
    _check_seconds(agent.get("check_allowance_min"), "agent.check_allowance_min")
    # Agent-level defaults reach every channel that sets no value of its own
    # (#850), so the same positivity rule applies here.
    for int_key in ("max_turns", "max_context_tokens", "max_tool_calls_per_turn"):
        _check_int_key(agent.get(int_key), f"agent.{int_key}")
    _check_positive_int(agent.get("held_entry_max_chars"), "agent.held_entry_max_chars")
    parse_forks_config(agent)


#: The keys a ``channels:`` entry (exact or transport-wide) accepts; any other
#: key is rejected (#205). Keep in step with the ChannelConfig fields below.
CHANNEL_ENTRY_KEYS: tuple[str, ...] = (
    "register_prompt", "max_context_tokens", "max_turns",
    "max_tool_calls_per_turn", "tool_turn_text", "tools", "check_allowance",
    "profile", "latency_class",
)

#: Channel key replaced by ``register_prompt`` (#316): the identity is
#: agent-wide, so no channel setting may replace it.
_REMOVED_CHANNEL_PROMPT_KEY = "system_prompt"


def _check_register_prompt(value: object, where: str) -> None:
    """Raise ValueError unless value is None, a string, or a list of strings."""
    # None means "not configured"; a string is literal text; a list names files.
    if value is None or isinstance(value, str):
        return
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return
    raise ValueError(
        f"{where} must be a string (the register text) or a list of file paths "
        f"(strings), got {_short_repr(value)} ({type(value).__name__})"
    )

def _check_seconds(value: object, where: str) -> None:
    """Raise ValueError unless value is None or a positive number of seconds.

    For the check allowance keys (#1162): an int or a float above zero; bools
    are rejected (``int`` subclass), as are zero and negatives, since the
    allowance is never zero.
    """
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(
            f"{where} must be a positive number of seconds (e.g. 10 or 2.5), got "
            f"{_short_repr(value)} ({type(value).__name__})"
        )


def _check_positive_int(value: object, where: str) -> None:
    """Raise ValueError unless value is None or a positive whole number.

    For ``agent.held_entry_max_chars`` (#1176): a character count, so a float,
    a bool, zero or a negative is rejected naming the key and the value.
    """
    if value is None:
        return
    if type(value) is not int or value < 1:
        raise ValueError(
            f"{where} must be a positive whole number of characters (e.g. 8000), got "
            f"{_short_repr(value)} ({type(value).__name__})"
        )


#: Longest repr of a rejected value printed in an error message.
_MAX_VALUE_REPR = 60


@dataclass
class ChannelConfig:
    """Per-channel configuration. Falls back to agent-level defaults
    for any field set to None.

    A new config-settable field must also be added to CHANNEL_ENTRY_KEYS,
    or the entry that sets it is rejected as an unknown key.
    """

    # The channel's register, appended after the agent-wide identity (#316).
    # None means "not configured": the owning transport's default applies.
    register_prompt: str | list[str] | None = None
    max_context_tokens: int | None = None
    tool_turn_text: str | None = None
    max_turns: int | None = None
    # Seconds a veto check may delay a reply (#1162). Not merged by
    # resolve(): corvidae.checks.resolve_check_allowance reads it, then the
    # wide entries, then the transport's default, then the minimum.
    check_allowance: float | None = None
    # Parallel tool calls allowed per turn; None = no limit (#285).
    max_tool_calls_per_turn: int | None = None
    # An llm.profiles entry (kind chat) whose client runs this channel's
    # turns; None = the default chat profile (llm.defaults.chat).
    # Channel-scoped: one channel can run a fast profile alone without
    # moving the agent-wide default.
    profile: str | None = None
    # An llm.latency_classes name, or "none" for no bound (#365). Not merged
    # by resolve(), so runtime_overrides cannot set it:
    # LLMPlugin.latency_bound reads it.
    latency_class: str | None = None
    # channels.<id>.tools.disabled, layered on the global tools.disabled
    # (issue #149). Unlike the fields above it is not merged by resolve():
    # the Agent snapshots it per conversation (corvidae/tool_policy.py),
    # and a hot reload updates it on channels already registered. The
    # channel's effective list (Channel.disabled_tools) also unions every
    # matching transport-wide entry's list (issue #203).
    disabled_tools: frozenset[str] = frozenset()

    def resolve(self, agent_defaults: dict, runtime_overrides: dict | None = None) -> dict:
        """Merge channel overrides with agent-level defaults.

        Channel config wins where set; agent defaults fill the gaps.
        Uses `is not None` for all fields so that falsy values (empty
        string, 0) are treated as intentional overrides.

        Resolution order (last wins):
        1. Built-in defaults
        2. agent_defaults from YAML
        3. ChannelConfig fields (per-channel YAML)
        4. runtime_overrides (set by tool at runtime)

        ``system_prompt`` (the identity) comes from agent_defaults only: no
        channel setting replaces it (#316). ``register_prompt`` stays None
        when no layer sets it, so the caller can fall back to the owning
        transport's shipped default.
        """
        resolved = {
            "system_prompt": agent_defaults.get("system_prompt", "You are a helpful assistant."),
            "register_prompt": (
                self.register_prompt if self.register_prompt is not None
                else agent_defaults.get("register_prompt")
            ),
            "max_context_tokens": (
                self.max_context_tokens if self.max_context_tokens is not None
                else agent_defaults.get("max_context_tokens", 24000)
            ),
            "tool_turn_text": (
                self.tool_turn_text
                if self.tool_turn_text is not None
                else agent_defaults.get("tool_turn_text", ToolTurnText.REASONING)
            ),
            "max_turns": (
                self.max_turns if self.max_turns is not None
                else agent_defaults.get("max_turns", 10)
            ),
            # None (unlimited) is the default: a falsy 0 must not be
            # mistaken for "not set" by an `or`-based fallback, so the
            # resolved value is passed through as-is.
            "max_tool_calls_per_turn": (
                self.max_tool_calls_per_turn
                if self.max_tool_calls_per_turn is not None
                else agent_defaults.get("max_tool_calls_per_turn")
            ),
            # The wide-entry overlay lands in agent_defaults before this
            # fallback runs (resolve_config), so this line is how a
            # transport-wide entry's profile reaches the channel. There is
            # no agent-level profile key: llm.defaults.chat sets the
            # agent-wide profile, and agent.profile is refused at parse.
            "profile": (
                self.profile if self.profile is not None
                else agent_defaults.get("profile")
            ),
        }

        if runtime_overrides:
            # Skip transport metadata (cwd, tool_backend) — not config fields.
            resolved.update(
                {k: v for k, v in runtime_overrides.items() if k not in RUNTIME_META_KEYS}
            )

        # Normalize after every layer has applied, so a bad value from any
        # layer raises here.
        resolved["tool_turn_text"] = parse_tool_turn_text(
            resolved["tool_turn_text"]
        )

        logger.debug(
            "channel config resolved",
            extra={"channel_id": "(unknown)", "resolved": resolved},
        )

        return resolved


#: ChannelConfig fields resolved by ChannelConfig.resolve (disabled_tools
#: is unioned by Channel.disabled_tools instead).
_SCALAR_FIELDS = (
    "register_prompt", "max_context_tokens", "tool_turn_text", "max_turns",
    "max_tool_calls_per_turn", "profile",
)

#: The suffix that turns a ``channels:`` key into a transport-wide entry.
WIDE_SUFFIX = "*"

#: The key forms a transport-wide entry accepts, for error messages.
_WIDE_FORMS = "'transport:*' or 'transport:<scope-prefix>*' (e.g. 'signal:*', 'discord:dm:*')"


@dataclass(frozen=True)
class WideEntry:
    """A ``channels:`` entry whose key ends in ``*`` (issue #203).

    It covers every channel whose id starts with ``prefix`` (the key
    without its ``*``), including channels config never names: Signal DMs
    keyed on ACIs, ACP sessions with minted ids, Discord channels the bot
    is mentioned in. Never hashed (``config`` is a mutable dataclass);
    entries are compared by equality only.
    """

    key: str
    prefix: str
    config: ChannelConfig

    def matches(self, channel_id: str) -> bool:
        """Whether this entry covers ``channel_id``."""
        return channel_id.startswith(self.prefix)


def parse_wide_key(key: str) -> str:
    """Return the id prefix of a transport-wide ``channels:`` key, or raise
    ValueError naming the key and the accepted forms.

    Only the trailing ``*`` is special; a second ``*`` or a key without a
    ``transport:`` in front of the ``*`` is rejected.
    """
    prefix = key[: -len(WIDE_SUFFIX)]
    transport, colon, _ = prefix.partition(":")
    if WIDE_SUFFIX in prefix or not colon or not transport:
        raise ValueError(
            f"Invalid transport-wide channel key {key!r} in channels — expected "
            f"{_WIDE_FORMS}, with '*' only at the end"
        )
    return prefix


#: How many sender display names one channel remembers (#513).
SENDER_NAME_CACHE_MAX = 256


def remember_sender_name(names: dict[str, str], sender: str, name: str) -> None:
    """Record a sender's display name on the channel, keeping the map bounded.

    A channel people talk in all day would otherwise keep a name for every
    sender it has ever seen. The cache is a convenience for the next turn's
    attribution, so the least recently seen entry goes when it is full (#513).
    Lives beside ``Channel.sender_names`` so a transport does not have to import
    another transport's module to fill it (Discord and Zulip both do).
    """
    # Re-stating a name moves it to the newest end, so the person who talks
    # most is not the first evicted for having been seen first.
    if sender in names:
        del names[sender]
    elif len(names) >= SENDER_NAME_CACHE_MAX:
        names.pop(next(iter(names)))
    names[sender] = name


@dataclass
class Channel:
    """A conversation scope tied to a transport."""

    transport: str          # "irc", "signal", "cli"
    scope: str              # "#lex", "+15551234567", "local"
    config: ChannelConfig = field(default_factory=ChannelConfig)
    conversation: "ContextWindow | None" = None
    created_at: float = field(default_factory=time)
    last_active: float = field(default_factory=time)
    # Consecutive LLM turns without user message. Lives on Channel
    # (not on Agent) because the re-entrant agent loop design means tool
    # results re-enter via on_notify → serial queue → _process_queue_item.
    # The counter must be accessible across re-entries; Channel is the only
    # per-conversation object that persists across these re-entries.
    turn_counter: int = 0
    pending_tool_call_ids: set = field(default_factory=set)  # Tool call IDs awaiting results. Cleared when all results collected.
    runtime_overrides: dict = field(default_factory=dict)  # Per-channel runtime overrides set by the set_settings tool.
    # Transport-wide entries matching this channel, least specific first.
    # ChannelRegistry assigns them at creation and on every config load, so
    # a reload reaches live channels the way an agent: edit does.
    wide_entries: tuple["WideEntry", ...] = ()
    #: A name a reader can use, set by the transport when it knows one ("#home",
    #: a thread's title). Never a key: `id` is the key, and names change (#513).
    #: Last in the field list on purpose — a positional `Channel(...)` in the
    #: tests predates it, and nothing should shift under those.
    name: "str | None" = None
    #: Display names the transport has seen for senders on this channel, keyed
    #: by the sender id that `sender` carries (#513). Filled by the transport
    #: before it calls `on_message`, read once into the turn's attribution and
    #: never persisted: a name is what a person is called today, and the JSONL
    #: log keeps the id that is stable. Absent or empty means the transport has
    #: no name to give, which is every transport but Discord today.
    sender_names: "dict[str, str]" = field(default_factory=dict)
    #: Whether the message the transport is about to dispatch addressed the
    #: agent; None when it has no mention concept. A transport that sets it
    #: assigns it before every ``on_message`` call on this channel (None
    #: included) and dispatches the channel's messages one at a time. Core reads
    #: it once, at admission; it is never persisted on the channel.
    addressed: bool | None = None

    @property
    def id(self) -> str:
        """The string key used for storage and routing."""
        return f"{self.transport}:{self.scope}"

    @property
    def disabled_tools(self) -> frozenset[str]:
        """Tools this channel's config disables: its own list plus every
        matching transport-wide entry's. A union, so no layer can re-enable
        a tool another layer disabled."""
        disabled = set(self.config.disabled_tools)
        for entry in self.wide_entries:
            disabled |= entry.config.disabled_tools
        return frozenset(disabled)

    def touch(self) -> None:
        """Update last_active to now."""
        self.last_active = time()

    def matches_transport(self, transport_name: str) -> bool:
        """Check if this channel belongs to the given transport."""
        return self.transport == transport_name


class ChannelRegistry:
    """Manages the lifecycle of channels."""

    # Class-level agent_defaults allows ConfigWatcherPlugin to update the default
    # config globally by setting ChannelRegistry.agent_defaults = new_config.get("agent", {}).
    # Instance __init__ sets self.agent_defaults which shadows this for existing instances;
    # the class attribute is the target for hot-reload updates via ConfigWatcherPlugin.
    agent_defaults: dict = {}

    def __init__(self, agent_defaults: dict | None = None) -> None:
        """
        Args:
            agent_defaults: Agent-level config dict used as fallback when
                resolving per-channel configuration overrides. Defaults to {}
                when not provided (no-arg construction for entry-point loading).
        """
        self.agent_defaults = agent_defaults if agent_defaults is not None else {}
        self.channels: dict[str, Channel] = {}
        # Transport-wide channels: entries, set by load_channel_config.
        self.wide_entries: tuple[WideEntry, ...] = ()

    def _matching(self, channel_id: str) -> tuple[WideEntry, ...]:
        """The wide entries covering ``channel_id``, least specific first.

        Two matching prefixes of one id are always prefixes of each other,
        so ordering by length is a total order; equal prefixes would be the
        same key, which a mapping can't repeat.
        """
        return tuple(sorted(
            (e for e in self.wide_entries if e.matches(channel_id)),
            key=lambda e: len(e.prefix),
        ))

    def set_wide_entries(self, entries: tuple[WideEntry, ...]) -> None:
        """Replace the transport-wide entries and re-match every live channel.

        Wide entries reload like ``agent:``: a live channel sees the new
        values at its next resolution (a conversation's system prompt and
        tool schemas stay as they started until compaction or restart; see
        docs/configuration.md). Each live channel whose matches change is
        logged, so a reload never changes what a channel gets silently.
        """
        self.wide_entries = tuple(entries)
        for channel in self.channels.values():
            matches = self._matching(channel.id)
            if matches == channel.wide_entries:
                continue
            channel.wide_entries = matches
            logger.info(
                "channel %s: transport-wide entries now %s; a narrowed tools.disabled "
                "is refused at dispatch at once (widening waits for compaction), "
                "other keys apply at the next turn, the register prompt at the next "
                "new conversation",
                channel.id, ", ".join(e.key for e in matches) or "(none)",
                extra={"channel_id": channel.id, "wide_keys": [e.key for e in matches],
                       "disabled": sorted(channel.disabled_tools)},
            )

    def get_or_create(
        self,
        transport: str,
        scope: str,
        config: ChannelConfig | None = None,
    ) -> Channel:
        """Look up an existing channel or create a new one.

        Transports call this when a message arrives. The first message
        on a new scope creates the channel.
        """
        channel_id = f"{transport}:{scope}"
        if channel_id not in self.channels:
            self.channels[channel_id] = Channel(
                transport=transport,
                scope=scope,
                config=config or ChannelConfig(),
                wide_entries=self._matching(channel_id),
            )
        channel = self.channels[channel_id]
        channel.touch()
        return channel

    def get(self, channel_id: str) -> Channel | None:
        """Look up a channel by its string ID. Returns None if not found."""
        return self.channels.get(channel_id)

    def resolve_config(self, channel: Channel) -> dict:
        """Resolve channel config with agent-level fallbacks and runtime overrides.

        Matching transport-wide entries are overlaid on the agent defaults,
        least specific first, so ChannelConfig.resolve's per-key fallback
        gives: exact entry > wide entries > agent > built-in.
        """
        layered = dict(self.agent_defaults)
        for entry in channel.wide_entries:
            for name in _SCALAR_FIELDS:
                value = getattr(entry.config, name)
                if value is not None:
                    layered[name] = value
        return channel.config.resolve(layered, runtime_overrides=channel.runtime_overrides)

    def all(self) -> list[Channel]:
        """Return all registered channels."""
        return list(self.channels.values())

    def by_transport(self, transport: str) -> list[Channel]:
        """Return all channels for a given transport."""
        return [c for c in self.channels.values() if c.transport == transport]


def _short_repr(value: object) -> str:
    """repr(value), cut to _MAX_VALUE_REPR characters for error messages."""
    text = repr(value)
    if len(text) > _MAX_VALUE_REPR:
        return text[: _MAX_VALUE_REPR - 3] + "..."
    return text


def _check_profile_name(
    value: object,
    chat_profiles: frozenset[str],
    parsed_profiles: dict[str, dict],
    where: str,
) -> None:
    """Raise unless value is None or names a chat-kind llm.profiles entry.

    Checked against the PARSED profiles: parse_llm_config has absorbed null
    blocks and resolved extends, so the accepted set is the config's
    chat-kind profiles. parsed_profiles empty means the config carries no llm
    section — the minimal case, where any unadorned string is accepted and
    the turn path warns and falls back when the name has no client. Messages
    follow llm_plugin's _profile_name and defaults-kind patterns.
    """
    if value is None:
        return
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(
            f"{where} must be a non-empty unadorned string naming an "
            f"llm.profiles entry; got {_short_repr(value)}"
        )
    if not parsed_profiles:
        return
    if value not in parsed_profiles:
        raise ValueError(
            f"{where} names unknown profile {value!r}; defined chat "
            f"profiles: {', '.join(sorted(chat_profiles))}"
        )
    if value not in chat_profiles:
        kind = parsed_profiles[value]["kind"]
        raise ValueError(
            f"{where} names {value!r}, a profile of kind {kind}; name a "
            f"profile of kind chat"
        )


def parse_positive_int(value: object, key: str) -> int:
    """Return ``value`` as a positive integer, or raise ValueError.

    For a runtime override written by ``set_settings`` (#755): the value goes
    straight to every consumer of the resolved budget, so a string or a float
    fails at turn time, not here. Bools are rejected (``int`` subclass),
    floats even when whole (``32000.0``), and anything below 1.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f"{key} must be a positive integer (a whole number, at least 1); "
            f"got {value!r} ({type(value).__name__})"
        )
    return value


def _check_int_key(value: object, where: str, minimum: int | None = None) -> None:
    """Raise ValueError unless value is None or a positive integer (bool excluded).

    Zero and negative values are refused for the same reason set_settings refuses
    them (#850): a channel with no turns or no context cannot answer, so the
    limit would fail at turn time with nothing naming the key.

    With ``minimum`` (#285), a present value below it is also an error. The
    """
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{where} must be an integer, got {_short_repr(value)} "
            f"({type(value).__name__}); use a whole number or remove the key"
        )
    if value <= 0:
        raise ValueError(
            f"{where} must be a positive integer, got {value}; use a whole "
            f"number of at least 1 or remove the key"
        )
    if minimum is not None and value < minimum:
        raise ValueError(
            f"{where} must be at least {minimum}, got {value}; "
            f"use a whole number >= {minimum} or remove the key"
        )


@dataclass(frozen=True)
class ParsedChannels:
    """The validated result of parse_channel_config, ready to apply.

    ``exact`` holds ``(channel_id, transport, scope, config)`` per exact
    entry; ``wide`` holds the transport-wide entries (issue #203).
    """

    exact: tuple[tuple[str, str, str, ChannelConfig], ...] = ()
    wide: tuple[WideEntry, ...] = ()


def _check_latency_class(value: object, classes: dict[str, float], where: str) -> None:
    """Raise ValueError unless value is None, "none" or a defined class name."""
    if value is None or (isinstance(value, str) and (value == "none" or value in classes)):
        return
    raise ValueError(
        f"{where} names undefined class {_short_repr(value)}; defined classes: "
        f"{', '.join(sorted(classes)) or '(none)'} (or 'none' for no bound)"
    )


def parse_channel_config(config: dict) -> ParsedChannels:
    """Validate the top-level ``channels`` dict and build its entries.

    Pure: touches no registry or other state, so a hot reload can validate
    the channels section before it applies anything (#208). Each key is
    either an exact channel id in "transport:scope" format, or a
    transport-wide key ending in ``*`` ("signal:*", "discord:dm:*") that
    covers every channel whose id starts with the text before the ``*``
    (issue #203). Both kinds accept the same keys.

    Raises:
        ValueError: If the section is not a mapping, a key is not a string
            (#242), max_turns or max_context_tokens is not an integer, a
            channel key does not contain a colon separator, a
            transport-wide key is malformed, or an entry is not a mapping,
            uses an unknown key (#205), an invalid tool_turn_text value, or
            a malformed tools block; or if a latency_class (on an entry or on
            agent) names an undefined class.
    """
    channels_config = config.get("channels")
    # An empty YAML section parses as null: no channels.
    if channels_config is None:
        channels_config = {}
    elif not isinstance(channels_config, dict):
        raise ValueError(
            f"channels must be a mapping of channel id to settings, got "
            f"{_short_repr(channels_config)} ({type(channels_config).__name__})"
        )
    parsed: list[tuple[str, str, str, ChannelConfig]] = []
    # Profile names for entry validation come from the PARSED llm section:
    # parse_llm_config absorbs null blocks, resolves extends, and fills
    # kind, so the accepted set is exactly the config's chat-kind
    # profiles. Startup and reload parse llm before channels (runtime.py,
    # config_watcher.py), so a config reaching here with an llm section is
    # already valid. No llm section is the minimal case: any unadorned string
    # is accepted, and the turn path warns and falls back when the name has
    # no client.
    _llm_section = config.get("llm")
    _llm_cfg = parse_llm_config(_llm_section) if _llm_section is not None else None
    parsed_profiles = _llm_cfg.profiles if _llm_cfg is not None else {}
    latency_classes = _llm_cfg.latency_classes if _llm_cfg is not None else {}
    chat_profiles = frozenset(
        name for name, block in parsed_profiles.items()
        if block["kind"] == "chat"
    )

    wide: list[WideEntry] = []
    for channel_id, overrides in channels_config.items():
        # YAML permits non-string keys (123:, true:); reject them by name.
        if not isinstance(channel_id, str):
            raise ValueError(
                f"channels.{channel_id} has a {type(channel_id).__name__} key; "
                f"channel ids must be strings like 'transport:scope'"
            )
        # A trailing '*' makes a transport-wide key; anything else is an
        # exact channel id (which may itself contain '*', as IRC allows).
        is_wide = channel_id.endswith(WIDE_SUFFIX)
        if is_wide:
            prefix = parse_wide_key(channel_id)
        else:
            parts = channel_id.split(":", 1)
            if len(parts) != 2:
                logger.warning("invalid channel key format: %s", channel_id)
                raise ValueError(
                    f"Invalid channel key {channel_id!r} — expected 'transport:scope' "
                    f"or a transport-wide {_WIDE_FORMS}"
                )
            transport, scope = parts
        if overrides is None:
            overrides = {}
        elif not isinstance(overrides, dict):
            raise ValueError(
                f"Channel config for {channel_id!r} must be a mapping, got {type(overrides).__name__!r}"
            )
        _check_tool_turn_text(overrides, f"channels.{channel_id}")
        # The identity is agent-wide (#316). Rescue a stale key rather than
        # refuse the config (PRD principle 5): skip it, say where it belongs.
        if _REMOVED_CHANNEL_PROMPT_KEY in overrides:
            logger.warning(
                "channels.%s.%s is ignored: a channel can't replace the agent's "
                "identity. Put the identity in agent.system_prompt and this "
                "channel's register in channels.%s.register_prompt",
                channel_id, _REMOVED_CHANNEL_PROMPT_KEY, channel_id,
                extra={"channel_id": channel_id},
            )
            overrides = {k: v for k, v in overrides.items() if k != _REMOVED_CHANNEL_PROMPT_KEY}
        _check_register_prompt(
            overrides.get("register_prompt"), f"channels.{channel_id}.register_prompt"
        )
        # Reject keys no layer reads, so a typo or a wished-for key is loud.
        unknown = sorted(k for k in overrides if k not in CHANNEL_ENTRY_KEYS)
        if unknown:
            rejected = ", ".join(
                f"channels.{channel_id}.{k} = {_short_repr(overrides[k])}"
                for k in unknown
            )
            raise ValueError(
                f"channels.{channel_id}: unknown key(s) {rejected}; "
                f"accepted: {', '.join(CHANNEL_ENTRY_KEYS)}"
            )
        # Fail now, not at turn time, on a scalar of the wrong type.
        for int_key in ("max_turns", "max_context_tokens"):
            _check_int_key(overrides.get(int_key), f"channels.{channel_id}.{int_key}")
        _check_seconds(
            overrides.get("check_allowance"), f"channels.{channel_id}.check_allowance"
        )
        _check_int_key(
            overrides.get("max_tool_calls_per_turn"),
            f"channels.{channel_id}.max_tool_calls_per_turn",
            minimum=1,
        )
        _check_profile_name(
            overrides.get("profile"), chat_profiles, parsed_profiles,
            f"channels.{channel_id}.profile",
        )
        _check_latency_class(
            overrides.get("latency_class"), latency_classes,
            f"channels.{channel_id}.latency_class",
        )
        channel_config = ChannelConfig(
            register_prompt=overrides.get("register_prompt"),
            max_context_tokens=overrides.get("max_context_tokens"),
            tool_turn_text=overrides.get("tool_turn_text"),
            max_turns=overrides.get("max_turns"),
            check_allowance=overrides.get("check_allowance"),
            max_tool_calls_per_turn=overrides.get("max_tool_calls_per_turn"),
            profile=overrides.get("profile"),
            latency_class=overrides.get("latency_class"),
            disabled_tools=parse_channel_tools(
                overrides.get("tools"), f"channels.{channel_id}"
            ),
        )
        if is_wide:
            wide.append(WideEntry(key=channel_id, prefix=prefix, config=channel_config))
        else:
            parsed.append((channel_id, transport, scope, channel_config))

    # There is no agent-level profile key: llm.defaults.chat already sets
    # the agent-wide profile (#1516). A value here is refused at load —
    # null reads as unset, the repo-wide idiom. The resolve() fallback
    # line stays: transport-wide entries arrive through the same dict.
    if config.get("agent", {}).get("profile") is not None:
        raise ValueError(
            "agent.profile is not a config key; llm.defaults.chat sets the "
            "agent-wide profile"
        )
    _check_latency_class(
        config.get("agent", {}).get("latency_class"), latency_classes,
        "agent.latency_class",
    )

    return ParsedChannels(exact=tuple(parsed), wide=tuple(wide))


def apply_channel_config(parsed: ParsedChannels, registry: ChannelRegistry) -> None:
    """Apply entries from parse_channel_config to the registry.

    Does no validation, so it cannot raise ValueError on parsed input.
    Transport-wide entries are replaced and re-matched against every live
    channel (ChannelRegistry.set_wide_entries), so they reload like
    ``agent:``. A channel already registered keeps its own ChannelConfig
    except for ``tools.disabled`` and ``latency_class``, which are updated in
    place (shared with any Signal ACI channel created from an E.164 alias).
    The Agent applies ``tools.disabled`` to schemas at the next conversation
    start or compaction, and to dispatch at once (corvidae/tool_policy.py);
    ``latency_class`` applies at the next lease grant.
    """
    # Wide entries first, so exact channels registered below are matched
    # against the new set at creation. A wide key is never a channel.
    registry.set_wide_entries(parsed.wide)

    for channel_id, transport, scope, channel_config in parsed.exact:
        existing = registry.get(channel_id)
        if existing is not None:
            # Reload: only the tool list and the latency class are live for a
            # registered channel.
            if existing.config.latency_class != channel_config.latency_class:
                existing.config.latency_class = channel_config.latency_class
                logger.info(
                    "channel %s: latency_class is now %s, from the next lease grant",
                    channel_id, channel_config.latency_class,
                    extra={"channel_id": channel_id},
                )
            if existing.config.disabled_tools != channel_config.disabled_tools:
                existing.config.disabled_tools = channel_config.disabled_tools
                logger.info(
                    "channel tools.disabled updated by reload; schemas follow at "
                    "the next conversation start or compaction",
                    extra={"channel_id": channel_id,
                           "disabled": sorted(channel_config.disabled_tools)},
                )
            continue
        registry.get_or_create(transport, scope, config=channel_config)

        logger.info(
            "channel registered from config",
            extra={"channel_id": channel_id},
        )


def load_channel_config(config: dict, registry: ChannelRegistry) -> None:
    """Pre-register channels from the config file: parse, then apply.

    Precondition: This must run before on_start is called. The ordering
    in Runtime.start() enforces this — load_channel_config is called between
    plugin manager creation and the on_start hook.

    Every entry is validated (parse_channel_config) before any is applied,
    so a malformed file changes nothing. Hot reload calls the two halves
    itself so it can validate before touching ``agent:`` defaults.

    Raises:
        ValueError: As parse_channel_config.
    """
    apply_channel_config(parse_channel_config(config), registry)


class ChannelNotReady(Exception):
    """The transport that owns a channel id cannot build its channel yet.

    The caller retries later (the next trigger or timer pass).
    """

    def __init__(self, channel_id: str) -> None:
        super().__init__(f"channel {channel_id} cannot be resolved yet")
        self.channel_id = channel_id


def _transport_resolves(pm, transport: str) -> bool:
    """Whether a loaded plugin for ``transport`` implements resolve_channel,
    so its None means "not yet" rather than "not mine". Transports set a
    ``transport`` attribute (TransportPlugin)."""
    return any(
        getattr(impl.plugin, "transport", None) == transport
        for impl in pm.hook.resolve_channel.get_hookimpls()
    )


async def resolve_persisted_channel(
    pm, registry: ChannelRegistry, channel_id: str
) -> Channel | None:
    """Resolve a persisted channel id to a Channel.

    Tries the live registry entry, then the transport's ``resolve_channel``
    hook (Signal applies alias config), then a bare registry channel from the
    split id (IRC, CLI, internal:*). Returns None for an id that is not
    ``transport:scope``.

    Raises:
        ChannelNotReady: the id's transport implements resolve_channel but
            answered nothing; it cannot apply the channel's config yet
            (PRD §3.2.7), and a bare channel would cache the defaults for
            the process lifetime (#76).
    """
    # 1. A live registry entry wins.
    channel = registry.get(channel_id)
    if channel is not None:
        return channel
    # 2. Ask the owning transport; a failing hook is logged, not fatal.
    try:
        channel = await pm.ahook.resolve_channel(channel_id=channel_id)
    except Exception:
        logger.warning("resolve_channel hook failed", exc_info=True,
                       extra={"channel": channel_id})
        channel = None
    if channel is not None:
        return channel
    # 3. Not a transport:scope id, or a transport that must be asked later,
    # or a transport with no opinion (bare registry channel).
    transport, sep, scope = channel_id.partition(":")
    if not sep or not transport or not scope:
        return None
    if _transport_resolves(pm, transport):
        raise ChannelNotReady(channel_id)
    return registry.get_or_create(transport, scope)


def resolve_system_prompt(value: str | list[str], base_dir: Path) -> str:
    """Resolve a system_prompt config value to a string.

    If value is a string, return it directly.
    If value is a list of paths, read each file and concatenate
    with double newlines. Relative paths are resolved against
    base_dir. Absolute paths are used as-is.

    Args:
        value: Either a literal prompt string or a list of file paths
        base_dir: Base directory for resolving relative paths

    Returns:
        The resolved system prompt as a single string

    Raises:
        FileNotFoundError: If any path in the list does not exist.
        TypeError: If value is neither str nor list.

    Logs:
        DEBUG: Resolution method (string/file list) and result length
        WARNING: Empty list resolves to empty string
    """
    if isinstance(value, str):
        _prompt_logger.debug(
            "system prompt resolved from literal string",
            extra={"length": len(value)},
        )
        return value
    if isinstance(value, list):
        if not value:
            _prompt_logger.warning("empty system prompt list resolved to empty string")
            return ""
        result = read_prompt_files(value, base_dir, key="system_prompt")
        _prompt_logger.debug(
            "system prompt resolved from file list",
            extra={"file_count": len(value), "length": len(result)},
        )
        return result
    raise TypeError(
        f"system_prompt must be str or list[str], got {type(value).__name__!r}"
    )
