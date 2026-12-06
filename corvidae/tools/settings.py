"""RuntimeSettingsPlugin — exposes a set_settings tool for per-channel runtime configuration.

The set_settings tool lets the agent update LLM inference parameters (e.g.
temperature, top_p) and framework parameters (e.g. max_turns) for the current
channel at runtime. Undotted keys must be on an allowlist (INFERENCE_KEYS plus
TUNABLE_FRAMEWORK_KEYS, GitHub issue #206): any other undotted key would be
forwarded into the LLM request body, where ``messages`` or ``model`` replace
the conversation or repoint the server. An operator-configurable blocklist
narrows what remains. "system_prompt" is always blocked regardless of
operator config.

Dotted keys (e.g. "<plugin>.<tunable>") are plugin tunables resolved
per-decision by ``corvidae.tuning.resolve_tunable`` — they take effect on the
next plugin decision without restart and are NEVER forwarded to the LLM
request body (agent.py step 7 forwards only INFERENCE_KEYS).
set_settings is per-channel; the config-reload surface is global. Operators
can block individual tunables from agent self-tuning via
``agent.immutable_settings`` (see docs/configuration.md for the recommended
blocklist on multi-speaker channels).
"""

import logging

from corvidae.channel import (
    INFERENCE_KEYS,
    parse_positive_int,
    parse_reasoning_history,
    parse_tool_turn_text,
)
from corvidae.hooks import CorvidaePlugin, hookimpl
from corvidae.tool import Tool, tool_to_schema

logger = logging.getLogger(__name__)

# The ChannelConfig fields set_settings may change. system_prompt and
# disabled_tools are deliberately absent: the model must not rewrite its
# own prompt or widen its own tool set.
TUNABLE_FRAMEWORK_KEYS = frozenset(
    {"max_turns", "max_context_tokens", "reasoning_history", "tool_turn_text"}
)

# Every undotted key set_settings accepts. Dotted keys are plugin tunables
# (corvidae.tuning) and are never forwarded to the LLM.
ACCEPTED_UNDOTTED_KEYS = INFERENCE_KEYS | TUNABLE_FRAMEWORK_KEYS


def _unaccepted_keys(settings: dict) -> list[str]:
    """The undotted keys in ``settings`` that are not on the allowlist."""
    return sorted(k for k in settings if "." not in k and k not in ACCEPTED_UNDOTTED_KEYS)


class RuntimeSettingsPlugin(CorvidaePlugin):
    """Plugin that registers the set_settings tool.

    The default blocklist always includes "system_prompt". Additional
    immutable settings are read from config in on_init.

    Legacy usage: RuntimeSettingsPlugin(pm, immutable_settings=...) is still
    accepted for backward compatibility with existing tests.
    """

    depends_on = frozenset()

    def __init__(self, pm=None, *, immutable_settings: set | None = None) -> None:
        # Backward-compatible: accept optional pm positional arg and
        # immutable_settings keyword arg so existing test code still works.
        if pm is not None:
            self.pm = pm

        # Store constructor-supplied immutable settings separately so they
        # survive config reloads (reload only re-applies config-sourced entries).
        self._constructor_immutable: set = set(immutable_settings) if immutable_settings is not None else set()

        # Blocklist always includes system_prompt plus constructor-supplied entries.
        self.blocklist: set = {"system_prompt"} | self._constructor_immutable

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        immutable = config.get("agent", {}).get("immutable_settings", [])
        self.blocklist |= set(immutable)

    @hookimpl
    async def on_config_reload(self, config: dict) -> None:
        """Reset blocklist and re-apply immutable_settings from the new config.

        Resets to constructor-supplied entries plus "system_prompt" first so
        that removed config entries do not persist across reloads (they would
        accumulate if we used |= on the existing blocklist).
        """
        # Reset to base (constructor entries + system_prompt), then re-apply config.
        self.blocklist = {"system_prompt"} | self._constructor_immutable
        immutable = config.get("agent", {}).get("immutable_settings", [])
        self.blocklist |= set(immutable)
        logger.debug("on_config_reload: blocklist reset and re-applied")

    @hookimpl
    def register_tools(self, tool_registry: list) -> None:
        plugin = self

        async def set_settings(settings: dict, _ctx) -> str:
            """Update runtime settings for this conversation. Accepted keys:
            LLM inference parameters (temperature, top_p, top_k,
            frequency_penalty, presence_penalty, max_tokens, seed), framework
            parameters (max_turns, max_context_tokens, reasoning_history:
            drop | exchange | keep, tool_turn_text: progress | reasoning,
            which sends the text of a turn whose tool calls dispatch as
            progress or keeps it as reasoning), and dotted plugin tunables. Any other
            key is rejected. Pass null for a key to clear that override and
            revert to the static config value.
            Returns the current settings after the update."""
            # Blocklist check runs first — before any mutations.
            blocked = [k for k in settings if k in plugin.blocklist]
            if blocked:
                logger.warning(
                    "set_settings: blocked keys rejected",
                    extra={"blocked": sorted(blocked)},
                )
                return (
                    f"Error: the following settings are immutable and cannot be changed: "
                    f"{', '.join(sorted(blocked))}"
                )

            # Allowlist check, also before any mutation: an undotted key off
            # the list would land in the LLM request body (issue #206).
            # Clearing one is refused too, so transport metadata parked on
            # runtime_overrides (ACP's cwd) can't be dropped.
            rejected = _unaccepted_keys(settings)
            if rejected:
                logger.warning(
                    "set_settings: keys outside the allowlist rejected",
                    extra={"rejected": rejected},
                )
                return (
                    f"Error: set_settings does not accept {', '.join(rejected)}. "
                    f"Accepted keys: inference parameters "
                    f"({', '.join(sorted(INFERENCE_KEYS))}), framework parameters "
                    f"({', '.join(sorted(TUNABLE_FRAMEWORK_KEYS))}), and dotted "
                    f"plugin tunables (<plugin>.<setting>). "
                    f"Nothing was changed; retry without the rejected keys."
                )

            channel = _ctx.channel
            if channel is None:
                return "Error: no channel context available"

            # Validate reasoning_history before any mutation: a stored bad
            # value would make every later resolve_config raise.
            if settings.get("reasoning_history") is not None:
                try:
                    parse_reasoning_history(settings["reasoning_history"])
                except ValueError as exc:
                    logger.warning("set_settings: invalid reasoning_history rejected: %s", exc)
                    return f"Error: {exc}"

            if settings.get("tool_turn_text") is not None:
                try:
                    parse_tool_turn_text(settings["tool_turn_text"])
                except ValueError as exc:
                    logger.warning("set_settings: invalid tool_turn_text rejected: %s", exc)
                    return f"Error: {exc}"

            # Same reason for the framework integers (#755): they reach
            # resolve_config and every consumer of the budget as given, so a
            # string or a float is stored fine and then fails the channel's
            # first comparison with an int.
            for int_key in ("max_turns", "max_context_tokens"):
                if settings.get(int_key) is not None:
                    try:
                        parse_positive_int(settings[int_key], int_key)
                    except ValueError as exc:
                        logger.warning(
                            "set_settings: invalid %s rejected: %s", int_key, exc
                        )
                        return (
                            f"Error: {exc}. Nothing was changed; retry with a "
                            f"whole number such as 32000."
                        )

            for key, value in settings.items():
                if value is None:
                    # Null means "clear this override"; ignore missing keys gracefully.
                    channel.runtime_overrides.pop(key, None)
                else:
                    channel.runtime_overrides[key] = value

            logger.info(
                "set_settings: runtime overrides updated",
                extra={
                    "channel": channel.id,
                    "overrides": dict(channel.runtime_overrides),
                },
            )

            if channel.runtime_overrides:
                overrides_str = ", ".join(
                    f"{k}={v!r}" for k, v in sorted(channel.runtime_overrides.items())
                )
                return f"Settings updated. Current overrides: {overrides_str}"
            return "Settings updated. No active overrides (all reverted to defaults)."

        tool_registry.append(Tool(
            name="set_settings",
            fn=set_settings,
            schema=tool_to_schema(set_settings),
        ))
