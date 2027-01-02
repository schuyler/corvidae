"""LLMPlugin — owns LLM client lifecycle and configuration.

Parses the llm: section (parse_llm_config), creates one LLMClient per
profile, and manages their aiohttp session lifecycle. Other plugins access
clients via get_dependency(pm, "llm", LLMPlugin).get_client(stage), where
stage is a model-calling stage the plugin registered through
register_llm_stages (None for foreground turns).

Config:
    llm:
      providers:      # one block per server: capacity and endpoint, declared once
        main:
          base_url: ...       # required
          api_key: ...        # optional
          timeout: ...        # optional
          max_retries: 3      # optional
          retry_base_delay: 2.0
          retry_max_delay: 60.0
          heads: 2            # optional positive integer; absent = unbounded
      profiles:       # what to ask a provider for
        main:         # the default chat profile unless defaults.chat says otherwise
          provider: main      # optional: llm.defaults.provider, else the provider named main
          model: ...
          kind: chat          # optional: chat (default) | embedding
          extends: other      # optional: deep overlay of another profile
          extra_body: ...     # optional
          raw_reasoning: false  # endpoint returns <think>…</think> inline in content
          reasoning_reopened: truncate  # truncate | rerun: a reply that reopens reasoning after its answer
        embedding:    # the /embeddings profile (bootstrap-mapping §4.3)
          (same keys, plus kind: embedding and required dimensions: int)
      defaults:       # optional: kind -> default profile (chat -> main, embedding -> embedding)
        chat: main
        provider: main        # optional: the provider a profile without one uses
      stages:         # optional: stage -> profile
        compaction: forks
      latency_classes:  # optional: class name -> seconds waiting work may wait
        interactive: 2  # before it goes ahead of the lease FIFO (#365); merged
                        # over the shipped interactive: 5, conversational: 60,
                        # background: 600

A stage resolves to the profile llm.stages names for it, else to its kind's
default profile. Each resolved profile carries its provider's keys (except
heads) and a ``provider`` name. Anything under llm: other than providers,
profiles, defaults, stages and latency_classes is the old layout and is
refused. latency_classes applies on reload; everything else under llm: is
restart-only, and a reload that changes it logs a warning and keeps the
running clients.
"""
import asyncio
import copy
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace

import aiohttp

from corvidae import lease
from corvidae.attribution import LATENCY_CLASS_FIELD, get_attribution
from corvidae.envref import EnvRefError, expand_env_refs
from corvidae.hooks import (
    CorvidaePlugin,
    hookimpl,
    hookspec,
    owning_transport,
)
from corvidae.llm import (
    MODEL_NOT_LOADED_WAIT,
    LLMClient,
    LLMHTTPError,
    is_model_not_loaded,
)

logger = logging.getLogger(__name__)

# Actionable hints for LLM HTTP failures. Unknown statuses still get the code.
_HTTP_STATUS_HINTS = {
    400: "the request was rejected",
    401: "the API key was rejected — check llm.providers.<provider>.api_key",
    403: "the API key is not allowed to use this model — check the provider account",
    404: (
        "the endpoint or model was not found — check "
        "llm.providers.<provider>.base_url and llm.profiles.<profile>.model"
    ),
    429: "the provider is rate-limiting or the account is out of quota",
}
# Provider error bodies are untrusted and can be long; show one short line.
_ERROR_BODY_PREVIEW_CHARS = 200


def _one_line(text: str, limit: int = _ERROR_BODY_PREVIEW_CHARS) -> str:
    """Collapse whitespace and truncate a provider error body for display."""
    collapsed = " ".join(text.split())
    return collapsed[:limit] + ("..." if len(collapsed) > limit else "")


class _HookObserver:
    """Bridges LLMClient observer callbacks to the plugin hook system.

    Defined here (not in corvidae.llm) so the LLM client module stays free
    of plugin-system knowledge. Carries the profile the client was created
    for and snapshots the attribution contextvar at call time.
    """

    def __init__(self, pm, profile: str, model: str) -> None:
        self._pm = pm
        self._profile = profile
        self._model = model

    async def request(
        self, model: str | None = None, **kwargs
    ) -> None:
        """Fire on_llm_request with profile and attribution filled in."""
        await self._pm.ahook.on_llm_request(
            profile=self._profile,
            model=model or self._model,
            attribution=get_attribution(),
            **kwargs,
        )

    async def response(
        self, model: str | None = None, **kwargs
    ) -> None:
        """Fire on_llm_response with profile and attribution filled in."""
        await self._pm.ahook.on_llm_response(
            profile=self._profile,
            model=model or self._model,
            attribution=get_attribution(),
            **kwargs,
        )


def _refuse_removed_wait_key(cfg: dict, provider: str) -> None:
    """Refuse llm.providers.<provider>.model_not_loaded_wait, removed in #956.

    The key only decided how long the user waits before being told the model is
    unloaded: once the wait runs out the turn retries itself anyway. It is a
    fixed MODEL_NOT_LOADED_WAIT now, and a config that still sets it says so
    rather than being silently ignored.
    """
    if "model_not_loaded_wait" not in cfg:
        return
    raise ValueError(
        f"llm.providers.{provider}.model_not_loaded_wait was removed (#956); "
        f"the wait is now a fixed {MODEL_NOT_LOADED_WAIT:g} s. Delete the key."
    )


def _raw_reasoning(cfg: dict, profile: str) -> bool:
    """Validate llm.profiles.<profile>.raw_reasoning: a boolean, default false."""
    value = cfg.get("raw_reasoning", False)
    # A string such as "false" would otherwise read as true.
    if not isinstance(value, bool):
        raise ValueError(
            f"llm.profiles.{profile}.raw_reasoning must be true or false, got {value!r}"
        )
    return value


def _reasoning_reopened(cfg: dict, profile: str) -> str:
    """Validate llm.profiles.<profile>.reasoning_reopened: "truncate" (default) or "rerun".

    An invalid value never fails startup: it is logged and read as truncate.
    """
    value = cfg.get("reasoning_reopened", "truncate")
    # Only the two known strings pass; anything else (incl. non-strings) falls back.
    if value not in ("truncate", "rerun") or not isinstance(value, str):
        logger.warning(
            "llm.profiles.%s.reasoning_reopened is %r; accepted values are "
            "truncate, rerun; falling back to truncate — fix the value in "
            "agent.yaml and restart",
            profile, value,
        )
        return "truncate"
    return value


#: The kinds a profile may have.
KINDS: frozenset[str] = frozenset({"chat", "embedding"})

#: Keys that belong on an llm.providers block.
PROVIDER_KEYS: frozenset[str] = frozenset({
    "base_url", "api_key", "timeout", "max_retries", "retry_base_delay",
    "retry_max_delay", "model_not_loaded_wait", "heads",
})

#: Keys that belong on an llm.profiles block.
PROFILE_KEYS: frozenset[str] = frozenset({
    "provider", "model", "kind", "extends", "extra_body", "raw_reasoning",
    "reasoning_reopened", "dimensions", "document_prefix", "query_prefix",
})

#: The only keys llm: accepts.
SECTIONS: frozenset[str] = frozenset(
    {"providers", "profiles", "defaults", "stages", "latency_classes"}
)

#: The profile each kind's default falls back to when llm.defaults omits it.
FALLBACK_DEFAULTS: dict[str, str] = {"chat": "main", "embedding": "embedding"}


@dataclass(frozen=True)
class LLMConfig:
    """The parsed llm: section.

    Attributes:
        providers: name -> provider block as written (validated).
        profiles: name -> resolved settings: ``extends`` applied and removed,
            ``kind`` filled in, the provider's keys (except ``heads``) merged
            in, and ``provider`` set to the provider's name.
        defaults: kind -> default profile name, configured or fallback; a
            kind with no default is absent.
        stages: stage -> profile name, as configured.
        latency_classes: class name -> bound in seconds: the shipped classes
            with the configured ones merged over them.
    """

    providers: dict[str, dict]
    profiles: dict[str, dict]
    defaults: dict[str, str]
    stages: dict[str, str]
    latency_classes: dict[str, float]

    def profile_for(self, stage: str | None, kind: str) -> str | None:
        """The profile ``stage`` uses: the stage map's entry, else ``kind``'s
        default, else None. ``stage=None`` is a foreground turn."""
        if stage is not None and stage in self.stages:
            return self.stages[stage]
        return self.defaults.get(kind)


def merge_profile(base: dict, child: dict) -> dict:
    """``base`` overlaid with ``child``, without mutating either.

    Mappings merge recursively; lists and scalars replace; a child value of
    None deletes the inherited key (unlike runtime.deep_merge, where None is
    a no-op).
    """
    merged = copy.deepcopy(base)
    for key, value in child.items():
        if value is None:
            # None means "delete the inherited key".
            merged.pop(key, None)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_profile(merged[key], value)
        elif isinstance(value, dict):
            # Nothing to merge with, but nested None still deletes.
            merged[key] = merge_profile({}, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _require_string_key(key: object, path: str, label: str) -> None:
    """Raise unless ``key`` is a string, naming it and the accepted form.

    Keys under the ``llm:`` section are provider names, profile names, kind
    names and stage names, and every one of them reaches an error message built with
    ``sorted()`` over the key set. YAML turns an unquoted ``2:`` into an int,
    and ``sorted()`` on mixed types raises ``TypeError`` — so the config error
    for some *other* problem would crash while building its own message, and
    escape the reload path, which catches ``ValueError`` only (#471).
    """
    if not isinstance(key, str):
        raise ValueError(
            f"{path}: {label} {key!r} must be a string; quote it in agent.yaml "
            f"({path} keys are names, so they must be strings)"
        )


def _section(section: Mapping, key: str) -> dict:
    """llm.<key> as a dict (an absent or null block is empty); anything but a
    mapping is a config error."""
    value = section.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(
            f"llm.{key} must be a mapping; got {type(value).__name__}"
        )
    return value


def _profile_name(key: str, value: object, profiles: Mapping) -> str:
    """The profile name at llm.<key>; anything but a string naming a defined
    profile is a config error."""
    if not isinstance(value, str):
        raise ValueError(
            f"llm.{key} must be a profile name; got {value!r}; "
            f"defined profiles: {', '.join(sorted(profiles))}"
        )
    if value not in profiles:
        raise ValueError(
            f"llm.{key} names unknown profile {value!r}; "
            f"defined profiles: {', '.join(sorted(profiles))}"
        )
    return value


def _provider_name(key: str, value: object, providers: Mapping) -> str:
    """The provider name at llm.<key>; anything but a string naming a defined
    provider is a config error."""
    defined = ", ".join(sorted(providers)) or "(none)"
    if not isinstance(value, str):
        raise ValueError(
            f"llm.{key} must be a provider name; got {value!r}; "
            f"defined providers: {defined}"
        )
    if value not in providers:
        raise ValueError(
            f"llm.{key} names unknown provider {value!r}; defined providers: {defined}"
        )
    return value


def _resolve_profile(name: str, blocks: dict[str, dict]) -> dict:
    """Profile ``name`` with its ``extends`` chain folded in, root first.

    Raises:
        ValueError: on an unknown base or an ``extends`` cycle.
    """
    # Walk up the chain from the profile to its root.
    chain = [name]
    while "extends" in blocks[chain[-1]]:
        base = blocks[chain[-1]]["extends"]
        if not isinstance(base, str) or base not in blocks:
            raise ValueError(
                f"llm.profiles.{chain[-1]}.extends names unknown profile {base!r}; "
                f"defined profiles: {', '.join(sorted(blocks))}"
            )
        if base in chain:
            cycle = chain[chain.index(base):] + [base]
            raise ValueError(
                f"llm.profiles.{chain[-1]}.extends forms a cycle: {' → '.join(cycle)}; "
                "remove one extends"
            )
        chain.append(base)

    # Fold root to leaf: the root's block as written, then each child over it.
    root, *children = reversed(chain)
    resolved = {k: copy.deepcopy(v) for k, v in blocks[root].items() if k != "extends"}
    for child in children:
        resolved = merge_profile(
            resolved, {k: v for k, v in blocks[child].items() if k != "extends"}
        )
    return resolved


# The classes the bundled transports declare, and the one subagent and
# consolidation runs name.
SHIPPED_LATENCY_CLASSES: dict[str, float] = {
    "interactive": 5, "conversational": 60, "background": 600,
}


def _latency_classes(section: Mapping) -> dict[str, float]:
    """llm.latency_classes merged over the shipped classes: class name -> a
    number of seconds greater than 0.

    ``none`` is how a channel opts out, so it cannot name a class.
    """
    classes = _section(section, "latency_classes")
    for name, bound in classes.items():
        _require_string_key(name, "llm.latency_classes", "class name")
        if name == "none":
            raise ValueError(
                "llm.latency_classes.none: 'none' is reserved for opting a "
                "channel out; pick another name"
            )
        # bool is an int; "not > 0" also refuses .nan.
        if (
            isinstance(bound, bool)
            or not isinstance(bound, (int, float))
            or not bound > 0
        ):
            raise ValueError(
                f"llm.latency_classes.{name}: got {bound!r}; expected a number "
                "of seconds greater than 0"
            )
    return {**SHIPPED_LATENCY_CLASSES, **classes}


def parse_llm_config(section: dict | None) -> LLMConfig:
    """Parse and validate the llm: section. Pure.

    Raises:
        ValueError: naming the offending key, for a malformed profile, an
            ``extends`` problem, a bad kind, an embedding profile with no
            dimensions, a bad llm.defaults, llm.stages or llm.latency_classes
            entry, or no default chat profile.
    """
    if section is None:
        section = {}
    if not isinstance(section, dict):
        raise ValueError(f"llm must be a mapping; got {type(section).__name__}")

    # Names must be strings before any error path sorts them (#471). Section
    # keys first, so a non-string key gets this message and not the old-layout one.
    for key in section:
        _require_string_key(key, "llm", "section name")
    # Anything outside SECTIONS is the old layout: say where it goes.
    for key in section:
        if key not in SECTIONS:
            raise ValueError(
                f"llm.{key} is not a section; profiles now live under "
                "llm.profiles and endpoints (base_url, api_key, timeout, "
                "retries, heads) under llm.providers; move "
                f"llm.{key} there; accepted sections: "
                f"{', '.join(sorted(SECTIONS))}"
            )

    # Providers: mappings with base_url, a valid heads, and no profile keys.
    providers: dict[str, dict] = {}
    for pname, pblock in _section(section, "providers").items():
        _require_string_key(pname, "llm.providers", "provider name")
        # A null block is absent, as a null profile is.
        if pblock is None:
            continue
        if not isinstance(pblock, dict):
            raise ValueError(
                f"llm.providers.{pname} must be a mapping; got {type(pblock).__name__}"
            )
        for key in pblock:
            _require_string_key(key, f"llm.providers.{pname}", "key")
        for key in sorted(k for k in pblock if k in PROFILE_KEYS):
            raise ValueError(
                f"llm.providers.{pname}.{key} is a profile key, got "
                f"{pblock[key]!r}; move it to llm.profiles.<name>.{key} "
                f"(accepted provider keys: {', '.join(sorted(PROVIDER_KEYS))})"
            )
        # A key in neither block is a typo, and a typo here loses the
        # operator's declaration silently: 'headz: 4' reads as unbounded.
        unknown = sorted(k for k in pblock if k not in PROVIDER_KEYS)
        if unknown:
            listed = ", ".join(f"llm.providers.{pname}.{k}" for k in unknown)
            raise ValueError(
                f"{listed}: not a provider key; accepted: "
                f"{', '.join(sorted(PROVIDER_KEYS))}"
            )
        if pblock.get("base_url") is None:
            raise ValueError(
                f"llm.providers.{pname}.base_url is required; set it to the "
                "endpoint's URL, e.g. http://localhost:8080/v1"
            )
        heads = pblock.get("heads")
        if heads is not None and (
            isinstance(heads, bool) or not isinstance(heads, int) or heads < 1
        ):
            raise ValueError(
                f"llm.providers.{pname}.heads must be a positive integer "
                f"(or absent for unbounded); got {heads!r}"
            )
        providers[pname] = pblock

    # Profiles: mappings without provider keys, checked as written, before
    # extends resolves, so the error names the block that has the key.
    blocks: dict[str, dict] = {}
    for name, block in _section(section, "profiles").items():
        _require_string_key(name, "llm.profiles", "profile name")
        if block is None:
            continue
        if not isinstance(block, dict):
            raise ValueError(
                f"llm.profiles.{name} must be a mapping; got {type(block).__name__}"
            )
        for key in block:
            _require_string_key(key, f"llm.profiles.{name}", "key")
        for key in sorted(k for k in block if k in PROVIDER_KEYS):
            raise ValueError(
                f"llm.profiles.{name}.{key} is a provider key, got "
                f"{block[key]!r}; move it to llm.providers.<name>.{key} "
                f"(accepted profile keys: {', '.join(sorted(PROFILE_KEYS))})"
            )
        # Same for a profile: 'extra_bdy' would be dropped without a word.
        unknown = sorted(k for k in block if k not in PROFILE_KEYS)
        if unknown:
            listed = ", ".join(f"llm.profiles.{name}.{k}" for k in unknown)
            raise ValueError(
                f"{listed}: not a profile key; accepted: "
                f"{', '.join(sorted(PROFILE_KEYS))}"
            )
        blocks[name] = block

    # llm.defaults: kinds plus the provider fallback; names checked up front.
    configured = _section(section, "defaults")
    # A non-string kind key would reach sorted() in the unknown-kind error.
    for key in configured:
        _require_string_key(key, "llm.defaults", "kind")
    unknown_kinds = set(configured) - KINDS - {"provider"}
    if unknown_kinds:
        raise ValueError(
            f"llm.defaults: unknown kind {sorted(unknown_kinds)[0]!r}; "
            f"accepted: {', '.join(sorted(KINDS | {'provider'}))}"
        )
    defaults_provider = configured.get("provider")
    if defaults_provider is not None:
        _provider_name("defaults.provider", defaults_provider, providers)

    # Resolve each profile, validate it, and flatten its provider in.
    profiles: dict[str, dict] = {}
    for name in blocks:
        resolved = _resolve_profile(name, blocks)
        # An omitted kind means chat, applied after the chain is merged.
        kind = resolved.setdefault("kind", "chat")
        if not isinstance(kind, str) or kind not in KINDS:
            raise ValueError(
                f"llm.profiles.{name}.kind must be one of {', '.join(sorted(KINDS))}; got {kind!r}"
            )
        if resolved.get("model") is None:
            raise ValueError(f"llm.profiles.{name}.model is required (after extends)")
        if kind == "embedding" and resolved.get("dimensions") is None:
            raise ValueError(
                f"llm.profiles.{name}.dimensions is required for an embedding profile "
                "(the model's fixed vector dimension)"
            )
        # Provider: explicit, else llm.defaults.provider, else one named main.
        provider = resolved.get("provider")
        if provider is not None:
            _provider_name(f"profiles.{name}.provider", provider, providers)
        elif defaults_provider is not None:
            provider = defaults_provider
        elif "main" in providers:
            provider = "main"
        else:
            raise ValueError(
                f"llm.profiles.{name} has no provider; defined providers: "
                f"{', '.join(sorted(providers)) or '(none)'}; set "
                f"llm.profiles.{name}.provider, set llm.defaults.provider, "
                "or name a provider main"
            )
        # heads is a scheduling key, not a client setting: leave it on the provider.
        provider_keys = {k: v for k, v in providers[provider].items() if k != "heads"}
        profiles[name] = {**provider_keys, **resolved, "provider": provider}

    # Each kind's default: configured, else the fallback name if it exists.
    defaults: dict[str, str] = {}
    for kind in sorted(KINDS):
        if kind in configured:
            name = _profile_name(f"defaults.{kind}", configured[kind], profiles)
            if profiles[name]["kind"] != kind:
                raise ValueError(
                    f"llm.defaults.{kind} names {name!r}, a "
                    f"{profiles[name]['kind']} profile; name a profile of kind {kind}"
                )
            defaults[kind] = name
        elif FALLBACK_DEFAULTS[kind] in profiles:
            name = FALLBACK_DEFAULTS[kind]
            if profiles[name]["kind"] != kind:
                raise ValueError(
                    f"llm.profiles.{name} is a {profiles[name]['kind']} profile but is the "
                    f"default {kind} profile by name; add kind: {kind} to it, "
                    f"or set llm.defaults.{kind}"
                )
            defaults[kind] = name
    if "chat" not in defaults:
        raise ValueError(
            "no default chat profile: define llm.profiles.main or set llm.defaults.chat"
        )

    # The stage map: every entry must name a defined profile.
    stages = dict(_section(section, "stages"))
    for stage, name in stages.items():
        # A non-string stage key reaches sorted() where the stage map is
        # reported, in the startup summary and in check_stage_map's warning.
        _require_string_key(stage, "llm.stages", "stage name")
        _profile_name(f"stages.{stage}", name, profiles)
    return LLMConfig(
        providers=providers,
        profiles=profiles,
        defaults=defaults,
        stages=stages,
        latency_classes=_latency_classes(section),
    )


def check_stage_map(config: LLMConfig, stages: Mapping[str, str]) -> None:
    """Check llm.stages against the registered stages (stage -> kind).

    Raises:
        ValueError: when a stage is mapped to a profile of another kind.

    An entry naming an unregistered stage is logged: a disabled plugin's
    stage is expected there.
    """
    for stage, name in config.stages.items():
        if stage not in stages:
            logger.warning(
                "llm.stages.%s names no registered stage (registered: %s); "
                "ignoring it — a disabled plugin's stage is expected here",
                stage, ", ".join(sorted(stages)) or "(none)",
            )
            continue
        profile_kind = config.profiles[name]["kind"]
        if profile_kind != stages[stage]:
            raise ValueError(
                f"llm.stages.{stage} maps a {stages[stage]} stage to {name!r}, "
                f"a {profile_kind} profile; map it to a {stages[stage]} profile"
            )


class LLMSpec:
    """Hooks the ``llm`` plugin declares itself."""

    @hookspec
    async def on_llm_request(
        self,
        profile: str,
        model: str,
        request_id: str,
        message_count: int,
        tool_count: int,
        attribution: dict,
    ) -> None:
        """Fired immediately before an LLM chat-completion call is made.

        Grammar class: observe (broadcast; return value ignored).

        Broadcast hook (side effects only). Fires from the LLMClient
        chokepoint via an observer injected by LLMPlugin, so every LLM
        call in the system is covered — turn-loop, compaction, subagent,
        and future background calls alike.

        The request payload is summarized (counts), not shipped wholesale —
        full messages in a broadcast hook would copy the entire prompt per
        call. A debugging consumer needing full payloads is a new hook, not
        a widening of this one.

        No in-tree plugin implements this hook. It is kept deliberately:
        observability hooks come in request/response pairs (this one pairs
        with on_llm_response), and it exists for consumers outside the tree.

        Args:
            profile: The llm profile of the client that made the call (a key
                under ``llm:``, e.g. "main").
            model: The model name the request is sent with: the client's
                configured model unless an ``extra_body`` overrode it (#297).
            request_id: uuid hex minted per call; pairs request with response.
            message_count: Number of messages in the request payload.
            tool_count: Number of tool schemas in the request payload.
            attribution: Snapshot of corvidae.attribution.get_attribution()
                at call time (keys like "stage", "channel_id"; may be empty).
        """

    @hookspec
    async def on_llm_response(
        self,
        profile: str,
        model: str,
        request_id: str,
        usage: dict | None,
        latency_ms: float,
        attribution: dict,
        error: str | None,
        timings: dict | None,
        started_at: float,
        total_ms: float,
        attempts: int,
        message_count: int,
        tool_count: int,
        lease_wait_ms: float | None,
    ) -> None:
        """Fired exactly once per LLM call, after it succeeds or terminally fails.

        Grammar class: observe (broadcast; return value ignored).

        Broadcast hook (side effects only). Retried transient attempts do
        NOT fire this hook — one on_llm_request pairs with exactly one
        on_llm_response, matched by request_id.

        Args:
            profile: The llm profile of the client that made the call (a key
                under ``llm:``, e.g. "main").
            model: The model name the request was sent with: the client's
                configured model unless an ``extra_body`` overrode it (#297).
            request_id: The id minted for the matching on_llm_request.
            usage: The response's "usage" field verbatim, or None (missing
                usage or terminal failure).
            latency_ms: Wall-clock latency of the final attempt in ms.
            attribution: Snapshot of corvidae.attribution.get_attribution().
            error: None on success; exception string on terminal failure.
            timings: The response's "timings" field verbatim, or None.
                llama-server reports it: ``cache_n`` is prompt tokens reused
                from cache, ``prompt_n`` prompt tokens prefilled (PRD
                §3.13.10). Other providers omit it.
            started_at: Wall-clock epoch seconds when the call began.
            total_ms: Monotonic duration in ms from the call's first attempt
                to its end, including retries and the sleeps between them.
            attempts: Attempts made; 1 means no retry. Counts transient
                retries and model-not-loaded waits.
            message_count: Number of messages in the request payload (for
                embeddings, the number of texts).
            tool_count: Number of tool schemas in the request payload (0 for
                embeddings).
            lease_wait_ms: Milliseconds the call waited for a context lease
                before it was sent (PRD §3.13.10); 0.0 for a leased call that
                did not wait, None when the call took no lease (unkeyed,
                embedding, or a provider with no ``heads``); for a call that
                shutdown failed while waiting, the time it waited.
        """


class LLMPlugin(CorvidaePlugin):
    """Plugin that owns LLM client instances and their lifecycle."""

    hookspecs = LLMSpec
    depends_on = frozenset()
    optional_depends_on = frozenset({"agent", "config_watcher"})
    reloadable_keys = ("llm.latency_classes", "agent.latency_class")

    def __init__(self, pm=None) -> None:
        if pm is not None:
            self.pm = pm
        # profile -> LLMClient; populated in on_start, one per resolved profile
        self._clients: dict[str, LLMClient] = {}
        # the parsed llm: section; None until on_start
        self._config: LLMConfig | None = None
        # stage -> kind; collected from register_llm_stages in on_start
        self._stages: dict[str, str] = {}
        # The lease manager; None until on_start finds a chat-used provider
        # that declares heads (#364).
        self.leases: lease.LeaseManager | None = None
        # llm.latency_classes as last loaded; replaced on reload.
        self._latency_classes: dict[str, float] = {}
        # (transport, class) pairs already reported as undefined.
        self._undefined_classes: set[tuple[str, str]] = set()
        # Metric emissions in flight, kept referenced until they finish.
        self._emitting: set[asyncio.Task] = set()

    @hookimpl
    async def on_start(self, config: dict) -> None:
        # Collect stages first so the table doesn't depend on a client starting.
        if getattr(self, "pm", None) is not None:
            self.pm.hook.register_llm_stages(stages=self._stages)

        # Parse and check the llm: section before creating any client.
        self._config = parse_llm_config(config.get("llm"))
        check_stage_map(self._config, self._stages)
        self._latency_classes = self._config.latency_classes

        # One client per resolved profile.
        for profile, cfg in self._config.profiles.items():
            client = self._create_client(cfg, profile=profile)
            await client.start()
            self._clients[profile] = client

        # Leases: a manager only when a chat-used provider declares heads.
        self._start_leases()

        # R8: one line per provider; heads on an embedding-only provider is inert.
        for pname in sorted(self._config.providers):
            heads = self._config.providers[pname].get("heads")
            users = sorted(
                n for n, c in self._config.profiles.items() if c["provider"] == pname
            )
            logger.info(
                "llm provider %s: %s, heads %s, profiles %s",
                pname, self._config.providers[pname]["base_url"],
                "unbounded" if heads is None else heads,
                ", ".join(users) or "(none)",
            )
            if heads is not None and users and all(
                self._config.profiles[n]["kind"] == "embedding" for n in users
            ):
                logger.warning(
                    "llm.providers.%s.heads has no effect: only embedding "
                    "profiles use it, and embedding calls take no lease",
                    pname,
                )

        # R5: report each kind that has no default and still has stages
        # that fall back to it.
        for kind in sorted(KINDS - self._config.defaults.keys()):
            unmapped = sorted(
                stage for stage, stage_kind in self._stages.items()
                if stage_kind == kind and stage not in self._config.stages
            )
            if unmapped:
                logger.warning(
                    "no default %s profile; unmapped stages %s have no client "
                    "and degrade (set llm.defaults.%s or define llm.profiles.%s)",
                    kind, ", ".join(unmapped), kind, FALLBACK_DEFAULTS[kind],
                )

        # R5: where each stage's traffic goes, in one line.
        logger.info(
            "llm stages resolved: %s",
            ", ".join(
                f"{stage}→{self.resolve_profile(stage) or '(none)'}"
                for stage in sorted(self._stages)
            ),
        )

    def _start_leases(self) -> None:
        """Build the lease manager, and hand each chat client of a
        bounded provider its table. Does nothing with no bounded chat provider."""
        assert self._config is not None
        heads = {
            pname: block["heads"]
            for pname, block in self._config.providers.items()
            if block.get("heads") is not None
            and any(
                cfg["provider"] == pname and cfg["kind"] == "chat"
                for cfg in self._config.profiles.values()
            )
        }
        if not heads:
            return
        # The kernel clock's monotonic time when one is registered.
        pm = getattr(self, "pm", None)
        clock = pm.get_plugin("clock") if pm is not None else None
        manager = lease.LeaseManager(
            heads,
            monotonic=clock.monotonic if clock is not None else time.monotonic,
            emit=self._emit_metric if pm is not None else None,
            bound_for=self.latency_bound,
        )
        for profile, cfg in self._config.profiles.items():
            if cfg["kind"] == "chat" and cfg["provider"] in heads:
                self._clients[profile].leases = manager.provider(cfg["provider"])
        self.leases = manager

    def latency_bound(self, key: str, attribution: dict) -> float | None:
        """Seconds the lease key's waiting work may wait before it goes
        ahead of the FIFO; None for no bound.

        A channel's class is its own, else its most specific transport-wide
        entry's, else its transport's if that class is defined, else
        ``agent.latency_class``. A key that is no registered channel's id has
        the class its lease scope named, carried in the waiting call's
        ``attribution``, and no bound when the scope named none or the class
        is not defined.
        """
        registry = self.pm.get_plugin("registry")
        channel = registry.get(key)
        if channel is None:
            return self._latency_classes.get(attribution.get(LATENCY_CLASS_FIELD))
        name = channel.config.latency_class
        if name is None:
            # Wide entries are ordered least specific first.
            for entry in reversed(channel.wide_entries):
                if entry.config.latency_class is not None:
                    name = entry.config.latency_class
                    break
        if name is None:
            facts = owning_transport(self.pm, channel)
            if facts is not None and facts.latency_class is not None:
                if facts.latency_class in self._latency_classes:
                    name = facts.latency_class
                else:
                    self._report_undefined_class(facts.transport, facts.latency_class)
        if name is None:
            name = registry.agent_defaults.get("latency_class")
        if name is None or name == "none":
            return None
        return self._latency_classes.get(name)

    def _report_undefined_class(self, transport: str, name: str) -> None:
        """Log, once, a transport's declared class that the operator lacks."""
        # Informational and removable: nothing reads this line, and the bound
        # resolves the same without it. It is logged at first use, not at
        # startup, because listing the loaded transports at startup would need
        # a kernel helper.
        if (transport, name) in self._undefined_classes:
            return
        self._undefined_classes.add((transport, name))
        logger.info(
            "transport %s declares latency class %r, which is not defined, so its "
            "channels fall through to agent.latency_class; to give them their own bound, add "
            "llm.latency_classes.%s to agent.yaml",
            transport, name, name,
        )

    def _emit_metric(self, name: str, value: float, tags: dict[str, str]) -> None:
        """Schedule one lease event on on_metrics (called from sync code)."""
        task = asyncio.get_running_loop().create_task(
            self._send_metric(name, value, tags)
        )
        self._emitting.add(task)
        task.add_done_callback(self._emitting.discard)

    async def _send_metric(self, name: str, value: float, tags: dict[str, str]) -> None:
        """Fire on_metrics. A consumer's failure is logged by PolicyAHook, which
        is what fail-soft means here (#1094, #1097)."""
        await self.pm.ahook.on_metrics(name=name, value=value, tags=tags)

    @hookimpl
    async def on_stop(self) -> None:
        # Fail waiting calls first so none hangs on a client about to close;
        # close() is safe to call twice.
        if self.leases is not None:
            self.leases.close()
        # Let the shutdown lease.release events reach on_metrics before stopping.
        if self._emitting:
            await asyncio.gather(*self._emitting)
        for client in self._clients.values():
            await client.stop()

    @hookimpl
    async def on_config_watcher_reloaded(self, config: dict) -> None:
        """Apply llm.latency_classes; warn when anything else under llm: changed.

        No client is swapped: profiles, llm.stages and llm.defaults are read
        at startup.
        """
        parsed = parse_llm_config(config.get("llm"))
        self._latency_classes = parsed.latency_classes
        assert self._config is not None
        if replace(parsed, latency_classes={}) != replace(self._config, latency_classes={}):
            logger.warning(
                "llm config changed; LLM providers, profiles, llm.stages and llm.defaults "
                "apply on restart"
            )

    @hookimpl(trylast=True)
    async def resolve_agent_turn_error(self, channel, error: Exception) -> str | None:
        """Explain LLM failures instead of falling back to the generic text.

        Covers an unloaded backend model (a llama-server router with
        --no-models-autoload rejects requests for an unloaded model, GitHub
        issue #55), HTTP rejections that name the status and any actionable
        cause (bad key, quota, wrong endpoint), and connection/timeout
        failures that point at the configured endpoint.

        trylast so another plugin's message takes precedence, and defers with
        None for errors this plugin cannot explain.
        """
        # Unloaded model first: its 400 body also matches the HTTP branch.
        if is_model_not_loaded(error):
            return (
                f"The model `{error.model}` isn't loaded on the LLM server "
                "(another model may be swapped in). Load it and send your "
                "message again."
            )
        # Provider returned a non-2xx response: name the status and hint.
        if isinstance(error, LLMHTTPError):
            hint = _HTTP_STATUS_HINTS.get(
                error.status, "the provider rejected the request"
            )
            message = f"LLM request failed with HTTP {error.status}: {hint}."
            if error.body:
                message += f" Provider said: {_one_line(error.body)}"
            return message
        # Never reached the provider: point at the endpoint configuration.
        if isinstance(error, asyncio.TimeoutError):
            return (
                "The LLM request timed out. Check llm.providers.<provider>.timeout and the "
                "endpoint's load; the full error is in the log."
            )
        if isinstance(error, aiohttp.ClientConnectionError):
            return (
                "Could not reach the LLM endpoint — check llm.providers.<provider>.base_url "
                "and that the server is running. The full error is in the log."
            )
        return None

    def resolve_profile(self, stage: str | None = None) -> str | None:
        """The profile ``stage`` resolves to, or None when it has no client.

        ``stage=None`` is a foreground turn. A registered stage resolves to the
        profile llm.stages maps it to, else to its kind's default profile;
        any other name raises ValueError.
        """
        if stage is None:
            kind = "chat"
        elif stage in self._stages:
            kind = self._stages[stage]
        else:
            raise ValueError(
                f"unregistered llm stage {stage!r}; registered stages: "
                f"{', '.join(sorted(self._stages)) or '(none)'}"
            )
        # Before on_start nothing is resolved.
        if self._config is None:
            return None
        profile = self._config.profile_for(stage, kind)
        return profile if profile in self._clients else None

    def get_client(self, stage: str | None = None) -> LLMClient | None:
        """Return the client for ``stage`` (None for foreground turns).

        None when the stage has no profile (including foreground turns before
        on_start). An unregistered stage raises ValueError.
        """
        profile = self.resolve_profile(stage)
        return self._clients[profile] if profile is not None else None

    def client_for_profile(self, profile: str) -> LLMClient | None:
        """The running chat client for a profile named directly, or None.

        Stage-based lookup maps through llm.stages; a channel config names
        a profile directly, so the caller needs the profile-keyed surface.
        Clients are built at startup, so a reload can name a profile that was
        added since, or that was an embedding profile then. Both return None,
        and the turn path warns and falls back to the default chat
        profile.
        """
        client = self._clients.get(profile)
        if client is None or self._config.profiles[profile]["kind"] != "chat":
            return None
        return client

    def profile_config(self, stage: str | None = None) -> dict:
        """The resolved settings of ``stage``'s profile, or {} when it has
        none. Read-only: the dict is the plugin's own."""
        profile = self.resolve_profile(stage)
        return self._config.profiles[profile] if profile is not None else {}

    def resolve_provider(self, stage: str | None = None) -> str | None:
        """The name of the provider ``stage`` resolves to, or None when it
        has no profile."""
        return self.profile_config(stage).get("provider")

    def provider_config(self, name: str) -> dict:
        """The provider block ``name`` (heads included), or {} when unknown
        or before on_start. Read-only: the dict is the plugin's own."""
        if self._config is None:
            return {}
        return self._config.providers.get(name, {})

    def _create_client(self, cfg: dict, profile: str = "main") -> LLMClient:
        """Construct an LLMClient from config and inject its hook observer.

        The observer bridges client callbacks to on_llm_request/on_llm_response
        with the given profile. Injection is skipped when pm is unavailable
        (e.g. a plugin constructed bare in tests). Profile-specific keys that
        LLMClient does not take (embedding's ``dimensions``) are consumed
        here, not passed through.
        """
        # Resolve ${VAR} in api_key from the environment. The resolved key
        # lives only on the client, never in the parsed config, so reload
        # comparison and logs see the raw reference.
        api_key = cfg.get("api_key")
        if isinstance(api_key, str):
            try:
                api_key = expand_env_refs(api_key)
            except EnvRefError as exc:
                where = f"llm.providers.{cfg.get('provider', profile)}.api_key"
                if exc.reason == "multiline":
                    raise ValueError(
                        f"{where} references ${{{exc.var}}}, whose value "
                        f"contains a newline or NUL (often a trailing "
                        f"newline); fix {exc.var} in the daemon's environment "
                        "and restart."
                    ) from None
                raise ValueError(
                    f"{where} references ${{{exc.var}}}, which is not set in "
                    f"the daemon's environment; set {exc.var} in the "
                    "environment corvidae runs in and restart."
                ) from None
        # The wait is a constant now; a config that still sets the old key
        # fails startup here rather than being ignored (#956).
        _refuse_removed_wait_key(cfg, cfg.get("provider", profile))
        client = LLMClient(
            base_url=cfg["base_url"],
            model=cfg["model"],
            api_key=api_key,
            extra_body=cfg.get("extra_body"),
            max_retries=cfg.get("max_retries", 3),
            retry_base_delay=cfg.get("retry_base_delay", 2.0),
            retry_max_delay=cfg.get("retry_max_delay", 60.0),
            timeout=cfg.get("timeout"),
            document_prefix=cfg.get("document_prefix", ""),
            query_prefix=cfg.get("query_prefix", ""),
            model_not_loaded_wait=MODEL_NOT_LOADED_WAIT,
            raw_reasoning=_raw_reasoning(cfg, profile),
            reasoning_reopened=_reasoning_reopened(cfg, profile),
        )
        pm = getattr(self, "pm", None)
        if pm is not None:
            client.observer = _HookObserver(pm, profile, cfg["model"])
        return client
