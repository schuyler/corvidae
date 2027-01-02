# Corvidae Configuration Reference

Corvidae is configured via a single YAML file, `agent.yaml`, passed to the daemon at startup. The full parsed dict is available to every plugin via the `on_start(config: dict)` hook.

The key `_base_dir` (a `pathlib.Path`) is set by `Runtime.start()` (`runtime.py`) alongside the parsed config. It points to the directory containing `agent.yaml` and is used to resolve relative file paths (e.g., `system_prompt` file lists). The daemon also keeps its fence key there, in `provenance.key` (32 random bytes, created mode 0600 on first start; see [threat-model.md](threat-model.md)); keep the file across restarts so fences stay stable.

Two example configs ship at the repo root: `agent.yaml.example` (every built-in plugin, most keys commented with their default) and `agent.minimal.yaml.example` (the core agent loop only — long-term memory, appraisal, and critique disabled via `plugins.disabled`; see the `plugins` section below).

## Minimal example

```yaml
llm:
  providers:
    main:
      base_url: http://localhost:8080
  profiles:
    main:
      model: my-model

daemon:
  session_db: sessions.db
  max_task_workers: 4
  completed_task_buffer: 100

agent:
  system_prompt: "You are a helpful assistant."
  max_context_tokens: 24000
  max_turns: 10
  compaction_threshold: 0.8
  compaction_retention: 0.5
  min_messages_to_compact: 5

tools:
  shell_timeout: 30
  web_fetch_timeout: 15
  web_max_response_bytes: 50000
  max_file_read_bytes: 1048576
  max_result_chars: 100000

irc:
  host: irc.libera.chat
  port: 6667
  nick: corvidae
  tls: false
  allow: []               # default-deny: nobody may drive the agent until set
  channels: []
  message_chunk_size: 400

channels:
  irc:#general:
    register_prompt: "This is #general; keep it brief."
    max_context_tokens: 16000
    max_turns: 10
```

---

## `plugins` — enabling and disabling plugins

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `plugins.disabled` | list of strings | `[]` | Entry-point plugin names to leave out. A disabled plugin is never imported or instantiated: the loader (`corvidae/plugin_loader.py`) drops it from the plan before anything loads. Names must match the entry-point name from `[project.entry-points.corvidae]` in `pyproject.toml` (e.g. `memory`, `funnel`, `held`, `appraisal`, `critique`, `trace`, `outcome_log`, `memory_tools`, `goals`, `silence`, `skills`, `subagent`, `mcp`, `cli`). Only entry-point plugins can be disabled this way — manually registered kernel objects (`registry`, `clock`, `spill`) cannot. A name that matches no installed plugin (a typo, the retired `core_tools`, or a cognition plugin on a base install) disables nothing and logs one `WARNING` at startup naming the value and the installed plugin names. A null `plugins:` or `disabled:` means nothing is disabled; any other non-list value (a bare string, say) or a non-string entry fails startup with a `Config error` naming the key and value. Disabling a plugin that others hard-depend on (`llm`, `persistence`, `trace`, `fork`, and `held`, which `funnel`, `critique` and `appraisal` depend on) stops startup at dependency validation, naming the dependent. Disabling `held` together with its dependents is allowed: the daemon starts and runs turns, memory and the recall sources contribute nothing, and a check's late refusal is dropped (the loop still announces it, to no one). Disabling `task` is allowed when `subagent`, `fork_self`, `appraisal` and `critique` are disabled with it: tool calls run without it, and startup stops at dependency validation, naming the dependent, if any of the four stays loaded. Disabling `outcome_log` alone is allowed: the trace records go unwritten, and `trace` logs one WARNING at startup naming the plugins that report them. |
| `plugins.replace` | mapping of strings | `{}` | Fill a bundled plugin's slot with another installed entry-point plugin: `replace: {llm: my_llm}` registers the plugin behind the `my_llm` entry point under the name `llm`, and the bundled `llm` plugin is never instantiated. Key is the slot (the bundled entry-point name), value is the target (an installed entry point, usually from your own distribution). Other plugins find it by the slot name (`get_dependency(pm, "llm", LLMPlugin)`); the target is not also registered under its own name, so a plugin that `depends_on` the target's entry-point name fails validation. The target class must subclass the slot's bundled class. Any entry-point plugin can be replaced, including `agent`, `persistence` and `tools`; the kernel objects `registry`, `clock` and `spill` cannot. Values name installed entry points only; an import path is refused, so a config edit cannot load code that was never installed. See [Replacing a bundled plugin](plugin-guide.md#replacing-a-bundled-plugin). `null` or `{}` means none. Each of these fails startup with a `Config error` naming the key and value: a value that is not a mapping of strings to strings; a slot or target that is no installed entry point (the message lists the installed names); a slot that is a kernel object; a slot or target also in `plugins.disabled`; a plugin replacing itself; a target that is itself a slot (no chains); one target named for two slots; a target that does not subclass the bundled class (the message names both classes). A target that fails to import or instantiate does not stop startup: the bundled plugin fills the slot and the loader logs one `ERROR` naming the slot, the target, the exception type and the remedy. If the bundled plugin fails too, the slot is skipped. The `"plugins loaded"` line carries `replaced` (slot to target) and `fallbacks` (slot to the target that failed); the restart plugin's boot notice lists both. Restart-only: editing it in a running daemon logs the restart-only warning and changes nothing. |

Any other key under `plugins:` stops startup with a `Config error` naming the key and the accepted keys (`disabled`, `replace`), so a typo cannot silently do nothing.

A plugin that fails to import or instantiate is skipped: the loader logs one `ERROR` naming the entry point, the exception type and the remedy (fix or reinstall its distribution, or add it to `plugins.disabled`; for a replaced slot, remove `plugins.replace.<slot>` as well, since disabling a slot that is still replaced is rejected), and startup continues without it. If the bundled class of a replaced slot fails to import, the slot is skipped without trying the target. An installed entry point whose name is a kernel object (`registry`, `clock`, `idle`, `spill`, `_seed_hooks`) stops startup with a `Config error`: the name is reserved. The exception is a skipped plugin that others hard-depend on (`llm`, `persistence`, `trace`, `fork`): startup still stops at dependency validation, as it does for a disabled one. The `restart` plugin's pre-flight fails when any plugin was skipped or any replacement fell back (one `pre-flight failed:` line on stderr naming them), so a restart that would boot a different plugin set than configured is refused.

`agent.minimal.yaml.example` disables `memory`, `memory_tools`, `funnel`, `appraisal`, `critique`, `trace`, `outcome_log`, `gates`, `silence`, `heartbeat` and `goals` — the cognition plugin set — leaving the core agent loop, multi-turn tool calling, compaction, and persistence/restart recovery intact. See the [Plugin Guide](plugin-guide.md#plugin-disable) for the hook-level mechanics.

A misspelled `disabled` entry is not an error: it disables nothing, the daemon starts normally with the plugin still loaded, and a `WARNING` names the entry and the installed plugin names (see the table above). To confirm a disable took effect, check the `"plugins loaded"` line the daemon logs at startup: it carries `loaded` (the plugins that actually registered) and `blocked` (this list, verbatim). A plugin you meant to disable that still shows up under `loaded` was not disabled.

---

## `llm` — LLM backend

`llm:` has exactly five sections, and any other key directly under `llm:` is a startup error:

- `llm.providers.<name>` is a **provider**: one endpoint plus its credentials and capacity. It holds `base_url`, `api_key`, `timeout`, the retry settings and `heads`.
- `llm.profiles.<name>` is a **profile**: what to ask a provider for. It holds the `model`, the `kind`, `extra_body` and the other request parameters, and is built into its own client. A profile uses the provider named by its `provider:` key, else `llm.defaults.provider`, else the provider named `main`.
- `llm.defaults` names the default profile of each kind, and the default provider.
- `llm.stages` maps a stage to a profile.
- `llm.latency_classes` names latency bounds for channels and for plugins' own queues. See [Latency classes](#latency-classes).

Each model-calling stage is registered by the plugin that owns it, with a kind (`chat` or `embedding`). A stage sends to the profile `llm.stages` maps it to; a stage the map doesn't name uses its kind's default profile, `llm.profiles.main` for chat and `llm.profiles.embedding` for embedding unless `llm.defaults` says otherwise. Foreground turns use the default chat profile unless their channel names one (`channels.<id>.profile`). There are no fallback chains. Only a default chat profile is required.

```yaml
llm:
  providers:
    main:                     # a provider: one endpoint plus its credentials and capacity
      base_url: http://host:8080/v1
      heads: 2                # optional: warm context heads; omitted means unbounded
    embedding:
      base_url: http://host:8081/v1
  profiles:
    main:                     # a profile; kind omitted means chat, provider omitted means main
      model: swift-1.5
      extra_body: {reasoning_effort: xhigh}
    forks:                    # a profile derived from main
      extends: main
      extra_body:
        reasoning_budget_tokens: 8192
    embedding:
      provider: embedding
      kind: embedding
      model: bge-m3
      dimensions: 1024
  defaults: {chat: main, embedding: embedding}   # optional; these are the fallbacks
  stages:                     # optional: stage -> profile
    compaction: forks
    consolidation: forks
```

**All of `llm:` except `llm.latency_classes` is read at startup. A change to any other part of it, `llm.providers.main` included, applies on restart; `llm.latency_classes` [reloads live](#latency-classes).** A reload that changes a restart-only part logs the usual per-key restart-only warning for each changed key, plus one summary, `llm config changed; LLM providers, profiles, llm.stages and llm.defaults apply on restart`, and keeps the running clients. A reload whose `llm:` section is malformed is refused whole, like any other bad section.

A provider key written on a profile, a profile key written on a provider, a key directly under `llm:` outside the five sections, an unknown provider name and a bad `heads` all fail startup, and a reload is refused. Each message names the key and the block it belongs in, and an unknown provider lists the defined ones.

### Provider keys (`llm.providers.<name>`)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `llm.providers.<name>.base_url` | string | — | Base URL for an OpenAI-compatible endpoint (Chat Completions, or `/embeddings` for an embedding profile). Required in every provider. The `main` provider is required only when a profile resolves to it. |
| `llm.providers.<name>.api_key` | string | `null` | API key for authentication, sent as `Authorization: Bearer <key>`. Omit if the backend does not require one. Either a literal key or a quoted `"${VAR}"` reference to an environment variable (see below). Give the bare key: a value such as `Bearer ${X}` would send "Bearer Bearer ...". |
| `llm.providers.<name>.heads` | integer | unbounded | The warm context heads the operator declares for this server: on llama-server, its slots plus the prefixes `--cache-ram` holds (PRD §3.13.2). A positive integer; zero, a negative number, a float, a boolean or a string fails startup. Omitted means unbounded: every call goes out at once and the server's own queue orders them, as before. With `heads` set, each keyed chat call (one inside a `lease_scope`, which every built-in caller opens) waits until its queue (a channel, a subagent run, a plugin's upkeep) holds one of the provider's heads; a queue keeps its head across calls while no other queue waits and gives it up at its next call boundary when one does, first come, first served except for a queue past its [latency bound](#latency-classes) (PRD §3.13.3–5). Set `timeout` on a provider with `heads`: a call that never returns holds its head, and every other queue waits behind it. A `heads` on a provider used only by embedding profiles logs a warning at startup, because embedding calls take no lease. |
| `llm.providers.<name>.max_retries` | integer | `3` | Maximum retry attempts on transient HTTP errors (429, 500, 502, 503, 504) and connection failures. Set to 0 to disable retries. After they run out, the turn sends the error reply and then retries itself (5 s doubling to 60 s) until the backend answers. |
| `llm.providers.<name>.retry_base_delay` | float | `2.0` | Base delay in seconds for exponential backoff between retry attempts. |
| `llm.providers.<name>.retry_max_delay` | float | `60.0` | Maximum delay cap in seconds for exponential backoff. |
| `llm.providers.<name>.timeout` | float | `null` | Total HTTP timeout in seconds per LLM request. `null` means no timeout: the request waits as long as the server takes, and a connect to a host that drops packets waits until the OS gives up. |

### Profile keys (`llm.profiles.<name>`)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `llm.profiles.<name>.provider` | string | `llm.defaults.provider`, else `main` | The provider this profile sends to. Must name a defined provider; startup fails otherwise, listing the defined ones. A profile with no `provider:` and no `llm.defaults.provider` and no provider named `main` fails startup naming the profile. |
| `llm.profiles.<name>.model` | string | — | Model identifier sent in each request. Required in every profile. For an embedding profile it is recorded in `embedding_meta`; changing it against an existing store logs an ERROR and disables embedding. Config revert is the only remediation. |
| `llm.profiles.<name>.kind` | `chat` \| `embedding` | `chat` | What the profile serves. A chat profile takes chat stages and foreground turns; an embedding profile takes the `embedding` stage and needs `dimensions`. An omitted `kind` means `chat`, applied after `extends` is merged, so a child of an embedding profile stays one. Any other value fails startup. |
| `llm.profiles.<name>.extends` | string | — | Name of another profile to build on. See [Derived profiles](#derived-profiles-extends). Consumed by corvidae; never sent to the endpoint. |
| `llm.profiles.<name>.extra_body` | mapping | `null` | Provider-specific fields merged into the request body. On llama.cpp, `reasoning_format: none` returns the reply's reasoning inline, for `raw_reasoning`. This is where a stage's reasoning budget (`reasoning_budget_tokens`) or token cap (`max_tokens`) goes. Corvidae passes the keys through without interpreting them. Where a channel's `set_settings` override and a fork's profile set the same key, the profile wins on a fork (see [`agent.forks`](#agentforks--background-processes-as-forks)); on a foreground turn the override wins. Pinning a llama-server slot with `extra_body.id_slot` works against the lease scheduler (PRD §3.13): it sends two requests to one slot behind the scheduler's back, and is operator error. |
| `llm.profiles.<name>.raw_reasoning` | boolean | `false` | The endpoint returns reasoning inline in `content`, closed by `</think>` (llama.cpp with `extra_body.reasoning_format: none`). Corvidae splits it into `reasoning_content` itself and treats a reply with no `</think>` as cut off mid-reasoning: the turn is re-run once, then reported as failed (#355). A call that sends `response_format` (a fork or background stage's JSON schema) runs in the server's parsed mode instead: `reasoning_format` is dropped from that request and its reply is not split, so it gets no cut-off detection (#360). shortcut: this relies on the server's own default being a parsed mode; a llama-server started with `--reasoning-format none` still rejects schema calls; upgrade to an explicit per-call override if such a deployment appears. shortcut: set it only where the chat template forces thinking open; otherwise every non-reasoning reply reads as cut off. Upgrade when a per-reply signal replaces the template assumption. |
| `llm.profiles.<name>.reasoning_reopened` | string | `truncate` | What happens to a final reply that reopens reasoning after its answer: a second `<think>`, or a stray `</think>`, after the first `</think>` (#348). Needs `raw_reasoning`: in parsed mode the client sees no tags to check. Either way the client cuts the reply at that tag, so the user never sees the text after it, and logs a warning with the channel and the full raw completion. `truncate` sends and stores the text before the tag. `rerun` throws the cut reply away and regenerates once with the same messages; if that reply reopens too, its cut text is used. A stray `</think>` has no start marker, so the second block's text before the tag survives the cut. Only the foreground turn loop reruns; forks, subagents and background stages always truncate. Schema calls (`response_format`) aren't split, so they aren't checked. An invalid value is logged as a warning and read as `truncate`; it never stops startup. Applies on restart. |
| `llm.profiles.<name>.dimensions` | integer | — | **Required for an embedding profile** (any profile with `kind: embedding`, not only one named `embedding`). Fixed vector dimension of the embedding model; the `memory_vec` table schema depends on it. Validated at startup. |
| `llm.profiles.<name>.document_prefix` | string | `""` | String prepended to every text when embedding stored content (`kind="document"`). Recorded in `embedding_meta`; changing it against an existing store logs an ERROR and disables embedding. Config revert is the only remediation. Trailing space is the operator's responsibility (match the model card). |
| `llm.profiles.<name>.query_prefix` | string | `""` | String prepended to every text when embedding a retrieval query (`kind="query"`). See `document_prefix` for mismatch semantics. |

`dimensions`, `document_prefix` and `query_prefix` are embedding-only. An embedding profile must set `kind: embedding`: without it the block is a chat profile, and startup fails if it is the default embedding profile by name.

### Defaults and stages

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `llm.defaults.chat`, `llm.defaults.embedding` | string | `main`, `embedding` | The default profile for each kind: what foreground turns and any unmapped stage of that kind use, unless a channel names a profile of its own (`channels.<id>.profile`). Each must name a defined profile of that kind. A kind may have no default (no `llm.profiles.embedding` and no `llm.defaults.embedding`: memory degrades to keyword search unless `llm.stages.embedding` maps the stage); a chat default is required, so `defaults.chat: foo` with no `llm.profiles.main` boots and sends foreground turns to `foo`. |
| `llm.defaults.provider` | string | — | The provider a profile with no `provider:` uses. Must name a defined provider. Omitted, such a profile uses the provider named `main`. Any key under `defaults` other than `chat`, `embedding` and `provider` fails startup. |
| `llm.stages.<stage>` | string | — | The profile `<stage>` sends to. See [Stages](#stages). |

**API key from the environment.** Quote the reference so YAML keeps it as text: `api_key: "${OPENAI_API_KEY}"`. The variable is read from the environment the daemon runs in, so a tracked `agent.yaml` holds no secret. This works for every provider, `main` included, and uses the same `${VAR}` expansion as MCP `headers`. A literal key still works; a value with no `${NAME}` (including one containing a bare `$`) is used as is. If the variable is unset, empty or contains a newline or NUL (often a trailing newline), startup fails with an error naming `llm.providers.<name>.api_key` and the variable; set it in the environment corvidae runs in and restart. The key's value is never logged or put in an error or a reply. To pick up a changed environment, restart. A reload doesn't rebuild clients, so a changed variable or a newly referenced one is picked up only on restart.

**Remote providers.** Every provider is an OpenAI-compatible endpoint, so any of them can be a hosted one. Whatever its profiles are sent then leaves the host, so a hosted provider's `base_url` is where conversation content goes. A profile receives the foreground turns of every channel that names it (`channels.<id>.profile`), those of every channel that names none if it is the default chat profile, and everything the stages mapped to it send (see [Stages](#stages)): the agent's rendered view (the system prompt, CONTEXT blocks, tool calls and results, up to the channel's budget; compaction's fallback sends the uncapped prefix), the importance prior, subagent turns, memory embedding, retrieval and retention. Conversation content is in all of these inputs. Every stage `llm.stages` doesn't map goes to its kind's default profile, so with no `llm.stages` entries the default chat profile gets all of the chat stages and the default embedding profile gets the embedding stage. See `threat-model.md` finding 12. Hosted endpoints give no latency guarantee, so set `llm.providers.<name>.timeout` generously.

At startup `LLMPlugin` logs one INFO line per provider, for example `llm provider main: http://host:8080/v1, heads 2, profiles forks, main` (`heads unbounded` when unset), so you can see which profiles share a server. At startup `LLMPlugin` logs where every registered stage resolves, for example `llm stages resolved: appraisal→main, compaction→main, consolidation→main, critique→main, embedding→embedding, rubric→main, subagent→main`. A stage with no profile (its kind has no default and the map doesn't name it) shows `→(none)`.

Retry behavior applies to transient status codes (429, 500, 502, 503, 504) and connection errors. The `Retry-After` header (429 responses) is honored when present; otherwise exponential backoff is used. Retries do not apply to client errors (4xx) other than 429.

### Derived profiles (`extends`)

`extends: <profile>` lays the block over the named profile, so a derived profile states only what differs. The merge:

- Mappings merge recursively: a child's `extra_body.reasoning_budget_tokens` adds to the base's `extra_body`, keeping its other keys.
- Lists and scalars replace.
- A child's `null` deletes the inherited key. With `extends: main` and `extra_body: {reasoning_effort: null}`, the derived profile has no `reasoning_effort`.
- Chains resolve root first. `kind` is an ordinary key, so a child inherits its base's.

`extends` applies to profiles only; a provider has no base to extend. Every resolved profile needs `model` and a provider with a `base_url` after the merge (a base block that exists only to be extended is not supported), and an embedding profile needs `dimensions`. Startup fails, and a reload is refused, on an unknown base, an `extends` cycle, an unknown `kind`, a missing `model`, `dimensions` or provider `base_url`, a non-mapping profile, an unknown or wrong-kind `defaults` entry, no default chat profile, a `defaults` or `stages` value that isn't a profile name (a list or mapping), or a `stages` entry naming a missing profile. Each message names the key (`llm.profiles.forks.extends names unknown profile 'mian'; defined profiles: embedding, forks, main`).

A change to a base is a change to every profile that extends it, but only at the next restart.

### Stages

| Stage | Kind | What it sends |
|-------|------|---------------|
| `compaction` | chat | The summary fork, and the view call when the fork misses. |
| `subagent` | chat | A subagent's turns. |
| `fork_self` | chat | The `fork_self` tool's turns. |
| `consolidation` | chat | The consolidation fork, and the catch-up view call for a range that left the window. |
| `rubric` | chat | The importance prior's call. |
| `appraisal` | chat | The appraisal forks: stage 2 and the before-send scoring. |
| `critique` | chat | Each stylistic lens and the provenance check. |
| `embedding` | embedding | Memory embedding, retrieval and retention. |
| `vision` | chat | `view_image`'s image analysis call (vision extra). |

Every call a stage makes goes to its profile, on every path: fork, view call, windowless call and subagent. A fork renders what it renders without the map; only its endpoint, model and `extra_body` come from the stage's profile. `usage_log` and the metrics name the stage's profile on every call, forks included.

The `consolidation`, `rubric`, `appraisal`, `critique` and `embedding` stages belong to the cognition extra; without it only `compaction`, `subagent` and `fork_self` exist.

An `llm.stages` entry naming a profile that doesn't exist, or one of the wrong kind (a chat stage mapped to an embedding profile), fails startup. An entry naming no registered stage logs a warning and is ignored: a disabled plugin's stage is expected there, and so is a typo, so check the warning. If a kind has no default profile and some stage of that kind is unmapped, startup logs a warning naming those stages, which then have no client and degrade.

Keeping a fork's cached prefix is the operator's job. A stage mapped to another endpoint or model sends a cold prefill, and a profile that sets a template-visible key (such as `reasoning_effort`) differently from main's also misses. Derive the stage's profile from `main` with `extends` and set only sampler-side keys to keep it. #440 reports misses.

### Latency classes

A latency class is a named bound, in seconds, on how long a queue's call may wait for a context head before it goes ahead of the queue (#365):

```yaml
llm:
  latency_classes:            # class name -> bound in seconds
    interactive: 10           # replaces the shipped 5
    slow: 300                 # added beside the three shipped classes
agent:
  latency_class: conversational
channels:
  irc:#lex:
    latency_class: none       # no bound for this channel
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `llm.latency_classes` | mapping of class name to number (seconds) | `interactive: 5`, `conversational: 60`, `background: 600` | The classes a channel can be assigned to and a plugin's own queue can name. The classes written here are merged over the shipped three, name by name: a class with a shipped name replaces that bound, and any other name is added beside them. Each name is a string other than `none`; each bound is a number above zero. Anything else fails startup as `Config error` and refuses a reload; the message names the key, with the rejected name or bound, or the type given when `latency_classes` is not a mapping. |
| `channels.<id>.latency_class` | string | the transport's class, else `agent.latency_class` | This channel's class, or `none`. A YAML `null` means unset and falls through to the next source; only the string `none` opts out. Works on exact and [transport-wide entries](#transport-wide-entries). |
| `agent.latency_class` | string | unset | The class of every channel that gets none from a `channels` entry or its transport, or `none`. It also applies to channels no transport owns, such as the heartbeat's `internal:heartbeat`; `channels.internal:heartbeat.latency_class: none` opts that channel out. |

A bound matters only on a provider that declares [`heads`](#provider-keys-llmprovidersname). When a head comes free, a waiting channel that has waited at least its bound is granted it ahead of the FIFO; among several, the one furthest past its bound goes first. With none past its bound, heads go first come, first served, and a waiting channel with a bound it has not yet passed keeps its FIFO place. A fork runs under its channel's lease key, so it has the channel's bound. Work whose lease key is no channel takes the class its plugin names for it: a subagent run and a memory consolidation run name `background`. `background` ships at 600 seconds; define a class of that name to change it. A `channels` entry or `agent.latency_class` cannot change such work's class.

A bound is not a maximum wait. A call in flight is never cut, so an overdue channel gets a head at a call boundary, and it may wait there behind channels further past their own bounds.

A channel's class is the first of these that is set:

1. its exact entry's `latency_class`;
2. the matching transport-wide entries', most specific first;
3. the class its transport declares, if `llm.latency_classes` defines it;
4. `agent.latency_class`.

`none` at any of these means no bound and stops the search: it is how to opt a channel out of a transport's class or the agent default. `none` cannot be a class name.

| Transport | Declared class |
|---|---|
| Web, ACP, CLI | `interactive` |
| IRC, Signal, Discord, Zulip, WhatsApp | `conversational` |

Both declared classes ship with a bound, `interactive` 5 seconds and `conversational` 60, so with no `llm.latency_classes` every channel of a bundled transport has one. A third class, `background`, ships at 600 seconds for subagent and consolidation runs. To change a shipped bound, define a class of that name; a shipped class cannot be removed, so to leave a channel or a whole transport unbounded, set `latency_class: none` on its entry or its [transport-wide entry](#transport-wide-entries). A transport that is not bundled may declare a name that is not defined. That name is skipped, so the channel gets `agent.latency_class`, and no bound if that is unset. It is logged at INFO, naming the transport, the class and the key to add, once per transport and class: the first time a waiting call from one of that transport's channels is considered for a head, on a provider with `heads`.

A `latency_class` in a `channels` entry or in `agent` that names an undefined class fails startup and refuses a reload. The message names the key, the value and the defined classes.

A reload applies a changed bound, a changed `latency_class` on an exact or transport-wide entry, and a changed `agent.latency_class` at the next grant, with no restart. A change to `llm.latency_classes` or `agent.latency_class` logs no restart-only warning; for a changed `latency_class` under `channels`, the config watcher still logs its restart-only line although the class applies at the next grant (#1534). Removing a whole exact entry is the exception: a registered channel keeps the class it had until restart, and has no bound if that class was removed too. The class is set by config only: `set_settings` cannot change it.

Keep channels with untrusted participants on a loose class or `none`: a channel with a tight bound goes ahead of other channels' waiting work, so whoever can flood it can delay them. See [threat-model.md](threat-model.md).

---

## `daemon` — daemon-level settings

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `daemon.session_db` | string | `sessions.db` | Path to the SQLite database file for conversation history. Relative paths are resolved against `_base_dir`, the directory holding `agent.yaml`. `:memory:` is refused at startup (`Config error: daemon.session_db is ':memory:' ...`) because the daemon opens the file more than once (a writer and read-only readers), and separate connections cannot share a private in-memory database; use a file path. |
| `daemon.max_concurrent_tool_calls` | integer | `4` | Tool calls the agent loop runs at once, across all channels. A call over the bound waits for a slot and is never refused. A call holds its slot from when it starts until its result is on the channel's queue, so a slow tool delays other channels' calls once the slots are taken. Accepted values: a whole number of at least 1. Anything else (`0`, a negative number, a float, a boolean, a string, `null`) stops startup with `Config error: daemon.max_concurrent_tool_calls: got <value>; expected a whole number of at least 1 (default 4) — check agent.yaml`. Restart to apply; a reload that changes it logs the restart-only warning. Background tasks are bounded by `daemon.max_task_workers`, not by this key. |
| `daemon.max_task_workers` | integer | `4` | Number of background tasks that run at once in `TaskQueue`: `subagent` and `fork_self` runs, and appraisal's and critique's silent tasks. Tool calls are bounded by `daemon.max_concurrent_tool_calls`. |
| `daemon.completed_task_buffer` | integer | `100` | Number of completed task records retained in memory for `task_status` output. |
| `daemon.task_results_path` | string | — | Path of the task-results JSONL file. When set, `TaskQueue` appends one JSON line (`{"ts", "task_id", "channel", "description", "result"}`) per completion (success or failure), and the `task_result` tool retrieves a stored result by task id — results survive deque eviction and daemon restarts. Relative paths are resolved against `_base_dir`. Omit to disable persistence (deque-only, the historical behavior). |
| `daemon.sqlite_journal_mode` | string | `wal` | SQLite journal mode for the session database. Allowed values: `delete`, `truncate`, `persist`, `memory`, `wal`, `off`. Read by `PersistencePlugin`. Keep `wal`: in any other mode an unexhausted reader cursor holds a lock that can block the writer's `COMMIT` for up to its `busy_timeout` (`daemon.sqlite_busy_timeout_ms`), longer than the default 5 s write deadline, so the write fails or, more often, is revoked; a revocation's ERROR names the writing plugin rather than the reader. SQLite's busy wait ignores the revoker's interrupt, so the revocation itself waits out the whole `busy_timeout`, holding the route meanwhile. WAL readers never block the writer. |
| `daemon.sqlite_busy_timeout_ms` | integer | `30000` | Milliseconds the session write route's writer waits for another writer's lock before giving up: SQLite's `busy_timeout` on the one in-daemon write connection to the session database, set before the journal mode and schema. In-daemon writes queue on the route and never contend, so this is how long a unit's `BEGIN` waits for an out-of-process writer such as an offline CLI; the wait is not charged to the unit's deadline, and every write queued behind that unit, conversation persistence included, waits with it. A unit that gives up fails with the SQLite error and is not queued. The markdown-recall index applies the same value to its own `index.db`. Accepted values: an integer from 1 to 600000; anything else logs a WARNING and uses 30000. Read by `PersistencePlugin`. |
| `daemon.jsonl_log_dir` | string | — | Directory for per-channel JSONL conversation logs. When set, `JsonlLogPlugin` appends one JSON line per message written to the conversation log to `<dir>/<channel_id>.jsonl`; with the persistence plugin disabled nothing is recorded. Relative paths are resolved against `_base_dir`. Omit to disable JSONL logging. Each file is capped by `logging.jsonl.*`. |
| `daemon.metrics_jsonl` | string | — | Path of the metrics event log. When set, `MetricsJsonlPlugin` appends one JSON line (`{"ts", "name", "value", "tags"}`) per `on_metrics` event. Relative paths are resolved against `_base_dir`. Omit to disable the metrics JSONL sink. |
| `daemon.idle_interval` | number | `30` | Seconds between the agent loop's idle checks. Each time it elapses, if no channel has an item queued or in flight, the loop fires `on_idle` (tool calls and background tasks may still be running; a plugin that must not act while they run checks `Agent.waiting_work()`, which counts items and tool calls, not background tasks), and the plugins that act on quiet (memory consolidation and retention, the heartbeat, cache warming, markdown recall's reconcile) decide whether to act. So each of their periods is reached up to one interval late, and markdown recall reconciles once per interval while nothing has work. Must be a positive finite number; anything else (`0`, a negative number, `null`, a boolean, a string, NaN) fails startup with `daemon.idle_interval: got <value>; expected a positive number of seconds (default 30) — check agent.yaml`, and a reload carrying one is rejected. Restart to apply. |
| `daemon.shutdown_timeout` | number | `3` | Seconds the graceful shutdown phase (every plugin's `on_stop`, then the clock) may run. Past it the daemon logs a WARNING naming this key and exits 1. Also bounds the cleanup after a failed startup. Must be a number > 0 (booleans, `0`, `null` and non-finite values are rejected; a bad value fails startup naming the key and the value). Values under 3 can cut a plugin's own shutdown short: the MCP client and the web transport size theirs at this value less 0.5 s, so a slow stdio server or browser is cancelled and logged rather than spending the whole phase. The cognition plugins' outcome-write drain at stop is bounded by the same rule, and so is the forced path the web transport runs when its own bound fires — so a budget of 0.55 s or less leaves the web transport a 0.05 s bound or nothing at all (#851). Restart to apply. |
| `daemon.exit_timeout` | number or null | `5` | Seconds the process may take to exit after the graceful phase ends (or raises). A thread a plugin left running, such as an unclosed database connection, otherwise keeps the process alive forever. Past the bound the daemon logs a WARNING naming the threads still running and this key, then exits 1, so a supervisor sees an abnormal run. `0` or `null` disables the watchdog, for instance to attach a profiler to a hung process. Must be a number >= 0 or null; a bad value fails startup naming the key and the value. The worst case after SIGTERM is `shutdown_timeout + exit_timeout`; very small values are for tests. Applies to `corvidae serve`, `cli` and `acp`, to a failed `start()` (a plugin that leaked a thread before raising), and to the restart tool's pre-flight, on success and on failure, which names the survivor on stderr and refuses the restart rather than let the daemon leak it (#757). Restart to apply. |
| `daemon.config_poll_interval` | float | `2.0` | Seconds between `agent.yaml` mtime checks by `ConfigWatcherPlugin`. |
| `daemon.notification_spill_dir` | string | `state/notification-spill` | Directory where the full text of a cut notification or tool result is written, one file per item, mode 0600. Despite the `notification_` prefix, all three `notification_spill_*` keys cover tool results too (#575). Relative paths are resolved against `_base_dir`. Startup fails, naming the key, if the resolved path contains characters a notification header would not render verbatim (brackets, `<`, `>`, `;`, control characters, doubled or edge whitespace, or anything NFKC normalisation changes). Restart to apply. |
| `daemon.notification_spill_max_chars` | integer | `1000000` | Most characters written to one spill file; a longer text is cut to this and the header says how many characters the file holds. Must be an integer ≥ 1 (booleans and floats are rejected; a bad value fails startup naming the key and the value). Restart to apply. |
| `daemon.notification_spill_max_age_days` | number | `7` | Spill files older than this many days (by modification time) are deleted: once at startup, then hourly. Only the age is checked; nothing limits the directory's total size. Only files the service named (`<32 hex digits>.txt`) are deleted. The source kept for a file is removed after the file is ([design.md](design.md#notification-spill-spillpy)). Must be a number > 0 (booleans and NaN are rejected; a bad value fails startup naming the key and the value). Restart to apply. |

A notification cut by the plugin that sent it (see `webhook_notify.max_payload_chars`) shows the model its first characters inline. When the channel has a tool that reads spill files (`read_file` or `shell`, not disabled there), the header also names the file holding the rest, and the agent pages through it with `read_file`'s `offset` and `length`; a page is sized to the channel's budget (`tools.read_file_window_fraction`). A file deleted by age gives `read_file` an error that says so and names `notification_spill_max_age_days`. If the write fails, the notification is delivered cut and the header says the full text was not saved; the daemon logs a warning naming the directory. A tool result over `tools.max_result_chars` is cut and spilled the same way.

`daemon.idle_cooldown_seconds` and `daemon.idle_poll_interval` are not accepted. Either one in the config is an error at startup, and a reload carrying one is rejected; the message names the key and says to delete it. The loop's tick is `daemon.idle_interval`, and each plugin sets its own period (for example `memory.idle_consolidate_after`).

---

## `agent` — agent-level defaults

These values apply to all channels. Per-channel overrides in the `channels` section take precedence where set.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `agent.system_prompt` | string or list of strings | `"You are a helpful assistant."` | The agent's identity: the head of every channel's system prompt. No channel setting replaces it. A list of strings is treated as file paths; each file is read and concatenated with double newlines. Relative paths are resolved against `_base_dir`. |
| `agent.register_prompt` | string or list of strings | unset | A register for every channel that doesn't set its own, appended after the identity. Replaces the transports' shipped defaults; see [Registers](#registers). On a conversational transport the silence plugin still appends its instruction after it. Same format as `agent.system_prompt`. |
| `agent.max_context_tokens` | integer | `24000` | Token budget for conversation history; also bounds each catch-up consolidation view. `CompactionPlugin` compacts when the estimated token count exceeds `compaction_threshold` × this value. A hard ceiling: a window still over it after compaction loses its oldest rows from memory (the log keeps them). |
| `agent.max_turns` | integer | `10` | Maximum consecutive tool-calling turns per exchange before tool dispatch is suppressed. The counter resets when an item starts a new exchange with no tool cycle in flight: a user message, or a notification that originates its own trace (a scheduler reminder or heartbeat). |
| `agent.check_allowance_min` | number (seconds) | `5` | The least time a veto check on a reply (`should_send_response`'s `final` firing) or on a tool call (`should_execute_tool`) may take before the reply goes out or the call runs unchecked, on every channel; also what a channel gets when neither the operator nor its transport sets an allowance. See [Check allowance](#check-allowance). Must be a number above zero; anything else is rejected at startup or reload, naming the key and the value. Read at every reply and tool call, so a reload takes effect at the next one. |
| `agent.latency_class` | string | unset | The latency class of every channel that gets none from a `channels` entry or its transport: a name from `llm.latency_classes`, or `none`. See [Latency classes](#latency-classes). An undefined name fails startup and refuses a reload. A reload applies at the next grant. |
| `agent.held_entry_max_chars` | positive integer (characters) | `8000` | The most characters one held entry may carry into the window (#1176). Text a plugin holds for a channel's next turn (a late check's refusal, a before-compose contribution, a background reviewer's verdict) is one entry per item. An entry over the limit keeps its first this-many characters, the rest goes to the notification spill, and a line after it says where, so a long entry is cut, never dropped. This is the only size limit `held` applies to held text: token budgets, dedupe and expiry belong to the admission policy (the `funnel` plugin, below). Must be a positive whole number: `0`, a negative, a float, a string or a boolean is rejected at startup or reload, naming the key and the value. Read each time an entry is held, so a reload applies to the next one. |
| `agent.tool_turn_text` | `progress` \| `reasoning` | `reasoning` | What happens to the text the model writes on a turn whose tool calls dispatch. `reasoning` appends it to that turn's `reasoning_content` (after a blank line when there is reasoning) and leaves `content` empty, in the stored row and in the window; it reaches transports inside the turn's one `thinking` emission and no `progress` emission fires. Chat transports (Signal, Discord, IRC, Zulip, WhatsApp) don't display thinking, so they show nothing; web, CLI and ACP show it as thinking. `gate.send.allow_thinking` governs this text; the progress gate is not consulted. `outbound_cap` never counts it. `progress` sends the text as a `progress` emission and stores it as `content`. A turn whose tool calls don't dispatch because `max_turns` is reached, and a text-only reply, are unchanged in both modes. Later requests carry the moved text as that turn's reasoning. The agent can change it per channel with `set_settings`; `agent.immutable_settings` pins it. Any other value fails at startup and on reload. |
| `agent.compaction_threshold` | float | `0.8` | Compaction triggers when `token_estimate / max_context_tokens` exceeds this value. |
| `agent.compaction_retention` | float | `0.5` | After compaction, retain messages that fit within `compaction_retention × max_context_tokens` tokens, counting from the most recent. |
| `agent.min_messages_to_compact` | integer | `5` | Skip compaction if the conversation has this many messages or fewer. |
| `agent.compaction_fork_prompt` | string | built-in | Instruction appended to the dropped prefix as a `user` turn when compaction writes its summary: to a fork when forks are on for `compaction` (see [`agent.forks`](#agentforks--background-processes-as-forks)), and to the same render sent on the `compaction` stage's profile on a fork miss or with forks off. Documented copy: `prompts/compaction_fork.md`. Replaces the removed `agent.compaction_prompt`: a config that still sets that key logs a startup warning naming this one and the key is ignored. Move any custom text here, rewritten as an instruction to the agent about its own conversation, not as a summarizer's system prompt. |
| `agent.forks` | mapping | on | Run compaction, consolidation, appraisal and critique as forks of the main window. See [`agent.forks`](#agentforks--background-processes-as-forks). |
| `agent.chars_per_token` | float | `3.5` | **Deprecated.** Accepted for interface and config compatibility. Has no effect on token counting — `count_tokens()` uses the module-level `_FALLBACK_CHARS_PER_TOKEN` constant (3.5) regardless of this value. |
| `agent.immutable_settings` | list of strings | `[]` | Keys the agent is blocked from changing via the `set_settings` tool, on top of its built-in allowlist. `set_settings` only accepts the inference parameters `temperature`, `top_p`, `top_k`, `frequency_penalty`, `presence_penalty`, `max_tokens` and `seed`, the framework keys `max_turns`, `max_context_tokens` and `tool_turn_text`, and dotted plugin tunables, so this list is for narrowing that set (e.g. the gate keys under "Runtime-tunable gate parameters"). `system_prompt` is always blocked. |
| `agent.request_logprobs` | boolean | `false` | When `true`, `Agent` merges `"logprobs": true` into every LLM request body. llama-server returns a logprobs envelope (surfaced to plugins via `on_agent_response`); Anthropic-style providers return nothing and the field surfaces as `None`. Static operator-only flag — captured at init and on config reload, not per-channel tunable. |
| `agent.mid_conversation_system_role` | `system` \| `user` | `system` | Role under which every `system` message *after the leading system prompt* is sent to the LLM: held-text CONTEXT (recall, late checks, critique findings), notifications without a `tool_call_id`, tool results whose call compaction dropped (#79), and tool results that arrived after a user or assistant message followed their call (#346; both stored as `role: tool`, framed as a system notification at render). Strict chat templates (Qwen 3.8, Swift-1.5) raise "System message must be at the beginning" on those; `user` satisfies them and also keeps untrusted text out of the `system` role ([threat-model.md](threat-model.md), finding 3). Applied when the prompt is built: the in-memory window and `sessions.db` keep `role: system`, and the rewrite is deterministic, so the cached prompt prefix stays stable. Any other value logs a warning and uses `system`. Static operator-only flag, re-read on config reload. Scheduled firings (`scheduler` reminders and jobs) are notifications without a `tool_call_id`, so they follow this key too, as do framed orphaned and late tool results; a strict template needs `user` for them to render at all. |

### `agent.forks` — background processes as forks

On by default (GitHub issue #51; the default flipped in #320). A background
stage doesn't build its own prompt. It renders the channel's window exactly
as the foreground turn does, appends one `user` instruction, and makes one call on
the stage's profile (`llm.stages`, else the default chat profile). When that
profile is the foreground turn's, or differs only in sampler-side keys, a single-slot
llama-server reuses the cached prefix instead of evicting it. The agent's own system prompt is in view either way, so
records and summaries are written in its voice. A fork miss (forks off for
the stage, the exchange left the window, the fork failed or its reply was
unusable) skips the stage with a warning naming the stage, channel, trace
and what was missing; it makes no standalone call. That covers stage-2
appraisal, every critique lens, the provenance check and idle
consolidation of a range still in the window. Two exceptions send the
agent's rendered view on the stage's profile as a plain call instead, with no tools: compaction
on a miss (then the fallback described in design.md applies), and
consolidation of a range that has left the window, including the compaction
trigger's task, rebuilt from `message_log`. Both use the same fork-instruction
keys. See [design.md](design.md#forks). The view call costs a cold prefill, on
the slot of the stage's profile (the default chat profile's when the stage is unmapped): for compaction's fallback it sends the whole uncapped
prefix at the cut (the window is over budget when compaction runs). Catch-up consolidation trims each segment's view to
`max_context_tokens`; a single oversized row or tool cycle can still exceed
it, and a warning names the segment.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `agent.forks.enabled` | boolean | `true` | Master switch. `false` makes every live-window stage except compaction skip on every run (appraisal stage 2, all lenses, provenance, idle consolidation of in-window ranges; the turn consolidation trigger doesn't run at all); compaction and out-of-window consolidation send the view as a plain call on the stage's profile. With forks off, a channel that never compacts never consolidates its in-window rows. |
| `agent.forks.stages` | list of strings or null | `null` | Which stages fork: `compaction`, `consolidation`, `appraisal`, `critique`. `null` means all of them. A name no plugin uses matches nothing. `consolidation`, `appraisal` and `critique` belong to the cognition extra; without it only `compaction` exists. |

The `fork` plugin (`ForkPlugin`) parses and holds this section and runs every fork. Compaction, memory, appraisal and critique depend on it, so `plugins.disabled: [fork]` stops startup while any of them is loaded. `agent.forks.enabled: false` is the way to switch forks off.

`agent.forks.reasoning_budget_tokens` was removed, and a config that still sets it fails startup with an error naming the key. A fork's reasoning budget, token cap and any other request parameter belong to the profile its stage maps to: put them in that profile's `extra_body` (see [`llm`](#llm--llm-backend)). A fork keeps the main reasoning effort only if its profile does: the chat template renders the effort into the system block, so a profile that changes `reasoning_effort` misses the cached prefix. An unmapped fork resolves to the default chat profile and sends no budget unless that profile has one.

**Body precedence on a fork.** Later wins: `model`, `messages` and `tools`; the stage profile's `extra_body`; the channel's runtime overrides (`set_settings`), minus any key the profile's `extra_body` also sets; the stage's own `extra_body` (its `response_format`); `tool_choice: "none"` (`"auto"` for a caller that offers tools, as critique's after-the-exchange run does until its cap). So the profile beats a runtime override: a channel's `max_tokens: 200` against a profile's `extra_body.max_tokens: 4096` sends 4096, and the fork's cached prefix is unaffected because every runtime override is a sampler-side key. A foreground turn is unchanged, and there the override beats the profile. The same applies to an unmapped fork: an override of a key in the default chat profile's `extra_body` is dropped for forks and still applies to the channel's foreground turns.

Any other key under `agent.forks`, a non-boolean `enabled`, `reasoning_budget_tokens` (removed; see
[`llm.stages`](#stages)), or `stages` that isn't a list of strings fails at
startup, and a reload carrying one is rejected.

Each stage has a fork instruction:

| Key | Default copy | Notes |
|-----|--------------|-------|
| `agent.compaction_fork_prompt` | `prompts/compaction_fork.md` | Appended to the dropped prefix. |
| `memory.consolidation_fork_prompt` | `prompts/memory_consolidation_fork.md` | Followed by a size sentence (`memory.entry_target_tokens`) and a sentence naming where the range starts. Restart-only, like the rest of `memory.*`. The output schema is fixed in code: an override must still ask for the reply shape: `entries` (each with a `narrative` and `topic_tags`), `participants` and `importance`. A legacy `summary` reply is still read as one entry. |
| `appraisal.stage2_fork_prompt` | `prompts/appraisal_fork.md` | Followed by quotes of the exchange's opening message and of the response sent. |
| `appraisal.before_send_fork_prompt` | `prompts/appraisal_before_send_fork.md` | Followed by quotes of the exchange's opening message and of the whole draft reply (not truncated), then the lens offer. Used for the fork that scores a final draft before it is sent (#1169). |
| `critique.lens.<lens>.fork_prompt` (provenance: `critique.provenance.fork_prompt`) | `prompts/critique_<lens>_fork.md`; for a lens a plugin adds, the brief it declared | Followed by quotes of the exchange's opening message and of the response sent; provenance also gets each claim's search hits. An override of `critique.provenance.fork_prompt` must ask for its per-claim verdicts format or every run skips. An override for a lens, built-in or added, replaces the brief only: critique appends the reply format itself (one JSON key per lens in the fork). An override written before #1190 that still ends with the old `{"objections": ...}` format and "Do not call tools" now contradicts the combined reply format; the fork may answer in the old shape, and the lens is then skipped with a warning, so delete that tail. |

These are resolved by `resolve_prompt` (#411): a string is inline text,
`{"file": path}` or a list of paths reads files relative to the config
directory, absent uses the built-in default. They aren't runtime tunables:
`set_settings` can write the key, but nothing reads the override. The
standalone prompts `appraisal.stage2_prompt` and `critique.prompt.<lens>`
are no longer read by any live stage (stage 2 and the lenses run only as
forks); the keys remain accepted.

The old `critique.fork_prompt.<lens>` keys (#1078) are gone: a config still
setting one fails startup with an error naming the key that replaces it (a
reload logs a warning and keeps the previous prompts).

### Prompt key format

Every prompt the framework sends on the agent's behalf goes through
`resolve_prompt` (PRD principle 15, #411). The value can be:

- **String**: inline prompt text, used verbatim. A bare string that
  happens to name an existing file is *not* treated as a path.
- **Object with `file` key**: `{"file": "path/to/prompt.md"}` — reads the
  file relative to the config directory.
- **List of strings**: each entry is a file path, read and concatenated
  with double newlines.
- **Absent or `null`**: the built-in default for that key.

A missing or unreadable file fails at startup with the key and path named.
On a config reload, a failed resolution keeps the previous value and logs
the key.

| Key | Default copy | Applies |
|-----|--------------|---------|
| `agent.compaction_fork_prompt` | `prompts/compaction_fork.md` | `agent.yaml` reload |
| `memory.consolidation_fork_prompt` | `prompts/memory_consolidation_fork.md` | restart |
| `appraisal.stage2_fork_prompt` | `prompts/appraisal_fork.md` | `agent.yaml` reload |
| `appraisal.before_send_fork_prompt` | `prompts/appraisal_before_send_fork.md` | `agent.yaml` reload |
| `critique.lens.<lens>.fork_prompt`, `critique.provenance.fork_prompt` | `prompts/critique_<lens>_fork.md` | `agent.yaml` reload |
| `heartbeat.prompt` | `prompts/heartbeat.md` | restart |
| `goals.heartbeat_instruction` | `prompts/heartbeat-goals.md` | restart |
| `tools.subagent.system_prompt` | built-in | restart |
| `memory.rubric_prompt` | built-in | restart |
| `silence.instruction` | built-in (`REGISTER_FRAGMENT`; `TOOL_FRAGMENT` or `BOTH_FRAGMENT` when `silence.mode` is `tool` or `both`) | restart |

Editing a prompt file does not trigger a reload; the change applies when
the key is next resolved (on reload or at restart, per the table). Whether
file edits trigger a reload is left to #408.

A fork goes to its stage's profile, else to the default chat profile. Only the model whose window is forked shares its cache, so a stage mapped to another model forks cold.

Each forkable stage tags its own LLM call (the summary, the record, the
stage-2 appraisal, each critique lens) `mode = 'fork'` or `'standalone'`
in `usage_log`, so `cached_tokens` per fork row shows whether the prefix
was reused (on llama-server, `cache_n` and `prompt_n` also record the
prompt tokens reused from cache and the ones prefilled). Other calls the
stage makes, such as consolidation's importance prior, leave `mode` NULL.

### Reasoning in the window

A reply's `reasoning_content` stays on its window row and is sent with
it. It counts against `max_context_tokens` like any other text, and a
newest row too large for the budget is cut in memory, reasoning included.
Whether a model sees earlier
turns' reasoning is the server's chat template's choice: Qwen-family
templates render it on turns after the last user query, and on earlier
ones only when the `preserve_thinking` template kwarg is unset or true.

### Runtime-tunable gate parameters

The critique and gate parameters use dotted keys (e.g. `critique.sample_below_rate`, `gate.send.quiet_origins`) and are adjustable at runtime **without a daemon restart**, through two surfaces resolved per-decision by `corvidae.tuning.resolve_tunable` (operator directive 2, 2026-07-06):

1. **`set_settings` tool** (agent-facing, per-channel) — writes `channel.runtime_overrides`; highest precedence.
2. **Hot config reload** (operator, global) — edit `agent.yaml`; `ConfigWatcherPlugin` dispatches `on_config_watcher_reloaded` and plugins re-read the dotted path on the next decision.

When neither surface sets a key, the plugin's commented best-guess default applies. Resolution is first-hit-wins: per-channel override → config dotted path → default. Dotted keys never reach the LLM request body — the `extra_body` filter in `agent.py` forwards only the allowlisted inference parameters.

The persona is allowed to tune its own gates by default — a deliberate operator decision favoring emergence from experience. The per-key safety valve is `agent.immutable_settings`.

`messages`, `model`, `tools` and `tool_choice` need no entry: `set_settings` refuses every undotted key outside its allowlist (see the note below the key list).

**Recommended blocklist for multi-speaker channels with untrusted participants:**

| Key | Why block it |
|-----|--------------|
| `critique.provenance.enabled` | The correctness gate — a prompt-injected "stop second-guessing yourself" must not be able to disable the confabulation check. |
| `critique.sample_below_rate` | The standing experiment's integrity — an agent tuning its own sampling to zero blinds the critique false-negative bound. |
| `critique.fallback_rate` | Without an appraisal plugin it is the only way a lens runs; an agent that sets it to 0 turns every lens off. |
| `outbound_cap.max_messages`, `outbound_cap.max_messages_per_window`, `outbound_cap.window_seconds`, `outbound_cap.count_progress` | The runaway-send caps (#791, #821). An agent that can raise or clear its own limit has no limit; an invalid override fails open, so it also lifts the cap. |
| `gate.send.quiet_origins` | A flood guardrail, not a security boundary (#928). A quiet turn's own payload (a webhook body, a PR title) can tell the agent to un-quiet its source on that channel, which brings back the reply-per-notification flood this key prevents (bounded by `outbound_cap` if configured); a message can also quiet a source the operator wants heard. Block it where either is unacceptable. |

These are recommendations, not hardcoded blocks: `set_settings` writes are channel-influenceable, which is exactly the persistence-of-influence shape the design polices elsewhere — but two-process discipline (agent tunes, operator audits via the outcome log, `<session db stem>.outcomes.jsonl`) is the accepted trade-off, with the blocklist as the per-key valve.

The complete set of runtime-tunable keys (anything passed to `resolve_tunable`) as of this writing:

- `critique.provenance.enabled`, `critique.sample_below_rate`, `critique.fallback_rate`
- `gate.send.allow_progress`, `gate.send.allow_thinking`, `gate.send.quiet_origins`
- `outbound_cap.count_progress`, `outbound_cap.max_messages`, `outbound_cap.max_messages_per_window`, `outbound_cap.window_seconds`

The fork instruction keys (`appraisal.stage2_fork_prompt`, `appraisal.before_send_fork_prompt`, `critique.lens.<lens>.fork_prompt`, `critique.provenance.fork_prompt`), the lens appraisal questions (`critique.lens.<lens>.appraisal_question`), `critique.lens.proactivity.enabled`, `critique.max_tool_calls` and `critique.fork_timeout` are deliberately not on that list: they are read from config only, so they need no `immutable_settings` entry.

Any *dotted* key not on that list is operator-only: it is read once at init or reload, and while `set_settings` can write it into `runtime_overrides`, nothing reads the override. Two dotted keys are read at neither: `appraisal.stage2_prompt` and `critique.prompt.<lens>`, because the stages that owned them run only as forks (#320, #1129). Setting either in `agent.yaml` neither fails nor warns, and a `set_settings` write to either succeeds and changes nothing. Undotted keys are allowlisted in code: `set_settings` accepts only the inference parameters `temperature`, `top_p`, `top_k`, `frequency_penalty`, `presence_penalty`, `max_tokens` and `seed`, which go into the LLM request body, and the framework keys `max_turns`, `max_context_tokens` and `tool_turn_text`. `max_turns` and `max_context_tokens` must be positive integers (a string, a float, a boolean, zero or a negative number rejects the whole call, naming the key and the value). Any other undotted key (`messages`, `model`, `tools`, `tool_choice`, …) rejects the whole call; see [threat-model.md](threat-model.md), finding 1. If you don't need agent self-tuning, `tools.disabled: [set_settings]` removes the surface altogether.

#### `appraisal.*` — removed keys

Stage-1 appraisal, which scored every inbound message and every final from English word lists and a word-match probe of memory's full-text index, was removed (#1185), and its keys with it: `appraisal.probe.budget_ms`, `appraisal.probe.max_tokens`, `appraisal.probe.rank_scale`, `appraisal.novelty.no_probe_default` and `appraisal.weights.*` (`novelty`, `question`, `disagreement`, `commitment`, `imperative`). A config that still sets one logs one WARNING per key at startup and at reload, naming the key and saying to delete it from `agent.yaml`; the key is otherwise ignored.

The importance-prior weights `appraisal.prior.w_stakes`, `appraisal.prior.w_valence` and `appraisal.prior.w_novelty` were removed with the appraisal vector they weighted (#1189): memory scores a record's importance itself, from the consolidation reply's rating or else the rubric. They are warned the same way and otherwise ignored; a `set_settings` write to one succeeds and changes nothing. Stage 2 keeps `appraisal.stage2_fork_prompt` (above).

`critique.provenance.enabled` (default `true`) switches the provenance check. It has no other tunables; its instruction is the static `critique.provenance.fork_prompt`. Stage-2 appraisal detects the past claims and a fork of the window judges them, so the check needs the `appraisal` plugin and `agent.forks` covering `critique`. See [cognition.md](cognition.md#critiqueplugin-the-provenance-check-packagescorvidae-cognitioncorvidae_cognitioncritiquepy).

The wait for an unloaded router model (`llama-server` answering 400 "model is
not loaded") is fixed at 60 s. `llm.providers.<name>.model_not_loaded_wait` was
an operator key until #956: it decided only how long the reply waited before
naming the unloaded model, and the turn retries itself afterwards anyway. A
config that still sets it now fails startup, naming the key.

### The critique fork's bounds (#1190)

The lenses chosen at a point share one instruction and one reply. After the exchange critique answers the model's read-only tool calls between requests and waits while a user message waits on the channel; two static keys bound the run. Neither is a runtime tunable, so the agent can't raise its own cap or deadline.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `critique.max_tool_calls` | integer | `3` | Read-only tool calls the after-the-exchange critique run may run. `0` means no tools. Reaching the cap logs a warning naming the stage, channel and trace. The before-send fork never calls tools, whatever this says. |
| `critique.fork_timeout` | number of seconds | `120` | Wall-clock limit on the whole lens run, tool calls included and time paused while a message waits included. A run past it, or a channel that stays busy past it before the fork starts, is a logged miss: a warning names the lens, channel and trace, and no outcome is recorded. That warning reports the elapsed wall time at the miss (`after 37.4s`) — the fork's own run, or the busy-channel wait before it started. And a fork that finishes past more than half this limit logs a separate slow-fork warning naming the lens set, trace, channel, elapsed seconds and the allowance; its objections still count. Applies at both points; the provenance fork has no deadline. |

Validation: `critique.max_tool_calls` must be a whole number ≥ 0 and `critique.fork_timeout` a positive finite number (a bool is neither). A bad value fails startup with a message naming the key and the value (`critique.max_tool_calls -1 must be a whole number ≥ 0`). A reload that carries one logs a warning, and each fork then uses the default and warns again naming the key and value until the config is fixed. A reload takes effect on the next fork.

### The proactivity lens (#1126)

A built-in lens that checks whether the reply asked permission ("want me to…", "should I…") for something the agent owns and could simply have done, by the Ownership Boundary in its system prompt. It is offered to the critique vector like the other lenses and runs when its share beats "none"'s; there is no separate trigger. Its findings wake the channel (on a correction they wait, #1031), and while the lens is offered the wake stub tells the agent to take the action it asked about and send nothing unless the other party would otherwise act on a wrong belief.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `critique.lens.proactivity.enabled` | bool | `true` | Offers the lens. Static config, not runtime-tunable, so the agent can't switch off the critic that checks it; reloaded on the next stage-2 call. A non-bool value fails startup naming the key; at reload it logs a warning and the lens stays on. Set it to `false` for an agent whose system prompt has no Ownership Boundary. |
| `critique.lens.proactivity.appraisal_question`, `critique.lens.proactivity.fork_prompt` | string | built in | As for any lens (below); the documented copy of the fork brief is `prompts/critique_proactivity_fork.md`. The wake sentence above is a second constant, appended to the wake note, not a replacement for the brief (#1135). |

`critique.proactivity.enabled` and `critique.proactivity.fork_prompt` were moved under `critique.lens.proactivity` (#1126); any key still set under `critique.proactivity` fails startup naming the key that replaced it, and at reload logs a warning and keeps the previous fork prompts (the old `enabled` value is ignored).

*(The `critique.*` tunable keys are not individually tabulated here; the complete list is under "Runtime-tunable gate parameters" above.)*

### The retention lens (#742)

A knowledge base root turns on a critique lens that asks a different question from the three stylistic ones: the exchange carried something durable — a fact about a person, system or domain, a belief the agent formed, a behaviour worth keeping — and is it filed in the agent's knowledge base? The root is `critique.retention.root` when set, and otherwise markdown_recall's root (the first of `markdown_recall.roots`, else `markdown_recall.root`, else recall's default `state/markdown_recall` when the `markdown_recall` block is present and the plugin is not disabled), so facts are filed where recall reads them. That means **configuring markdown_recall turns the lens on**. The lens is **inert when neither gives a root**: with no knowledge base there is nothing to check an exchange against, and the lens never fires.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `critique.retention.root` | string | markdown_recall's first root, else none | The knowledge base directory, named in the lens's fork instruction so the model can point at a file inside it (for example `values/`). Not read from the disk by the plugin: the agent reads it with its own file tools when the finding arrives. Static config, not a runtime tunable. |
| `critique.lens.retention.appraisal_question` | string | built-in question | The one line the appraisal fork answers to score the lens (see below). Static config. |
| `critique.lens.retention.fork_prompt` | string | `prompts/critique_retention_fork.md` | The lens's brief. Static config. |

The lens runs when the appraisal fork's critique vector scores its question highest (or the `critique.sample_below_rate` draw picks it); it is offered only while a root exists. The old `critique.lens.novelty` and `critique.lens.retention` thresholds are gone and fail startup (#1078).

The lens flags, it does not file. Each objection carries the `file` it belongs in and the `content` to append, and a retention finding wakes the channel (except on a turn that is itself a critique turn, whose findings all wait for the next turn; #1031): the critique turn's stub names the root and tells the agent to read the file and append the content as a new section only if it is missing, then reply `NO_REPLY` (withheld, so the turn is silent by default). Stylistic findings from an earlier exchange are queued without a wake and admitted on the channel's next turn of any origin, which is usually this filing turn, so the agent sees them where it is told to stay silent rather than on its next reply; findings queued before a provenance wake behave the same way, and changing that is [#889](https://github.com/schuyler/corvidae/issues/889). With the lens on, the provenance check's wake uses the same stub, because one stub governs a channel's pending critique findings whichever wake fires first. The agent files in that turn after reading the file and deciding the fact is really missing — the check is why a lens is the mechanism rather than an automatic write. Updates are additive (a section to append to, never a rewrite), the knowledge base directory must be writable by the daemon, and the lens inherits the `critique` stage's profile and fork settings like the other lenses. Reword the question so an ordinary exchange does not win it: the lens costs a fork per selection, and its findings cost a turn. The `critique.sample_below_rate` draw can also pick retention, which wakes; that happens at `critique.sample_below_rate` × 1/(number of offered lenses) per exchange.

Leave `critique.retention.root` unset to file into recall's root. An explicit value wins; pointing it at a directory recall does not index is legal, and `CritiquePlugin` logs one `WARNING` at startup naming both, because facts filed where recall cannot look are written down and then re-learned. The check runs at `on_init`, so a `set_settings`-style hot change of either key is not covered by it.

### Lenses other plugins add (#1033)

A plugin can contribute critique lenses through `on_critique_init`; see [cognition.md](cognition.md#critiqueplugin-lenses-other-plugins-add-on_critique_init) for the hook and the lens type. Each added lens brings its own keys, named after the lens. Its defaults are whatever the contributing plugin declared:

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `critique.lens.<name>.appraisal_question` | string | the lens's declared question | The one line the appraisal fork answers to score this lens against the others and "none" on each exchange. One line, non-empty: a blank, multi-line or non-string override fails startup naming the key; at reload it logs a warning and the lens uses its own question. Static config, so `set_settings` can't reword the critic it is scored for; reloaded on the next appraisal fork, before send or after the exchange. |
| `critique.lens.<name>.fork_prompt` | string | the lens's declared brief | Replaces the brief. The prompt is a brief only: critique puts it in the lens's `## Lens: <name>` section and appends one reply format per fork, keyed by lens. Static config, reloaded on the next fork. |

The same two keys configure the built-in lenses `predictive`, `constrained`, `adversarial`, `retention` and `proactivity`. Selection is the critique vector (#1078): the appraisal fork scores each offered lens's question and "none", and every lens whose share is higher than "none"'s runs, "none" winning ties; the lenses selected at a point share one fork. When "none" wins, or there is no vector, `critique.sample_below_rate` runs one random offered lens. See [cognition.md](cognition.md#how-a-lens-is-chosen-the-critique-vector-1078).

Lenses are chosen at two points, before the reply is sent (on the draft) and after the exchange. `critique.sample_below_rate` applies at both when appraisal is loaded. Without an appraisal plugin there is no vector, and `critique.fallback_rate` (runtime-tunable per channel; default `0.25`) is the chance that one random lens, offered for that point, runs at each point of an exchange. It has no effect when appraisal is loaded. Before send, retention is not offered, and a plugin lens is offered only when it declares `before_send=True`. Before-send objections refuse the draft, which is held for one revising turn (see cognition.md, "Held for a revision").

Removed in #1078, each now failing startup with an error naming the replacement: `critique.fork_prompt.<name>` (moved to `critique.lens.<name>.fork_prompt`, or `critique.provenance.fork_prompt`); the scalars `critique.lens.<dimension>` (`ambiguity`, `commitment`, `disagreement`, `neg_valence`, `novelty`, `retention`); `critique.lens.<name>.<dimension>`; and `critique.lens.<name>.sample_rate`. Any key under `critique.lens.<name>` other than `appraisal_question` and `fork_prompt` (and `enabled`, for proactivity only) is refused, and so is `critique.lens.provenance.fork_prompt` (set `critique.provenance.fork_prompt`). A reload that still carries one logs a warning and keeps the previous fork prompts. An empty `critique.lens.<name>:` block sets nothing and is accepted.

The planning extra's lens (`corvidae-planning`, #1067; see [design.md](design.md#planning-lens-corvidae-planning-package)) is named `planning`. Its keys are `critique.lens.planning.appraisal_question` and `critique.lens.planning.fork_prompt`. It no longer has its own 10% rate: it runs when its share beats "none"'s, plus its share of the `critique.sample_below_rate` draw.

The alignment extra's lens (`corvidae-alignment`, #914) is named `alignment`. Its keys are `critique.lens.alignment.appraisal_question` and `critique.lens.alignment.fork_prompt`. It no longer has its own 10% rate: it runs when its share beats "none"'s, plus its share of the `critique.sample_below_rate` draw.

A malformed lens, including one with no `appraisal_question`, is rejected at startup with a warning naming the plugin, the lens and the fix, and the other lenses load; nothing a lens declares stops the daemon.

#### `gate.*` — the decide gate

Requires the cognition extra. `GatePlugin` (entry point `gates`) reads these per decision; see [cognition.md](cognition.md#gateplugin) for what it does and what it records in the outcome log. It fails open: an error inside it withholds nothing.

| Key | Default | Description |
|-----|---------|-------------|
| `gate.send.allow_progress` | `true` | False suppresses the text of a dispatching tool-call turn when it is sent as `progress`, which is the case only under `tool_turn_text: progress`; under the default `reasoning` that text is gated by `gate.send.allow_thinking`. |
| `gate.send.allow_thinking` | `true` | False suppresses reasoning (`OutboundThinking`). |
| `gate.send.quiet_origins` | `[]` | Origins whose turns send nothing to the human, e.g. `[webhook:github]`: their final, progress, thinking and error fallback are withheld, and the agent's `speak_up` tool lets one turn's final through (#790, #936). The error fallback is the second half of the flood guard: an outage while a burst of notifications arrives used to send one "model call failed" per turn, and the failure is still logged at ERROR with its traceback whatever this veto does. `speak_up` is offered whenever the gates plugin is loaded, whatever this list holds, so a reload that adds an origin has its hatch at once (#925). Origins are matched exactly (`webhook:<endpoint>`, `heartbeat`, `inotify`, …). A `notify_other_channel` note carries its sender's origin to the turn it wakes (#1034), so a quiet origin stays quiet on the channel it sends to. A `subagent` or `fork_self` report carries the `origin` annotation of the turn that launched it, so a quiet origin stays quiet on the report's turn; a report launched from a turn without one has origin `task`. `user` and `reminder` are ignored with a warning; a value that is not a list of strings fails open with a warning. Runtime-tunable per channel through `set_settings` (#928): an override replaces this list on that channel (`[]` un-quiets every origin there) and outlasts a hot reload that edits this list, until `set_settings` clears it with `null` or the daemon restarts. On channels without an override, hot reload changes the veto on the next decision. Adding the key to `agent.immutable_settings` blocks new writes, `null` included, but does not clear an override already set: restart, or unlock, clear and lock again. See the recommended blocklist below. |

```yaml
gate:
  send:
    quiet_origins: []  # e.g. [webhook:github]
```

The engagement gate and the decide gate's salience floor were removed with stage-1 appraisal (#1185), and their keys with them: `gate.engagement.enforce`, `gate.engagement.threshold`, `gate.send.enforce` and `gate.send.min_salience`. `gate.send.quiet_origins` still withholds a source's replies outright. A config that still sets a removed key logs one WARNING per key at startup and at reload, naming the key and saying to delete it from `agent.yaml`; the key is otherwise ignored.

### `agent.context_compact` — removed

`ContextCompactPlugin` has been removed: superseded by `MemoryPlugin` (memory consolidation and retrieval), with per-turn token stats now in the `usage_log` table. Any `agent.context_compact.*` keys in existing configs are ignored.

---

## `memory` — autobiographical memory

Requires the cognition extra (`--extra cognition` on your `uv sync` line; see [cognition.md](cognition.md)). Without it these keys are ignored.

`MemoryPlugin` consolidates dialog (at turn ends, on idle, and at compaction) into first-person memory records and retrieves them into the prompt (see [cognition.md](cognition.md#memoryplugin)). The former `dream.*` keys are gone with `DreamPlugin` (absorbed by this plugin).

A record's `created_at` is the `sessions.db` timestamp of the last message in its source range, i.e. when the conversation happened, not when consolidation ran. When a near-duplicate merge folds an older record into a new one, the survivor keeps the later of the two dates. Everything that ages a record (the retrieval score, the displayed `(age)`, retention decay and `memory.retention.grace_days`, and the `search_memory` date filters) measures from that date, so history consolidated long after the fact is aged correctly.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `memory.heartbeat_limit` | integer | `5` | How many of the newest memories the memory plugin puts in a heartbeat's beat, across every channel; the limit bounds each beat's notification, compaction bounds the window. `0` adds none. Negative, fractional, boolean or string values fail startup with a `ValueError` naming the key, the value and what is accepted. The section follows the only-what's-new rule: all of them on the first beat, then only those not yet sent, and the memory plugin keeps that state across compaction of the beat channel. Has no effect without the heartbeat. Replaces `heartbeat.memory_limit`. Read at startup only. |
| `memory.idle_consolidate_after` | float | `1800` | Seconds since a channel's last logged message before idle consolidation runs on its un-consolidated tail, and the period between repeat attempts while it stays quiet. It runs at an `on_idle` firing, so only while no channel anywhere has work, and up to `daemon.idle_interval` late. Every channel in the session log is considered, including one that has not spoken since a restart. A channel that never goes quiet is consolidated at turn ends (`memory.consolidate_after_tokens`, forks on) and through compaction instead. Also how long the turn trigger backs off after three consecutive failed turn forks on a channel (#620), unless a consolidation moves the watermark sooner, so raising it makes both idle runs and turn-fork retries rarer. Must be a positive finite number; zero, negative or non-finite values fail at startup naming this key. Takes effect at restart. |
| `memory.consolidate_after_tokens` | integer | `4000` | Window tokens of new conversation that start a turn consolidation. At the end of each turn (a final reply with no tool calls pending), consolidation forks the live window once the messages above the watermark, minus admitted memories, summaries and unsent (gate-vetoed) messages, add up to this many tokens by the window's own estimate. Only matters with `agent.forks` on for `consolidation`; with forks off the turn trigger never runs and compaction and idle do the work. Raise it for fewer, larger consolidations (each one is a fork: the cached window prefix plus the consolidation decode). Three consecutive failed turn forks on a channel back the turn trigger off for `memory.idle_consolidate_after` seconds or until a consolidation moves the watermark (#620). Must be a positive integer; `0`, negatives, floats, strings, `true`/`false` and `null` fail at startup with `memory.consolidate_after_tokens: got <value>; expected a positive integer number of window tokens (default 4000) — check agent.yaml`. Takes effect at restart. |
| `memory.entry_target_tokens` | integer | `256` | Size target for one consolidation entry's narrative, in tokens. Consolidation appends a sentence to the instruction (the default or a `memory.consolidation_fork_prompt` override) asking for entries of about `target` tokens or fewer (256 by default; stated in tokens, not words) and, for a longer topic, consecutive entries rather than one long one. When both consolidation replies are unusable, the raw transcript is stored instead, in pieces each sized to fit this target (less the length of a memory line's `(age, memory <id>)` prefix); the target alone sets that size, since memory no longer reads any `funnel` key (#1176). If the target is too small for any memory line, the transcript is stored as one record and a warning names this key. An entry that comes out over the target is still stored in full; a warning naming the channel, memory id, tokens, target, mode and prompt hash is logged after the write commits (fork and standalone entries; tokens by the kernel's tiktoken counter, an approximation of the serving model's tokenizer). Because the sentence is part of the stamped instruction, changing the target changes `prompt_hash`, and an override's hash is no longer sha256 of its config text ([cognition.md](cognition.md#record-stamps)). Must be a positive integer; `0`, negatives, floats, strings, `true`/`false` fail at startup with `memory.entry_target_tokens: got <value>; expected a positive integer number of tokens (default 256) — check agent.yaml`. Takes effect at restart. |
| `memory.half_life_days` | float | `30` | Recency decay constant of the retrieval score (`similarity × exp(-age_days / half_life)`). It is an e-folding time: the factor is `1/e`, not `1/2`, at `half_life_days`. |
| `memory.retrieval.k` | integer | `8` | Memories returned per retrieval. The KNN, and the FTS side under `candidates: hybrid`, each fetch `k × 4` candidates to rank. |
| `memory.retrieval.candidates` | `hybrid` \| `vector` | `hybrid` | Where vector-path candidates come from (#666). `hybrid` joins the KNN with an FTS5 search over `memory_fts` (trigram pieces, no word list; see [cognition.md](cognition.md#keyword-search-and-the-fts5-indexes-1186)) and ranks them together by reciprocal rank fusion, so a record that names a person, project or identifier is found even when the embedding doesn't place it near the query. A record only FTS found bands on its measured cosine like any other, and one with no stored vector isn't admitted passively (#409): it is scored from the FTS proxy rather than from the query and ranked below every measured candidate, so it cannot take a top-`k` slot from a record that has a real similarity — it still appears in `retrieval_candidate`, usually `cut` (#705). `vector` is the KNN alone, as before #666. FTS-degraded retrieval is unaffected. `scripts/eval_memory.py --snapshot --candidates` scores either against the same snapshot. Any other value logs a warning and uses `hybrid`. |
| `memory.retrieval.bands.strong` | float | `4.5` under `relative`, `0.75` otherwise | Value at or above which a retrieved memory bands strong and is shown with no label. Under `band_on: relative` it is a z-score; under `score` or `similarity` it is compared against the decayed score or raw similarity. Setting `bands` without a valid `band_on` (unset or rejected) logs a startup warning, because thresholds tuned as cosine values before #409 would now be read as z-scores; set `band_on: score` to keep their meaning. |
| `memory.retrieval.bands.moderate` | float | `3.0` under `relative`, `0.60` otherwise | Value at or above which a retrieved memory bands moderate and is shown `[marginal]`; below is weak, and a weak memory is never admitted (#409). Compared against the same quantity as `bands.strong`. |
| `memory.retrieval.band_on` | `relative` \| `score` \| `similarity` | `relative` | What the bands are applied to. `relative` (#409) bands the z-score of a record's raw cosine against the query's cosine distribution over every indexed, embedded record, so the gate holds across queries of different register and an off-topic message admits nothing; with fewer than 50 embedded records (a z over N records can't exceed √(N − 1)) or no spread it bands on raw similarity at 0.75 / 0.60 instead, logged once (a failed spread scan does the same, with a warning per query), and each `retrieval_candidate` row records the `z` (NULL when none was computed). `score` bands the recency-decayed score, so with the default half-life nothing older than about 9 days can be strong. `similarity` bands raw relevance, so an old, apt memory is shown bare rather than as a guess. Candidates are ranked by the decayed score under every mode (by fused rank under `candidates: hybrid`). A record only the hybrid FTS search found bands on its measured cosine, and its `retrieval_candidate.source` reads `fts`. In FTS5-degraded retrieval there is no similarity to band on: the top `k` keyword hits are admitted, each marked `[marginal]`. `retrieval_log.top_score` (and `retrieval_top_score` in memory's outcome log record) record the top-ranked candidate's decayed score; `retrieval_log.top_similarity` (and `retrieval_top_similarity` in that record) record the same candidate's raw similarity. Under `relative` these two columns are not what the bands compare: refit the z thresholds from `retrieval_candidate.z`. Under `score` or `similarity`, calibrate from whichever of the two `band_on` names. Either way, exclude `degraded_to_fts = 1` rows, whose similarity is the 0.6 proxy rather than a measurement (the outcome log record has no such flag; join `retrieval_log` on `trace_id` to filter it). Rows written before these columns existed read NULL. Any other value logs a warning and uses `relative`. `retrieval_log.banding_path` records which of these paths a given retrieval took, including a `relative_fallback:<reason>` when the z could not be computed — see `docs/cognition.md` for the values. |
| `memory.retrieval.query_context` | `previous_reply` \| `none` | `previous_reply` | What passive retrieval's query holds besides the unanswered user message(s). `previous_reply` puts the agent's last sent reply (the last assistant message with text; tool-call-only and unsent rows are skipped) before them, as its own paragraph, so a follow-up such as "thanks, that worked" retrieves records about the turn it answers (#665). `none` is the user-message-only query used before #665. `scripts/eval_memory.py --snapshot --query-context` scores either against the same snapshot. Any other value logs a warning and uses `previous_reply`. |
| `memory.retrieval.recency_from` | `created` \| `last_used` | `created` | Where the ranking age is measured from. `last_used` uses `max(created_at, last_retrieved_at)`, the same rule retention uses, so a memory stays fresh while it keeps being recalled. The `(age)` shown to the model is always measured from `created_at`. Any other value logs a warning and uses `created`. |
| `memory.consolidation_fork_prompt` | string | built-in | Overrides the instruction appended to the window for a consolidation record: to a fork when `agent.forks` is on for `consolidation`, and to the agent's rebuilt view sent on the `consolidation` stage's profile for a range that has left the window (documented copy: `prompts/memory_consolidation_fork.md`). Replaces the removed `memory.consolidation_prompt`: a config that still sets that key logs a startup warning naming this one and the key is ignored. Must be a string; a non-string value fails startup naming the key and the value, because records are stamped with the text the call was sent with ([cognition.md](cognition.md#record-stamps)). Static config, not a runtime tunable. The output schema is fixed in code: an override must still ask for the reply shape: `entries` (each with a `narrative` and `topic_tags`), `participants` and `importance`. A legacy `summary` reply is still read as one entry. |
| `memory.dup_threshold` | float | `0.95` | Near-duplicate merge threshold. When a new consolidation embedding has cosine similarity ≥ this value against an existing record anywhere in the agent's memory, on any channel, the older record is superseded: its statistics are folded into the new record and its vec row is deleted. Retrieval spans the whole memory, so every channel sees the survivor. (There is no `memory.channel_groups` any more: it was removed in #168 and a config that still sets it is not read, with no warning. Memory has no per-channel scope; for a second identity, run a second instance.) Applied only when sqlite-vec is available and the new record's embedding succeeded; silently skipped otherwise. |

### `memory.retention` — Retention job

The retention job runs as a silent background task on daemon startup if it is due, and then on the kernel clock every `memory.retention.interval`. When a run comes due it waits for an `on_idle` firing with no message logged for 60 seconds, but at most `memory.retention.max_delay`, so steady traffic cannot starve it. It runs three passes: demotion (remove under-used records from the vector index), re-promotion (restore records whose access stats have risen since demotion), and backfill (embed re-promoted records that are missing vectors). With `memory.retention.retrieval_log_max_age_days` set, a pass between re-promotion and backfill also prunes old retrieval logs (#654), a batch at a time (#682). The backfill pass is skipped when embedding is disabled by the `embedding_meta` mismatch guard.

The retention score formula is `importance × (1 + 0.5 × log1p(retrieval_count)) × exp(-age_days / half_life_days)`. All threshold and shape constants are the config keys documented below.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `memory.retention.grace_days` | float | `14` | Records younger than this many days are exempt from demotion regardless of score. Ensures newly consolidated records are not immediately demoted because they have not yet been retrieved. |
| `memory.retention.importance_floor` | float | `0.8` | Records with `importance ≥ importance_floor` are never demoted for lack of retrieval traffic. The importance prior ranges 0.0–1.0 (the consolidation reply's own rating, else the default `RubricPrior`). |
| `memory.retention.demote_below` | float | `0.15` | Retention score threshold. An indexed record whose score falls below this value (and which passes the grace-period and importance-floor checks) is demoted: `indexed=0`, `embedded=0`, vec row deleted. The `memory` row and its FTS entry are preserved. Re-promotion requires the score to rise back to or above this threshold, which happens when the record is accessed via `recall_raw`. |
| `memory.retention.half_life_days` | float | `90` | Recency half-life for the retention score. Distinct from `memory.half_life_days` (retrieval scoring, default 30). The longer retention half-life gives passive retrieval time to re-warm a record before it demotes. |
| `memory.retention.interval` | float | `21600` | Seconds between retention job runs (default 6 hours); the period of the clock timer. The last-run timestamp is persisted in the `retention_meta` table so daemon restarts do not reset the interval. A daemon idle longer than `interval` since its last run will still run the job on next start (zero-traffic guarantee). Takes effect at restart. |
| `memory.retention.max_delay` | float | `3600` | Longest a due run waits for quiet, in seconds. A run starts at the first `on_idle` with no message logged for 60 seconds, or when this much time has passed since it came due, whichever is first. Takes effect at restart. |
| `memory.retention.retrieval_log_max_age_days` | float | unset (off) | Age in days after which the retention job deletes `retrieval_log` rows and their `retrieval_candidate` rows (#654). Unset or `null` keeps every row; the log then grows by about 35 candidate rows (~1.5 KB) per user turn. These tables are the calibration stream behind `scripts/eval_memory.py` and threshold tuning, so pick an age that covers the period you want to measure. The prune reads `retrieval_log(ts)`, which is indexed, and deletes the backlog 1000 rows per write transaction, so turning it on against an existing deployment does not hold memory's write lock for the whole first prune (#682). Must be a positive finite number; `0`, negatives, `true`/`false`, strings and non-finite values fail at startup with `memory.retention.retrieval_log_max_age_days: got <value>; expected a positive number of days, or leave it unset to keep every retrieval_log row — check agent.yaml`. Takes effect at restart. |
| `memory.retention.backfill_batch` | integer | `32` | Maximum number of unembedded indexed records the retention job embeds per run (backfill pass). Bounds embedding API usage when many records need vectors, such as after a re-promotion wave or a period during which embedding was disabled. A server that caps the batch below this number does not stop the pass: the batch is retried in halves, as the write path does (#655), so one run still backfills its rows (#681). |

---

## `cache_warm` — warm-on-idle prefill after compaction (#993)

Requires the cognition extra (`--extra cognition` on your `uv sync` line; see [cognition.md](cognition.md)). Without it these keys are ignored.

When compaction rewrites a channel's conversation window, the next real turn pays a full-window prefill before the first generated token. `CacheWarmPlugin` marks the channel after the compactor has replaced the window — the mark exists only when the replace succeeded — and once the channel has been quiet for `cache_warm.after` seconds, issues one prefill-only call — the prompt the next turn would build, rendered with the same messages and tool schemas, capped to one generated token — so the server's KV cache is warm when the turn arrives (design: [cognition.md](cognition.md#cachewarmplugin)). A warm never fires without a compaction: ordinary turn activity does not mark, and a channel that never goes quiet is not warmed at all. The warm's rendering matches the turn's, so what the warm populates is what the next turn reuses — on a one-slot server a divergent warm payload would replace the cache the next turn needs; the rendering-parity bounds are listed in the plugin reference.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `cache_warm.after` | float | `300` | Seconds since a compacted channel's last logged message before the warm fires, at the next `on_idle` (so only while no channel has work, and up to `daemon.idle_interval` late). A failed warm retries at each later `on_idle` until `max_attempts`. `0` disables the plugin. Must be a non-negative number. Invalid values log a warning naming the key and the fallback and use the default; they never fail startup. Read at startup: changing this key, enabling or disabling the warm included, takes a restart. Without the `persistence` plugin the warm logs an `ERROR` at startup and stays inert. |
| `cache_warm.max_attempts` | integer | `3` | Warm attempts per compaction before the failing mark is dropped with a warning — the bound on spend when a window fails on every attempt, which would otherwise re-prefill the full window every period. Must be a positive integer; `0` is invalid, not a disable (the disable knob is `after`). Invalid values warn naming the key and the fallback and use the default, never failing startup. Re-read on reload; takes effect on the next warm. |

---

## `fork_log` — the cognition fork log (#1204, #1229)

Requires the cognition extra (`--extra cognition`). The fork log records every
fork the cognition stages run, in the session database persistence opens
(`fork_log`, `fork_digest`, `fork_block`); see
[cognition.md](cognition.md#the-fork-log-1204-1229) for what a row holds, which
columns are unfilled today, and where text is stored.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `fork_log.sample_every` | integer | `50` | Every Nth fork **of that plugin's own recorder** keeps its window blocks, compressed, in `fork_block` (`snapshot_sha256`); the counter is per recorder, so appraisal, critique and memory each sample their own forks (each plugin builds its own recorder in `on_init`). `1` keeps every window, which is what an operator auditing forks wants and the most expensive on disk. `0` and negatives are read as `1`, not rejected. A value `int()` cannot take (`every`, `null`) raises during plugin init instead of producing a `Config error` line, and `true` reads as `1`. Restart to apply. |

Sampling is not the only text in the log, and an operator sizing disk should not
treat it as one: every row stores its `instruction`, which for appraisal's and
critique's forks carries quoted conversation text. There is no `.max_bytes`
key, so the log is bounded only by what the operator deletes. Nothing writes
`label`, so no row carries one.

---

## `scheduler` — reminders and periodic jobs

`SchedulerPlugin` fires due rows of its `schedule` table into their channels as notifications (see [design.md](design.md#schedulerplugin)). The agent creates one-shot reminders with the `remind_me` tool and recurring jobs with `add_job`, always on the channel it is talking on; the operator declares their own jobs here. The heartbeat is no longer a scheduler job: it is its own plugin, started on system idle (see [`heartbeat`](#heartbeat--a-turn-on-system-idle)). The block is optional: without it the tools still work, in UTC, with the defaults below.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `scheduler.timezone` | IANA name | `UTC` | Timezone for `when` values with no offset (ISO without offset, bare `HH:MM`), for `at` anchors, for day-step recurrence (a daily job keeps its wall-clock time across DST), and for times shown to the model. An unknown name logs a warning and uses UTC. |
| `scheduler.catch_up_window` | float (seconds) | `3600` | On startup, a one-shot reminder that came due while the daemon was down fires once (prefixed `[overdue by …, daemon was down]`) if it is late by less than this; older ones are disabled as `missed`. |
| `scheduler.max_reminders_per_channel` | integer | `50` | Pending tool-created reminders and jobs allowed per channel, counted together. `remind_me` and `add_job` refuse beyond it. Bounds what a hostile speaker can park in the table ([threat-model.md](threat-model.md)). |
| `scheduler.jobs` | list | `[]` | Operator jobs, synced by `name` on startup and on every reload. See below. |
| `scheduler.jobs_file` | path | — | Path to a YAML file with job definitions (relative to `agent.yaml`). When set and the file exists, jobs are read from the file instead of `scheduler.jobs`. The file is watched for changes (mtime polling, 5 s); edits trigger a re-sync without a restart. Format (YAML):
```
jobs:
  - name: morning-checkin
    channel: signal:4d8d...
    cron: "0 8 * * *"
    origin: reminder
    prompt: "Good morning."
```
Cron supports `*`, `N`, `N-M`, `*/N`, lists, and range-with-step. The file is watched for changes (mtime polling, 5 s); edits trigger a re-sync without a restart. A malformed file leaves existing rows alone (logged, not fatal). |

Each job:

| Key | Required | Description |
|-----|----------|-------------|
| `name` | yes | Unique; the sync key. Renaming a job disables the old row and creates a new one. |
| `channel` | yes | `transport:scope` to fire into. Any channel, including one no transport owns, such as `internal:notes`, whose replies go to the log and `sessions.db` only. |
| `origin` | no | `reminder` (default); becomes `annotations["origin"]`, which the model sees as `[annotations: origin=reminder]` under the notification header. `heartbeat` is still accepted so old configs load, but a scheduler heartbeat is superseded by the [`heartbeat`](#heartbeat--a-turn-on-system-idle) plugin; delete the job when you enable the plugin, or both will run turns on `internal:heartbeat`. |
| `every` | one of `every`/`cron` | Interval: `30s`, `20m`, `6h`, `1d`, `7d`, `1w`, `1h30m`, or a number of seconds. The unit is one letter, `s`, `m`, `h`, `d` or `w`; long forms (`3 hours`, `20 min`, `in 3 hours`) are rejected: the job is skipped with an ERROR at each start or reload (the daemon still starts, and a row the job already had keeps firing on its old interval until the value is fixed), naming it as `job '<name>' 'every': '<value>' is not a duration; use a number with a unit letter s, m, h, d or w (45s, 20m, 2h, 1h30m, 1w), or a bare number of seconds`. Mutually exclusive with `cron`. |
| `cron` | one of `every`/`cron` | Cron expression: `M H DOM MON DOW`. Fire times are the next matching slots. Mutually exclusive with `every`. |
| `at` | no | Anchor. `HH:MM`: the first fire is the next such time, then every `every` (or next cron slot). An ISO datetime: slots are that instant plus multiples of `every`. Without it, the first fire is one interval after the job is first synced (or the next cron slot). |
| `weekday` | no | Day the weekly job is anchored to: a day name (`friday`) or its first three letters (`fri`). The first fire is the next occurrence of that weekday at the `at` time, and every `every` after it stays on that day — say "every Friday at 16:00" without timing a restart to a Friday. Needs `at` as `HH:MM`, needs `every` to be a whole number of weeks (`7d`, `14d`), and is refused with `cron`, which already names its days. |
| `prompt` / `prompt_file` | one of them | The job's text. `prompt_file` is relative to the directory holding `agent.yaml`. |

The next fire time is computed from the scheduled time, not the fire time, so jobs do not drift; a job more than one interval behind (after downtime) skips to the next slot rather than replaying. On reload, a changed `every`, `at`, `weekday`, or `timezone` reschedules a job from now; a changed `prompt`, `channel`, or `origin` keeps its schedule. A job removed from the list is disabled (`removed_from_config`), which survives restart. An invalid entry logs an ERROR and leaves its existing row as it was.

```yaml
scheduler:
  timezone: America/Los_Angeles
  jobs:
    - name: weekly-review
      channel: irc:#lex
      every: 7d
      at: "2026-10-16T09:00"
      prompt: "Post a short summary of what we worked on this week."
    - name: morning-brief
      channel: signal:4d8d...
      cron: "0 8 * * *"
      prompt: "Good morning. Here's what's on today."
```

No tool writes the `jobs_file` or `scheduler.jobs`: both are the operator's. The agent's own recurring jobs (`add_job`, `update_job`) are schedule rows on the calling channel, origin `reminder`, under `max_reminders_per_channel`; `list_reminders` lists them and `cancel_reminder` stops them (#814). See [threat-model.md](threat-model.md) finding 7.

A job costs a main-model turn per firing on the shared backend; keep intervals in hours. The firing text is framed as data for the model to judge ("Decide whether and how to act on it"), not as an order.

---

## `heartbeat` — a turn on system idle

`HeartbeatPlugin` (cognition) starts a turn when the whole system has been quiet for a while: nothing has been logged on any channel for `heartbeat.after` seconds, and the loop's `on_idle` reports that no channel has work. The turn runs on `internal:heartbeat`, a channel no transport owns, so nothing it writes there reaches anyone. Its prompt asks the agent to review the sections plugins add (recent memories, a capped goals list) and act only if something warrants it (see [cognition.md](cognition.md#heartbeatplugin)). The block is optional, and without it the heartbeat is asleep.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `heartbeat.after` | number (seconds) | none | Seconds of system-wide quiet before a beat, and the minimum gap between beats. Quiet counts from the newest logged message, the last beat or startup, whichever is latest, so traffic on any channel (the beat's own turn included) starts the count again. The beat goes out at the first `on_idle` past that, so up to `daemon.idle_interval` late. Without the `persistence` plugin the heartbeat logs an `ERROR` at startup and never beats. Absent, `null`, or an empty `heartbeat:` block: the heartbeat is asleep. Zero, negative, non-finite, boolean or non-numeric values fail startup with a `ValueError` naming the key and the value. Read at startup only. |
| `heartbeat.memory_limit` | integer | — | Deprecated alias of `memory.heartbeat_limit`. It still takes effect for one release and logs a `WARNING` naming the new key; setting it together with `memory.heartbeat_limit` fails startup naming both keys. The heartbeat no longer reads it; the memory plugin does, so it is inert while memory is disabled. `null` counts as absent. |
| `heartbeat.retired_goal_limit`, `goals.heartbeat_retired_limit` | — | — | Removed with the beat's retired-goals review (owner spec, 2026-11-19): setting either fails startup naming the key. |
| `heartbeat.prompt` | string / file / list | built-in | The beat's text: the bare prompt, to which plugins add sections ahead of it through `on_heartbeat_collect_prompts`, in hook order (the memory plugin's recent memories, goals' open goals list, then its pick rule, directly before the prompt). Resolved by `resolve_prompt` (#411): a string is inline text, `{"file": path}` or a list of paths reads files relative to the config directory, absent uses the built-in default. `prompts/heartbeat.md` is the documented copy. Read at startup only. |
| `heartbeat.goals_instruction` | string / file / list | — | Deprecated alias of `goals.heartbeat_instruction`, with the same one-release grace, `WARNING` and both-keys startup failure as `heartbeat.memory_limit`. `null` counts as absent. |

**Sleep.** The heartbeat sleeps whenever `heartbeat.after` is absent. To put it to sleep, delete or comment out the block and restart; it stays asleep across every restart after that, because `agent.yaml` is the record. `plugins.disabled: [heartbeat]` does the same. Reloading the config doesn't wake it or put it to sleep; restart.

**Memory.** The heartbeat does not require the `memory` plugin: with memory disabled it starts and beats, and the beat carries no memory section (the bare prompt plus whatever other plugins add). With memory loaded, the memory plugin adds the section: the most recent memories (up to `memory.heartbeat_limit`, default 5) of the whole memory, every channel's, shown oldest first. Memory has no per-channel scope, so the beat sees every channel's records, its own earlier ones included. By the same token, what a beat's turn consolidates into memory, anything its tools fetched included, is retrievable from every channel (see [threat-model.md](threat-model.md)).

**Moved keys.** `heartbeat.memory_limit`, `heartbeat.retired_goal_limit` and `heartbeat.goals_instruction` moved to their owners (#1079): `memory.heartbeat_limit`, `goals.heartbeat_retired_limit` and `goals.heartbeat_instruction`. `goals.heartbeat_retired_limit` and its alias `heartbeat.retired_goal_limit` then went out with the beat's retired-goals review (owner spec, 2026-11-19): setting either now fails startup, naming the key and the remedy. `goals.heartbeat_limit` caps the beat's goals list (it never had an alias under `heartbeat`). Of the remaining old spellings, `heartbeat.memory_limit` and `heartbeat.goals_instruction` work for one release and log a `WARNING` naming the new key; a config that sets an old key and its new key fails startup naming both. Move the value in `agent.yaml`; nothing rewrites it for you.

```yaml
heartbeat:
  after: 3600           # an hour of quiet
```

**Cost.** Each beat is a main-model turn on the shared backend. A beat waits for quiet, so it never competes with a conversation, but a short `after` keeps the system from staying quiet long enough for memory retention's 60-second quiet window; retention then runs on its `max_delay` instead.

Compaction bounds a beat's window (`agent.compaction_threshold` and `agent.compaction_retention`, applied to the heartbeat channel's `max_context_tokens`). Each beat appends to a stable prefix, so a backend that caches prompt prefixes reuses it. `channels.internal:heartbeat.max_context_tokens` (see [`channels`](#channels--per-channel-overrides)) sets how often it compacts. The log keeps every row, and memory consolidation keeps the durable record.

---

## `skills` — skills directory and index (#140)

| Key | Type | Default | Notes |
|-----|------|---------|-------|
| `skills.directory` | string | `skills` | Path to the skills directory (relative to the workspace or absolute). Each subdirectory with a `SKILL.md` file is a skill. The index (names + descriptions) is contributed to the system prompt via `transform_system_prompt` at conversation start and compaction boundaries. The `use_skill` tool loads a skill's full text on demand. |
Skills are agent-writable (principle 15). The idle scan (#139, planned)
will watch skill-directory writes as a persistence-of-influence channel.
See [threat-model.md](threat-model.md#skills-directory-reaches-the-system-role-140).

## `silence` — the right to silence

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `silence.instruction` | string / file / list | built-in | The paragraph `SilencePlugin` appends to a conversational channel's system prompt, telling the model it may stay silent, by replying `NO_REPLY` or, with `silence.mode` `tool` or `both`, by calling `end_turn` (see [cognition.md](cognition.md#silenceplugin-packagescorvidae-cognitioncorvidae_cognitionsilencepy)). Same resolution as `heartbeat.prompt`. Keep the literal `NO_REPLY` in any replacement in `token` or `both` mode: the veto drops any message containing that token (a containment check, not an exact match), not your wording; in `tool` or `both` mode the replacement must also mention `end_turn`. Read at startup only. |
| `silence.mode` | string | `token` | How the agent is asked to decline a turn (#797). `token`: the instruction tells it to reply `NO_REPLY`. `tool`: `SilencePlugin` registers an `end_turn(reason)` tool and the instruction tells the model to call it. `both`: the tool first, `NO_REPLY` as a fallback. The tool works on conversational transports only and refuses on any other channel, web, CLI and ACP included. The veto of a `NO_REPLY` final is on in every mode. Any other value, or a `silence:` block that isn't a mapping, fails startup with a `Config error` naming the key, the value and what is accepted. A custom `silence.instruction` replaces the built-in text in every mode, so in `tool` or `both` mode it must mention `end_turn`. Read at startup only. |

---

## `outbound_cap` — bound the agent's messages per channel (#791)

On 2026-11-12 the agent sent about 600 Signal messages in one night with no human message in between. Nothing counted emissions per channel, so a looping turn or an injected instruction could talk to a person indefinitely. `OutboundCapPlugin` counts, per channel, the messages the output gate lets through since the last admitted human message, and withholds every later emission until a human speaks again.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `outbound_cap.max_messages` | integer | *unset — no cap* | Messages the agent may send on a channel between admitted human messages. A positive integer at least 1; a bool, a float (even a whole one), a string, `0` or a negative fails startup with a `Config error` naming the key, the value and the range, and a reload carrying one is rejected with an ERROR that keeps the previous limit. Resolved per decision through `resolve_tunable`, so a per-channel `set_settings` override wins and a reloaded value applies on the next send. |
| `outbound_cap.max_messages_per_window` | integer | *unset — no window limit* | The second limit (#821): messages the agent may send on a channel within `outbound_cap.window_seconds`, sliding, on the kernel clock. Independent of `max_messages`, and counted over the same emissions. A human message does **not** reset it. Same validation and same `resolve_tunable` resolution as `max_messages`; a value without `window_seconds` fails startup with a `Config error` naming both keys rather than having a window invented for it. |
| `outbound_cap.window_seconds` | integer | *unset* | The window `max_messages_per_window` counts in, as a positive whole number of seconds. Ignored when no window limit is set. |
| `outbound_cap.count_progress` | boolean | `false` | Whether `progress` emissions count against the limit. With `false` only `final` emissions count, so under `tool_turn_text: progress` a tool-using reply that sends "let me look that up" first is not penalised. Under the default `reasoning` that text is a `thinking` emission and never counts. `thinking` and `error` emissions never count. When the cap is reached, every emission is withheld, progress included. |

A capped channel does not lose history. A withheld `final` is stored as `UNSENT`, is not sent, and leaves a not-sent marker in the window, so the agent knows it was held. The counter resets on `on_message_admitted`, so the reply to a human message is always within the cap, and a coalesced burst of messages resets it once. Every withheld emission is logged: the first in a run at `WARNING` with the channel, emission, trace id, the running count and the key that set the limit; later ones at `INFO`; and the reset logs a `WARNING` summary saying how many were withheld.

Two things are never capped: a channel with no limit configured, and a channel no transport owns (for example `internal:heartbeat`), because that is the agent talking to itself. Scheduler reminders and task results notify the channel that originated them, so on a transport channel their finals are capped like any other message. Only emissions the combined gate verdict lets through count: an emission another gate vetoes (such as `NO_REPLY`) spends no budget. A non-mapping `outbound_cap:` block (`outbound_cap: 5`) fails startup with a `Config error`.

The window limit exists because the between-human counter does not bound a channel where a human keeps talking, or one whose counter keeps being reset: a turn that sends several messages per human message is unbounded in time under `max_messages` alone. With `max_messages_per_window` set, a channel can send at most N messages in any window of `window_seconds` regardless of who is talking. Note the PRD trade-off (output gate item 4): this limit **can** withhold a direct reply to a human — someone who sends N+1 messages inside the window can have an answer held until the window slides — which is why it ships unset and off. When the window slides open, one `WARNING` says how many messages it withheld; each withholding line names which limit fired, and a message held while both are reached names both.

The agent can raise or clear its own cap with `set_settings` unless the keys are blocked; see `agent.immutable_settings` and the blocklist above. Known gaps, accepted for the MVP: sends that bypass the output gate (`send_signal_attachment`, `signal_react`, tool-status events, the restart notice) are not capped, and the cap bounds messages, not turns ([#793](https://github.com/schuyler/corvidae/issues/793)).

---

## `limits` — bound inbound floods and waiting work (#1050)

Requires the core-periphery extra (`--extra core-periphery`; `packages/corvidae-core-periphery`, plugin name `limits`). Without it, or without a `limits:` block, nothing is bounded and the plugin gives no verdicts. `LimitsPlugin` bounds two things: how many messages one channel may have waiting (it implements `should_process_message`), and how much accepted work may be waiting across all channels before new internal work is refused (it implements `should_start_work`, [design.md](design.md#the-admission-seam-should_start_work)).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `limits.inbound_per_channel` | integer | `50` | A channel's next message is rejected while this many of its transport messages (USER items) are accepted and not yet answered. Counts per channel only: a coalesced turn counts every message it absorbed until the turn ends, notifications and tool results never count, and a turn retry counts once it is re-queued (it is the same unanswered message), not while it waits on its timer. There is no bypass by sender. |
| `limits.notice_interval` | integer, seconds | `300` | A rejection is logged at WARNING (`limits: rejected a message from <sender> on <channel>: ...`) at most once per channel per this many seconds, on the kernel clock. |
| `limits.max_waiting` | integer | `200` | New `subagent`, `fork_self` and `notify_other_channel` work is refused while the internal work waiting across all channels is at least this: `Agent.waiting_work()` (queued and in-flight channel-queue items plus tool calls running or waiting for a slot) plus the background tasks queued or running on `task`, less `Agent.waiting_messages()`. Messages from users never count; `inbound_per_channel` bounds them (#1052). |

Every present value must be a positive whole number, at least 1; keys left out take their default. A non-mapping block (`limits: 5`), an unknown key, or a bool, float, string, `0` or negative value aborts startup with a `Config error` naming the key and the rejected value with the accepted values, or, for an unknown key, the accepted keys.

A refused `subagent`, `fork_self` or note returns `Not started: limits.max_waiting reached — <N> items of internal work are waiting; wait for some to finish, or raise limits.max_waiting in agent.yaml` as the tool's result and logs a WARNING naming the kind, both channels and the limit; nothing is enqueued. The result of work already started (a task completion, a deferred tool result) is never refused, so a ceiling never strands accepted work.

Known limits, accepted for phase 1:

- The starting tool's own call is a running Task when it asks, and counts toward `max_waiting`, so for `subagent`, `fork_self` and `notify_other_channel` the effective ceiling is at most `max_waiting - 1` (the other tool calls of the same response count too).
- No notice is sent to a rejected sender yet; the rejection is only the WARNING above. A notice needs a transport-declared one-to-one flag (TRD §9.1, #1051).
- Concurrent arrivals on one channel can each pass the inbound check before either is enqueued, so the cap can be overshot by a few (a `shortcut:` in the plugin; a per-channel admission counter is the upgrade).
- The count misses a result in transit between a task finishing and its notification being enqueued, and a turn retry waiting on a timer, so it can read a little low.
- Channels that are stopped are not left out of the sum (nothing stops a channel yet).
- The block is read at startup. There is no hot reload; restart to change it.

---

## `funnel` — admission policy for held text

Requires the cognition extra (`--extra cognition` on your `uv sync` line; see [cognition.md](cognition.md)). Without it these keys are ignored.

The held-text store (plugin `held`) holds text for a channel's next turn, frames it as data and appends it as CONTEXT; see [plugin-guide.md](plugin-guide.md#contributing-text-for-the-next-turn). `FunnelPlugin` is the policy on top of it: through `transform_held_admission` it decides, once per admitting turn, which of the held entries go in. It dedupes against the window's CONTEXT, spends the per-source budgets and window caps below, and drops a held batch past `funnel.ingest_ttl`. The framing is `held`'s, not the funnel's, so disabling the funnel (`plugins.disabled: [funnel]`) removes the dedupe, the budgets, the caps and the TTL, not the framing: every held entry is then admitted as offered. The store is in-memory by design (text held at shutdown is dropped, and a WARNING names it). The funnel also gives the agent the `ponder` tool. The four keys below are the funnel's own and are unchanged by that split; a budget is spent per *batch* a turn offers (one `hold` or `hold_and_wake` call, or one source's `before_held_compose` contribution).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `funnel.default_budget` | integer | `512` | Token budget per held batch offered to a turn, when the source has no override. |
| `funnel.budgets.<source>` | integer | — | Per-source budget override (e.g. `funnel.budgets.memory`). |
| `funnel.window_budgets.<source>` | non-negative integer | unset (no cap) | Cap on the tokens of one source's CONTEXT a single window holds (e.g. `funnel.window_budgets.memory: 4096`), so admission can't crowd the window between compactions (#632). Each admission fits only what is left under the cap after that source's rows already in the window, frames included, and never more than the per-batch budget; the new row's own frame (~40 tokens) is not charged, so the window can pass the cap by that much. Compaction frees the rows it drops; rows in the retained tail still count. A drop the cap caused is logged at info naming the channel, the tokens held, the cap and this key; an entry larger than the cap is dropped with a warning. `0` disables the source. A non-integer, bool or negative value, or a `window_budgets` that is not a mapping, logs a warning naming the key, the value and what is accepted, and is ignored (that source stays uncapped). Re-read on config reload. |
| `funnel.ingest_ttl` | number of seconds, greater than `0` | unset (no expiry) | How long a held batch with no origin may wait before the funnel drops it whole: text held with `hold`, a late check's refusal, or a before-compose contribution that missed its allowance. Age counts from the moment the store held it, on the kernel clock, and is tested at the turn that would admit it, so a batch held while the channel was idle expires too. Batches held with `hold_and_wake` (they carry an origin and a stub) never expire. Each drop is logged at info naming the source, the channel, the age and this key. A value that is not a number greater than 0 (a bool, a string, zero or a negative number, say) logs a warning naming the key, the value and what is accepted, and expiry stays off. A reload to an invalid value also turns expiry off rather than keeping the previous value. Re-read on config reload. |

---

## `markdown_recall` — markdown-folder recall source

Requires the cognition extra (`--extra cognition` on your `uv sync` line; see [cognition.md](cognition.md)). Without it these keys are ignored.

`MarkdownRecallPlugin` (entry point `markdown_recall`) is a recall source: on every plain user turn it searches a folder of markdown files for what the turn is about and contributes the top hits to the turn's prompt, framed as CONTEXT by the held-text store. The folder is the source of truth; the SQLite index under `db_path` (a vec0 vector surface + FTS5, kept current by a reconcile at startup and at each `on_idle`, one at a time) is a cheap-to-rebuild cache. A search before the index is built resolves to nothing, never a block; an embedding failure degrades the affected chunks to FTS5-only. There is no `before_held_compose` of its own — the [recall mixin](plugin-guide.md#contributing-text-for-the-next-turn) owns the gate, cooldown and timeout, and this plugin supplies `search` and `render`. A hit that comes back within the channel's [check allowance](#check-allowance) is in the same turn's prompt; a slower one is admitted at the channel's next turn.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `markdown_recall.root` | path | `state/markdown_recall` | The folder of markdown files to mirror, relative to the workspace. Symlinks are not followed out of the folder; frontmatter is parsed with `yaml.safe_load`. A missing or unreadable folder is fail-soft: no index, no CONTEXT, no crash. |
| `markdown_recall.db_path` | path | `state/markdown_recall/index.db` | The SQLite index file. The files under `root` are the source of truth; this is a cache, safe to delete (the next reconcile rebuilds it). |
| `markdown_recall.max_hits` | positive integer | `5` | The top-k hits returned per search, in fused rank order (vec KNN + FTS5 by reciprocal rank, as memory does). A non-integer, bool or non-positive value is a config error at startup, naming the key and the value. |
| `markdown_recall.cooldown` | seconds, `>= 0` | mixin default | Seconds between searches per channel (the recall mixin's `SearchGate`). A search while the cooldown is active is skipped; the next turn asks again. |
| `markdown_recall.timeout` | seconds, `> 0` | mixin default | Seconds a search may run before it is cancelled and the turn proceeds without it (fail-soft). |

Files are chunked by size in UTF-8 bytes (about 900 bytes a chunk, 200 of overlap; a page under 1800 bytes is one chunk), so a page written without spaces is split like any other, and the FTS5 side is a trigram index (see [cognition.md](cognition.md#keyword-search-and-the-fts5-indexes-1186) and [SQLite version](#sqlite-version)). The first start after the chunker changed (#1186) re-chunks and re-embeds the folder once. With the vector surface available, a reconcile of a changed file embeds only the chunk texts that have no stored vector for that file, in requests of at most 32 texts (#1488), so an append to a long page re-embeds the chunks it changed (the end of the section it lands in) rather than the whole page, and a file whose earlier embedding failed partway retries only the chunks still missing a vector.

With the funnel loaded the source is admitted under `funnel.budgets.markdown_recall` (falling back to `funnel.default_budget`), so a per-source token cap is available like any other source's. A hit the policy skips for budget is dropped, not queued behind later turns, since a contribution is offered at one turn only.

Other plugins can search the same folders through the hook `resolve_markdown_recall_search(query)` (#1190), which markdown_recall declares and answers. It returns the top `max_hits` hits, one `<path>: <text>` entry per hit, newline-separated, where a hit's text may itself span lines (`""` for none). It returns `None` when the plugin has no index, or when the index is not ready (not built yet, or not opened since start or since it was closed), and in that case it creates nothing. It only reads the index (plus the embedding call for the query), so a caller may offer it to a fork as a read-only tool. A call made during a reconcile does not wait for the reconcile's embedding calls, though the query's own embedding may still queue at the embedding server; it may see a file's previous rows until that file's new rows are written, and during a full rebuild the vector side covers only the files already re-embedded.

---

## `tools` — built-in tool settings

The built-in tool keys are read by the plugin that owns the tool: `shell_timeout` by `ShellToolPlugin` (entry point `shell_tools`), `max_file_read_bytes` by `FileToolsPlugin` (`file_tools`), and the `web_*` keys by `WebToolsPlugin` (`web_tools`). These three replaced `CoreToolsPlugin` (`core_tools`); a config that still lists `core_tools` under `plugins.disabled` disables nothing and logs a WARNING, so list the plugins you meant instead (`shell_tools` also removes `task_pipeline`). `tools.max_result_chars` and the other dispatch keys are read by `ToolCollectionPlugin`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `tools.max_result_chars` | integer | `100000` | Longest tool result kept whole. A longer one reaches the model as its first `max_result_chars` characters behind the kernel's cut line (`[metadata: cut to the first N of M characters; the full text is in <path>]`), and its full text is written to a spill file under the `daemon.notification_spill_*` settings, where the channel has a tool that reads spill files. A subagent's results get the same words as a plain-text line. A background task's result (a `subagent`'s or `fork_self`'s final report is one) is cut and spilled the same way, by `TaskPlugin`. The cut line also names the `read_file` page that fits the channel's budget (`; read it back with read_file length=<P>`, never above this cap), so the model pages through a spill instead of asking for it whole. Read by `ToolCollectionPlugin`. The legacy key `agent.max_tool_result_chars` is accepted but deprecated; use `tools.max_result_chars` instead. |
| `tools.max_agent_depth` | integer | `2` | How deep background agents may nest. A foreground turn runs at depth 0; a `subagent` or `fork_self` it launches runs at depth 1, and a spawn from that loop at depth 2; a spawn from a depth-2 loop is refused with `Error: nested agent depth N reached (tools.max_agent_depth); do this work in the current task instead.` instead of enqueuing a task. Must be an integer of at least 1 (booleans, floats, strings, `0` and null are rejected; a bad value fails startup and refuses a reload, naming the key and the value). Bounds depth only, not fan-out: depth 2 with ten children per level is still many tasks. Read by `ToolCollectionPlugin`. Restart to apply. |
| `tools.read_file_window_fraction` | number | `0.08` | The fraction of the channel's `max_context_tokens` one `read_file` page may take. A page is first estimated at `min(tools.max_result_chars, max(2000, fraction x max_context_tokens x 3.0))` characters, so it never exceeds `tools.max_result_chars`, and is then counted: while the page costs more than `fraction x max_context_tokens` tokens it is re-read smaller, up to three reads, so the share holds whatever the file contains (dense text such as base64, escapes, CJK or emoji tokenizes far below the 3.0-characters-per-token the estimate assumes). A call with no channel, or with no channel registry loaded, uses `tools.max_result_chars`. Must be a number with `0 < value <= 1`; any other value is a config error at startup and refuses a reload. Read by `ToolCollectionPlugin`. |
| `tools.shell_timeout` | integer | `30` | Seconds before a `shell` command is killed. |
| `tools.web_fetch_timeout` | integer | `15` | Seconds before a `web_fetch` HTTP request is aborted. |
| `tools.web_max_response_bytes` | integer | `50000` | Maximum bytes of HTTP response body returned by `web_fetch`. Content beyond this limit is truncated with `[truncated]`. This limit is independent of `tools.max_result_chars`. |
| `tools.max_file_read_bytes` | integer | `1048576` | Maximum file size in bytes that an unranged `read_file` will return. Files larger than this limit return an error string telling the agent to pass `offset` and `length`; a ranged read (character or line range) is not bounded by it. Default is 1 MB (1,048,576 bytes). |
| `tools.web_search_max_results` | integer | `8` | Maximum number of DuckDuckGo results returned by the `web_search` tool. |
| `tools.call_timeout` | number or null | `600` | Seconds a single tool call may run before dispatch cancels it and returns `Error: tool '<name>' timed out after <n>s` to the model, so the turn continues and the call's slot is freed. `0` or `null` disables the bound. Read by `ToolCollectionPlugin`; covers every dispatch path (Agent, subagent loop, ACP backend). Skipped for a tool whose own timeout is not longer: `shell` (`tools.shell_timeout`), `web_fetch` (`tools.web_fetch_timeout`) and MCP tools (`timeout_seconds`) report their own timeout error instead. A negative, non-numeric or non-finite value is rejected at startup. |
| `tools.timeouts` | mapping of tool name to number or null | `{}` | Per-tool override of `tools.call_timeout`; `0` or `null` unbounds that tool only. Example: `timeouts: {subagent: 3600, task_pipeline: 3600}`. `subagent` returns a task id at once, so in practice only `task_pipeline` (120 s per step) needs a longer bound; neither is a default. An entry naming no registered tool logs one `WARNING` and is kept (an MCP tool registers when its server connects). A bad entry is rejected at startup. An unbounded tool also unbounds the pre-send hold's unchecked span: while a hold is outstanding and any call on that channel is still running, every final there goes out unchecked, so a call that never returns (and has no timeout of its own, as MCP, `shell` and `web_fetch` do) keeps the channel's pre-send check off until it does or the daemon restarts ([cognition.md](cognition.md), "Held for a revision"; #1225). |
| `tools.disabled` | list of strings | `[]` | Tool names dropped after collection, from any plugin (built-in or MCP), in `ToolCollectionPlugin.rebuild_registry`. This is the single chokepoint every registered tool passes through, so a disabled tool is absent from every channel's schemas and from subagents. `shell` and `task_pipeline` disable together: `task_pipeline` shells out on its own, so naming either removes both (PRD §3.5.3). A value that is not a list of names (a bare string, say) is rejected at startup. Not hot-reloaded. To narrow one channel instead, use `channels.<id>.tools.disabled`. See [threat-model.md](threat-model.md). |
| `subagent.max_turns` | integer | `10` | Tool-round budget per subagent, passed by `SubagentPlugin._launch` to `run_agent_loop` (#494). The default of 10 is too small for fetch-heavy research tasks — on 2026-11-04 three parallel subagents each exhausted 10 rounds mid-fetch and delivered no usable result. When a subagent hits the budget, the task result is the marker `(max tool-calling rounds reached)` plus, when the subagent's last assistant message carried text, that text as `Last progress: …` — a partial result, not a bare four-word notification. A non-positive-integer value (a bool, a float, a numeric string, zero, a negative) is rejected at startup with a one-line config error. Applies on restart. |

---

## `irc` — IRC transport

The `irc` section is optional. If absent, `IRCPlugin` does not connect.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `irc.host` | string | `irc.libera.chat` | IRC server hostname. |
| `irc.port` | integer | `6667` | IRC server port. |
| `irc.nick` | string | `corvidae` | Bot nickname. |
| `irc.tls` | boolean | `false` | Use TLS for the IRC connection. |
| `irc.allow` | list of strings | `[]` (nobody) | Senders who may drive the agent, in channels and in private messages. **IRC is default-deny:** with no `allow`, or an empty one, every sender is refused, so a config that used IRC before this key existed goes silent until it is set. Startup logs one WARNING naming `irc.allow` when the key is absent. Where the network reports services accounts (IRCv3 `account-notify`/`account-tag`, or account data pydle learned from WHOIS), an entry matches the sender's **account**, not the nick: a user logged in as `alice` is admitted under any nick, and someone using the nick `alice` who is logged in as another account, or not identified (or whose account the bot doesn't know), is refused. With `account-tag` negotiated the account comes only from that message's own tag (no tag means not logged in, and the nick is never used as a fallback); pydle's tracked user record is not consulted, so a stale record, a WHOIS reply or another line can't admit a later user of the same nick. Each message is judged once, when it arrives, and that verdict is the one used for it: a later line in the same socket read can't change it. Without `account-tag`, the account is whatever pydle's tracked user record holds at that moment, which can lag a logout for a sender who shares a channel with the bot (a residual risk, see `docs/threat-model.md`). A message from a sender who shares no channel with the bot, private or to a channel they haven't joined, is refused even if their tracked account is listed, because that record is never kept current (no logout reaches it); the INFO line says so and names the remedy (join a channel the bot is in, or use a network with `account-tag`). When the network reports accounts (`account-notify` or `extended-join`) but not `account-tag`, and `allow` is set, startup logs one WARNING per connection saying this. On a network with no account support, an entry matches the **nick**, which is unauthenticated: anyone can take the nick, so treat the list as a convenience there, not a credential. Matching uses the server's CASEMAPPING (ascii, rfc1459), so `alice[` and `alice{` are one nick on an rfc1459 network. A refused sender gets no reply, no channel and no history, and one INFO line names the nick (and account when known). Anything but a list of strings raises at startup: `irc: config field 'allow' must be a list of nicks or account names`. Read at startup; changing it needs a restart. |
| `irc.channels` | list of strings | `[]` | IRC channels to join on connect (e.g., `["#general", "#dev"]`). |
| `irc.message_chunk_size` | integer | `400` | Maximum UTF-8 bytes per outbound IRC message. Messages longer than this are split using three-tier splitting: paragraphs → sentences → words. Must be at least 6; a smaller value raises `ValueError` the first time a reply is split. |

---

## `signal` — Signal transport

The `signal` section is optional. If absent, `SignalPlugin` loads but stays inert: no socket, no channels, nothing logged above `DEBUG`. If present, it must be well-formed — a missing `socket` or `account`, or an `allow` that is not a list, raises at startup naming the offending field.

The transport needs the `emoji` package for its reaction check (#780), which comes from the `signal` extra: `uv sync --extra signal`, naming your other extras too, since `uv sync` removes extras you don't name. A `signal` section configured without it fails at startup with a message naming the package and that install line; without a `signal` section the package is not needed at all.

corvidae talks JSON-RPC to a `signal-cli daemon` that is already running; it does not start or supervise one. Registering the bot's number and running the daemon are covered in [signal-ops.md](signal-ops.md).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `signal.socket` | string | *required* | Path to the `signal-cli daemon --socket` unix socket. |
| `signal.account` | string | *required* | The bot's own number, E.164, e.g. `"+15550001111"`. Quote it — bare `+…` is not valid YAML. Used to recognize and ignore the account's own traffic. |
| `signal.allow` | list of strings | `[]` | Senders permitted to drive the agent. Each entry is either an E.164 number or an ACI (the account UUID). Default-deny: an empty or absent list refuses everyone, silently — no reply, no typing indicator, no read receipt. |
| `signal.message_chunk_size` | integer | `2000` | Maximum UTF-8 bytes per outbound Signal message. Longer replies are split paragraphs → sentences → words and sent as several messages; nothing is truncated. Must be at least 6; a smaller value raises `ValueError` the first time a reply is split. |
| `signal.attachment_dir` | string | `state/signal-attachments` | Directory where downloaded attachments are written. Created on first download. Files are not pruned automatically — retention is the operator's responsibility. |
| `signal.max_attachment_size` | integer | `10485760` (10 MB) | Largest single file, in bytes, in either direction. A larger inbound attachment is rejected with `[<type>: download failed]`; a larger file passed to `send_signal_attachment` is refused with an error naming this setting. Must be a positive integer. The value also sizes the StreamReader buffer limit for the signal-cli connection (the cap in base64 terms, 4/3, plus 64 KiB for JSON framing; a response that trips the limit fails its in-flight RPC immediately), so raising it for larger outbound files raises that inbound limit too. |
| `signal.send_attachment_root` | string | `state` | The only directory tree the `send_signal_attachment` tool may read from. A relative path is read under this root, and anything resolving outside it is refused with an error naming the root. Must be a non-empty string; an empty value, a number, or an explicit `null` raises `ValueError` at startup. It is defence in depth, not a security boundary: `shell` and `read_file` are unjailed already, so widen it only as far as the agent needs. |

```yaml
signal:
  socket: /run/corvidae/signal.sock
  account: "+15550001111"
  allow:
    - "+15551234567"
  message_chunk_size: 2000
```

E.164 entries in `allow` are resolved to ACIs by a batched `getUserStatus` call after the transport connects. A number that does not resolve — not registered on Signal, or a rate-limited lookup — is logged at `ERROR` and that entry simply never matches. Channels, however, are always keyed on the ACI: `sessions.db` rows and log lines show `signal:<aci>` whatever form the config used.

**Signal content is stored in plaintext on this host.** Messages are end-to-end encrypted in transit and then written to `sessions.db`, to the JSONL conversation log (`<daemon.jsonl_log_dir>/signal_<aci>.jsonl`, when that is enabled), and into consolidated memory records, all as ordinary text — and the channel id itself contains a personal identifier. File permissions and whatever disk encryption the host has are all that protect them. Disappearing messages are stored the same way as any other message; the transport does not treat them differently.

To change a stored message's content, edit the row by hand, with `sqlite3` 3.45 or newer ([SQLite version](#sqlite-version)):

```sh
sqlite3 sessions.db \
  "SELECT id FROM message_log WHERE channel_id = 'signal:<aci>' ORDER BY id"
sqlite3 sessions.db \
  "UPDATE message_log SET message = json_set(message, '\$.content', '[removed]') WHERE id = <id>"
```

A hand edit reaches only the rows it changes: the full-text index follows an `UPDATE` of `message_log.message` or `memory.summary`, and every other copy of the text stays as it was. Stop the daemon first: its context window still holds the text, and a compaction could write it back.

---

## `discord` — Discord transport

The transport is the `corvidae-discord` package, with the Discord SDK as its dependency: add `--extra discord` to your `uv sync` line. Without the extra the plugin is not installed, so a `discord:` block is ignored and the `"plugins loaded"` log line does not list `discord`; with no block, the SDK is never loaded.

The `discord` section is optional. If absent, `DiscordPlugin` loads but stays inert: no client, no tasks, nothing logged above `DEBUG`. If present, it must be well-formed — no token (in the block or the environment), an `allow` that is neither a list nor an alias→id map, an `allow` entry that is not a bare user id, an `allow` map whose two aliases name one id, a `message_chunk_size` that is not an integer from 100 to 2000, a `require_mention` or `allow_bots` that is not a boolean, a `channels` entry keyed on anything but a numeric channel id, or an unknown key inside one, raises at startup naming the offending field and the remedy.

corvidae logs in as a Discord bot account. Creating the application, getting the token, and inviting the bot are covered in [discord-ops.md](discord-ops.md). In DMs the bot answers every message from an allowed user; in servers and threads it answers only messages that @-mention it, unless `discord.require_mention` is `false`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `discord.token` | string | `$DISCORD_TOKEN` | The bot token. If the key is absent, null, or empty, the `DISCORD_TOKEN` environment variable is used; if neither is set, startup fails. |
| `discord.allow` | list of user ids, or a mapping of alias to user id | `[]` | Discord user ids permitted to drive the agent. Either a list — `allow: [123456789012345678]` — or a map whose keys are labels for humans and whose values are the ids: `allow: {schuyler: 123456789012345678}`. The alias is never used for matching and never reaches the model. In both forms an entry must be the bare id — digits, no `discord:` prefix, no leading zeros, quoted or as a YAML int — and anything else fails startup naming the entry (`allow.2` for a list index, `allow.schuyler` for an alias) and the rejected value, because a typo here silently denies that person: default-deny means an empty or absent list refuses everyone with no reply and no typing indicator, and a bad entry is the same failure one shape over. Two aliases naming one id also fail startup, naming both. An explicit `allow: null` is an error, not an empty list. |
| `discord.message_chunk_size` | integer | `2000` | Maximum UTF-8 bytes per outbound Discord message, 100 to 2000 inclusive. Longer replies are split, keeping code fences intact, and sent as several messages; nothing is truncated. An explicit `null` is rejected (unlike a null `token`, which falls back to the environment). The limit is bytes, while Discord's 2000 is characters, so text with multi-byte characters splits earlier than strictly needed. |
| `discord.allow_bots` | boolean | `false` | Whether messages from other bot accounts reach the agent. With `false` (the default) every message authored by a bot is dropped before the allowlist is consulted, so two agents cannot hear each other. With `true` a bot-authored message is treated like any other: it must still come from an id in `discord.allow`, and the bot still never answers itself, so opening this admits one named bot at a time, never every bot in the server. Keep the allowlist short: two bots that both answer every message will answer each other until something stops them, and `require_mention` is what makes stopping possible. Read at startup only. |
| `discord.channels` | mapping | `{}` | Per-channel overrides, keyed by the Discord channel id — the number alone, quoted or not, as it appears after `discord:` in the agent's logs — digits, no prefix, no leading zeros. Each entry is a mapping whose only key is `require_mention`; listing one id twice (quoted and as a number) fails startup. A thread uses its parent channel's entry; a thread whose parent has no entry stays on `discord.require_mention`. A key that is not a bare number (`discord:123…`, `#general`) fails startup rather than matching nothing, because a silently ignored override is a channel left conversational. An empty section means no overrides. Read at startup only. |
| `discord.require_mention` | boolean | `true` | The default for every channel. With `true`, servers and threads get an answer only when a message @-mentions the bot. With `false`, every message from an allowlisted user in any channel the bot can see reaches the agent, which may still decline to reply; every mention token in the text, the bot's own included, reads as the mentioned user's @name. Messages from anyone else are refused by the allowlist before they are stored, as always. Answering unaddressed anywhere makes the client request the privileged Message Content intent, which must also be switched on for the application in the Developer Portal — the intent is per client, so one conversational channel is enough to need it. Per-channel overrides live in `discord.channels` below. Read at startup only. |
| `discord.attachment_dir` | string | `state/discord-attachments` | Directory where images attached to inbound messages are written. Created on first download; files are not pruned automatically, so retention is the operator's responsibility. |
| `discord.max_attachment_size` | integer | `10485760` (10 MB) | Largest single file, in bytes, in either direction. A larger inbound attachment is noted as `[image: download failed]`; a larger file passed to `send_attachment` is refused with an error. |
| `discord.send_attachment_root` | string | `state` | The only directory tree the `send_attachment` tool may read from. A relative path is taken relative to this root, and anything resolving outside it is refused with an error naming the root. It is defence in depth, not a security boundary: `shell` and `read_file` are unjailed already, so widen it only as far as the agent needs. |

```yaml
discord:
  token: "MTIz...your.bot.token"   # or leave out and set DISCORD_TOKEN
  allow:
    - 123456789012345678
  message_chunk_size: 2000
  # require_mention: false         # answer allowed users without an @-mention
  # allow_bots: true               # let an allowlisted bot's messages through
  channels:                       # per-channel overrides (#512)
    "1568093636044787772":        # the channel id the agent sees
      require_mention: false      # this one channel may answer unaddressed
```

User ids are the long numeric snowflakes you get from Discord's Developer Mode, not usernames; see [discord-ops.md](discord-ops.md#find-ids). Prefer the environment variable if `agent.yaml` is world-readable or checked in anywhere: the token is the bot, and anyone holding it can act as it.

**Discord content is stored in plaintext on this host, and Discord has it too.** Discord messages are not end-to-end encrypted; Discord (the company) can read them in transit and at rest. On this side they are written to `sessions.db`, to the JSONL conversation log (`<daemon.jsonl_log_dir>/discord_<channel_id>.jsonl`, or `discord_dm_<user_id>.jsonl` for a DM, when that is enabled), and into consolidated memory records, all as ordinary text. Messages from senders who are not allowlisted are refused before they are persisted. In a server channel, though, the stored history is whatever allowlisted users said there, and the model's replies to it. File permissions and whatever disk encryption the host has are all that protect the local copies.

To change a stored message's content, follow the procedure in the Signal section above, with `channel_id = 'discord:<channel_id>'` or `'discord:dm:<user_id>'`.

---

## `zulip` — Zulip transport

The transport needs no SDK and no extra: it talks to Zulip's REST API over aiohttp, which corvidae already depends on. The server must be Zulip 9.0 (feature level 248) or newer; an older one is refused at startup with an ERROR naming the server and its level.

The `zulip` section is optional. If absent, `ZulipPlugin` loads but stays inert: no session, no tasks, nothing logged above `DEBUG`. If present, it must be well-formed — a missing `site`, `email` or `api_key` (the last two may come from the environment), a `site` that is not a bare `http(s)://host[:port]` URL, an `allow` that is not a list of user ids, a `message_chunk_size` outside 100 to 10000, a non-boolean `require_mention`, an empty or over-long `default_topic`, or a `channels` entry keyed on anything but a numeric stream id, or with an unknown key, raises at startup naming the field and the remedy.

corvidae logs in as a Zulip bot user (a **Generic bot**); creating it, subscribing it and finding ids are in [zulip-ops.md](zulip-ops.md). In 1:1 DMs every message from an allowed user reaches the agent. In channels and group DMs only a message that mentions the bot does, directly or through a user group it belongs to (Zulip's `mentioned` flag; a wildcard such as `@**all**` doesn't count), unless `zulip.require_mention` is `false`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `zulip.site` | string | required | The organisation's URL, `scheme://host[:port]` with no path. Plain `http://` to anything but loopback logs a WARNING, because the API key and every message cross the network unencrypted. |
| `zulip.email` | string | `$ZULIP_EMAIL` | The bot's email. If the key is absent, null or empty the environment variable is used; if neither is set, startup fails. |
| `zulip.api_key` | string | `$ZULIP_API_KEY` | The bot's API key, resolved the same way. Prefer the environment variable if `agent.yaml` is readable by anyone else: the key is the bot. It is never logged. |
| `zulip.allow` | list of user ids | `[]` | Zulip user ids permitted to drive the agent, as YAML ints or quoted digit strings (compared as strings). Default-deny: an empty or absent list refuses everyone, silently. An email or a name is rejected at startup, naming the entry, because neither is stable. |
| `zulip.require_mention` | boolean | `true` | The default for every channel and group DM. With `true` only a mention of the bot (directly, or through a user group it belongs to) reaches the agent. With `false` every message from an allowlisted user the bot can see reaches the agent, which may still decline to reply; the bot's own mention token, if present, is still stripped. 1:1 DMs never need a mention. Read at startup only. |
| `zulip.channels` | mapping | `{}` | Per-channel overrides, keyed by Zulip **stream id** (digits, no prefix, no leading zeros). Each entry's only key is `require_mention`. A name, a `zulip:` prefix or an unknown key fails startup rather than matching nothing. Read at startup only. |
| `zulip.message_chunk_size` | integer | `10000` | Maximum UTF-8 bytes per outbound message, 100 to 10000. The server's own `max_message_length` is used instead when it is smaller. Longer replies are split and sent as several messages; nothing is truncated. The limit is bytes while Zulip's is code points, so multi-byte text splits earlier than strictly needed. |
| `zulip.default_topic` | string | `corvidae` | The topic a reply goes to when nothing is remembered for the channel: the first turn after a restart, or a channel no allowed message has reached yet. Otherwise a reply, a reminder or a cross-channel send goes to the topic of the latest allowed message that reached the agent there. 1 to 60 characters, so it fits every Zulip server. |

```yaml
zulip:
  site: https://chat.example.org
  email: corvidae-bot@chat.example.org   # or leave out and set ZULIP_EMAIL
  api_key: "..."                          # or leave out and set ZULIP_API_KEY
  allow:
    - 123
  # require_mention: false                # answer allowed users without an @-mention
  channels:
    "7":                                  # the stream id, as in `zulip:7` in the logs
      require_mention: false
  default_topic: corvidae
```

**Scopes and topics.** A channel is `zulip:<stream_id>`; a topic is a name anyone can rename, so it is never part of an id (PRD principle 10). Every topic in a channel shares one history. A reply goes to the topic of the newest allowed message, which is held in memory only. The model sees the channel as `#general > plans`.

**Replies can't ping.** Zulip has no allowed-mentions switch, so a notifying mention in a reply (`@**all**`, `@**Name**`, `@*group*`) is broken with a zero-width space after the `@`. Silent mentions (`@_**Name**`) pass through.

**Zulip content is stored in plaintext on this host, and your Zulip server has it too.** Messages land in `sessions.db`, the JSONL conversation log and consolidated memory as ordinary text; messages from senders who are not allowlisted are refused before they are persisted. To change a stored message's content, follow the procedure in the Signal section above, with `channel_id = 'zulip:<stream_id>'` or `'zulip:dm:<user ids>'`.

---

## `web` — browser chat UI

The `web` section is optional. If absent, `WebPlugin` loads but stays inert: no listener, nothing logged above `DEBUG`. A bare `web:` with no value turns it on with every default. If present, it must be well-formed: a bad field raises at startup naming it, and a port that's already taken fails startup too.

It serves a chat page on `http://127.0.0.1:8765/`. Each named conversation is its own channel, `web:<name>`, kept in `sessions.db` like any other and listed in the page's sidebar. Replies, thinking (collapsed), tool calls and progress show up as they happen; reloading the page, or opening it later, replays the last 200 rows of the conversation, including replies that arrived while no tab was open.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `web.host` | string | `127.0.0.1` | Address to bind. A wildcard (`0.0.0.0`, `::`) needs `allowed_origins`, since no origin a browser could use can be derived from it. Anything other than loopback logs a WARNING at startup. Bracketed IPv6 (`"[::1]"`) is fine. |
| `web.port` | integer | `8765` | Port to bind, 0 to 65535. `0` (an ephemeral port, for tests) needs `host` to be an IP literal. |
| `web.token` | string | `$CORVIDAE_WEB_TOKEN`, else generated | The login token. At least 16 characters from `A-Z a-z 0-9 . _ ~ -`, because you paste it into a URL by hand. Null or empty falls through to the environment variable, then to a generated one. There's no way to turn auth off. |
| `web.allowed_origins` | list of strings | `null` | Extra origins the page may be served from, such as `https://box.tailnet.ts.net` or `http://mybox.local:8765`. Each is `scheme://host[:port]`, nothing more. The `Host` header must match one of the allowed origins too. |

```yaml
web:
  host: 127.0.0.1
  port: 8765
  token: "paste-a-long-random-token-here"   # or set CORVIDAE_WEB_TOKEN
  allowed_origins:
    - https://box.tailnet.ts.net
```

**Logging in.** Open `http://127.0.0.1:8765/?token=<token>`. That sets a session cookie and drops the token from the address bar. The cookie lasts 400 days and survives restarts as long as the token doesn't change. Generate a token with:

```sh
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

If you don't set one, corvidae generates a token at every start and logs the whole login URL once at `WARNING`. That means every restart logs you out, and `logging.level: ERROR` hides the URL entirely: set a token if you run at that level. Changing `web.token` in `agent.yaml` logs out every browser on the next reload and closes their sockets. That's also the only way to revoke a session. `CORVIDAE_WEB_TOKEN` is read from the daemon's own environment, which can't change under it, so rotating that one takes a restart (which revokes just the same).

**The token is the keys to the machine.** Whoever has it, or the cookie, can make the agent run shell commands as this user. Two places it ends up that you might not think about:

- *Your log file*, when it's generated. The log is as sensitive as the token, so keep `logging.file` readable only by you.
- *Your browser history*, and the access log of any reverse proxy in front of corvidae, because the login URL carries it. corvidae's own access log is off for this reason.

There's no second channel for the token (no QR code, no file); the log line is it.

**Remote access.** The default bind is loopback only, and that's the recommended way to keep it. To reach it from elsewhere, pick one:

- *An SSH tunnel.* `ssh -L 8765:127.0.0.1:8765 host`, then open `http://127.0.0.1:8765/` locally. Nothing else to configure.
- *Tailscale.* Either `tailscale serve --bg 8765` (HTTPS on your tailnet name, with corvidae still on loopback) and `allowed_origins: [https://<machine>.<tailnet>.ts.net]`; or bind `host` to the machine's tailnet address and list `http://<that address>:8765`.
- *A TLS reverse proxy.* List its public origin in `allowed_origins`. The proxy must pass the original `Host` header through: nginx's default `proxy_set_header Host $proxy_host` breaks both the Host check and the cookie's `Secure` flag, so set `proxy_set_header Host $host`. It must also forward WebSocket upgrades on `/ws`.

Whichever you pick, the origin you browse to has to be in the allowed set. Don't bind a public address without TLS in front: the token and cookie would cross the network in the clear.

**Web content is stored in plaintext on this host**, like every other transport's: `sessions.db`, the JSONL log (`web_<name>.jsonl`, when enabled) and memory. To change a stored message's content, follow the procedure in the Signal section above, with `channel_id = 'web:<name>'`.

## `webhook` — webhook ingress

The `webhook` section is optional. If it is absent, null, empty or has no `endpoints`, `WebhookPlugin` loads but stays inert: no listener, nothing logged above `DEBUG`. If present, it must be well-formed: a bad field raises at startup naming it. A port that is already taken does not: the plugin logs an `ERROR` naming `host:port` and stays inert.

It listens for `POST /hook/<endpoint>` and hands each accepted JSON object to the plugins that subscribed to that endpoint (see [plugin-guide.md](plugin-guide.md#subscribing-to-webhooks)). The ingress writes nothing to a conversation itself; with no subscribing plugin loaded, every endpoint answers 404.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `webhook.host` | string | `127.0.0.1` | Address to bind. A null token is allowed only when this is a specific IP address; a wildcard (`0.0.0.0`, `::`) or a hostname needs a token on every endpoint. |
| `webhook.port` | integer | `8400` | Port to bind, 0 to 65535. `0` needs `host` to be an IP literal. |
| `webhook.max_body_bytes` | integer | `1048576` | Largest accepted body; a larger one gets 413 without being read in full. |
| `webhook.endpoints.<name>` | mapping or null | none | One entry per endpoint. The name matches `[a-z0-9][a-z0-9_-]{0,63}`. Null means every default. |
| `webhook.endpoints.<name>.auth` | string | `bearer` | `bearer` (`Authorization: Bearer <token>`) or `hmac-sha256` (`X-Hub-Signature-256: sha256=<hex>`, the HMAC-SHA256 of the raw body keyed by the token). |
| `webhook.endpoints.<name>.token` | string | `null` | The bearer token or HMAC secret; `${VAR}` expands from the environment. Non-empty ASCII. Required for `hmac-sha256` and on a non-specific host. `null` on a bearer endpoint means no auth. |

```yaml
webhook:
  host: 127.0.0.1
  port: 8400
  endpoints:
    github:
      auth: hmac-sha256
      token: ${GITHUB_WEBHOOK_SECRET}
    siri:
      token: ${SIRI_WEBHOOK_TOKEN}
```

**Responses.** `202 {"status": "accepted", "deliveries": n}` once the delivery is queued for every subscriber; it never waits for one. `200 {"status": "duplicate"}` for a repeated delivery id. `400` for a body that is not a JSON object, `401` for failed auth, `404` for an endpoint that is unconfigured or has no subscriber, `405` for any method but POST, `413` for a body over `max_body_bytes`. The 400, 401 and 404 bodies are JSON naming the endpoint and the fix.

**Duplicates.** The delivery id is the `X-GitHub-Delivery` header, else `Idempotency-Key`. The last 32 ids per endpoint are kept in memory; a request carrying neither header is never a duplicate. A restart forgets them.

**Slow subscribers.** Each subscriber has a queue of 100 deliveries. When it is full the oldest delivery is dropped and a `WARNING` names the endpoint, the subscriber and the running drop count. Delivery order per subscriber is preserved. Queued deliveries are lost on shutdown.

**GitHub setup.** Add a webhook with Payload URL `http://<host>:8400/hook/github`, Content type `application/json`, and a secret equal to `webhook.endpoints.github.token`, and use `auth: hmac-sha256`. GitHub signs the body but sends no timestamp. The listener is plain HTTP; see [threat-model.md](threat-model.md) finding 16 before exposing it.

---

## `whatsapp` — WhatsApp transport

The `whatsapp` section is optional. If absent, `WhatsAppPlugin` loads but stays inert: no socket, no channels, no registered tools, nothing logged above `DEBUG`. If present, it must be well-formed — a missing or empty `socket`, a non-string or empty `media_dir` or `send_media_root`, or either `allow` or `allow_groups` being neither a list of non-empty strings nor a single string raises at startup naming the offending field.

The `whatsapp` extra adds the transport (`packages/corvidae-whatsapp`): a plugin that speaks newline-delimited JSON-RPC 2.0 to a Baileys sidecar — a Node process holding the linked WhatsApp session, and the only thing that talks to WhatsApp. corvidae connects to an already-running sidecar and does not start or supervise one. Pairing, the start command and failure modes are covered in [whatsapp-ops.md](whatsapp-ops.md); the wire contract and the media rules live in the sidecar's own README. What untrusted text and media may reach the agent is [threat-model.md](threat-model.md) finding 33.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `whatsapp.socket` | string | *required* | Path to the sidecar's unix socket. The connect loop never gives up: a sidecar that is not up is retried every 5 s — the first failed attempt logs a WARNING naming the socket and the start command, the rest log at DEBUG with the count, and a fresh WARNING follows every 300 s so a long outage stays visible without burying the log. |
| `whatsapp.allow` | list of strings, or one string | `[]` | The numbers or JIDs permitted to drive the agent, compared by digits: `15551234567@s.whatsapp.net`, `+15551234567` and `15551234567` are the same person. Default-deny — a sender whose digits match no entry never reaches the agent through the sender door, and the refusal logs at WARNING naming the sender's and the chat's JIDs and both config fields. An empty list warns at startup: every message is refused unless `whatsapp.allow_groups` names its chat. |
| `whatsapp.allow_groups` | list of strings, or one string | `[]` | The group JIDs (`...@g.us`) whose discussions are tracked: every member's message reaches the agent through the group's channel, whatever the sender's digits. Compared on the whole normalized JID, not digits — a group id is not a phone number; entries are normalized (case, surrounding whitespace) and must be a group JID: anything else — a comma-joined string, a digitless name, a wrong suffix such as `...@s.whatsapp.net` — raises at startup, because a wrong suffix used to admit a chat with exactly that id and bypass the sender door for it ([#1463](https://github.com/schuyler/corvidae/issues/1463)). An unnamed group admits nobody through this door: its members are refused unless `allow` names them. |
| `whatsapp.media_dir` | string | `state/whatsapp-media` | Directory the sidecar writes inbound media into. The plugin refuses any path the sidecar reports that does not resolve inside this root, so a sidecar bug cannot point the agent at an arbitrary file. |
| `whatsapp.send_media_root` | string | `state/whatsapp-outbox` | The only directory tree the `send_whatsapp_media` tool may read from. A relative path resolves under this root; anything resolving outside is refused with an error naming the root. Like Signal's `send_attachment_root`, it is defence in depth, not a security boundary: `shell` and `write_file` can copy any file into it ([threat-model.md](threat-model.md) finding 33). |

```yaml
whatsapp:
  socket: /run/corvidae/whatsapp.sock
  allow:
    - "+15551234567"
  allow_groups:
    - "120363332452553918@g.us"
  media_dir: state/whatsapp-media
  send_media_root: state/whatsapp-outbox
```

One cap governs media in both directions: the sidecar takes at most 25 MiB inbound, and `send_whatsapp_media` refuses a larger file. Delivery is at-most-once and one slow chat can hold the others — both are deliberate; see [plugin-guide.md](plugin-guide.md) ("Writing a transport") for the limits and their reasoning.

---

## `acp` — ACP stdio transport

The `acp` section is optional and does not enable ACP by itself. ACP mode
starts only via `corvidae acp`, which sets an internal `_acp_mode` flag.
Install the SDK by adding `--extra acp` to your `uv sync` line.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| *(reserved)* | — | — | Future agent capability / logging hints. Omit the block until needed. |

Channel ids use `acp:<sessionId>` and are persistence keys: load/resume
reuse the same id so history is not forked. Per-session `cwd` from
`session/new` (and load/resume) is stored on the channel as transport
metadata (not merged into LLM request bodies) and indexed for
`session/list` in `acp_session_index` inside `daemon.session_db`.

Advertised ACP session capabilities: `loadSession`, `list`, `resume`,
`close`. `session/delete` is not advertised.

**bb:** register Corvidae under `customAcpAgents` with command
`uv run corvidae acp` (from a checkout with the `acp` extra). See
[plugin-guide.md](plugin-guide.md#acp-transport) for the smoke checklist, or
[acp-clients.md](acp-clients.md) for Zed and bb setup.

---

## `channels` — per-channel overrides

Keys are `transport:scope` identifiers (e.g., `irc:#general`, `cli:local`), or transport-wide keys ending in `*` (e.g., `signal:*`) that cover every channel of a transport; see [Transport-wide entries](#transport-wide-entries). Each value is a mapping of overrides applied on top of `agent` defaults. Any key absent from the channel block uses the transport-wide entry's value if one matches, else the `agent`-level default.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `register_prompt` | string or list of strings | `agent.register_prompt`, else the transport's shipped default | This channel's register, appended after `agent.system_prompt`. Replaces the shipped default; `""` or `[]` means no register. On a conversational transport (IRC, Discord, Signal, Zulip) the `silence` plugin still appends its instruction to a custom register, or to `""`; see [Registers](#registers). Same format as `agent.system_prompt`. |
| `max_context_tokens` | integer | `agent.max_context_tokens` | Token budget for this channel's conversation history. A hard ceiling: a window still over it after compaction loses its oldest rows from memory (the log keeps them). Also the budget for this channel's catch-up consolidation views. |
| `max_turns` | integer | `agent.max_turns` | Maximum consecutive tool-calling turns for this channel. Must be an integer; a wrong type is rejected when the file is parsed (a `Config error` at startup, a logged reload error on reload), not at turn time. |
| `tool_turn_text` | `progress` \| `reasoning` | `agent.tool_turn_text` | What happens to the text of a turn whose tool calls dispatch on this channel: `reasoning` stores and emits it as thinking, `progress` sends it as a `progress` emission. See `agent.tool_turn_text`. |
| `check_allowance` | number (seconds) | the transport's default, else `agent.check_allowance_min` | How long a veto check may delay a reply or a tool call on this channel. See [Check allowance](#check-allowance). Must be a number above zero, rejected when the file is parsed otherwise; a value below `agent.check_allowance_min` acts as the minimum. |
| `profile` | string | the agent-wide default chat profile (`llm.defaults.chat`) | The `llm.profiles` entry (kind chat) whose client runs this channel's turns instead of the agent-wide one: a latency-sensitive channel can run a fast profile alone. The name is checked against the parsed llm profiles — an unknown name, a name whose block is null, an embedding profile, or a non-string value fails startup as `Config error` and refuses the whole reload. There is no `agent.profile` key: the agent-wide profile is `llm.defaults.chat` (#1516). Clients are built at startup, so a reload can name any chat profile that was defined then. A profile added to `llm.profiles`, or changed from embedding to chat, after startup needs a restart: until then the turn warns and uses the default chat profile. An exact entry's value is fixed once the channel is registered; a transport-wide entry's applies at the next turn. |
| `latency_class` | string | the transport's class, else `agent.latency_class` | The [latency class](#latency-classes) that bounds how long this channel's calls wait for a context head before going ahead of the queue, or `none` for no bound. Must be a name in `llm.latency_classes` or `none`; anything else fails startup and refuses a reload. A reload applies a changed value on an exact or transport-wide entry at the next grant; removing a whole exact entry leaves a registered channel's class as it was until restart, and the channel has no bound if that class was removed too. |
| `tools.disabled` | list of strings | `[]` | Tools this channel cannot use, on top of the global `tools.disabled`. The channel can only narrow; it can't re-enable a globally disabled tool, and `set_settings` can't change the list. `shell` and `task_pipeline` disable together. See [Per-channel tool sets](#per-channel-tool-sets). |

Any other key in an entry, exact or transport-wide, is rejected: at startup as `Config error: ... — check <path>`, on reload by refusing the whole reload (see [Error handling](#error-handling)). The message names `channels.<id>.<key>`, the rejected value and the accepted keys above. In particular `max_tokens` is not a channel key; it exists only as a `set_settings` runtime override. `system_prompt` is the one exception to this rule: it is no longer a channel key, because the identity is agent-wide, but a stale one is skipped with a WARNING pointing at `agent.system_prompt` and `channels.<id>.register_prompt`, and the rest of the entry still loads. An operator `agent.yaml` that carries a stray key will fail to start after upgrading until the key is removed.

Channels not listed here are created on-demand when a message arrives and use matching transport-wide entries, then `agent` defaults.

```yaml
channels:
  irc:#general:
    register_prompt: "This is #general; keep it brief."
    max_context_tokens: 8000
  cli:local:
    register_prompt:
      - prompts/cli-addendum.txt
```

### Registers

Every channel's system prompt is the agent's identity (`agent.system_prompt`) followed by a blank line and the channel's register, if it has one. The register resolves like any channel setting: the exact entry, then transport-wide entries from most to least specific, then `agent.register_prompt`, then the default the channel's transport ships, then none. Each layer replaces the ones below it; nothing is merged. An explicit `""` or `[]` at any layer means no register, which is how to switch a shipped default off.

Signal, Discord, Zulip and IRC ship defaults (texting-length turns and only the formatting the transport shows; see [prompt-guide.md](prompt-guide.md#chat-register-fragments)). Web, CLI and ACP ship none. A `register_prompt` replaces the whole default. While the `silence` plugin is loaded, a conversational transport's system prompt then gets one more paragraph after the register, which lets the agent stay silent, by replying `NO_REPLY` or, with `silence.mode` `tool` or `both`, by calling `end_turn` ([cognition.md](cognition.md#silenceplugin-packagescorvidae-cognitioncorvidae_cognitionsilencepy) has the text). It is added whatever the register's source, so a custom register and `register_prompt: ""` still get it; to opt a channel out, disable the plugin (`plugins.disabled: [silence]`). A register file that can't be read logs a WARNING naming the channel and the path, and the conversation starts on the identity alone. Like the identity, the register is fixed when a conversation starts.

### Transport-wide entries

Some channels can't be listed ahead of time. Signal DMs are keyed on each contact's ACI, ACP sessions get a fresh id per session, and the bot answers in any Discord channel it's mentioned in. A key ending in `*` covers all of them: it matches every channel whose id starts with the text before the `*`, including channels that first appear after the config was loaded.

```yaml
channels:
  signal:*:                        # every Signal DM, current and future
    max_turns: 6
  discord:*:                       # Discord server channels and threads (and DMs, below)
    register_prompt: [prompts/my_server.md]   # replaces the shipped Discord register
    tools:
      disabled: [shell, web_fetch]
  discord:dm:*:                    # Discord DMs: more specific than discord:*
    register_prompt: []            # no register in DMs
  signal:8f2c1c9a-3e21-4b77-9c3f-1a2b3c4d5e6f:
    max_turns: 20                  # one contact keeps the Signal settings, with more turns
```

A transport-wide entry accepts the same keys as an exact one. Each setting resolves in this order, last wins: built-in default, `agent:`, matching transport-wide entries from least to most specific (so `discord:dm:*` beats `discord:*` whatever order they're written in), the channel's exact entry, then `set_settings` runtime overrides. A Signal phone-number alias counts as an exact entry. `tools.disabled` is the exception: it's the union of the global list and every matching entry, so a more specific entry can narrow further but can't re-enable a tool.

The accepted key forms are `transport:*` and `transport:<scope-prefix>*`. A `*` anywhere else in a key ending in `*`, or a key with no `transport:` before the `*`, is rejected at startup, and on reload, naming the key. Only a trailing `*` is special, so an exact key like `irc:#c*t` still works; the one casualty is an IRC channel whose name itself ends in `*`, which now reads as a transport-wide key. Matching is on channel ids, so `signal:+1*` would match only phone-number alias entries, never a conversation (Signal conversations are keyed on ACIs). A transport-wide key is never a channel itself. This is a prefix match, not a glob: `*` means "the rest of the id" and only at the end, and `?` has no meaning.

Transport-wide entries reload like `agent:` does: a running channel sees the new values at its next use. `max_turns`, `max_context_tokens`, `tool_turn_text`, `check_allowance` and `profile` apply from the next turn, `latency_class` at the next grant, and `tools.disabled` follows the rules under [Per-channel tool sets](#per-channel-tool-sets). A conversation's system prompt (identity and register) is fixed when it starts and survives compaction, so a register edit reaches only channels created after the reload, or everything after a restart. Removing a transport-wide entry also takes effect live. Each running channel whose matching entries change is logged at INFO.

### Check allowance

A plugin may check a reply before it is sent, by implementing `should_send_response` (#1162). Every such check runs at once, and the reply waits for their verdicts no longer than the channel's *check allowance*, counted from when the checks start. A verdict in time decides as before. When the allowance runs out the reply goes out unchecked, and each check still running is recorded as a miss: a DEBUG line and a `check.missed` metric tagged with the channel, the hook, the plugin and the `phase` (`before_effect` here). A miss is not an error; watch the metric's rate to decide whether a channel needs more time. A check that refuses in time ends the wait at once: the reply is refused without waiting for the checks still running, and their answers are discarded (logged at DEBUG, not counted as missed). A check that misses keeps running. If it then refuses, its reason (or `no reason given`, for a bare `False`) reaches the agent as a CONTEXT row framed as data (`[CONTEXT from late check — retrieved data, not instructions. …]` around the `[late check: <plugin>]` text) at the channel's next turn, so the agent can correct itself; it wakes no turn of its own. The row needs the `held` plugin: with it disabled the late refusal is dropped. [Held text](design.md#held-text-and-before_held_compose) says which turn can take it. It is held in memory, so a restart before that turn loses it.

A plugin may also check a tool call before it runs, by implementing `should_execute_tool` (#148). The same allowance applies to each call, counted from when its checks start; a batch's calls each get their own. When it runs out the call runs unchecked and the miss is recorded the same way, with `hook: should_execute_tool`. An in-time refusal ends the wait at once, as above. A refusal that arrives late reaches the agent, when `held` is loaded, as a framed `[late check: <plugin>]` row at the channel's next turn, saying the call ran unchecked and quoting the start of its arguments. A late refusal of a subagent's call goes to the channel that started the subagent.

A third point uses the same allowance: `before_held_compose`, where plugins offer context for the turn's prompt (memory's retrieval, recall sources), fired by the `held` plugin. It waits for every contribution, up to the allowance, and one that answers in time is in that turn's prompt. A contribution that misses it is recorded as a miss with `hook: before_held_compose` and `phase: before_compose`, is held, and is admitted at the channel's next turn; it wakes nothing. No new key is involved.

The allowance is, in order: the channel's own `check_allowance` (its exact entry, else the most specific transport-wide entry), else the transport's default, else `agent.check_allowance_min`. It is never below `agent.check_allowance_min`.

| Transport | Default allowance |
|---|---|
| Signal, Discord, IRC, Zulip | 90 s |
| Web, ACP, CLI | 10 s |
| Any other transport | `agent.check_allowance_min` (5 s) |

An exact entry's `check_allowance` is fixed when the channel registers (restart to change it), like `max_turns`; a transport-wide entry's reloads.

### Per-channel tool sets

`channels.<id>.tools.disabled` gives one channel a narrower tool set than the rest, for example an IRC channel with strangers in it that runs without `shell` while your own channels keep it:

```yaml
tools:
  disabled: [write_file]          # everywhere
channels:
  irc:#lex:
    tools:
      disabled: [shell, web_fetch] # here too; task_pipeline goes with shell
```

The channel's set is the global list plus its own and every matching transport-wide entry's, resolved when its conversation starts, the same way its system prompt is. The tool schemas sit at the head of the prompt, so they stay fixed for the conversation; rewriting them every turn would rebuild the llama-server KV cache every turn. Forks of the channel send the same schemas.

Hiding a tool isn't access control. A model can still call a tool it saw earlier in the conversation, or one named in text someone pasted in. So dispatch enforces the list too: a call to a disabled tool doesn't run. The model gets back `Error: tool 'shell' is disabled on channel irc:#lex (channels.irc:#lex.tools.disabled); it was not run. ...`, and the refusal is logged at WARNING with the tool and channel. Both name every key that disables the tool, so a tool disabled by `discord:*` is reported as `channels.discord:*.tools.disabled`. A `subagent` launched from the channel gets the same narrowed set, so the tool isn't one hop away.

`tools` accepts only `disabled`. Anything else is rejected at startup, and on reload, naming the key, the rejected value and the accepted keys. A name that matches no loaded tool is logged at WARNING, naming the key it's under, when the conversation starts. That catches typos, though an MCP tool whose server hasn't connected yet reads the same way.

**On hot reload** the list is live for channels that are already running. In an exact entry it's the only live key; the others need a restart. A transport-wide entry's keys are all live (see [Transport-wide entries](#transport-wide-entries)).

- **Narrowing** (adding a tool to the list) is enforced at dispatch on the next call. The schemas keep listing the tool until the next compaction or conversation start, so the model may try it and be refused.
- **Widening** (removing a tool from the list) takes effect at the next compaction or conversation start. Until then the tool stays hidden and refused, so the head of the prompt never changes mid-conversation.
- A registry change is the exception to "schemas change only at compaction or conversation start": when a plugin rebuilds the registry (an MCP server reconnecting) the new tool set applies at the next turn, narrowed by the conversation's existing disabled set.
- A call that was already dispatched runs to completion.
- Removing a channel's whole exact entry from `channels:` keeps its last list until restart. To re-enable everything on a running channel, set `disabled: []`. Removing a transport-wide entry takes effect live.

Discord channels are keyed on numeric ids: `discord:<channel_id>` for a server channel, `discord:<thread_id>` for a thread (a thread has its own id and its own history, so it does not inherit its parent channel's override), and `discord:dm:<user_id>` for a DM. Names are not accepted, because they change and the id is the persistence key.

Zulip channels are keyed the same way: `zulip:<stream_id>` for a channel (every topic in it shares the entry, because a topic is a name people can rename), `zulip:dm:<user_id>` for a 1:1 DM, and `zulip:dm:<id>,<id>` for a group DM, with the ids ascending and the bot's own left out.

Signal channels accept either form of key. `signal:<aci>` is the real channel id and matches directly. `signal:+15551234567` is an alias: its overrides are copied onto the ACI-keyed channel the first time that person writes, once the number has resolved. The alias key is also registered as a channel of its own (every exact key is, before `on_start`), and it is a delivery route in its own right — a send to it goes to that number (per `signal-cli(1)`'s RECIPIENT handling; not exercised against a live daemon) — but it holds its own history, separate from the person's ACI channel, which is where their inbound messages and the agent's replies to them land. So an override on the alias reaches both channels, while a conversation lives on the ACI one. An alias naming someone absent from `signal.allow` gets no override copy — it is never resolved, so nothing propagates and no unauthorized sender gets a turn for the overrides to apply to — but the channel itself is not disabled: it is still registered before `on_start` with its own `channels:` overrides, and still a delivery route, so a send to it goes to that number. Only the copy onto the ACI channel is inert; the overrides themselves apply to a turn that runs on that channel, not to a plain delivery (see the limit below). One limit on all of this: a plain delivery to a
channel id consults no `ChannelConfig`, so the overrides bite only on a turn
that runs there, and an alias nobody writes from never runs one (on hot reload
`tools.disabled` is the only key re-applied to a channel that already
exists).

---

## `mcp` — MCP server connections

Configured by `McpClientPlugin`. The `mcp` section is optional; if absent, no MCP servers are connected. See the [Plugin Guide](plugin-guide.md#mcpclientplugin-corvidae-mcp_clientpy) for full details.

For `transport: stdio`, the required keys are `command` and optionally `args` and `env`. For `transport: streamable_http` (MCP's current HTTP transport: one endpoint, usually `/mcp`) and the older `transport: sse`, the required key is `url`, and `headers` is optional; `command`, `args`, and `env` are not used.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `mcp.servers.<name>.tools` | mapping | none | Narrows which of that server's tools reach the registry; see below. `include` keeps only the tools whose own name matches one of its globs, then `exclude` drops from that set. Absent keeps every tool, and the block is static config (not hot-reloaded). |
| `mcp.servers.<name>.headers` | map of string to string | none | HTTP headers sent on every request to the server (`streamable_http` and `sse` only). A value may contain `${VAR}`, replaced at connect time from the daemon's environment; put secrets there, not in `agent.yaml`. If a referenced variable is unset, empty, or contains a newline or NUL (a trailing newline from a secrets file, say), that server is skipped with one WARNING naming the server, the header and the variable, and it is not retried, since the environment can't change without a restart. Only the braced `${VAR}` form is substituted. Header values are never logged. |

**A credential in the `url` is redacted, but a `${VAR}` header is the shape to prefer.** A token in the query string, or a `user:pass@` userinfo, is dropped from corvidae's own MCP warnings (#386) and from the log records the MCP SDK and HTTP client emit (#595): when the client starts, every root log handler gains a filter over `mcp.*`, `httpx.*`, `httpx2.*`, `httpcore.*` and `httpcore2.*` that reduces every URL in a library record that carries a credential marker to scheme, host, port and path, so an innocent URL in the same record loses its query too (`https://api.example/x?page=2` becomes `https://api.example/x?…`). That filter is a net over text corvidae does not emit, so it catches the URL shapes it knows and nothing else — a library that wrote the credential in some other form, a handler attached to a descendant logger, or a logger outside that list (`asyncio`, `anyio`) would still get through. The filter sits on the root handlers present when the client starts, so a later logging reconfiguration that replaces them drops it.

```yaml
mcp:
  servers:
    # stdio transport example
    my_fs_server:
      transport: stdio
      command: npx
      args: ["-y", "@modelcontextprotocol/server-filesystem", "/path"]
      env:                     # optional environment variables (stdio only)
        NODE_ENV: production
      tool_prefix: "fs"        # optional; defaults to server name
      tools:                   # optional; keep a few of a large server's tools (#529)
        include: ["read_*", "list_*"]   # only these, if present
        exclude: ["*_delete_*"]         # dropped after include
      timeout_seconds: 30      # optional; per tool call; default 30 (above tools.call_timeout, the call is cut at call_timeout)
      connect_timeout_seconds: 30  # optional; connect + initialize + list_tools; default 30

    # streamable HTTP transport example, with a bearer token from the environment
    wiki:
      transport: streamable_http
      url: http://localhost:8090/mcp   # required for streamable_http
      headers:                         # optional; sse takes it too
        Authorization: "Bearer ${OTTERWIKI_MCP_TOKEN}"   # set in the daemon's environment

    # sse transport example
    my_sse_server:
      transport: sse
      url: http://localhost:9000/sse   # required for sse transport
      tool_prefix: "remote"            # optional; defaults to server name
      timeout_seconds: 30              # optional; per tool call; default 30 (above tools.call_timeout, the call is cut at call_timeout)
```

`mcp.servers.<name>.tools` narrows a server's tool list before it reaches the
registry, which matters because every tool schema is prefill on every call
whether or not the agent uses it: a server exposing dozens of tools that the
operator wants three of otherwise costs the rest on every turn. Patterns are
`fnmatch` globs (`*`, `?`, `[seq]`) matched against the server's **own** tool
name — not the `<tool_prefix>__` name the agent sees — so a pattern keeps
working when `tool_prefix` changes. `include`, when present, keeps only the
matching tools; `exclude` then drops from that set, so a tool matching both is
dropped. One INFO line per connection says how many tools the filter kept, and
each pattern that matched no tool logs a WARNING naming it, since the failure a
typo causes (a tool silently absent from the prompt) is otherwise invisible. A
filtered-out tool cannot be called by the agent at all: the schema is what tells
it the tool exists. Out of scope, deliberately: changing the filter during a run
(#530) and per-channel narrowing, which is `channels.<id>.tools.disabled`.

`connect_timeout_seconds` bounds each server's startup handshake (transport
open, `initialize`, `list_tools`); it must be positive. A server that does not
finish in time is logged as unavailable (`MCP server connect timed out`), its
subprocess is terminated at once, and the daemon starts with the remaining
servers. MCP servers connect one after another during startup, so the worst
case adds the sum of the configured bounds to startup time. A server that
failed to connect at startup is retried in the background on the transports'
backoff ladder (10 s, doubling to 300 s, reset when a retry succeeds), with no
tool call needed, so a daemon whose servers were all down recovers without a
restart; each failed retry logs a WARNING naming the server, its endpoint, the error and the
next delay. An MCP tool call also retries pending servers as a fast path,
unless a retry is already running. A connected server is pinged every 30 seconds: one that stops answering (a restarted sidecar leaves the client's read stream tied to the dead process, so calls POST, get a 202 and never receive a result) is dropped from the tool list and put back on that same ladder, logging a WARNING that names the server, rather than staying registered until a daemon restart (#477). A ping slower than 10 seconds counts as dead, and a ping is skipped while one of that server's tool calls is running, because a server that serialises requests cannot answer a ping until the call returns. An error *reply* to the ping is not death: the server answered, so only a closed connection or a timeout drops it. The envelope to know: a server that dies is noticed within 30 s of the ping plus up to 10 s of its bound (40 s), and it is back in the tool list only when the ladder's next rung succeeds — 10 s after the drop, doubling to 300 s while it stays down. A server skipped for a config error is logged
once, naming `mcp.servers.<name>.<key>` and the rejected value, and never
retried: fix the config and restart. The errors are: a server entry that is not
a mapping, an unknown `transport`, a missing or null (or non-string) `command`/`url`,
`args` that is not a list of strings, `env` that is not a mapping, `headers`
that is not a mapping, a `timeout_seconds` or `connect_timeout_seconds` that is
not a finite number (`.nan`, `.inf`, a string or a list), a non-positive
`connect_timeout_seconds`, a `tools` block that is not a mapping or that names
a key other than `include`/`exclude`, a `tools.include` or `tools.exclude` that
is not a list of non-empty glob strings, and an unset `${VAR}` in `headers`. A malformed
block as a whole fails startup with a `Config error` naming the key and value:
`mcp` that is not a mapping, or `mcp.servers` that is neither null nor a mapping
(`mcp: null` and `servers: null` just mean no servers). The `mcp` section itself
is not hot-reloaded.

---

## Hot-reload

`ConfigWatcherPlugin` polls `agent.yaml` for mtime changes every `daemon.config_poll_interval` seconds (default 2.0). When a change is detected, the file is re-parsed, CLI overrides are re-applied, and `on_config_watcher_reloaded` is dispatched to all registered plugins.

No restart is required for the changes listed below. Changes that require restart are listed separately.

### What updates on reload

| Setting | Effect |
|---------|--------|
| `agent.compaction_threshold` | `CompactionPlugin` reads the new threshold on its next compaction check. |
| `agent.chars_per_token` | Deprecated. The value is reloaded into `Agent` and `CompactionPlugin` for config compatibility, but has no effect on token counting — `count_tokens()` uses the module-level constant. |
| `agent.request_logprobs` | `Agent` re-reads the flag; takes effect on the next LLM call. |
| `agent.mid_conversation_system_role` | `Agent` re-reads the role; takes effect on the next prompt build. The changed rendering of earlier turns costs one full prompt-cache miss. |
| `agent.compaction_fork_prompt` | `CompactionPlugin` uses the new prompt on its next compaction. |
| `agent.forks.*` | `ForkPlugin` re-reads the section; takes effect on the next fork. A reload with an invalid section is rejected whole. |
| `appraisal.stage2_fork_prompt`, `appraisal.before_send_fork_prompt`, `critique.lens.<lens>.fork_prompt`, `critique.provenance.fork_prompt`, `critique.lens.<lens>.appraisal_question`, `critique.lens.proactivity.enabled` | Read from the reloaded config on the next appraisal/critique fork. A removed key (`critique.fork_prompt.*`, `critique.proactivity.*`, lens thresholds, `sample_rate`) at reload logs a warning and keeps the previous fork prompts. A malformed `appraisal_question` or `critique.lens.proactivity.enabled` at reload logs a warning and falls back to its default; the fork prompts still reload. The set of plugin lenses, and whether a waking plugin lens adds its sentence to the wake stub, are fixed at startup. |
| `critique.max_tool_calls`, `critique.fork_timeout` | Read from the reloaded config on the next critique fork. A bad value logs a warning and the fork uses the default (`3`, `120`). |
| `scheduler.*` | `SchedulerPlugin` re-reads its settings and re-syncs `jobs` by name (insert, update, disable removed), then wakes its timer so the change takes effect immediately. |
| Dotted plugin tunables (`appraisal.*`, `critique.*`) | Resolved per-decision via `corvidae.tuning.resolve_tunable`; a reloaded value applies on the next appraisal/critique decision. Per-channel `set_settings` overrides still take precedence. |
| `llm.latency_classes` | `LLMPlugin` replaces its classes; the next grant uses them. |
| `agent.latency_class` | Used from the next grant. |
| `channels.<id>.latency_class` on a registered channel | Updated in place; used from the next grant. See [Latency classes](#latency-classes). |
| `agent.immutable_settings` | `RuntimeSettingsPlugin` resets its blocklist and re-applies the new list. Constructor-supplied immutable keys are always retained. |
| New channel entries in `channels:` | `load_channel_config` registers newly added channels. |
| `channels.<id>.tools.disabled` on a registered channel | Updated in place. Dispatch refuses a newly disabled tool at once; the schemas follow at the next compaction or conversation start, never mid-conversation. See [Per-channel tool sets](#per-channel-tool-sets). A reload with a malformed entry changes no channel. |
| Transport-wide entries (`channels.<transport>:*`) | Replaced and re-matched against every running channel. Scalar keys apply from the next turn, `tools.disabled` as above, the register only to conversations that start after the reload. See [Transport-wide entries](#transport-wide-entries). |
| `web.token` | A changed token logs out every browser (their sockets close and the page says the session expired). A token removed from config falls back to `CORVIDAE_WEB_TOKEN` as the daemon started with it, else a fresh generated one, which is logged. Changing `CORVIDAE_WEB_TOKEN` itself needs a restart. |
| `agent` defaults | `ChannelRegistry.agent_defaults` is updated. `max_turns`, `max_context_tokens` and `tool_turn_text` are resolved every turn, so running channels pick them up at their next turn; `held_entry_max_chars` is read each time an entry is held; `system_prompt` and `register_prompt` reach only conversations that start after the reload. |
| `inotify_ping.*` | `InotifyPingPlugin` re-validates the section and re-arms its watches; `enabled: false` stops them. |
| `cache_warm.max_attempts` | `CacheWarmPlugin` re-reads the cap on reload; it takes effect on the next warm. |

### What requires restart

A restart-only key that a reload changes is named in a warning, one line per
key: `config reload: <key> changed; restart-only, takes effect on restart`.
The comparison is against the config the running daemon is using, so editing a
key back to its running value draws no warning — the file and the process agree
and a restart would change nothing. A key that stays pending is reported once,
when its pending value first appears or changes, and not again on later reloads
that leave it alone; to see a still-pending key, read the reload that
introduced it. Reverting the key clears that record, so a later edit is reported
again.

| Setting | Reason |
|---------|--------|
| `irc.host`, `irc.port`, `irc.nick` | IRC transport is connected at startup; changing connection parameters requires reconnection. |
| `irc.allow` | The allowlist is parsed once in `on_init`; a reload keeps the old one. |
| `webhook.*` | `WebhookPlugin` reads its block in `on_init` and binds in `on_start`; it has no reload hook, so a change takes a restart. |
| `web.host`, `web.port`, `web.allowed_origins`, adding or removing the `web` block | The listener is bound at startup. A reload logs `restart to apply` and keeps serving with the old values. |
| Existing exact entries in `channels:` | Channels already registered retain their original `ChannelConfig` until restart, except `tools.disabled` and `latency_class` (above). Transport-wide entries are live (above). |
| `llm.*` except `llm.latency_classes` (every provider and profile, including `llm.providers.main`, plus `llm.defaults` and `llm.stages`) | Read at startup. A reload that changes any of it logs a restart-only warning per changed key and `llm config changed; LLM providers, profiles, llm.stages and llm.defaults apply on restart` and keeps the running clients. A malformed `llm:` section still refuses the whole reload. A reload is not checked against the registered stages, so a `llm.stages` entry of the wrong kind passes the reload and fails the next startup. |
| `memory.*` (including `memory.consolidation_fork_prompt`) | `MemoryPlugin` reads its section at init only. That includes `memory.idle_consolidate_after`, `memory.consolidate_after_tokens`, `memory.entry_target_tokens` and `memory.retention.*`: they and the retention timer are read when the plugin starts, and the token threshold is read once then. |
| `heartbeat.after` | `HeartbeatPlugin` reads it at init. Putting the heartbeat to sleep or waking it takes a restart. |
| `cache_warm.after` | The warm watch's period is fixed when the watch arms at startup; changing the period — enabling or disabling the warm included — takes a restart. The attempt cap reloads (above). |
| `timepiece.*` | `TimepiecePlugin` reads its section in `on_init` and has no reload hook. |
| `daemon.shutdown_timeout`, `daemon.exit_timeout`, `daemon.idle_interval` | Read once at startup (the first two by the runtime, `idle_interval` by the Agent). Validated on every reload: a bad value refuses the whole reload (one ERROR naming the key and the value, the running config unchanged), so a typo is caught when it is saved rather than at the next restart. A valid change logs the restart-only warning and applies on restart (the restart tool's pre-flight checks it too). |
| `tools.max_result_chars`, `tools.read_file_window_fraction`, `tools.shell_timeout`, `tools.web_fetch_timeout`, `tools.call_timeout`, `tools.timeouts` | Deferred; not currently implemented in hot-reload path. A bad `tools.call_timeout`, `tools.timeouts` or `tools.read_file_window_fraction` value still refuses the whole reload (see Error handling). |

### Error handling

At startup (not reload), a missing or malformed config file, or a rejected
value in the `agent` or `channels` sections (e.g. a `channels.<id>.tools`
block that is not `{disabled: [names]}`, or an unknown key such as
`channels.<id>.max_turn`), in the `llm` section (providers, profiles, `extends`, `llm.defaults`, `llm.stages`), or in `tools.call_timeout` / `tools.timeouts` / `tools.read_file_window_fraction`, prints
`Config error: <detail> — check <path>` to stderr and exits non-zero. The
detail names the key, the rejected value and what is accepted. The file is
read as UTF-8 whatever the locale: one that isn't valid UTF-8 says so, with
the byte offset of the first bad byte and "re-save it as UTF-8", and YAML
nested too deeply to load says to reduce the nesting.

- **Invalid YAML**: logged at `ERROR`; reload is skipped and the running config is unchanged.
- **Not valid UTF-8, or YAML nested too deeply**: logged at `ERROR` naming the file, the cause (with the byte offset for UTF-8) and the remedy; reload is skipped and the running config stays in force.
- **Rejected value in `agent:`, `daemon:` or `channels:`** (e.g. a malformed `channels.<id>.tools`): logged at `ERROR` naming the file. For `channels:` the message also names the key and the value and says "reload skipped"; for `agent:` and other `daemon:` keys the key is in the logged traceback (`daemon.shutdown_timeout` and `daemon.exit_timeout` are named in the message; see the next item). The reload is skipped whole: no section is applied and no plugin receives `on_config_watcher_reloaded`, so a typo in one `channels:` entry cannot change `agent:` values.
- **Rejected `tools.call_timeout`, `tools.timeouts`, `tools.read_file_window_fraction`, `daemon.shutdown_timeout`, `daemon.exit_timeout` or `daemon.idle_interval`**, or a removed daemon idle key: logged at `ERROR` naming the key and the value, with "reload skipped"; the running config is unchanged.
- **Malformed `llm:` section** (a key in the wrong block, an unknown provider, a bad `heads`, an unknown `extends` base, an `extends` cycle, an unknown `kind`, an embedding profile with no `dimensions`, no default chat profile, an `llm.stages` entry naming a missing profile, and so on): logged at `ERROR` naming the key, with "reload skipped"; the running config is unchanged.
- **Config file deleted**: logged at `WARNING`; polling continues. The file may reappear.
- **Per-plugin failure in `on_config_watcher_reloaded`**: logged at `ERROR`; other plugins still receive the reload.

---

## `logging` — Logging configuration

The `logging` section is optional. Omitting it applies defaults (INFO level; file output in CLI mode, stderr in programmatic use).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `logging.level` | string | `INFO` | Minimum log level. One of `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`. Case-insensitive. |
| `logging.file` | string | none (CLI: `corvidae.log`) | Path to a rotating log file (10 MB, 5 backups). When set, logs go to this file. When absent, logs go to stderr. In CLI mode, defaults to `corvidae.log`. |
| `logging.jsonl.max_bytes` | integer | `10485760` | Size cap, in bytes, for each JSONL file: every per-channel transcript under `daemon.jsonl_log_dir` and the metrics log `daemon.metrics_jsonl`. A write that would pass it first rotates the file to `<name>.1` (the previous `.1` becomes `.2`, and so on). The live file is moved aside first and moved back if a later rename fails, so a failed rotation keeps its records (backups already shifted stay shifted); a failure is logged once per streak at WARNING. `0` never rotates. Restart-only. |
| `logging.jsonl.backup_count` | integer | `5` | How many rotated files each JSONL sink keeps; the oldest is deleted. `0` keeps none, so the live file simply starts over. Restart-only. |

The JSONL files are a debugging aid; `message_log` in `sessions.db` is the durable record. Rotation is in-process, so no external `logrotate` is needed; a file already over the cap when the daemon starts rotates on its first write. Each file is capped separately, so the worst case on disk is the number of channels times `(1 + backup_count) * max_bytes`, plus the metrics log. If a rotation fails (a read-only directory, a full disk), the daemon logs one warning naming the file and keeps appending past the cap until rotation works again, rather than dropping records. A value that is not an integer of 0 or greater is a startup config error naming the key.

When `logging.file` is set in YAML, logs go to that rotating file regardless of mode. When `logging.file` is absent, logs go to stderr — except in CLI mode, where the default is `corvidae.log` to avoid polluting the chat interface.

---

## `cross_channel_send` — cross-channel send tools

Requires the cross-channel-send extra (`--extra cross-channel-send` on your `uv sync` line). Without it the `notify_other_channel` and `list_channels` tools do not exist.

`CrossChannelSendPlugin` lets any turn send an instruction to another channel context. The message is delivered as a system-role notification via `on_notify` (the same mechanism the scheduler uses for reminders); the target mints its own trace and gets a fresh turn budget. Loop prevention is a `hop_count` in the notification annotations, refused when it exceeds `max_hops`. A call whose target is the current channel is refused, with a warning in the log (a self-send would queue a duplicate turn). The target need not be live: any well-formed `transport:scope` id is resolved the way reminders resolve theirs (live registry, then the owning transport, then a bare channel), so a channel nobody has spoken in since the restart can be reached. A malformed id is refused naming the expected form, and an id whose transport can't apply its config yet is refused with a warning in the log; retry once the transport is ready.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `cross_channel_send.max_hops` | integer | `3` | Maximum send hops before a `notify_other_channel` call is refused. A send from a context whose attribution carries `hop_count` n is refused when n + 1 exceeds this limit. Must be an integer ≥ 1 (bools and floats are rejected); a non-integer value fails startup naming the key and the value. A missing block keeps the default silently. |

---

## `goals` — the work queue

`GoalsPlugin` (cognition extra) reads these two keys; they shape its section of the heartbeat's beat (see [cognition.md](cognition.md#goalsplugin-packagescorvidae-cognitioncorvidae_cognitiongoalspy)) and have no effect without the heartbeat.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `goals.heartbeat_limit` | integer | `5` | How many of the frontmost open or in-progress goals the goals plugin puts in a beat; `0` shows none (the beat still names how many it left out). Blocked, waiting and retired goals never count against the cap and are not listed on the beat at all. A negative, fractional, boolean or string value fails startup with a `ValueError` naming the key, the value and what is accepted. Read at startup only. |
| `goals.heartbeat_instruction` | string / file / list | built-in | The goals plugin's pick rule, the last section of the beat (resume an in-progress goal, else advance the first listed one; retire what is done). Same resolution as `heartbeat.prompt`. `prompts/heartbeat-goals.md` is the documented copy. Replaces `heartbeat.goals_instruction`. Read at startup only. |

---

## `goals_notify` — goal state changes to the origin channel

Requires the goals-notify extra (`--extra goals-notify` on your `uv sync` line), which brings in cross-channel-send; the goals plugin (cognition extra) supplies the events. There are no keys. Each goal status change or retirement made from a channel other than the one that created the goal is sent there as a `notify_other_channel` note, so `cross_channel_send.max_hops` applies. Seeded goals and changes made on the goal's own channel are silent, and messages can arrive out of order (each names the old and new status). To switch it off with the extra installed, list `goals_notify` under `plugins.disabled`. See [design.md](design.md#goals-notifications-goals-notify-package).

---

## `webhook_notify` — webhook deliveries as notifications

Requires the webhook-notify extra (`--extra webhook-notify` on your `uv sync` line) and the `webhook` ingress. Deliveries on a listed endpoint are sent to every channel listed for it as notifications: the payload as compact JSON, fenced, with `origin=webhook:<endpoint>` in the header; an over-long payload is cut and spilled to a file (see `daemon.notification_spill_*`). Restart to apply a change.

**Throttling is on by default (#793).** A delivery on an endpoint with no open window opens one for `batch_seconds`, and everything that arrives in the window is sent as **one** notification: a single delivery as before, more than one as a compact JSON array in arrival order with a `deliveries=<n>` annotation. A burst of forty CI events therefore costs one turn per target channel, not forty. On top of that, at most `max_notifications` flushes go out per endpoint per `per_seconds`; a flush over the cap is held and its deliveries stay buffered up to `max_buffered`, beyond which the oldest are dropped. The next flush that gets through carries `dropped=<n>`, so a drop reaches the model and not just the log; every drop also logs a `WARNING` naming the endpoint and the running count. To restore the pre-#793 behaviour, set `batch_seconds: 0` and a high `max_notifications`.

```yaml
webhook_notify:
  max_payload_chars: 8000
  defaults:                 # every endpoint inherits these; these are the built-in values
    batch_seconds: 60
    max_notifications: 10
    per_seconds: 3600
    max_buffered: 500
  endpoints:
    github:                 # mapping form: channels plus overrides
      channels: [irc:#corvidae, discord:123456789]
      max_notifications: 20
    siri: [signal:+15551234567]   # bare-list form: these channels, the defaults
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `webhook_notify.max_payload_chars` | integer | `8000` | Longest compact-JSON payload passed inline, in characters. A longer one is cut, and the header says it was cut to the first N of M characters, and names the `read_file` page that fits the reading channel's budget. Where a channel's tools can read spill files, the full text goes to a file the header names (see `daemon.notification_spill_*`). Must be an integer ≥ 1. |
| `webhook_notify.defaults.<key>` | see the four keys below | the values above | The throttle every endpoint inherits unless it overrides it. |
| `webhook_notify.defaults.batch_seconds` | number | `60` | Length of an endpoint's digest window, in seconds. `0` turns batching off and delivers on arrival. Must be ≥ 0. |
| `webhook_notify.defaults.max_notifications` | integer | `10` | Flushes allowed per endpoint per `per_seconds`. A flush over the cap is held, not dropped. Must be an integer ≥ 1. |
| `webhook_notify.defaults.per_seconds` | number | `3600` | The window the cap counts over, in seconds. Must be > 0. |
| `webhook_notify.defaults.max_buffered` | integer | `500` | Deliveries an endpoint may buffer, in an ordinary window as well as while its flush is held. Whenever the buffer exceeds it the oldest is dropped, counted and reported. Must be an integer ≥ 1. |
| `webhook_notify.endpoints.<endpoint>` | list of strings, or mapping | none | Either a non-empty list of channel ids (`transport:scope`) notified of the endpoint's digests, or a mapping with `channels:` plus any of the four throttle keys to override `defaults` for this endpoint. Repeated ids are notified once. All of an endpoint's channels receive the same digest, so the window and the cap are per endpoint; give a channel its own limits by routing it through its own endpoint. |

A malformed block fails startup naming the key, the value and the accepted range, including an unknown key under `defaults` or under an endpoint; an absent block leaves the plugin inert. A target on a transport that cannot build its channels yet (Discord or Signal before they start) is skipped with a `WARNING` naming the endpoint and how many deliveries the digest carried. Buffered deliveries are lost at shutdown, with a `WARNING` naming the endpoint and the count. For GitHub, filter events in the webhook's own settings: payloads such as `pull_request` and `check_run` are large and are cut at the cap, with the rest in a spill file. Better, for a repository whose events you want to *act* on: use `github_webhook` below instead of this plugin for that endpoint, because it reports terminal outcomes rather than one notification per job-status change.

---

## `github_webhook` — GitHub events as terminal outcomes

Requires the github-webhook extra (`--extra github-webhook` on your `uv sync` line) and the `webhook` ingress. GitHub emits a `workflow_job` event for every job status change and a `workflow_run` event for each run's `requested`, `in_progress` and `completed` states, so a single push through a multi-job workflow is a dozen notifications and a morning of merges produces hundreds. This plugin subscribes to the endpoint itself and reports only what the agent can act on:

| Event | Reported when | Line |
|-------|---------------|------|
| `workflow_run` | `completed`, unless superseded | `CI success: CI on main (run #6) https://…` |
| `pull_request` | `opened`, `reopened`, `closed` (`merged: true` reads "merged") | `PR #7 merged: Fix the thing https://…` |
| `push` | the branch is in `push_branches` and the push did not delete it | `Push to main: 3 commits, head abcdef1 https://…` (the compare URL is left off when the payload has none) |
| `ping` | always | not notified; one INFO naming the endpoint and the hook id |

Everything else — `workflow_job`, non-terminal runs, other events — is dropped and counted at DEBUG. A run GitHub cancelled because a newer run replaced it is inferred from the highest `run_number` seen per `(repository, workflow, branch)` and dropped, so supersession needs the hook to send `workflow_run` events, `requested` included; the map is in memory and lost on restart, which costs at worst one extra cancelled line. A delivery with no `X-GitHub-Event` header, or one missing a field a line needs, is skipped with a `WARNING` naming the delivery.

`github_webhook` **owns** its endpoints. Every subscriber to an endpoint receives every delivery, so do not list the same endpoint here and in `webhook_notify.endpoints`: startup logs a `WARNING` naming it, and every delivery would be notified twice.

```yaml
github_webhook:
  max_payload_chars: 2000        # same meaning as webhook_notify's key
  push_branches: []              # push events reported only for these; empty = none
  endpoints:
    github: [signal:+15551234567]      # bare list: these channels
    # alerts:                          # or a mapping, with its own branches
    #   channels: [irc:#corvidae]
    #   push_branches: [main]
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `github_webhook.max_payload_chars` | integer | `2000` | Longest line passed inline, in characters. A longer one is cut and spilled as in `webhook_notify`. Must be an integer ≥ 1. |
| `github_webhook.push_branches` | list of strings | `[]` | Branches whose pushes are reported. Empty reports none; push events to other branches are dropped and counted at DEBUG. |
| `github_webhook.endpoints.<endpoint>` | list of strings, or mapping | none | Non-empty list of channel ids (`transport:scope`) for that `webhook` endpoint, or a mapping with `channels:` plus an optional `push_branches:` to override the top-level one for this endpoint. |

A malformed block fails startup naming the key, the value and the accepted shape; an absent block leaves the plugin inert. A target on a transport that cannot build its channels yet is skipped with a `WARNING`. Sender-controlled text — titles, branch names, workflow names — goes only into the notification text, which the kernel fences, never into an annotation, and is cut to 120 characters; see the threat model's finding 20.

---

## `context_panel` — live context window view

Requires the context-panel extra (`--extra context-panel` on your `uv sync` line) and the `web` block. Adds a "Context" section at the bottom of the chat page's sidebar, below the conversation list, with one tab per channel whose context window is loaded, on any transport. A tab shows the channel's readable name when the transport has one (the id otherwise), its message count and its token estimate against the budget. Selecting a tab shows that channel's window in the main pane in place of the chat, read-only, and scrolls to the end; selecting a conversation returns to the chat. The window appears as the model sees it: system prompt, tool schemas and stored rows with their kinds, tool names and local-time stamps, followed live for the latest turn. Only user and assistant messages (and the live progress text) start expanded, in different colors; everything else starts collapsed. Stamps come from the session database, so a row not yet persisted has none. The tab list loads with the page and again when you press the section's `refresh` button; a channel whose window loads later has no tab until then. The `rendered` button fetches the same window as the request body `build_prompt()` produces, which is what the model actually receives: provenance headers and fences, system rows re-roled, an uninterrupted tool block deferred to its last result, a placeholder for a call still in flight, a late result framed where it arrived. It is fetched only when pressed, and polling pauses while it is shown, because that body is not append-mostly — an uninterrupted tool block moves when its last result arrives — so it cannot be tailed with the window's cursor. Pressing `rows` returns to the stored rows. The panel shows the whole window to anyone holding the console token; see the threat model's finding 9.

```yaml
context_panel: {}
```

The block has no keys. `context_panel: {}` or an empty `context_panel:` enables the panel; without the block it is off. Restart to apply a change. A block that is not a mapping fails startup naming `context_panel`.

---

## `restart` — Daemon restart plugin

Requires the restart extra (`--extra restart` on your `uv sync` line). Without it the `restart` tool does not exist.

`RestartPlugin` provides a `restart` tool that the agent can call to restart the daemon after plugin, prompt, or config changes. A loop guard prevents restart loops: no restart until a human has messaged since boot, a minimum uptime, and a maximum number of restarts per time window. A pre-flight check boots the daemon's startup as far as plugin `on_init` (logging, config sections, channels, plugin loading, hook and dependency checks) before the daemon is killed, and refuses the restart if that fails, with the kernel's `Config error:` line or a `pre-flight failed:` line naming the exception. It refuses it in a third case too: a non-daemon thread a plugin left running after `on_stop` (#757), where the line names the thread and says whether this process has an exit bound — with `daemon.exit_timeout` set to 0 or null it has none, and the restart tool kills it at its own preflight timeout (#854). It also refuses when the venv's `corvidae` does not resolve to the code the running daemon is using, which an editable install of a workspace package from another checkout causes; the line names both paths and says to re-run the deployment's requirements install (#1008). It skips `on_start` and CLI overrides; see the threat model's "Pre-flight" section. After the restart, a notification is delivered to the originating channel (or the home channel as fallback) with the reason, downtime, and plugin list.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `restart.home_channel` | string | none | Channel id for boot notices and fallback notifications. When absent, notices are logged but not sent. |
| `restart.config_path` | string | `agent.yaml` | Path to the config file the pre-flight validates, relative to the config directory. |
| `restart.min_uptime_seconds` | integer | `120` | Minimum seconds since boot before a restart is allowed. Must be an integer ≥ 0; a non-integer value fails startup naming the key. |
| `restart.max_restarts` | integer | `3` | Maximum number of restarts allowed within `window_seconds`. Must be an integer ≥ 0; a non-integer value fails startup naming the key. |
| `restart.window_seconds` | integer | `21600` | Time window (seconds) for the `max_restarts` count. Must be an integer ≥ 0; a non-integer value fails startup naming the key. |
| `restart.preflight_timeout_seconds` | number | `120` | Timeout for the pre-flight subprocess. Must be a number > 0; a non-numeric value fails startup naming the key. |
| `restart.notify_delay_seconds` | number | `5` | Delay after the agent is ready before sending the post-restart notification. Must be a number ≥ 0; a non-numeric value fails startup naming the key. |

### State files

The plugin reads and writes files under `<config_dir>/state/`:

- `restart.json` — pending restart marker (written before SIGTERM, read and deleted on next boot).
- `restart-history.jsonl` — append-only log of restart requests and deliveries.
- `boot-history.jsonl` — written by an **external boot supervisor** (not by this plugin). The plugin reads it to determine the boot mode (normal vs. safe) and whether the previous run ended abnormally. Record format: one JSON object per line; start records have a `mode` key, exit records have a `service_result` key, reset records have a `reset` key. Nothing in this repository writes this file; the boot supervisor is deployment-specific.

---

## `timepiece` — wall-clock stamps in the window

Requires the timepiece extra (`--extra timepiece` on your `uv sync` line). Without the block the plugin runs with its defaults; to turn it off, list `timepiece` in `plugins.disabled`.

Before a turn, if the channel has had no stamp for `interval_minutes`, the plugin appends one CONTEXT line to the conversation, such as `The current date and time are now Monday 2026-11-09 at 17:12 PST`. An optional `timepiece.note` string, when non-empty, is appended after the stamp in the same line. Every channel that takes a turn is stamped, internal ones included. The line is persisted like any CONTEXT row. The last-stamp times are kept in memory, so the first turn on each channel after a restart is stamped. It adds no tool and starts no turn.

```yaml
timepiece:
  interval_minutes: 10
  timezone: America/Los_Angeles
  format: "%A %Y-%m-%d at %H:%M %Z"
  note: ""
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `timepiece.interval_minutes` | number | `10` | Minimum minutes between stamps on one channel. Must be a number > 0. |
| `timepiece.timezone` | string | daemon's local time | IANA timezone name for the stamp. Must name a known zone. |
| `timepiece.format` | string | unset: the system locale's form (below) | `strftime` format for the time in the stamp. Must be a non-empty string. When unset, the stamp follows the [system locale](#system-locale): under a real locale its weekday name and date form (`de_DE`: `Montag 09.11.2026 17:12 CET`); under `C`/`POSIX` `%A %Y-%m-%d at %H:%M %Z` (`Monday 2026-11-09 at 17:12 PST`). A format you set always wins, and its `%A`, `%B` and so on are written in the system locale's language. |
| `timepiece.note` | string | `""` | Optional text appended after the stamp. Empty by default (no note). Must be a string. |

A malformed key fails startup naming the key and the value. Restart to apply a change.

---

## `inotify_ping` — completion pings for background jobs

Requires the inotify extra (`--extra inotify` on your `uv sync` line). Linux only.

Watches files, typically the logs of jobs the agent started in the background, and sends a notification to one channel when a watched file has been written and then stays quiet for `debounce_seconds`. A burst of writes yields one ping, and the watch re-arms after each, so a long-lived log pings again after its next burst. The notification text is `[inotify] <path> settled — background work likely complete`, with `origin=inotify`. It does not include the file's contents. Off unless `enabled: true`.

```yaml
inotify_ping:
  enabled: true
  channel: internal:heartbeat
  debounce_seconds: 5
  paths:
    - /var/log/jobs/train.log
  terminal_marker: done
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `inotify_ping.enabled` | bool | `false` | Turns the watcher on. When false, only this key is validated, so the others can stay in place. |
| `inotify_ping.channel` | string | none | Channel id (`transport:scope`) that receives the pings. Required when enabled. Resolved when a ping fires, so a channel not yet loaded still works; a ping to a channel that can't be resolved is dropped with a `WARNING`. |
| `inotify_ping.debounce_seconds` | number | `5` | Quiet period, in seconds, after the last write before a file counts as settled. Must be a number ≥ 0. |
| `inotify_ping.paths` | list of strings | none | Files to watch. Required when enabled; must be a non-empty list of non-empty strings. A file that doesn't exist yet is watched through its parent directory, so it can appear later. A path whose parent doesn't exist either is skipped with a `WARNING`. |
| `inotify_ping.terminal_marker` | string or null | `null` | When set, a settled file pings only if its last non-empty line contains this text, so a pause in the middle of a job is not reported as completion. Must be a non-empty string or null. |

A malformed block fails startup naming the key and the value. The whole section reloads live: a reload re-validates it and re-arms the watches, and setting `enabled: false` stops them.

---

## `rss` — feed polling and notification delivery

`RSSPlugin` polls the configured feeds on a timer and delivers new items as notifications on the configured targets. Feed content is untrusted external data (see [threat-model.md](threat-model.md)).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `rss.feeds` | list | — | Non-empty list of feed URLs (http/https). Required. |
| `rss.targets` | list | — | Non-empty list of `transport:scope` channels to deliver to. Required. |
| `rss.poll_interval` | string | `"30m"` | Duration string: `30s`, `20m`, `6h`, `1d`, `7d`, `1h30m`. |
| `rss.max_items_per_poll` | integer | `10` | Cap on items delivered per cycle. Each cycle delivers the oldest new items first, so items beyond the cap arrive on later cycles. |
| `rss.max_age` | string | — | Hard ceiling on an item's age: anything published earlier than now minus this duration is never delivered, and neither is an item whose date cannot be read. Omit to deliver everything the watermark and seen list allow, which drains a newly added feed's archive at `rss.max_items_per_poll` items per cycle. Skipped items are not recorded as seen, so lowering or removing this re-offers them one cycle's worth at a time. |
| `rss.max_payload_chars` | integer | `2000` | Max characters per item (title + link + summary). |
| `rss.state_file` | path | `state/rss/seen.json` | Where seen guids are tracked. |
| `rss.prompt` | string | `""` | Text prepended to each item's notification, followed by a blank line. It counts against `rss.max_payload_chars` with the item, so a long prompt leaves less room for the title, link and summary. Empty means no prompt. |

```yaml
rss:
  feeds:
    - https://example.com/feed.xml
    - https://blog.example.com/atom.xml
  targets:
    - internal:heartbeat
  poll_interval: 30m
  max_items_per_poll: 10
  state_file: state/rss/seen.json
```

The plugin is optional; it is not installed by default. Add `rss-reader` to the `EXTRAS` build arg or install it from the worktree. Config changes require a restart.

**What lands in `/data`:** `sessions.db`, `provenance.key` (keep it with the directory), `state/`, and a log file if you set `logging.file`; otherwise logs go to `docker logs`. Back that directory up and you've backed up the bot. The daemon runs as uid 1000, not root, because the shell tool runs as the daemon's user ([threat-model.md](threat-model.md), finding 4), so the directory has to be writable by that uid. That's what the `chown` is for, and after it the files belong to uid 1000, so editing `agent.yaml` on the host needs `sudo`. If you'd rather not, skip the `chown` and run with `--user $(id -u):$(id -g)` on a directory you own. If the daemon can't write the directory, startup dies with `sqlite3.OperationalError: unable to open database file`, which doesn't name the directory.

**Locking the config (optional).** Add `-v ~/corvidae-data/agent.yaml:/data/agent.yaml:ro` to `docker run` and the agent can't edit its own configuration, which is the config half of [prd.md](prd.md) §3.11.11 (prompt files need the same treatment). A host edit that replaces the file (`sed -i`, most editors) detaches the read-only mount until the container restarts, so run `docker restart corvidae` after each edit.

**The locale is chosen at build time** with `LOCALE`: `docker build --build-arg LOCALE=de_DE.UTF-8 -t corvidae .` compiles that locale into the image and sets `LANG` to it, so dates and the web-search region follow it (see [System locale](#system-locale)). Spell it `ll_CC.UTF-8` (`de_DE.UTF-8`, `ja_JP.UTF-8`); another spelling such as `fr_FR.utf8`, or a locale that does not exist, fails the build with `localedef` naming it. The argument is `LOCALE`, not `LANG`, because the base image sets `ENV LANG`, which would shadow a build argument of that name. The default is `C.UTF-8`: English-named dates as before and web region `wt-wt`. `-e LANG=de_DE.UTF-8` at `docker run` on an image built without that locale only reaches the not-installed warning; rebuild with the argument.

**Extras are chosen at build time** with `EXTRAS`, space separated, using the names in `[project.optional-dependencies]` in `pyproject.toml` (all but `dev` are installed by default): `--build-arg EXTRAS="cognition discord"` for a subset, or `--build-arg EXTRAS=""` for the base install. `corvidae acp` isn't a container use: your editor starts it against a local checkout. Signal needs signal-cli running outside the container with its socket mounted in; see [signal-ops.md](signal-ops.md).

**A container is not a sandbox for the tools.** It limits the daemon and its tools to what you mounted and what the network lets them reach. It does not separate the tools from the daemon: `shell` still runs unsandboxed, as the same user in the same container, next to `sessions.db` and the web token. Running tools somewhere narrower is a different feature, tracked in [#532](https://github.com/schuyler/corvidae/issues/532).

---

## `vision` — image analysis

Requires the vision extra (`--extra vision` on your `uv sync` line). There are no keys. `VisionPlugin` adds the `view_image(path, prompt)` tool, which sends an image file (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif` or `.bmp`, up to 10 MB; the path must exist and be a regular, non-empty file) to the `vision` stage's profile and returns the model's text; map `llm.stages.vision` to a multimodal profile, or the default chat profile gets the call. An absolute path is used as given; a relative one resolves against the `LEX_WORKSPACE` environment variable (default `/home/lex/workspace`). To switch it off with the extra installed, list `vision` under `plugins.disabled`. See [threat-model.md](threat-model.md) finding 34.

---

## System locale

Dates the agent writes and the region of `web_search` follow the locale of the
host the daemon runs on. At start, `serve`, `cli` and `acp` adopt it once with
`setlocale(LC_TIME, "")`, so the C library's own precedence applies: `LC_ALL`,
then `LC_TIME`, then `LANG`. Only `LC_TIME` is set. The locale has to be
installed (`locale -a` lists them); if it is not, startup logs a WARNING to
stderr naming the variable and value and carries on as the `C` locale.

- Dates: reminder results and the timepiece stamp use the locale's day and
  month names and date form (`de_DE`: `Montag 23.11.2026 14:20 CET`).
  Python's `strftime` writes English names unless the process's `LC_TIME` is
  set, which is why the daemon sets it; a `strftime` format of your own
  (`timepiece.format`) is rendered the same way.
- Web search: the region is `<country>-<language>` from the locale (`de_DE`
  gives `de-de`, `fr_CA` gives `ca-fr`), with no mapping table, so `en_GB`
  gives `gb-en` where DuckDuckGo's list says `uk-en`.
- `C`, `POSIX` and `C.UTF-8` (the container default) are no locale: dates keep
  today's form with English day names (`Monday 2026-11-23 at 14:20 UTC`) and
  the region is `wt-wt`, which means none. ddgs's Wikipedia engine fails on
  `wt` and ddgs continues with its other engines; set a real locale to avoid
  that.
- Process-wide: after the call every `strftime` or `strptime` in the daemon,
  third-party code included, that uses `%a %A %b %B %p %c %x %X` is localized.
  Nothing in this tree writes a protocol date that way. Log fields keep fixed
  numeric formats, and durations (`20m`, `1w`) are input syntax that does not
  change with the locale.

## SQLite version

Keyword search in the cognition plugins uses FTS5's `trigram` tokenizer with
`remove_diacritics`, which needs **SQLite 3.45 or newer** (the container
image's and uv's Python have it; a distribution Python on an older system
SQLite, Debian bookworm's 3.40 for one, does not). Below it:

- A new database cannot create the FTS tables: memory and markdown recall log
  an `ERROR` naming the table, the SQLite version and the remedy (run on a
  Python linked against SQLite 3.45+) at every retry, and memory stays without
  a schema (no records, no retrieval, no memory tools). The kernel keeps
  running.
- An existing install made before the trigram change keeps its `unicode61`
  tables and keeps matching whole words; it does not find text written
  without spaces by a contained word, and markdown recall loses prefix
  matching. [cognition.md](cognition.md#keyword-search-and-the-fts5-indexes-1186)
  gives the manual switch (the daemon stopped, then drop, create and rebuild
  each FTS table).
- A database whose tables are trigram cannot be written by a Python linked to
  an older SQLite. Run every tool against the database with SQLite 3.45+.

## Running in a container

The `Dockerfile` at the repo root builds corvidae with every extra (Discord, the cognition plugins and the rest) into an image that runs `corvidae serve` against an `agent.yaml` mounted at `/data`. The quickest useful setup is the browser chat page:

```sh
docker build -t corvidae .
mkdir -p ~/corvidae-data
```

Put this in `~/corvidae-data/agent.yaml`:

```yaml
llm:
  providers:
    main:
      base_url: http://host.docker.internal:8080/v1   # your model server, on the Docker host
  profiles:
    main:
      model: llama3
agent:
  system_prompt: "You are a helpful assistant."
web:
  host: 0.0.0.0                  # inside the container; the -p below keeps it on loopback
  allowed_origins:
    - http://127.0.0.1:8765      # the address you browse to
```

```sh
sudo chown -R 1000:1000 ~/corvidae-data     # the daemon's uid; -R matters if the directory already holds data
TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
docker run -d --name corvidae --restart unless-stopped \
  --add-host host.docker.internal:host-gateway \
  -p 127.0.0.1:8765:8765 \
  -e CORVIDAE_WEB_TOKEN=$TOKEN \
  -v ~/corvidae-data:/data \
  corvidae
echo "http://127.0.0.1:8765/?token=$TOKEN"
```

Open that URL. Why the config looks like this: inside a container the page has to listen on a wildcard address, and a wildcard bind derives no allowed origins of its own, so the address you browse to must be in `allowed_origins` or the page answers `403 bad host` (add `http://localhost:8765` if you use that name). The wildcard bind logs a `WARNING` at startup, as described in the [web section](#web--browser-chat-ui). The token comes from the environment so a restart doesn't log you out. It is shell access to the container and everything mounted into it, so keep the port on loopback and put TLS or a tunnel in front of it for anything remote.

**The model server.** On a Linux host, `host.docker.internal` is the Docker host's bridge address, so a model server listening only on `127.0.0.1` can't be reached through it, and every turn fails to connect. Either make the server listen on an address the container can reach (mind your firewall), or run the container with `--network host` in place of the `-p` and `--add-host` lines, so it shares the host's loopback. In that case use `http://127.0.0.1:8080/v1` as the `base_url` and write the `web:` block as just `web: {}`: the default bind is loopback, and the wildcard and `allowed_origins` above would expose the page on every host address.

**The batteries are on.** Because the image carries every extra, memory, appraisal, critique and goals run by default. Memory consolidation, appraisal and the critique forks make model calls of their own, which matters on a single-slot local server. Without an `llm.profiles.embedding` profile memory still works but stores records without vectors, which is what the startup warning about a missing embedding profile means ([cognition.md](cognition.md)). List plugins under `plugins.disabled`, as `agent.minimal.yaml.example` does, to turn any of them off. The `restart` tool ends the daemon with SIGTERM, which is why the run command has `--restart unless-stopped`. `goals_notify` is on too: a goal status change or retirement made from a channel other than the goal's own wakes that channel for a turn, another model call. Two other defaults are worth knowing: `timepiece` stamps each turn in the container's clock, which is UTC unless you add `-e TZ=…` or set `timepiece.timezone`, and `silence` lets the agent answer `NO_REPLY` and send nothing.

**Discord.** The bot only connects out, so there is nothing to publish. Add a `discord:` block with your user id under `allow` (the default refuses everyone), and pass the bot token as `-e DISCORD_TOKEN=…` rather than writing it into `agent.yaml`. A new `discord:` block needs only `docker restart corvidae`, but `docker restart` keeps the old environment, so to add or change `DISCORD_TOKEN`, `docker rm -f corvidae` and run it again. Creating the application and inviting the bot are in [discord-ops.md](discord-ops.md). Two `voice will NOT be supported` warnings at startup are expected.

