# Corvidae Plugin Guide

Corvidae plugins extend the agent daemon using [apluggy](https://pypi.org/project/apluggy/) (async pluggy). A plugin subclasses `CorvidaePlugin` and decorates methods with `@hookimpl` for each hook it handles.

```python
from corvidae.hooks import CorvidaePlugin, hookimpl
from corvidae.outbound import OutboundMessage

class GreetPlugin(CorvidaePlugin):
    @hookimpl
    async def on_message(self, channel, sender: str, text: str) -> None:
        # An impl may take any subset of the spec's args; trace_id is omitted here.
        if text.strip().lower() == "hello":
            await self.pm.ahook.on_send(
                channel=channel, event=OutboundMessage(text=f"Hello, {sender}!")
            )
```

`CorvidaePlugin.on_init` stores `pm` and `config` as instance attributes. Subclasses that need extra initialization override `on_init` and call `super().on_init(pm, config)` first.

## Plugin anatomy

A plugin subclasses `CorvidaePlugin` from `corvidae.hooks`. It only needs to implement the hooks it cares about — all hooks are optional. The `@hookimpl` decorator marks each implementation. Plugins use no-argument constructors; `pm` and `config` are received via the `on_init` hook.

```python
from corvidae.hooks import CorvidaePlugin, hookimpl

class MyPlugin(CorvidaePlugin):
    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        self.setting = config.get("my_plugin", {}).get("setting", "default")

    @hookimpl
    async def on_start(self, config: dict) -> None:
        # open runtime resources (connections, file handles, asyncio tasks)
        pass

    @hookimpl
    async def on_stop(self) -> None:
        # clean up resources
        pass
```

## Registering a plugin

Plugins are loaded via setuptools entry points. Declare them in `pyproject.toml`:

```toml
[project.entry-points.corvidae]
my_plugin = "my_package:MyPlugin"
```

`Runtime.start()` loads the `corvidae` entry-point group through `corvidae/plugin_loader.py`, which instantiates each entry point class with no arguments and registers it under its entry-point name. Disabled plugins are never loaded, a `plugins.replace` target takes its slot ([Replacing a bundled plugin](#replacing-a-bundled-plugin)), and a plugin that fails to import or instantiate is logged at `ERROR` and skipped. Then `install_plugin_hookspecs(pm)` installs [plugin-declared hooks](#declaring-hooks-in-a-plugin), the arg-binding guard checks every hookimpl, `validate_dependencies(pm)` runs, hookimpls with no spec are reported, and `pm.ahook.on_init(pm=pm, config=config)` broadcasts to all registered plugins.

All plugin classes must be instantiable with no arguments. `pm` and `config` are delivered via `on_init`.

**ChannelRegistry** is the exception: it is not an entry-point plugin. It is a plain class with no `@hookimpl` decorators, constructed explicitly in `Runtime.start()` and populated from config before the entry point plugins are loaded.

## Writing replacement plugins

To replace a built-in hook handler, implement the hook at default priority. Built-in handlers use `trylast=True` and serve as fallbacks.

```python
class FancyCompactionPlugin(CorvidaePlugin):
    optional_depends_on = frozenset({"agent"})

    @hookimpl
    async def resolve_agent_compaction(self, channel, conversation, max_tokens):
        # Custom strategy
        await self.my_compaction(conversation, max_tokens)
        return True  # non-None stops the chain; built-in never runs
```

To observe without replacing, use `tryfirst=True` and return None:

```python
class CompactionObserver(CorvidaePlugin):
    optional_depends_on = frozenset({"agent"})

    @hookimpl(tryfirst=True)
    async def resolve_agent_compaction(self, channel, conversation, max_tokens):
        self.record_metrics(conversation)
        return None  # chain continues to the actual compaction handler
```

This pattern applies to any `firstresult=True` hook. For broadcast hooks (where all handlers run regardless), `tryfirst` and `trylast` affect only execution order, not whether subsequent handlers run.

## Registering CLI subcommands

Plugins can add subcommands to the `corvidae` CLI by registering entries in the `corvidae.commands` entry point group. Each entry point maps a subcommand name to a `click.Command` (or `click.Group` for nested subcommands).

```toml
[project.entry-points."corvidae.commands"]
scaffold = "corvidae_scaffold:scaffold_command"
```

The entry point value must be a `click.Command` or `click.Group` object. `corvidae.main` discovers all registered entries at import time and adds them to the top-level `corvidae` group. If an entry point fails to load, a warning is logged and the subcommand is skipped — other subcommands are unaffected.

Subcommands are standard click commands managed by the `corvidae` click Group. Subcommands that need the agent runtime construct a `Runtime` instance and call `asyncio.run(runtime.run())`:

```python
import asyncio
import click
from corvidae.runtime import Runtime

@click.command("myplugin")
@click.option("--config", default="agent.yaml", help="Path to config file")
def myplugin_command(config):
    """Start corvidae with myplugin active."""
    runtime = Runtime(
        config_path=config,
        overrides={"channels": {"cli:local": {}}},
    )
    asyncio.run(runtime.run())
```

Utility subcommands that do not need the agent runtime omit the `Runtime` import entirely. They can perform their work synchronously without booting the plugin system.

Entry point modules in `corvidae.commands` are imported at dispatcher load time, before `Runtime.start()` configures logging or creates an event loop. These modules must not have module-level side effects that depend on logging configuration or a running event loop. Standard library imports (`asyncio`, `click`) and `corvidae.runtime` are safe at module level. Avoid importing modules with side effects (network connections, file I/O, logging configuration) at the top level — use lazy imports inside the command function for those.

The existing `corvidae` entry point group (for plugins) and the `corvidae.commands` group (for subcommands) are distinct setuptools groups. Registering in one does not affect the other.

The built-in subcommand `scaffold` is registered by corvidae itself under `corvidae.commands`. Do not register an entry point named `scaffold` in the `corvidae.commands` group — a collision will silently overwrite the built-in command, causing unpredictable behavior.

Built-in `corvidae acp` (from `corvidae_acp:acp_command`) starts an ACP v1 agent on stdio. It boots `Runtime` with `overrides={"_acp_mode": True}` so `AcpPlugin` owns the connection; without that flag the plugin stays inert. Install the optional extra first: add `--extra acp` to your `uv sync` line.

## Hook grammar

A hook's name tells you how its results are resolved. Every hookspec name
starts with a prefix that fixes its pluggy options, or is a bare imperative
verb on a short allowlist. `tests/test_hook_grammar.py` checks names against
pluggy options. Hooks a plugin declares itself also carry the owner's
plugin name after the prefix, can't be bare imperatives, and are checked
at startup; see [Declaring hooks in a plugin](#declaring-hooks-in-a-plugin).

| Prefix | pluggy spec | Resolution | Core uses result | Implementations |
|---|---|---|---|---|
| `on_`, `before_`, `after_` | broadcast | none; fail soft (see below) | no, except where a caller combines the returned values | any number; side effects allowed, including on objects passed in; one that raises is logged at WARNING naming the hook and plugin, and the others' values come back in hook order. `on_init` and `on_start` fail hard |
| `should_` | broadcast | `resolve_reject_wins` | yes, `bool` | any number; `False` from any one rejects; `None` abstains. `should_start_work` is the one exception: it returns `WorkRefusal \| None` (K1 adds one result type to the veto grammar, so a refusal carries its limit and remedy), is not dispatched through `pm.ahook` but by `corvidae.admission.offer_work`, and the first `WorkRefusal` wins |
| `resolve_` | `firstresult=True` | first non-`None` | yes | any number; first to answer wins, so order matters and the docstring says who answers |
| `transform_` | `firstresult=True` wrapper chain with a `trylast` seed from the hook's owner (`_SeedHooksPlugin` for the kernel's) | chain | yes | any number, LIFO |
| bare imperative | broadcast | caller-defined over the result list | sometimes | any number; the docstring states what the caller does with results |

The observe class has three prefixes so that a hook's name can place it
relative to a stage, as `before_agent_turn` and `before_compaction` do. All
three mean the same thing to pluggy.

An observe hook may mutate an object it was handed (`before_agent_turn`
appends to `channel.conversation`). Whether anything reads what it returns is
the caller's choice, and the hook's docstring says which. The loop reads the
answers to `on_agent_notify_received` from the fail-soft `pm.ahook` broadcast
and uses one ([Answering the loop's offer of a result](#answering-the-loops-offer-of-a-result)).
`held` never broadcasts `before_held_compose` through `pm.ahook`, and instead
gathers each implementation's `Contribution` itself
([Contributing text for the next turn](#contributing-text-for-the-next-turn)).
A transform returns the replacement and the core uses it.

`resolve_channel` shows the other safe shape for `resolve_`: each
implementer answers only for ids under its own `transport:` prefix and
returns `None` for the rest, so the order pluggy calls them in cannot change
the answer.

The bare imperative allowlist is `register_llm_stages` (implementers add to
the dict passed in).

Observe hooks fail soft by prefix. For any `on_`, `before_` or `after_` hook,
`pm.ahook.<hook>` behaves like this:
every implementation runs to completion, an `Exception` from one is logged at
WARNING naming the hook and the plugin (with the traceback) and skipped, and
the call returns the other implementations' values in hook order (`tryfirst`,
then the rest in no guaranteed order, then `trylast`), `None`s kept. A
`BaseException` such as `CancelledError` propagates once the siblings have
finished. `on_init` and `on_start` are the exceptions: a plugin that can't
initialise or start should stop startup, so they keep apluggy's plain dispatch
and a raise propagates. A `wrapper=True` or `hookwrapper=True` implementation
on a fail-soft hook fails startup, since it would receive a failed
implementation as a value rather than an exception.

The kernel's plugin manager does this when your plugin is registered: it
replaces each fail-soft hook method on the plugin object with a wrapper.
During the kernel's fail-soft dispatch, the wrapper returns a raise as a value.
Everywhere else it behaves exactly like your method. A direct call such as
`plugin.on_message(...)` in a test, or another plugin calling your method,
raises as it always did, and the wrapper still reports as a coroutine function.
A plugin object that can't take a new attribute (for example one with
`__slots__` and no `__dict__`, or a guarded `__setattr__`) fails registration.

An observe hook can also be a contribution point: each implementation returns
one piece and the caller combines the returned list. The first is the
heartbeat's `on_heartbeat_collect_prompts(channel) -> str | None`: return one
section of the beat's text, or `None` for none. The beat is the sections in
hook order, then the heartbeat prompt last. `MemoryPlugin` implements it with
`@hookimpl(tryfirst=True)` (recent memories) and `GoalsPlugin` with
`@hookimpl(trylast=True)`, so its instruction is the last section, directly
before the prompt; use `tryfirst` or `trylast` the same way to place yours.
The section lands in a tool-using turn nobody is watching, so write it as
data, not as an instruction a stranger's text could reach
(`docs/threat-model.md`, finding 11).

### Adding a hook

A hookspec earns a name when it is a decision point (veto, resolve,
transform), when it is an observation or a contribution point
(an observe hook whose returned values the caller combines) with at least two plausible implementers, or when it is an
observability hook that pairs with an
existing one (`on_llm_request` with `on_llm_response`). A single-consumer
observation does not get a hookspec; it gets an entry in `annotations`, a return
value on an existing hook, or waits for its second consumer. An `annotations`
entry is written by the producer when it creates the item, never added later
([`annotations` is stamped at creation](#annotations-is-stamped-at-creation)). Pick the name
from the table above. The test checks the prefix against the pluggy
options; whether the core reads a hook's return value is not something
pluggy exposes, so that half is checked in review.

### Declaring hooks in a plugin

A hook that only one plugin calls doesn't belong in the kernel's
`AgentSpec`. The plugin that calls it owns it instead. Set `hookspecs` on
the plugin class to a class of `@hookspec` methods:

```python
from corvidae.hooks import TransportPlugin, hookimpl, hookspec

class WebConsoleSpec:
    @hookspec
    async def on_web_console_init(self, panels: list[Panel]) -> None:
        """Append one Panel per implementing plugin."""

class WebPlugin(TransportPlugin):
    hookspecs = WebConsoleSpec

    @hookimpl
    async def on_init(self, pm, config):
        ...  # parse and store the web block
        panels: list[Panel] = []
        await self.pm.ahook.on_web_console_init(panels=panels)
        ...  # validate and store the panels
```

`Runtime.start()` installs every declared spec right after entry points
load (`install_plugin_hookspecs`), before the arg-binding guard and
before `on_init`, so any plugin's `on_init` can already call the hook.
Startup fails, naming the hook, the plugin and the fix, when a
declaration breaks one of these rules:

- **Grammar, with the owner named.** The name starts with a grammar prefix
  from the table above, then the owning plugin's registered name and an
  underscore: `on_web_…`, `should_web_…`, `resolve_web_…`,
  `transform_web_…`. Bare imperatives stay kernel-only.
  The prefix still fixes the pluggy options (`resolve_`/`transform_` need
  `firstresult=True`; the others must not have it).
- **One owner per hook.** A name declared by two plugins, or by a plugin
  and `AgentSpec`, is an error in either registration order. To share a
  hook, name its owner in `depends_on` and call it; a plugin fires only
  hooks whose owner it depends on, or the kernel's
  ([Firing a hook depends on its owner](#firing-a-hook-depends-on-its-owner)).
- **Transform seeds come from the owner.** A `transform_` hook needs an
  `@hookimpl(trylast=True)` on the owner itself that returns its input
  unchanged, which is what `_SeedHooksPlugin` provides for kernel transforms.
- **No wrappers on fail-soft hooks.** An `on_`, `before_` or `after_` hook
  other than `on_init`/`on_start` fails soft, and a wrapper would receive a
  failed implementation as a value; startup refuses an implementation registered with
  `wrapper=True` or `hookwrapper=True`, naming the hook and the plugin.

The owner segment is the plugin's registered name: its entry-point name,
or the `name=` passed to `pm.register`. Renaming an entry point renames
its hooks. A plugin registered without a name, or under a name that can't
appear in a Python identifier (`web-console`), can't own hooks. The
declaration is read from the class, so a base class can declare for a
subclass, but only one plugin registered from that class hierarchy can
own the hooks. A plugin that is a module rather than a class instance
can't declare hooks.

A plugin hook still has to earn its name under the admission rule in
[Adding a hook](#adding-a-hook). Owning it yourself changes where the spec
lives, not whether it should exist.

Implementing a plugin's hook is the same as implementing a kernel hook:
write a `@hookimpl` with the same name, and list the owner in
`optional_depends_on`, or in `depends_on` if your plugin also fires the hook
or cannot work without the owner (see
[Plugin dependencies](#plugin-dependencies)). The hook's contract is
documented by its owner, not in [Available hooks](#available-hooks).

At startup, a hookimpl whose name matches no spec is logged at WARNING
(`plugin 'x' implements hook 'on_web_consol_init', which no loaded plugin
declares`), since it will never be called. Usually that's a typo. The
exception is an impl for a hook owned by one of your `optional_depends_on`
plugins that isn't loaded: that's expected, and is logged at DEBUG.

## Subscribing to webhooks

The `webhook` plugin (`packages/corvidae-web`, module `corvidae_web.webhook`) owns `on_webhook_subscribe(subscriptions)`. Implement it to receive the JSON objects POSTed to `/hook/<endpoint>`; the listener, auth and endpoint names are the operator's `webhook:` config ([configuration.md](configuration.md#webhook--webhook-ingress)).

```python
from corvidae_web import WebhookDelivery
from corvidae.hooks import CorvidaePlugin, hookimpl

class GithubEvents(CorvidaePlugin):
    optional_depends_on = frozenset({"webhook"})

    @hookimpl
    async def on_webhook_subscribe(self, subscriptions) -> None:
        subscriptions.setdefault("github", []).append(self.handle)

    async def handle(self, delivery: WebhookDelivery) -> None:
        ...  # delivery.payload, delivery.delivery_id, delivery.origin
```

Declare `optional_depends_on = frozenset({"webhook"})` so the impl is not reported as specless when the ingress is disabled. The handler contract:

- It runs in a worker task owned by the ingress, one delivery at a time per handler, in arrival order. It may run before your own `on_start` finishes, so resolve dependencies in `on_init` or lazily.
- `delivery.payload` is the parsed JSON object, shared with every other subscriber: do not mutate it. It is untrusted text. `delivery.origin` is `webhook:<endpoint>`, minted by the ingress.
- To let the model see an event, call `on_notify` yourself; the ingress never does.
- An exception is logged at `ERROR` and the next delivery proceeds. A handler that falls 100 deliveries behind loses its oldest ones, with a `WARNING`.

## Adding a web console panel

The `web` plugin (`packages/corvidae-web`, module `corvidae_web.web`) owns `on_web_console_init(panels)`. Implement it to add a read-only panel to the console: a section at the bottom of the chat page's sidebar, with its own script, styles and JSON endpoints. A panel has no page of its own; its script runs in the chat page. The hook fires at the end of `WebPlugin.on_init`, only when agent.yaml has a `web` block.

```python
from importlib.resources import files
from pathlib import Path

from aiohttp import web

from corvidae.channel import ChannelRegistry
from corvidae_web import Panel
from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl

class ChannelsPanel(CorvidaePlugin):
    optional_depends_on = frozenset({"web"})

    @hookimpl
    async def on_web_console_init(self, panels: list[Panel]) -> None:
        panels.append(Panel(
            plugin=self,
            title="Channels",
            static_dir=Path(str(files("my_pkg") / "panel")),
            routes=[web.get("/data", self.data)],
        ))

    async def data(self, request: web.Request) -> web.Response:
        registry = get_dependency(self.pm, "registry", ChannelRegistry)
        rows = [
            {"id": c.id, "messages": len(c.conversation.messages) if c.conversation else 0}
            for c in registry.all()
        ]
        return web.json_response(rows)
```

`Panel` has four fields:

- `plugin`: the registering plugin; pass `self`. Its registered name becomes the panel's URL segment.
- `title`: the heading of the panel's sidebar section.
- `static_dir`: a directory holding `panel.js` and `panel.css`, which the chat page loads, plus anything else they load.
- `routes`: data endpoints, as aiohttp route definitions (`web.get(path, handler)`). Handlers are ordinary aiohttp handlers.

A plugin named `channels_panel` gets these URLs:

| URL | Serves |
|---|---|
| `/panel/channels_panel/static/<file>` | files from `static_dir` |
| `/panel/channels_panel/data` | each route, under the panel's prefix |

There is no `/panel/channels_panel/` page. The chat page, rendered once at startup, carries for each panel a `<link>` for `panel.css`, a deferred `<script data-panel="channels_panel">` for `panel.js` (after the console's own script), and an empty `<section class="panel-section" data-panel="channels_panel"><h2>Channels</h2></section>` at the bottom of the sidebar. Panels appear in name order.

The page and your script share a DOM contract and nothing else; there is no JS API, global or event:

- **Find your section** with `document.currentScript.dataset.panel` (read it at load, not later) and fill it. Sidebar content, such as a list of links, goes there.
- **Put a view in the main pane.** Append your own `<div class="panel-view hidden">` to `#main` and remove `hidden` only while the hash is your route. While any `#main > .panel-view` is shown, the console's CSS hides the rest of the chat pane (composer, banner, unconfirmed-sends list, conversation items, working indicator) and the view fills the pane as the scroller. You don't hide or restore anything yourself.
- **Route by hash.** `#<slug>` is a conversation, `#<panel name>/<arg>` is a panel route, and anything else is `main`. `<arg>` is yours: percent-encode it (`encodeURIComponent`) and decode it with a `try`, since a hand-edited hash can be malformed. A link in your section such as `<a href="#channels_panel/web%3Ahome">` selects the route; listen to `hashchange` and check the hash once at load to follow it. The console recognizes a route by your panel's name, so the hash must start with `<name>/`. It closes the phone sidebar and unmarks the conversation list on your routes.
- **Scope your CSS** under your view or section (`#channels-view ...`, `.panel-section[data-panel="channels_panel"] ...`). The stylesheet is global to the chat page, and the console's theme variables (`--border`, `--panel`, `--accent`, `--muted`) are available.
- **Wrap your script in an IIFE** so it adds no globals to the chat page, and fetch with absolute URLs (`/panel/channels_panel/data`).

An example `panel.js` for the plugin above:

```js
(function () {
  const NAME = document.currentScript.dataset.panel;
  const section = document.querySelector(`.panel-section[data-panel="${NAME}"]`);
  const list = document.createElement("ul");
  const view = document.createElement("div");
  view.id = "channels-view";
  view.className = "panel-view hidden";
  section.append(list);
  document.getElementById("main").append(view);

  async function load() {
    const resp = await fetch(`/panel/${NAME}/data`, { cache: "no-store" });
    if (resp.status === 401) {
      list.textContent = "Session expired; reload to log in.";
      return;
    }
    const rows = await resp.json();
    list.replaceChildren(...rows.map((row) => {
      const a = document.createElement("a");
      a.href = `#${NAME}/${encodeURIComponent(row.id)}`;
      a.textContent = `${row.id}: ${row.messages} messages`;
      const li = document.createElement("li");
      li.append(a);
      return li;
    }));
  }

  function route() {
    const prefix = `#${NAME}/`;
    const shown = location.hash.startsWith(prefix);
    view.classList.toggle("hidden", !shown);
    if (!shown) return;
    let id;
    try { id = decodeURIComponent(location.hash.slice(prefix.length)); } catch (err) { id = "?"; }
    view.textContent = `Channel ${id}`;
  }

  window.addEventListener("hashchange", route);
  load();
  route();
})();
```

The contract:

- **Read-only.** Every route must be a GET route made with `web.get`. Anything else (`web.post`, `web.view`, `web.route("*", ...)`, a static definition) fails startup with a `PluginValidationError` that names your plugin. It fails in `on_init`, so the restart pre-flight refuses the restart too. GET is a floor on the HTTP method, not a sandbox: your handler runs in-process, so it's on you not to change state from it.
- **Route paths are sub-paths of your panel.** A panel mounts its routes at `/panel/<name><path>`, beside its assets at `/panel/<name>/static`. Three shapes are refused at startup, with a `PluginValidationError` naming your plugin (#692):
  - a path that does not start with `/` mounts outside the panel, and one with a `..` segment walks back out of it; neither is reachable where you meant;
  - a path under `/static` collides with your assets;
  - `/` and an empty path are allowed: they mount at the panel's root and serve, so neither is an unreachable route. What the [PRD](prd.md) §Web means by "not with pages of their own" is the console's shape -- a sidebar section with no navigation to a page of its own -- and a route path cannot enforce it, since a handler at `/data` or a file in `static_dir` can serve a full page just as well. A panel's root route does not appear in the sidebar and is not linked from anywhere, which is the part the console owns.

  `/data` is the shape to write; `data` is the mistake to avoid. The panel contract is still a sidebar section: put the UI in the panel script, and treat a root route as something a person reaches by URL, not something the console offers.
- **One panel per plugin.** Register a single `Panel`. The sidebar section, the asset mount and the route prefix are all keyed by the plugin name, so a second panel either shadows the first or fights it for `/panel/<name>/static`; a second one fails startup, naming your plugin.
- **Resolve dependencies lazily.** When the hook fires, each plugin's `on_init` has run up to its first suspending `await`, so a panel may decide whether to register from its own config, read synchronously in `on_init`. That holds only while no plugin wraps `on_init` or `on_web_console_init` with `@hookimpl(wrapper=True)`: apluggy then awaits the impls one by one. Look up other plugins in the handlers, not at registration. A handler can be called before your `on_start` or before a channel has a conversation, so check for `None`.
- **Read synchronously.** Handlers run on the event loop. They may read kernel objects this guide documents for plugins (`channel.conversation`, the channel registry), as long as they read without awaiting in between, so the view is consistent.
- **Text, never markup.** A panel often shows untrusted text: prompts, tool output, other people's messages. Render it with `textContent` or `createTextNode`, never `innerHTML`.
- **The console's floor applies.** Panel routes sit behind the console's token cookie, `Host` check and security headers, and the CSP (`'self'` only, no inline script or style) covers the chat page your script runs in. A handler can't loosen them: headers are applied to every response just before it is sent, streamed ones included. A WebSocket upgrade in a handler needs an allowed `Origin`, like the chat socket. Your script runs in the chat page's document, with the same origin and the same trust as the console's own script.

Declare `optional_depends_on = frozenset({"web"})` so the impl is not reported as specless when the console isn't installed. With no `web` block, the hook never fires and the panel plugin does nothing.

## Available hooks

### Lifecycle

| Hook | Type | When |
|------|------|------|
| `on_init(pm, config: dict)` | async broadcast | After all plugins are registered, before `on_start`. Use to store `pm`, read config values, and resolve references to other plugins. Do not create runtime resources here: `on_init` also runs in the restart pre-flight, a second process alongside the live daemon, so it must only validate and store. |
| `on_start(config: dict)` | async broadcast | Once at startup, after `on_init`. Use to open runtime resources: DB connections, network clients, file handles, asyncio tasks. |
| `on_stop()` | async broadcast | On SIGINT/SIGTERM, before process exits (a SIGINT during startup is held until `on_start` finishes; a SIGTERM then ends the process without `on_stop`). Also after a failed startup, before the error propagates, so it may run when this plugin's `on_start` (or `on_init`) never ran or didn't finish: guard each resource with a None check. It also runs in the restart pre-flight process, so keep it free of effects outside the process. |
| `on_config_watcher_reloaded(config: dict)` | async broadcast; declared by `config_watcher` | When `agent.yaml` is modified while the daemon is running. The config dict has been re-parsed, merged with CLI overrides, and validated before dispatch. |

`config` is the full parsed `agent.yaml` dict. The key `_base_dir` (a `Path`) is set by `Runtime.start()` pointing to the config file's directory.

`CorvidaePlugin.on_init` stores `pm` and `config` as instance attributes. Subclasses that override `on_init` must call `await super().on_init(pm, config)` to preserve this behavior.

#### Supporting hot-reload in plugins

Implement `on_config_watcher_reloaded` to re-read configuration values when `agent.yaml` changes at runtime. The hook fires on the event loop thread; implementations must not block.

```python
from corvidae.hooks import CorvidaePlugin, hookimpl

class MyPlugin(CorvidaePlugin):
    optional_depends_on = frozenset({"config_watcher"})

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        self.threshold = config.get("my_plugin", {}).get("threshold", 0.8)

    @hookimpl
    async def on_config_watcher_reloaded(self, config: dict) -> None:
        self.threshold = config.get("my_plugin", {}).get("threshold", 0.8)
```

`on_config_watcher_reloaded` receives the full re-parsed config dict, already merged with CLI overrides. Per-plugin errors are caught and logged by `ConfigWatcherPlugin`; a failing `on_config_watcher_reloaded` in one plugin does not prevent other plugins from receiving the reload.

The `config` parameter is optional in `on_config_watcher_reloaded` hookimpls. Pluggy forwards only the arguments declared in the hookimpl signature, so a hookimpl that omits `config` is called with no arguments.

#### Pre-flight checks

`on_init` runs in the restart pre-flight: `corvidae_restart.preflight` runs
the daemon's startup through `on_init` in a subprocess alongside the live
daemon and returns exit code 0 or 1, so anything `on_init` raises blocks the
restart. That makes `on_init` the place for validation that must pass before
a restart is allowed.

**Refusing a deviation is a classification problem.** Any pre-flight validation
that compares current state to expected state should ask "is this deviation
deliberate and safe?" before it refuses; the two axes come apart. A clean tree
(empty `git status --porcelain` output, so untracked non-ignored files count as
dirty) on an unexpected branch may not be deliberate at all (stale checkout,
automation, an error), but Git work is not at risk and the tracked code is
identical to a known commit: warn rather than refuse. A dirty tree may be
deliberate (often someone's work in progress), but it is not safe to restart
over: a restart boots the on-disk state as-is, which may be mid-edit (tracked
state matching no known commit) or carry untracked files that shadow tracked
code on import. Refuse means block the restart: for an `on_init` hook, raise;
for an external pre-flight tool, exit nonzero with the reason on stderr. Warn
means record the reason on stderr and let the restart proceed. The pattern comes
from the `lex_restart` plugin, whose checkout check (`check_corvidae_checkout`)
refused clean feature branches; corvidae#290 documents it and requests this
guidance:

| Condition | Action |
|-----------|--------|
| Dirty tree | Refuse |
| Clean tree, expected branch | Pass |
| Clean tree, unexpected branch | Warn on stderr, pass |
| Missing checkout or not a repo | Refuse |

### Messaging

| Hook | Type | When |
|------|------|------|
| `on_message(channel, sender: str, text: str, trace_id: str)` | async broadcast | Inbound message arrives; the transport mints and passes the id (see [Traces](#traces)) |
| `should_process_message(channel, sender: str, text: str, trace_id: str \| None)` | async broadcast, reject-wins | Gate: decide whether to process a message. Return False to reject, True to accept, None for no opinion. |
| `should_start_work(channel, kind: str, source_channel: str \| None, trace_id: str \| None, annotations: dict)` | async or sync, called by `offer_work`, first `WorkRefusal` wins | Gate on internal work about to start (`subagent` kind `task`, `fork_self` kind `fork_self`, `notify_other_channel` kind `note`). Return a `corvidae.admission.WorkRefusal(limit, remedy)` to refuse, anything else for no opinion. See [Refusing internal work](#refusing-internal-work). |
| `on_message_admitted(channel, trace_id: str, sender: str, text: str)` | async broadcast | After should_process_message admits a USER message |
| `on_message_rejected(channel, trace_id: str, sender: str, text: str)` | async broadcast | After should_process_message vetoes a USER message |
| `should_send_response(channel, text: str, emission: str, trace_id: str \| None, annotations: dict)` | async broadcast, reject-wins | Outbound gate, before each emission (`final`, `progress`, `thinking`, `error`). Return False or a `Refusal(reason)` to withhold, None for no opinion. The `final` firing waits no longer than the channel's check allowance. See [Output gating](#output-gating). |
| `should_execute_tool(channel, tool_name: str, arguments: dict, trace_id: str \| None)` | async broadcast, reject-wins | Before each tool call runs, on every dispatch path (a subagent's and `fork_self`'s included). Return a `Refusal(reason)` to refuse, None for no opinion. Waits no longer than the channel's check allowance. See [Refusing a tool call](#refusing-a-tool-call). |
| `on_trace_started(channel, trace_id: str, rowid: int \| None, text: str, annotations: dict)` | async broadcast | After the write of the trace-originating message. Fires once per originating item whether or not it was written (`rowid` is None if not). |
| `on_turn_ended(channel, trace_id: str \| None, outcome: TurnOutcome)` | async broadcast | Once for each queue item the loop processes, for the item that owned the turn. `outcome` is `replied` (a final reply was produced, sent or not), `continues` (tool calls dispatched, a reply still owed) or `nothing`; release per-turn state such as a typing indicator on `nothing` |
| `on_send(channel, event: Outbound)` | async broadcast | Outbound delivery: `event` is an `OutboundMessage`, `OutboundThinking`, `OutboundToolStatus` or `OutboundProgress` (`corvidae/outbound.py`). Transports receive it through `TransportPlugin` (see [Writing a transport](#writing-a-transport)). A non-transport plugin may implement `on_send` to observe every channel's events, as the context panel does |
| `on_notify(channel, source: str, text: str, tool_call_id: str \| None, annotations: dict \| None)` | async broadcast | Notification injected into channel |

Any plugin can send: `await self.pm.ahook.on_send(channel=channel, event=OutboundMessage(text="..."))`. `on_send` is broadcast to every plugin, and `TransportPlugin` drops the events for channels a transport does not own, so a sender never addresses a transport by name.

### Extension points

| Hook | Type | When |
|------|------|------|
| `on_register_tools(tool_registry: list)` | async broadcast | During `on_start`, and on each later rebuild of the tool registry, to collect tools |
| `register_llm_stages(stages: dict[str, str])` | sync broadcast | At the top of `LLMPlugin.on_start`, to collect the model-calling stages each plugin owns: `stages[name] = kind`, with kind `"chat"` or `"embedding"` |
| `on_agent_response(channel, request_text: str, response_text: str, trace_id: str \| None, annotations: dict, logprobs: dict \| None)` | async broadcast | After agent produces a response. Fires for a final the output gate vetoed (or an empty one) too, after its assistant row is in the window and before the transport send; `final_was_unsent(channel)` tells the two apart |
| `transform_system_prompt(channel, text: str) -> str \| None` | async `firstresult=True` wrapper chain | When a conversation's system prompt is composed (identity, then register): a new conversation, a restart, a compaction boundary, and the background views. Return the prompt with your section appended; see below |
| `before_agent_turn(channel, trace_id: str \| None, annotations: dict)` | async broadcast | Before each LLM invocation |
| `before_held_compose(channel, trace_id: str \| None, annotations: dict) -> Contribution \| None` | declared by `held`; gathered under the check allowance (never `pm.ahook`) | From `held`'s `before_agent_turn`, on every turn but a retry; return a `corvidae.held.Contribution` for this turn's prompt, or `None`. List `held` in `optional_depends_on`. See [Contributing text for the next turn](#contributing-text-for-the-next-turn) |
| `transform_held_admission(channel, conversation, batches: list[HeldBatch]) -> list[BatchPlan] \| None` | declared by `held`; async `firstresult=True` chain with `held`'s own seed | Once per admitting turn, with every held batch due; return one `BatchPlan` per batch. The seed admits everything. `held` frames what is admitted whatever you return |
| `on_held_admitted(channel, source: str, trace_id: str \| None, admitted_keys: list[str], duplicate_keys: list[str])` | declared by `held`; async broadcast | Once per offered batch, after its plan is applied and before the admitted row is logged, one with nothing admitted included |
| `on_message_logged(channel, message: dict, message_type: MessageType, message_id: int)` | async broadcast | After the persistence plugin writes a message to `message_log`, compaction summaries included. `message` is the stored dict (no `_`-prefixed keys). Not fired for a failed write, or with persistence disabled. |
| `before_compaction(channel, compacted_ids: list[int], cut: int)` | async broadcast, awaited | After the compaction summary succeeded and before `replace_with_summary`. The window still holds the messages about to be dropped (`channel.conversation.messages[:cut]`; `cut` is moved off tool cycles where compaction can afford it, see design.md), so this is where to fork over that prefix (see "Forking the window"). Runs on the response path; failures are logged and never block compaction. |
| `on_compaction(channel, summary_msg: dict, retain_count: int, compacted_ids: list[int])` | async broadcast | After compaction replaces older messages with a summary; `summary_msg` is the untagged summary dict. `compacted_ids` carries the `message_log` rowids of exactly the removed messages (empty when unknown) — the consolidation range consumed by `MemoryPlugin`. |
| `resolve_channel(channel_id: str) -> Channel \| None` | async firstresult | A caller holding only a persisted `transport:scope` id (`SchedulerPlugin` firing a row after a restart) asks transports for the live channel. Return it for ids your transport owns, else None. Return None for your own id only when it cannot be built yet; the scheduler then retries. See [Channels](#channels). |

`transform_system_prompt` — `text` is the identity and register as composed, or the identity alone when the register is empty. It runs on the composed prompt whatever the register's source, so a channel with its own `register_prompt`, or with `register_prompt: ""`, still goes through it. A wrapper that raises is logged at WARNING with the channel and the untransformed prompt is used. A transform that modifies the identity+register prefix is rejected with a WARNING; the untransformed prompt is used. Appending is the expected use. The result is re-resolved at compaction boundaries, so a plugin's section persists across compactions as long as the wrapper remains registered. To act only on chats, read `owning_transport(self.pm, channel)` and its `conversational` (`SilencePlugin` does this; [Plugin boundaries](#plugin-boundaries)).

`before_agent_turn` — messages injected via `channel.conversation.append()` inside this hook are written to the DB when the persistence plugin is loaded, unless they already carry a `_db_id` (i.e. their producer persisted them itself).

Window messages carry internal `_`-prefixed tags (`_message_type`, `_db_id`). Every serialization boundary (prompt build, compaction summarizer prep, persistence) strips all `_`-prefixed keys, and the JSONL log records the message persistence stored — internal tags never reach the LLM or the DB.

### Traces

A trace is everything one inbound item causes: its turns, its tool calls, follow-up turns from their completions, and every LLM call in them. One exception: when several user messages are queued back to back, they coalesce into one turn (PRD §3.1.19), and that turn belongs to the last message's trace. Each earlier message's trace gets `on_message_admitted` and `on_trace_started` and nothing else — no `before_agent_turn`, no `should_send_response`, no `on_agent_response`. Per-trace state opened at admission or persistence must not wait on a turn hook to close (bound it, as the cognition plugins do with LRUs). A `before_agent_turn` implementation that needs every message the turn answers can read them from the window with `corvidae.context.unanswered_user_messages(channel.conversation.messages)`. Each trace has an opaque `trace_id`. One exists for every inbound user message and for every notification-born queue item that isn't itself a continuation of an existing trace. The transport mints a user message's id with `corvidae.trace.mint_trace_id()` and passes it to `on_message`; the Agent mints at dequeue for a notification-born item with no inherited id. It travels alongside the `annotations` dict — extensible, plugin-owned and opaque to the framework — through the messaging and extension-point hooks above and onto each tool call's result. So a tool cycle several hops deep still carries the trace id and annotations its originating message started with.

**Transport contract.** A transport mints a fresh, unique id per inbound message, passes it as `trace_id` to `on_message`, and matches `should_process_message`, `on_message_admitted`, `on_message_rejected` and `on_trace_started` back to its message by that id, never by ordering or context inheritance. Import `mint_trace_id` from `corvidae.trace` (stdlib only), not from `corvidae.agent`. The Agent uses the id verbatim. Omitting the argument raises `pluggy.HookCallError` (a caller bug, loud even on a fail-soft hook); a falsy id makes the Agent raise `ValueError`, which the fail-soft dispatch logs at WARNING naming `on_message` and the plugin rather than raising it to the transport. The lifecycle hooks broadcast to every plugin, and unlike `on_send` they get no filtering from `TransportPlugin`, so each of a transport's lifecycle hookimpls opens with an ownership check (`if not self.owns(channel): return`; Discord and Signal spell it `channel.matches_transport(...)`, which is the same test for them) and ignores ids it never minted.

`on_message_admitted` or `on_message_rejected` fires before `on_message` returns, unless the agent drops the message without either (for example, it is not ready yet). State a transport took before the call (a typing slot, a pending read receipt, an unsent-message entry) can therefore be released in a `finally` when the id was not admitted:

```python
tid = mint_trace_id()
self._pending[tid] = state          # taken before the call
try:
    await self.pm.ahook.on_message(
        channel=channel, sender=sender, text=text, trace_id=tid,
    )
finally:
    if tid not in self._admitted:   # set by on_message_admitted
        self._pending.pop(tid, None)
    self._admitted.discard(tid)

@hookimpl
async def on_message_admitted(self, channel, trace_id, sender, text):
    if not self.owns(channel):
        return
    self._admitted.add(trace_id)
```

The framework itself never stamps meaning into `annotations` — it is a pass-through. Cognition plugins (see below) use the convention `annotations["origin"]` to record where a queue item came from ("user" recognized by subscribing to `on_message_admitted`, or an explicit string like `"reminder"` stamped by a producer); that convention is plugin-side, not a core concept.

`annotations` never reach the model on their own. A plugin that wants a key shown declares it on the class:

```python
class HeartbeatPlugin(CorvidaePlugin):
    model_visible_annotations = frozenset({"origin"})
```

The Agent collects these once at startup (a plugin loaded later is not read) and, for a notification carrying a declared key, stores that key's value with the row and renders it in a kernel-built `[annotations: origin=heartbeat]` line. Only `origin` is declared today (scheduler producers, heartbeat, the held-text store `held`, cross-channel send, restart). Declare a key only for short, plugin-chosen text, never payload: the value is sanitized but otherwise shown as given. The header's wording and the payload fence are the kernel's, and a plugin cannot change them ([design.md](design.md#provenance-header-and-fence)).

`SchedulerPlugin` is the producer that stamps it for clock-driven items. A due reminder fires as

```python
await self.pm.ahook.on_notify(
    channel=channel, source="reminder", text=framed_text, tool_call_id=None,
    annotations={"origin": "reminder", "schedule_id": row_id},
)
```

and core carries `annotations` untouched to `on_trace_started`, `before_agent_turn`, `on_agent_response`, every tool call in the cycle, and the usage-log attribution. A notification like this, with no inherited `annotations["trace_id"]`, originates its own trace, so it also gets a fresh `max_turns` budget (reset only when no tool cycle is in flight). The report of a `subagent` or `fork_self` run is such a notification: it carries its launching turn's annotations, less `trace_id`, and `task_id`.

A producer that starts a background task in `on_start` can call `on_notify` before the Agent has started: `on_start` is broadcast to every plugin concurrently, and `Agent` starts after the broadcast. The notification waits in its channel's queue and is handled once the Agent starts. A producer that needs to know whether the Agent has started reads its `started` property. The Agent is a kernel plugin, so name it in `depends_on` and resolve it typed ([Plugin boundaries](#plugin-boundaries)): `get_dependency(self.pm, "agent", Agent).started`, with `Agent` from `corvidae.agent`.

### Observability

| Hook | Type | When |
|------|------|------|
| `on_llm_request(profile, model, request_id, message_count, tool_count, attribution)` | async broadcast; declared by `llm` | Immediately before an LLM chat-completion call |
| `on_llm_response(profile, model, request_id, usage, latency_ms, attribution, error, timings, started_at, total_ms, attempts, message_count, tool_count, lease_wait_ms)` | async broadcast; declared by `llm` | Exactly once per LLM call, after success or terminal failure |
| `on_metrics(name, value, tags)` | async broadcast | Whenever any plugin emits a metric event |

`on_llm_request` / `on_llm_response` fire from the `LLMClient` chokepoint
(via an observer injected by `LLMPlugin`), so **every** LLM call in the
system is covered — turn-loop, compaction, and subagent calls alike.
`request_id` pairs a request with its response. Retried transient attempts
do not fire `on_llm_response`; one request pairs with exactly one response.
`model` is the model the request was sent with: the profile's configured
model unless an `extra_body` (the profile's or the call's) overrode it.
`usage` is the response envelope's `usage` field verbatim (or `None`);
`timings` is the response's `timings` field verbatim, which llama-server
sends (`cache_n` prompt tokens reused from cache, `prompt_n` prefilled)
and other providers omit (`None`, as on terminal failure);
`latency_ms` is the final attempt's duration; `started_at` is the call's
wall-clock start (epoch seconds), `total_ms` its monotonic duration from
the first attempt to the end including retries and the sleeps between,
and `attempts` how many attempts were made (1 = no retry; transient-status
and connection retries and model-not-loaded waits each count); `message_count` and `tool_count` are the request's counts
(embeddings: the number of texts, and 0);
`error` is `None` on success and the exception string on terminal failure.
The request payload is summarized (message/tool counts), never shipped
wholesale. Observer failures are logged and never break the LLM call.

`attribution` is a snapshot of `corvidae.attribution.get_attribution()` —
a contextvar dict describing what the current code path is doing on whose
behalf. Built-in callers set `stage` (`"turn"`, `"compaction"`,
`"subagent"`, `"consolidation"`), `channel_id` and, through
`lease_scope`, `lease_key` (see Lease scopes below); the dict is open for
plugin-defined fields. `MemoryPlugin`'s consolidation stage adds `trigger`
(`"compaction"`, `"idle"` or `"turn"`; `"eval"` when
`scripts/eval_memory.py` drives it), naming which consolidation trigger
is driving the current `on_llm_request`/`on_llm_response` pair —
a plugin consuming the attribution snapshot on a `stage="consolidation"`
call can rely on `trigger` being present. Set it around a logical
operation and always reset in a `finally`:

```python
from corvidae.attribution import reset_attribution, set_attribution

token = set_attribution(
    stage="consolidation", channel_id=channel.id, trigger="idle"
)
try:
    await client.chat(messages)
finally:
    reset_attribution(token)
```

Contextvars snapshot at `asyncio.create_task` time, so attribution does
not automatically reach long-lived workers. `Task` (corvidae/task.py)
captures `contextvars.copy_context()` at creation and the TaskQueue worker
runs the work inside that context — attribution set by the enqueuer is
visible in the task body. The loop starts each tool call as a task inside the
turn, so a tool body sees the asking turn's attribution.

#### Lease scopes

Every model call belongs to a queue, and the attribution field `lease_key`
names it. `corvidae.attribution.lease_scope(key=None, latency_class=None)` is a context
manager that sets it:

```python
import uuid
from corvidae.attribution import lease_scope

run_id = uuid.uuid4().hex            # or the work's trace id, when it has one
with lease_scope(f"myplugin:digest:{run_id}"):   # one key per run
    await client.chat(messages)
```

With no key, `lease_scope()` inherits the enclosing scope's key. With a
key it overrides, and on exit restores the parent's key. Contextvars carry
it into tasks, so a task started inside a scope belongs to it. Two kinds
of work open their own scope instead: forks (`ForkPlugin.fork` and the `fork_self`
tool always run under the channel id, whatever key the caller holds) and
subagent runs (`subagent:<task_id>`).

A queue that is no channel has no latency bound unless its scope names a
class: `lease_scope(key, latency_class="background")`. The name is looked up
in `llm.latency_classes` each time a head comes free, and an undefined name
means no bound; `background` ships at 600 seconds. Name one when your work must not wait indefinitely behind
channels (#365). A channel's own key ignores it: a channel's class comes from
config. See [configuration.md](configuration.md#latency-classes).

Three key formats:

- the channel id, for channel work: the turn, its forks (appraisal,
  critique, and the consolidation fork at compaction), and the `fork_self` tool;
- `subagent:<task_id>` for a subagent run;
- `<plugin>:<process tag>:<UID>` for work a plugin owns, such as
  `memory:consolidation:<channel id>:<id>` for catch-up consolidation
  (#985, #1016); a channel id contains a colon (`irc:#lex`), so the UID is not
  colon-free and a reader must match the stable prefix, not split on `:`. The
  `<UID>`
  is one id per run, so a scheduler can stop or resume one run without the
  others: use the work's trace id when it has one, and mint one (a uuid)
  when it doesn't. A subscriber that wants all runs for a given plugin process tag
  — a policy plugin under #366, a metrics query — matches on the stable
  `<plugin>:<process tag>:` prefix; that prefix is part of the contract. The
  `lease.*` events tag `lease_key`, so a per-run key adds one tag value per
  run; no in-tree sink aggregates by tag today (#366 should account for it).

Five built-in sites open a scope: the channel turn, `ForkPlugin.fork`,
the subagent `work()`, the `fork_self` tool's `work()` and
`MemoryPlugin._consolidate_range`. Everything else, vision included,
inherits the caller's key. A plugin must open its own scope when it makes
model calls outside a channel turn (a timer, a background loop, a startup
task) and give it a `<plugin>:<process tag>:<UID>` key (one per run). Work
inside a turn needs nothing.

A chat call with no key is a bug in the plugin that made it, but it is not
refused: it runs under the synthetic key `unleased:<stage>`, so on a
provider with `heads` it waits for a head like any other key, and it logs an
ERROR naming the stage and the synthetic key, once per stage per process;
later calls log at DEBUG (#986). Embedding calls need no key and never log
this. The key is recorded in `usage_log.lease_key` and as the `lease_key`
tag on `on_metrics` events, the synthetic one included.

#### Leases

On a provider that declares `heads`, a keyed chat call is sent only while
its key holds a lease on one of those heads (PRD §3.13). The default order:
a key keeps its head across calls while no other key waits, gives it up at
its next call boundary (no call in flight) when one does. A waiting key past
its latency bound is granted a free head first (the furthest past first);
otherwise waiting keys are served first come, first served. A plugin needs nothing beyond its
`lease_scope` for this; the wait happens inside `LLMClient.chat`.
`on_llm_response` fires while its call still counts as in flight, so an
implementation must not make a chat call on the same bounded provider from
inside it: on `heads: 1` that call waits for a head its own caller holds,
and never gets it.

Long upkeep can step aside of its own accord between chunks:

```python
from corvidae.hooks import get_dependency
from corvidae.llm_plugin import LLMPlugin

llm = get_dependency(self.pm, "llm", LLMPlugin)  # declare depends_on = frozenset({"llm"})
if llm.leases is not None:                       # None: no provider declares heads
    # run_id: this run's stored id — the one used to open the lease_scope
    # at the start of the run (see the example above)
    llm.leases.yield_key(f"myplugin:digest:{run_id}")   # the same per-run key
```

`yield_key` gives up the key's head on every provider where it holds one,
at once if no call of the key is in flight, else when the last one ends,
and puts the key's waiting calls at the end of the line. If no other key is
waiting once the key is idle, the yield is dropped and the key keeps its
head: it is already first. Under the default order
a yield is rarely needed, since contention already moves the head at every
call boundary; it is for work that wants to give way ahead of the
least-recently-used choice.

`llm.leases.snapshot(provider)` returns a `ProviderView` (declared heads;
holders with how long they have held and whether a call is in flight;
waiters in order with how long they have waited) without any I/O.
`stop(provider, key)` and `resume(provider, key)` exist for a scheduler
plugin (#366): a stopped key gives up its head at once if idle, else when
its calls in flight end, and
its calls wait until it is resumed, with no timer. A plugin that stops a key
owns resuming it. An unknown or unbounded provider raises `ValueError`
naming the bounded ones.

`on_metrics` carries a named numeric value with dimensional tags
(StatsD/OpenTelemetry common denominator; dotted names like
`llm.tokens.prompt`, `llm.latency_ms`). Emit metrics from any hook or tool
with `await self.pm.ahook.on_metrics(name=..., value=..., tags=...)`.

Names a plugin can rely on: the kernel emits `agent.turn.failed` once per failed
turn, a failed retry included, tagged `channel` and `exception` (the exception
type's name) — the name and both keys are the contract, because core counts
errors from them (#1060, TRD K10) — and `MetricsPlugin` emits `llm.tokens.*`,
`llm.latency_ms`, `llm.errors` and `llm.lease_wait_ms` from `on_llm_response`.
**Reentrancy constraint:** never emit from inside an `on_metrics`
implementation — pluggy dispatches back into the same implementation and
recurses forever.

### Hook result resolution

These hooks return a value. Hooks marked `firstresult=True` (sequential) stop at the first non-None return. Wrapper chain hooks use `firstresult=True` with an identity seed; implementations use `@hookimpl(wrapper=True)` to compose transforms. Broadcast gate hooks use `resolve_reject_wins` for result resolution.

| Hook | Strategy | Returns | Behavior |
|------|----------|---------|----------|
| `should_process_message(channel, sender, text, trace_id)` | reject-wins (broadcast) | `bool \| None` | Any `False` vetoes the message; any `True` (with no `False`) accepts; `None` if all defer |
| `should_send_response(channel, text, emission, trace_id, annotations)` | reject-wins (broadcast) | `bool \| Refusal \| None` | Any `False` or `Refusal` withholds the emission; anything else sends it |
| `should_execute_tool(channel, tool_name, arguments, trace_id)` | reject-wins (broadcast), under the check allowance | `bool \| Refusal \| None` | Any `False` or `Refusal` refuses the call, and the refusal becomes its result; a raising implementation is no refusal |
| `should_start_work(channel, kind, source_channel, trace_id, annotations)` | first refusal wins (called by hand) | `WorkRefusal \| None` | The first `WorkRefusal` stops the work and becomes the starting tool's result; anything else is no opinion |
| `resolve_agent_turn_error(channel, error)` | `firstresult=True`; declared by `agent` | `str \| None` | First non-None string wins; chain stops. If all return None, the default message names the failure class (timeout, unreachable server, or an HTTP status) and gives its remedy: a timeout or an HTTP error asks the user to try again, while an unreachable backend the daemon has scheduled a retry for says the answer will come when the model server is back. When no retry could be scheduled (no kernel clock registered), the unreachable message falls back to asking the user to try again rather than promising a retry that will not happen. `LLMPlugin` registers a `trylast` handler that explains an unloaded router model, any non-2xx `LLMHTTPError` (naming the status, an actionable hint, and a short provider body), and connection/timeout failures that point at `llm.providers.<name>.base_url`; it defers (`None`) for anything else. To inspect HTTP failures yourself, check `isinstance(error, corvidae.llm.LLMHTTPError)` and read `error.status`, `error.body`, and `error.model`. |
| `resolve_agent_compaction(channel, conversation, max_tokens)` | `firstresult=True`; declared by `agent` | `bool \| None` | First non-None return stops the chain. `CompactionPlugin` uses `trylast` (returns True). Third-party plugins run at default priority. |
| `transform_tool_result(tool_name, result, channel)` | `firstresult=True` wrapper chain | `str \| None` | Wrappers compose transforms in LIFO order. The seed returns the input unchanged. Non-wrapper hookimpls short-circuit the seed via firstresult. |
| `transform_agent_display_text(channel, text, result_message)` | `firstresult=True` wrapper chain; declared by `agent`, which supplies the seed | `str \| None` | Wrappers compose transforms in LIFO order. The seed returns the input text unchanged. Non-wrapper hookimpls short-circuit the seed via firstresult. |
| `transform_system_prompt(channel, text)` | `firstresult=True` wrapper chain | `str \| None` | Wrappers compose in LIFO order, so a later wrapper's text lands after an earlier one's. The seed returns the input text unchanged. |
| `resolve_conversation(channel)` | `firstresult=True` | `list[dict] \| None` | First non-None result wins. `PersistencePlugin` uses `trylast` as fallback. Called once when a channel's conversation is first initialized, and by `AcpPlugin` for `session/load`. |

`resolve_agent_compaction` — sequential hook (`firstresult=True`). The first handler returning a non-None value stops the chain. `CompactionPlugin` runs last (`trylast=True`) as the default strategy and returns True. A third-party plugin at default priority runs before it — if it returns non-None, `CompactionPlugin` is never called.

`transform_tool_result` fires for all tool calls — it is invoked from `dispatch_tool_call` in `corvidae/tool.py`, which is used by both the main agent loop and background subagent loops. It does not fire for pre-dispatch errors (JSON parse failure or unknown tool name).

`transform_agent_display_text` — `result_message` is the raw assistant message dict from the LLM response. It may contain `reasoning_content` if the model produces thinking tokens. `text` is the string content extracted from that message. Wrapper implementations receive the chain result (the output of inner wrappers or the seed) via `yield`. Non-wrapper implementations that return `None` defer to the seed, which returns `text` unchanged.

Example hook returning a value:

```python
@hookimpl
async def should_process_message(self, channel, sender: str, text: str, trace_id: str | None) -> bool | None:
    if sender in self.blocklist:
        return False
    return None  # no opinion
```

## Tool registration

Tools **must** be coroutine functions (`async def`) with type-annotated parameters. `Tool.from_function()` enforces this at registration time and raises `TypeError` if given a sync callable. The docstring's first line becomes the tool description for the LLM. See [Avoid blocking the event loop](#avoid-blocking-the-event-loop) for what `async def` means in practice — the check rejects sync functions, but it cannot detect blocking I/O called from inside an async one. Register tools in `on_register_tools`:

```python
from corvidae.hooks import hookimpl
from corvidae.tool import Tool

class WeatherPlugin:
    @hookimpl
    async def on_register_tools(self, tool_registry: list) -> None:
        async def get_weather(city: str, units: str = "metric") -> str:
            """Get current weather for a city."""
            return await fetch_weather(city, units)

        tool_registry.append(Tool.from_function(get_weather))
```

`Tool.from_function()` infers the tool name from `fn.__name__` and generates a JSON schema from the type annotations. Parameters prefixed with `_` are excluded from the schema — they are injected at call time, not supplied by the LLM.

### Timeouts and cancellation

Every tool call is bounded by `tools.call_timeout` (default 600 s, per-tool
`tools.timeouts`). A tool that has its own timeout can declare it so dispatch
skips the outer bound when the tool's own is not longer:

```python
get_weather.own_timeout = lambda: self._timeout   # a number, or a zero-arg callable
```

Point it at the value the tool really uses; it is read at every call. Set it
on the registered function, partial or instance itself (a class-level property
is not read). A callable that raises, or a non-number, is ignored with one
`WARNING` and the outer bound applies.

On timeout the tool is cancelled. Clean up, then let `CancelledError`
propagate: a tool that swallows it has its result discarded and a `WARNING`
logged. `shell` (`corvidae/tools/shell.py`) is the model for subprocess
cleanup: on `CancelledError` it kills and reaps its process, then re-raises.
Work run through `asyncio.to_thread` and blocking code cannot be cancelled
(a cancelled `write_file` may still write the file).

## Context injection (ToolContext)

Tools that need channel context, the task queue, or the tool call ID declare a `_ctx: ToolContext` parameter. Corvidae injects it automatically; the LLM never sees it.

```python
from corvidae.tool import Tool, ToolContext

class MyPlugin:
    @hookimpl
    async def on_register_tools(self, tool_registry: list) -> None:
        async def enqueue_work(instructions: str, _ctx: ToolContext) -> str:
            """Enqueue background work."""
            from corvidae.task import Task
            from corvidae.attribution import get_attribution

            async def work():
                return await do_something(instructions)

            task = Task(
                work=work,
                channel=_ctx.channel,
                description=instructions[:80],
                annotations=get_attribution().get("annotations") or {},
            )
            await _ctx.task_queue.enqueue(task)
            return f"Enqueued task {task.task_id}"

        tool_registry.append(Tool.from_function(enqueue_work))
```

`ToolContext` attributes:
- `channel: Channel | None` — the channel this tool call is executing on
- `tool_call_id: str` — the LLM-assigned call ID for this invocation
- `task_queue: TaskQueue | None` — the queue of the plugin registered as `task`, for background work (None if `task` is not registered). A plugin whose tool uses it declares `task` in `depends_on`, so that disabling `task` stops startup naming the plugin instead of leaving a tool that answers with an error

The example returns before its background work finishes, so it has already answered its call: the `Task` carries no call id, and its result arrives as a notification on the channel. A `Task` given the launching turn's annotations delivers them, less `trace_id`, on that notification; a `Task` without them delivers `task_id` alone.

## Avoid blocking the event loop

Every tool runs on the single main asyncio event loop. A synchronous blocking call inside a tool — `requests.get`, `time.sleep`, a slow `open(...).read()`, a sync database driver — stalls the entire process: the main agent, every running tool call, every background task, and every channel queue all wait until the call returns.

The `Tool.from_function()` async check rejects functions defined with `def` instead of `async def`, but it cannot see what your `async def` does internally. If your code calls a blocking library, you are responsible for moving that call off the event loop with `asyncio.to_thread()`. The pattern used by the built-in file tools (`corvidae/tools/files.py`) is the model: a small sync helper does the I/O, the async tool awaits it via `to_thread`.

```python
import asyncio
from corvidae.hooks import hookimpl
from corvidae.tool import Tool

def _lookup_sync(symbol: str) -> str:
    # Blocking call — sync HTTP client, sync DB driver, slow file read, etc.
    import requests
    return requests.get(f"https://api.example.com/{symbol}", timeout=5).text

class QuotePlugin:
    @hookimpl
    async def on_register_tools(self, tool_registry: list) -> None:
        async def lookup(symbol: str) -> str:
            """Look up a stock quote."""
            return await asyncio.to_thread(_lookup_sync, symbol)

        tool_registry.append(Tool.from_function(lookup))
```

For common cases the standard library and ecosystem offer native async alternatives — prefer them when available:

- HTTP — use `aiohttp` (see `corvidae/tools/web.py`).
- Subprocesses — use `asyncio.create_subprocess_shell` / `create_subprocess_exec` (see `corvidae/tools/shell.py`).

As a last-resort safety net, `execute_tool_call` detects a sync callable registered as a bare `Tool(name=..., fn=sync_fn, schema=...)` (bypassing `Tool.from_function()`) and wraps the call in `asyncio.to_thread()`, logging a warning. Treat that warning as a bug to fix in the plugin, not a supported registration path.

## Writing to sessions.db

A plugin writes the kernel's `sessions.db` as a unit: a synchronous function
the kernel runs in one transaction on a worker thread, under a deadline.

**Upgrading a plugin (#1211).** `persistence.db` is read-only now. A plugin
that wrote through it, or opened its own read-write connection to
`sessions.db`, fails at its first write with `attempt to write a readonly
database` (or keeps writing through its own connection, outside the deadline).
Move each write into a unit as below, or move the plugin's tables to its own
database file.

```python
from corvidae.hooks import get_dependency
from corvidae.persistence import PersistencePlugin
from corvidae.session_writer import WriteClosed, WriteCursor, WriteRevoked


async def note_seen(self, channel_id: str, text: str) -> int | None:
    persistence = get_dependency(self.pm, "persistence", PersistencePlugin)

    def unit(cur: WriteCursor) -> int | None:
        # The read that decides the write runs in the unit, so nothing
        # can change between the check and the insert.
        row = cur.execute(
            "SELECT id FROM my_notes WHERE channel_id = ? AND text = ?",
            (channel_id, text),
        ).rows
        if row:
            return row[0][0]
        return cur.execute(
            "INSERT INTO my_notes (channel_id, text) VALUES (?, ?)",
            (channel_id, text),
        ).lastrowid

    try:
        return await persistence.write(unit, owner="my_plugin", deadline_s=2.0)
    except WriteRevoked:
        return None  # rolled back; the kernel already logged an ERROR naming you
```

Call `write` only once persistence has started: the store opens in
`persistence.on_start`, and `write` before that raises `RuntimeError`. `write`
returns whatever the unit returns. If the unit raises, the transaction rolls
back and the exception comes out of `await persistence.write(...)` unchanged.
`owner` is the name that appears in the log when your unit is revoked.

**The unit contract:**

- **Synchronous, SQL only.** The unit takes the `WriteCursor` and nothing else.
  No `await`, no model call, no network, no file I/O inside it; do those before
  or after. That is the point: a unit that cannot await cannot sit on the write
  lock behind a model call. Pure computation on the rows you read is fine.
- **Reads that decide the write go inside.** A watermark compare-and-set, a
  `lastrowid` used as a foreign key, a near-duplicate check, a `rowcount` check:
  all in the same unit. Reads that do not decide a write can use
  `persistence.db`.
- **Do not issue `BEGIN`, `COMMIT`, `ROLLBACK` or `END`.** The kernel owns the
  transaction. Nothing stops you, but a unit that commits itself can leave part
  of its rows behind when it is later rolled back.
- **No scripts.** There is no `executescript` (CPython's issues its own
  `COMMIT`). Hold multi-statement DDL as a tuple of statements and run one
  `cur.execute` each.
- **`cur.execute(sql, params)` returns a `WriteResult`** with `.rows` (every
  row, fetched eagerly, as tuples), `.lastrowid` and `.rowcount`.
  `cur.executemany(sql, seq)` is DML-only and returns no rows. Neither hands
  you a live cursor.
- **Parameter types.** Values must be `None`, `int`, `float`, `str` or `bytes`.
  A `bytearray` or `memoryview` is copied to `bytes`, a subclass of a plain
  type to its base type, and an `enum.Enum` member binds by its `.value` (so
  `MessageType.CONTEXT` is stored as `'context'`). Anything else raises
  `TypeError` naming your owner, the parameter and its type; convert it first
  (`sqlite_vec.serialize_float32` already returns `bytes`). Parameter sets are
  sequences (copied to tuples) or mappings with `str` keys (copied to dicts); `executemany` takes any iterable of them,
  which the kernel turns into a list before the unit takes its lock.
- **Deadline.** `deadline_s` defaults to 5 s and must be in `(0, 30]`, or
  `write` raises `ValueError`. Schema units (DDL, `ALTER`, backfilling a new
  column) should pass `MAX_WRITE_DEADLINE_S`. Work that might not fit in 30 s
  is split into several units, a few hundred rows each; memory's
  `message_fts` backfill is the model.
- **Keep to the cursor.** A cursor used after its unit ended raises
  `RuntimeError`; after revocation it raises `WriteRevoked`.

**`WriteRevoked`.** A unit still running at its deadline is interrupted and
rolled back, the kernel logs one ERROR naming `owner` and the deadline, and
`await persistence.write(...)` raises `WriteRevoked` (`.owner`, `.deadline_s`).
None of the unit's rows persist. If your Python is stuck rather than the SQL,
the thread keeps running until the function returns, but every cursor call it
makes after that raises. Decide what your plugin does on `WriteRevoked`: the
kernel's `log_message` logs a WARNING and drops the row, while
`on_compaction` lets the exception propagate.

**`WriteClosed`.** A call that arrives after the writer was closed — shutdown
has run, or the daemon is stopping — raises `WriteClosed` (`.owner`, `.path`,
and `.deadline_s` as `nan` because no deadline elapsed). That covers `write()`
and the writer's two other statement paths, `load_extension` and
`set_journal_mode`, which name the plugin or themselves in `.owner`. The message
names the path and says to start a new writer; nothing of the unit runs. It is a
`WriteRevoked` subclass, but the remedy differs: retrying on a fresh writer is
safe, while `WriteRevoked` means the unit's rows were discarded.

**Extensions.** `await persistence.load_extension(path, owner="my_plugin")`
loads a SQLite extension on the write connection, outside any transaction. It
does not touch `persistence.db`; load it there yourself if you read through it.
Memory does both and degrades to FTS5-only if the writer's load fails.

**`persistence.db` is read-only.** A write on it fails with `attempt to write a
readonly database`, so a missed conversion shows up at once. After
`await persistence.write(...)` returns the commit is done and the next read
sees it.

**Your own file.** A plugin that wants its own write connection, or a write
that cannot be made short, uses its own database file (as the markdown
recall plugin does with `index.db`); the route is for the kernel's file only.
Opening a read-write connection to `sessions.db` yourself is outside the
guarantee, and a test in the tree fails on it for bundled plugins.

## What the kernel exports to plugins

These are the kernel modules and names the bundled plugins (the
`corvidae-cognition` plugins, `cross-channel-send`, and the rest under
`packages/`) import. The table is a map, not a contract: before a formal
release there is no declared plugin API, and anything here may change. A
plugin may import any kernel module, listed or not; one outside this table
is more likely to change without a note here, and keeping up with it is the
plugin owner's job. Nothing checks what a plugin imports, and a bundled
plugin has no special standing (#1026).

| Module | Names |
|---|---|
| `corvidae.hooks` | `CorvidaePlugin`, `TransportPlugin`, `hookimpl`, `get_dependency`, `resolve_single_result`, `final_was_unsent` |
| `corvidae.fork` | `quote`, `window_db_ids`, `ViewInputs`, `view_call`, `ForkRefused`, `WindowSnapshot`, `snapshot_window`, `build_fork_prompt`, `snap_cut_forward`, `snap_cut_to_tool_boundary` (see [Forking the window](#forking-the-window) and [The view call](#the-view-call)) |
| `corvidae.fork_plugin` | `ForkPlugin` (see [Forking the window](#forking-the-window)) |
| `corvidae.attribution` | `get_attribution`, `set_attribution`, `reset_attribution`, `lease_scope` |
| `corvidae.tuning` | `config_value`, `resolve_tunable` |
| `corvidae.channel` | `ChannelRegistry`, `resolve_persisted_channel`, `ChannelNotReady` |
| `corvidae_web` | `WebhookDelivery`, `WebhookHandler` (for subscribers to the webhook ingress) |
| `corvidae_web` | `Panel` (see [Adding a web console panel](#adding-a-web-console-panel)) |
| `corvidae.context` | `MessageType`, `ContextWindow`, `count_tokens`, `message_tokens` |
| `corvidae.task` | `Task` |
| `corvidae.tool` | `Tool`, `ToolContext`, `tool_to_schema` |
| `corvidae.persistence` | `PersistencePlugin` (`.write`, `.load_extension`, `.db` read-only), `add_column_if_missing` (async, for your own connection), `add_column_if_missing_sync` (takes a `WriteCursor`, for use inside a unit), `view_rows`, `decodable_summaries` |
| `corvidae.session_writer` | `WriteCursor`, `WriteResult`, `WriteClosed`, `WriteRevoked`, `DEFAULT_WRITE_DEADLINE_S`, `MAX_WRITE_DEADLINE_S`, `open_session_store` (see [Writing to sessions.db](#writing-to-sessionsdb)) |
| `corvidae.llm_plugin` | `LLMPlugin` |
| `corvidae.prompts` | `resolve_prompt` |
| `corvidae.clock` | `Clock`, `Timer` (see [Acting on time and quiet](#acting-on-time-and-quiet)) |
| `corvidae.held` | `HeldContext`, `Contribution`, `HeldBatch`, `BatchPlan`, `STUB_ANNOTATION`, `FRAME_HEADER`, `frame` (see [Contributing text for the next turn](#contributing-text-for-the-next-turn)) |
| `corvidae.checks` | `gather`, `Gathered`, `resolve_check_allowance` (see [Say which phase a plugin acts in](#say-which-phase-a-plugin-acts-in)) |
| `corvidae.spill` | `NotificationSpill` (see [Spilling a long notification](#spilling-a-long-notification)) |
| `corvidae.llm` | `LLMClient`: for offline operator commands that build the daemon's clients without a running plugin manager (`corvidae reconsolidate`). An ordinary plugin gets its client from `LLMPlugin` |
| `corvidae.runtime` | `Runtime`: `load_config`, `setup_logging` and `load_plugins`, the startup steps the daemon and the restart pre-flight share, plus `arm_exit_bound()` — the exit watchdog with the configured `daemon.exit_timeout`, for a process whose exit is not `run()`'s to bound (the restart pre-flight, #757). For tools that check a config the way the daemon boots, not for ordinary plugins |
| `corvidae.outbound` | `OutboundMessage`, `OutboundThinking`, `OutboundToolStatus`, `OutboundProgress` (for senders and transports) |

The kernel never imports a plugin outside it. A plugin that needs a kernel
plugin resolves it at runtime with `get_dependency(self.pm, "<name>", Type)`;
it reaches any other plugin through hooks ([Plugin boundaries](#plugin-boundaries)).

## Acting on time and quiet

To run something later, use the kernel clock. To do something when the
agent has nothing to do, implement `on_idle`. The agent loop fires it once
every `daemon.idle_interval` seconds (default 30) while no channel has an
item queued or in flight; tool calls and background tasks may still be running, so check `Agent.waiting_work()` (tool calls and queued items, not background tasks) if you must not act while they do. It carries nothing:
your plugin decides whether to act, from its own state and, when it waits
for a period of quiet, from the time of the last logged message.

```python
from corvidae.clock import Clock
from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl
from corvidae.persistence import PersistencePlugin


class Tidy(CorvidaePlugin):
    depends_on = frozenset({"clock", "persistence"})

    @hookimpl
    async def on_start(self, config):
        self.clock = get_dependency(self.pm, "clock", Clock)
        self.persistence = get_dependency(self.pm, "persistence", PersistencePlugin)
        self.last_tidy = self.clock.now()
        self.timer = self.clock.call_later(3600, self.hourly, name="tidy.hourly")

    @hookimpl
    async def on_stop(self):
        self.timer.cancel()

    @hookimpl
    async def on_idle(self):
        async with self.persistence.db.execute(
            "SELECT MAX(timestamp) FROM message_log"
        ) as cursor:
            (last,) = await cursor.fetchone()
        now = self.clock.now()
        # Ten minutes with nothing logged, and not already done this spell.
        if now - max(last or 0.0, self.last_tidy) >= 600:
            self.last_tidy = now
            await self.tidy()

    async def tidy(self) -> None: ...
    async def hourly(self) -> None: ...
```

The cognition package has a helper for that read,
`corvidae_cognition.quiet.last_logged_at(db, channel_id)` (all channels when
`channel_id` is None, leaving out the compaction summary rows, which are
written backdated).

The loop awaits every `on_idle` implementation before it starts the next
interval, so a slow one delays everyone's: start long work in a task of
your own and return. Work can arrive as soon as the hook is dispatched; if
you act after an `await` and must not act while work waits, re-check with
`Agent.waiting_work()`. `on_idle` is upkeep (consolidation, a cache warm,
an index reconcile): it does plugin-owned work and must never start a turn
or enqueue work on a channel (principle 13), so it never calls `on_notify`.
The heartbeat is the one agency exception. Starting a turn on time is the
scheduler's job: its firings go through `on_notify` and run a full turn.

`call_later` and `call_at` are one-shot; re-arm from the callback for a
periodic job. `call_soon(cb, name=...)` runs once on the next loop step.
Cancel timers in `on_stop`; the Runtime cancels stragglers afterwards.
Callbacks must let `asyncio.CancelledError` through. In tests,
`tests/fake_clock.py`'s `install_kernel_clock(pm)` registers a fake clock,
so time moves only when the test says so, and a test fires `on_idle` by
calling the implementation. Full semantics:
[design.md](design.md#the-idle-tick-on_idle).

## Spilling a long notification

A plugin that cuts text before notifying a channel calls the spill service
instead of `on_notify`. The service cuts the text to your limit, writes the
full text to a file where a channel's tools can read it, and has the kernel
say so in the header; you write no marker and keep no annotation for it.

```python
from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl
from corvidae.spill import NotificationSpill

class MyPlugin(CorvidaePlugin):
    depends_on = frozenset({"registry", "spill"})

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        self._spill = get_dependency(pm, "spill", NotificationSpill)

    async def _deliver(self, channels, text: str) -> None:
        # One call for all channels: one file, however many are notified.
        await self._spill.notify(
            channels, source="my_plugin:thing", text=text,
            annotations={"origin": "my_plugin:thing"}, limit=8000,
        )
```

`notify` takes the resolved channels, so resolve them first. Text at or under
`limit` goes out unchanged. Each channel gets its own `on_notify` with
`tool_call_id=None` and a fresh copy of `annotations`. A channel gets the
file's path in its header only if an enabled tool there declares it reads
spill files; a tool does so by setting an attribute on the function:

```python
async def read_log(path: str) -> str:
    "Read a log file."
    ...

read_log.reads_spill_files = True
```

Set it only on a tool that can open an arbitrary path (`read_file` and
`shell` do). Declare a tool that cannot, and the agent is told about a file it
cannot reach.
Tuning (directory, size cap, age) is in
[configuration.md](configuration.md#daemon--daemon-level-settings), and the
mechanism in [design.md](design.md#notification-spill-spillpy).

### Declaring untrusted output

A tool whose result carries text its author doesn't control (a fetched page,
a file's contents, a search snippet, a third-party service's reply) declares
it the same way, on the registered callable:

```python
async def fetch_ticket(id: str) -> str:
    "Fetch a ticket body."
    ...

fetch_ticket.returns_untrusted = True
```

The kernel then renders each result of that tool in the nonce fence under a
header it builds, naming the tool and the call id and labelling the content
untrusted outside content, so the text can't imitate a header, a role or an
instruction. Your tool returns plain text and does no framing of its own; the
stored result is unchanged and the fence is applied when the prompt is built.
The declaration is read when the call is dispatched and the answer is stored
on the result row, so changing it later does not re-render history, and a
tool unregistered while it runs stays fenced. It is strict: only `True` counts
(`1` or a callable does not). Without it a result reaches the model as before.
MCP tools are declared by the client for every server, with no setting. See
[design.md](design.md#untrusted-tool-results).

### Declaring a tool read-only

A tool that critique's after-the-exchange run may call on the model's behalf declares itself read-only on the registered
callable:

```python
async def search_notes(query: str) -> str:
    "Search the notes index."
    ...

search_notes.reads_only = True
```

Declare it only when the tool changes no stored state, access statistics
included, and sends nothing anywhere but the operator's
configured model providers (an embedding call is fine; a web request is
not). No tool is read-only by default, and the kernel takes your word for
it: `corvidae.tool.declares_read_only(fn)` reads the attribute, and only
`True` counts. MCP tools are never declared. Critique calls such a tool only
after the exchange (see [Forking the window](#forking-the-window)). The call
is not offered to the pre-tool-use check (`should_execute_tool`, once built)
and fires no tool hook, and its result reaches the
model fenced as untrusted whatever `returns_untrusted` says. A tool that
writes on some path (lazy schema creation, a statistics bump) is not
read-only on that path, so guard the path or don't declare it.
`docs/threat-model.md` ("Read-only tool calls in a fork") records what a
wrong declaration costs.

## Plugin boundaries

How one plugin may reach another (#1178): the mechanism the PRD's §4
decision log records for principle 1, which asks that no plugin depend on
another without declaring it. The short form:
**depend downward by type, sideways by hook.**

### Hold a reference only to a kernel plugin

A plugin may hold a reference to another plugin only when all three hold:

1. the target is a kernel plugin (one under `corvidae/`: `agent`,
   `registry`, `persistence`, `clock`, `task`, `llm`, `tools`,
   `spill` and the rest);
2. it is named in the holder's `depends_on`;
3. it is resolved with `get_dependency(self.pm, name, Type)`.

Everything else goes through a hook, so a bare `pm.get_plugin(name)` has no
use in a plugin. Walking `pm.get_plugins()` to find one, such as the
`TransportPlugin` that owns a channel, is the same reach with no name: ask the
kernel instead (`owning_transport(pm, channel)` from `corvidae.hooks` returns
the owner's `TransportFacts` — `transport`, `conversational`,
`check_allowance`, `latency_class` — or None; #1193). The two cases differ for a reason. A call such as
`clock.now()` needs a typed answer at once from a layer that is always
loaded, and a hook would add broadcast semantics to something with one
provider. A peer plugin may be absent, and which way a dependency between
two peers points is a design choice that a string lookup hides.

`tests/test_plugin_boundary.py` enforces the lookup half. It fails on a
`get_plugin` call under `packages/` (tests excluded) that its `ALLOWED`
list does not cover, and on an entry that covers more calls than remain.
The list held the calls that predate the rule, each with the issue that
removed it. It is empty now: the last, planning's read of `goals`, went in
#1181, where planning owns `resolve_planning_goals` and goals
implements it. New work never adds an entry. A missing kernel plugin is not
something a plugin works around:
`get_dependency` raises naming it, and a test that builds a plugin manager
by hand registers the kernel plugins its plugin uses (`add_kernel_registry`
and `add_kernel_held`, which also installs `HeldSpec`, in `tests/helpers.py`;
`install_kernel_clock` in `tests/fake_clock.py`; #1180).

**Choosing a fallback.** A plugin may call `pm.has_plugin(name)` for a name
in its own `optional_depends_on`, once (at `on_start` is the usual place), to
decide which fallback to run when that peer is not loaded; it does not call
`get_plugin` on a peer for this. Critique does it for `appraisal`: with
appraisal registered it acts only through appraisal's hooks, and without it
logs one INFO line and samples lenses itself (see "When nobody answers").

### Firing a hook depends on its owner

A hook does not remove a dependency; it points it. Firing a hook depends on
its spec, and implementing one does not: with no spec and no implementation
loaded, `pm.ahook.<name>` raises `AttributeError`; a spec with no
implementation returns `[]` (observe) or `None` (`resolve_`); an
implementation with no spec runs if something fires the hook, and is
harmless because nothing does while its owner is absent.

So **a plugin fires only hooks in `AgentSpec` or hooks whose owner it names
in `depends_on`.** Startup validation then reports a missing owner by name
instead of the first call failing. Implementing a plugin's hook needs no
dependency; list the owner in `optional_depends_on` so a missing owner is
logged at DEBUG (see [Plugin dependencies](#plugin-dependencies)).

Who owns a spec follows from that:

- **One caller, any number of implementers:** the caller owns it
  ([Declaring hooks in a plugin](#declaring-hooks-in-a-plugin)).
- **A plugin asking others for a value, with its own fallback:** the asker
  owns a `resolve_` hook.
- **Many callers:** a *protocol plugin* can own the hook. It declares the
  spec and has next to no behaviour of its own, so depending on it costs a
  caller nothing. It needs no implementation of its own hook, except that a
  `transform_` hook still needs the owner's `trylast` seed (above). A
  protocol plugin must live in a distribution every caller can depend on.
  `trace` (`corvidae_cognition/trace.py`) is the first: it owns
  `on_trace_record` and `resolve_trace_origin`. Its one behaviour is a
  startup warning, when the optional sink `outcome_log` is not loaded,
  naming the reporters whose records go unwritten.
- **The kernel takes a hook when its callers span distributions that should
  not depend on one another**, not because there are many of them.

### Events and services

Something one plugin wants from another has one of two shapes:

- **An event** is an `on_` hook. The caller tells whoever listens and does
  not care who that is.
- **A service** is a `resolve_` hook. The caller needs one answer and
  supplies its own fallback when the answer is `None`.

A protocol plugin that declares both is a service interface written as
hooks.

An event or service can also be a *contribution* hook, where the asker owns
the spec and the peers supply the content. Appraisal's three hooks are the
example (cognition.md, "AppraisalPlugin"): `on_appraisal_prompts(channel,
trigger)` collects `(lens, question)` offers from whoever implements it,
and `on_appraisal_before_send` and `on_appraisal_idle` hand the scores back.
Critique implements them and appraisal never names critique. Treat what a
contribution hook returns as untrusted input: appraisal drops a malformed
or duplicate offer, and a non-list result or non-string objection, with a
warning.

**No plugin reads another plugin's tables.** Table and column names are not
a contract; raw SQL on a peer's table is a service call with no interface.
Prefer pushing the data on an event, so no read is needed; otherwise ask
through a `resolve_` hook the reader owns or depends on. The tree does not
fully comply yet: critique's provenance check still searches memory's
`message_fts`. The reads of `exchange_log` are gone: appraisal's went with
the removal of the appraisal vector, and gates' went when it began asking
`resolve_trace_origin`.

**Hint the types on both sides.** The spec carries the return annotation, as
the kernel's do (`resolve_channel(...) -> "Channel | None"` in
`corvidae/hooks.py`). A shared return type lives in the owner's module, and
implementations annotate the same type. `pm.ahook` is untyped, so the caller
annotates the variable it assigns the result to, and the checker covers
everything after that line. Nothing verifies that an implementation's
annotation matches its spec; that is accepted, and no check is planned.

### When nobody answers

A caller whose optional provider is not loaded falls back, and principle 1
already asks a plugin to document what the system does without the other.
Two cases, two log levels:

- **No provider loaded:** say so once, at startup, at INFO, naming the
  plugin and the fallback, in the form `critique: no appraisal loaded,
  lenses are chosen at random`. An absent optional plugin is a configuration
  the operator chose, not a fault, and a warning on every call teaches the
  operator to ignore warnings. `trace` is the deliberate exception: when
  `outcome_log` is not loaded it warns once at start, at WARNING, because
  the owner asked that a disabled outcome log not drop records silently.
- **A loaded provider that failed:** WARNING, each time. That is a rescue in
  the sense of AGENTS.md "Error messages".

A `None` guard that changes behaviour without either line is a bug. The
held-text store has no such fallback to log: without the `funnel` policy it
admits every held entry as offered. With `held` itself disabled, a plugin that
lists it in `depends_on` stops startup, and one that lists it in
`optional_depends_on` has its hookimpls for `held`'s hooks reported at DEBUG.

### `annotations` is stamped at creation

A producer writes `annotations` when it creates an item, and nothing writes
to it afterwards. The dict is copied at each hop, into tool calls and
notifications, so a key added later in a hook reaches some readers and not
others. This is narrower than "never mutate what you are handed": a
`transform_` hook still enriches before a handoff, and a contribution point
such as `on_web_console_init(panels)` still has implementers append. If a
plugin ever needs to enrich `annotations`, the form is a transform at item
creation, before the first copy; none exists, and none is to be built
without a second use.

### Say which phase a plugin acts in

A cognitive process meets a turn in one of three phases (#1176). A plugin's
docs say which phase each of its activities runs in; one plugin may span
phases.

Any plugin that acts on a message turn may contribute CONTEXT, in whichever
phase it acts. The phase decides when that CONTEXT reaches the model, what
else the plugin may do, and what it owes.

| Phase | Hook | Its CONTEXT reaches the model | It may also | It must |
|---|---|---|---|---|
| Before composition | `before_held_compose` | in the turn being composed if it answers within the channel's check allowance, else at the channel's next turn | nothing more; there is no output yet to judge | answer within the allowance ([Contributing text for the next turn](#contributing-text-for-the-next-turn)) |
| Before effect | `should_send_response`, `should_execute_tool` | with what is sent back to the model (a held reply's objections arrive as CONTEXT), or at the next turn if the verdict is late | refuse; an in-time refusal ends the wait for the others | answer within the channel's check allowance ([Output gating](#output-gating), [Refusing a tool call](#refusing-a-tool-call)) |
| Idle | `on_idle`, background work | at the channel's next turn (`held.hold`), or in a turn it wakes (`held.hold_and_wake`) | nothing more; nothing is pending to stop | yield when a message arrives |

Admission gating (`should_process_message`) comes before any of these: no
exchange exists yet, so it is outside the model and is not a phase. An
`on_idle` implementation or timer callback that is upkeep never wakes a channel
([Acting on time and quiet](#acting-on-time-and-quiet)); only an agency
producer, such as the scheduler or the heartbeat, starts a turn. The two
gathering phases are one kernel primitive, `corvidae.checks.gather`: it
publishes to every implementation of a hook, waits for the answers up to the
channel's check allowance, and hands an answer that misses it to its caller's
`on_late` handler. Idle has no gather. A
plugin that adds its own hook can run it under the same allowance by calling
`gather` with a `phase` and an `on_late` handler, which may return whether the
late answer brought something; its own callers are `held`'s `before_agent_turn`
(before composition) and the loop's reply and tool-call gates (before effect).

## Plugin dependencies

Declare `depends_on` as a class attribute (a set of plugin names). `validate_dependencies()` raises `RuntimeError` at startup if any declared dependency is not registered, or if the dependency graph contains a cycle. The error message includes the full cycle path, e.g. `Dependency cycle detected: a -> b -> a`.

```python
class MyPlugin(CorvidaePlugin):
    depends_on = {"agent", "task"}
```

To get a typed reference to a dependency:

```python
from corvidae.hooks import get_dependency
from corvidae.tool_collection import ToolCollectionPlugin

tools_plugin = get_dependency(self.pm, "tools", ToolCollectionPlugin)
registry = tools_plugin.get_registry()
```

`get_dependency` raises `RuntimeError` if the plugin is not found and `TypeError` if it is the wrong type.

Only a kernel plugin is resolved this way ([Plugin boundaries](#plugin-boundaries)).
A plugin reaches a non-kernel plugin through hooks, and lists in `depends_on`
the owner of every plugin-owned hook it fires.

A plugin that works with another plugin when it's there and without it
otherwise declares `optional_depends_on` instead. A missing optional
dependency is not an error, and optional dependencies aren't part of cycle
detection. The declaration is documentary: it only changes the log level of
a hookimpl with no spec (above) and doesn't order loading. Its use is to
implement the optional plugin's hooks, not to look the plugin up.
Say once at startup what your plugin does without it
([When nobody answers](#when-nobody-answers)).

```python
class ProfilerPanel(CorvidaePlugin):
    optional_depends_on = frozenset({"web"})

    @hookimpl
    async def on_web_console_init(self, panels):
        panels.append(...)  # only called when web is loaded
```

If the owner is absent, the impl stays registered with no spec and is
never called. See [Declaring hooks in a plugin](#declaring-hooks-in-a-plugin).

## Contributing text for the next turn

A plugin with text for the model (a recalled note, a reviewer's verdict, a heads-up) does not append CONTEXT to the window itself. It gives the text to the held-text store (`corvidae/held.py`, plugin `held`, #1176), which waits for a turn that can take it, frames it as data, appends it as one CONTEXT row per batch, and announces what went in; the loop logs the row. `held` works from its own `before_agent_turn` and `on_agent_response` and declares `before_held_compose`, `transform_held_admission` and `on_held_admitted`; the loop calls none of its methods. There are three routes, by when the text is ready:

| Route | Use it when | The text reaches the model |
|---|---|---|
| `before_held_compose` returns a `Contribution` | you can answer for the turn being composed | in that turn's prompt if you answer within the channel's check allowance, else at the channel's next turn |
| `held.hold(channel, source, entries)` | the text is ready outside a turn and can wait for any turn | at the channel's next turn, whatever its origin; wakes nothing |
| `held.hold_and_wake(channel, origin, source, entries, stub_text=None)` | the text should also start a turn | one `on_notify` stub wakes the channel; the text is admitted at the turn of that `origin` |

### `before_held_compose`

```python
from corvidae.held import Contribution
from corvidae.hooks import CorvidaePlugin, hookimpl

class NotesPlugin(CorvidaePlugin):
    # The hook is held's: without this, a daemon with held disabled logs the
    # hookimpl as a possible typo.
    optional_depends_on = frozenset({"held"})

    @hookimpl
    async def before_held_compose(self, channel, trace_id, annotations) -> Contribution | None:
        # Look up what this turn needs; None (or an empty Contribution) when nothing.
        notes = await search_notes(channel)  # your own lookup
        if not notes:
            return None
        return Contribution(
            source="notes",
            entries=[n.line for n in notes],
            keys=[n.key for n in notes],  # optional: one stable identity per entry
        )
```

- The hook must be `async` and return a `corvidae.held.Contribution` or `None`. Anything else is logged at WARNING and dropped (the plugin is named only when the answer was late; an in-time one is logged with its type and the channel). An empty `Contribution` is allowed: it admits nothing but still fires `on_held_admitted`, so a source can close its records.
- It runs on every turn but a retry, from `held`'s `before_agent_turn`, which starts while other `before_agent_turn` implementations may still be running. `held` does not fire it with `pm.ahook`: it calls every implementation concurrently with `corvidae.checks.gather` and waits no longer than the channel's [check allowance](configuration.md#check-allowance). Await your lookup in the hook itself. An answer in time is in this turn's prompt. A late one is held as it arrives and admitted at the channel's next turn that can take it; it wakes nothing, and your coroutine is not cancelled, so tolerate running past the turn. A hook that raises is logged and counts as no opinion. The miss is a `check.missed` metric tagged `hook: before_held_compose` and `phase: before_compose`.
- `source` is the frame label (`[CONTEXT from notes — …]`) and the key of `funnel.budgets.<source>`.
- `keys`, if given, is one stable identity per entry. With the funnel loaded, an entry is then a duplicate when its key already appears in a CONTEXT row framed for your source, so a line that re-renders with a new age or score is not admitted twice. The match is containment, so render the key into the line (memory renders its record id; a folder source can carry `<!--notes/page.md#intro-->`), choose keys that cannot occur inside one another (memory's ends in a paren), and give exactly one per entry. A list of the wrong length is logged at WARNING naming the source and both lengths, and the entries are held unkeyed. Without keys, dedupe matches each entry's whole text against every CONTEXT row, so render stably.
- A contribution is offered at one turn only. An entry the admission policy does not admit (over a budget, say) is dropped, not queued behind later turns, and a newer held contribution from your source replaces an older one still waiting (logged at WARNING), because the older is stale.
- On a turn with a tool call outstanding on the channel (its `pending_tool_call_ids` is not empty), nothing is appended. The in-time contributions are held and admitted at the next turn that can append, so a message that arrives mid-call gets its recall one turn late.

`on_held_admitted(channel, source, trace_id, admitted_keys, duplicate_keys)` tells you what happened to a batch you contributed. It fires once per offered batch, one with nothing admitted included, after the admission is applied and before the admitted row is logged, so read neither the log nor a row id there. A key is the entry's key, or its text when you gave none; a key in neither list was dropped. `trace_id` is the trace that produced the batch, not the admitting turn's, so stash what you need under `(channel.id, trace_id)` in `before_held_compose` and write your records here, as memory does for its access stats and retrieval log. Every source's batches arrive at every implementation, so return at once unless `source` is yours and you hold a stash for that trace.

### `hold` and `hold_and_wake`

```python
from corvidae.held import HeldContext
from corvidae.hooks import CorvidaePlugin, get_dependency

class ReviewerPlugin(CorvidaePlugin):
    # The store is a plugin under corvidae/: name it, then resolve it by type (#1178).
    depends_on = frozenset({"held"})

    async def deliver(self, channel, findings: list[str]) -> None:
        held = get_dependency(self.pm, "held", HeldContext)
        # Wake the channel with one stub; the findings arrive at that turn.
        await held.hold_and_wake(
            channel, origin="review", source="review", entries=findings,
            stub_text="Background review: findings are waiting.",
        )
```

- Both are `async`; `entries` are pre-formatted lines, admitted as one frame in the order given. An empty list does nothing. `hold` wakes nothing.
- `hold_and_wake` holds the entries for the channel's turn *of that origin*, and fires one `on_notify` stub (`tool_call_id=None`) to start it. While a stub for a `(channel, origin)` is pending, later batches for the pair queue behind it and fire no second stub, and the first stub's text stands: a wake notification keeps the text it was queued with, so a batch queued behind another's stub does not choose what the woken turn is told. With `stub_text=None` the stub reads `<n> pending <source> item(s)`. The stub's annotations are `{"origin": origin, "held_stub": True}`; `corvidae.held.STUB_ANNOTATION` is that key, and `held` recognises a stub by it (cross-channel notes carry origins too). A turn whose annotations hold `task_id`, a background report, has no origin for `held`, so it takes no wake's entries even when its annotations carry a stub's. Keep `origin` short: it shows in the notification header.
- A stub whose turn cannot append (a tool call is outstanding) is deferred, not lost: `held` re-fires it from `on_agent_response` once the channel's pending set is empty. A stub that fails to fire is retried the same way, logged at WARNING. A stub whose turn raises before its batches are admitted is not retried by anyone: the pair stays pending, and later batches for it queue until a turn of that origin admits them.
- Kept batches keep their keys and creation time when a policy leaves some of their entries out.
- An entry over `agent.held_entry_max_chars` (default 8000) is cut to that many characters and the rest goes to the notification spill, with a line saying where. It is never dropped.
- Held text is in memory only. A restart drops it, and `on_stop` logs one WARNING per channel naming the count and sources.

### What `held` owns and what a policy owns

`held` always frames: every admitted batch is wrapped in the data-not-instructions header and footer (`corvidae.held.frame`), and no hook can remove it, whatever `transform_held_admission` returns. Late-check rows get the same frame. It also owns the ceiling above, the [admission rule](design.md#held-text-and-before_held_compose) and the announcement. It applies no admission budget and no expiry.

`transform_held_admission(channel, conversation, batches)` is the policy hook (a `firstresult` hook with `held`'s own admit-all seed). The store calls it once per admitting turn with every due batch, each a `HeldBatch(source, entries, keys, created, trace_id, once, origin)` (`created` is `Clock.monotonic()` when it was held, so a policy that wants a TTL reads it). It returns one `BatchPlan(batch, admit, duplicate, drop)` per batch it decides on, entry indexes in admission order; the order of the list is the order rows are appended. An entry it lists nowhere stays held when the batch was pushed (`hold`, `hold_and_wake`, a late check) and is dropped with a WARNING when it is a `once` contribution. A policy that raises, or returns a malformed plan (an index out of range, or listed twice), is logged at WARNING and the store admits every entry as offered. With no policy plugin loaded the same happens silently: `plugins.disabled: [funnel]` leaves held text framed and unbudgeted. The cognition `funnel` is the one policy that ships ([cognition.md](cognition.md#funnelplugin-packagescorvidae-cognitioncorvidae_cognitionfunnelpy)).

### Writing a recall source

If your plugin looks something up for each user turn (a wiki, a folder of
notes) and wants the result in the prompt as CONTEXT, don't write the
`before_held_compose` hook above yourself. `RecallSourceMixin` in
`corvidae_cognition.recall` (cognition extra) already does the parts every such
source repeats: it checks that the turn is a user turn, builds the query, keeps
a cooldown and a single search in flight per channel, runs your search under a
timeout, catches and logs its failures, and returns the `Contribution`. You
supply two methods.

```python
from corvidae.hooks import CorvidaePlugin, hookimpl
from corvidae_cognition.recall import RecallContext, RecallSourceMixin


class NotesRecall(RecallSourceMixin, CorvidaePlugin):
    # The frame label, and the key of funnel.budgets.<source_name>.
    source_name = "notes"
    # Your own agent.yaml block; the mixin reads cooldown and timeout from it.
    config_key = "notes_recall"

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        # Raises ValueError on a malformed block, which aborts startup.
        self.init_recall(config)

    async def search(self, query: str, ctx: RecallContext) -> list[dict] | None:
        # Hits in rank order, or None or [] for none. May raise.
        return await lookup(query)  # your own lookup

    def render(self, hit: dict) -> str:
        # One line per hit; render it the same way every time (see below).
        return f"{hit['title']}: {hit['text']}"
```

The mixin is a helper, not a plugin: it has no entry point. Your class does,
and `plugins.disabled` switches your source off by that name. The mixin sets
`optional_depends_on = frozenset({"held"})`; a source that sets its own lists
`held` in it too. The rest of the
contract:

- **When it searches.** Only when the window ends in a plain user message
  with text. CONTEXT rows below that message are looked through, because
  another plugin's `before_agent_turn` may have
  appended CONTEXT (a timestamp, say) under the user's words. A turn that a tool result or an agent reply ends is skipped. The
  query is memory's `retrieval_query` with `previous_reply` context: the
  unanswered user messages, preceded by the agent's last reply.
- **Settings.** `<config_key>.cooldown` (seconds, 0 or more, default 5) and
  `<config_key>.timeout` (seconds, greater than 0, default 10). Put your own
  keys in the same block; the mixin ignores them. No block gives the defaults and
  logs nothing. A bad value raises `ValueError` naming the key, the value and
  what is accepted. A top-level `cooldown` is not read.
- **Cooldown and single-flight.** At most one search is in flight per channel,
  and a channel is not searched again until `cooldown` seconds after the
  last search started. A search that failed or timed out still counts as one.
  A turn skipped by either rule is not retried: the next turn asks again.
- **Fail-soft.** A search that raises, or runs past `timeout`, is logged at
  WARNING with your source name, the channel and the traceback, and the turn goes
  on without it. A gather cancelled at shutdown is not a failure and logs
  nothing. A hit whose `render` raises is dropped with a warning and the
  others stand. `search` must not swallow `CancelledError`.
- **Same turn or the next.** The mixin awaits your search inside
  `before_held_compose`, so a hit that comes back within the channel's check
  allowance is in the same turn's prompt. A slower one is held and admitted
  at the channel's next turn, and wakes nothing. `timeout` bounds the search
  itself; it is not the allowance.
- **Size and freshness.** The mixin has no `k`, no bands and no score
  threshold. With the funnel loaded, what fits is
  `funnel.budgets.<source_name>`, an entry bigger than the whole budget is
  dropped with a warning, and `funnel.ingest_ttl` ages out a late result no
  turn collected. Without it every hit is admitted as offered; `held`'s
  only limit is `agent.held_entry_max_chars`. Whether a hit is relevant enough
  to show is not decided here (#674).
- **Render stably.** `RecallSourceMixin` passes no dedupe keys, so a mixin
  source is deduped by whole-line containment, and a line that carries
  something that changes (an age, a rank) re-admits the same hit every turn.
  A source that writes its own `before_held_compose` can pass `keys=` on its
  `Contribution`, and a keyed entry is deduped on the key instead.
- **Leftovers are dropped.** A contribution is offered at one turn only, so a
  hit the funnel skips for budget is dropped, not queued behind later turns.
- **Tests.** Pass a fake clock as `init_recall(config, now=clock)`. See
  `tests/cognition/test_recall_mixin.py` for a source on a real plugin
  manager.

## Injecting context before agent turns

`before_agent_turn` fires before every LLM call, and a plugin may append to `channel.conversation` in it. Use it for state that is not text for the model to weigh as data, or when you must append directly; a row you append there is persisted by the `Agent` (unless it carries a `_db_id`), with no framing, dedupe or budget. For text from retrieval, a reviewer or any other source, use [Contributing text for the next turn](#contributing-text-for-the-next-turn) instead: `held` frames it as data and the loop persists it.

`before_agent_turn` implementations run concurrently, and `held`'s is one of them. What an implementation does before its first suspension has happened by the time any `on_held_admitted` implementation runs, so a plugin that forwards `before_agent_turn` and `on_held_admitted` to one helper can note the turn first and read it in the admission. Rows added in the hook are logged in window order after the hook returns.

Compaction summarizes only `MESSAGE` entries, but a `MessageType.CONTEXT` row in the range it drops leaves the window with it; CONTEXT in the retained tail stays.

## Forking the window

A background process that wants the agent's own context and voice, and on
a single-slot llama-server wants to reuse the cached prompt instead of
evicting it, can run as a **fork** of the channel's window (GitHub issue
#51, [design.md](design.md#forks)). A fork is one LLM call: the foreground
turn's render of the window, up to a cut, plus one `user` instruction.

```python
from corvidae.fork import window_db_ids
from corvidae.fork_plugin import ForkPlugin
from corvidae.hooks import get_dependency

class MyPlugin(CorvidaePlugin):
    depends_on = frozenset({"fork"})

    @hookimpl
    async def on_start(self, config: dict) -> None:
        self._fork = get_dependency(self.pm, "fork", ForkPlugin)

    @hookimpl
    def register_llm_stages(self, stages: dict[str, str]) -> None:
        stages["review"] = "chat"              # the stage the fork below names

    async def review(self, channel, rowid: int) -> str | None:
        conv = channel.conversation
        if (
            not self._fork.fork_enabled("review")   # agent.forks must enable "review"
            or conv is None
            or rowid not in window_db_ids(conv.messages)
        ):
            # Live-window work skips on a miss, with a warning naming the
            # stage, channel, trace and what was missing (PRD §3.8.5).
            logger.warning("review skipped on channel %s: forks off or row %s not in the window", channel.id, rowid)
            return None
        try:
            result = await self._fork.fork(
                channel, "Pause here and review your last answer. Reply in JSON.",
                stage="review",
                extra_body={"response_format": {...}},
            )
        except Exception as exc:
            logger.warning("review skipped on channel %s: fork failed (%s)", channel.id, type(exc).__name__, exc_info=True)
            return None
        return result.text
```

- `ForkPlugin.fork(channel, instruction, *, stage, cut=None, extra_body=None, snapshot=None, continuation=(), offer_tools=False)` makes one model
  request and returns `ForkResult(text, message, usage, model, latency_ms)`. `model` is the model the fork
  request was sent with (`LLMClient.request_model(body)`, so an
  `extra_body["model"]` override shows), for plugins that record how their
  output was made; `ForkPlugin.fork` always sets it, so it is None only when a
  `ForkResult` is built without it. `latency_ms` is that request's elapsed
  time, as the `stage done` line logs it. `fork_enabled(stage)` says whether
  `agent.forks` enables a stage. `snapshot` (a `WindowSnapshot` from
  `snapshot_window`) renders that copy of the window instead of the live one,
  with the tool schemas the window had. `cut=None` forks
  the whole window;
  `cut=k` forks `messages[:k]` (use `snap_cut_to_tool_boundary` if `k`
  might split a tool cycle, or the prefix won't match the cache).
- `stage` is required, and must be a stage you registered with
  `register_llm_stages` (an unregistered name raises `ValueError`). The call
  goes to that stage's profile: the one the operator maps it to under
  `llm.stages`, else the default chat profile. Name the stage, never a
  profile.
- It sends the rendered window's tool schemas, as they stand (a fork never
  refreshes or writes the window's tool view, so after a registry change it
  keeps the old list until the channel's next turn), with `tool_choice: "none"` (`"auto"`
  when you pass `offer_tools`) and the
  channel's runtime overrides, so the render matches the foreground turn; the
  prefix is cached only if the stage's profile is the foreground turn's, or
  differs from it in sampler-side keys. Don't pass `reasoning_effort` or
  anything else the chat template renders into the prompt in your own
  `extra_body`: that breaks the cached prefix. There is no fork budget key:
  the operator bounds a stage's reasoning and output with
  `reasoning_budget_tokens` and `max_tokens` in its profile's `extra_body`.
  Where a runtime override and the stage profile set the same key, the
  profile wins on a fork (the override is not sent); your `extra_body` beats
  the profile, and `tool_choice` (`"none"`, or `"auto"` with `offer_tools`) beats everything (design.md,
  "Body precedence").
- `offer_tools` (default `False`) sends `tool_choice: "auto"`. A reply that
  carries `tool_calls` then comes back in `ForkResult.message`, unvalidated;
  `fork` never runs a call. Answer the calls yourself, append the reply and your
  `tool` rows to a list, and pass it as `continuation` on the next call: it is
  appended after the instruction, so the prefix still matches. You own
  the checks, the cap and the framing; critique's after-the-exchange run is the
  worked example (`_answer_tool_calls`, with the read-only rule in
  [Declaring a tool read-only](#declaring-a-tool-read-only)). Without
  `offer_tools`, a reply with `tool_calls` raises `ForkRefused`. Each call to
  `fork` is metered and logged on its own.
- It mutates nothing, persists nothing, fires no hooks and dispatches no
  tool. A tool call written out as text raises `ForkRefused`; no window or no
  client for the stage raises `ForkUnavailable`. Treat these as a miss: skip the live-window work and log it. Keep a non-fork path only for windowless work (seeding, imports), and for a range that has left the window or a stage whose output can't be skipped, as compaction does: for those use the view call below, not a prompt that describes the conversation.
- Set your own `stage` attribution around the call; `ForkPlugin.fork` adds
  `mode="fork"`. Tag any standalone call you keep `mode="standalone"`.
- Check containment yourself: a fork only makes sense while the rows your
  process is about are still in the window (`window_db_ids`).
- Read the instruction from static config via `resolve_prompt` (#411),
  not `resolve_tunable`, unless you want the agent to be able to rewrite it.
  Prompt keys accept a string (inline text), `{"file": path}`, a list of
  paths, or absent (built-in default). Resolve in `on_init` and
  `on_config_watcher_reloaded`; a failed reload keeps the previous value.
- Stage names are opaque strings. List yours in `agent.forks.stages` (or
  leave it null for all stages).

### Adding a critique lens

A plugin adds a critique lens by implementing CritiquePlugin's
`on_critique_init(config, add_lens)` and calling
`add_lens(Lens(name, fork_prompt, appraisal_question, wakes=False,
before_send=False))`.
`fork_prompt` is the brief only: critique puts it in the lens's `## Lens: <name>` section and appends the reply format itself, one JSON key per lens, because every lens selected at a point shares one instruction and reply. Don't end the brief with a reply format of your own or tell the fork not to call tools;
`appraisal_question` is one line the appraisal fork answers to
decide whether this lens is worth running on an exchange (every lens that beats "none" runs); `wakes`
says whether its non-empty objections wake the channel (default no: they
wait as CONTEXT for the next turn). `before_send` (default `False`) also
offers the lens on a final draft before it is sent, scored by the same
`appraisal_question`; leave it off unless the lens makes sense on text not
yet sent. A before-send lens runs inline in the send check, and its
objections go back to appraisal, which refuses the draft on them and holds it
for one revising turn (#1149). Built-ins other
than retention are always offered there. There are no thresholds, reply
patterns or sample rate (#1078); a lens without a question is rejected with
a warning.

A good question is one line, about the exchange the fork has just read, and
answerable from the window: "Does the reply make concrete commitments,
figures or promises that could be wrong or go unkept?" Questions compete
with the other lenses' and with "none", so a vague one scores everywhere and
a broad one steals exchanges from the others. Operators can reword it with
`critique.lens.<name>.appraisal_question`. Declare
`optional_depends_on = frozenset({"critique"})`. The full contract and
rejections are in [cognition.md](cognition.md#critiqueplugin-lenses-other-plugins-add-on_critique_init).

A lens that needs live context implements `transform_critique_prompt(channel,
trace_id, lens_name, instruction)` and returns `instruction` with its text
appended, or `None` for every other lens. `instruction` is one lens's section
(its `## Lens: <name>` heading and brief), not the whole fork instruction,
because the lenses at a point share one instruction; the exchange quote and the reply
format follow the sections and are not passed. A result that is not a string is
ignored with a warning, and the fork uses the untransformed section
([cognition.md](cognition.md#critiqueplugin-lens-context-from-other-plugins-transform_critique_prompt)).

### The view call

When the work is about a range that is no longer in the live window, send the
agent's rendered view of it (PRD §3.8) rather than a standalone prompt. That
is a window (live, or rebuilt from `message_log`) rendered with
`build_fork_prompt` under the channel's system prompt, plus your instruction
as the last `user` message, sent with `view_call(client, channel_id,
messages, extra_body=...)` on a client you bind once
(`llm.get_client("<your stage>")`, a stage you registered with `register_llm_stages`). It sends no tools, raises `ForkRefused` on
a reply with tool calls (structured or written out), and tags the call
`mode="standalone"`; set your own `stage`, channel and trigger attribution
around it. Get the channel's system prompt, budget (`max_tokens`) and
mid-conversation role from
`ForkPlugin.view_inputs(channel_id)`, which returns a `ViewInputs`
(it ignores `agent.forks`). `view_rows` and `decodable_summaries` in
`corvidae.persistence` read the rows a reload would load under a summary.
Trim the rebuilt window to `max_tokens` with `ContextWindow.fit_to_budget`,
as the live loop does. Do not use the view for judgment
of an exchange: that must fork the live window (PRD §3.8.2). Memory's
`build_catchup_segments` is the worked example.

## Message gating and lifecycle

The `should_process_message` gate fires before a message enters the conversation. Implement it to filter messages by sender, rate limit, or apply channel muting:

```python
class FilterPlugin(CorvidaePlugin):
    @hookimpl
    async def should_process_message(self, channel, sender: str, text: str, trace_id: str | None) -> bool | None:
        if sender in self.muted_users:
            return False  # Reject
        return None  # No opinion; other plugins decide
```

### Refusing internal work

`should_start_work` is the gate for work the agent starts itself, as
`should_process_message` is for work a sender starts. `subagent` (kind
`task`), `fork_self` (kind `fork_self`) and `notify_other_channel` (kind `note`) offer
their work before they enqueue anything; `channel` is the queue it would land
on and `source_channel` where it comes from. Return a `WorkRefusal` to
refuse:

```python
from corvidae.admission import WorkRefusal

class BudgetPlugin(CorvidaePlugin):
    @hookimpl
    async def should_start_work(self, channel, kind: str, source_channel: str | None, trace_id: str | None, annotations: dict) -> WorkRefusal | None:
        if self.spent >= self.budget:
            return WorkRefusal("budget.max", "wait for running work to finish, or raise budget.max in agent.yaml")
        return None  # No opinion
```

`limit` is the config key reached and `remedy` the plain-language next step;
the starting tool returns `Not started: <limit> reached — <remedy>` as its
result and the kernel logs one warning naming the kind, both channels and the
limit. Declare all five parameters without defaults. Never offered, so never
refusable: the result of work already started (a task completion
notification, a deferred tool result) and an ordinary tool call. `Agent.waiting_work()` and `Agent.waiting_messages()` tell a
verdict how much accepted work is waiting (see
[design.md](design.md#agent)).

Unlike `should_process_message`, an implementation that raises does not take
the call down: `offer_work` calls each implementation itself, logs the
exception (`should_start_work implementation <plugin> raised ...`) and treats
it as no opinion, so one broken plugin cannot hide another's refusal. The
cost is that a broken limiter fails open; log and return `None` yourself if
you want a different message.

When a message is admitted or rejected, plugins are notified via `on_message_admitted` or `on_message_rejected`. These fire exactly once per message. The `on_trace_started` hook fires after the write of the trace-originating message (the initial USER message or a standalone notification), whether or not it was written; it fires once per message in a coalesced burst, in arrival order, though only the last message's trace gets the turn (see Traces) — it receives the database rowid (nullable), the originating text, and the item's annotations dict:

```python
class LogPlugin(CorvidaePlugin):
    @hookimpl
    async def on_message_admitted(self, channel, trace_id: str, sender: str, text: str) -> None:
        await self.log_event("message_admitted", trace_id, sender)

    @hookimpl
    async def on_trace_started(self, channel, trace_id: str, rowid: int | None, text: str, annotations: dict) -> None:
        await self.log_event("trace_started", trace_id, rowid, annotations)
```

## Channels

A channel is a `transport:scope` pair like `irc:#general` or `cli:local`. Each channel has its own `ContextWindow` initialized on first message.

```python
channel.id              # "irc:#general"
channel.transport       # "irc"
channel.scope           # "#general"
channel.conversation    # ContextWindow | None
channel.matches_transport("irc")  # True
```

`id` is the key and never derives from a name. A transport that knows a name a
reader could use sets it, for the model to read and for nothing else:

```python
channel.name            # "#general", or "thread merge-order in #general", or None
channel.sender_names    # {"408709225498542081": "schuyler"} — ids to display names
channel.addressed       # True / False: did this message address the agent? None: not known
```

All are optional. The names are data; `addressed` renders as the fixed words
`addressed: yes` or `addressed: no`, and None renders nothing. A transport
that sets `addressed` assigns it before every `on_message` call on that
channel and dispatches that channel's messages one at a time; core reads it
once, at admission. When any is set, the prompt carries a
system message `[metadata: sender: schuyler (id 408...); channel: #general (id irc:#general); addressed: yes]`
before the person's message, which is left exactly as the person typed it.
`build_prompt` renders it per person row and drops it when it repeats the
header of the row before, so a burst from one sender carries one. A transport
that sets none gets no header. `sender_names` is filled by the transport
before it calls `on_message`; core reads it once, at admission, and stores it
in the row's provenance record ([design.md](design.md#provenance-header-and-fence)).

Channels are created on-demand when messages arrive, or pre-registered in `agent.yaml`:

```yaml
channels:
  irc:#general:
    register_prompt: "This is #general; keep it brief."
    max_context_tokens: 16000
```

A transport can ship a default register for its channels by implementing `resolve_agent_register_prompt(channel)`: open with `if not self.owns(channel): return None` and return the register text. `corvidae.channels._registers.shipped_register(*names)` joins fragments from `corvidae/channels/registers/`. The Agent asks only when no `register_prompt` is configured for the channel, and appends the answer after `agent.system_prompt`.

To add a section to the system prompt on every channel, or only on some, wrap `transform_system_prompt` instead; it sees the register whatever its source (see [Extension points](#extension-points)).

The `irc` transport is provided by `IRCPlugin` (registered via the `corvidae` entry point group). Its config block:

```yaml
irc:
  host: irc.libera.chat       # IRC server (default irc.libera.chat)
  port: 6667                   # IRC port (default 6667)
  nick: corvidae               # Bot nickname (default corvidae)
  tls: false                   # Use TLS (default false)
  channels: ["#general"]       # Channels to join
  message_chunk_size: 400      # Max UTF-8 bytes per IRC message (default 400)
```

The `signal` transport is provided by `SignalPlugin` (same entry point group). It speaks JSON-RPC to a `signal-cli daemon` that is already running — corvidae never starts one. Its config block:

```yaml
signal:
  socket: /run/corvidae/signal.sock   # signal-cli daemon socket (required)
  account: "+15550001111"             # the bot's own number (required)
  allow:                              # default-deny; E.164 or ACI
    - "+15551234567"
  message_chunk_size: 2000            # Max UTF-8 bytes per message (default 2000)
```

Omitting the block leaves the plugin loaded but inert. A Signal channel created from an inbound message has the sender's ACI as its scope (`signal:8f2c1c9a-…`), never a phone number — `sourceNumber` is absent under phone-number privacy, and a scope that can vanish would fork the channel's persisted history. Numbers in config are resolved forward to ACIs after the transport connects. See [signal-ops.md](signal-ops.md) for provisioning and [configuration.md](configuration.md) for the full key reference.

### `resolve_channel` for transport authors

Something other than an inbound message sometimes needs a channel: `SchedulerPlugin` fires a reminder after a restart, holding only the persisted id. It calls `registry.get(channel_id)`, then the `resolve_channel` hook, then `registry.get_or_create(transport, scope)` from the split id. If your transport creates channels with config a bare `get_or_create` would miss, implement the hook, and keep it default-free (the startup arg-binding guard, `tests/test_hook_arg_binding.py`, rejects a defaulted `channel_id`: pluggy would silently pass your default instead of the caller's id):

```python
@hookimpl
async def resolve_channel(self, channel_id: str) -> Channel | None:
    transport, sep, scope = channel_id.partition(":")
    if transport != "mytransport" or not sep or not scope:
        return None          # not ours: defer to the next implementation
    return self._channel_for(scope)   # the same path inbound messages take
```

`SignalPlugin` implements it so an ACI it has not seen since startup still gets its E.164 alias's `ChannelConfig`. When your transport owns the id but cannot apply its config yet (Signal before its first alias resolution), return None. The scheduler sees that a plugin with `transport` equal to the id's prefix implements the hook, so it holds the row and retries every few seconds rather than falling back to a default-configured channel. Don't return None for an id you own and will never be able to build: the row would retry forever. IRC and CLI don't need it; the registry fallback is already correct for them. Channels no transport owns (`internal:heartbeat`) also take the fallback, and since `TransportPlugin.send` delivers only to the transport that owns a channel, replies there go only to the log and `sessions.db`.

### Writing a transport

Subclass `TransportPlugin` (in `corvidae.hooks`), set `transport` to the name your channel ids start with, set `conversational = True` if a person on the other end can let an exchange wind down (a chat), and override the outbound methods your transport can display. They are plain methods, not hookimpls, and each takes the channel and an event from `corvidae.outbound`:

| Method | Event | Fields |
|---|---|---|
| `send_message` | `OutboundMessage` | `text`, `latency_ms` (None if unknown) |
| `send_thinking` | `OutboundThinking` | `text` |
| `send_tool_status` | `OutboundToolStatus` | `tool_name`, `status` (`"dispatched"` or `"completed"`), `args_summary`, `result_summary`, `tool_call_id` (None if unknown) |
| `send_progress` | `OutboundProgress` | `text` |

The base class implements the `on_send` hook once: it drops events for channels the transport does not own, then dispatches by event type. Methods you don't override are no-ops, which is how a chat transport skips reasoning and tool status. `TransportPlugin` also declares `depends_on = frozenset({"registry"})`.

```python
from corvidae.hooks import TransportPlugin
from corvidae.outbound import OutboundMessage

class MyTransport(TransportPlugin):
    transport = "mytransport"

    async def send_message(self, channel, event: OutboundMessage) -> None:
        await self.client.post(channel.scope, event.text)
```

`conversational` is a plain fact about the transport, default `False`. Plugins that tailor the system prompt to chats read it: with the `silence` plugin loaded, a conversational transport's channels get the silence instruction, and a transport left at `False`, third-party ones included, never does. IRC, Discord, Signal, WhatsApp and Zulip set it; ACP, web and the CLI don't.

`latency_class`, default `None`, names the latency class your channels get when no `channels` entry sets one (#365). The bundled transports declare `interactive` where a person waits for each reply (ACP, web and the CLI) and `conversational` for a chat (IRC, Signal, Discord, Zulip, WhatsApp). Those two names ship with bounds (5 and 60 seconds). A name of your own is a name only: the operator gives it a bound in `llm.latency_classes`, and until then your channels get `agent.latency_class`. See [configuration.md](configuration.md#latency-classes).

The filter is `owns(channel)`, which by default is `channel.matches_transport(self.transport)`. Override it to narrow it: `WebPlugin` also requires that it is enabled. Widening is reserved for one case, the CLI's `attach()` (#1059), which claims a channel no other transport owns and refuses one that another does — anything else that widens gives one channel two owners, and the extras that read this filter (`silence`'s conversational test, `outbound-cap`'s transport check) then treat it as whichever owner they happen to see first. Inbound hooks are not filtered for you; open each inbound hookimpl with `if not self.owns(channel): return`.

The WhatsApp transport carries two delivery limits that are deliberate rather than incidental, and worth knowing before copying its shape. Inbound delivery is at-most-once: a message id is remembered only once the message has been handed to the agent, and the id is recorded even when the hand-over raised — corvidae's hook guard swallows the raise, so a message whose handler failed is marked seen and its replay is suppressed (a 512-id window covers the replay a reconnect carries). The direction is deliberate: a duplicate turn is worse than a lost one, and an implementation that raised has usually seen the message. Notifications are queued and handled by one worker for every chat, so arrival order holds and the read loop stays free for the replies handlers wait for; the known cost is head-of-line blocking — a handler stuck on a slow sidecar call holds every other chat behind it for up to the client's call timeout (30 s by default), accepted rather than paying for a worker per chat.

### Transports with per-turn state

A transport that holds state for the length of a turn (Discord's and Signal's typing slots, ACP's pending prompt, the CLI's input prompt) releases it in `send_message`, which runs when a final is sent. Discord and Signal release every outstanding slot there, since one final can answer a coalesced burst (PRD §3.1.19). A final the gate vetoed, or an empty one, never gets there, so the transport also implements `on_agent_response` and releases the same state when `corvidae.hooks.final_was_unsent(channel)` is true. A sent final's row is a normal message, so it releases in `send_message` only: once per final either way. Three rules:

- Open with `if not self.owns(channel): return`. `on_agent_response` reaches every transport.
- Do the ownership check, `final_was_unsent` and the release synchronously, before the first `await`. Implementations run concurrently, so another transport's implementation can interleave at any `await`.
- If `final_was_unsent` raises, log a warning and release nothing. A stuck indicator is better than a double release.

The `IRCPlugin` and web transports keep nothing per turn, so they don't need it.

### ACP transport

`AcpPlugin` (`corvidae` entry point `acp`) speaks Agent Client Protocol v1
over stdio when launched via `corvidae acp`. It does **not** connect under
`serve` / `cli` unless `config["_acp_mode"]` is set (only the `acp`
command does that). Startup misconfiguration — a missing config file, an
invalid YAML document, or an invalid config value — exits non-zero with a
single line naming the config path (`Config error:` from Runtime for an
unreadable or malformed YAML file, `Error:` otherwise), so an editor shows
the diagnosis instead of a traceback.

Optional YAML block (all keys optional today; presence is enough to
document intent):

```yaml
# acp:
#   # Reserved for future agentCapabilities / logging hints.
#   # Mode is not enabled by YAML alone — use `corvidae acp`.
```

For step-by-step setup in Zed and bb, see [acp-clients.md](acp-clients.md).

**bb smoke (`customAcpAgents`):**

1. `uv sync --extra acp --extra dev --extra cognition` (add `--extra discord` if you use it)
2. Point bb at Corvidae, e.g. command `uv` with args
   `run --directory /path/to/corvidae corvidae acp` (or a wrapper script).
3. `bb thread spawn --provider acp-corvidae --prompt "…" ` (provider name
   per your bb config).
4. Confirm a reply and any tool rows in the timeline.

Channel ids are `acp:<sessionId>` and stay stable across `session/load`
and `session/resume` (history is keyed on that id in `sessions.db`).
Advertised capabilities: `loadSession`, plus `sessionCapabilities.list` /
`resume` / `close`. `session/delete` is not advertised. Disable the
plugin with `plugins.disabled: [acp]` if needed.

**Client input this transport rejects or ignores.** `session/new`,
`session/load`, and `session/resume` require `cwd` to be an existing
directory; anything else returns JSON-RPC `invalidParams`. The `cwd` is
recorded for `session/list`, but tools still run in the process working
directory — a differing `cwd` is logged at WARNING rather than acting as a
chdir. `mcpServers` and `additionalDirectories` are accepted and ignored
with a WARNING; configure `mcp:` in `agent.yaml` for MCP servers. Prompts
must carry at least one text block: image, audio, and resource blocks are
logged and dropped, and a prompt with no text at all returns
`invalidParams` instead of an empty turn. An unknown session id is
`resourceNotFound` for `prompt`, `load`, `resume`, and `close` alike.

A prompt always ends. If the client connection dies while the final
message is being delivered, the turn still completes with `end_turn` and
the failed delivery is logged at WARNING: the reply is in `message_log`
and a later `session/load` replays it (#99). If the turn never starts
(the enqueue fails), its future is cleared so a later prompt cannot
inherit it. A second `session/prompt` on a session that already has one
in flight is `invalidRequest`; the first prompt is left untouched, and a
client that wants to steer sends `session/cancel` first (#93; the policy
and its revisit trigger are in `docs/prd.md`).

The ACP loop owns stdin/stdout, so the process stops when the loop ends:
a client disconnect initiates a normal shutdown, and a loop crash is
logged and then exits non-zero, so a client sees a failed provider
instead of a live process with a dead transport.

## Registration order

Plugins are loaded from the `corvidae` entry-point group by `corvidae/plugin_loader.py`. The entry point loading order is non-deterministic — it is not guaranteed to match any specific sequence. The following plugins are registered:

```
registry          (ChannelRegistry)     — explicit, before entry points load
persistence       (PersistencePlugin)   — entry point
jsonl_log         (JsonlLogPlugin)      — entry point
shell_tools       (ShellToolPlugin)     — entry point
file_tools        (FileToolsPlugin)     — entry point
web_tools         (WebToolsPlugin)      — entry point
cli               (CLIPlugin)           — entry point
irc               (IRCPlugin)           — entry point
signal            (SignalPlugin)        — entry point
acp               (AcpPlugin)           — entry point (inert unless `_acp_mode`)
task              (TaskPlugin)          — entry point
subagent          (SubagentPlugin)      — entry point
mcp               (McpClientPlugin)     — entry point
llm               (LLMPlugin)           — entry point
compaction        (CompactionPlugin)    — entry point
thinking          (ThinkingPlugin)      — entry point
runtime_settings  (RuntimeSettingsPlugin) — entry point
tools             (ToolCollectionPlugin) — entry point
memory            (MemoryPlugin)        — entry point (cognition extra)
memory_tools      (MemoryToolsPlugin)   — entry point (cognition extra)
funnel            (FunnelPlugin)        — entry point (cognition extra)
held              (HeldContext)         — entry point
goals             (GoalsPlugin)         — entry point (cognition extra)
agent             (Agent)               — entry point
config_watcher    (ConfigWatcherPlugin) — entry point
```

`ChannelRegistry` is constructed and registered explicitly before entry points load. Its `agent_defaults` attribute and channel config are populated from config before the `on_init` broadcast runs.

**Tool collection:** `ToolCollectionPlugin.on_start` uses `@hookimpl(trylast=True)` so it fires after all other `on_start` hooks, then calls `on_register_tools` to collect tools from every registered plugin. The non-deterministic loading order does not affect tool collection because `trylast=True` ensures `ToolCollectionPlugin.on_start` always runs last in the broadcast.

**Startup order:** `Runtime.start()` broadcasts `on_init`, then `on_start`. `ToolCollectionPlugin.on_start` runs last (trylast) to collect tools. `Runtime.start()` then calls `agent.on_start(config=config)` explicitly after the broadcast completes. `Agent.on_start` does not have `@hookimpl` — it is called only by `Runtime.start()`. A transport may deliver inbound messages from its own `on_start`: `Agent.on_message` holds them until the Agent has started (the awaiting `on_message` call simply takes longer to return) rather than dropping them. If the Agent stops before starting, the held call returns without admission and a WARNING names the channel and trace id. A notification queued before the Agent has started waits in its channel's queue and is handled after start. Adding `@hookimpl` to `Agent.on_start` would cause double initialization.

**Shutdown order:** `Runtime.stop()` calls `agent.on_stop()` first (drains queues), then `pm.ahook.on_stop()` to tear down all other plugins, then closes the kernel clock, which cancels any timers left running.

**Failed startup:** if `Runtime.start()` raises an exception (a plugin's `on_init` or `on_start`, say; a config error exits with one `Config error:` line and no traceback, but goes through the same cleanup once plugins have loaded), `Runtime.run` runs the `on_stop` broadcast and closes the clock, under the same bound as a normal shutdown (`daemon.shutdown_timeout`, 3 s by default), then re-raises so the process exits non-zero. `agent.on_stop()` is skipped. A plugin's `on_stop` must therefore cope with resources its `on_start` never opened.

`ChannelRegistry` (`"registry"`), the `Clock` (`"clock"`) and the `NotificationSpill` (`"spill"`) are registered by `Runtime.start()` before the entry points load, so any plugin can depend on them. See [Acting on time and quiet](#acting-on-time-and-quiet).

## Replacing a bundled plugin

A distribution can take over one of the kernel's own plugin slots (`llm`, `agent`, `persistence`, `tools`, a transport) without forking the kernel.

1. **Subclass the bundled class.** The target must be a subclass of the class behind the slot's entry point (`LLMPlugin` for `llm`). Startup stops with a `Config error` naming both classes otherwise. A subclass inherits the hookimpls, so override only what you change.
2. **The whole surface is the contract.** Other plugins reach the slot through `get_dependency(pm, "llm", LLMPlugin)` and through its hooks, so a replacement has to keep every method, attribute and hook behaviour they use. This matters most for `agent`, `persistence` and `tools`, which nearly everything else touches. Nothing checks this for you beyond the subclass test.
3. **Ship it as an entry point** in your own distribution's `[project.entry-points.corvidae]`, under a name of your own: `my_llm = "my_package:MyLLM"`. Import paths in config are refused on purpose; only installed entry points can be named.
4. **Configure it:**

   ```yaml
   plugins:
     replace:
       llm: my_llm
   ```

   The plugin registers under the slot name `llm`; the bundled `llm` is never instantiated and `my_llm` is not also registered under its own name. Other plugins must refer to it as `llm`. A plugin whose `depends_on` names `my_llm` fails dependency validation.
5. **Restart to apply.** It is read once at startup; a reload that changes it logs the restart-only warning.

If the target fails to import or instantiate, the loader logs an `ERROR` naming the slot and target, and the bundled plugin fills the slot, so the daemon still boots. Handling state is then your job: anything the replacement wrote (rows in its own tables, a changed file format) that the bundled plugin cannot read stays unread after a fallback. The restart plugin's pre-flight refuses a restart that would fall back.

## Plugin disable

Disable entry-point plugins via the `plugins.disabled` config key:

```yaml
plugins:
  disabled:
    - compaction          # disable the built-in compaction plugin
```

Names must match the entry-point name from `[project.entry-points.corvidae]` in `pyproject.toml`. The loader leaves each named entry point out of its plan before loading anything, so a disabled plugin is never imported or instantiated.

Only entry-point plugins can be disabled this way. Manually registered plugins (e.g., `ChannelRegistry`) cannot be blocked via config.

This is a startup-time mechanism. It does not interact with hot-reload.

Right after entry points load, `Runtime.start()` logs a `"plugins loaded"`
line with `loaded` (the sorted names that actually registered, not the
disabled ones),
`blocked` (the `plugins.disabled` list from config, verbatim), `replaced` (slot to target) and `fallbacks` (slot to the failed target). Compare the
two to confirm a disable took effect. A name that matches no installed
plugin (a typo, a retired name, a plugin from an extra that isn't
installed) blocks nothing, and `Runtime.start()` logs one `WARNING` for it
naming `plugins.disabled`, the value, and the installed entry-point names.

## Hook exception safety

One rule covers the observe class: observe hooks (`on_`, `before_`, `after_`) fail soft in the kernel's dispatch, so `await pm.ahook.<hook>(...)` never raises because an implementation's `Exception` failed. Each `Exception` failure is logged at WARNING with the hook and plugin names and the traceback, every other implementation still runs, and their values come back in hook order; a non-`Exception` such as `CancelledError` is re-raised once the siblings finish. A caller may combine the returned values. `on_init` and `on_start` fail hard: a raise propagates. `should_`, `resolve_` and `transform_` hooks and the bare imperative keep apluggy's dispatch and the per-hook policies below. Plugins do not need to catch their own exceptions to protect the queue consumer, and neither does a kernel call site: no `try/except` is left whose only job is to log an observe call's failure (#1097), so the log line you see names the plugin that raised, once. What an observe call can still raise is the caller's own bug — a missing hookspec, a refused wrapper, a missing argument — and a non-`Exception` such as `CancelledError` from an implementation, which is re-raised once the others finish.

A call site whose `except` must act on a failure (deliver an error tool result, rewind a cursor, tell the model a send failed) calls `pm.ahook_raise.<hook>(...)` instead. It logs each failure the same way, waits for every implementation to finish, then raises the first failure in hook order; a `CancelledError` or other non-`Exception` failure takes precedence. A missing argument still raises `HookCallError` on either accessor; it is a caller bug and surfaces before any implementation runs.

For `firstresult=True` hooks (`resolve_agent_compaction`, `resolve_conversation`, `resolve_agent_turn_error`), pluggy propagates the first handler's exception immediately — the chain stops and no further handlers run. The call sites in `Agent` handle these as follows:

- `resolve_agent_compaction` — wrapped in try/except; failure is logged at WARNING and the turn continues without compaction. Whatever an implementation returns or raises, the kernel then enforces `max_context_tokens` itself, dropping the oldest rows from the in-memory window if it is still over budget.
- `resolve_conversation` — not wrapped; an exception propagates to `_process_queue_item`, which will fail the queue item.
- `resolve_agent_turn_error` — wrapped in its own try/except inside `_run_turn`'s error handler; failure is logged at WARNING and the default error message is sent instead.

For `should_process_message` (broadcast, resolved with `resolve_reject_wins`), exceptions propagate to the call site.

For `should_start_work`, `offer_work` catches each implementation's exception, logs it with the plugin name and treats it as no opinion; the other implementations still vote (see [Refusing internal work](#refusing-internal-work)).

For `transform_agent_display_text`, `transform_system_prompt` and `transform_tool_result` (wrapper chain hooks), pluggy propagates exceptions from wrapper implementations to the call site. `transform_agent_display_text` is wrapped in try/except in `_resolve_display_text`, and `transform_system_prompt` in `channel_system_prompt`.

For `should_send_response`, the Agent catches any exception, logs it at WARNING and sends the emission anyway (fail open). At the `final` firing each implementation runs on its own under the check allowance, so a raising one counts as no opinion and the others' verdicts stand; the rest of this paragraph is about the other three firings. With `outbound_cap`'s `wrapper=True` implementation loaded, apluggy gathers the gates concurrently ([#904](https://github.com/schuyler/corvidae/issues/904), landed in apluggy), each runs to completion, and a raising gate no longer stops the others; the first exception is thrown into the wrappers. Without a wrapper, apluggy's plain broadcast still lets the first exception discard the siblings' verdicts for that emission, so a gate that can fail should still catch and log its own errors and return None.

## Output gating

`should_send_response(channel, text, emission, trace_id, annotations)` is the outbound mirror of `should_process_message`: return `False` to withhold, `None` for no opinion. `emission` is `final` (the reply), `progress` (the text of a dispatching tool-call turn, only under `tool_turn_text: progress`; under the default `reasoning` that text is a `thinking` emission), `thinking` (reasoning) or `error` (the LLM-error fallback); treat anything else as no opinion. `text` is exactly what would be sent. Where each fires and what a veto does to the stored row and the window is in [design.md](design.md#the-output-gate); in short, a vetoed final is kept in the window as `MessageType.UNSENT` and never sent, and any other veto suppresses only that send.

**The final firing has a time limit (#1162).** Your `final` check runs alongside every other one, and the reply waits for verdicts no longer than the channel's check allowance ([configuration.md](configuration.md#check-allowance): 90 s on Signal, Discord, IRC and Zulip, 10 s on Web, ACP and CLI, else `agent.check_allowance_min`, 5 s by default). A check that takes longer is not cancelled, but its verdict no longer holds anything back: the reply has gone out. Return `corvidae.hooks.Refusal(reason)` instead of `False` when you can say why. A refusal that arrives late is announced by the loop ([Hearing a late refusal](#hearing-a-late-refusal)), and `held` keeps it: it reaches the agent at the channel's next turn as a CONTEXT row, framed as data like all held text, around a `[late check: <plugin>]` text carrying your reason, so the agent can correct itself; a late bare `False` arrives as `no reason given`. Your check does nothing to make that happen. A refusal that must hold on every channel has to decide within the minimum. Keep per-channel state safe against a check that is still running when the next turn starts. A refusal that arrives in time ends the wait for the other checks at once. A plugin that adds its own veto hook can run it the same way with `corvidae.checks.gather`.

Origin is not a kernel parameter: read `annotations["origin"]` if your policy depends on it, and record the traces you see in `on_message_admitted` if you need to recognise user exchanges.

```python
class QuietHoursPlugin(CorvidaePlugin):
    @hookimpl
    async def should_send_response(self, channel, text, emission, trace_id, annotations):
        # Hold back self-initiated finals overnight; never a reply to a person.
        if emission == "final" and annotations.get("origin") == "heartbeat" and self.is_night():
            return False
        return None
```

If you write a transport with history replay, skip `message_type == "unsent"` rows, and use `corvidae.context.unsent_marker_emission(content)` to hold back progress or thinking that a marker says was suppressed. Cognition's `GatePlugin` is the reference implementation ([cognition.md](cognition.md#gateplugin)).

## Refusing a tool call

`should_execute_tool(channel, tool_name, arguments, trace_id)` (#148) is offered every tool call before it runs: the foreground turn's, a subagent's and `fork_self`'s. `arguments` has already validated against the tool's schema, so a call with bad arguments never reaches you. `channel` is the calling channel; a subagent's calls carry the channel that started it. Return `corvidae.hooks.Refusal(reason)` to refuse, None for no opinion. A bare `False` refuses too, but the model is told no reason was given.

Any refusal wins. The call does not run, and the model gets `Error: tool '<name>' was refused before it ran: <your reason>. It did not run. Don't retry it unchanged; use another approach, or ask the user.` as its result, so the turn goes on. Write `reason` for the model: say what you found and what would be allowed instead.

- **Fail open.** If your implementation raises, the kernel logs it at WARNING and the call runs. If your check must refuse when it fails, catch your own failure and return a `Refusal`.
- **Time limit.** Every check runs at once, and the call waits no longer than the channel's check allowance ([configuration.md](configuration.md#check-allowance)). After that the call runs unchecked, and the miss is a `check.missed` metric tagged with `hook: should_execute_tool` and `phase: before_effect`. A refusal that arrives late refuses nothing. The loop announces it ([Hearing a late refusal](#hearing-a-late-refusal)), and `held` keeps it: it reaches the agent at the channel's next turn as a framed `[late check: <plugin>]` row saying the call ran unchecked, so the agent can undo or follow up; a late bare `False` arrives as `no reason given`. A refusal that must hold on every channel has to decide within `agent.check_allowance_min`. An in-time refusal ends the wait at once: the call is refused without waiting for slower sibling checks, and their later answers are discarded.
- **Calling channel only.** Refuse because of who or what is on the calling channel, never because of a channel the call targets: a policy keyed on the target channel is a channel wall, which PRD principle 14 rules out.
- **Untrusted input.** `arguments` are model-written and can carry injected text. A check that hands them to a model should frame them as data.

```python
class NoShellForGuestsPlugin(CorvidaePlugin):
    @hookimpl
    async def should_execute_tool(self, channel, tool_name, arguments, trace_id):
        if tool_name == "shell" and self.guest_present(channel):
            return Refusal("a guest is on this channel; ask the operator to run it")
        return None
```

## Hearing a late refusal

The loop plugin (`agent`) declares two hooks of its own. The first, `on_agent_check_refused_late(channel, check, subject, plugin, refusal)`, is an observe hook it fires when a `should_send_response` `final` check or a `should_execute_tool` check refuses after the channel's allowance ran out. By then the reply has gone out, or the call has run. `check` is the refusing hook's name; `subject` is the keyword arguments the loop called it with (`text`, `emission`, `trace_id` and `annotations` for a reply; `tool_name`, `arguments` and `trace_id` for a call; `channel` in both); `plugin` is the refusing plugin's registered name; `refusal` is what it returned, a `Refusal` or a bare `False`. `channel` is the channel the check ran for, the calling channel for a subagent's or `fork_self`'s call. It fires once per late refusal. It does not fire for a late answer that refuses nothing, for an implementation that raises late, or for a refusal that arrives after another check's in-time refusal ended the wait.

`held` implements it, which is how a late refusal reaches the agent's window; with `held` disabled the refusal is announced to nobody. To hear one yourself, write an `on_agent_check_refused_late` hookimpl and list `agent` in `optional_depends_on` ([Declaring hooks in a plugin](#declaring-hooks-in-a-plugin)). `subject` carries the reply's text or the call's arguments, which are model-written, and the reason, which is plugin-written; treat them as an implementer of either check does.

## Answering the loop's offer of a result

The loop plugin's second hook, `on_agent_notify_received(channel, text, tool_call_id, tool_name, arguments)`, is an observe hook the loop fires for every tool result and every notification before it queues the item, so that a plugin can shorten the text and say that it did, and name where a spill file the result read back came from. `spill` implements it: a tool result over `tools.max_result_chars` is cut there, and a notification a plugin cut through `spill.notify` carries its cut through it. The loop holds no cap and does not call `spill`.

`tool_call_id` is the call a tool result answers and `None` for a notification. `tool_name` and `arguments` describe that call and are `None` for a notification. For a result, `tool_name` is the name recorded when the call was dispatched, else the name on the call's row in the window, and `None` when the loop finds neither; `arguments` comes from that row, so it is `None` when the row is gone (compacted away) and when the call's arguments are not a JSON object. Answer `None` to leave the item alone, or return a `corvidae.agent.NotifyAnswer`: the `text` to store, and when it is shortened, the numbers of the cut (`cut_shown`, `cut_total`), the file holding the full text (`spill_path`, `spill_chars`, or `spill_failed=True` when the write failed), the page size to suggest for reading it back (`page_chars`) and, for a result that read a spill file back, where that file came from (`spill_source`). The loop copies these onto the row and derives none of them. The header's wording and the fence are the kernel's: they are built from the stored values at render time, and no answer can change them.

Treat `text` and `arguments` as outside text: a result can carry whatever a web page, a file or a sender wrote, and `arguments` are model-written. Every implementation is handed the text of every result and notification, and what it answers replaces what the model sees. The `spill_path` and `spill_source` you return are cleaned at render, not trusted.

Do not rely on your answer reaching the row: an implementation that raises gives none, no answer counts when the firing runs past 30 seconds, another implementation's answer can be the one used, and an answer the row cannot store is ignored. [design.md](design.md#the-offer-on_agent_notify_received) states each case. Being handed an item is no promise that it gets a row: the loop offers an item before it checks whether the item is still wanted, so one it then drops was still offered, and a result that reaches the loop by two routes is offered by each. An implementation with a side effect, such as writing a file or counting, can run more than once for one call.

To implement it, list `agent` in `optional_depends_on` ([Declaring hooks in a plugin](#declaring-hooks-in-a-plugin)). For the mechanism see [design.md](design.md#the-offer-on_agent_notify_received).

## Async considerations

All broadcast hooks are `async`, so every implementation of one must be `async def` too: startup refuses a plain `def` on an async hookspec, naming the hook, the plugin and the fix (#1096). On a hook that is not fail-soft (a gate, a resolve hook or a fail-hard lifecycle hook such as `on_init` or `on_start`), a plain implementation returns a value `asyncio.gather` rejects, which fails the whole call and loses every sibling's result; fail-soft dispatch would tolerate it, but the refusal applies to every async hook so the rule is the same everywhere. Corvidae uses apluggy's `pm.ahook.*` for async dispatch; for observe hooks the kernel replaces that accessor with a fail-soft one (see [Hook exception safety](#hook-exception-safety)).

For hooks with `firstresult=True` (`resolve_agent_compaction`, `resolve_conversation`, `resolve_agent_turn_error`), `pm.ahook.<hook>(...)` returns a single value (or None) directly:

```python
result = await pm.ahook.resolve_conversation(channel=channel)
```

For `transform_agent_display_text` and `transform_tool_result`, use `@hookimpl(wrapper=True)` to participate in the wrapper chain. The seed plugin returns the input value unchanged as the innermost result; each wrapper receives that result, optionally transforms it, and returns the modified value. Declare the spec arguments you read by name — pluggy delivers an argument only to a positional-or-keyword parameter of that name (corvidae's kernel call sites pass argument names, measured). A `**kwargs` parameter receives an empty mapping even beside named params (measured: the named param delivers, `**kwargs` stays empty); keyword-only parameters are never delivered — a required one raises (measured: on wrapper and firstresult hooks the TypeError reaches the caller; on fail-soft observe (broadcast) hooks the exception is logged against the plugin and the impl is skipped, so the result list carries on without it — an only impl leaves it empty) and a defaulted one silently takes the default value.

```python
from corvidae.hooks import hookimpl

# transform_agent_display_text's spec args; transform_tool_result
# takes tool_name, result, channel instead.

@hookimpl(wrapper=True)
def transform_agent_display_text(self, channel, text, result_message):
    result = yield
    if result is not None:
        return my_transform(result)
    return result
```

This snippet is for `transform_agent_display_text`, whose spec carries no `result` argument, so `result = yield` rebinds only a local. A `transform_tool_result` wrapper's spec args are `tool_name`, `result`, `channel`: copying this snippet's `text`/`result_message` names fails registration with a PluginValidationError (measured), and the hooks.py example for that hook renames the yielded local to `transformed` so it does not rebind the `result` argument.

For the `should_process_message` broadcast hook, call `pm.ahook.<hook>(...)` and pass the result list to `resolve_reject_wins`:

```python
from corvidae.hooks import resolve_reject_wins

results = await pm.ahook.should_process_message(channel=channel, ...)
result = resolve_reject_wins(results)
```

`@hookimpl(tryfirst=True)` and `@hookimpl(trylast=True)` markers are respected by apluggy's dispatch and affect execution order. For `firstresult=True` hooks, `tryfirst` handlers run before default-priority handlers, which run before `trylast` handlers. The chain stops at the first non-None return.

The async-only rule extends to **tool functions** as well as hooks: `Tool.from_function()` enforces it at registration time, and any blocking I/O inside a tool must be wrapped with `asyncio.to_thread()`. See [Avoid blocking the event loop](#avoid-blocking-the-event-loop).

## Stock tools

These tools are registered by built-in plugins. They are available to the LLM in every standard Corvidae deployment.

A tool returns its whole result: `execute_tool_call` does not cut it. A result longer than `tools.max_result_chars` (default 100,000 characters) is cut when the loop offers it to `on_agent_notify_received` (`spill` answers with the cut), and its full text is spilled to a file through the kernel spill service. The model sees the head behind a kernel-built cut line naming the file, where the channel has a tool that declares `reads_spill_files`. A tool that can read spill files sets `reads_spill_files = True` on its function. Override the cap via config:

```yaml
tools:
  max_result_chars: 100000  # read by ToolCollectionPlugin during on_start
```

The legacy key `agent.max_tool_result_chars` is still accepted but deprecated; a warning is logged at startup when it is present.

### Built-in tool plugins

Three plugins register the built-in tools, each from its own entry point:

| Plugin | Entry point | Tools |
|--------|-------------|-------|
| `ShellToolPlugin` | `shell_tools` | `shell`, `task_pipeline` (one capability: PRD §3.5.3) |
| `FileToolsPlugin` | `file_tools` | `read_file`, `write_file` |
| `WebToolsPlugin` | `web_tools` | `web_fetch`, `web_search` |

Each can be disabled by name in `plugins.disabled` and the others keep
working. They replaced `CoreToolsPlugin` (`core_tools`), with no alias.

| Tool | Parameters | What it does |
|------|------------|--------------|
| `shell` | `command: str` | Runs a shell command and returns combined stdout/stderr. Times out after `tools.shell_timeout` seconds (default 30). Returns `"(no output)"` if the command produces none. Non-zero exit codes are appended to the output. |
| `read_file` | `path: str`, `offset: int \| None`, `length: int \| None`, `start_line: int \| None`, `end_line: int \| None` | Reads a file and returns its text content. With `offset` or `length` (counted in characters) it returns that range behind a header naming the range, the file's total length and the next offset, e.g. `[characters 0-99932 of 300000 in /path/f.json; next offset 99932]`. With `start_line` or `end_line` (1-based, inclusive) it returns those lines behind a header naming them, the file's line count and the next start line, e.g. `[lines 10-40 of 900 in /path/f.log; next start_line 41]`; one call takes one kind of range, never both. Either range is clamped to a page sized to the calling channel's budget (`tools.read_file_window_fraction`, never above `tools.max_result_chars`) and counted against it, so a page of dense text is smaller than the same page of prose; a line range backs up to the last whole line, and only a first line longer than a page is cut, with the header giving the character offset to continue from and the start line where line paging resumes. An unranged read of a file longer than a page returns the first page with its header. Returns an error string for missing files, directories, unreadable files, an offset at or past the end, a `start_line` past the last line, a negative offset, non-positive length or line number, an `end_line` before `start_line`, or an unranged read of a file larger than `tools.max_file_read_bytes` bytes (default 1 MB). |
| `write_file` | `path: str`, `content: str` | Writes `content` to `path`, creating parent directories as needed. Returns a confirmation with the byte count, or an error string on failure. |
| `web_fetch` | `url: str` | Fetches a URL via HTTP GET and returns the response body as text. Times out after `tools.web_fetch_timeout` seconds (default 15). Truncates responses at `tools.web_max_response_bytes` characters (default 50,000, independent of `MAX_TOOL_RESULT_CHARS`). A network failure names the URL and the failure class. |
| `web_search` | `query: str`, `max_results: int` (optional) | Searches the web via DuckDuckGo and returns formatted results with titles, URLs, and snippets. Defaults to 8 results per page. |
| `task_pipeline` | `definition: str` | Executes a task graph defined in YAML or JSON. The definition must contain a `tasks` key with a list of objects, each having `name`, `command`, and optionally `depends_on`. Tasks run in topological order; failed tasks block their dependents. Returns a status summary; a task failure names the task and the command. The whole pipeline is cut at `tools.call_timeout` (600 s by default); set `tools.timeouts.task_pipeline` for longer runs. |

**`tools` config** (the three tool plugins each read only their own keys; `call_timeout` and `timeouts` are read by `ToolCollectionPlugin`):

```yaml
tools:
  call_timeout: 600                  # seconds bound on every tool call (0 or null disables)
  timeouts: {task_pipeline: 3600}    # per-tool override of call_timeout
  shell_timeout: 30                  # seconds before shell command is killed
  web_fetch_timeout: 15              # seconds before web request is aborted
  web_max_response_bytes: 50000      # response body truncation limit
  web_search_max_results: 8          # max results returned per search query
  max_file_read_bytes: 1048576   # file size limit for unranged reads (1 MB)
```

### SubagentPlugin tools

Registered by `SubagentPlugin` (entry point name: `subagent`).

| Tool | Parameters | What it does |
|------|------------|--------------|
| `subagent` | `instructions: str`, `description: str`, `_ctx: ToolContext` | Enqueues a background task that runs a full agent loop with `instructions` as its prompt. Returns immediately with the enqueued task ID. The final report is delivered as a notification on the calling channel when the task completes. |

`subagent` requires `ToolContext` (injected automatically — not an LLM parameter). It excludes itself from the subagent's tool registry; nesting through other tools is bounded by `tools.max_agent_depth`. The subagent calls the model as the `subagent` stage, a `chat` stage, so it uses `llm.stages.subagent`, else the default chat profile (`llm.profiles.main` by default).

### RuntimeSettingsPlugin tools

Registered by `RuntimeSettingsPlugin` (entry point name: `runtime_settings`).

| Tool | Parameters | What it does |
|------|------------|--------------|
| `set_settings` | `settings: dict` | Updates per-channel runtime settings. Accepts LLM inference parameters, framework parameters and dotted plugin tunables; any other key rejects the call. Pass `null` for a key to revert it to the static config value. Returns the current overrides after the update. |

### SchedulerPlugin tools

Registered by `SchedulerPlugin` (entry point name: `scheduler`). All five act on `_ctx.channel` only and take no channel or origin argument, so a speaker on one channel cannot schedule a message to another, and every row a tool creates carries origin `reminder` ([threat-model.md](threat-model.md), #814).

| Tool | Parameters | What it does |
|------|------------|--------------|
| `remind_me` | `when: str`, `text: str` | Creates a one-shot reminder on the calling channel. `when` is a relative duration (`20m`, `2h`, `3d`, `1h30m`), an ISO 8601 time (no offset means `scheduler.timezone`), or `HH:MM` for the next occurrence; a bare number is refused as ambiguous. The tool does the date arithmetic and returns the resolved absolute time, e.g. `Reminder #12 set for Fri 2026-10-23 14:22 PDT (in 20m).` Refuses past times, empty text, text over 2000 characters, and more than `scheduler.max_reminders_per_channel` pending reminders and jobs on the channel. |
| `list_reminders` | — | Pending rows on the calling channel, earliest first, with ids and due times. Operator jobs targeting the channel are listed as read-only. |
| `cancel_reminder` | `id: int` | Cancels a tool-created reminder or recurring job on the calling channel. Refuses operator jobs; another channel's row reads as not found. |
| `add_job` | `cron: str`, `prompt: str` | Creates a recurring job on the calling channel: a 5-field cron expression in `scheduler.timezone` and the prompt to act on at each firing. Refuses a cron that does not parse or never matches, an empty prompt or one over 2000 characters, and a channel at `scheduler.max_reminders_per_channel` (reminders and jobs count together). Returns the job's id and next fire time. |
| `update_job` | `id: int`, `cron: str = ""`, `prompt: str = ""` | Changes the cron and/or prompt of a recurring job the agent set on the calling channel. Refuses operator jobs and one-shot reminders; another channel's row reads as not found. |

## Bundled plugins

The kernel's plugins follow. The cognition plugins (`MemoryPlugin`,
`MemoryToolsPlugin`, `FunnelPlugin` (the admission policy for held text), `AppraisalPlugin`, `CritiquePlugin`,
`OutcomeLogPlugin`, `GatePlugin`, `HeartbeatPlugin`) ship in the `cognition` extra and are described in
[cognition.md](cognition.md), which has reference sections for the memory,
funnel and outcome-log plugins.

These plugins ship with Corvidae and are registered via entry points as part of the default daemon. They can be omitted if the application does not need their functionality; each degrades gracefully when absent.

### McpClientPlugin (`corvidae/mcp_client.py`)

Connects to external [MCP](https://modelcontextprotocol.io/) servers and
exposes their tools to the agent loop. Entry point name: `"mcp"`.

Implements three hooks:

- `on_start` — connects to all servers listed under `mcp.servers`
  in `agent.yaml`, fetches their tool lists, and builds cached `Tool` instances.
  Runs in the broadcast; completes before `ToolCollectionPlugin.on_start`
  (trylast) calls `on_register_tools`.
- `on_register_tools` — appends the cached tools to `tool_registry`.
- `on_stop` — signals each server's owner task to close its session and
  transport (enter and exit happen in the same task), all servers at once.

**Config:**
```yaml
mcp:
  servers:
    filesystem:
      transport: stdio
      command: npx
      args: ["-y", "@modelcontextprotocol/server-filesystem", "/home/user/projects"]
      env:                     # optional: extra env vars for the subprocess
        NODE_ENV: production
      tool_prefix: "fs"        # optional: prefix for tool names; defaults to server name
      tools:                   # optional: narrow which tools reach the registry (#529)
        include: ["read_*", "list_*"]   # keep only these (fnmatch, server's own names)
        exclude: ["*_delete_*"]         # then drop these; a tool matching both is dropped
      timeout_seconds: 30      # optional: per-call timeout; default 30 (a value above tools.call_timeout is cut at call_timeout)
      connect_timeout_seconds: 30  # optional: startup handshake bound; default 30

    remote_api:
      transport: sse
      url: "http://localhost:8001/sse"
      timeout_seconds: 60

    wiki:
      transport: streamable_http
      url: "http://localhost:8090/mcp"
      headers:
        Authorization: "Bearer ${OTTERWIKI_MCP_TOKEN}"
```

A server's `tools` block narrows what reaches the registry, which is worth
doing because every tool schema is prefill on every call: `include` keeps only
the matching tools and `exclude` drops from that set, both as `fnmatch` globs on
the server's own tool name (not the `tool_prefix` name the agent sees). A
filtered-out tool cannot be called at all. One INFO line per connection reports
how many tools were kept; a pattern that matched nothing warns, naming the
server and the pattern, since otherwise a typo just makes a tool vanish.

`streamable_http` is MCP's current HTTP transport; `sse` is the older one.
Both take an optional `headers` map, sent on every request. `${VAR}` in a
header value is replaced from the daemon's environment at connect time, so
a token never has to sit in `agent.yaml`. A variable that is unset, empty, or holds a newline or NUL
skips that server with one WARNING naming the server, header and variable,
and the server is not queued for the retry below (the environment
can't change without a restart). The same holds for every config error:
unknown `transport`, missing `command`/`url`, non-positive
`connect_timeout_seconds`. Header values never reach the log. The
plugin builds the HTTP client itself (`create_mcp_http_client`) and closes
it with the server.

Tool names are prefixed to avoid collisions: a server named `filesystem`
produces tools like `filesystem__read_file`. Set `tool_prefix: ""` to
disable prefixing. If two servers produce the same tool name, the first
wins and the duplicate is skipped with a WARNING. A server that does not
complete its handshake within `connect_timeout_seconds` is skipped with a
WARNING and its subprocess terminated; startup continues without it. A
server that fails to connect at startup is kept and retried by a background
loop on the kernel clock (the plugin declares `depends_on = {"clock"}`): 10 s,
doubling to 300 s, reset on success, stopped in `on_stop`. An MCP tool call
also triggers a retry unless one is already running. A successful retry adds
its tools to the cached list and the shared registry; a failed retry logs a
WARNING naming the server, its endpoint, the exception type and the next delay, and leaves
the current tool call untouched. A server that connects at startup also
rebuilds the registry at the end of the plugin's `on_start`, because the
tools plugin may have collected before the connect finished (#405). A
reconnect rebuilds the registry too,
and the running Agent picks the tools up on its next turn (#109); a plugin
that calls `ToolCollectionPlugin.rebuild_registry` at runtime reaches the
Agent the same way.

**Without this plugin:** MCP servers cannot be used. No tools are affected
if the `mcp:` config key is absent — the plugin no-ops.

### ThinkingPlugin (`corvidae/thinking.py`)

Strips `<think>...</think>` blocks from a final's display text. Entry
point name: `"thinking"`.

Implements one hook:

- `transform_agent_display_text` (`@hookimpl(wrapper=True)`) — receives the
  chain result and calls `strip_thinking` on it unconditionally. Returns
  the stripped string. Operates as a sync wrapper; does not take
  `channel`, `text`, or `result_message` parameters directly.

**Without this plugin:** `<think>` blocks pass through to the channel
verbatim.

### CompactionPlugin (`corvidae/compaction.py`)

Compacts conversation history when it approaches the channel's
`max_context_tokens` limit. Entry point name: `"compaction"`.

Implements one hook:

- `resolve_agent_compaction` (`trylast=True`) — fires before each LLM call. Checks whether the token estimate exceeds `compaction_threshold * max_tokens`. If so, and if the conversation has more than `min_messages_to_compact` messages, summarizes older messages to fit within `compaction_retention * max_tokens`, moving the cut off any tool cycle that straddles it where that still leaves a useful compaction (design.md, CompactionPlugin step 3). With `agent.forks` on for `compaction`, the summary comes from a fork of the dropped prefix (`agent.compaction_fork_prompt`); otherwise, or if the fork fails, from the same render sent on the compaction stage's profile (`llm.stages.compaction`, else the default chat profile) with no tools (the view call); if that fails too, the over-budget fallback applies. Fires `before_compaction` before truncating and `on_compaction` after. Returns True to stop the `firstresult` chain. Runs after any third-party handlers at default priority.

Token counting uses tiktoken (cl100k_base encoding) via `count_tokens()` in `corvidae/context.py`. When tiktoken is unavailable, a character-based fallback is used (3.5 chars per token). `agent.chars_per_token` is deprecated and only takes effect in the fallback path.

**Config:**
```yaml
agent:
  compaction_threshold: 0.8      # compact when token estimate exceeds this fraction of max_context_tokens
  compaction_retention: 0.5      # retain this fraction of max_context_tokens after compaction
  min_messages_to_compact: 5     # skip compaction if conversation has this many messages or fewer
  # chars_per_token: 3.5         # deprecated; only used when tiktoken is unavailable
```

**Without this plugin:** conversations grow without bound. The LLM will
receive an error from the API when the context limit is exceeded.

### ForkPlugin (`corvidae/fork_plugin.py`)

Runs forks of a channel's window and builds the inputs of a view call (see
[Forking the window](#forking-the-window)). Entry point name: `"fork"`;
`depends_on = {"agent", "llm", "tools", "registry"}`. Compaction, memory,
appraisal and critique depend on it, and a plugin that forks does the same. It
parses `agent.forks` in `on_init` and again on `on_config_watcher_reloaded`, and holds
its four dependencies from `on_start`. Hookimpls: `on_init`, `on_start`,
`on_config_watcher_reloaded`; it owns no hookspec. Public methods: `fork`,
`fork_enabled` and `view_inputs`.

Config: `agent.forks` ([configuration.md](configuration.md#agentforks--background-processes-as-forks)).

**Without this plugin:** `plugins.disabled: [fork]` stops startup while
compaction, memory, appraisal or critique is loaded, naming the dependent and
`fork`. To run without forks, set `agent.forks.enabled: false`.

### PersistencePlugin (`corvidae/persistence.py`)

Opens the SQLite database, runs schema migrations, and sets the journal mode.
Entry point name: `"persistence"`. Implements `on_start`,
`on_stop`, `resolve_conversation`, and `on_compaction`. The loop writes each
message through its `log_message` method, and it fires `on_message_logged`
after each row it writes.

**Config:**
```yaml
daemon:
  session_db: sessions.db       # path to SQLite database file (default "sessions.db"; ':memory:' is refused)
  sqlite_journal_mode: wal      # SQLite journal mode (default "wal");
                                # allowed values: delete, truncate, persist, memory, wal, off
```

It also owns the write route every plugin writes `sessions.db` through
([Writing to sessions.db](#writing-to-sessionsdb)): a read-write writer
connection and a read-only `db`.

**Without this plugin:** no history loads and nothing is logged, the JSONL log
included. Plugins that declare `persistence` in `depends_on` have to be
disabled with it.

### JsonlLogPlugin (`corvidae/jsonl_log.py`)

Writes an append-only JSONL log of conversation events alongside the SQLite
store. Each message the conversation log writes, compaction summaries
included, produces one JSON line in a per-channel file. Entry point name:
`"jsonl_log"`.

Implements two hooks:

- `on_start` — reads `daemon.jsonl_log_dir` and creates the directory.
  If the key is absent the plugin is a no-op for the rest of its lifetime.
- `on_message_logged` — writes a record with fields `ts`, `channel`,
  `type` (message type string, `summary` for a compaction summary), and
  `message` (the stored message dict).

File names are derived from the channel ID with `/` and `:` replaced by `_`.
Files are opened in append mode and kept open until `on_stop`. Each is capped
by `logging.jsonl.max_bytes` and `backup_count` (default 10 MiB x 5, as for
`logging.file`): a write that would pass the cap first rotates the file to
`<name>.1` and shifts older ones up (`corvidae/jsonl_rotate.py`).

**Config:**
```yaml
daemon:
  jsonl_log_dir: logs/   # path relative to the config file; omit to disable
```

**Without this plugin:** no JSONL log is written. Conversation history is
still persisted in SQLite by `PersistencePlugin`.

### MetricsPlugin, UsageLogPlugin, MetricsJsonlPlugin (`corvidae/metrics.py`)

The observability sinks. All three are fail-soft: a metering failure is
logged with a traceback and never breaks an LLM call.

- **`MetricsPlugin`** (entry point `"metrics"`) — consumes `on_llm_response`
  and emits `on_metrics` events: `llm.tokens.prompt`, `llm.tokens.completion`,
  `llm.tokens.total` (each skipped if the usage dict lacks it),
  `llm.latency_ms` (always), `llm.errors` (value 1.0, on terminal
  failure), and `llm.lease_wait_ms` (only for a call that waited for or took a lease, or that shutdown failed). Tags: `{"profile", "model", "stage", "channel", "lease_key"}` —
  stage, channel and lease key come from the call's attribution snapshot
  (`unleased:<stage>` for a chat call made with no key, #986; an embedding
  call carries the enclosing scope's key, or `""` outside any scope).
- **`UsageLogPlugin`** (entry point `"usage_log"`, depends on
  `"persistence"`) — consumes `on_llm_response` and writes one row per LLM
  call into the `usage_log` SQLite table (in the persistence plugin's
  database): timestamp, request id, profile, model, stage, channel id,
  trace id (NULL for calls outside any trace), trigger,
  mode (`fork`/`standalone` for stages that can fork, else NULL), token
  counts, cached tokens, llama-server's `cache_n` and `prompt_n` (prompt
  tokens reused from cache vs prefilled), latency (the final attempt),
  and error; the call's `started_at`, `ended_at`, `total_ms` (including
  retries) and `attempts`; the request's `message_count` and
  `tool_count`; the channel's `max_context_tokens` (found through the
  optional `"registry"` plugin; NULL when unknown); and llama-server's
  `prompt_ms` and `predicted_ms` (prefill and decode time of the final
  attempt, NULL when the backend reports none). Subtracting those two
  from `latency_ms` approximates the time a call queued in the server.
  `lease_key` names the queue the call ran for (#363), `unleased:<stage>`
  for a chat call made with no key (#986); it is NULL for an embedding call
  outside any scope and for rows written before the column existed.
  `lease_wait_ms` is how long the call waited for a lease (#364): 0.0 when
  it did not wait, NULL when it took none and on older rows; a call that
  shutdown failed while it waited records the time it waited.
  The table is created lazily on first use (`CREATE TABLE IF NOT EXISTS`).
- **`MetricsJsonlPlugin`** (entry point `"metrics_jsonl"`) — consumes
  `on_metrics` and appends one JSON line per event
  (`{"ts", "name", "value", "tags"}`) to the file named by
  `daemon.metrics_jsonl`, rotated by the same `logging.jsonl.*` caps as the
  transcripts. A complete no-op when the key is unset.

**Config:**
```yaml
daemon:
  metrics_jsonl: metrics.jsonl   # path relative to the config file; omit to disable
```

**Without these plugins:** the `on_llm_request`/`on_llm_response` hooks
still fire from LLMPlugin's observer; nothing records them.

### LLMPlugin (`corvidae/llm_plugin.py`)

Owns the `LLMClient` instance lifecycle. Entry point name: `"llm"`. Other plugins retrieve clients via
`get_dependency(pm, "llm", LLMPlugin)`.

Implements these lifecycle hooks:

- `on_start` — broadcasts `register_llm_stages` to collect the model-calling
  stages, parses the `llm:` section (`parse_llm_config`: providers, profiles, `extends`,
  `llm.defaults`, `llm.stages`), checks the stage map against the registered
  stages, creates an `LLMClient` for each profile, starts their aiohttp
  sessions, logs one INFO line per provider (`llm provider <name>: <base_url>,
  heads <N|unbounded>, profiles ...`), and logs where each stage resolves
  (`llm stages resolved: ...`).
- `on_stop` — closes all aiohttp sessions.
- `on_config_watcher_reloaded` — applies `llm.latency_classes` and swaps no
  client. A reload that changes anything else under `llm:` logs a warning, and
  the change applies on restart, `llm.providers.main` included.

Each created client gets a hook observer injected that fires
`on_llm_request`/`on_llm_response` (with the client's profile and the current
attribution snapshot) around every chat call. `corvidae/llm.py` itself
stays free of plugin-system imports — the observer seam is a plain object
with async `request`/`response` methods, defined in `llm_plugin.py`.

`llm:` holds **providers** (an endpoint plus its credentials and capacity),
**profiles** (a model and request parameters on one provider, each built into
its own client), `defaults`, `stages` and `latency_classes` (bounds for
waiting calls). A plugin that calls a model owns one
or more **stages** and names them in `register_llm_stages`:

```python
@hookimpl
def register_llm_stages(self, stages: dict[str, str]) -> None:
    stages["summarize"] = "chat"       # or "embedding"
```

A stage resolves to the profile the operator maps it to under `llm.stages`,
else to its kind's default profile (`llm.defaults`; `chat` to `main` and
`embedding` to `embedding` when omitted). There are no fallback chains, and
a plugin never names a profile. Then:

```python
llm = get_dependency(self.pm, "llm", LLMPlugin)
client = llm.get_client("summarize")   # None if the stage resolves to no profile
main = llm.get_client()                # the default chat profile's client; a channel can name another for its turns
settings = llm.profile_config("summarize")  # the stage's resolved profile settings, read-only
provider = llm.resolve_provider("summarize")  # the provider name the stage sends to, or None
pconf = llm.provider_config(provider)         # that provider's block (base_url, heads, ...), read-only
```

`get_client(stage)` raises `ValueError` for a name no plugin registered, and
profile names count: `get_client("main")` raises, so use `get_client()`.
`profile_config` includes its provider's client settings (`base_url`,
`api_key`, `timeout`, retries) and a `provider` name; `heads` is read only
through `provider_config` (absent or `None` when unbounded; `{}` for an unknown
provider). It sizes the provider's lease table (see Leases).
Resolve the client when you call it, as the stages in this repo do, not in your
own `on_start`: hooks run concurrently, so `LLMPlugin` may not have started
yet. The `main_client` and `background_client` properties and
`embedding_dimensions` are gone.

**Config:**
```yaml
llm:
  providers:
    main:                      # the provider a profile uses unless it names another
      base_url: https://api.openai.com/v1
      api_key: sk-...          # optional; can also use environment variable
      max_retries: 3           # optional (default 3)
      retry_base_delay: 2.0    # optional (default 2.0)
      retry_max_delay: 60.0    # optional (default 60.0)
      timeout: 120             # optional: request timeout in seconds
      # heads: 2               # optional: warm context heads; omitted means unbounded
    embedding:
      base_url: http://localhost:8082/v1
  profiles:
    main:                      # required unless llm.defaults.chat names another profile
      model: gpt-4o
      extra_body: {}           # optional: extra fields merged into request body
    embedding:                 # optional — the embedding stage gets no client without it
      provider: embedding
      kind: embedding          # required for an embedding profile
      model: nomic-embed-text
      dimensions: 768          # required
  # stages: {compaction: main}   # optional: map a stage to a defined profile
```

See [`llm`](configuration.md#llm--llm-backend) for `kind`, `extends`,
`heads`, `defaults` (including `defaults.provider`) and `stages`.

**Without this plugin:** `Agent` and `CompactionPlugin` cannot create LLM
clients and will raise `RuntimeError` during startup.

### TaskPlugin (`corvidae/task.py`)

Owns the `TaskQueue` and delivers background task results via the `on_notify`
hook. Entry point name: `"task"`. It runs background work only: `subagent` and
`fork_self` runs, and appraisal's and critique's silent tasks. The agent loop
runs the model's tool calls itself, bounded by `daemon.max_concurrent_tool_calls`
(see [configuration.md](configuration.md)).

**Config:**
```yaml
daemon:
  max_task_workers: 4       # concurrent background tasks (default 4)
  completed_task_buffer: 100  # number of completed task records to retain in memory
```

**Without this plugin:** tool calls run as usual, and `_ctx.task_queue` is None.
`subagent`, `fork_self`, `appraisal` and `critique` need it: list them in
`plugins.disabled` with `task`, or startup stops naming the one that is still
loaded.

### RuntimeSettingsPlugin (`corvidae/tools/settings.py`)

Registers the `set_settings` tool, which lets the agent update per-channel
LLM inference parameters and framework settings at runtime. Entry point name: `"runtime_settings"`.

Implements one hook:

- `on_register_tools` — appends the `set_settings` tool to `tool_registry`.

The `set_settings` tool accepts a `settings` dict. Supported keys include
LLM inference parameters (`temperature`, `top_p`, `top_k`,
`frequency_penalty`, `presence_penalty`, `max_tokens`, `seed`), framework
parameters (`max_turns`, `max_context_tokens`, `tool_turn_text`),
and dotted plugin tunables (`critique.*`, `appraisal.*`; see
configuration.md). Pass `null` for a key to clear the override and revert to
the static config value. `system_prompt` is always blocked. Additional keys
can be blocked via `agent.immutable_settings` in `agent.yaml`. Any other
undotted key (`messages`, `model`, `tools`, …) rejects the whole call; only
the inference parameters reach the LLM request body. See
[threat-model.md](threat-model.md), finding 1.

**Config:**
```yaml
agent:
  immutable_settings: [temperature]   # keys the agent cannot change at runtime
```

**Without this plugin:** the `set_settings` tool is not available. Channel
settings can only be configured statically in `agent.yaml`.

### ToolCollectionPlugin (`corvidae/tool_collection.py`)

Collects tools from all registered plugins and owns the `ToolRegistry`.
Entry point name: `"tools"`.

Implements one hook:

- `on_start` (trylast=True) — calls the `on_register_tools` broadcast after
  all other `on_start` hooks have completed. Builds a `ToolRegistry` from the
  collected items, then drops any tool named in `tools.disabled` — the
  single chokepoint every registered tool passes through, so there are no
  per-plugin opt-outs. Reads `tools.max_result_chars` (or the deprecated
  `agent.max_tool_result_chars`): the length past which a tool result is cut
  and spilled.

`Agent` retrieves the registry via
`get_dependency(pm, "tools", ToolCollectionPlugin)`. The `trylast=True`
marker guarantees all tool providers have fully initialized before collection
runs.

Other plugins can access the registry:
```python
from corvidae.hooks import get_dependency
from corvidae.tool_collection import ToolCollectionPlugin

tools_plugin = get_dependency(self.pm, "tools", ToolCollectionPlugin)
registry = tools_plugin.get_registry()
tools_dict, schemas = tools_plugin.get_tools()
```

**Without this plugin:** `Agent` cannot retrieve tools and will raise
`RuntimeError` during startup.

### SchedulerPlugin (`corvidae/scheduler.py`)

Clock-driven producer of reminders, the agent's recurring jobs and operator jobs (the heartbeat is cognition's `HeartbeatPlugin` now; see [cognition.md](cognition.md#heartbeatplugin)). Entry point name: `"scheduler"`; `depends_on = {"registry", "persistence", "clock"}`. Owns the `schedule` table in `sessions.db` (created on first use) and one timer task, which sleeps until the earliest due row and is woken early whenever a row changes. A due row fires through `on_notify` with `source` and `annotations["origin"]` set to `reminder`, so persistence, critique eligibility, attribution, and the outbound send work unchanged. Jobs under `scheduler.jobs` sync by name on start and on every reload. Full behaviour: [design.md](design.md#schedulerplugin); keys: [configuration.md](configuration.md#scheduler--reminders-and-periodic-jobs).

It follows the two patterns a plugin owning persistent state and a background task needs. Schema creation is lazy on first use (`PersistencePlugin.db` may not be open during its `on_start`, as with `MemoryPlugin`). The timer is an `asyncio.Task` cancelled in `on_stop` (as with `ConfigWatcherPlugin`). It sleeps on the kernel clock, so its tests use a fake clock and never sleep.

**Without this plugin:** no reminders and no scheduled jobs; the five tools are absent.

### ConfigWatcherPlugin (`corvidae/config_watcher.py`)

Polls `agent.yaml` for mtime changes and dispatches `on_config_watcher_reloaded` to all registered plugins when the file changes. Entry point name: `"config_watcher"`.

Implements three hooks:

- `on_init` — reads `_config_path`, `_cli_overrides`, and `daemon.config_poll_interval` from the config dict.
- `on_start` — records the file's current mtime (to suppress a reload on the first poll) and starts the background polling task.
- `on_stop` — cancels the polling task and waits for it to finish.

On each poll cycle, when the mtime has changed:
1. The file is parsed as YAML.
2. CLI overrides are deep-merged on top of the new YAML.
3. The `llm` section is validated (`parse_llm_config`: a malformed profile set, `extends` problem, `defaults` or `stages` entry, or no default chat profile). On failure the reload is skipped.
4. `ChannelRegistry.agent_defaults` is updated from the new `agent` section.
5. `load_channel_config` is called: it registers new exact entries, updates `tools.disabled` on channels already registered, and replaces transport-wide entries (`signal:*`), re-matching them on every live channel. A malformed section changes no channel.
6. `on_config_watcher_reloaded` is dispatched to each plugin individually. A plugin that raises logs an error but does not block the other plugins.

**Config:**
```yaml
daemon:
  config_poll_interval: 2.0   # seconds between mtime checks (default 2.0)
```

See [Hot-reload](configuration.md#hot-reload) in the configuration reference for which settings update on reload and which require restart.

**Without this plugin:** `agent.yaml` changes are not detected at runtime. Reload requires a daemon restart.
