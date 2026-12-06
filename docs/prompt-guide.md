# Prompt Construction in Corvidae

This document explains how the system prompt is assembled before each LLM call. Understanding this pipeline helps you configure prompts correctly, write plugins that inject context, and reason about what the LLM actually sees.

---

## Overview

The prompt sent to the LLM is a list of message dicts assembled by `ContextWindow.build_prompt()`:

```
[system message, conversation message, conversation message, ..., injected context, ...]
```

The **system message** is fixed for the lifetime of a channel's conversation. **Conversation messages** accumulate turn by turn and may be compacted when they approach the token budget. **Injected context** entries (`MessageType.CONTEXT`) are appended into `conv.messages` by plugins before each LLM call and interleaved with other messages — they are not a separate trailing section.

---

## The system prompt

### Where it comes from

The system prompt has two layers: the agent's **identity**, `agent.system_prompt`, which heads every channel's prompt, then the channel's **register**, `register_prompt`, appended after a blank line. No channel setting replaces the identity.

**Inline string:**
```yaml
agent:
  system_prompt: "You are a helpful assistant."
```

**File list (composable):**
```yaml
agent:
  system_prompt:
    - prompts/SOUL.md
    - prompts/memory_calibration.md
```

When given a list, Corvidae reads each file and joins them with double newlines (`\n\n`) into a single string. Relative paths are resolved against the directory containing `agent.yaml` (the `_base_dir`). Absolute paths are used as-is. If `_base_dir` is unavailable, paths resolve against the current working directory. `register_prompt` takes the same two forms.

This resolution happens in `corvidae/channel.py:resolve_system_prompt()`.

### Per-channel registers

A channel's register comes from, first match wins:

1. The channel's own `register_prompt` entry
2. The most specific matching transport-wide entry that sets `register_prompt` (`discord:dm:*` before `discord:*`)
3. `agent.register_prompt`
4. The default the channel's transport ships (the `resolve_register_prompt` hook); see [Chat register fragments](#chat-register-fragments)
5. None

```yaml
channels:
  irc:#general:
    register_prompt: "This is #general; keep it brief."
  discord:dm:*:
    register_prompt: []          # switch the shipped Discord DM register off
```

Each layer replaces the ones below it; to keep a shipped default and add a line, copy its text into your own file. An explicit `""` or `[]` means no register. A register file that can't be read logs a WARNING and the conversation starts on the identity alone. See [configuration.md](configuration.md#registers) for the key forms and reload behaviour.

Runtime overrides (via the `set_settings` tool) can change sampling parameters, `max_turns`, `max_context_tokens`, `reasoning_history`, `tool_turn_text` and dotted plugin tunables. The `system_prompt` key is always blocked, `register_prompt` is refused, and any other undotted key, such as `messages`, is refused, so the model can't replace the conversation through the request body. The plugin prompt keys (`critique.prompt.*`, `appraisal.stage2_prompt`) are writable but are not `resolve_tunable` keys, and no live stage reads either: stage 2 and the lenses run only as forks, and skip on a miss (#320); see [threat-model.md](threat-model.md), findings 1 and 2.

### When it is resolved

The system prompt (identity and register) is resolved **on the first message to a channel**. It is stored in `channel.conversation.system_prompt` (a `ContextWindow` attribute) and does not change for the lifetime of that conversation: compaction and forks keep it, and a hot reload doesn't touch it. Restarting the daemon re-reads the config and creates a fresh `ContextWindow`. History reloaded after the restart keeps the old prompt's replies, which the model tends to imitate until compaction drops them.

---

## Conversation history

After the system message, `build_prompt()` (`corvidae/context.py`) appends all messages from `ContextWindow.messages`. Each message is a standard dict with `"role"` and `"content"` keys. Every internal `_`-prefixed tag (`_message_type`, `_db_id`) is stripped before the list is returned, so the LLM never sees them. Assistant tool-call messages are moved next to their results; see [design.md](design.md), "Conversation Management", for that ordering.

### Roles of injected context and notifications

CONTEXT entries and notifications that are not tool results are stored as `role: system`. By default they are sent that way too, so the LLM sees system messages after the first one. Strict chat templates (Qwen 3.8, Swift-1.5) reject that. With `agent.mid_conversation_system_role: user`, `build_prompt()` sends every system message after the leading system prompt as `user`, with its content and framing unchanged. Only the prompt copy changes; the window and `sessions.db` keep `role: system`. See [configuration.md](configuration.md).

### Message types

Every entry in `ContextWindow.messages` carries a `_message_type` that controls persistence and compaction behavior:

| Type | Meaning |
|------|---------|
| `MESSAGE` | Ordinary user or assistant turn |
| `SUMMARY` | Compaction summary replacing older messages |
| `CONTEXT` | Plugin-injected context; leaves the window with a compacted range, stays in the retained tail |

### Compaction

When `token_estimate() >= compaction_threshold × max_context_tokens` (default: 80% of budget), `CompactionPlugin` summarizes older `MESSAGE` entries via the LLM and replaces them with a single `SUMMARY` entry. `CONTEXT` and `SUMMARY` entries are not themselves compacted.

Token counting uses tiktoken (cl100k_base encoding) via `count_tokens()` in `corvidae/context.py`. The system prompt length is included. When tiktoken is unavailable, a character-based fallback is used (3.5 chars per token, hardcoded in `_FALLBACK_CHARS_PER_TOKEN`). The `agent.chars_per_token` config key is retained for interface compatibility but has no effect on token counting — `count_tokens()` uses the module-level constant, not the instance attribute.

---

## Plugin-injected context

Before every LLM call, Corvidae fires the `before_agent_turn` hook. Plugins can use this hook to inject contextual information by appending to `channel.conversation`. Memory, retrieved documents and background notes should instead go through `before_compose`, right after it, where the kernel frames them as data (see [Avoiding duplicate injections](#avoiding-duplicate-injections)):

```python
# corvidae/hooks.py (hookspec)
async def before_agent_turn(self, channel, trace_id, annotations) -> None: ...
```

Example plugin (impls may omit parameters they don't use — pluggy passes declared args only — but must never re-declare a spec-required parameter with a default):

```python
from corvidae.context import MessageType
from corvidae.hooks import CorvidaePlugin, hookimpl

class MemoryPlugin(CorvidaePlugin):
    @hookimpl
    async def before_agent_turn(self, channel, trace_id, annotations) -> None:
        notes = await self.fetch_relevant_notes(channel.id)
        if notes:
            channel.conversation.append(
                {"role": "user", "content": f"[Context]\n{notes}"},
                message_type=MessageType.CONTEXT,
            )
```

`CONTEXT` entries are never summarized — `CompactionPlugin` only summarizes `MESSAGE` entries — but a CONTEXT row in the range a compaction drops leaves the window with it.

Each message injected during `before_agent_turn` is individually persisted by `Agent` via `persist_message`, in a loop that runs after the hook completes (`Agent._process_queue_item_attributed`).

### Avoiding duplicate injections

Nothing is removed from the middle of the window, so a plugin never clears its earlier `CONTEXT` entries before injecting fresh ones. Inject at the tail instead, and let two mechanisms keep the window from filling with repeats:

- **Dedupe.** Route injections through the kernel's held-text store: return a `Contribution` from `before_compose`, or call `held.hold()` / `held.hold_and_wake()` for text that is ready outside a turn (see [plugin-guide.md](plugin-guide.md#contributing-text-for-the-next-turn)). The store frames the text as data, and with the funnel loaded its admission policy drops entries that already appear in `CONTEXT` still in the window (see [cognition.md](cognition.md#funnelplugin)).
- **Aging.** Stale `CONTEXT` retires when it ages past the compaction boundary, so the window does not accumulate it indefinitely.

---

## Post-LLM steps that affect subsequent prompts

After the LLM responds, two steps affect what `build_prompt()` returns on the **next** turn:

**Step 8 — Append assistant message.** The assistant message dict (including any `reasoning_content` from a reasoning model) is appended to `conv.messages` and persisted. On a turn whose tool calls dispatch, under the default `tool_turn_text: reasoning`, its text has already been moved into `reasoning_content` and `content` is empty, so later prompts carry it as reasoning, subject to step 9.

**Step 9 — `after_persist_assistant` hook.** Plugins may mutate the in-memory message dict after the DB record is written. `ThinkingPlugin` uses this hook to strip `reasoning_content` from the in-memory dict when `reasoning_history` is `drop`. The DB copy is already written and is not affected. Under `exchange`, the message keeps its reasoning until a later user message completes the exchange; `ThinkingPlugin.before_agent_turn` (step 6) then strips it. Because `build_prompt()` reads `conv.messages` directly, the prompt reflects whatever the policy left in the window.

---

## Full pipeline

The full sequence for processing a queue item (`agent.py:_process_queue_item`):

1. **Lazy-init conversation** — on first message, resolve config, build the system prompt from the identity and the channel's register (`resolve_system_prompt()`, `resolve_register_prompt` hook), restore persisted history via the `resolve_conversation` hook (the return value is assigned directly to `conv.messages`).
2. **Append user message** — add to `conv.messages` as `MessageType.MESSAGE`.
3. **Persist** — fire `persist_message` hook for the user message.
4. **Compact if needed** — fire `resolve_compaction` hook. `CompactionPlugin` summarizes old messages if the token budget is near full (runs `trylast=True`, returns `True` to stop the chain). A `tryfirst` handler may return None, which lets `CompactionPlugin` still run after it.
5. **Inject context** — fire `before_agent_turn` hook; plugins append `CONTEXT` entries. Each injected entry is then individually persisted via `persist_message`. Then gather `before_compose` under the channel's check allowance: the held-text store frames what plugins contribute (and anything held for this turn), appends it as `CONTEXT` and persists it, unless a tool call is outstanding on the channel.
6. **Build prompt** — call `conv.build_prompt()` to produce the final message list.
7. **Call LLM** — send `[system, ...history, ...injected context]` plus tool schemas.
8. **Append assistant response** — add to `conv.messages`, fire `persist_message`.
9. **Post-process in-memory message** — fire `after_persist_assistant`; `ThinkingPlugin` may strip `reasoning_content` from the in-memory dict.
10. **Dispatch** — handle tool calls (re-enters the pipeline) or send text response to the channel.

---

## What the LLM sees

A typical prompt for a CLI session with a composable system prompt:

```
[system]    You are Sherman, a helpful and knowledgeable agent. ...
            (the identity, then a blank line and the channel's register, if any)

[user]      Hello, what can you help me with?
[assistant] I can help with ...

            ... older turns, or a SUMMARY entry from compaction ...

[user]      [Context]                        ← injected by before_agent_turn
            ...retrieved notes...

[user]      What was that command again?     ← current user message
```

---

## Note on ContextCompactPlugin (removed)

`ContextCompactPlugin` was a disabled-by-default background-block system that summarized older conversation segments and injected them via `before_agent_turn`. It has been removed: it is superseded by `MemoryPlugin` (memory consolidation and retrieval — see [design.md](design.md)), and per-turn token stats now live in the `usage_log` table.

## Chat register fragments

Chat apps have their own social norms: short turns, one thought at a time, and no formatting the transport can't show. An instruction-tuned model's default is a structured, paragraph-length answer, and an adjective like "concise" in a persona doesn't move it far. These fragments describe the behaviour concretely and show a few example exchanges, which steer the register much better than adjectives. They ship inside the package, in `corvidae/channels/registers/`, and the transports use them as their default registers:

| Transport | Default register | What it adds |
|-----------|------------------|--------------|
| Signal | `chat.md` + `signal_dm.md` | Texting norms (match the other person's length, answer first, no headers or bold, gist before detail, example exchanges); plain text only, since Signal shows Markdown as literal asterisks and pound signs. |
| Discord DMs (`discord:dm:*`) | `chat.md` | Texting norms. |
| Discord server channels | `chat.md` + `discord_group.md` | Texting norms; group manners, short turns so the bot doesn't take over the channel; code blocks are fine; user mentions use `<@user_id>` syntax but do not notify users because pings are disabled. |
| Zulip DMs (`zulip:dm:<one id>`) | `chat.md` | Texting norms. |
| Zulip channels and group DMs | `chat.md` + `zulip_group.md` | Texting norms; group manners; stay on the topic you were answered in; Markdown code blocks are fine; an @-mention you write won't notify anyone. |
| IRC | `chat.md` + `irc.md` | Texting norms; plain, line-based text, shorter in channels than in private messages. |
| Web, CLI, ACP | none | Longer answers are the point there. |

While the `silence` plugin is loaded, the system prompt of Signal, Discord, Zulip and IRC channels also ends with a paragraph telling the model it may stay silent (by replying `NO_REPLY`, or by calling `end_turn`, per `silence.mode`) ([cognition.md](cognition.md#silenceplugin-packagescorvidae-cognitioncorvidae_cognitionsilencepy) has the text). It is added after the register, not part of it, so a `register_prompt` anywhere in config (see [Per-channel registers](#per-channel-registers)), even an empty one, doesn't remove it; disable the plugin to do that. The examples in `chat.md` avoid any reference to earlier conversation, because a model that copies that habit starts inventing shared history. In group channels the model can't yet see who is speaking (#204), so `discord_group.md` and `zulip_group.md` don't ask it to address people by name.

## Memory calibration fragment

`prompts/memory_calibration.md` is a documented system-prompt fragment for deployments running `MemoryPlugin` (bootstrap-mapping §3.1): assert unlabelled memories, hedge `[marginal]` ones, frame unretrieved claims as inference, and treat "I have no memory of that" as a correct answer when retrieval comes back empty. It is **not** auto-injected — epistemic hedging vocabulary is persona, not architecture (bootstrap-mapping §5, divergence 9). To enable it, add the file to `agent.system_prompt`, for example `system_prompt: [prompts/SOUL.md, prompts/memory_calibration.md]`, so every channel gets it, and let the behavioral suite judge it. The file holds only the instructions the model receives; this section is where its purpose and opt-in rule are documented, because `resolve_system_prompt` sends every listed file whole.

Retrieval quality depends on `llm.profiles.embedding.document_prefix` and `llm.profiles.embedding.query_prefix` matching the embedding model's card — mismatched prefixes degrade cosine similarity and cause the system to fall back to FTS5 keyword search.

---

## Key source locations

| Component | File | What it does |
|-----------|------|--------------|
| `resolve_system_prompt()` | `corvidae/channel.py` | Reads file list or returns literal string |
| `resolve_register_prompt` hook | `corvidae/hooks.py`; Signal, Discord, IRC transports | A transport's default register for its channels |
| `ChannelConfig.resolve()` | `corvidae/channel.py` | Merges agent defaults, channel overrides, runtime overrides |
| `ChannelRegistry.resolve_config()` | `corvidae/channel.py` | Overlays matching transport-wide entries on the agent defaults, then calls `ChannelConfig.resolve()` |
| `ContextWindow` | `corvidae/context.py` | Holds messages and system prompt in memory |
| `ContextWindow.build_prompt()` | `corvidae/context.py` | Assembles final message list for LLM |
| `count_tokens()` | `corvidae/context.py` | Tiktoken-based token count (cl100k_base); char-based fallback |
| `ContextWindow.token_estimate()` | `corvidae/context.py` | Token count for all messages; delegates to `count_tokens()` |
| Lazy initialization | `corvidae/agent.py` (`_process_queue_item_attributed`) | First-message conversation setup |
| `before_agent_turn` hook | `corvidae/agent.py` | Context injection point |
| `resolve_compaction` hook | `corvidae/agent.py` | Compaction trigger |
| `after_persist_assistant` hook | `corvidae/agent.py` | Post-LLM in-memory message post-processing |
| `ThinkingPlugin` | `corvidae/thinking.py` | Strips `reasoning_content` from in-memory history |

For full configuration details, see [configuration.md](configuration.md).

