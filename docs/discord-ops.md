# Discord operations

How to give corvidae a Discord bot: create an application in the Developer
Portal, get its token, invite it to a server, and point corvidae's
`discord:` config block at it.

If the bot will talk to a hosted OpenAI-compatible API,
[discord-remote-api.md](discord-remote-api.md) walks the whole path from
install to first reply.

The transport and its SDK are an optional extra: add `--extra discord` to
your `uv sync` line, for example `uv sync --extra discord --extra cognition`
for the full daemon. `uv sync` removes any extra you don't name, so list all
of them. Without the extra the transport is not installed: a `discord:` block
is ignored, and the `"plugins loaded"` log line does not list `discord`.

Unlike Signal, there is no daemon to run. corvidae logs in to Discord's
gateway itself using discord.py, retries on the same backoff ladder IRC
uses if the connection drops, and reconnects when Discord is back. Everything
on this page is about the Discord side of that login.

There is no local Discord server to test against, so this transport has no
harness end-to-end test; the unit tests use fake clients. Expect to find
the first rough edge yourself, and file it.

## Create the application and bot

1. Open <https://discord.com/developers/applications> and choose **New
   Application**. The name is what people see as the bot's name.
2. Open the **Bot** page. A bot user already exists; there is nothing to
   add.
3. Under **Privileged Gateway Intents**, leave everything off unless you
   mean to answer without a mention. By default corvidae does not request
   the Message Content intent: Discord delivers message content for DMs and
   for messages that @-mention the bot without it, and those are the only
   messages corvidae processes. Turning it on
   does nothing unless you also set `require_mention: false` (see
   [Answering without a mention](#answering-without-a-mention-experimental)).
4. Decide whether the bot should be installable by anyone. **Public Bot**
   is on by default; if you do not want strangers inviting it elsewhere,
   switch it off. The invite link below keeps working for you.

The Developer Portal moves its buttons around. If a label above does not
match, look for the same thing under a nearby name.

## Get the token

On the **Bot** page, choose **Reset Token** and copy it. Discord shows it
once. Treat it like a password: whoever has it is the bot, and can read and
send everything the bot can. If it leaks, reset it again; the old one stops
working immediately.

Give it to corvidae either way:

```yaml
discord:
  token: "MTIz...your.bot.token"
```

or, preferably if `agent.yaml` is shared or checked in anywhere:

```sh
export DISCORD_TOKEN='MTIz...your.bot.token'
```

If `discord.token` is absent, null, or empty, `DISCORD_TOKEN` is used. If
neither is set and the `discord:` block exists, corvidae refuses to start.

## Invite the bot

Open **OAuth2** and build an invite URL (the portal's URL generator will do
it for you):

- Scope: `bot`. You do not need `applications.commands`; corvidae registers
  no slash commands.
- Permissions: **View Channels**, **Send Messages**, **Send Messages in
  Threads**, **Add Reactions**, and **Read Message History**.

The last two are for the reaction tools (`discord_react` and
`discord_unreact`, below): Discord's add-reaction call needs both, and a
bot without them gets "Discord refused permission" back from the tool. If you
turn the tools off (`tools.disabled`), you can leave them out.

You do not need **Manage Messages**, **Mention Everyone**, **Embed Links**,
or **Attach Files**. corvidae only reads messages the gateway pushes to it,
sends plain text, and shows the typing indicator, which needs only Send
Messages. Every outbound message also suppresses mentions on its own, so
Mention Everyone would do nothing. Give it less than you think it needs, and
add permissions only if Discord reports a failure.

The resulting URL looks like this, with your application id and the
permissions integer the generator computes. For the five permissions above
that integer is `274877975616` (View Channels 1024, Send Messages 2048, Add
Reactions 64, Read Message History 65536, Send Messages in Threads
274877906944). If you invited the bot already, add the two new ones to its role (or
re-run the invite URL) rather than removing it. The `start_thread` tool
additionally needs Create Public Threads (34359738368); with it the integer
is `309237713984`.

```
https://discord.com/oauth2/authorize?client_id=<application id>&scope=bot&permissions=<integer>
```

Open it, pick the server, and authorize. DMs need no invite; a user can DM
the bot if Discord's own rules let them (typically, they share a server
with it).

## Find ids

corvidae identifies everything by numeric id, not by name, because names
change and ids are what history is stored under.

In Discord, turn on **User Settings, Advanced, Developer Mode**. Then
right-click (or long-press) a user, channel, or thread and choose **Copy
User ID** or **Copy Channel ID**.

- Your user id goes in `discord.allow`.
- A server channel's id gives the channel `discord:<channel_id>`.
  A thread has its own id and its own history; it does not share its
  parent channel's.
- A DM with user 123 is `discord:dm:123`, whichever DM channel Discord
  happens to use.

You need channel ids only if you want per-channel overrides under
`channels:` (see [configuration.md](configuration.md#channels--per-channel-overrides))
or to find a conversation in `sessions.db`.

## Configure corvidae

```yaml
discord:
  allow:
    - 123456789012345678       # your user id
```

with `DISCORD_TOKEN` set in the environment, or `token:` added. Restart
corvidae; `discord:` is read at startup. On success the log shows
`discord: connected as user id <id>`.

`allow` takes either shape: a list of ids, or a map of alias to id. The alias is
for whoever edits the file — it is never matched, never shown to the model:

```yaml
discord:
  allow:
    schuyler: 123456789012345678
    yoz: 987654321098765432
```

In either shape an entry has to be the id alone — digits, no `discord:`
prefix, no leading zeros — because anything else silently matches nobody, and
default-deny turns that into a user who simply never gets an answer. Startup
fails instead, naming the entry you typed (`allow.schuyler` for an alias,
`allow.2` for a list index) and the value it rejected, so the typo is
findable. Two aliases naming one id is also refused, naming both: it reads as
two people admitted, and deleting one line then silently leaves that person
admitted.

`allow` is default-deny. An empty or missing list means nobody can use the
bot, and it will not tell them so.

## How the bot behaves

- **DMs:** every message from an allowlisted user is answered.
- **Servers and threads:** by default the bot answers only messages that
  @-mention it directly. `@everyone`, `@here`, and role pings do not count.
  The mention reaches the model as the bot's `@name`, so the text still says
the message was addressed to it. Messages that do
  not mention it are not even delivered with content, and are ignored:
  the kernel never sees them, so nothing is appraised or stored. Each drop
  leaves one DEBUG line naming the channel (and the parent, for a thread)
  and the sender — set `logging.level: DEBUG` in `agent.yaml` and restart to
  see them. That is how you find out why the bot ignored a channel.
  `require_mention: false` changes this; see below.
- **Other bots, and itself:** ignored.
- **Typing indicator:** shown while a reply is owed, and only for allowed
  users. Any reply clears it, even if another message is still waiting for
  its turn. There are no read receipts.
- **Long replies:** split at 2000 bytes by default, keeping code blocks
  intact, and sent as several messages.
- **Mentions in replies** never ping anyone, whatever the model writes.
- **Attachments** in are downloaded for allowed users — images only, up to
  `discord.max_attachment_size` — and named in the text as `[image: /abs/path]`.
  Other kinds are named and left on Discord's CDN. Outbound, the
  `send_attachment` tool posts one file from `discord.send_attachment_root`
  with an optional caption.
- **Reasoning and tool-status** messages are not sent to Discord.
- **Reactions.** The agent has two reaction tools: `discord_react(emoji)` and
  `discord_unreact(emoji)` (plus `send_attachment` and `start_thread`). They
  react to, or remove the bot's own reaction from, the message that started the
  current turn, in that channel; they take no message id or channel. For a
  burst of messages answered in one turn, that is the last one. The emoji is a
  Unicode emoji or a custom `<:name:id>`. If the turn did not start from a
  message (a reminder, say), the message is from before the last restart or
  older than the most recent 256 allowed messages (counted across all channels), the tool says there is no
  message to react to and the agent falls back to text. Reactions from users
  are not delivered to the agent. These tools are tested against fake
  clients, not a real server, so a permission or emoji quirk Discord has and
  the fakes don't will show up as a "Could not add" reply.

## Answering without a mention (experimental)

To have the bot answer every message from an allowed user in a server
channel, with no @-mention:

1. In the Developer Portal, open the **Bot** page and turn on **Message
   Content Intent** under **Privileged Gateway Intents**.
2. Add `require_mention: false` to the `discord:` block and restart.

   To do it for one channel only and leave the rest mention-only, keep
   `require_mention: true` and add an entry instead — the portal switch is
   still needed, because the intent is requested once for the client:

   ```yaml
   discord:
     channels:
       "1568093636044787772":
         require_mention: false
   ```

```yaml
discord:
  allow:
    - 123456789012345678
  require_mention: false
```

What to expect:

- Every message from an allowlisted user in any channel the bot can see
  reaches the agent, whether or not it was meant for the bot. Narrow the
  channels with the bot's role permissions (View Channels) in Discord.
- Everyone else is refused as before, before anything is stored. Each
  refused message logs `discord: rejected message from unauthorized sender
  <id>` at INFO, so a busy channel makes a busy log.
- The agent can decline to reply: with the `silence` plugin loaded, a final
  that contains `NO_REPLY` sends nothing (`silence.mode` `tool` or `both` adds an `end_turn` tool that leads to the same), which is
  how it stays quiet in a conversation that is not addressed to it.
- A mention token reads as the mentioned user's `@name`, so the text keeps the
  fact that a message was aimed at the bot (#1215).
- If the intent is switched off in the portal, Discord refuses the
  connection with `PrivilegedIntentsRequired`; the message names the fix and
  appears in the usual `discord: connection error, retrying` log line.

## Troubleshooting

The bot is online but never answers. There are three likely causes, and corvidae
cannot tell you which from Discord's side. Check the log (INFO or lower):

- `discord: rejected message from unauthorized sender <id>` means the user
  is not in `discord.allow`. Add the id from the log line, as a number, and
  restart.
- Nothing logged at all in a server channel means the message did not
  mention the bot (and `require_mention` is not `false`). Mention it with
  the autocomplete (typing `@name` as plain text does not make a mention),
  or DM it.
- `mention in channel <id> arrived with empty content; dropping` at WARNING
  means Discord sent a mention without text. Discord delivers the content
  of messages that mention the bot even without the Message Content
  intent, so this should not happen; if you see it, Discord's behavior has
  changed and the transport needs a code change (it would have to request
  that intent). Enabling the intent in the portal alone does nothing.

`discord: login failed; check that discord.token (or DISCORD_TOKEN) is a
valid bot token` at ERROR means Discord rejected the token. It is logged
once and not retried; fix the token (look for stray quotes or whitespace,
or reset it) and restart corvidae. The rest of the daemon keeps running.

`discord: connection error, retrying` at WARNING is anything else: network
down, Discord outage, rate limiting. It retries after 10s, doubling up to
300s, and resets after a good connection.

`discord: cannot reach discord:<id>` at WARNING on a send means the bot
cannot see that channel or user: it was removed from the server, the
channel was deleted, or View Channels / Send Messages was revoked. A
reply to it is dropped, not queued.

A reply arrives in several pieces. That is the 2000-byte limit, and you can
lower it with `message_chunk_size` (100 to 2000). See the splitter's known
limits in [design.md](design.md#discord-channelsdiscordpy): ~~~ fences and
four-backtick runs are not tracked.

## Privacy

Discord messages are not end-to-end encrypted. Discord can read everything
sent to and from the bot. On the corvidae side the same text is written in
plaintext to `sessions.db`, the JSONL logs, and memory. See the plaintext
note in [configuration.md](configuration.md#discord--discord-transport) and
[threat-model.md](threat-model.md) for what an allowlisted user can do from
a channel other people can read. The short version is: use DMs, or channels
where everyone present is someone you would put in `allow`.
