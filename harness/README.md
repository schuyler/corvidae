# Buster harness

Runs the minimal-profile corvidae agent ("Buster") unattended against the
standing llama-server on the Buster host, drives it over local IRC through a scripted
probe corpus, and writes a pass/fail report. One command from the Mac:

```
harness/run-remote.sh [rev]
```

defaults to `HEAD`. It pushes that rev to the Buster host, checks it out, and runs
the whole thing over one SSH session — output streams back live, exit code
is the run's pass/fail.

## What it checks

Ten IRC channels, one probe each, every pass criterion mechanical (planted
tokens grepped from replies, or facts read straight out of `sessions.db`):

| Probe | Channel | Checks |
|---|---|---|
| `smoke_echo` | `#p-smoke` | Basic round trip |
| `tool_loop` | `#p-toolloop` | Multi-hop tool use |
| `interleave` | `#p-interleave` | A second message gets answered while a slow tool call is in flight |
| `result_turn` | `#p-resultturn` | A queued tool result processed after the agent answered an interleaved message gets no greeting/opener reply (#346) |
| `burst` | `#p-burst` | Three messages sent during a slow model call get one reply after it, one model call for all three (#398) |
| `compaction` | `#p-compact` | A capacity-limited channel compacts under paced filler load, confirmed by a real summary row |
| `restart_recovery` | `#p-restart` | Conversation history survives a daemon restart |
| `kv_slot` | `#p-slots` | A follow-up turn reuses the cached prompt prefix instead of reprocessing it |
| `reminder` | `#p-remind` | A reminder set through `remind_me` fires on time and the bot speaks unprompted |
| `reminder_restart` | `#p-remind-restart` | The same, with a daemon restart while the reminder is pending |

Full pass criteria: the probe functions' verdict logic in `harness/driver.py`.

### Profiles

The table above is the default profile, `buster`. `HARNESS_PROFILE` picks
another: it names a config template, `harness/<profile>.yaml.in`, and the
driver's probe set (`PROFILES` in `driver.py`).

```
HARNESS_PROFILE=buster-memrole harness/run-remote.sh [rev]
```

| Profile | Probe | Channel | Checks |
|---|---|---|---|
| `buster-memrole` | `memory_role` | `#p-memrole` | With `agent.mid_conversation_system_role: user`, the memory block is the last "user" message the model sees; the model still answers the person |
| `buster-heartbeat` | `heartbeat_smoke` | `#p-heartbeat` | A `scheduler.jobs` heartbeat on `internal:heartbeat` runs a full exchange and sends nothing to IRC |
| `buster-gate` | `withheld_restart` | `#p-withheld` | A withheld heartbeat final is stored `unsent` with its marker, never reaches IRC, and reloads into the window after a restart (#131) |
| `buster-quiet` | `quiet_period` | `#p-quiet` | Consolidation and retention land across silence with no traffic, consolidation also lands after a restart, and no turn starts during silence (kernel clock, #165) |

`memory_role` sends a warm-up turn (MemoryPlugin creates its schema on first
use when its `on_start` ran before the database opened), seeds one memory row
into `sessions.db`, then asks a question
that shares keywords with it (so retrieval admits the block) but whose answer
isn't in it. It passes when the reply carries the answer (42),
`retrieval_log` shows the block was admitted on that turn, and a follow-up
recalls the remembered codename. The profile turns on `memory` and `funnel`,
which the default profile keeps off, and has no `llm.embedding` profile, so
retrieval runs FTS5-only and the host needs no embedding server. Run it
before making `user` the default for `mid_conversation_system_role`.

`reminder` asks the bot to call `remind_me` for 20 seconds out with a
planted token, then sends nothing further. It needs three things: a
tool-created row in the `schedule` table (the model used the tool rather
than promising to), the scheduler's notification row in
`message_log` (its provenance record carries `"origin": "reminder"`), and a bot reply carrying the token timestamped after that
row. The channel queue is serial, so anything the bot says after the
firing row is persisted answers the reminder, not the request; that keeps
an acknowledgement that echoes the token from passing the probe.
`reminder_restart` does the same with a 60-second reminder and runs
`restart-daemon.sh` while it is pending. If the restart outlasts the delay,
the reminder fires late through the startup catch-up policy, the details
say so, and it still passes.

`heartbeat_smoke` sends nothing. The profile declares a `heartbeat` job
every 30 seconds on `internal:heartbeat`, a channel no transport owns, and
turns `outcome_log` on. The probe passes when the outcome log
(`<session db stem>.outcomes.jsonl`, beside the profile's session database) has a
`heartbeat`-origin line and `message_log` has an assistant reply on that
channel, while the bot has said nothing in `#p-heartbeat`.

`withheld_restart` sends nothing until the restart. The profile turns on
`appraisal`, `outcome_log` and `gates`, sets `gate.send.quiet_origins:
[heartbeat]` so the decide gate withholds every heartbeat final, and runs a `heartbeat`
job every 30 seconds on `irc:#p-withheld` whose prompt asks for the planted
code `PELICAN-7731`. Before the restart the probe needs an `unsent` row on
that channel, a `[not sent: final]` CONTEXT row right after it, an
outcome log line with a heartbeat origin and a gates `send` record with `vetoed` set, and
silence on IRC. It then restarts the daemon, checks that the same row is
still `unsent`, and asks for the code. The reply is user-origin, which the
gate never withholds, and it can carry the code only if the withheld row
reloaded into the window. Like `restart_recovery`, that last step relies on
the model recalling a planted token; the other five checks are read
straight out of `sessions.db`.

`quiet_period` tests behavior across silence. The profile sets
`memory.idle_consolidate_after: 45`, `memory.retention.interval: 60` and
`max_delay: 30`, disables the scheduler (so retention is proven to run
without it) and has no `llm.embedding` profile, so records are stored
unembedded. The probe sends two lines carrying `QUIET_TOKEN_A`, records the
newest `message_log` id and `retention_meta.last_run`, then sends nothing.
It waits for `consolidation_watermark` to reach that id with a `memory` row
covering it (45 s plus 120 s of LLM slack), and for `last_run` to advance
(60 + 30 + 30 s). It then sends one line with `QUIET_TOKEN_B` and restarts
the daemon at once, sending nothing afterwards, and waits for the watermark
and a covering `memory` row for that tail. The verdict does not depend on
how long the restart takes: consolidation runs at the first `on_idle` tick
(every `daemon.idle_interval`, 30 s by default, while no channel has work)
once the last message is 45 s old, whichever process is running, so the
probe requires the restart to begin early enough (`t_stop + 3 + 10 < last_ts + 45`) that the
old process cannot have consolidated; otherwise it fails as inconclusive.
Last, `message_log` must hold no `user` or `assistant` rows during either
silent stretch (system, CONTEXT and tool rows are ignored; a consolidation
fork persists nothing). The verdict names the first failing stage:
consolidated, retention ran, restart timing, consolidated after restart,
stray turn rows.

A run under any profile but `buster` moves its rendered config into the run
directory when it finishes, so the next `chat.sh` renders the default profile
again instead of starting Buster under this one.

The harness introduces concurrency only where concurrency is the thing under
test. Every probe but `interleave` and `burst` sends one line and waits for the bot's
reply before sending the next; an unawaited send turns queue depth into an
uncontrolled variable, which would make a probe like `compaction` measure
queue depth rather than compaction. `interleave` and `burst` are the two
deliberate exceptions: sending the second message while the first's tool call
is still in flight is `interleave`'s subject, and queueing three messages
behind an in-flight model call is `burst`'s.

`result_turn` replays the #346 incident. It asks the bot to `web_fetch` the slow
server's `/slow-r` path (13 s), sends "What is 17+25?" once the server has the
request, and waits for the 42 reply and then for the tool row. In `message_log`
the 42 assistant row must have a lower id than the tool row carrying the token,
or the probe fails as `INCONCLUSIVE` (the sequence never interleaved, so
nothing was tested). Every assistant row after the tool row must then not open
like a new conversation (`GREETING_RE` in `driver.py`: a greeting word at the
start, or "what/how can/may I help/assist"). Whether the agent reports the
token or stays silent is its own call, so no reply within 60 s passes. The
verdict logic is `result_turn_verdict`. Run it with the default profile:
`harness/run-remote.sh [rev]`.

`burst` asks for the numbers 1 to 400 on one line (a slow model call; a slow
tool would not hold the queue), then four seconds later sends three lines
back to back, each carrying a codeword and asking the bot to repeat every
codeword. It passes when every codeword appears in bot lines after the
first bot line containing "400" (the count's end) and
`usage_log` holds exactly two main-profile calls on `#p-burst` since the probe
started (the buster profile disables memory, appraisal and critique, so those
are only these turns). The four seconds and the length of the
count are guesses to tune on the first run. Known flakes: a reasoning-reopen
or cut-off re-run makes the call count 3, and if ngircd's flood penalty
spaces the three lines past the count's end the burst splits into 3-4 calls;
lengthen the count then.

## llama-server and ngircd

Both are standing services on the Buster host, managed outside the harness. It never
starts, stops, or configures either one — it only checks they're up and
fails the run immediately and legibly if not:

- **llama-server** (`$BUSTER_HOST:8080`) — `run.sh` checks `GET /health`, and
  snapshots `GET /props` / `GET /v1/models` verbatim into the run report
  so the model and serving flags are a recorded dimension, not an
  assumption. The `kv_slot` probe confirms that a follow-up turn reuses the
  cached prompt prefix instead of reprocessing it, reading
  `usage_log.cached_tokens` and `usage_log.prompt_tokens` out of
  `sessions.db` — no server introspection endpoint involved. `usage_log`
  also records llama-server's `timings.cache_n`, `timings.prompt_n`,
  `timings.prompt_ms` and `timings.predicted_ms` per call, as `cache_n`,
  `prompt_n`, `prompt_ms` and `predicted_ms`, along with each call's
  start and end time and attempt count.
- **ngircd** (`$BUSTER_HOST:6667`) — runs as the system `ngircd.service`
  (`systemctl status ngircd`), default config. `run.sh` checks that
  `127.0.0.1:6667` accepts a connection before doing anything else.

## One-time setup

First, tell the harness where the instance lives:

```
cp harness/config.local.sh.example harness/config.local.sh
$EDITOR harness/config.local.sh      # set BUSTER_HOST and BUSTER_ROOT
```

`config.local.sh` is gitignored — it names a machine on your network.

**Write `BUSTER_ROOT` absolute, not with `$HOME`.** It is a path on the Buster
host, but the file is read on your workstation, so `$HOME` would expand to the
wrong home — `/Users/you` reaching a box whose home is `/home/you`. The
scripts that ssh out (`run-remote.sh`, `session.sh`) require both variables
and refuse to start without them.

Scripts that run on the host itself read `BUSTER_ROOT` when present and
otherwise fall back to `$HOME/code/llm/buster` — correct there, since that
`$HOME` is the host's.

That fallback is why a remote checkout usually needs no copy of the config.
It stops being true the moment `BUSTER_ROOT` names anything else: `run-remote.sh`
would `cd` into the checkout you configured while `run.sh`, falling back, writes
state and run reports under `$HOME/code/llm/buster` instead. Nothing errors —
the reports just land somewhere nobody looks. If the instance lives anywhere
other than `$HOME/code/llm/buster` on the host, put a `config.local.sh` there
too.

On the Buster host:

```
git init --bare $BUSTER_ROOT/repo.git
git clone $BUSTER_ROOT/repo.git $BUSTER_ROOT/repo
```

On the Mac, in this repo:

```
git remote add buster ssh://$BUSTER_HOST/$BUSTER_ROOT/repo.git
```

That's it — `run-remote.sh` handles pushing the rev and checking it out
on the Buster host for every run after that.

## Prerequisites on the Buster host

The host has to provide:

- **screen**, **git**, and **uv**. If `uv` lives somewhere like
  `~/.local/bin`, note that non-interactive SSH gets no login shell and so
  no profile PATH — `run.sh` and `restart-daemon.sh` export
  `PATH="$HOME/.local/bin:$PATH"` themselves to compensate.
- **ngircd**, running and reachable. Yours to provide and supervise; the
  harness only checks that it answers. See "llama-server and ngircd" above.
- **python3**, any 3.10 or later. corvidae itself needs >=3.13, but that
  goes through `uv run`, which fetches a matching interpreter on first use.
  `driver.py` and `session_driver.py` are stdlib-only and 3.10-compatible
  precisely so they can be invoked directly under whatever the host has.

First run bootstraps corvidae's `uv`-managed venv — interpreter plus deps —
which can take a few minutes. That, not LLM decode, is why the timeouts
throughout are so generous.

## Layout

```
$BUSTER_ROOT/
  repo/          deployed corvidae checkout (bare repo.git alongside)
  state/         Buster's instance state — sessions.db, corvidae.log,
                 metrics.jsonl, rendered agent.yaml, probe_data/
  runs/<ts>/     one self-contained report dir per run: report.json,
                 report.txt, daemon.log
  snapshots/     <ts>.tgz state snapshots (harness/snapshot.sh,
                 harness/restore.sh)
```

`buster-daemon` is stopped and restarted fresh every run. `ngircd` is the
system service, not something this harness's runs manage.

## Joining as a human

`ngircd` listens on all interfaces (`0.0.0.0:6667`), so connect directly
over the LAN — no SSH tunnel needed:

```
/server $BUSTER_HOST 6667
```

(or point any IRC client at `$BUSTER_HOST:6667`), no password, and join whichever
`#p-*` channel you want to watch or interject in.

## Chatting with Buster

```
harness/chat.sh
```

starts `buster-daemon` if it isn't already running (rendering
`state/agent.yaml` first if needed) — no probes, no snapshot — and prints
join instructions: an IRC client to `$BUSTER_HOST:6667`, no password, then
`/join #chat`. IRC is default-deny (#77), so Buster ignores you until your
nick is in `irc.allow` in `harness/buster.yaml.in` (or `state/agent.yaml`);
add it and restart the daemon. `session.sh` with a custom `--nick` needs
that nick in `irc.allow` too. `#chat` is a channel no probe touches, so it's safe to talk
in even while a probe run is in progress on `run.sh`'s daemon — but stay
out of the `#p-*` channels while probes are running, since a human
message there will confuse a probe's reply-matching.

Chatting mutates Buster's persistent state (`sessions.db` and friends)
just like a probe run does. Run `harness/snapshot.sh` first if you want a
rollback point.

## Shakedown sessions

A session is a recorded, turn-by-turn conversation with Buster — for
exercising things a scripted probe can't, like conversational drift or
compaction under human-paced exchanges — driven from the Mac one turn at a
time via `harness/session.sh`. See `docs/shakedown-findings.md` for the
campaign methodology and the historical record of what's been run and
found.

```
harness/session.sh start ['#channel']       # default #chat; prints a session id
harness/session.sh send  <id> <text...>     # one turn; prints the reply + latency
harness/session.sh stop  <id>                # stop the driver, collect artifacts
```

`start` requires `buster-daemon` already running (`harness/chat.sh` first);
it never starts the daemon itself. It launches
`harness/session_driver.py serve` on the Buster host under a `buster-session-<id>`
screen session, which holds one continuous IRC connection to the channel
for the whole session — no join/part churn between turns. Each `send` is
one blocking ssh call to the host; the driver replies with the turn's outbox
record (reply text, per-turn latency, timeout status) as JSON.

Two channels are available:

- `#chat` — the default 24000-token budget, for free-form conversation.
- `#s-compact` — a reduced 3000-token budget, for exercising compaction
  within a human-scale sitting (roughly 20-35 exchanges) instead of the
  probe corpus's paced filler.

Two sessions can run concurrently by starting them on different channels —
each gets its own screen session, session directory, and IRC nick (derived
from the channel name); nothing is shared between them but the daemon.

`stop` writes the stop sentinel, waits for the driver to exit cleanly, and
copies `sessions.db`, `metrics.jsonl`, and `corvidae.log*` from `state/`
into the session's own directory — a snapshot of what the session actually
saw, independent of whatever `run.sh` does to `state/` afterward. **Stop and
collect before running probes**: `run.sh` wipes `sessions.db*` and
`corvidae.log*` at the start of every run, and anything not collected first
is gone.

Sessions land under `$BUSTER_ROOT/sessions/<UTC-ts>/`, a sibling of
`runs/`:

```
sessions/<UTC-ts>/
  session.json        # channel, nick, bot_nick, started_at, stopped_at
  transcript.log      # timestamped >>/<</-- lines, appended live
  inbox/, outbox/      # the send/reply protocol's spool — inspectable mid-session
  sessions.db, metrics.jsonl, corvidae.log*   # copied in at stop time
```

The checkout at `$BUSTER_ROOT/repo` needs the session tooling
deployed to it — same path as probes (`harness/run-remote.sh` pushes a
rev; a plain `git pull` there works too since sessions don't need
`run.sh`'s setup steps).

Adding or changing a channel's `max_context_tokens` override in
`harness/buster.yaml.in` takes effect only after `state/agent.yaml` is
re-rendered and the daemon is bounced — `chat.sh` only renders
`agent.yaml` when it's missing, so after an override change, re-render it
by hand (the same `sed` `harness/chat.sh` uses) and run
`harness/restart-daemon.sh`.

## Replaying consolidation prompts

`harness/consolidate_replay.py` re-runs the daemon's catch-up consolidation
over a message range you already recorded, so you can compare
`memory.consolidation_fork_prompt` variants against identical input. A live
session can't do that — running the second variant changes the history it
would have been scored against.

```
uv run python harness/consolidate_replay.py \
    --db harness/fixtures/s-compact-20260909.db \
    --channel 'irc:#s-compact' --range 76:163 \
    --system-prompt-file /path/to/identity-and-register.txt \
    --prompt-file prompts/memory_consolidation_fork.md \
    --trials 5 --config /path/to/buster/agent.yaml
```

The replay builds the daemon's exact request for a range that has left the
live window: the agent's rebuilt view (the summary in force, the rows after
its boundary, trimmed to the budget) under the channel's system prompt,
followed by the consolidation instruction, sent as a plain call on the
profile the consolidation stage resolves to (`llm.stages.consolidation`, else the
default chat profile, `llm.main` unless configured otherwise). It calls the same function the daemon does,
`build_catchup_segments` in
`packages/corvidae-cognition/corvidae_cognition/memory.py`, so a result here
is a result about production rather than about a lookalike that drifted.

`--range` is inclusive at both ends, matching how a `memory` row's
`msg_id_start`/`msg_id_end` read.

`--system-prompt-file` is required: the channel's resolved identity followed
by a blank line and its register (what `Agent.channel_system_prompt`
returns), because the replay has no running agent to ask. The budget
(`max_context_tokens`) and `mid_conversation_system_role` come from the
`agent:` section of `--config`.
That is a shortcut (`view_inputs_from_config`): it skips per-channel and
transport-wide entries, so a channel that overrides those in `channels:`
replays under the agent-level values. Move to resolving them through the
channel's layers when an operator needs it.

A range the daemon would split into more than one view (it spans a summary
boundary, or its rows exceed the budget) is rejected, and the error lists the
segments' id ranges; replay those ranges one at a time. That includes the
range of some legacy `standalone` records, written before catch-up was
segmented, so such a record's range can be rejected even though the daemon
wrote it as one record, and the range of a record whose span absorbed a
preceding segment with no dialog (catch-up folds that span into the next
segment's records). `--prompt-file` defaults to
`memory.consolidation_fork_prompt` from `--config`, then to
`DEFAULT_CONSOLIDATION_FORK_PROMPT` (the text in
`prompts/memory_consolidation_fork.md`), as the daemon resolves it, and
replaces that instruction for the run when given; either way the replay
appends the size sentence from `memory.entry_target_tokens` in `--config`, as the daemon does; `--trials` defaults to 1.

`--config` wants the *rendered* Buster config, not a fresh one: model,
timeout, and `extra_body` all have to match what the daemon was running, or
you are measuring a different setup. It defaults to `agent.yaml` in the
current directory, which in the repo root is the local dev config — pass the
flag explicitly rather than measuring whichever model that happens to point
at.

### The tunnel

llama-server listens on the Buster host's loopback, and your workstation may
have no route to it, so
replay needs a forward first:

```
ssh -N -L 8080:127.0.0.1:8080 "$BUSTER_HOST"
```

That makes `base_url: http://127.0.0.1:8080/v1` — what the config already
says — correct on the Mac too. Tear it down with
`ssh -O cancel -L 8080:127.0.0.1:8080 "$BUSTER_HOST"`, not by killing a process: with a
ControlMaster socket open, the forward belongs to the shared mux master, and
killing by port drops every session to that host. Without the tunnel the run
exits naming the base_url.

### Snapshotting a fixture

Point replay at a snapshot, not the live database, and take the snapshot with
`VACUUM INTO` while the daemon is still running:

```
. harness/config.local.sh
ssh "$BUSTER_HOST" \
    "sqlite3 'file:$BUSTER_ROOT/state/sessions.db?mode=ro' \
     'VACUUM INTO \"/tmp/fixture.db\";'"
scp "$BUSTER_HOST:/tmp/fixture.db" harness/fixtures/
```

`VACUUM INTO` will not overwrite, so delete the target before re-snapshotting.

Both halves matter. `cp sessions.db` gives you a file that opens cleanly and
is missing most of the history — the daemon runs in WAL mode and the main file
can lag the `-wal` by weeks. And a `mode=ro` connection needs the `-shm`
index, which it cannot create itself, so snapshotting *after* stopping the
daemon can fail outright.

### Output

Each run writes a timestamped directory under `--out` (default
`harness/replay_out`, resolved against the current directory — pass it
explicitly if you are not in the repo root):

- `input.txt` — the transcript exactly as sent
- `meta.json` — channel, the inclusive range and the resolved half-open
  bounds, raw row and dialog counts, prompt path and the sha256 of the instruction as sent (size sentence
  included, so it matches the daemon's `prompt_hash`), model, base_url
- `trials.jsonl` — one record per trial: raw output, parsed `entries` and `participants`, latency

A malformed completion is recorded as that trial's `error` and the run
continues, since a model emitting unparseable JSON is a result. An unreachable
server aborts the whole run, since it is not.

Nothing here scores anything. The point is to put N replies to identical
input side by side so a reader can judge whether a variant covers every topic
in a heterogeneous range and attributes facts to the right one.

## Measuring cache-ram swap cost

`harness/cache_swap.py` measures what it costs llama-server to swap prompts
through its host-RAM prompt cache (`--cache-ram`) on a one-slot server: the
case where a background call or a different reasoning effort takes the slot
between foreground turns, and the main window has to come back from RAM (#231).
It talks to llama-server directly, with synthetic filler prompts, so the
numbers belong to the server, the model and the hardware, not to corvidae.

```
uv run python -m harness.cache_swap --base-url http://127.0.0.1:8080 \
    --model swift-1.5 --out ~/cache-swap-$(date -u +%Y%m%dT%H%M%SZ)
```

It needs the llama-server **router** (it reads the model's launch args from
`GET /models` and resets the cache with `/models/unload` and `/models/load`),
a single slot (`parallel = 1`; it refuses otherwise), and nothing else using
that model while it runs. Stop the agent first. Each unit unloads and reloads
the model, so the cache starts empty every time.

The units:

| Group | Measures |
|---|---|
| `r1-standalone` | Restore cost in both directions, per size, when a ~4k background-shaped prompt held the slot, against a cold prefill |
| `r1-effort` | The same when the other prompt is the same window at `reasoning_effort: medium`. At the largest size this answers whether two near-full windows both fit |
| `r2` | Residency: how many prompts of each size stay cached, bounds on the entry size, and the `cache-ram` needed to keep two resident |
| `r3` | Catch-up at 64k: restore a window 1, 5 or 20 turns behind and prefill the new turns |
| `r4` | The first switch into a freshly compacted 128k window (40% retained) |

`--sizes` (default `16384,65536,131072,160000`) sets the R1/R2 prompt sizes.
`--units` runs a subset, e.g. `--units r1-effort,r2` after changing
`cache-ram` (into a new `--out`: a run overwrites the files in its
directory). `--kib-per-token` (default 120) only sizes R2's fill: the fill
must evict at least once for R2 to find the limit, and the report says when
it didn't.

The full set takes about two hours on sagan. Output in `--out`:

- `run.json`: `/props`, the router's `/models` entry (launch args), the
  parsed `cache_ram_mib`, build and model.
- `requests.jsonl`: one row per request, appended as each finishes, with its
  source per key. From the server's `usage`: `prompt_tokens`, `cached_tokens`.
  From the server's `timings`: `cache_n`, `prompt_n`, `prompt_ms`,
  `predicted_ms`. Client-measured: `wall_ms`. Supplied by the caller of
  `request()`: `expected_cached` (in the restore units it is the cold run's
  `prompt_tokens`). Labels: `unit`, `label`, `effort`, `cache_prompt`.
  `derive_row` adds two derived keys: `overhead_ms` =
  `wall_ms - prompt_ms - predicted_ms`, and `hit`.
- `hit` (`derive_row`) is the threshold test `cached_tokens >= expected_cached / 2`,
  and `null` when `expected_cached` is 0. It compares two numbers on the row; it
  is not a measurement of how much of a window survived, so a row whose
  `cached_tokens` is exactly half of `expected_cached` is a hit. A claim of the
  form "the window came back from the cache" should cite `cached_tokens` against
  `prompt_tokens`, not this column.
- `report.md`: the tables. *Overhead* is wall time minus `prompt_ms` and
  decode time: the cache save and restore, plus HTTP and tokenizing. No API
  reports the save or restore directly.

## Manual state management

```
harness/snapshot.sh              # tar state/ -> snapshots/<ts>.tgz
harness/restore.sh <ts|path>     # inverse; stop buster-daemon first
harness/restart-daemon.sh        # bounce the daemon (used by the restart_recovery probe)
```

All three assume they're run on the Buster host with `$BUSTER_ROOT/repo` as
the checkout.

## Window replay

`harness/window_replay.py` (corvidae#322) reconstructs the daemon's window
as of a message id from a snapshot DB, renders the fork request through
`build_fork_prompt`, and runs it against a live server, so a prompt variant
replays on identical input (plans/forks.md 2.1).

```
harness/window_replay.py --db SNAP.db --channel irc:#s-compact \
    --message-id 163 --instruction-file FORK.md --system-prompt-file SYSTEM.md \
    [--base-url http://127.0.0.1:8080/v1 --model swift-1.5] \
    [--config agent.yaml] [--trials N] [--out DIR]
```

- Reconstruction reads the rows the daemon reads: the newest decodable
  summary at or below the message id leads, then the non-summary rows after
  its boundary, capped at the id; with no summary at or below the id, every
  non-summary row up to it (`load_window` mirrors
  `PersistenceManager.resolve_conversation` through `decodable_summaries` +
  `view_rows`).
- The cut is strict: an unknown `--message-id` fails naming the id and the
  held range (R8), where the daemon's lenient `_cut_after` (corvidae#622)
  suits range endpoints that may fall between messages.
- `pending_at_cut` feeds `build_fork_prompt` the tool calls straddling the
  cut (corvidae#185) — including a call whose result never lands in the
  window, which the fork helper's own computation misses.
- Output per run, under `--out/<UTC stamp>/`: `input.txt` the request
  exactly as sent, `meta.json` the replay point (channel, message_id, cut,
  window_len, pending_ids, prompt_path, instruction_sha256 over the
  instruction text, prompt_sha256 over the input.txt bytes, model,
  base_url), `trials.jsonl` per-trial latency and raw output.
- The client is the foreground-turn profile (`stage=None` → the chat default, as
  agent.py's `get_client()` resolves); `--base-url`/`--model` override it
  with the live-server convention cache_swap.py takes.
- Fidelity caveat (plans/forks.md 2.1, verbatim in the module docstring):
  the reconstruction assumes the window at that time equals the DB rows
  after the last summary; rows appended by `before_agent_turn` after a
  restart break byte-for-byte replay claims.
- Comparison rule (corvidae#73 K2): compare a replayed fork's prompt
  against the generating turn's prompt or the next turn's prompt, never
  against a window that ends with an assistant reply.
