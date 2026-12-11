"""Corvidae plugin: poll RSS/Atom feeds and deliver new items as notifications.

Fetches configured feeds on a polling interval, tracks seen items by guid/link
in a local state file, and delivers new items to target channels through the
kernel's spill service.

Config (agent.yaml)::

    rss:
      feeds:
        - https://example.com/feed.xml
        - https://example.org/atom.xml
      poll_interval: 30m
      targets:
        - signal:+15551234567
      max_items_per_poll: 10
      max_age: 7d
      state_file: state/rss/seen.json
      prompt: "Summarise each item in two sentences."

Freshness: per feed the plugin stores a *watermark* — the newest publication
date among delivered items. Items published at or before the watermark are
never delivered, even if their guid is missing from the seen list (the seen
list is capped at 500 entries per feed and trimmed from the front; without a
watermark, trimmed archive items replay forever — #1280). Items with no
publication date fall back to seen-list dedup. State per feed:
``{"seen": [...], "watermark": iso-or-null}``; a legacy bare list migrates on
the next save. Feeds that publish no publication date fall back to
``updated``/``pubdate``-less entries stay ledger-governed); an edited post can
therefore advance the watermark past its own publication date — acceptable for
archive-replay suppression, lossy for backlog delivery on rarely-edited feeds. A brand-new feed has no watermark: its first poll delivers
normally, capped by max_items_per_poll.

Each poll delivers its candidates oldest first, up to max_items_per_poll, so
items beyond the cap arrive on later polls whatever order the feed lists them
in.

Freshness bound: ``max_age`` (optional duration, e.g. ``7d``) is a hard ceiling
on an item's age. Anything published earlier than now minus the bound is never
delivered, and neither is an item whose date cannot be read — it cannot be shown
to sit inside the bound. Omitted by default, which is the historical behaviour:
deliver whatever the watermark and the seen list allow, so a newly added feed
drains its whole archive at ``max_items_per_poll`` items per cycle (measured on
a 547-entry feed: 10 per cycle, watermark marching forward one decade at a
time — corvidae#1280).

Skipped items are not recorded as seen and the watermark does not pass them, so
lowering or removing the bound re-offers them one cycle's worth at a time.

prompt (optional string) is prepended to each item's notification text,
followed by a blank line. The prompt is cut against max_payload_chars
along with the item content, so a long prompt reduces the space available
for the title, link and summary. Empty by default (no prompt).

Origin ``rss:<feed-url>`` in the cognition plugins:

- appraisal: runs stage 2, as on every origin.
- outcome_log: records the origin verbatim on its outcome-log lines.
- gates: non-``user``, so ``gate.send.quiet_origins`` can make it quiet.
- critique: judged like every main-loop turn (#1031).
- held-text store: pairs a stub with its held text by (channel, origin) and
  recognises its stubs by the ``held_stub`` annotation, so this origin is
  unaffected.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx

from corvidae.channel import (
    ChannelNotReady,
    ChannelRegistry,
    resolve_persisted_channel,
)
from corvidae.hooks import CorvidaePlugin, get_dependency, hookimpl
from corvidae.spill import NotificationSpill
from corvidae.tuning import config_value


def _parse_duration(text: str, key: str = "rss.poll_interval") -> float:
    """Parse a duration string like `30m`, `2h`, `1h30m` to seconds.

    Uses fullmatch to reject trailing junk. Rejects non-positive results.
    Follows the AGENTS.md error form: names the key, the value, and the
    accepted form — `key` is the config key being parsed, so a bad
    `rss.max_age` is reported as `rss.max_age` and not as the interval.
    """
    import re
    cleaned = str(text).strip().lower()
    # Bare numbers are seconds.
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        seconds = float(cleaned)
        if seconds <= 0:
            raise ValueError(
                f"Config error: {key} is {text!r}; "
                "must be a positive duration (e.g. 30m, 2h, 1h30m) — check agent.yaml"
            )
        return seconds
    # Compound durations: 1h30m, 2d4h, etc.
    total = 0.0
    pos = 0
    pattern = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms])")
    for match in pattern.finditer(cleaned):
        if match.start() != pos:
            break
        value = float(match.group(1))
        unit = match.group(2)
        factor = {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit]
        total += value * factor
        pos = match.end()
    if pos != len(cleaned):
        raise ValueError(
            f"Config error: {key} is {text!r}; "
            "use a duration string like 30m, 2h, 1h30m — check agent.yaml"
        )
    if total <= 0:
        raise ValueError(
            f"Config error: {key} is {text!r}; "
            "must be a positive duration (e.g. 30m, 2h, 1h30m) — check agent.yaml"
        )
    return total


def _parse_item_date(text: str) -> datetime | None:
    """Parse an RSS pubDate (RFC 2822) or Atom date (ISO 8601) to an aware UTC datetime.

    Returns None for missing, unparseable, or empty values — callers treat
    undated items as 'no date known' (seen-list governs), never as ancient.
    """
    if not text:
        return None
    cleaned = text.strip()
    try:
        dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError):
        iso = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
        try:
            dt = datetime.fromisoformat(iso)
        except ValueError:
            return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL = "30m"
DEFAULT_MAX_ITEMS = 10
DEFAULT_STATE_FILE = "state/rss/seen.json"
DEFAULT_MAX_CHARS = 2000
#: How many seen guids a feed keeps. A floor, not a cap: a guid still in the
#: feed's listing is never evicted whatever the count, because membership is the
#: only freshness test and evicting one re-delivers it on the next poll
#: (corvidae#1125).
SEEN_TRIM_FLOOR = 500


def _bad(key: str, value: object, want: str) -> ValueError:
    return ValueError(f"Config error: {key} is {value!r}; {want} — check agent.yaml")


def _parse_feed(xml_bytes: bytes) -> list[dict[str, str]]:
    """Parse RSS 2.0 or Atom feed XML into a list of {title, link, guid, summary}."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    items: list[dict[str, str]] = []

    # RSS 2.0: <rss><channel><item>...</item></channel></rss>
    # Atom: <feed><entry>...</entry></feed>
    # Namespace-agnostic: match on local names.

    for elem in root.iter():
        tag = _localname(elem.tag)
        if tag not in ("item", "entry"):
            continue
        item: dict[str, str] = {}
        for child in elem:
            # lowercased: RSS uses <pubDate>; Atom tags are already lowercase
            ctag = _localname(child.tag).lower()
            if ctag == "title":
                item["title"] = (child.text or "").strip()
            elif ctag == "link":
                # Atom <link> uses href attribute; RSS <link> uses text
                href = child.get("href", "")
                text = (child.text or "").strip()
                item["link"] = href or text
            elif ctag in ("guid", "id"):
                item["guid"] = (child.text or "").strip() or item.get("link", "")
            elif ctag == "published":
                text = (child.text or "").strip()
                if text:
                    item["published"] = text
            elif ctag in ("pubdate", "updated", "date"):
                text = (child.text or "").strip()
                if text and "published" not in item:
                    item["published"] = text
            elif ctag in ("description", "summary", "content"):
                if "summary" not in item:
                    item["summary"] = (child.text or "").strip()[:500]
        if item.get("title") or item.get("link"):
            item.setdefault("guid", item.get("link", ""))
            items.append(item)

    return items


def _localname(tag: str) -> str:
    """Strip XML namespace: '{http://...}local' -> 'local'."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


class RSSPlugin(CorvidaePlugin):
    """Polls RSS/Atom feeds and delivers new items as notifications."""

    depends_on = frozenset({"registry", "spill"})
    model_visible_annotations = frozenset({"origin"})

    @hookimpl
    async def on_init(self, pm, config: dict) -> None:
        await super().on_init(pm, config)
        self._registry = get_dependency(pm, "registry", ChannelRegistry)
        self._spill = get_dependency(pm, "spill", NotificationSpill)

        block = config.get("rss")
        if block is None:
            # No config: plugin is inert.
            self._feeds: list[str] = []
            self._poll_secs: float = 0
            self._targets: tuple[str, ...] = ()
            self._max_items: int = DEFAULT_MAX_ITEMS
            self._max_age_secs: float | None = None
            self._max_age_text: str = ""
            self._state_path: Path = Path(DEFAULT_STATE_FILE)
            self._max_chars: int = DEFAULT_MAX_CHARS
            self._prompt: str = ""
            self._task: asyncio.Task | None = None
            return

        if not isinstance(block, dict):
            raise _bad("rss", block, "it must be a mapping")

        feeds = block.get("feeds")
        if feeds is None:
            raise _bad("rss.feeds", feeds, "use a list of feed URLs")
        if not isinstance(feeds, list) or not feeds:
            raise _bad("rss.feeds", feeds, "use a non-empty list of feed URLs")
        for f in feeds:
            if not isinstance(f, str) or not f.startswith(("http://", "https://")):
                raise _bad("rss.feeds", f, "each entry must be an http(s) URL")
        self._feeds = feeds

        interval = block.get("poll_interval", DEFAULT_POLL_INTERVAL)
        if not isinstance(interval, str):
            raise _bad("rss.poll_interval", interval, "use a duration string like 30m")
        self._poll_secs = _parse_duration(interval)

        targets = block.get("targets")
        if targets is None:
            raise _bad("rss.targets", targets, "use a list of channel ids")
        if not isinstance(targets, list) or not targets:
            raise _bad("rss.targets", targets, "use a non-empty list of channel ids such as signal:+15551234567")
        for cid in targets:
            if not isinstance(cid, str) or ":" not in cid:
                raise _bad("rss.targets", cid, "use transport:scope, e.g. signal:+15551234567")
        self._targets = tuple(dict.fromkeys(targets))

        self._max_items = block.get("max_items_per_poll", DEFAULT_MAX_ITEMS)
        if not isinstance(self._max_items, int) or self._max_items < 1:
            raise _bad("rss.max_items_per_poll", self._max_items, "use a positive integer")

        # Freshness bound. Unset keeps the historical behaviour (deliver
        # everything the watermark and the seen list allow); set, it is a hard
        # ceiling on an item's age. Omitted rather than defaulted: a surprise
        # 7-day window on someone's feed reader is a silent content filter.
        max_age = block.get("max_age")
        self._max_age_secs = None
        self._max_age_text = ""
        if max_age is not None:
            if not isinstance(max_age, str):
                raise _bad("rss.max_age", max_age, "use a duration string like 7d")
            self._max_age_secs = _parse_duration(max_age, key="rss.max_age")
            self._max_age_text = max_age

        self._state_path = Path(block.get("state_file", DEFAULT_STATE_FILE))
        self._max_chars = block.get("max_payload_chars", DEFAULT_MAX_CHARS)
        if not isinstance(self._max_chars, int) or self._max_chars < 1:
            raise _bad("rss.max_payload_chars", self._max_chars, "use a positive integer")
        prompt = block.get("prompt", "")
        if not isinstance(prompt, str):
            raise _bad("rss.prompt", prompt, "use a string")
        self._prompt: str = prompt.strip()

        self._task = None

    @hookimpl
    async def on_start(self) -> None:
        if not self._feeds or self._poll_secs <= 0:
            return
        self._task = asyncio.create_task(self._poll_loop(), name="rss-poll")
        logger.info(
            "rss: polling %d feeds every %.0fs → %s",
            len(self._feeds), self._poll_secs, ", ".join(self._targets),
        )

    @hookimpl
    async def on_stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _poll_loop(self) -> None:
        while True:
            try:
                await self._poll_once()
            except Exception:
                logger.exception("rss: poll cycle failed")
            await asyncio.sleep(self._poll_secs)

    async def _poll_once(self) -> None:
        seen = self._load_seen()
        new_items: list[tuple[str, dict[str, str]]] = []
        stale_skipped = 0
        cutoff = (
            None
            if self._max_age_secs is None
            else datetime.now(timezone.utc) - timedelta(seconds=self._max_age_secs)
        )

        def past_the_bound(item_dt: datetime | None) -> bool:
            """True when this item must not be delivered under rss.max_age.

            An item with no publication date cannot be shown to sit inside the
            bound, and a bound with a hole in it is the hole the archive walked
            through: undated items are the class that replayed forever once the
            seen list trimmed them (corvidae#1280). So with a bound set, an
            undated item is not eligible.
            """
            return cutoff is not None and (item_dt is None or item_dt < cutoff)

        # Guids each fetch actually listed, per feed, for the seen-list trim
        # below. A feed missing here did not fetch, and is not trimmed: without
        # its listing a live guid is indistinguishable from a dead one.
        listed_guids: dict[str, set[str]] = {}

        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            for url in self._feeds:
                try:
                    resp = await client.get(url)
                    resp.raise_for_status()
                except Exception:
                    logger.warning("rss: fetch failed for %s", url)
                    continue
                items = _parse_feed(resp.content)
                listed_guids[url] = {i.get("guid", "") for i in items if i.get("guid")}
                state = seen.setdefault(url, {"seen": [], "watermark": None})
                wm_dt = _parse_item_date(state["watermark"] or "")
                for item in items:
                    guid = item.get("guid", "")
                    if not guid or guid in state["seen"]:
                        continue
                    item_dt = _parse_item_date(item.get("published", ""))
                    if item_dt and wm_dt and item_dt < wm_dt:
                        continue
                    if past_the_bound(item_dt):
                        stale_skipped += 1
                        continue
                    new_items.append((url, item))

        if stale_skipped:
            logger.info(
                "rss: skipped %d item(s) older than rss.max_age=%s",
                stale_skipped, self._max_age_text,
            )

        if not new_items:
            return

        # Deliver oldest first, then cap: the watermark advances to the newest
        # delivered date, so capping a newest-first feed in feed order would
        # step past the older items left over and they would never arrive.
        # Undated items sort first; the seen list, not the watermark, governs
        # them. The sort is stable, so equal dates keep feed order.
        new_items.sort(
            key=lambda c: _parse_item_date(c[1].get("published", ""))
            or datetime.min.replace(tzinfo=timezone.utc)
        )
        new_items = new_items[: self._max_items]

        # Mark only the delivered items as seen.
        channels = []
        for cid in self._targets:
            try:
                channel = await resolve_persisted_channel(self.pm, self._registry, cid)
            except ChannelNotReady:
                logger.warning("rss: skipped channel %s (not ready)", cid)
                continue
            if not channel:
                logger.warning("rss: skipped channel %s (resolved to None)", cid)
                continue
            channels.append(channel)

        if not channels:
            # No channel ready (normal at startup). Items stay unseen so
            # they are delivered on the next poll.
            return

        delivered: list[tuple[str, str, str]] = []
        for feed_url, item in new_items:
            title = item.get("title", "(untitled)")
            link = item.get("link", "")
            summary = item.get("summary", "")
            text = f"[RSS] {title}\n{link}"
            if summary:
                text += f"\n{summary}"
            prompt = self._prompt
            if prompt:
                text = f"{prompt}\n\n{text}"
            origin = f"rss:{feed_url}"
            try:
                await self._spill.notify(
                    channels, source=origin, text=text,
                    annotations={"origin": origin}, limit=self._max_chars,
                )
                delivered.append((feed_url, item.get("guid", ""), item.get("published", "")))
            except Exception as exc:
                logger.warning("rss: delivery failed for %s: %s", feed_url, exc)

        # Mark items seen and advance the watermark only after delivery succeeds.
        for url, guid, published in delivered:
            state = seen.setdefault(url, {"seen": [], "watermark": None})
            if guid:
                state["seen"].append(guid)
        for url in {u for u, _, _ in delivered}:
            state = seen[url]
            delivered_dates = [
                d for u, _, pub in delivered if u == url
                and (d := _parse_item_date(pub)) is not None
            ]
            if delivered_dates:
                new_wm = max(delivered_dates)
                cur = _parse_item_date(state["watermark"] or "")
                if cur is None or new_wm > cur:
                    state["watermark"] = new_wm.isoformat()

        # Trim seen lists to prevent unbounded growth. The watermark makes
        # eviction safe for dated items: anything older than the newest delivered
        # item is not a delivery candidate again. It is *not* safe for a guid the
        # feed still lists — membership is the only freshness test, so evicting
        # one re-delivers it next poll and the trim chases the re-delivery
        # forever (corvidae#1125). So: keep every seen guid the listing still
        # carries, and spend what is left of the floor on the ones it dropped.
        for url in seen:
            guids = seen[url]["seen"]
            listed = listed_guids.get(url)
            if listed is None or len(guids) <= SEEN_TRIM_FLOOR:
                continue
            still_listed = [g for g in guids if g in listed]
            gone = [g for g in guids if g not in listed]
            room = max(0, SEEN_TRIM_FLOOR - len(still_listed))
            keep = set(still_listed) | set(gone[len(gone) - room:] if room else [])
            # Rebuilt in the original order rather than listed-first: the list
            # is insertion-ordered and reads as history, and nothing depends on
            # the position, only on membership.
            seen[url]["seen"] = [g for g in guids if g in keep]
        self._save_seen(seen)
        logger.info("rss: delivered %d new items", len(delivered))

    def _load_seen(self) -> dict[str, dict[str, object]]:
        """Per-feed state: {"seen": [guids], "watermark": iso-or-None}.

        A legacy value that is a bare guid list migrates to the dict form
        (watermark None: no history known, seen-list governs) on the next save.
        """
        if not self._state_path.exists():
            return {}
        try:
            raw = json.loads(self._state_path.read_text())
        except (json.JSONDecodeError, OSError):
            logger.warning("rss: could not read state file %s, starting fresh", self._state_path)
            return {}
        state: dict[str, dict[str, object]] = {}
        for url, val in raw.items():
            if isinstance(val, dict):
                state[url] = {"seen": list(val.get("seen", [])), "watermark": val.get("watermark")}
            else:
                state[url] = {"seen": list(val), "watermark": None}
        return state

    def _save_seen(self, seen: dict[str, dict[str, object]]) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        raw = {
            u: {"seen": list(v["seen"]), "watermark": v.get("watermark")}
            for u, v in seen.items()
        }
        self._state_path.write_text(json.dumps(raw, indent=2))
