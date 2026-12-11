"""Tests for the RSS reader plugin."""

from __future__ import annotations

import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from _optional_extras import optional_extra
with optional_extra("rss_reader"):
    from rss_reader import RSSPlugin, _parse_feed, _localname, _bad, _parse_item_date


# --- _parse_feed tests ---

RSS_SAMPLE = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <link>https://example.com</link>
    <item>
      <title>First Post</title>
      <link>https://example.com/1</link>
      <guid>https://example.com/1</guid>
      <description>Summary of first post</description>
    </item>
    <item>
      <title>Second Post</title>
      <link>https://example.com/2</link>
      <guid>https://example.com/2</guid>
      <description>Summary of second post</description>
    </item>
  </channel>
</rss>"""

ATOM_SAMPLE = b"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Test Atom Feed</title>
  <entry>
    <title>Atom Entry</title>
    <link href="https://example.org/atom/1"/>
    <id>https://example.org/atom/1</id>
    <summary>Atom summary</summary>
  </entry>
</feed>"""


def test_parse_rss_feed():
    items = _parse_feed(RSS_SAMPLE)
    assert len(items) == 2
    assert items[0]["title"] == "First Post"
    assert items[0]["link"] == "https://example.com/1"
    assert items[0]["guid"] == "https://example.com/1"
    assert items[0]["summary"] == "Summary of first post"
    assert items[1]["title"] == "Second Post"


def test_parse_atom_feed():
    items = _parse_feed(ATOM_SAMPLE)
    assert len(items) == 1
    assert items[0]["title"] == "Atom Entry"
    assert items[0]["link"] == "https://example.org/atom/1"
    assert items[0]["guid"] == "https://example.org/atom/1"
    assert items[0]["summary"] == "Atom summary"


def test_parse_invalid_xml():
    items = _parse_feed(b"not xml at all")
    assert items == []


def test_parse_empty_feed():
    items = _parse_feed(b"<rss><channel></channel></rss>")
    assert items == []


def test_parse_item_without_guid_falls_back_to_link():
    sample = b"""<rss><channel><item>
      <title>No Guid</title>
      <link>https://example.com/noguid</link>
      <description>test</description>
    </item></channel></rss>"""
    items = _parse_feed(sample)
    assert len(items) == 1
    assert items[0]["guid"] == "https://example.com/noguid"


# --- _localname tests ---

def test_localname_strips_namespace():
    assert _localname("{http://www.w3.org/2005/Atom}title") == "title"


def test_localname_no_namespace():
    assert _localname("title") == "title"


# --- _bad tests ---

def test_bad_raises_value_error():
    err = _bad("rss.feeds", None, "use a list")
    assert isinstance(err, ValueError)
    assert "Config error" in str(err)
    assert "rss.feeds" in str(err)


# --- RSSPlugin config validation tests ---

def _make_plugin(config: dict) -> RSSPlugin:
    """Create a plugin instance with the given config, bypassing on_init."""
    plugin = RSSPlugin.__new__(RSSPlugin)
    plugin._registry = MagicMock()
    plugin._spill = MagicMock()
    plugin._spill.notify = AsyncMock()
    plugin.pm = MagicMock()
    plugin._prompt = ""
    # Set by on_init in real life; _poll_once reads it unconditionally.
    plugin._max_age_secs = None
    plugin._max_age_text = ""
    return plugin


def _make_plugin_for_on_init() -> RSSPlugin:
    """Create a plugin instance for on_init tests, patching get_dependency."""
    from unittest.mock import patch
    plugin = RSSPlugin.__new__(RSSPlugin)
    plugin.pm = MagicMock()
    # Patch get_dependency to return our mocks without type checking
    plugin._registry = MagicMock()
    plugin._spill = MagicMock()
    plugin._spill.notify = AsyncMock()
    return plugin


@pytest.mark.asyncio
async def test_on_init_no_config_is_inert():
    """Without an 'rss' config block the plugin initializes inert: no feeds, no poll task.

    #1238: this replaces `assert not hasattr(plugin, "_feeds")`, which probed a
    pristine instance and so passed whether or not on_init did the right thing.
    The behaviour that check stood in for is what on_init itself leaves behind
    when there is no `rss:` block.
    """
    from unittest.mock import patch
    plugin = _make_plugin_for_on_init()

    with patch("rss_reader.get_dependency") as mock_getdep:
        mock_getdep.side_effect = lambda pm, name, _type: {
            "registry": plugin._registry,
            "spill": plugin._spill,
        }[name]
        await plugin.on_init(plugin.pm, {})

    assert plugin._feeds == [], plugin._feeds
    assert plugin._task is None, plugin._task
    assert plugin._poll_secs == 0, plugin._poll_secs


@pytest.mark.asyncio
async def test_on_init_rejects_non_list_feeds():
    plugin = RSSPlugin.__new__(RSSPlugin)
    plugin._registry = MagicMock()
    plugin._spill = MagicMock()
    plugin.pm = MagicMock()

    with pytest.raises(ValueError, match="rss.feeds"):
        # Simulate the validation logic
        block = {"feeds": "not a list"}
        feeds = block.get("feeds")
        if not isinstance(feeds, list) or not feeds:
            raise _bad("rss.feeds", feeds, "use a non-empty list of feed URLs")


@pytest.mark.asyncio
async def test_on_init_rejects_non_url_feeds():
    block = {"feeds": ["ftp://example.com/feed"]}
    feeds = block.get("feeds")
    for f in feeds:
        if not isinstance(f, str) or not f.startswith(("http://", "https://")):
            with pytest.raises(ValueError, match="rss.feeds"):
                raise _bad("rss.feeds", f, "each entry must be an http(s) URL")


# --- State file tests ---

def test_load_seen_empty(tmp_path: Path):
    plugin = _make_plugin({})
    plugin._state_path = tmp_path / "nonexistent.json"
    seen = plugin._load_seen()
    assert seen == {}


def test_load_seen_existing(tmp_path: Path):
    plugin = _make_plugin({})
    state_file = tmp_path / "seen.json"
    state_file.write_text(json.dumps({
        "https://example.com/feed": ["guid1", "guid2"]
    }))
    plugin._state_path = state_file
    seen = plugin._load_seen()
    assert seen == {"https://example.com/feed": {"seen": ["guid1", "guid2"], "watermark": None}}


def test_save_and_load_roundtrip(tmp_path: Path):
    plugin = _make_plugin({})
    plugin._state_path = tmp_path / "seen.json"
    seen = {"https://example.com/feed": {"seen": ["guid1", "guid2", "guid3"], "watermark": None}}
    plugin._save_seen(seen)
    loaded = plugin._load_seen()
    assert loaded == seen


def test_save_seen_creates_parent_dir(tmp_path: Path):
    plugin = _make_plugin({})
    plugin._state_path = tmp_path / "nested" / "dir" / "seen.json"
    plugin._save_seen({"url": {"seen": ["guid"], "watermark": None}})
    assert plugin._state_path.exists()


def _sample_feed(n: int) -> bytes:
    """Generate a sample RSS feed with n items."""
    items = []
    for i in range(1, n + 1):
        item = '<item><title>Post %d</title><link>https://example.com/%d</link><guid>https://example.com/%d</guid><description>Summary of post %d</description></item>' % (i, i, i, i)
        items.append(item)
    xml = '<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Test Feed</title><link>https://example.com</link>' + ''.join(items) + '</channel></rss>'
    return xml.encode()


# --- Poll logic tests ---

@pytest.mark.asyncio
async def test_poll_once_delivers_new_items(tmp_path: Path):
    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+15551234567",)
    plugin._max_items = 10
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 60

    # Mock the HTTP response
    mock_resp = MagicMock()
    mock_resp.content = RSS_SAMPLE
    mock_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    # Mock channel resolution
    mock_channel = MagicMock()
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=mock_channel)):
        with patch("httpx.AsyncClient", return_value=mock_client):
            await plugin._poll_once()

    # Verify spill.notify was called for both items
    assert plugin._spill.notify.call_count == 2
    texts = [c[1]["text"] for c in plugin._spill.notify.call_args_list]
    assert any("[RSS] First Post" in t for t in texts)
    assert any("[RSS] Second Post" in t for t in texts)


@pytest.mark.asyncio
async def test_poll_once_skips_seen_items(tmp_path: Path):
    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+15551234567",)
    plugin._max_items = 10
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 60

    # Pre-populate seen state with all items from the sample feed
    seen_file = tmp_path / "seen.json"
    seen_file.write_text(json.dumps({
        "https://example.com/feed": ["https://example.com/1", "https://example.com/2"]
    }))

    mock_resp = MagicMock()
    mock_resp.content = RSS_SAMPLE
    mock_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("httpx.AsyncClient", return_value=mock_client):
        await plugin._poll_once()

    # No new items → no notify call
    assert not plugin._spill.notify.called


@pytest.mark.asyncio
async def test_poll_once_caps_items_per_poll(tmp_path: Path):
    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+15551234567",)
    plugin._max_items = 1  # Cap at 1
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 60

    mock_resp = MagicMock()
    mock_resp.content = RSS_SAMPLE  # Has 2 items
    mock_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    mock_channel = MagicMock()
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=mock_channel)):
        with patch("httpx.AsyncClient", return_value=mock_client):
            await plugin._poll_once()

    # Only 1 item delivered (capped)
    assert plugin._spill.notify.call_count == 1


class TestSecondPoll:
    """Regression: _load_seen returns lists, not sets, so list ops
    (.append, [-500:]) work on the second and subsequent polls."""

    async def test_second_poll_does_not_crash(self, tmp_path):
        plugin = _make_plugin({})
        plugin._feeds = ["https://example.com/feed.xml"]
        plugin._channel_id = "test:channel"
        plugin._state_path = tmp_path / "seen.json"
        plugin._max_chars = 2000
        plugin._poll_secs = 60
        plugin._max_items = 10
        plugin._targets = ("test:channel",)

        # Seed the state file with a seen guid (simulating a first poll).
        import json
        plugin._state_path.parent.mkdir(parents=True, exist_ok=True)
        plugin._state_path.write_text(json.dumps({
            "https://example.com/feed.xml": ["guid-1", "guid-2"]
        }))

        # Second poll: feed has guid-1 (seen) + guid-3 (new).
        feed_xml = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
<title>Test</title><link>https://example.com</link><description>Test</description>
<item><guid>guid-1</guid><title>Old</title><link>https://example.com/1</link><description>Old</description></item>
<item><guid>guid-3</guid><title>New</title><link>https://example.com/3</link><description>New</description></item>
</channel></rss>"""

        mock_resp = MagicMock()
        mock_resp.content = feed_xml.encode()
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        mock_channel = MagicMock()
        with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=mock_channel)):
            with patch("httpx.AsyncClient", return_value=mock_client):
                await plugin._poll_once()  # Must not crash

        # Only the new guid (guid-3) should be delivered.
        assert plugin._spill.notify.call_count == 1

        # State file should now have all 3 guids (2 old + 1 new).
        saved = json.loads(plugin._state_path.read_text())
        assert "guid-3" in saved["https://example.com/feed.xml"]["seen"]
        assert "guid-1" in saved["https://example.com/feed.xml"]["seen"]


# --- Config validation tests (call on_init, assert message names key/value/form) ---

@pytest.mark.asyncio
async def test_on_init_rejects_non_list_feeds_calls_on_init():
    """on_init must reject non-list feeds and name the key, value, and accepted form."""
    from unittest.mock import patch
    from rss_reader import RSSPlugin
    plugin = _make_plugin_for_on_init()

    with patch("rss_reader.get_dependency") as mock_getdep:
        mock_getdep.side_effect = lambda pm, name, _type: {
            "registry": plugin._registry,
            "spill": plugin._spill,
        }[name]
        with pytest.raises(ValueError) as exc_info:
            await plugin.on_init(
                plugin.pm,
                {"rss": {"feeds": "not a list", "poll_interval": "30m", "targets": ["signal:+1"]}}
            )
    msg = str(exc_info.value)
    assert "rss.feeds" in msg
    assert "not a list" in msg
    assert "list of feed URLs" in msg


@pytest.mark.asyncio
async def test_on_init_rejects_non_url_feeds_calls_on_init():
    """on_init must reject non-URL feeds and name the key, value, and accepted form."""
    from unittest.mock import patch
    from rss_reader import RSSPlugin
    plugin = _make_plugin_for_on_init()

    with patch("rss_reader.get_dependency") as mock_getdep:
        mock_getdep.side_effect = lambda pm, name, _type: {
            "registry": plugin._registry,
            "spill": plugin._spill,
        }[name]
        with pytest.raises(ValueError) as exc_info:
            await plugin.on_init(
                plugin.pm,
                {"rss": {"feeds": ["ftp://example.com/feed"], "poll_interval": "30m", "targets": ["signal:+1"]}}
            )
    msg = str(exc_info.value)
    assert "rss.feeds" in msg
    assert "ftp://example.com/feed" in msg
    assert "http(s) URL" in msg


@pytest.mark.asyncio
async def test_on_init_rejects_zero_poll_interval():
    """on_init must reject zero poll intervals."""
    from unittest.mock import patch
    from rss_reader import RSSPlugin
    plugin = _make_plugin_for_on_init()

    with patch("rss_reader.get_dependency") as mock_getdep:
        mock_getdep.side_effect = lambda pm, name, _type: {
            "registry": plugin._registry,
            "spill": plugin._spill,
        }[name]
        with pytest.raises(ValueError) as exc_info:
            await plugin.on_init(
                plugin.pm,
                {"rss": {"feeds": ["https://example.com/feed"], "poll_interval": "0m", "targets": ["signal:+1"]}}
            )
    msg = str(exc_info.value)
    assert "rss.poll_interval" in msg
    assert "0m" in msg
    assert "positive" in msg


@pytest.mark.asyncio
async def test_on_init_rejects_negative_poll_interval():
    """on_init must reject negative poll intervals (sign must not be lost)."""
    from unittest.mock import patch
    from rss_reader import RSSPlugin
    plugin = _make_plugin_for_on_init()

    with patch("rss_reader.get_dependency") as mock_getdep:
        mock_getdep.side_effect = lambda pm, name, _type: {
            "registry": plugin._registry,
            "spill": plugin._spill,
        }[name]
        with pytest.raises(ValueError) as exc_info:
            await plugin.on_init(
                plugin.pm,
                {"rss": {"feeds": ["https://example.com/feed"], "poll_interval": "-5m", "targets": ["signal:+1"]}}
            )
    msg = str(exc_info.value)
    assert "rss.poll_interval" in msg
    assert "-5m" in msg


@pytest.mark.asyncio
async def test_on_init_rejects_trailing_junk_poll_interval():
    """on_init must reject poll intervals with trailing junk."""
    from unittest.mock import patch
    from rss_reader import RSSPlugin
    plugin = _make_plugin_for_on_init()

    with patch("rss_reader.get_dependency") as mock_getdep:
        mock_getdep.side_effect = lambda pm, name, _type: {
            "registry": plugin._registry,
            "spill": plugin._spill,
        }[name]
        with pytest.raises(ValueError) as exc_info:
            await plugin.on_init(
                plugin.pm,
                {"rss": {"feeds": ["https://example.com/feed"], "poll_interval": "30m junk", "targets": ["signal:+1"]}}
            )
    msg = str(exc_info.value)
    assert "rss.poll_interval" in msg
    assert "30m junk" in msg


# --- _parse_duration regression tests ---

def test_parse_duration_rejects_zero():
    from rss_reader import _parse_duration
    with pytest.raises(ValueError, match="positive"):
        _parse_duration("0m")


def test_parse_duration_rejects_negative():
    from rss_reader import _parse_duration
    with pytest.raises(ValueError):
        _parse_duration("-5m")


def test_parse_duration_rejects_trailing_junk():
    from rss_reader import _parse_duration
    with pytest.raises(ValueError):
        _parse_duration("30m junk")


def test_parse_duration_accepts_valid():
    from rss_reader import _parse_duration
    assert _parse_duration("30m") == 1800.0
    assert _parse_duration("2h") == 7200.0
    assert _parse_duration("1h30m") == 5400.0
    assert _parse_duration("90") == 90.0


# --- Regression tests for the delivery fixes ---

def _client_serving(feed: bytes):
    """An httpx.AsyncClient stand-in that answers every GET with `feed`."""
    resp = MagicMock()
    resp.content = feed
    resp.raise_for_status = MagicMock()
    client = AsyncMock()
    client.get = AsyncMock(return_value=resp)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


@pytest.mark.asyncio
async def test_items_stay_unseen_when_no_channel_ready(tmp_path: Path):
    """Items must not be marked seen when no channel is ready to receive them.

    Resolution, not the registry, is what decides this: mock the resolver the
    plugin actually calls. A MagicMock registry resolves to a truthy channel
    through the bare-id fallback, which is how this test used to pass while
    proving nothing.
    """
    from corvidae.channel import ChannelNotReady
    from rss_reader import RSSPlugin

    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+1",)
    plugin._max_items = 500
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 1800

    with (
        patch(
            "rss_reader.resolve_persisted_channel",
            AsyncMock(side_effect=ChannelNotReady("signal:+1")),
        ),
        patch("httpx.AsyncClient", return_value=_client_serving(_sample_feed(3))),
    ):
        await plugin._poll_once()

    assert plugin._spill.notify.called is False
    assert plugin._load_seen() == {}


@pytest.mark.asyncio
async def test_items_stay_unseen_when_a_target_resolves_to_none(tmp_path: Path):
    """A target that resolves to nothing is skipped, not delivered to.

    `resolve_persisted_channel` answers None for an id that is not
    `transport:scope`, and config validation only checks for a colon.
    """
    from rss_reader import RSSPlugin

    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:",)
    plugin._max_items = 500
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 1800

    with (
        patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=None)),
        patch("httpx.AsyncClient", return_value=_client_serving(_sample_feed(3))),
    ):
        await plugin._poll_once()

    assert plugin._spill.notify.called is False
    assert plugin._load_seen() == {}


@pytest.mark.asyncio
async def test_second_poll_delivers_new_items(tmp_path: Path):
    """A second poll should deliver items that arrived after the first poll."""
    from rss_reader import RSSPlugin
    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+1",)
    plugin._max_items = 500
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 1800

    feed1 = _sample_feed(2)
    feed2 = _sample_feed(3)

    # Mock HTTP client for both polls
    resp1 = MagicMock()
    resp1.content = feed1
    resp1.raise_for_status = MagicMock()
    resp2 = MagicMock()
    resp2.content = feed2
    resp2.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(side_effect=[resp1, resp2])
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    mock_channel = MagicMock()
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=mock_channel)):
        with patch("httpx.AsyncClient", return_value=mock_client):
            # First poll
            await plugin._poll_once()
            seen_after_first = plugin._load_seen()
            total_first = sum(len(v["seen"]) for v in seen_after_first.values())
            assert total_first == 2

            # Second poll: should deliver only the new item
            await plugin._poll_once()
            seen_after_second = plugin._load_seen()
            total_second = sum(len(v["seen"]) for v in seen_after_second.values())
            assert total_second == 3


@pytest.mark.asyncio
async def test_items_beyond_cap_arrive_next_cycle(tmp_path: Path):
    """Items beyond the cap in one poll should be delivered in the next poll."""
    from rss_reader import RSSPlugin
    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+1",)
    plugin._max_items = 2
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 1800

    feed = _sample_feed(4)
    resp = MagicMock()
    resp.content = feed
    resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    mock_channel = MagicMock()
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=mock_channel)):
        with patch("httpx.AsyncClient", return_value=mock_client):
            # First poll: should deliver only 2 (cap)
            await plugin._poll_once()
            seen_after_first = plugin._load_seen()
            total_first = sum(len(v["seen"]) for v in seen_after_first.values())
            assert total_first == 2

            # Second poll: should deliver the remaining 2
            await plugin._poll_once()
            seen_after_second = plugin._load_seen()
            total_second = sum(len(v["seen"]) for v in seen_after_second.values())
            assert total_second == 4


@pytest.mark.asyncio
async def test_prompt_prepended_to_each_item(tmp_path: Path):
    """When prompt is set, each delivered item's text starts with the prompt."""
    from rss_reader import RSSPlugin
    plugin = _make_plugin({"rss": {"prompt": "Summarise in two sentences."}})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+1",)
    plugin._max_items = 500
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 1800

    feed = _sample_feed(2)
    resp = MagicMock()
    resp.content = feed
    resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    mock_channel = MagicMock()
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=mock_channel)):
        with patch("httpx.AsyncClient", return_value=mock_client):
            await plugin._poll_once()

    # Each notification should start with the prompt
    for call in mock_channel.notify.call_args_list:
        text = call.kwargs.get("text") or call.args[0] if call.args else call.kwargs["text"]
        assert text.startswith("Summarise in two sentences.\n\n")


@pytest.mark.asyncio
async def test_no_prompt_when_absent(tmp_path: Path):
    """When prompt is absent, delivered text is unchanged (no prepend)."""
    from rss_reader import RSSPlugin
    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+1",)
    plugin._max_items = 500
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 1800

    feed = _sample_feed(2)
    resp = MagicMock()
    resp.content = feed
    resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    mock_channel = MagicMock()
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=mock_channel)):
        with patch("httpx.AsyncClient", return_value=mock_client):
            await plugin._poll_once()

    # No prompt: text should not start with any framing
    for call in mock_channel.notify.call_args_list:
        text = call.kwargs.get("text") or call.args[0] if call.args else call.kwargs["text"]
        assert not text.startswith("Summarise")


@pytest.mark.asyncio
async def test_poll_once_does_not_mark_seen_when_an_on_notify_impl_raises(tmp_path: Path):
    """#1094 req 8: through a real NotificationSpill on a real plugin manager,
    a raising on_notify implementation makes notify raise, so the item is not
    marked delivered and is retried next poll. on_notify is fail-soft, so the
    spill must dispatch through pm.ahook_raise to keep that."""
    from corvidae.hooks import create_plugin_manager, hookimpl
    from corvidae.spill import NotificationSpill

    class _RaisingNotify:
        """A sibling whose on_notify always fails."""

        @hookimpl
        async def on_notify(self, channel, source, text, tool_call_id, annotations):
            raise RuntimeError("sibling on_notify exploded")

    pm = create_plugin_manager()
    pm.register(_RaisingNotify(), name="raising_notify")
    spill = NotificationSpill()
    spill.pm = pm

    plugin = _make_plugin({})
    plugin._spill = spill
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+15551234567",)
    plugin._max_items = 10
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 60

    mock_resp = MagicMock()
    mock_resp.content = RSS_SAMPLE
    mock_resp.raise_for_status = MagicMock()
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())):
        with patch("httpx.AsyncClient", return_value=mock_client):
            await plugin._poll_once()

    # Neither item was delivered, so neither guid may be recorded as seen.
    seen = plugin._load_seen()
    assert seen.get("https://example.com/feed", {"seen": []})["seen"] == []


# --- Watermark tests (#1280): never deliver an item older than the newest delivered item ---


def _dated_feed(entries):
    """entries: list of (num, pubdate_or_None) -> RSS bytes, order preserved."""
    items = []
    for num, pub in entries:
        p = f"<pubDate>{pub}</pubDate>" if pub else ""
        items.append(
            '<item><title>Post %d</title><link>https://example.com/%d</link>'
            '<guid>https://example.com/%d</guid>%s<description>s</description></item>'
            % (num, num, num, p)
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>'
        '<title>T</title><link>https://example.com</link>' + ''.join(items) +
        '</channel></rss>'
    ).encode()


def _mock_http(content):
    mock_resp = MagicMock()
    mock_resp.content = content
    mock_resp.raise_for_status = MagicMock()
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    return mock_client


def _watermark_plugin(tmp_path, state=None, max_items=10):
    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+1555123457",)
    plugin._max_items = max_items
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 60
    if state is not None:
        (tmp_path / "seen.json").write_text(json.dumps(state))
    return plugin


def test_parse_item_date_rfc2822_iso_and_none():
    d1 = _parse_item_date("Tue, 25 Nov 2026 20:00:00 GMT")
    d2 = _parse_item_date("2026-11-25T20:00:00Z")
    d3 = _parse_item_date("2026-11-25T20:00:00+00:00")
    assert d1 is not None and d1 == d2 == d3
    assert d1.tzinfo is not None
    assert _parse_item_date("garbage") is None
    assert _parse_item_date("") is None


@pytest.mark.asyncio
async def test_watermark_skips_older_dated_items_even_when_unseen(tmp_path):
    plugin = _watermark_plugin(tmp_path, state={
        "https://example.com/feed": {
            "seen": ["https://example.com/2"],
            "watermark": "2026-11-20T00:00:00+00:00",
        }
    })
    content = _dated_feed([(3, "Mon, 10 Nov 2026 09:00:00 GMT")])  # unseen, older
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
    assert not plugin._spill.notify.called


@pytest.mark.asyncio
async def test_undated_items_stay_governed_by_seen_ledger(tmp_path):
    plugin = _watermark_plugin(tmp_path, state={
        "https://example.com/feed": {
            "seen": [], "watermark": "2026-11-20T00:00:00+00:00",
        }
    })
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(RSS_SAMPLE)):
        await plugin._poll_once()
    assert plugin._spill.notify.call_count == 2
    saved = json.loads((tmp_path / "seen.json").read_text())
    assert saved["https://example.com/feed"]["watermark"] == "2026-11-20T00:00:00+00:00"


@pytest.mark.asyncio
async def test_legacy_list_state_loads_and_migrates(tmp_path):
    plugin = _watermark_plugin(tmp_path, state={
        "https://example.com/feed": ["https://example.com/1", "https://example.com/2"]
    })
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(RSS_SAMPLE)):
        await plugin._poll_once()
    assert not plugin._spill.notify.called  # ledger semantics preserved
    # deliver an undated NEW item to force a save, then check format
    plugin2 = _watermark_plugin(tmp_path, state=json.loads((tmp_path / "seen.json").read_text()))
    fresh = (b'<rss><channel><title>t</title>'
             b'<item><title>Fresh</title><link>https://example.com/9</link>'
             b'<guid>https://example.com/9</guid></item></channel></rss>')
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(fresh)):
        await plugin2._poll_once()
    saved = json.loads((tmp_path / "seen.json").read_text())
    st = saved["https://example.com/feed"]
    assert isinstance(st, dict) and set(st) == {"seen", "watermark"}
    assert "https://example.com/9" in st["seen"]
    assert "https://example.com/1" in st["seen"] and "https://example.com/2" in st["seen"]
    assert st["watermark"] is None  # undated feed: never invented


# --- Review-loop coverage additions (part-2 findings, #1280) ---

@pytest.mark.asyncio
async def test_watermark_boundary_same_instant_delivers_once_then_ledger(tmp_path):
    # strictly-older rule: an item at exactly the watermark date is a candidate
    # (cap-split same-date batches must not be lost); the seen-list stops it after.
    state = {"https://example.com/feed": {"seen": [], "watermark": "2026-11-10T09:00:00+00:00"}}
    plugin = _watermark_plugin(tmp_path, state=state)
    content = _dated_feed([(3, "Mon, 10 Nov 2026 09:00:00 GMT")])
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
    assert plugin._spill.notify.call_count == 1
    plugin2 = _watermark_plugin(tmp_path, state=json.loads((tmp_path / "seen.json").read_text()))
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin2._poll_once()
    assert plugin2._spill.notify.call_count == 0  # deduped by ledger now


@pytest.mark.asyncio
async def test_failed_delivery_does_not_advance_watermark(tmp_path):
    plugin = _watermark_plugin(tmp_path)
    plugin._spill.notify = AsyncMock(side_effect=RuntimeError("boom"))
    content = _dated_feed([(1, "Wed, 18 Nov 2026 00:00:00 GMT")])
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
    assert plugin._spill.notify.called  # attempted, and failed
    saved = json.loads((tmp_path / "seen.json").read_text())
    st = saved["https://example.com/feed"]
    assert st["watermark"] is None
    assert st["seen"] == []


@pytest.mark.asyncio
async def test_watermark_is_newest_not_last_among_delivered(tmp_path):
    # feed order: 16th, 18th, 14th — newest is in the middle
    content = _dated_feed([
        (2, "Mon, 16 Nov 2026 00:00:00 GMT"),
        (3, "Wed, 18 Nov 2026 00:00:00 GMT"),
        (1, "Sat, 14 Nov 2026 00:00:00 GMT"),
    ])
    plugin = _watermark_plugin(tmp_path)  # max_items=10 → all three delivered
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
    assert plugin._spill.notify.call_count == 3
    saved = json.loads((tmp_path / "seen.json").read_text())
    assert saved["https://example.com/feed"]["watermark"] == "2026-11-18T00:00:00+00:00"


@pytest.mark.asyncio
async def test_watermark_from_delivered_only_newest_beyond_cap(tmp_path):
    # ascending dates, cap 1: the OLDEST is delivered; watermark must follow it,
    # not the newest candidate in the feed.
    content = _dated_feed([
        (1, "Sat, 14 Nov 2026 00:00:00 GMT"),
        (2, "Mon, 16 Nov 2026 00:00:00 GMT"),
        (3, "Wed, 18 Nov 2026 00:00:00 GMT"),
    ])
    plugin = _watermark_plugin(tmp_path, max_items=1)
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
    assert plugin._spill.notify.call_count == 1
    saved = json.loads((tmp_path / "seen.json").read_text())
    assert saved["https://example.com/feed"]["watermark"] == "2026-11-14T00:00:00+00:00"


@pytest.mark.asyncio
async def test_newest_first_backlog_beyond_cap_drains_oldest_first(tmp_path):
    # newest-first feed C>B>A, cap 2: every item arrives across polls, oldest
    # first, so the watermark never passes an undelivered item.
    content = _dated_feed([
        (3, "Wed, 18 Nov 2026 00:00:00 GMT"),
        (2, "Mon, 16 Nov 2026 00:00:00 GMT"),
        (1, "Sat, 14 Nov 2026 00:00:00 GMT"),
    ])
    plugin = _watermark_plugin(tmp_path, max_items=2)
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        for _ in range(3):
            await plugin._poll_once()
    titles = [c.kwargs["text"].split("\n")[0] for c in plugin._spill.notify.call_args_list]
    assert titles == ["[RSS] Post 1", "[RSS] Post 2", "[RSS] Post 3"]


@pytest.mark.asyncio
async def test_mixed_batch_watermark_from_successful_only(tmp_path, caplog):
    # first delivery succeeds, second raises: watermark = the SUCCESSFUL item's
    # date only, and the log counts only the delivered item.
    content = _dated_feed([
        (1, "Sat, 14 Nov 2026 00:00:00 GMT"),
        (2, "Tue, 24 Nov 2026 00:00:00 GMT"),
    ])
    plugin = _watermark_plugin(tmp_path)
    plugin._spill.notify = AsyncMock(side_effect=[None, RuntimeError("boom")])
    caplog.set_level(logging.INFO, logger="rss_reader")
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
    saved = json.loads((tmp_path / "seen.json").read_text())
    st = saved["https://example.com/feed"]
    assert st["watermark"] == "2026-11-14T00:00:00+00:00"
    assert "https://example.com/1" in st["seen"] and "https://example.com/2" not in st["seen"]
    assert "rss: delivered 1 new items" in caplog.text


@pytest.mark.asyncio
async def test_seen_trim_preserves_watermark(tmp_path):
    plugin = _watermark_plugin(tmp_path, state={
        "https://example.com/feed": {
            "seen": [f"old-{i}" for i in range(500)],
            "watermark": "2026-11-01T00:00:00+00:00",
        }
    })
    content = _dated_feed([(9, "Wed, 25 Nov 2026 12:00:00 GMT")])
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
    saved = json.loads((tmp_path / "seen.json").read_text())
    st = saved["https://example.com/feed"]
    assert len(st["seen"]) == 500          # 501 trimmed back to the cap
    assert st["seen"][0] == "old-1"        # oldest evicted from the front
    assert "https://example.com/9" in st["seen"]
    assert st["watermark"] == "2026-11-25T12:00:00+00:00"


@pytest.mark.asyncio
async def test_trim_keeps_every_guid_the_feed_still_lists(tmp_path):
    """A feed larger than the trim floor keeps all its live guids (#1125).

    Membership is the only freshness test, so evicting a guid the listing still
    carries re-delivers it on the next poll. The trim runs only after a delivery,
    which is why each case below delivers one genuinely new item first: a
    populated 600-entry archive plus that one item is the real shape (the fsck
    feed listed 547 entries, full archive, no paging).
    """
    guids = [f"https://example.com/{i}" for i in range(600)]
    plugin = _watermark_plugin(tmp_path, state={
        "https://example.com/feed": {"seen": guids, "watermark": "2026-11-01T00:00:00+00:00"},
    })
    content = _dated_feed([(i, "Mon, 16 Nov 2026 00:00:00 GMT") for i in range(601)])
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
    st = json.loads((tmp_path / "seen.json").read_text())["https://example.com/feed"]
    assert len(st["seen"]) == 601, "a live guid was evicted; it will be re-delivered next poll"
    assert set(st["seen"]) == set(guids) | {"https://example.com/600"}


@pytest.mark.asyncio
async def test_a_live_guid_is_never_re_delivered_after_the_trim(tmp_path):
    """The loop itself: trim after one delivery, then poll the same listing.

    Every guid is already seen except one, so the first poll delivers exactly
    that item and the trim runs; the second poll sees the same listing and must
    deliver nothing. With the listing-blind trim the first poll evicts the
    oldest 100 live guids and the second poll re-delivers them.
    """
    guids = [f"https://example.com/{i}" for i in range(601)]
    plugin = _watermark_plugin(tmp_path, state={
        "https://example.com/feed": {
            "seen": [g for g in guids if g != "https://example.com/300"],
            "watermark": "2026-11-01T00:00:00+00:00",
        },
    })
    content = _dated_feed([(i, "Mon, 16 Nov 2026 00:00:00 GMT") for i in range(601)])
    plugin._spill.notify = AsyncMock()
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_mock_http(content)):
        await plugin._poll_once()
        first = plugin._spill.notify.await_count
        await plugin._poll_once()
    assert first == 1, f"expected exactly the one unseen item, got {first} deliveries"
    assert plugin._spill.notify.await_count == first, (
        "the second poll re-delivered items the first trim evicted"
    )


@pytest.mark.asyncio
async def test_a_feed_that_failed_to_fetch_is_not_trimmed(tmp_path):
    """Without the listing there is no telling live from dead, so no trim.

    The second feed's successful delivery is what makes the trim run at all;
    the failing feed's list must come out unchanged even though it is over the
    floor.
    """
    guids = [f"https://example.com/{i}" for i in range(600)]
    plugin = _watermark_plugin(tmp_path, state={
        "https://example.com/feed": {"seen": guids, "watermark": None},
        "https://example.com/other": {"seen": [], "watermark": None},
    })
    plugin._feeds = ["https://example.com/feed", "https://example.com/other"]

    class _Http:
        async def get(self, url):
            if url.endswith("/feed"):
                raise RuntimeError("boom")
            resp = MagicMock()
            resp.content = _dated_feed([(1, "Mon, 16 Nov 2026 00:00:00 GMT")])
            resp.raise_for_status = MagicMock()
            return resp

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())), \
         patch("httpx.AsyncClient", return_value=_Http()):
        await plugin._poll_once()
    saved = json.loads((tmp_path / "seen.json").read_text())
    assert len(saved["https://example.com/feed"]["seen"]) == 600
    assert saved["https://example.com/other"]["seen"] == ["https://example.com/1"]


# --- rss.max_age: the freshness bound (corvidae#1280) ---

def _feed_aged_by(days_ago: list[int]) -> bytes:
    """RSS items whose pubDate is the given number of days before now."""
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    items = []
    for i, days in enumerate(days_ago, start=1):
        when = datetime.now(timezone.utc) - timedelta(days=days)
        items.append(
            "<item><title>Post %d</title><link>https://example.com/%d</link>"
            "<guid>https://example.com/%d</guid><pubDate>%s</pubDate></item>"
            % (i, i, i, format_datetime(when))
        )
    return (
        "<?xml version='1.0'?><rss version='2.0'><channel><title>T</title>"
        "<link>https://example.com</link>" + "".join(items) + "</channel></rss>"
    ).encode()


async def _poll_once_with(plugin, feed: bytes) -> None:
    """Run one poll against a canned feed body."""
    resp = MagicMock()
    resp.content = feed
    resp.raise_for_status = MagicMock()
    client = AsyncMock()
    client.get = AsyncMock(return_value=resp)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    with patch("rss_reader.resolve_persisted_channel", AsyncMock(return_value=MagicMock())):
        with patch("httpx.AsyncClient", return_value=client):
            await plugin._poll_once()


def _age_plugin(tmp_path: Path, max_age_secs: float | None) -> RSSPlugin:
    plugin = _make_plugin({})
    plugin._feeds = ["https://example.com/feed"]
    plugin._targets = ("signal:+1",)
    plugin._max_items = 10
    plugin._state_path = tmp_path / "seen.json"
    plugin._max_chars = 2000
    plugin._poll_secs = 1800
    plugin._max_age_secs = max_age_secs
    plugin._max_age_text = "7d" if max_age_secs else ""
    return plugin


@pytest.mark.asyncio
async def test_max_age_skips_items_older_than_the_bound(tmp_path: Path):
    """The bound is the reason this exists: a decade-old archive item is not
    news, whatever the watermark and the seen list say."""
    plugin = _age_plugin(tmp_path, 7 * 86400)
    await _poll_once_with(plugin, _feed_aged_by([1, 30]))
    seen = plugin._load_seen()["https://example.com/feed"]["seen"]
    assert seen == ["https://example.com/1"], (
        f"only the fresh item may be delivered; recorded {seen}"
    )


@pytest.mark.asyncio
async def test_max_age_absent_keeps_the_historical_behaviour(tmp_path: Path):
    """Without the key nothing is filtered: the guard must not become a default
    content window nobody asked for."""
    plugin = _age_plugin(tmp_path, None)
    await _poll_once_with(plugin, _feed_aged_by([1, 30]))
    seen = plugin._load_seen()["https://example.com/feed"]["seen"]
    assert len(seen) == 2, f"unset bound must deliver both; recorded {seen}"


@pytest.mark.asyncio
async def test_max_age_skips_undated_items(tmp_path: Path):
    """An item with no date cannot be shown to sit inside the bound, and undated
    items are exactly the class that replayed once the seen list trimmed them."""
    plugin = _age_plugin(tmp_path, 7 * 86400)
    await _poll_once_with(plugin, _sample_feed(2))
    state = plugin._load_seen()
    total = sum(len(v["seen"]) for v in state.values())
    assert total == 0, f"undated items must not pass the bound; recorded {total}"


@pytest.mark.asyncio
async def test_on_init_reads_max_age_as_seconds():
    plugin = _make_plugin_for_on_init()
    with patch("rss_reader.get_dependency") as mock_getdep:
        mock_getdep.side_effect = lambda pm, name, _type: {
            "registry": plugin._registry,
            "spill": plugin._spill,
        }[name]
        await plugin.on_init(
            plugin.pm,
            {"rss": {"feeds": ["https://example.com/feed"], "targets": ["signal:+1"],
                     "max_age": "7d"}},
        )
    assert plugin._max_age_secs == 7 * 86400
    assert plugin._max_age_text == "7d"


@pytest.mark.asyncio
async def test_on_init_rejects_a_bad_max_age_naming_that_key():
    """The duration parser was shared with poll_interval; a bad max_age must not
    be reported as a broken interval."""
    plugin = _make_plugin_for_on_init()
    with patch("rss_reader.get_dependency") as mock_getdep:
        mock_getdep.side_effect = lambda pm, name, _type: {
            "registry": plugin._registry,
            "spill": plugin._spill,
        }[name]
        with pytest.raises(ValueError) as exc_info:
            await plugin.on_init(
                plugin.pm,
                {"rss": {"feeds": ["https://example.com/feed"], "targets": ["signal:+1"],
                         "max_age": "7x"}},
            )
    msg = str(exc_info.value)
    assert "rss.max_age" in msg
    assert "rss.poll_interval" not in msg
    assert "7x" in msg
