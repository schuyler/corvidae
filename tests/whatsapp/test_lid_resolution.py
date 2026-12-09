"""An @lid sender is resolved against the allowlist instead of refused (#1459).

WhatsApp hands out LIDs as sender privacy identifiers, and the allowlist holds
phone numbers, so an allowlisted person who arrived as `@lid` was refused before
any channel existed. The sidecar writes `lid-mapping-<lid>_reverse.json` at
pairing; the transport now reads it.

The risk Yvette named in the handoff is the one these tests guard: an
unresolvable LID must keep being refused. Resolution can only ever map a LID
onto a number that is already on the allowlist.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from _optional_extras import optional_extra

from corvidae.channel import ChannelRegistry
from corvidae.hooks import create_plugin_manager, hookimpl

with optional_extra("corvidae_whatsapp"):
    from corvidae_whatsapp import WhatsAppPlugin

pytestmark = pytest.mark.timeout(15)

PHONE = "14156236449"
CHAT = f"{PHONE}@s.whatsapp.net"
LID = "51913789816979@lid"


class Recorder:
    """Records what the transport hands to the agent."""

    def __init__(self) -> None:
        self.messages: list[tuple[str, str, str]] = []

    @hookimpl
    async def on_message(self, channel, sender: str, text: str, trace_id: str) -> None:
        self.messages.append((channel.id, sender, text))


async def _plugin(tmp_path: Path, *, allow=(CHAT,), auth_dir: Path | None = None):
    pm = create_plugin_manager()
    pm.register(ChannelRegistry(), name="registry")
    recorder = Recorder()
    pm.register(recorder, name="recorder")
    plugin = WhatsAppPlugin()
    pm.register(plugin, name="whatsapp")
    block = {"socket": str(tmp_path / "whatsapp.sock"), "allow": list(allow)}
    if auth_dir is not None:
        block["auth_dir"] = str(auth_dir)
    await plugin.on_init(pm=pm, config={"whatsapp": block})
    # These tests drive _on_incoming directly rather than through the socket,
    # so on_start is not run: give it the registry on_start would resolve.
    plugin._registry = pm.get_plugin("registry")
    return plugin, recorder


def _write_mapping(auth_dir: Path, lid: str, phone: str) -> None:
    auth_dir.mkdir(parents=True, exist_ok=True)
    digits = lid.split("@")[0]
    (auth_dir / f"lid-mapping-{digits}_reverse.json").write_text(
        json.dumps(phone), encoding="utf-8"
    )


def _message(sender_jid: str, *, wamid: str = "LID1", text: str = "hello") -> dict:
    return {
        "id": wamid,
        "chat_jid": sender_jid,
        "sender_jid": sender_jid,
        "from_me": False,
        "text": text,
        "ts": 1,
    }


async def test_a_lid_sender_resolves_to_an_allowlisted_number(tmp_path):
    """The reported failure: the phone number is allowed, the sender is a LID."""
    auth_dir = tmp_path / "auth"
    _write_mapping(auth_dir, LID, PHONE)
    plugin, recorder = await _plugin(tmp_path, auth_dir=auth_dir)

    await plugin._on_incoming(_message(LID))

    assert recorder.messages, "the allowlisted sender must not be refused"
    assert recorder.messages[0][2] == "hello"


async def test_the_resolution_is_logged_naming_both_sides(tmp_path, caplog):
    auth_dir = tmp_path / "auth"
    _write_mapping(auth_dir, LID, PHONE)
    plugin, _ = await _plugin(tmp_path, auth_dir=auth_dir)

    with caplog.at_level(logging.INFO, logger="corvidae.whatsapp"):
        await plugin._on_incoming(_message(LID))

    lines = [r.getMessage() for r in caplog.records]
    assert any("resolved LID" in line and PHONE in line for line in lines), lines


async def test_a_lid_that_resolves_to_a_stranger_is_still_refused(tmp_path, caplog):
    """Resolution must never widen the allowlist: the mapped number decides."""
    auth_dir = tmp_path / "auth"
    _write_mapping(auth_dir, LID, "15550001111")
    plugin, recorder = await _plugin(tmp_path, auth_dir=auth_dir)

    with caplog.at_level(logging.WARNING, logger="corvidae.whatsapp"):
        await plugin._on_incoming(_message(LID))

    assert not recorder.messages
    assert any(
        "not in whatsapp.allow" in r.getMessage() for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


async def test_an_unresolvable_lid_is_refused_with_its_own_line(tmp_path, caplog):
    """No mapping file: the default-deny holds, and the log says why."""
    plugin, recorder = await _plugin(tmp_path, auth_dir=tmp_path / "empty")

    with caplog.at_level(logging.WARNING, logger="corvidae.whatsapp"):
        await plugin._on_incoming(_message(LID))

    assert not recorder.messages
    lines = [r.getMessage() for r in caplog.records]
    assert any("not in whatsapp.allow" in line and LID in line for line in lines), lines


async def test_a_mapping_written_after_the_first_attempt_is_picked_up(tmp_path):
    """Pairing writes the mapping; a refusal must not be cached as final."""
    auth_dir = tmp_path / "auth"
    plugin, recorder = await _plugin(tmp_path, auth_dir=auth_dir)
    await plugin._on_incoming(_message(LID, wamid="LID1"))
    assert not recorder.messages

    _write_mapping(auth_dir, LID, PHONE)
    await plugin._on_incoming(_message(LID, wamid="LID2"))

    assert recorder.messages, "the second message must resolve with the new mapping"


async def test_a_phone_jid_sender_is_unchanged(tmp_path):
    """The ordinary path does not consult the mapping at all."""
    plugin, recorder = await _plugin(tmp_path, auth_dir=tmp_path / "empty")
    await plugin._on_incoming(_message(CHAT))
    assert recorder.messages


async def test_a_dictionary_mapping_is_read_too(tmp_path):
    """The sidecar's file is a string today; a dict shape must not crash it."""
    auth_dir = tmp_path / "auth"
    auth_dir.mkdir()
    (auth_dir / f"lid-mapping-{LID.split('@')[0]}_reverse.json").write_text(
        json.dumps({"jid": CHAT}), encoding="utf-8"
    )
    plugin, recorder = await _plugin(tmp_path, auth_dir=auth_dir)
    await plugin._on_incoming(_message(LID))
    assert recorder.messages


async def test_an_empty_auth_dir_is_a_config_error(tmp_path):
    plugin = WhatsAppPlugin()
    pm = create_plugin_manager()
    pm.register(ChannelRegistry(), name="registry")
    pm.register(plugin, name="whatsapp")
    with pytest.raises(ValueError, match="auth_dir"):
        await plugin.on_init(
            pm=pm,
            config={
                "whatsapp": {
                    "socket": str(tmp_path / "whatsapp.sock"),
                    "allow": [CHAT],
                    "auth_dir": "",
                }
            },
        )
