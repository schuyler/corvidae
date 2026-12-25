"""Tests for corvidae.runtime — Runtime lifecycle and deep_merge utility.

All tests in this file are RED (failing) until corvidae/runtime.py is
implemented. They fail with ImportError or AttributeError, not test bugs.

Patch targets:
    corvidae.runtime.asyncio.wait_for   — shutdown timeout
    corvidae.runtime.create_plugin_manager
    corvidae.runtime.validate_dependencies
    corvidae.runtime.configure_logging
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_config(path: str, data: dict | None = None) -> None:
    """Write a minimal YAML config file to path."""
    config = data or {
        "llm": {
            "providers": {"main": {"base_url": "http://localhost:8080"}},
            "profiles": {"main": {"model": "test-model"}},
        },
    }
    with open(path, "w") as f:
        yaml.dump(config, f)


def _make_mock_pm_and_agent():
    """Return a (mock_pm, mock_agent) pair suitable for Runtime patches."""
    mock_pm = MagicMock()
    mock_pm.ahook.on_init = AsyncMock(return_value=[])
    mock_pm.ahook.on_start = AsyncMock(return_value=[])
    mock_pm.ahook.on_stop = AsyncMock(return_value=[])

    mock_agent = MagicMock()
    mock_agent.on_start = AsyncMock()
    mock_agent.on_stop = AsyncMock()
    mock_pm.get_plugin.return_value = mock_agent
    return mock_pm, mock_agent


# ---------------------------------------------------------------------------
# Section 1 — deep_merge utility
# ---------------------------------------------------------------------------


class TestDeepMerge:
    """Unit tests for the standalone deep_merge(base, overrides) function."""

    def test_dict_merge_is_recursive(self):
        """Nested dicts are merged recursively, not replaced wholesale."""
        from corvidae.runtime import deep_merge

        base = {"channels": {"irc:#lex": {"register_prompt": "old"}}}
        overrides = {"channels": {"cli:local": {}}}
        result = deep_merge(base, overrides)

        # Both keys survive; the override adds without removing the base key.
        assert "irc:#lex" in result["channels"]
        assert "cli:local" in result["channels"]

    def test_non_dict_value_replaces(self):
        """A non-dict override value replaces the base value."""
        from corvidae.runtime import deep_merge

        base = {"logging": {"file": "old.log", "level": "INFO"}}
        overrides = {"logging": {"file": "new.log"}}
        result = deep_merge(base, overrides)

        assert result["logging"]["file"] == "new.log"
        # Other keys in the nested dict are preserved.
        assert result["logging"]["level"] == "INFO"

    def test_none_override_is_skipped(self):
        """An override value of None leaves the base value unchanged."""
        from corvidae.runtime import deep_merge

        base = {"logging": {"file": "keep.log"}}
        overrides = {"logging": {"file": None}}
        result = deep_merge(base, overrides)

        # None does not delete or replace the YAML value.
        assert result["logging"]["file"] == "keep.log"

    def test_top_level_key_added_by_override(self):
        """An override key absent from base is added to the result."""
        from corvidae.runtime import deep_merge

        base = {"llm": {"main": {"model": "gpt-4"}}}
        overrides = {"channels": {"cli:local": {}}}
        result = deep_merge(base, overrides)

        assert "channels" in result
        assert result["channels"] == {"cli:local": {}}

    def test_base_unchanged_when_none_override(self):
        """deep_merge with a top-level None override preserves the base key."""
        from corvidae.runtime import deep_merge

        base = {"key": "value"}
        overrides = {"key": None}
        result = deep_merge(base, overrides)

        assert result["key"] == "value"

    def test_empty_overrides_returns_copy_of_base(self):
        """Empty overrides dict returns a result equal to base."""
        from corvidae.runtime import deep_merge

        base = {"a": 1, "b": {"c": 2}}
        result = deep_merge(base, {})

        assert result == base

    def test_original_base_not_mutated(self):
        """deep_merge must not mutate its base argument."""
        from corvidae.runtime import deep_merge

        base = {"channels": {"irc:#lex": {}}}
        original_base = {"channels": {"irc:#lex": {}}}
        deep_merge(base, {"channels": {"cli:local": {}}})

        assert base == original_base


# ---------------------------------------------------------------------------
# Section 2 — Runtime.__init__
# ---------------------------------------------------------------------------


class TestRuntimeInit:
    """Runtime constructor stores config_path and overrides correctly."""

    def test_stores_config_path_default(self):
        """Runtime() with no args defaults config_path to 'agent.yaml'."""
        from corvidae.runtime import Runtime

        rt = Runtime()
        assert rt.config_path == "agent.yaml"

    def test_stores_custom_config_path(self):
        """Runtime(config_path=...) stores the supplied path."""
        from corvidae.runtime import Runtime

        rt = Runtime(config_path="custom.yaml")
        assert rt.config_path == "custom.yaml"

    def test_overrides_default_is_empty_dict(self):
        """Runtime() with no overrides defaults to {}."""
        from corvidae.runtime import Runtime

        rt = Runtime()
        assert rt.overrides == {}

    def test_stores_overrides(self):
        """Runtime(overrides={...}) stores the supplied overrides dict."""
        from corvidae.runtime import Runtime

        overrides = {"logging": {"file": "corvidae.log"}}
        rt = Runtime(overrides=overrides)
        assert rt.overrides == overrides

    def test_pm_starts_none(self):
        """pm attribute is None before start() is called."""
        from corvidae.runtime import Runtime

        rt = Runtime()
        assert rt.pm is None

    def test_registry_starts_none(self):
        """registry attribute is None before start() is called."""
        from corvidae.runtime import Runtime

        rt = Runtime()
        assert rt.registry is None


# ---------------------------------------------------------------------------
# Section 3 — Runtime.start() lifecycle
# ---------------------------------------------------------------------------


class TestRuntimeStart:
    """Runtime.start() lifecycle: config load, merge, logging, PM creation."""

    async def test_start_loads_config_and_creates_pm(self):
        """start() should call create_plugin_manager after loading the config."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()
            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ) as mock_create, patch(
                "corvidae.runtime.validate_dependencies"
            ), patch(
                "corvidae.runtime.configure_logging"
            ):
                from corvidae.runtime import Runtime

                rt = Runtime(config_path=config_path)
                await rt.start()

                mock_create.assert_called_once()
        finally:
            os.unlink(config_path)

    async def test_start_calls_on_init_before_on_start(self):
        """start() must call pm.ahook.on_init before pm.ahook.on_start."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        call_order: list[str] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def record_on_init(**kwargs):
                call_order.append("on_init")
                return []

            async def record_on_start(**kwargs):
                call_order.append("on_start")
                return []

            mock_pm.ahook.on_init = AsyncMock(side_effect=record_on_init)
            mock_pm.ahook.on_start = AsyncMock(side_effect=record_on_start)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            assert "on_init" in call_order
            assert "on_start" in call_order
            assert call_order.index("on_init") < call_order.index("on_start")
        finally:
            os.unlink(config_path)

    async def test_start_calls_agent_on_start_after_broadcast(self):
        """start() must call agent.on_start() explicitly AFTER pm.ahook.on_start().

        Agent.on_start has no @hookimpl so it is not reached by the broadcast.
        start() must call it explicitly after the broadcast completes.
        """
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        call_order: list[str] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def record_broadcast_on_start(**kwargs):
                call_order.append("broadcast_on_start")
                return []

            async def record_agent_on_start(**kwargs):
                call_order.append("agent_on_start")

            mock_pm.ahook.on_start = AsyncMock(
                side_effect=record_broadcast_on_start
            )
            mock_agent.on_start = AsyncMock(side_effect=record_agent_on_start)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            assert "broadcast_on_start" in call_order
            assert "agent_on_start" in call_order
            assert call_order.index("broadcast_on_start") < call_order.index(
                "agent_on_start"
            ), f"agent.on_start() must come AFTER pm.ahook.on_start(); order: {call_order}"
        finally:
            os.unlink(config_path)

    async def test_start_raises_if_no_agent_plugin(self):
        """start() raises RuntimeError when no 'agent' plugin is registered."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        try:
            mock_pm = MagicMock()
            mock_pm.ahook.on_init = AsyncMock(return_value=[])
            mock_pm.ahook.on_start = AsyncMock(return_value=[])
            mock_pm.get_plugin.return_value = None  # no agent registered

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                with pytest.raises(RuntimeError, match="[Aa]gent"):
                    await rt.start()
        finally:
            os.unlink(config_path)

    async def test_start_missing_config_reports_config_error_and_exits(self, capsys):
        """A missing config prints a one-line Config error and exits non-zero."""
        from corvidae.runtime import Runtime

        rt = Runtime(config_path="nonexistent_config_that_does_not_exist.yaml")
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert "Config error:" in stderr
        assert "nonexistent_config_that_does_not_exist.yaml" in stderr

    async def test_start_malformed_config_reports_config_error_and_exits(
        self, tmp_path, capsys
    ):
        """A malformed YAML config prints a one-line Config error and exits non-zero."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "malformed.yaml"
        config_path.write_text(": invalid: yaml: [unclosed")
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert "Config error:" in stderr
        assert str(config_path) in stderr

    async def test_start_latin1_config_reports_utf8_config_error(
        self, tmp_path, capsys
    ):
        """A Latin-1 config exits 1 with a one-line Config error naming the
        cause, the byte offset, the remedy and the path (#310)."""
        from corvidae.runtime import Runtime

        # "é" in Latin-1 is the lone byte 0xE9, invalid as UTF-8.
        config_path = tmp_path / "latin1.yaml"
        config_path.write_bytes("name: caf\u00e9\n".encode("latin-1"))
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code == 1
        stderr = capsys.readouterr().err
        assert "Config error:" in stderr
        assert "not valid UTF-8" in stderr
        assert "at byte 9)" in stderr
        assert "re-save it as UTF-8" in stderr
        assert str(config_path) in stderr
        assert "Traceback" not in stderr

    async def test_start_latin1_byte_past_8k_reports_exact_offset(
        self, tmp_path, capsys
    ):
        """The reported byte offset is the file offset even past the first
        8 KiB chunk a text-mode reader would decode (#310)."""
        from corvidae.runtime import Runtime

        # 9000 ASCII bytes of valid YAML comment, then one bad byte.
        config_path = tmp_path / "late_latin1.yaml"
        config_path.write_bytes(b"# " + b"x" * 8998 + b"\n" + b"k: caf\xe9\n")
        bad_offset = config_path.read_bytes().index(b"\xe9")
        assert bad_offset > 8192
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code == 1
        stderr = capsys.readouterr().err
        assert f"at byte {bad_offset})" in stderr
        assert "re-save it as UTF-8" in stderr
        assert str(config_path) in stderr

    async def test_start_deeply_nested_config_reports_config_error(
        self, tmp_path, capsys
    ):
        """YAML nested deep enough to raise RecursionError exits 1 with a
        one-line Config error naming the path and the remedy (#310)."""
        from corvidae.runtime import Runtime

        # PyYAML raises RecursionError on this as is.
        config_path = tmp_path / "deep.yaml"
        config_path.write_text("[" * 10000)
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code == 1
        stderr = capsys.readouterr().err
        assert (
            "Config error: YAML is nested too deeply to load; "
            "reduce the nesting" in stderr
        )
        assert str(config_path) in stderr
        assert "Traceback" not in stderr

    async def test_start_non_mapping_mcp_servers_reports_config_error_and_exits(
        self, tmp_path, capsys
    ):
        """A list for mcp.servers prints a Config error naming the key (#265).

        Since #277 the validation runs in the mcp plugin's on_init (not a
        special case in step 7); this test simulates that by running the
        real validator in the on_init mock, and asserts Runtime's on_init
        catch reports the ValueError as the standard one-line error.
        """
        from corvidae.mcp_client import validate_mcp_config
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        config_path.write_text(
            "llm:\n  providers:\n    main: {base_url: http://x}\n  profiles:\n    main: {model: m}\nmcp:\n  servers: [a]\n"
        )

        async def mcp_on_init(pm, config):
            # What McpClientPlugin.on_init does with the merged config.
            validate_mcp_config(config)

        mock_pm, _ = _make_mock_pm_and_agent()
        mock_pm.ahook.on_init = AsyncMock(side_effect=mcp_on_init)
        with patch(
            "corvidae.runtime.create_plugin_manager", return_value=mock_pm
        ), patch("corvidae.runtime.validate_dependencies"), patch(
            "corvidae.runtime.configure_logging"
        ):
            rt = Runtime(config_path=str(config_path))
            with pytest.raises(SystemExit) as excinfo:
                await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert "Config error:" in stderr
        assert "mcp.servers" in stderr and "['a']" in stderr
        assert str(config_path) in stderr
        assert "Traceback" not in stderr

    async def test_start_on_init_value_error_reports_config_error_and_exits(
        self, tmp_path, capsys
    ):
        """#277: a plugin rejecting its config (ValueError from on_init) is
        a one-line Config error naming the key and the file, not a
        traceback."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        _write_config(str(config_path))

        mock_pm, _ = _make_mock_pm_and_agent()
        mock_pm.ahook.on_init = AsyncMock(
            side_effect=ValueError("discord.token is required")
        )
        with patch(
            "corvidae.runtime.create_plugin_manager", return_value=mock_pm
        ), patch("corvidae.runtime.validate_dependencies"), patch(
            "corvidae.runtime.configure_logging"
        ):
            rt = Runtime(config_path=str(config_path))
            with pytest.raises(SystemExit) as excinfo:
                await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert (
            "Config error: discord.token is required — check "
            f"{config_path}" in stderr
        )
        assert "Traceback" not in stderr

    async def test_start_on_init_non_value_error_propagates(self, tmp_path):
        """#277: only ValueError is a config rejection; a real fault in
        on_init (RuntimeError) still raises and is not reported as a
        Config error."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        _write_config(str(config_path))

        mock_pm, _ = _make_mock_pm_and_agent()
        mock_pm.ahook.on_init = AsyncMock(side_effect=RuntimeError("boom"))
        with patch(
            "corvidae.runtime.create_plugin_manager", return_value=mock_pm
        ), patch("corvidae.runtime.validate_dependencies"), patch(
            "corvidae.runtime.configure_logging"
        ), pytest.raises(RuntimeError, match="boom"):
            rt = Runtime(config_path=str(config_path))
            await rt.start()


    async def test_start_unknown_channel_key_reports_config_error_and_exits(
        self, tmp_path, capsys
    ):
        """#205 R2: an unknown key in a channels: entry stops startup with a
        one-line Config error naming channels.<id>.<key> and the file."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        config_path.write_text(
            "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
            "channels:\n  'signal:abc':\n    max_turn: 5\n"
        )
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert any(line.startswith("Config error:") for line in stderr.splitlines())
        assert "channels.signal:abc.max_turn" in stderr
        assert str(config_path) in stderr

    @pytest.mark.parametrize("key, value", [
        ("reasoning_history", "keep"),
        ("keep_thinking_in_history", "true"),
    ])
    async def test_start_accepts_retired_agent_reasoning_keys(self, tmp_path, key, value):
        """An agent: section that still sets a retired reasoning key starts."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        config_path.write_text(
            "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
            f"agent:\n  {key}: {value}\n"
        )
        mock_pm, _ = _make_mock_pm_and_agent()
        with patch(
            "corvidae.runtime.create_plugin_manager", return_value=mock_pm
        ), patch("corvidae.runtime.validate_dependencies"), patch(
            "corvidae.runtime.configure_logging"
        ):
            rt = Runtime(config_path=str(config_path))
            await rt.start()

        mock_pm.ahook.on_start.assert_awaited()

    @pytest.mark.parametrize("key", ["reasoning_history", "keep_thinking_in_history"])
    async def test_start_rejects_retired_reasoning_key_in_a_channel_entry(
        self, tmp_path, capsys, key
    ):
        """A channels: entry setting a retired reasoning key stops startup
        with the unknown-key Config error naming channels.<id>.<key>."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        config_path.write_text(
            "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
            f"channels:\n  'irc:#lex':\n    {key}: keep\n"
        )
        mock_pm, _ = _make_mock_pm_and_agent()
        with patch(
            "corvidae.runtime.create_plugin_manager", return_value=mock_pm
        ), patch("corvidae.runtime.validate_dependencies"), patch(
            "corvidae.runtime.configure_logging"
        ):
            rt = Runtime(config_path=str(config_path))
            with pytest.raises(SystemExit) as excinfo:
                await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert f"unknown key(s) channels.irc:#lex.{key} = 'keep'" in stderr
        assert str(config_path) in stderr

    async def test_start_invalid_channel_config_reports_config_error_and_exits(
        self, tmp_path, capsys
    ):
        """A rejected channels: entry (here a per-channel tools.disabled that
        is a string, #149) is a one-line Config error naming the key, the
        value and the file, not a traceback."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        config_path.write_text(
            "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
            "channels:\n  'irc:#lex':\n    tools:\n      disabled: shell\n"
        )
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert any(line.startswith("Config error:") for line in stderr.splitlines())
        assert "channels.irc:#lex.tools.disabled" in stderr
        assert "'shell'" in stderr and "list of tool names" in stderr
        assert str(config_path) in stderr

    async def test_start_sets_base_dir_from_config_path(self):
        """start() sets config['_base_dir'] to the directory of config_path."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        captured_config: list[dict] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def capture_config(**kwargs):
                # Capture the config dict passed to on_init
                captured_config.append(kwargs.get("config", {}))
                return []

            mock_pm.ahook.on_init = AsyncMock(side_effect=capture_config)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            assert len(captured_config) == 1
            config = captured_config[0]
            assert "_base_dir" in config
            assert config["_base_dir"] == Path(config_path).parent
        finally:
            os.unlink(config_path)

    async def test_base_dir_not_overrideable_via_overrides(self):
        """_base_dir in overrides does not persist — it's always set from config_path."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        captured_config: list[dict] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def capture_config(**kwargs):
                captured_config.append(kwargs.get("config", {}))
                return []

            mock_pm.ahook.on_init = AsyncMock(side_effect=capture_config)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(
                    config_path=config_path,
                    overrides={"_base_dir": Path("/should/not/survive")},
                )
                await rt.start()

            config = captured_config[0]
            # _base_dir must always be derived from config_path, never from overrides
            assert config["_base_dir"] == Path(config_path).parent
        finally:
            os.unlink(config_path)

    async def test_overrides_are_merged_into_config(self):
        """start() deep-merges overrides on top of the YAML config."""
        from corvidae.runtime import Runtime

        base_config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "gpt-4"}},
            },
            "channels": {"irc:#lex": {}},
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(base_config_data, f)
            config_path = f.name

        captured_config: list[dict] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def capture_config(**kwargs):
                captured_config.append(kwargs.get("config", {}))
                return []

            mock_pm.ahook.on_init = AsyncMock(side_effect=capture_config)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(
                    config_path=config_path,
                    overrides={"channels": {"cli:local": {}}},
                )
                await rt.start()

            config = captured_config[0]
            # Override added cli:local
            assert "cli:local" in config["channels"]
            # YAML-defined irc:#lex survived the merge
            assert "irc:#lex" in config["channels"]
        finally:
            os.unlink(config_path)

    async def test_configure_logging_called_first(self):
        """configure_logging() is called before create_plugin_manager()."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        call_order: list[str] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            def record_configure_logging(**kwargs):
                call_order.append("configure_logging")

            def record_create_pm():
                call_order.append("create_pm")
                return mock_pm

            with patch(
                "corvidae.runtime.configure_logging",
                side_effect=record_configure_logging,
            ), patch(
                "corvidae.runtime.create_plugin_manager",
                side_effect=record_create_pm,
            ), patch(
                "corvidae.runtime.validate_dependencies"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            assert "configure_logging" in call_order
            assert "create_pm" in call_order
            assert call_order.index("configure_logging") < call_order.index(
                "create_pm"
            ), f"configure_logging must be called before create_plugin_manager; order: {call_order}"
        finally:
            os.unlink(config_path)

    async def test_relative_logging_file_resolves_against_config_dir(
        self, tmp_path, monkeypatch
    ):
        """A relative logging.file path resolves against the config file's
        directory (_base_dir), not the process cwd -- the same mechanism
        MetricsJsonlPlugin already uses for daemon.metrics_jsonl.

        Regression test: previously the raw relative path was passed to
        configure_logging() unresolved, so the log file landed next to the
        process cwd instead of next to agent.yaml.
        """
        from corvidae.runtime import Runtime

        config_dir = tmp_path / "config_dir"
        config_dir.mkdir()
        config_path = config_dir / "agent.yaml"
        _write_config(
            str(config_path),
            {
                "llm": {
                    "providers": {"main": {"base_url": "http://localhost:8080"}},
                    "profiles": {"main": {"model": "test-model"}},
                },
                "logging": {"file": "corvidae.log"},
            },
        )

        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        captured_kwargs: list[dict] = []

        def record_configure_logging(**kwargs):
            captured_kwargs.append(kwargs)

        mock_pm, mock_agent = _make_mock_pm_and_agent()
        with patch(
            "corvidae.runtime.configure_logging",
            side_effect=record_configure_logging,
        ), patch(
            "corvidae.runtime.create_plugin_manager", return_value=mock_pm
        ), patch("corvidae.runtime.validate_dependencies"):
            rt = Runtime(config_path=str(config_path))
            await rt.start()

        assert len(captured_kwargs) == 1
        resolved_file = captured_kwargs[0]["file"]
        assert Path(resolved_file) == config_dir / "corvidae.log", (
            f"expected the log file resolved against the config dir "
            f"({config_dir}), got {resolved_file!r} (cwd was {elsewhere})"
        )

    async def test_start_validates_dependencies(self):
        """start() calls validate_dependencies after loading plugins."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch(
                "corvidae.runtime.validate_dependencies"
            ) as mock_validate, patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            mock_validate.assert_called_once_with(mock_pm)
        finally:
            os.unlink(config_path)

    async def test_start_registers_entry_point_plugins(self):
        """start() registers every installed corvidae entry-point plugin under its name.

        The loader (corvidae.plugin_loader) instantiates each entry point and
        registers the instance; pm.load_setuptools_entrypoints is not used.
        """
        from corvidae.runtime import Runtime
        from tests import plugin_loader_fixtures as fx
        from tests.plugin_loader_fixtures import ep, entry_points_for

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        fx.CALLS.clear()
        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ), patch(
                "corvidae.runtime.entry_points",
                side_effect=entry_points_for(ep("plain", "Plain")),
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            # The entry point was instantiated once and registered by name.
            assert fx.CALLS["Plain"] == 1
            registered = {
                call.kwargs.get("name"): call.args[0]
                for call in mock_pm.register.call_args_list
            }
            assert isinstance(registered.get("plain"), fx.Plain)
        finally:
            os.unlink(config_path)

    async def test_start_creates_channel_registry(self):
        """start() creates a ChannelRegistry and registers it with the plugin manager."""
        from corvidae.channel import ChannelRegistry
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        registered_plugins: list = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            original_register = mock_pm.register

            def capture_register(plugin, **kwargs):
                registered_plugins.append(plugin)
                return original_register(plugin, **kwargs)

            mock_pm.register = capture_register

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            # A ChannelRegistry must have been registered with the PM.
            registry_plugins = [
                p for p in registered_plugins if isinstance(p, ChannelRegistry)
            ]
            assert len(registry_plugins) == 1, (
                "start() must register exactly one ChannelRegistry with the PM"
            )
        finally:
            os.unlink(config_path)

    async def test_start_calls_load_channel_config(self):
        """start() calls load_channel_config with the merged config."""
        from corvidae.runtime import Runtime

        config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "m"}},
            },
            "channels": {"irc:#lex": {"register_prompt": "test"}},
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ), patch(
                "corvidae.runtime.load_channel_config"
            ) as mock_load_channel_config:
                rt = Runtime(config_path=config_path)
                await rt.start()

            mock_load_channel_config.assert_called_once()
            # The merged config (with channels section) must be passed as
            # the first positional argument or as 'config' keyword argument.
            call_args = mock_load_channel_config.call_args
            if call_args[0]:
                passed_config = call_args[0][0]
            else:
                passed_config = call_args[1].get("config")
            assert passed_config is not None, "load_channel_config must receive the config"
            assert "channels" in passed_config
        finally:
            os.unlink(config_path)

    async def test_start_blocks_disabled_plugins(self):
        """start() never instantiates or registers a plugin named in plugins.disabled.

        The loader leaves a disabled entry point out of its plan, so the
        plugin's constructor never runs; the others still load.
        """
        from corvidae.runtime import Runtime
        from tests import plugin_loader_fixtures as fx
        from tests.plugin_loader_fixtures import ep, entry_points_for

        config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "m"}},
            },
            "plugins": {"disabled": ["compaction"]},
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        fx.CALLS.clear()
        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ), patch(
                "corvidae.runtime.entry_points",
                side_effect=entry_points_for(ep("compaction", "Plain"), ep("other", "OtherBundled")),
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            # The disabled plugin was never constructed or registered.
            assert fx.CALLS["Plain"] == 0, "disabled plugin was instantiated"
            names = [c.kwargs.get("name") for c in mock_pm.register.call_args_list]
            assert "compaction" not in names, names
            # The enabled one loaded.
            assert fx.CALLS["OtherBundled"] == 1 and "other" in names, names
        finally:
            os.unlink(config_path)

    async def test_start_no_disabled_section_loads_every_entry_point(self):
        """start() loads every entry-point plugin when plugins.disabled is absent.

        Regression guard: nothing is left out of the plan, and the manager
        is never asked to block a name.
        """
        from corvidae.runtime import Runtime
        from tests import plugin_loader_fixtures as fx
        from tests.plugin_loader_fixtures import ep, entry_points_for

        # Config with no 'plugins' key at all
        config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "m"}},
            },
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        fx.CALLS.clear()
        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ), patch(
                "corvidae.runtime.entry_points",
                side_effect=entry_points_for(ep("plain", "Plain"), ep("other", "OtherBundled")),
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

            assert fx.CALLS["Plain"] == 1 and fx.CALLS["OtherBundled"] == 1
            mock_pm.set_blocked.assert_not_called()
        finally:
            os.unlink(config_path)


# ---------------------------------------------------------------------------
# Section 4 — Runtime.stop() graceful shutdown
# ---------------------------------------------------------------------------


class TestRuntimeStop:
    """Runtime.stop() calls agent.on_stop before pm.ahook.on_stop, with timeout."""

    async def test_stop_calls_agent_on_stop_before_broadcast(self):
        """stop() calls agent.on_stop() before pm.ahook.on_stop()."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        call_order: list[str] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def record_agent_on_stop(**kwargs):
                call_order.append("agent_on_stop")

            async def record_broadcast_on_stop(**kwargs):
                call_order.append("broadcast_on_stop")
                return []

            mock_agent.on_stop = AsyncMock(side_effect=record_agent_on_stop)
            mock_pm.ahook.on_stop = AsyncMock(side_effect=record_broadcast_on_stop)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()
                await rt.stop()

            assert "agent_on_stop" in call_order
            assert "broadcast_on_stop" in call_order
            assert call_order.index("agent_on_stop") < call_order.index(
                "broadcast_on_stop"
            ), f"agent.on_stop() must precede broadcast; order: {call_order}"
        finally:
            os.unlink(config_path)

    async def test_stop_raises_if_no_agent_registered(self):
        """stop() raises RuntimeError when no 'agent' plugin is registered."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        try:
            mock_pm, _ = _make_mock_pm_and_agent()

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()
                # Remove agent so stop() cannot find it
                mock_pm.get_plugin.return_value = None
                with pytest.raises(RuntimeError):
                    await rt.stop()
        finally:
            os.unlink(config_path)

    async def test_slow_shutdown_calls_os_exit_after_timeout(self):
        """When shutdown hangs, os._exit(1) is called after the timeout.

        Patches corvidae.runtime.asyncio.wait_for to raise TimeoutError
        immediately so the test stays fast.
        """
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def _patched_wait_for(coro, timeout):
                coro.close()  # prevent "coroutine never awaited" warning
                raise asyncio.TimeoutError()

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ), patch(
                "corvidae.runtime.asyncio.wait_for",
                side_effect=_patched_wait_for,
            ), patch(
                "os._exit"
            ) as mock_os_exit:
                rt = Runtime(config_path=config_path)
                await rt.start()
                await rt.stop()

            mock_os_exit.assert_called_once_with(1)
        finally:
            os.unlink(config_path)


# ---------------------------------------------------------------------------
# Section 5 — Runtime.run() signal handling
# ---------------------------------------------------------------------------


class TestRuntimeRun:
    """Runtime.run() calls start(), waits for signal, then stop()."""

    async def test_run_calls_start_and_stop(self):
        """run() calls start() then stop() after a SIGINT."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        call_order: list[str] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def record_broadcast_on_start(**kwargs):
                call_order.append("on_start")
                return []

            async def record_broadcast_on_stop(**kwargs):
                call_order.append("on_stop")
                return []

            mock_pm.ahook.on_start = AsyncMock(side_effect=record_broadcast_on_start)
            mock_pm.ahook.on_stop = AsyncMock(side_effect=record_broadcast_on_stop)

            loop = asyncio.get_running_loop()

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                # Schedule SIGINT after a brief delay so run() has time to start
                loop.call_later(0.05, os.kill, os.getpid(), signal.SIGINT)
                rt = Runtime(config_path=config_path)
                await rt.run()

            assert "on_start" in call_order
            assert "on_stop" in call_order
            assert call_order.index("on_start") < call_order.index("on_stop")
        finally:
            os.unlink(config_path)

    async def test_signal_during_start_still_stops_cleanly(self, caplog, capsys):
        """A SIGINT sent while start() is running (the CLI read loop does
        this when stdin is already at EOF) must reach run()'s handler, so
        startup finishes and stop() runs, instead of hitting the default
        handler mid-start."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            _write_config(f.name)
            config_path = f.name

        # Stand-in for the default handler, so a signal that arrives before
        # run() installs its own is recorded instead of interrupting pytest.
        stray: list[int] = []
        previous = signal.signal(signal.SIGINT, lambda signum, frame: stray.append(signum))
        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def signal_during_start(**kwargs):
                os.kill(os.getpid(), signal.SIGINT)
                # Stay in startup long enough for the loop to deliver the
                # signal (wakeup fd -> reader -> handler takes a few turns).
                await asyncio.sleep(0.1)
                return []

            mock_pm.ahook.on_start = AsyncMock(side_effect=signal_during_start)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                with caplog.at_level("INFO", logger="corvidae.runtime"):
                    await asyncio.wait_for(rt.run(), timeout=3)

            assert stray == []
            mock_agent.on_stop.assert_awaited_once()
            assert any(
                "waiting for startup" in r.getMessage() for r in caplog.records
            )
            # `corvidae cli` logs to a file, so the person who pressed
            # Ctrl-C only sees what reaches the terminal.
            assert "waiting for startup" in capsys.readouterr().err
        finally:
            asyncio.get_running_loop().remove_signal_handler(signal.SIGINT)
            asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM)
            signal.signal(signal.SIGINT, previous)
            os.unlink(config_path)

    async def test_sigterm_during_start_keeps_default_action(self):
        """SIGTERM keeps its default action until startup finishes, so
        `systemctl stop` during a hung startup still kills the process at
        once instead of waiting out TimeoutStopSec."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            _write_config(f.name)
            config_path = f.name

        seen: list = []
        loop = asyncio.get_running_loop()
        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def record_sigterm_disposition(**kwargs):
                seen.append(signal.getsignal(signal.SIGTERM))
                return []

            mock_pm.ahook.on_start = AsyncMock(side_effect=record_sigterm_disposition)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                loop.call_later(0.05, os.kill, os.getpid(), signal.SIGINT)
                rt = Runtime(config_path=config_path)
                await asyncio.wait_for(rt.run(), timeout=3)

            assert seen == [signal.SIG_DFL]
        finally:
            loop.remove_signal_handler(signal.SIGINT)
            loop.remove_signal_handler(signal.SIGTERM)
            os.unlink(config_path)

    async def test_double_sigint_calls_os_exit(self):
        """Second SIGINT during shutdown triggers os._exit(1) — no graceful cleanup.

        Uses event-gating to ensure agent.on_stop() blocks until the second
        signal has been sent, preventing a race where run() exits before the
        second signal fires. Polls mock_os_exit.called before unblocking to
        account for asyncio signal-handler dispatch latency.
        """
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            _write_config(f.name)
            config_path = f.name

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            # Block on_stop until the second signal has been sent.
            shutdown_started = asyncio.Event()
            shutdown_proceed = asyncio.Event()

            async def _blocking_on_stop(**kwargs):
                shutdown_started.set()
                await shutdown_proceed.wait()

            mock_agent.on_stop = AsyncMock(side_effect=_blocking_on_stop)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ), patch(
                "os._exit"
            ) as mock_os_exit:
                loop = asyncio.get_running_loop()

                async def _orchestrate():
                    os.kill(os.getpid(), signal.SIGINT)       # first signal
                    await shutdown_started.wait()              # wait for shutdown entry
                    os.kill(os.getpid(), signal.SIGINT)        # second signal while hung
                    # Signal handler fires after multiple event-loop iterations
                    # (wakeup fd -> reader callback -> _handle_signal -> call_soon).
                    # Poll until the mock records the call before unblocking run().
                    while not mock_os_exit.called:
                        await asyncio.sleep(0)
                    shutdown_proceed.set()                     # unblock so run() can exit

                loop.call_later(0.05, lambda: asyncio.ensure_future(_orchestrate()))
                rt = Runtime(config_path=config_path)
                await rt.run()

            mock_os_exit.assert_called_once_with(1)
        finally:
            os.unlink(config_path)

    async def test_sigterm_then_sigint_calls_os_exit(self):
        """SIGTERM followed by SIGINT triggers os._exit(1).

        Any second interrupt signal (regardless of type) should force-exit.
        Uses event-gating to ensure agent.on_stop() blocks until the second
        signal has been sent.
        """
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            _write_config(f.name)
            config_path = f.name

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            shutdown_started = asyncio.Event()
            shutdown_proceed = asyncio.Event()

            async def _blocking_on_stop(**kwargs):
                shutdown_started.set()
                await shutdown_proceed.wait()

            mock_agent.on_stop = AsyncMock(side_effect=_blocking_on_stop)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ), patch(
                "os._exit"
            ) as mock_os_exit:
                loop = asyncio.get_running_loop()

                async def _orchestrate():
                    os.kill(os.getpid(), signal.SIGTERM)       # first signal
                    await shutdown_started.wait()               # wait for shutdown entry
                    os.kill(os.getpid(), signal.SIGINT)         # second signal while hung
                    while not mock_os_exit.called:
                        await asyncio.sleep(0)
                    shutdown_proceed.set()                      # unblock so run() can exit

                loop.call_later(0.05, lambda: asyncio.ensure_future(_orchestrate()))
                rt = Runtime(config_path=config_path)
                await rt.run()

            mock_os_exit.assert_called_once_with(1)
        finally:
            os.unlink(config_path)


# ---------------------------------------------------------------------------
# Section 6 — Config merge semantics (integration-level)
# ---------------------------------------------------------------------------


class TestConfigMergeSemantics:
    """Verify the full merge rules from design section 4."""

    async def test_logging_file_override_replaces_yaml(self):
        """Overrides can replace a scalar in the logging section."""
        from corvidae.runtime import Runtime

        base_config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "m"}},
            },
            "logging": {"file": "original.log", "level": "DEBUG"},
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(base_config_data, f)
            config_path = f.name

        captured_config: list[dict] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def capture_config(**kwargs):
                captured_config.append(kwargs.get("config", {}))
                return []

            mock_pm.ahook.on_init = AsyncMock(side_effect=capture_config)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(
                    config_path=config_path,
                    overrides={"logging": {"file": "corvidae.log"}},
                )
                await rt.start()

            config = captured_config[0]
            # Override wins for the scalar field
            assert config["logging"]["file"] == "corvidae.log"
            # Other logging fields survive
            assert config["logging"]["level"] == "DEBUG"
        finally:
            os.unlink(config_path)

    async def test_none_override_preserves_yaml_value(self):
        """A None override does not delete the YAML-configured value."""
        from corvidae.runtime import Runtime

        base_config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "m"}},
            },
            "logging": {"file": "important.log"},
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(base_config_data, f)
            config_path = f.name

        captured_config: list[dict] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def capture_config(**kwargs):
                captured_config.append(kwargs.get("config", {}))
                return []

            mock_pm.ahook.on_init = AsyncMock(side_effect=capture_config)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(
                    config_path=config_path,
                    overrides={"logging": {"file": None}},
                )
                await rt.start()

            config = captured_config[0]
            # None override must not wipe out the YAML value
            assert config["logging"]["file"] == "important.log"
        finally:
            os.unlink(config_path)


# ---------------------------------------------------------------------------
# Section 7 — Startup plugin-set log line
# ---------------------------------------------------------------------------


def _find_plugin_log_record(caplog) -> logging.LogRecord:
    """Return the single 'plugins loaded' record captured during startup."""
    matches = [
        record
        for record in caplog.records
        if record.getMessage() == "plugins loaded"
    ]
    assert len(matches) == 1, (
        "expected exactly one 'plugins loaded' startup log record; got "
        f"{[r.getMessage() for r in caplog.records]!r}"
    )
    return matches[0]


async def _start_with_plugin_set(
    config_data: dict, loaded_names: list[str], caplog
) -> logging.LogRecord:
    """Run Runtime.start() with a PM reporting loaded_names; return the log record.

    The plugin manager is mocked, so the loaded set is whatever the test
    declares — which is what lets the typo case assert a name under
    'blocked' while the plugin it was meant to disable is still loaded.
    """
    from corvidae.runtime import Runtime

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        mock_pm, mock_agent = _make_mock_pm_and_agent()
        mock_pm.list_name_plugin.return_value = [
            (name, MagicMock()) for name in loaded_names
        ]

        with patch(
            "corvidae.runtime.create_plugin_manager", return_value=mock_pm
        ), patch("corvidae.runtime.validate_dependencies"), patch(
            "corvidae.runtime.configure_logging"
        ), patch("corvidae.runtime.entry_points", return_value=[]):
            # No entry points: the mocked pm declares the loaded set itself.
            with caplog.at_level(logging.INFO, logger="corvidae.runtime"):
                rt = Runtime(config_path=config_path)
                await rt.start()

        # Startup must have run to completion for the record to mean anything.
        mock_agent.on_start.assert_awaited_once()
        return _find_plugin_log_record(caplog)
    finally:
        os.unlink(config_path)


class TestStartupPluginSetLogging:
    """Startup logs the plugin set in effect and the configured disable list."""

    async def test_logs_loaded_plugins_and_configured_disable_list(self, caplog):
        """The startup line names every loaded plugin and the disabled config."""
        config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "m"}},
            },
            "plugins": {"disabled": ["compaction", "critique"]},
        }
        # The PM reports the set that survived blocking.
        record = await _start_with_plugin_set(
            config_data, ["registry", "memory", "agent", "llm"], caplog
        )

        assert list(record.loaded) == ["agent", "llm", "memory", "registry"], (
            f"expected the sorted loaded plugin names, got {record.loaded!r}"
        )
        assert list(record.blocked) == ["compaction", "critique"], (
            f"expected the configured plugins.disabled list, got {record.blocked!r}"
        )

    async def test_logs_empty_disable_list_when_config_omits_it(self, caplog):
        """With no plugins.disabled key the line still reports an empty list."""
        config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "m"}},
            },
        }
        record = await _start_with_plugin_set(
            config_data, ["agent", "registry"], caplog
        )

        assert list(record.loaded) == ["agent", "registry"]
        assert list(record.blocked) == []

    async def test_misspelled_disable_name_is_visible_against_loaded_set(
        self, caplog
    ):
        """A disable name matching no plugin shows up verbatim under 'blocked'.

        The plugin it was meant to disable is still present under 'loaded',
        which is what makes the typo legible rather than a silent no-op.
        Startup itself must complete normally.
        """
        config_data = {
            "llm": {
                "providers": {"main": {"base_url": "http://localhost:8080"}},
                "profiles": {"main": {"model": "m"}},
            },
            "plugins": {"disabled": ["compation"]},  # typo for "compaction"
        }
        record = await _start_with_plugin_set(
            config_data, ["agent", "compaction", "registry"], caplog
        )

        assert "compation" in record.blocked, (
            f"the operator's configured name must appear verbatim; got {record.blocked!r}"
        )
        assert "compaction" in record.loaded, (
            f"the real plugin is still loaded and must show it; got {record.loaded!r}"
        )


# ---------------------------------------------------------------------------
# Cognition entry points live in corvidae-cognition (plans/kernel-split.md)
# ---------------------------------------------------------------------------

# The plugins the cognition extra provides, by entry-point name.
_COGNITION_ENTRY_POINTS = {
    "memory", "memory_tools", "funnel", "outcome_log", "appraisal", "critique", "goals",
    "gates",
}


def test_cognition_entry_points_come_from_the_cognition_package() -> None:
    """With the extra installed, every cognition entry point names a
    ``corvidae_cognition.`` module; without it, none is registered.

    pluggy skips an entry point whose name is already registered, so a
    stale ``memory = "corvidae.memory:..."`` left in the root pyproject
    would load nothing or raise ImportError depending on distribution
    order. The value prefix is what catches it.
    """
    import importlib.metadata
    import importlib.util

    # Every cognition-named entry point from every installed distribution.
    # Not deduplicated by name: two distributions may both register
    # "memory", and a stale duplicate is exactly what this test must see.
    cognition = [
        ep for ep in importlib.metadata.entry_points(group="corvidae")
        if ep.name in _COGNITION_ENTRY_POINTS
    ]

    if importlib.util.find_spec("corvidae_cognition") is None:
        # Base install: the extra's plugins are simply absent.
        assert cognition == []
    else:
        # Each name registered exactly once, by the cognition package.
        assert sorted(ep.name for ep in cognition) == sorted(_COGNITION_ENTRY_POINTS)
        stale = [f"{ep.name} = {ep.value}" for ep in cognition
                 if not ep.value.startswith("corvidae_cognition.")]
        assert stale == [], f"entry points outside corvidae_cognition: {stale}"


# ---------------------------------------------------------------------------
# Section 8 — Kernel clock (#165)
# ---------------------------------------------------------------------------


# Plugin entry points the scheduler test switches off: channels, metrics,
# the config watcher, MCP and the cognition set. The scheduler's own chain
# (persistence, task, llm, tools, agent) stays loaded.
_SCHEDULER_TEST_DISABLED = [
    "cli", "irc", "signal", "discord", "zulip", "web", "acp", "mcp",
    "metrics", "usage_log", "metrics_jsonl", "config_watcher", "jsonl_log",
    "memory", "memory_tools", "funnel", "outcome_log", "appraisal",
    "critique", "gates", "goals",
]


class TestKernelClockRuntime:
    """Runtime builds, registers and closes the clock."""

    async def test_registers_clock(self):
        """start() registers a Clock as "clock"; the kernel objects are
        registry, clock and spill, and nothing is registered as "idle"."""
        from corvidae.clock import Clock
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        registered: dict[str, object] = {}

        try:
            mock_pm, _agent = _make_mock_pm_and_agent()

            def capture_register(plugin, name=None):
                # Keep every registration by name.
                registered[name] = plugin

            mock_pm.register = capture_register

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()
                await rt.stop()

            assert isinstance(registered.get("clock"), Clock)
            assert rt.clock is registered["clock"]
            assert {"registry", "clock", "spill"} <= set(registered)
        finally:
            os.unlink(config_path)

    async def test_registers_notification_spill(self):
        """start() registers the kernel's NotificationSpill as "spill",
        next to the clock, so no plugin can be left without it."""
        from corvidae.runtime import Runtime
        from corvidae.spill import NotificationSpill

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        registered: dict[str, object] = {}

        try:
            mock_pm, _agent = _make_mock_pm_and_agent()

            def capture_register(plugin, name=None):
                # Keep every registration by name.
                registered[name] = plugin

            mock_pm.register = capture_register

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()
                await rt.stop()

            assert isinstance(registered.get("spill"), NotificationSpill)
        finally:
            os.unlink(config_path)

    async def test_stop_closes_clock_last(self):
        """stop() runs agent.on_stop, the on_stop broadcast, then
        clock.close(), in that order."""
        from corvidae.runtime import Runtime

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            _write_config(f.name)
            config_path = f.name

        order: list[str] = []

        try:
            mock_pm, mock_agent = _make_mock_pm_and_agent()

            async def record_agent_stop(**kwargs):
                order.append("agent_on_stop")

            async def record_broadcast_stop(**kwargs):
                order.append("broadcast_on_stop")
                return []

            mock_agent.on_stop = AsyncMock(side_effect=record_agent_stop)
            mock_pm.ahook.on_stop = AsyncMock(side_effect=record_broadcast_stop)

            with patch(
                "corvidae.runtime.create_plugin_manager", return_value=mock_pm
            ), patch("corvidae.runtime.validate_dependencies"), patch(
                "corvidae.runtime.configure_logging"
            ):
                rt = Runtime(config_path=config_path)
                await rt.start()

                # Record the kernel shutdown step on the live object.
                async def record_close() -> None:
                    order.append("clock_close")

                with patch.object(rt.clock, "close", side_effect=record_close):
                    await rt.stop()

            assert order == ["agent_on_stop", "broadcast_on_stop", "clock_close"]
        finally:
            os.unlink(config_path)

    async def test_stop_completes_with_scheduler_parked_on_clock(self, tmp_path):
        """R6: with the scheduler enabled and its loop parked in clock.sleep,
        stop() returns within the test timeout, never reaches os._exit, and
        leaves the scheduler's task cleared."""
        from corvidae.clock import Clock
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        _write_config(
            str(config_path),
            {
                "llm": {
                    "providers": {"main": {"base_url": "http://127.0.0.1:1"}},
                    "profiles": {"main": {"model": "m"}},
                },
                "plugins": {"disabled": _SCHEDULER_TEST_DISABLED},
            },
        )

        rt = Runtime(config_path=str(config_path))
        parked = asyncio.Event()
        real_sleep = Clock.sleep

        async def watching_sleep(self, delay, wake=None):
            # Flag the moment the scheduler's own loop task parks on the clock.
            scheduler = rt.pm.get_plugin("scheduler")
            if scheduler is not None and asyncio.current_task() is scheduler._task:
                parked.set()
            await real_sleep(self, delay, wake)

        with patch.object(Clock, "sleep", watching_sleep), patch(
            "corvidae.runtime.configure_logging"
        ), patch("os._exit") as mock_os_exit:
            await rt.start()
            # Wait for the scheduler loop to park, then shut down around it.
            await asyncio.wait_for(parked.wait(), timeout=5)
            await rt.stop()

        mock_os_exit.assert_not_called()
        assert rt.pm.get_plugin("scheduler")._task is None

    @pytest.mark.parametrize(
        "key", ["idle_cooldown_seconds", "idle_poll_interval"]
    )
    async def test_removed_daemon_idle_key_is_config_error(
        self, tmp_path, capsys, key
    ):
        """R12: a removed daemon idle key stops startup with a one-line
        Config error naming the key and the file."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        config_path.write_text(
            "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
            f"daemon:\n  {key}: 30\n"
        )
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert any(line.startswith("Config error:") for line in stderr.splitlines())
        assert f"daemon.{key}" in stderr
        assert "delete the key" in stderr
        assert str(config_path) in stderr

    @pytest.mark.parametrize("value", ["0", "-1", "soon", "true", ".nan"])
    async def test_bad_idle_interval_is_config_error(self, tmp_path, capsys, value):
        """daemon.idle_interval rejects a non-positive or non-numeric value
        at startup, naming the key, the value and what is accepted."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        config_path.write_text(
            "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
            f"daemon:\n  idle_interval: {value}\n"
        )
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert "Config error:" in stderr
        assert "daemon.idle_interval" in stderr
        assert "got " in stderr
        assert "positive number of seconds" in stderr

    @pytest.mark.parametrize("value", ["0", "2.5", "true", "'4'"])
    async def test_bad_max_concurrent_tool_calls_is_config_error(
        self, tmp_path, capsys, value
    ):
        """daemon.max_concurrent_tool_calls rejects anything but a whole
        number of at least 1 at startup, naming the key, the value, what is
        accepted and the file."""
        from corvidae.runtime import Runtime

        config_path = tmp_path / "agent.yaml"
        config_path.write_text(
            "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
            f"daemon:\n  max_concurrent_tool_calls: {value}\n"
        )
        rt = Runtime(config_path=str(config_path))
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()

        assert excinfo.value.code != 0
        stderr = capsys.readouterr().err
        assert "Config error:" in stderr
        assert "daemon.max_concurrent_tool_calls" in stderr
        assert "got " in stderr
        assert "whole number of at least 1" in stderr
        assert str(config_path) in stderr


async def test_start_bad_call_timeout_is_config_error(tmp_path, capsys):
    """Issue #94 R6: a negative tools.call_timeout stops startup with a Config
    error naming the key, the rejected value and the file."""
    from corvidae.runtime import Runtime

    config_path = tmp_path / "agent.yaml"
    config_path.write_text(
        "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
        "tools:\n  call_timeout: -5\n"
    )
    rt = Runtime(config_path=str(config_path))
    started = False
    try:
        with pytest.raises(SystemExit) as excinfo:
            await rt.start()
            started = True
    finally:
        # If start() wrongly succeeded, don't leak the running Runtime.
        if started:
            await rt.stop()

    assert excinfo.value.code != 0
    stderr = capsys.readouterr().err
    assert "Config error:" in stderr
    assert "tools.call_timeout" in stderr
    # The rejected value as the message renders it (a bare "-5" could match
    # the temp path), and the accepted values.
    assert "got -5" in stderr
    assert "number of seconds >= 0" in stderr
    assert "0 or null disables" in stderr
    assert str(config_path) in stderr


async def test_start_bad_read_file_window_fraction_is_config_error(tmp_path, capsys):
    """#578 R9: an out-of-range tools.read_file_window_fraction stops startup
    with a Config error naming the key and the value."""
    from corvidae.runtime import Runtime

    config_path = tmp_path / "agent.yaml"
    config_path.write_text(
        "llm:\n  providers:\n    main: {base_url: 'http://127.0.0.1:1'}\n  profiles:\n    main: {model: m}\n"
        "tools:\n  read_file_window_fraction: 1.5\n"
    )

    # Startup exits before any plugin runs, so there is nothing to stop.
    with pytest.raises(SystemExit):
        await Runtime(config_path=str(config_path)).start()

    stderr = capsys.readouterr().err
    assert "Config error:" in stderr
    assert "tools.read_file_window_fraction" in stderr and "1.5" in stderr
