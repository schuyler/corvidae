"""Terminal transport for corvidae. Requirements: this package's README.md."""

from .plugin import CLIPlugin, cli_command

__all__ = ["CLIPlugin", "cli_command"]
