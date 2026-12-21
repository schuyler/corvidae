#!/bin/bash
# SessionStart hook for Claude Code on the web.
#
# Web sessions get a fresh container with the repo cloned but no virtualenv and
# no dependencies, which makes the red/green TDD workflow in AGENTS.md
# impossible until something installs them. This does that.
#
# Local CLI sessions are skipped — they already have direnv and .envrc.
set -euo pipefail

# Only run in the remote (web) environment; local sessions manage their own venv.
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  echo "session-start: not a remote session, skipping dependency install"
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-$(pwd)}"

# Every extra: naming a subset leaves test directories failing to import, which
# reads as a broken tree rather than a missing extra (#699).
echo "session-start: installing dependencies with uv"
uv sync --all-extras

echo "session-start: dependencies ready"
