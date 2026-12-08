"""The directory-level extra skip in `tests/cognition/` (#1353).

These run pytest in a subprocess, because the thing under test is ordering:
the guard has to fire before the directory's modules are imported, and no
in-process call can show that.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from _optional_extras import requires_extra

REPO = Path(__file__).resolve().parents[1]
TARGET = "tests/cognition/"

#: A meta_path finder that makes `corvidae_cognition` genuinely absent, rather than
#: merely unresolvable by `find_spec` while still importable.
BLOCKER = '''
class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name == "corvidae_cognition" or name.startswith("corvidae_cognition."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


import sys

sys.meta_path.insert(0, Blocker())
'''


def _run(
    tmp_path: Path, with_blocker: bool, *extra_args: str
) -> subprocess.CompletedProcess:
    # Keep the caller's PYTHONPATH: the suite's own run sets the one the checkout
    # imports through, and replacing it would test a configuration nobody uses.
    entries = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if with_blocker:
        (tmp_path / "block_cognition.py").write_text(BLOCKER)
        entries.insert(0, str(tmp_path))
    # `-q` belongs to the terminal plugin, so a run without it must not pass it.
    quiet = [] if "no:terminal" in extra_args else ["-q"]
    return subprocess.run(
        [sys.executable, "-m", "pytest", TARGET, *quiet, "-p", "no:cacheprovider"]
        + (["-p", "block_cognition"] if with_blocker else [])
        + list(extra_args),
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(entries)},
        capture_output=True,
        text=True,
    )


def test_the_directory_imports_nothing_when_the_extra_is_absent(tmp_path):
    """One line naming the extra, no collection error, and a clean exit.

    Exit code 5 is pytest's "no tests collected", and this directory used to
    produce it without the extra because everything was ignored before import.
    #1398 replaced that with one collected, skipped guard module, so a
    directory-only run reports the absence and exits 0.
    """
    proc = _run(tmp_path, True)
    output = proc.stdout + proc.stderr

    assert "error during collection" not in output, output[-2000:]
    assert "ModuleNotFoundError" not in output, output[-2000:]
    assert "--extra cognition" in output, output[-2000:]
    assert "skipped" in output, output[-2000:]
    assert proc.returncode == 0, output[-2000:]


def test_the_line_still_prints_without_the_terminal_plugin(tmp_path):
    """`-p no:terminal` removes the reporter the line is written through, so
    the fallback has to carry it (#1399)."""
    proc = _run(tmp_path, True, "-p", "no:terminal")
    output = proc.stdout + proc.stderr

    assert "--extra cognition" in output, output[-2000:]
    assert proc.returncode == 0, output[-2000:]


def test_the_line_survives_disable_warnings(tmp_path):
    """The reason must be seen even when warnings are off (#1399).

    It used to go through `config.issue_config_time_warning`, which is silent
    under `--disable-warnings` and hides the text inside the warnings summary.
    """
    proc = _run(tmp_path, True, "--disable-warnings")
    output = proc.stdout + proc.stderr

    assert "--extra cognition" in output, output[-2000:]
    assert "warnings summary" not in output, output[-2000:]
    assert proc.returncode == 0, output[-2000:]


@requires_extra("corvidae_cognition")
def test_the_directory_collects_with_the_extra_installed(tmp_path):
    """The control: the guard must not stand in the way when the extra is there.

    `--collect-only` rather than a full run: this asserts the guard is not
    ignoring anything, and 1783 tests do not need to execute to show that.
    """
    proc = _run(tmp_path, False, "--collect-only")
    output = proc.stdout + proc.stderr

    assert "error during collection" not in output, output[-2000:]
    assert "--extra cognition" not in output, output[-2000:]
    assert "tests collected" in output, output[-2000:]
    assert proc.returncode == 0, output[-2000:]
