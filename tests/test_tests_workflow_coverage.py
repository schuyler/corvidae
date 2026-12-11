"""The pairing `tests.yml` relies on: a directory the kernel job ignores for a
missing extra must have that extra installed by the job that runs it (#1300).

The kernel job installs no extras and passes `--ignore=` for every test
directory that needs one — that is the acceptance test for "corvidae works
without the extras" (#1287's neighbourhood). The `full` job is the only job
that collects those directories, so if an extra fell off its `uv sync` line the
tests would not fail: every module in the directory would skip through its
`optional_extra()` guard and the run would stay green.

Nothing asserted that pairing. The existing drift tests compare the session
hook to CI's full line and to `pyproject`, which catches a *name* disappearing
from one side of a comparison; they do not notice that the directory ignored by
one job needs the extra installed by another. This module asserts it for every
ignored directory that carries a guard, reading the extra from the same table
the skip line prints (`_optional_extras._REASONS`), so a new ignored directory
is covered the moment it is added.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from _optional_extras import _REASONS

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"


def _jobs() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _runs(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job.get("steps", []))


def _full_extras() -> set[str]:
    return set(re.findall(r"--extra\s+([A-Za-z0-9_-]+)", _runs(_jobs()["full"])))


def _kernel_ignores() -> set[str]:
    return set(re.findall(r"--ignore=([A-Za-z0-9_./-]+)", _runs(_jobs()["kernel"])))


def _guard_modules(directory: Path) -> set[str]:
    """Module names this directory's guards stand in for."""
    names: set[str] = set()
    for path in directory.rglob("*.py"):
        names.update(re.findall(
            r'(?:optional_extra|requires_extra)\("([^"]+)"\)', path.read_text(encoding="utf-8")
        ))
    return names


def _extra_for(module: str) -> str | None:
    """The extra a guarded module belongs to, as `_REASONS` states it."""
    text = _REASONS.get(module, "")
    found = re.findall(r"--extra ([A-Za-z0-9_-]+)", text)
    return found[0] if found else None


def test_the_ignored_directories_are_the_guarded_ones() -> None:
    """Guard against the sweep reading a workflow it does not understand."""
    ignores = _kernel_ignores()
    assert ignores, "the kernel job passes no --ignore=; this test would prove nothing"
    guarded = {d for d in ignores if d.startswith(("tests/", "packages/")) and _guard_modules(ROOT / d)}
    assert "tests/whatsapp" in guarded and "tests/test_webhook_notify" in guarded, (
        f"expected the two #1300 directories among the guarded ignores, got {sorted(guarded)}"
    )


def test_every_ignored_directory_has_its_extra_installed_by_the_full_job() -> None:
    """The job that runs these directories must install what they import.

    Without this, dropping `--extra whatsapp` from the full job would turn
    `tests/whatsapp/` into a directory of green skips rather than a failure.
    """
    installed = _full_extras()
    missing: dict[str, str] = {}
    for directory in sorted(_kernel_ignores()):
        path = ROOT / directory
        if not path.is_dir():
            continue
        for module in sorted(_guard_modules(path)):
            extra = _extra_for(str(module))
            if extra is None:
                # A guard for a module no table entry describes; #1297's sweep
                # is what reports that, not this test.
                continue
            if extra not in installed:
                missing.setdefault(directory, extra)
    assert not missing, (
        "the kernel job ignores these directories and CI's full job does not "
        f"install the extra they need: {missing}; their tests would skip green"
    )
