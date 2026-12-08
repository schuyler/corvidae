"""Shared fixtures for the cognition tests."""

from pathlib import Path

import pytest
from _optional_extras import _reason, extra_importable
from helpers import KERNEL_LLM_STAGES

from corvidae.llm_plugin import LLMPlugin

#: The package the `cognition` extra provides, as `tests/_optional_extras.py` names it.
MODULE = "corvidae_cognition"

#: Stages the memory plugin registers through register_llm_stages.
COGNITION_LLM_STAGES = {
    "consolidation": "chat",
    "rubric": "chat",
    "embedding": "embedding",
}


@pytest.fixture(autouse=True)
def llm_stages_registered(monkeypatch):
    """Fixtures here build an LLMPlugin and inject clients without running
    on_start, so register_llm_stages never collects its owners' stages. Seed
    them, as on_start would; a test that runs on_start replaces the table
    with what its pm collects."""
    original = LLMPlugin.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._stages = {**KERNEL_LLM_STAGES, **COGNITION_LLM_STAGES}

    monkeypatch.setattr(LLMPlugin, "__init__", init)

# Ignore the directory's modules before they are imported: they
# `from corvidae_cognition …` at column 0, so anything that waits for collection
# leaves a developer with the collection errors this exists to replace (#1353).
# `extra_importable` rather than `find_spec`, because a package that is present
# but broken must fail loudly instead of vanishing quietly.
_PRESENT = extra_importable(MODULE)

#: Collected either way, so a directory-only run has something to report and
#: exits 0 rather than 5 (#1398).
GUARD_MODULE = "test_extra_guard.py"

if not _PRESENT:
    # Ignore the directory's test modules by name rather than by glob: the guard
    # module must survive, and `*.py` would take it with the rest. The list is
    # derived from the directory at import time, not hand-maintained, so a new
    # test module needs no edit here.
    collect_ignore = sorted(
        path.name
        for path in Path(__file__).parent.glob("test_*.py")
        if path.name != GUARD_MODULE
    )


def pytest_configure(config):
    """Say why the directory collected nothing, in one actionable line.

    Written through the terminal reporter rather than raised as a config-time
    warning: a warning is invisible under --disable-warnings, and it arrives
    inside the warnings summary banner instead of as one skip-shaped line. The
    whole value here is the line being seen (#1399).
    """
    if _PRESENT:
        return
    line = _reason(MODULE)
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(line)
    else:
        # `-p no:terminal`: there is no reporter to hand the line to.
        print(line)
