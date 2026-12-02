"""Shared fixtures for the cognition tests."""

from importlib.util import find_spec

import pytest
from _optional_extras import _reason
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



def pytest_collection_modifyitems(items):
    """Skip the whole directory when the `cognition` extra is not installed (#1353).

    Without this, a checkout synced without `--extra cognition` gets a collection
    error out of every module here rather than one line saying which extra is
    missing. The reason comes from the shared table, so it names the same extra the
    optional-extra guard does.
    """
    if find_spec(MODULE) is not None:
        return
    marker = pytest.mark.skip(reason=_reason(MODULE))
    for item in items:
        item.add_marker(marker)
