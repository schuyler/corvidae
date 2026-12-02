"""The directory-level extra skip (#1353)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

CONFTEST = Path(__file__).with_name("conftest.py")


def _conftest():
    """The cognition conftest as a module.

    Imported by path: `import conftest` resolves to `tests/conftest.py`, the root one.
    """
    spec = importlib.util.spec_from_file_location("cognition_conftest", CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Item:
    def __init__(self):
        self.added = []

    def add_marker(self, marker):
        self.added.append(marker)


def test_an_installed_extra_skips_nothing():
    """The hook must be a no-op where the extra is present — here, by definition."""
    assert importlib.util.find_spec("corvidae_cognition") is not None
    items = [_Item(), _Item()]
    _conftest().pytest_collection_modifyitems(items)
    assert [i.added for i in items] == [[], []]


def test_an_absent_extra_skips_every_item_with_the_shared_reason(monkeypatch):
    module = _conftest()
    monkeypatch.setattr(module, "find_spec", lambda name: None)
    items = [_Item(), _Item()]

    module.pytest_collection_modifyitems(items)

    for item in items:
        (marker,) = item.added
        assert marker.name == "skip"
        assert marker.kwargs["reason"] == module._reason("corvidae_cognition")


def test_the_reason_names_the_extra_a_developer_has_to_install():
    assert "--extra cognition" in _conftest()._reason("corvidae_cognition")
