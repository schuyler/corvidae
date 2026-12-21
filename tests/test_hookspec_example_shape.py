"""Transform hookspec examples declare named parameters (#1487).

pluggy delivers the hookspec's arguments only to impls that declare them
by name; a ``**kwargs``-only impl receives an empty mapping, silently
(measured 2026-12-19: ``kwargs.get("channel")`` was None, and vanilla
pluggy 1.7.0 behaves the same). Docstring examples are copied by plugin
authors, so they must model the named-parameter form.
"""
from __future__ import annotations

import re
from pathlib import Path

HOOKS_PY = Path(__file__).resolve().parents[1] / "corvidae" / "hooks.py"


def test_transform_examples_declare_named_params() -> None:
    text = HOOKS_PY.read_text()
    found = 0
    for block in text.split("Example::")[1:]:
        body = block.split('"""', 1)[0]  # docstring text only; never code after it
        m = re.search(r"def (transform_\w+)\(([^)]*)\)", body)
        if m is None:
            continue
        found += 1
        named = [
            p.strip()
            for p in m.group(2).split(",")
            if p.strip() not in ("", "self") and not p.strip().startswith("*")
        ]
        assert named, (
            f"{m.group(1)} example declares no named params — "
            f"an impl copying it gets an empty mapping (#1487)"
        )
    assert found == 3, f"expected 3 transform examples in the docstrings, parsed {found}"