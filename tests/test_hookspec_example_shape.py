"""Transform hookspec examples declare named parameters (#1487).

pluggy delivers the hookspec's arguments only to impls that declare them
by name; a ``**kwargs``-only impl receives an empty mapping, silently
(measured 2026-12-19: ``kwargs.get("channel")`` was None, and vanilla
pluggy 1.7.0 behaves the same). Docstring examples are copied by plugin
authors, so they must model the named-parameter form: no ``**`` (or
``*``-named) parameter that silently drops the rest. A bare ``*``
keyword-only marker is allowed — it binds and drops nothing, since
pluggy delivers hook arguments by keyword.
"""
from __future__ import annotations

import re
from pathlib import Path

HOOKS_PY = Path(__file__).resolve().parents[1] / "corvidae" / "hooks.py"


def test_transform_examples_declare_named_params() -> None:
    text = HOOKS_PY.read_text()
    transform_found = 0
    for block in text.split("Example::")[1:]:
        body = block.split('"""', 1)[0]  # docstring text only; never code after it
        for m in re.finditer(r"def (\w+)\((.*?)\):", body):
            params = [p.strip() for p in m.group(2).split(",") if p.strip()]
            # `**kwargs` swallows the un-named spec args into an empty
            # mapping; `*args` does the same for positional reads. The bare
            # `*` marker binds nothing and drops nothing.
            starred = [p for p in params if p.startswith("*") and p != "*"]
            assert not starred, (
                f"{m.group(1)} example carries {starred} — pluggy drops the "
                f"un-named spec args into an empty mapping (#1487)"
            )
            if m.group(1).startswith("transform_"):
                transform_found += 1
                named = [p for p in params if p not in ("self", "*")]
                assert named, (
                    f"{m.group(1)} example declares no named params (#1487)"
                )
    assert transform_found == 3, (
        f"expected 3 transform examples in the docstrings, parsed {transform_found}"
    )
