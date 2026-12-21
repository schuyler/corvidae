"""Transform hookspec examples declare named parameters (#1487).

pluggy delivers a hookspec argument only to a positional-or-keyword
parameter of that name. Measured through corvidae's own machinery on
2026-12-21: a named impl received its args; a keyword-only impl
(`*, channel, text`) raised TypeError internally, swallowed into an
empty result list; a ``**kwargs``-only impl received an empty mapping.
Docstring examples are copied by plugin authors, so no example may
carry any star parameter.

Parse limitation (documented, review pass 3): signatures must be
single-line and end with a paren-colon; a wrapped def or a return
annotation makes a def unmatchable. For transform examples the
3-example count guard turns that skip into a red test, not a silent
pass.
"""
from __future__ import annotations

import re
from pathlib import Path

HOOKS_PY = Path(__file__).resolve().parents[1] / "corvidae" / "hooks.py"
GUIDE_MD = Path(__file__).resolve().parents[1] / "docs" / "plugin-guide.md"

_SIG = r"def (\w+)\((.*?)\):"


def _starred(params_text: str) -> list[str]:
    return [p.strip() for p in params_text.split(",") if p.strip().startswith("*")]


def test_transform_examples_declare_named_params() -> None:
    text = HOOKS_PY.read_text()
    transform_found = 0
    for block in text.split("Example::")[1:]:
        body = block.split('"""', 1)[0]  # docstring text only; never code after it
        for m in re.finditer(_SIG, body):
            starred = _starred(m.group(2))
            assert not starred, (
                f"{m.group(1)} example carries {starred} — pluggy delivers "
                f"only to named positional-or-keyword params (#1487)"
            )
            if m.group(1).startswith("transform_"):
                transform_found += 1
                named = [
                    p.strip()
                    for p in m.group(2).split(",")
                    if p.strip() not in ("", "self")
                ]
                assert named, (
                    f"{m.group(1)} example declares no named params (#1487)"
                )
    assert transform_found == 3, (
        f"expected 3 transform examples in the docstrings, parsed {transform_found}"
    )


def test_plugin_guide_examples_have_no_star_params() -> None:
    text = GUIDE_MD.read_text()
    found = 0
    for m in re.finditer(_SIG, text):
        found += 1
        starred = _starred(m.group(2))
        assert not starred, (
            f"plugin-guide.md example {m.group(1)} carries {starred} "
            f"(#1487: pluggy delivers only to named params)"
        )
    assert found >= 1, "no def signatures parsed in plugin-guide.md — blind parse"
