"""Transform hookspec examples declare named parameters (#1487).

pluggy delivers a hookspec argument only to a positional-or-keyword
parameter of that name. Measured through corvidae's own machinery on
2026-12-21: a named impl received its args; a keyword-only impl
(`*, channel, text`) was never delivered its args — in a wrapper hook
the TypeError propagates to the caller, in a broadcast hook it is
swallowed into an empty result list; a ``**kwargs``-only impl received
an empty mapping. Docstring examples are copied by plugin authors, so
no example may carry any star parameter, and its parameter names must
match the spec's — a renamed example param stays green under a
shape-only pin while pluggy delivers None.

Parse limitation (documented, review passes 3-5): a signature whose
parameter block contains a closing paren (a comment or a call default)
truncates the capture; for transform examples the count guards turn a
skip into a red test, not a silent pass. The guide scan uses the same
non-greedy capture with DOTALL, so wrapped and annotated defs are seen.
"""
from __future__ import annotations

import re
from pathlib import Path

HOOKS_PY = Path(__file__).resolve().parents[1] / "corvidae" / "hooks.py"
GUIDE_MD = Path(__file__).resolve().parents[1] / "docs" / "plugin-guide.md"

_SIG = re.compile(r"def (\w+)\((.*?)\)", re.S)


def _params(params_text: str) -> list[str]:
    return [p.strip() for p in params_text.split(",") if p.strip()]


def _names(params_text: str) -> set[str]:
    return {p.split(":", 1)[0].strip() for p in _params(params_text)} - {"self"}


def _spec_argnames(text: str) -> dict[str, set[str]]:
    """Parse the transform hookspec defs; seed impls carry star params."""
    specs: dict[str, set[str]] = {}
    for m in re.finditer(r"async def (transform_\w+)\((.*?)\)\s*->", text, re.S):
        if "*" in m.group(2):
            continue  # in-tree seed impls (text, **kwargs), not spec defs
        specs[m.group(1)] = _names(m.group(2))
    return specs


def test_transform_examples_declare_named_params() -> None:
    text = HOOKS_PY.read_text()
    transform_found = 0
    for block in text.split("Example::")[1:]:
        body = block.split('"""', 1)[0]  # docstring text only; never code after it
        for m in _SIG.finditer(body):
            starred = [p for p in _params(m.group(2)) if p.startswith("*")]
            assert not starred, (
                f"{m.group(1)} example carries {starred} — pluggy delivers "
                f"only to named positional-or-keyword params (#1487)"
            )
            if m.group(1).startswith("transform_"):
                transform_found += 1
                assert _names(m.group(2)), (
                    f"{m.group(1)} example declares no named params (#1487)"
                )
    assert transform_found == 3, (
        f"expected 3 transform examples in the docstrings, parsed {transform_found}"
    )


def test_transform_examples_match_spec_argnames() -> None:
    text = HOOKS_PY.read_text()
    specs = _spec_argnames(text)
    assert (
        len(specs) >= 3
    ), f"expected at least 3 transform spec defs, parsed {len(specs)}"
    checked = 0
    for block in text.split("Example::")[1:]:
        body = block.split('"""', 1)[0]
        for m in _SIG.finditer(body):
            if not m.group(1).startswith("transform_"):
                continue
            checked += 1
            assert m.group(1) in specs, (
                f"example {m.group(1)} has no parsed spec def (#1487 pin is blind)"
            )
            example_names = _names(m.group(2))
            assert example_names == specs[m.group(1)], (
                f"{m.group(1)} example declares {sorted(example_names)}, "
                f"the spec delivers {sorted(specs[m.group(1)])} (#1487)"
            )
    assert checked == 3, f"expected 3 transform examples, parsed {checked}"


def test_plugin_guide_examples_have_no_star_params() -> None:
    text = GUIDE_MD.read_text()
    found = 0
    for m in _SIG.finditer(text):
        found += 1
        starred = [p for p in _params(m.group(2)) if p.startswith("*")]
        assert not starred, (
            f"plugin-guide.md example {m.group(1)} carries {starred} "
            f"(#1487: pluggy delivers only to named params)"
        )
    assert found >= 50, (
        f"guide scan parsed {found} defs (measured 56 on 2026-12-21) — "
        f"suspect the regex"
    )


def test_plugin_guide_transform_examples_match_spec() -> None:
    specs = _spec_argnames(HOOKS_PY.read_text())
    checked = 0
    for m in _SIG.finditer(GUIDE_MD.read_text()):
        if not m.group(1).startswith("transform_"):
            continue
        checked += 1
        assert m.group(1) in specs, (
            f"guide example {m.group(1)} has no parsed spec def (#1487 pin "
            f"is blind)"
        )
        names = _names(m.group(2))
        assert names and names <= specs[m.group(1)], (
            f"plugin-guide.md {m.group(1)} example declares {sorted(names)}, "
            f"the spec delivers {sorted(specs[m.group(1)])} (#1487: a subset "
            f"is fine, a rename is not)"
        )
    assert checked >= 1, "no transform examples parsed in plugin-guide.md"
