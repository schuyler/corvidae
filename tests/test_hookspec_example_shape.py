"""Transform hookspec examples declare named parameters (#1487).

pluggy delivers a hookspec argument only to a positional-or-keyword
parameter of that name. Measured through corvidae's own machinery on
2026-12-21: a named impl received its args; keyword-only parameters
were never delivered — a required one raised (wrapper hook: the
TypeError propagated to the caller; broadcast hook: swallowed into an
empty result list) and a defaulted one silently took the default
value; a ``**kwargs``-only impl received an empty mapping. Docstring
examples are copied by plugin authors, so no example may carry any
star parameter, and its parameter names must match the spec's — a
renamed example param stays green under a shape-only pin while pluggy
delivers None.

Parse notes: signature capture is balanced-paren (a tuple or call
default inside the parameter block no longer truncates it) and the
param split is paren-depth aware, so fragments like "2)" never reach
a name comparison. Guard scopes, stated exactly: the transform
examples and the spec defs carry strict counts (3 examples; 4 spec
defs measured 2026-12-21 — transform_held_admission has no example),
so a parse skip there is red; the guide scan carries a floor (50
against the measured 56) as a regression tripwire — a class-wide
parse break trips it, a single dropped def does not.
"""
from __future__ import annotations

import re
from pathlib import Path

HOOKS_PY = Path(__file__).resolve().parents[1] / "corvidae" / "hooks.py"
GUIDE_MD = Path(__file__).resolve().parents[1] / "docs" / "plugin-guide.md"


def _sigs(text: str) -> list[tuple[str, str]]:
    """(name, params) for each ``def name(...)`` — balanced-paren capture."""
    out: list[tuple[str, str]] = []
    for m in re.finditer(r"\bdef (\w+)\(", text):
        depth = 1
        i = m.end()
        n = len(text)
        while i < n and depth > 0:
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
            i += 1
        if depth == 0:
            out.append((m.group(1), text[m.end() : i - 1]))
    return out


def _params(params_text: str) -> list[str]:
    """Comma-split at paren depth zero: tuple/call defaults stay whole."""
    parts: list[str] = []
    depth = 0
    cur = ""
    for ch in params_text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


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
        for name, params_text in _sigs(body):
            starred = [p for p in _params(params_text) if p.startswith("*")]
            assert not starred, (
                f"{name} example carries {starred} — pluggy delivers "
                f"only to named positional-or-keyword params (#1487)"
            )
            if name.startswith("transform_"):
                transform_found += 1
                assert _names(params_text), (
                    f"{name} example declares no named params (#1487)"
                )
    assert transform_found == 3, (
        f"expected 3 transform examples in the docstrings, parsed {transform_found}"
    )


def test_transform_examples_match_spec_argnames() -> None:
    text = HOOKS_PY.read_text()
    specs = _spec_argnames(text)
    assert len(specs) == 4, (
        f"expected 4 transform spec defs (measured 2026-12-21, including "
        f"transform_held_admission which has no example), parsed {len(specs)}"
    )
    checked = 0
    for block in text.split("Example::")[1:]:
        body = block.split('"""', 1)[0]
        for name, params_text in _sigs(body):
            if not name.startswith("transform_"):
                continue
            checked += 1
            assert name in specs, (
                f"example {name} has no parsed spec def (#1487 pin is blind)"
            )
            example_names = _names(params_text)
            assert example_names == specs[name], (
                f"{name} example declares {sorted(example_names)}, "
                f"the spec delivers {sorted(specs[name])} (#1487)"
            )
    assert checked == 3, f"expected 3 transform examples, parsed {checked}"


def test_plugin_guide_examples_have_no_star_params() -> None:
    found = 0
    for name, params_text in _sigs(GUIDE_MD.read_text()):
        found += 1
        starred = [p for p in _params(params_text) if p.startswith("*")]
        assert not starred, (
            f"plugin-guide.md example {name} carries {starred} "
            f"(#1487: pluggy delivers only to named params)"
        )
    assert found >= 50, (
        f"guide scan parsed {found} defs (measured 56 on 2026-12-21) — "
        f"suspect the regex"
    )


def test_plugin_guide_transform_examples_match_spec() -> None:
    specs = _spec_argnames(HOOKS_PY.read_text())
    checked = 0
    for name, params_text in _sigs(GUIDE_MD.read_text()):
        if not name.startswith("transform_"):
            continue
        checked += 1
        assert name in specs, (
            f"guide example {name} has no parsed spec def (#1487 pin is blind)"
        )
        names = _names(params_text)
        assert names and names <= specs[name], (
            f"plugin-guide.md {name} example declares {sorted(names)}, "
            f"the spec delivers {sorted(specs[name])} (#1487: a subset "
            f"is fine, a rename is not)"
        )
    assert checked >= 1, "no transform examples parsed in plugin-guide.md"
