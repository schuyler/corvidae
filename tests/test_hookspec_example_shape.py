"""Transform hookspec examples declare named parameters (#1487).

pluggy delivers a hookspec argument only to a positional-or-keyword
parameter of that name (corvidae's kernel call sites pass argument
names, measured). Measured through corvidae's own machinery on
2026-12-21: a named impl received its args; keyword-only parameters
were never delivered — a required one raised (wrapper and firstresult
hooks: the TypeError propagated to the caller, resolve_compaction
measured too; fail-soft observe hook: the exception was logged against
the plugin and the impl skipped, leaving the result list without it —
empty for an only impl) and a defaulted one silently took the default
value; a ``**kwargs`` param received an empty mapping even beside a named param (measured: the named param delivered, ``**kwargs`` stayed {}). A
positional-only param is not delivered either (the keyword call raises
TypeError). A param absent from the hookspec fails registration with
PluginValidationError (measured in both directions: extra names on a
transform impl, and a display_text impl reusing the tool_result
example's names). A hookspec default flows to the named impl's param
when the caller omits it (measured: 'got c/D'), so no
default-alignment pin is needed. Docstring examples are copied by
plugin authors, so no example may carry any star parameter, and its
parameter names must match the spec's: a renamed example param is
what the name tie catches — a shape-only pin would let it through,
but registration fails loudly with PluginValidationError naming the
offending args (measured). The tie compares name sets, so it catches
renames and names absent from the spec, not roles confused between
args the spec has. Both pins allow an example to declare a subset of
the spec args, matching the declare-what-you-read advice — an author
may trim an example to the args it reads; the examples here
demonstrate the full named form as the contract model.

Parse notes: one balanced-bracket scanner serves every path — the
example scans, the guide scans, and the spec-def parse — tracking
``()[]{}`` depth, and the param split is quote-aware, so tuple, list,
dict, and call defaults and string literals stay whole; param names
are the text before the earliest ``:`` or ``=``, so an annotated or
defaulted param yields a clean name. The decorator-adjacency regex
accepts an optional module prefix (``@hooks.hookimpl``) and comment
or decorator lines between the decorator and the def. Remaining
limitations: a blank line between decorator and def, a multi-line
decorator argument list, a bracket character inside a string or
comment (depth miscount), an apostrophe inside a comment (phantom
string), and an escaped quote inside a string default (early split);
the current examples contain none of these shapes (measured: the
guide's decorated set is 33 occurrences across 19 unique names, and
grep found no qualified or stacked decorator usage in tree). The star
rule applies to hook-grammar names and to every def carrying an
``@hookimpl`` decorator — pluggy registers decorated defs as hook
impls whatever they are named, so adjacency is the context signal,
per def and fence-independent; an undecorated non-hook helper with a
keyword-only param is legitimate Python, not the #1487 trap. Guards,
exact: transform examples strict ==3; spec defs strict ==4 (measured
2026-12-21, transform_held_admission has no example); the guide scan's
floor 50 against the measured 56 (whole-parse tripwire — the known
annotated-def regex measured 13), its hook-class guard 30 against the
measured 35 (class-drop tripwire), and its decorated-def guard 15
unique names against the measured 19 (context-detection tripwire — a
silent empty set reddens instead of turning the rule off).
"""
from __future__ import annotations

import re
from pathlib import Path

from corvidae.hooks import IMPERATIVE_HOOKS, grammar_class

HOOKS_PY = Path(__file__).resolve().parents[1] / "corvidae" / "hooks.py"
GUIDE_MD = Path(__file__).resolve().parents[1] / "docs" / "plugin-guide.md"
AGENT_PY = Path(__file__).resolve().parents[1] / "corvidae" / "agent.py"
HELD_PY = Path(__file__).resolve().parents[1] / "corvidae" / "held.py"


def _spec_source_text() -> str:
    """Transform hookspecs span hooks.py, agent.py and held.py — main moved
    transform_agent_display_text into the agent plugin and transform_held_admission
    lives in held.py — so the spec and example scans read all three."""
    return "\n".join(p.read_text() for p in (HOOKS_PY, AGENT_PY, HELD_PY))

_DECORATED_DEF = re.compile(
    r"@(?:(?:[A-Za-z_]\w*\.)?)hookimpl(?:\([^\n]*\))?\n"
    r"(?:[^\S\n]*(?:#[^\n]*|@[^\n]*)\n)*"
    r"[^\S\n]*(?:async\s+)?def\s+(\w+)\("
)


def _sigs(text: str) -> list[tuple[str, str, int]]:
    """(name, params, end) for each ``def name(...)`` — balanced-bracket capture."""
    out: list[tuple[str, str, int]] = []
    for m in re.finditer(r"\bdef (\w+)\(", text):
        depth = 1
        i = m.end()
        n = len(text)
        while i < n and depth > 0:
            c = text[i]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            i += 1
        if depth == 0:
            out.append((m.group(1), text[m.end() : i - 1], i))
    return out


def _params(params_text: str) -> list[str]:
    """Comma-split at bracket depth zero, quote-aware: composite defaults
    and string literals stay whole."""
    parts: list[str] = []
    depth = 0
    quote = ""
    cur = ""
    for ch in params_text:
        if quote:
            cur += ch
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
            cur += ch
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def _name_of(p: str) -> str:
    """The param name: text before the earliest ``:`` (annotation) or ``=``."""
    cut = len(p)
    for sep in (":", "="):
        i = p.find(sep)
        if i != -1 and i < cut:
            cut = i
    return p[:cut].strip()


def _names(params_text: str) -> set[str]:
    return {_name_of(p) for p in _params(params_text)} - {"self"}


def _is_hook_name(name: str) -> bool:
    """Hook-grammar names — the binding trap's domain; kernel is the source."""
    return grammar_class(name) is not None or name in IMPERATIVE_HOOKS


def _decorated_def_names(text: str) -> set[str]:
    """Names of defs carrying an ``@hookimpl`` decorator: pluggy registers
    them as hook impls whatever they are named, so they are hook examples."""
    return set(_DECORATED_DEF.findall(text))


def _spec_argnames(text: str) -> dict[str, set[str]]:
    """Parse the transform hookspec defs through the balanced scanner.

    Seed impls carry star params and drop out; a def counts as a spec
    only when its closing paren is followed by a return annotation.
    """
    specs: dict[str, set[str]] = {}
    for name, params_text, end in _sigs(text):
        if not name.startswith("transform_") or "*" in params_text:
            continue
        if text[end : end + 4].lstrip().startswith("->"):
            specs[name] = _names(params_text)
    return specs


def test_transform_examples_declare_named_params() -> None:
    text = _spec_source_text()
    transform_found = 0
    for block in text.split("Example::")[1:]:
        body = block.split('"""', 1)[0]  # docstring text only; never code after it
        decorated = _decorated_def_names(body)
        for name, params_text, _end in _sigs(body):
            if not (_is_hook_name(name) or name in decorated):
                continue  # an undecorated example helper is legitimate Python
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
    text = _spec_source_text()
    specs = _spec_argnames(text)
    assert len(specs) == 4, (
        f"expected 4 transform spec defs (measured 2026-12-21, including "
        f"transform_held_admission which has no example), parsed {len(specs)}"
    )
    checked = 0
    for block in text.split("Example::")[1:]:
        body = block.split('"""', 1)[0]
        for name, params_text, _end in _sigs(body):
            if not name.startswith("transform_"):
                continue
            checked += 1
            assert name in specs, (
                f"example {name} has no parsed spec def (#1487 pin is blind)"
            )
            example_names = _names(params_text)
            assert example_names and example_names <= specs[name], (
                f"{name} example declares {sorted(example_names)}, "
                f"the spec delivers {sorted(specs[name])} (#1487: a subset "
                f"is fine, a rename is not)"
            )
    assert checked == 3, f"expected 3 transform examples, parsed {checked}"


def test_plugin_guide_examples_have_no_star_params() -> None:
    guide = GUIDE_MD.read_text()
    decorated = _decorated_def_names(guide)
    found = 0
    checked = 0
    for name, params_text, _end in _sigs(guide):
        found += 1
        if not (_is_hook_name(name) or name in decorated):
            continue
        checked += 1
        starred = [p for p in _params(params_text) if p.startswith("*")]
        assert not starred, (
            f"plugin-guide.md hook example {name} carries {starred} "
            f"(#1487: pluggy delivers only to named params)"
        )
    assert found >= 50, (
        f"guide scan parsed {found} defs (measured 56 on 2026-12-21) — "
        f"suspect the regex"
    )
    assert checked >= 30, (
        f"guide hook-grammar scan checked {checked} defs (measured 35 on "
        f"2026-12-21) — suspect the scoping"
    )
    assert len(decorated) >= 15, (
        f"decorated-def scan found {len(decorated)} unique names (measured "
        f"19 on 2026-12-21) — context detection suspect"
    )


def test_plugin_guide_transform_examples_match_spec() -> None:
    specs = _spec_argnames(_spec_source_text())
    checked = 0
    for name, params_text, _end in _sigs(GUIDE_MD.read_text()):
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
