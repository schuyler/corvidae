"""The turn layer must not import the tool layer (#1286).

`corvidae.turn` runs one LLM call and never executes tools. That boundary was
once held by three checks in `tests/test_depends_on_declarations.py` that looked
for `ToolContext`, `execute_tool_call` and `tool_to_schema` as attributes of the
module; #1285 deleted them under the #1238 ruling because they pinned an
attribute list on a live module. This test asserts the boundary itself — the
import edge — so it survives any rename of the symbols involved.
"""

from __future__ import annotations

import ast
from pathlib import Path

#: The module whose imports are pinned: single-turn LLM execution.
TURN_MODULE = Path(__file__).resolve().parent.parent / "corvidae" / "turn.py"

#: The package `turn.py` lives in, which is what a relative import is relative to.
PACKAGE = "corvidae"

#: Dotted names that belong to the tool layer, matched on whole segments so
#: `corvidae.toolbar` and `corvidae.tool_policy` are not swept in.
TOOL_LAYER = (("corvidae", "tool"), ("corvidae", "tools"))


def _segments(dotted: str) -> tuple[str, ...]:
    """The dotted name split into segments, ignoring leading dots."""
    return tuple(part for part in dotted.split(".") if part)


def _resolve_relative(level: int, module: str | None) -> str:
    """Absolute dotted name for a relative `from` import in `corvidae`."""
    # Level 1 is the package itself (`from .tool`), level 2 its parent, and so
    # on; `turn.py` sits inside `corvidae`, so this is the anchor.
    base = PACKAGE.split(".")[: max(len(PACKAGE.split(".")) - (level - 1), 0)]
    return ".".join([*base, *([module] if module else [])])


def _forbidden(dotted: str) -> bool:
    """True when a dotted name is the tool layer or something inside it."""
    parts = _segments(dotted)
    return any(parts[: len(prefix)] == prefix for prefix in TOOL_LAYER)


def _import_edges(tree: ast.AST) -> list[tuple[str, int]]:
    """Every module name the module imports, with the line it appears on.

    A `from` import is recorded once per imported name, because
    `from corvidae import tool` imports a module and `from corvidae.tool import
    Tool` imports a symbol from it — both are edges into the tool layer, and the
    name is what tells them apart from `from corvidae import tool_policy`.
    """
    edges: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            edges.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(node.level, node.module)
            else:
                base = node.module or ""
            if node.module:
                edges.append((base, node.lineno))
            # Each imported name may itself be a module (`from corvidae
            # import tool`) rather than a symbol, so test it as a submodule
            # and keep it only when it lands in the tool layer.
            for alias in node.names:
                candidate = ".".join(part for part in (base, alias.name) if part)
                if _forbidden(candidate):
                    edges.append((candidate, node.lineno))
    return edges


def test_turn_does_not_import_the_tool_layer() -> None:
    """No import edge from `corvidae/turn.py` into `corvidae.tool`/`tools`."""
    tree = ast.parse(TURN_MODULE.read_text(encoding="utf-8"))
    offenders = [
        (name, lineno) for name, lineno in _import_edges(tree) if _forbidden(name)
    ]
    assert not offenders, (
        "corvidae/turn.py imports the tool layer: "
        + ", ".join(f"{name} (line {lineno})" for name, lineno in offenders)
        + " — the turn layer runs one LLM call and never executes tools; "
        "move the shared piece into a module both layers may import (#1286)"
    )
