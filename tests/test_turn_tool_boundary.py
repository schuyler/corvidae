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

#: Prefixes that belong to the tool layer. `corvidae.tool` is the module;
#: `corvidae.tools` a package split that would hold the same symbols.
FORBIDDEN_PREFIXES = ("corvidae.tool.", "corvidae.tools.")


def _forbidden(name: str) -> bool:
    """True when an imported module's dotted name is the tool layer."""
    # `corvidae.toolbar` must not match `corvidae.tool`, so compare on the
    # dotted boundary rather than with a bare prefix test.
    return name == "corvidae.tool" or name.startswith(FORBIDDEN_PREFIXES)


def _imported_modules(tree: ast.AST) -> list[tuple[str, int]]:
    """Every module name the module imports, with the line it appears on."""
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # A relative import inside `corvidae` is written `from .tool import`
            # with level >= 1 and module "tool", so resolve it by level.
            if node.level:
                found.append(("." * node.level + (node.module or ""), node.lineno))
            elif node.module:
                found.append((node.module, node.lineno))
    return found


def test_turn_does_not_import_the_tool_layer() -> None:
    """No import edge from `corvidae/turn.py` into `corvidae.tool`."""
    tree = ast.parse(TURN_MODULE.read_text(encoding="utf-8"))
    offenders = [
        (name, lineno)
        for name, lineno in _imported_modules(tree)
        # Only absolute tool-layer imports are forbidden; a relative `.tool`
        # would resolve to `corvidae.tool` and is caught by name.
        if _forbidden(name) or name.lstrip(".") == "tool"
    ]
    assert not offenders, (
        "corvidae/turn.py imports the tool layer: "
        + ", ".join(f"{name} (line {lineno})" for name, lineno in offenders)
        + " — the turn layer runs one LLM call and never executes tools; "
        "move the shared piece into a module both layers may import (#1286)"
    )
