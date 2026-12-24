"""The kernel/cognition package boundary (plans/kernel-split.md, Part 2 §3).

A static check that reads source text, so it runs in the base CI job
without the cognition extra installed: no module under ``corvidae/`` imports
``corvidae_cognition`` (PRD principle 1).

What plugins import from the kernel is not checked here. Before a formal
release there is no declared plugin API; a plugin that imports a kernel
module takes the risk that it changes (#1026).
"""

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KERNEL = REPO / "corvidae"


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    """Return (line, name) for every import in a file: the module for
    ``import X``, ``X.name`` for ``from X import name``. A relative import is
    resolved against the file's package, so ``from .agent import X`` in
    ``corvidae/queue.py`` is ``corvidae.agent.X``. Function-local imports are
    included, since a lazy import is still a dependency."""
    tree = ast.parse(path.read_text(), filename=str(path))
    package = path.relative_to(REPO).parent.parts
    found: list[tuple[int, str]] = []
    # Walk every node, not just the module body, to reach local imports.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # Each level past the first climbs one package.
            base = package[: len(package) - node.level + 1] if node.level else ()
            module = ".".join((*base, *([node.module] if node.module else [])))
            found.extend(
                (node.lineno, f"{module}.{alias.name}") for alias in node.names
            )
    return found


def test_kernel_does_not_import_cognition() -> None:
    """Nothing under corvidae/ depends on the cognition package."""
    offenders = [
        f"{path.relative_to(REPO)}:{line}: {module}"
        for path in sorted(KERNEL.rglob("*.py"))
        for line, module in _imported_modules(path)
        if module == "corvidae_cognition" or module.startswith("corvidae_cognition.")
    ]
    assert offenders == [], "kernel imports cognition:\n" + "\n".join(offenders)


KERNEL_FILES = ("queue.py", "persistence.py", "session_writer.py", "hooks.py")
LOOP_MODULES = ("corvidae.agent", "corvidae.turn")


def test_kernel_files_import_no_loop_file() -> None:
    """The kernel files named in docs/kernel-contract.md import neither
    corvidae.agent nor corvidae.turn, at module level or inside a function."""
    offenders = [
        f"{path.relative_to(REPO)}:{line}: {module}"
        for path in (KERNEL / name for name in KERNEL_FILES)
        for line, module in _imported_modules(path)
        if any(module == m or module.startswith(m + ".") for m in LOOP_MODULES)
    ]
    assert offenders == [], "kernel file imports a loop file:\n" + "\n".join(offenders)


def test_kernel_files_import_nothing_from_held() -> None:
    """The kernel files import nothing from corvidae.held, at module level,
    under TYPE_CHECKING or inside a function: ``held`` is a plugin that may
    be disabled, and its hooks are its own."""
    offenders = [
        f"{path.relative_to(REPO)}:{line}: {module}"
        for path in (KERNEL / name for name in KERNEL_FILES)
        for line, module in _imported_modules(path)
        if module == "corvidae.held" or module.startswith("corvidae.held.")
    ]
    assert offenders == [], "kernel file imports corvidae.held:\n" + "\n".join(offenders)
