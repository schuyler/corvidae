"""The kernel/cognition package boundary (plans/kernel-split.md, Part 2 §3).

A static check that reads source text, so it runs in the base CI job
without the cognition extra installed: no module under ``corvidae/`` imports
``corvidae_cognition`` (PRD principle 1). It also reads ``corvidae/hooks.py``
and requires every hook it declares to be one ``docs/kernel-contract.md``
lists or a named exception.

What plugins import from the kernel is not checked here. Before a formal
release there is no declared plugin API; a plugin that imports a kernel
module takes the risk that it changes (#1026).
"""

import ast
import re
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


# Hookspecs corvidae/hooks.py declares that docs/kernel-contract.md does not
# list under that name, each with the reason it is declared there (#1511).
OUTSIDE_CONTRACT: dict[str, str] = {
    "send": "the contract lists it as on_send",
    "register_tools": "the contract lists it as on_register_tools",
    "persist_message": "the contract lists on_message_logged in its place",
    "on_message_persisted": "the contract lists it as on_trace_started",
    "on_turn_ended_without_final": "the contract lists on_turn_ended in its place",
    "resolve_conversation": "two firers: the loop and the ACP transport",
    "should_start_work": (
        "several firers: every tool that starts work, through admission.offer_work"
    ),
    "on_metrics": "several firers: any plugin",
    "resolve_channel": (
        "several firers: every plugin that calls channel.resolve_persisted_channel"
    ),
    "before_compaction": "compaction alone fires it; it stays with on_compaction",
    "on_compaction": (
        "compaction alone fires it; persistence, a kernel file, writes the "
        "summary from its implementation"
    ),
    "register_llm_stages": (
        "llm alone fires it; synchronous and fail-hard, which the contract "
        "does not allow an on_, before_ or after_ hook to be"
    ),
}


def _hookspecs_declared_in(path: Path) -> set[str]:
    """Names of the functions in a file decorated ``@hookspec`` or
    ``@hookspec(...)``, on any class, installed on a manager or not."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(target, ast.Name) and target.id == "hookspec":
                names.add(node.name)
    return names


def test_hooks_py_declares_only_contract_hooks() -> None:
    """Every hookspec in corvidae/hooks.py is a hook docs/kernel-contract.md
    lists (the first cell of a table row holding one backticked identifier)
    or an entry of OUTSIDE_CONTRACT."""
    declared = _hookspecs_declared_in(KERNEL / "hooks.py")
    contract = set(
        re.findall(
            r"^\| `(\w+)` \|",
            (REPO / "docs" / "kernel-contract.md").read_text(),
            re.M,
        )
    )
    extra = sorted(declared - contract - OUTSIDE_CONTRACT.keys())
    assert extra == [], (
        f"corvidae/hooks.py declares hooks docs/kernel-contract.md does not "
        f"list: {', '.join(extra)}. A hook one plugin fires is declared in "
        f"that plugin's hookspecs; a new contract row is the owner's decision."
    )
