"""The optional-extra guard must tell an absent extra from a broken package (#1287).

What these tests pin is the failure mode that makes the guard safe to have: a
skip line is only honest when it fires for "not installed" and never for
"installed but broken or shadowed". A guard that treats any import error as an
environment gap turns a real regression into a green line, which is a worse
outcome than the collection error it replaced.
"""

from __future__ import annotations

import ast
import os
import pathlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from _optional_extras import (
    _REASONS,
    _reason,
    extra_importable,
    optional_extra,
    requires_extra,
)

ABSENT = "corvidae_extra_definitely_not_installed_xyz"


def _is_skip(marker) -> bool:
    """The condition a ``skipif`` marker carries."""
    assert marker.name == "skipif", marker
    return bool(marker.args[0])


def test_absent_extra_reports_not_importable():
    assert extra_importable(ABSENT) is False


def test_installed_module_reports_importable():
    assert extra_importable("pytest") is True


def test_guard_skips_the_module_when_the_extra_is_absent():
    """The guard must raise pytest.skip before the guarded import executes."""
    with pytest.raises(pytest.skip.Exception) as excinfo:
        with optional_extra(ABSENT):
            raise AssertionError("the guarded import must not run")

    assert ABSENT in str(excinfo.value)
    # Without this flag pytest treats the skip as a test-level one and collection
    # of the module still dies on the import below the guard.
    assert excinfo.value.allow_module_level is True


def test_guard_lets_the_guarded_import_run_when_present():
    with optional_extra("pytest") as _unused:
        import pytest as imported_here

    assert imported_here is pytest


def test_marker_skips_only_when_the_extra_is_absent():
    assert _is_skip(requires_extra(ABSENT)) is True
    assert _is_skip(requires_extra("pytest")) is False


def test_broken_package_error_is_not_swallowed(tmp_path, monkeypatch):
    """A present package whose own import fails must still fail the run.

    This is the acp helper's discipline, kept: only the module named in the
    probe means "not installed", so a missing transitive dependency propagates
    with its own ``name`` rather than becoming a skip.
    """
    pkg = tmp_path / "broken_extra_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("import nonexistent_transitive_dep_xyz  # noqa: F401\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "broken_extra_pkg", raising=False)

    with pytest.raises(ModuleNotFoundError) as excinfo:
        extra_importable("broken_extra_pkg")

    assert excinfo.value.name == "nonexistent_transitive_dep_xyz"

    # The guard runs at import time of a test module, so a broken package has to
    # break there rather than yield a skip whose reason is a lie.
    with pytest.raises(ModuleNotFoundError) as guard_excinfo:
        with optional_extra("broken_extra_pkg"):
            pass

    assert guard_excinfo.value.name == "nonexistent_transitive_dep_xyz"

    # The marker path shares the probe, so it must break the same way.
    with pytest.raises(ModuleNotFoundError) as mark_excinfo:
        requires_extra("broken_extra_pkg")

    assert mark_excinfo.value.name == "nonexistent_transitive_dep_xyz"


def test_namespace_shadow_is_not_reported_as_absent(tmp_path, monkeypatch):
    """An empty directory of the right name imports, so it must not skip.

    A directory under a ``pythonpath`` entry that matches a package name becomes
    a namespace package ahead of the real one, and the symptom is
    ``ImportError: cannot import name X from Y (unknown location)`` at the
    module's own ``from Y import Z``. The probe sees a namespace package that
    imports cleanly and reports present, so that failure stays visible.
    """
    shadow = tmp_path / "shadowed_extra_pkg"
    shadow.mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "shadowed_extra_pkg", raising=False)

    assert extra_importable("shadowed_extra_pkg") is True
    assert _is_skip(requires_extra("shadowed_extra_pkg")) is False

    import shadowed_extra_pkg  # noqa: F401

    with pytest.raises(ImportError) as excinfo:
        from shadowed_extra_pkg import SomethingNotThere  # noqa: F401

    assert "unknown location" in str(excinfo.value)

    # And through the guard itself: the context manager stands aside for the
    # import it guards, so the shadow failure surfaces rather than skipping.
    with pytest.raises(ImportError) as guarded:
        with optional_extra("shadowed_extra_pkg"):
            from shadowed_extra_pkg import SomethingNotThere  # noqa: F401

    assert "unknown location" in str(guarded.value)


def test_each_named_extra_has_a_reason():
    """A skip line should name the extra to install, not just 'skipped'.

    Iterating ``_REASONS`` rather than a copy of its keys (#1299): the hardcoded
    list silently stopped covering whatever was added to the dict later, which is
    the drift the reason lines exist to prevent.
    """
    assert _REASONS, "no extras named; the table is what this test reads"
    for module in _REASONS:
        assert module in _REASONS[module], _REASONS[module]
        assert requires_extra(module).mark.kwargs["reason"].find(module) != -1


def test_every_reason_names_the_extra_that_provides_its_module():
    """The command a skip line prints must be a command that provides that module.

    A reason line is an instruction, so its truth condition is the manifest: if it
    says ``--extra inotify`` and no such extra is declared, the reader follows a
    dead end and concludes the guard is lying. Existence is not enough either — a
    message pointing at some other declared extra is equally wrong and equally
    plausible, which is the difference a reviewer's mutation found in the first
    version of this test (``corvidae_inotify`` recommending ``--extra rss`` passed
    it). So the check is the mapping: the extra is either named after the module in
    PEP 503 form, or it depends on a distribution with that name.

    The rounds on #1341 and #1342 landed on the same gap from opposite sides — a
    guarded package named ``corvidae_inotify`` whose extra is ``inotify`` — and this
    is what keeps the next package-shaped extra from shipping a skip line nobody can
    act on. Scope: only the root ``pyproject.toml`` is read, so an extra declared by
    a workspace member rather than here would need this test widened, not a bypass.
    """
    manifest = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())
    declared = manifest["project"]["optional-dependencies"]
    assert declared, "pyproject declares no optional-dependencies; nothing to check"
    for module, text in _REASONS.items():
        hinted = re.findall(r"--extra ([A-Za-z0-9][A-Za-z0-9_-]*)", text)
        assert len(hinted) == 1, f"{module}: expected one --extra token, got {hinted}: {text!r}"
        extra = hinted[0]
        assert extra in declared, (
            f"{module}: reason says --extra {extra!r}, which this project does not declare"
        )
        stem = module.replace("_", "-")
        providers = {dep.split("[")[0].strip().lower() for dep in declared[extra]}
        assert extra.replace("_", "-") == stem or stem in providers, (
            f"{module}: --extra {extra!r} exists but provides {sorted(providers)}, not {stem!r}"
        )


def _literal_guard_names(roots, excluded) -> dict[str, str]:
    """``module name -> first file`` for every literal guard call under ``roots``."""
    guarded: dict[str, str] = {}
    for root in roots:
        for path in sorted(pathlib.Path(root).rglob("*.py")):
            if path.resolve() in excluded:
                continue
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and getattr(node.func, "id", "") in {"optional_extra", "requires_extra"}
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    try:
                        shown = str(path.relative_to(_REPO_ROOT))
                    except ValueError:  # a temp tree outside the repo
                        shown = str(path)
                    guarded.setdefault(node.args[0].value, shown)
    return guarded


def test_the_guard_sweep_reads_the_package_trees_and_sees_a_typo(tmp_path):
    """The sweep must cover `packages/*/tests`, and must fire on a typo there.

    #1297: the sweep read only `tests/` while `packages/rss-reader/tests`
    already carried a guard, so a misspelt module name in a package's tests
    would have skipped silently with the generic fallback reason.
    """
    assert (_REPO_ROOT / "packages" / "rss-reader" / "tests") in _GUARD_ROOTS, _GUARD_ROOTS
    package = tmp_path / "packages" / "fake" / "tests"
    package.mkdir(parents=True)
    (package / "test_typo.py").write_text(
        'from _optional_extras import optional_extra\n'
        'with optional_extra("corvidae_cogntion"):\n'
        '    import corvidae_cogntion\n'
    )
    found = _literal_guard_names([package], set())
    assert found == {"corvidae_cogntion": str(package / "test_typo.py")}, found
    assert found.keys() - _REASONS.keys(), "the typo must not be a listed extra"


def test_every_guarded_module_in_the_tree_has_a_reason_entry():
    """A guard added in a test file must join the table in the same commit.

    The fallback line in `_reason` is honest but generic, and for a package-shaped
    guard it prints the import name where a reader needed the extra name — that is
    how a slice could ship a skip line nobody could act on, which the #1341 and
    #1342 rounds found independently. Sweeping the tree turns that into a failure at
    the commit adding the guard, and it covers `requires_extra` as well, since the
    marker builds its reason from the same table and would otherwise inherit the
    misleading fallback with nothing watching.

    What this actually checks, stated because a sweep that overclaims is a worse
    tripwire than no sweep: a *literal* `optional_extra("name")` or
    `requires_extra("name")` call in a `.py` file under the roots in
    `_GUARD_ROOTS` — `tests/` and every `packages/*/tests/` (#1297 added the
    package trees, which the sweep missed while `packages/rss-reader/tests`
    already carried a guard). An aliased import, an attribute call, or a name
    built from a variable slips past it — none exist in the tree, where `grep`
    for both names outside the helper shows only `from _optional_extras import
    ...` plus literal calls — so the shape is a tripwire for the way this has
    actually been written, not a proof of completeness. The guard's own tests
    probe names deliberately absent from the table, so they stay out of the
    sweep, and editing that exclusion is a visible diff line.
    """
    excluded = {pathlib.Path(__file__).resolve(), (_TESTS_DIR / "_optional_extras.py").resolve()}
    guarded = _literal_guard_names(_GUARD_ROOTS, excluded)
    assert guarded, "found no optional_extra()/requires_extra() guards; this sweep reads no tree"
    missing = {name: where for name, where in guarded.items() if name not in _REASONS}
    assert not missing, f"guarded imports with no reason entry: {missing}"


def test_the_fallback_reason_says_the_module_is_not_a_listed_extra():
    """An unlisted module must not read as a known extra with no install line.

    #1297: the fallback said only "extra not installed; the plugin cannot be
    imported", which is what a *listed* extra without its install line used to
    sound like. Now it names the gap.
    """
    assert ABSENT not in _REASONS
    text = _reason(ABSENT)
    assert ABSENT in text, text
    assert "not a listed" in text, text


def test_the_collection_time_guard_names_the_extra_in_its_skip():
    """``optional_extra`` must carry the same actionable reason as the marker.

    ``requires_extra`` covers imports inside functions; ``optional_extra`` is the
    ``with`` form used where the import runs at collection, and a green skip from
    it has to name the extra just the same (#1299).
    """
    with pytest.raises(pytest.skip.Exception) as excinfo:
        with optional_extra(ABSENT):
            raise AssertionError("the guarded import must not run")

    assert str(excinfo.value) == _reason(ABSENT)


_TESTS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parent

#: Every tree whose literal guards must name a listed extra (#1297). `tests/`
#: holds the guards for the kernel and the plugins' own tests live under
#: `packages/*/tests`, where a typo'd module name would skip just as silently.
_GUARD_ROOTS: tuple[pathlib.Path, ...] = (_TESTS_DIR,) + tuple(
    sorted(p / "tests" for p in (_REPO_ROOT / "packages").iterdir() if (p / "tests").is_dir())
)


def _guarded_names(node: ast.With) -> set[str]:
    """The module names an ``optional_extra("…")`` block stands in for."""
    names: set[str] = set()
    for item in node.items:
        call = item.context_expr
        if (
            isinstance(call, ast.Call)
            and getattr(call.func, "id", "") == "optional_extra"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        ):
            names.add(call.args[0].value)
    return names


#: Directories holding test modules that import an extra's package at import
#: time with no guard, and how many such sites each holds today. These are
#: pre-existing debt from the same class as #1287, not exemptions: the scan
#: enforces a ceiling, so a NEW unguarded import anywhere in the tree fails, and
#: fixing one means lowering its ceiling in the same commit. Most of these
#: directories are also passed as ``--ignore`` by the base job
#: (14 such entries in ``.github/workflows/tests.yml``), which is why CI has
#: never shown them. A count is one import statement, however many names it
#: binds. Measured by this scan at 06:12:30Z; the debt is tracked in #1313.


def _is_type_checking(test: ast.expr) -> bool:
    """True for ``if TYPE_CHECKING:``, a block that never executes."""
    return "TYPE_CHECKING" in {getattr(test, "id", None), getattr(test, "attr", None)}


def _re_raise_guard_names(node: ast.Try) -> frozenset[str]:
    """The module names a ``try``/``except ModuleNotFoundError`` block vouches for.

    The tree's own correct guard, written a PR before the helper existed and cited
    in #1287 as the exemplar, is::

        try:
            import acp as _acp
        except ModuleNotFoundError as exc:
            if exc.name != "acp":
                raise

    It skips when the extra is absent and re-raises when the package is present but
    broken, which is the absent-versus-broken rule the helper enforces. The literal
    it compares ``exc.name`` against is the name being vouched for.
    """
    vouched: set[str] = set()
    for handler in node.handlers:
        handler_type = handler.type
        kind = getattr(handler_type, "id", None) or getattr(handler_type, "attr", None)
        if kind not in {"ModuleNotFoundError", "ImportError"}:
            continue
        for sub in ast.walk(handler):
            if not isinstance(sub, ast.If) or not any(isinstance(n, ast.Raise) for n in ast.walk(sub)):
                continue
            comparisons = sub.test.values if isinstance(sub.test, ast.BoolOp) else (sub.test,)
            for cmp in comparisons:
                if not isinstance(cmp, ast.Compare):
                    continue
                sides = [cmp.left, *cmp.comparators]
                if not any(isinstance(x, ast.Attribute) and x.attr == "name" for x in sides):
                    continue
                vouched |= {
                    x.value
                    for x in sides
                    if isinstance(x, ast.Constant) and isinstance(x.value, str)
                }
    return frozenset(vouched)


def _importorskip_name(node: ast.stmt) -> str | None:
    """The package a module-scope ``pytest.importorskip("…")`` vouches for.

    ``importorskip`` at module scope stands the whole module down when the
    package is missing, which is the same outcome ``optional_extra`` gives, so
    an import below it is guarded in fact even though it is not in the house
    spelling (#1317). Only a literal argument can be read statically; anything
    computed is left as debt rather than assumed safe.
    """
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return None
    func = node.value.func
    name = getattr(func, "attr", None) or getattr(func, "id", None)
    if name != "importorskip" or not node.value.args:
        return None
    arg = node.value.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value.split(".")[0]
    return None


def _import_time_imports(tree: ast.Module):
    """Yield ``(lineno, top_level, guarded_names, target)`` per import-time import.

    ``target`` is the dotted module *and the name imported from it* —
    ``corvidae_cognition.fork_log.ForkLog`` for ``from corvidae_cognition
    .fork_log import ForkLog``, and ``corvidae_cognition.fork_log`` for ``import
    corvidae_cognition.fork_log``. That is what the ledger records, so a grant
    for one name does not pre-approve another name, or another module, of the
    same package (#1321).

    Descent is generic on purpose: whatever runs when a module is imported counts
    — module scope, class bodies, and compound statements such as ``with``,
    ``try``, ``if``, ``for``, ``while`` and ``match``. It stops at function and
    lambda bodies, whose imports run on call rather than at collection.
    ``if TYPE_CHECKING:`` is skipped because it never executes, and a relative
    import is skipped because an extra installs as a top-level package, so
    ``from .x import y`` cannot name one.
    """

    def walk(nodes, guarded):
        # Guards accumulate in statement order: a module-scope importorskip
        # vouches for the imports below it, not for the ones above it.
        scope = set(guarded)
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.If) and _is_type_checking(node.test):
                continue
            vouched = _importorskip_name(node)
            if vouched is not None:
                scope.add(vouched)
                continue
            if isinstance(node, ast.With):
                yield from walk(node.body, frozenset(scope) | _guarded_names(node))
                continue
            if isinstance(node, ast.Try):
                yield from walk(node.body, frozenset(scope) | _re_raise_guard_names(node))
                for branch in [*[h.body for h in node.handlers], node.orelse, node.finalbody]:
                    yield from walk(branch, frozenset(scope))
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.level:
                    continue
                for alias in node.names:
                    if isinstance(node, ast.Import):
                        target = alias.name
                    else:
                        # ``from pkg import sub`` may be importing a submodule,
                        # so the name inside is recorded: that spelling and
                        # ``import pkg.sub`` are one grant (#1321).
                        target = f"{node.module or ''}.{alias.name}".lstrip(".")
                    yield node.lineno, target.split(".")[0], frozenset(scope), target
                continue
            yield from walk(list(ast.iter_child_nodes(node)), frozenset(scope))

    yield from walk(tree.body, frozenset())


def _extra_import_names() -> set[str]:
    """Every import name an optional extra provides, read from the tree.

    `_REASONS` is the hand-written seed: the plugin packages that had module-scope
    imports when the guard helper was written, plus the package-shaped extras whose
    import name differs from the extra that provides them. No count is quoted here on
    purpose — the table grows with each guarded extra, and a stale figure in a
    docstring is a defect report waiting to happen (#1345). The point of this scan is
    that the next extra does not need to be remembered by hand. Each ``packages/*``
    distribution
    contributes its project name and any top-level package directory inside it,
    which is how the import name is recovered where it differs from the
    distribution (``corvidae-whatsapp`` ships ``corvidae_whatsapp``).
    """
    names = set(_REASONS)
    root = _TESTS_DIR.parent / "packages"
    for dist in sorted(root.iterdir()):
        manifest = dist / "pyproject.toml"
        if not manifest.is_file():
            continue
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        names.add(data["project"]["name"].replace("-", "_"))
        for child in sorted(dist.iterdir()):
            if (child / "__init__.py").is_file():
                names.add(child.name)

    # Extras whose distribution is third-party rather than a workspace package
    # (``acp``, ``discord``, ``emoji``) are invisible to the walk above, so the
    # extra key is the only clue to their import root — and that clue is wrong in
    # two directions, hence 2 filters: ``signal`` is a stdlib module name, and
    # ``cognition`` is this tree's own test package. Where a key's root differs from
    # the key in a way no walk can see (``signal`` → ``emoji``), the root is listed
    # by hand below.
    cfg = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    keys = {k.replace("-", "_") for k in cfg["project"]["optional-dependencies"]} - {"dev"}
    keys -= set(sys.stdlib_module_names) | _tree_local_names()
    keys.add("emoji")
    # A workspace member the root package depends on is in every install, so an
    # unguarded import of it cannot fail.
    required = {
        re.split(r"[ <>=!~;@\[]", dep, maxsplit=1)[0].replace("-", "_")
        for dep in cfg["project"]["dependencies"]
    }
    return (names | keys) - required


def _tree_local_names() -> set[str]:
    """Top-level names already importable from pytest's own ``pythonpath``.

    An extra key is a guess at an import root, and this tree collides with the
    guess: ``tests/cognition/__init__.py`` is empty and ``pythonpath`` includes
    ``tests``, so ``from cognition.test_redact_cascade import …`` is a sibling-test
    import inside the test tree, not an extra. Guarding it would add a skip that can
    never fire. The ``packages/*`` walk is exempt from this filter because those are
    declared workspace packages — so ``corvidae_restart`` stays enforced even though
    ``pythonpath`` also lists ``packages/corvidae-restart`` and it cannot error
    today. That asymmetry is deliberate, not an oversight.
    """
    cfg = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    entries = cfg["tool"]["pytest"]["ini_options"].get("pythonpath", [])
    found: set[str] = set()
    for entry in entries:
        directory = _REPO_ROOT / entry
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            if child.is_dir() and (child / "__init__.py").is_file():
                found.add(child.name)
            elif child.suffix == ".py" and child.name != "conftest.py":
                found.add(child.stem)
    return found


def _scanned_files() -> list[pathlib.Path]:
    """Every module the test tree can run at import time.

    Wider than pytest's collection pattern, in two directions: the
    ``tests/`` tree, and each workspace package's own ``tests/`` directory
    (``packages/*/tests/``), which CI runs under no job at all. ``conftest.py`` and
    package ``__init__.py`` are imported during collection whether or not they
    match ``test_*.py``; a ``*_child.py`` helper is only safe while nothing
    imports it in-process; and a package test dir holds the same shape of import
    (#1287 cites ``packages/corvidae-vision/tests/test_vision.py`` as already
    correct, and today it is not). Recording all of it in the ledger costs a few
    lines and leaves no silent hole. Paths are repo-root-relative. Only
    ``__pycache__`` is skipped.
    """
    return [
        path
        for path in sorted(_TESTS_DIR.rglob("*.py"))
        + sorted(_REPO_ROOT.glob("packages/*/tests/**/*.py"))
        if "__pycache__" not in path.parts
    ]


#: Every module-scope import of an optional extra's package that currently sits
#: outside an ``optional_extra()`` guard, as ``relative/path.py:package``. This is
#: A ledger of existing debt, not an exemption: an import whose file-and-package
#: pair is absent here fails the test, and fixing one means deleting its line in
#: the same commit. Keyed without line numbers because those shift with any
#: unrelated edit above them.
#:
#: **Empty since #1313.** The last 140 entries were all under `tests/cognition`,
#: where a guard matters even though the directory's conftest already ignores
#: those modules when the extra is absent: `collect_ignore` covers directory
#: collection, so naming one file on the command line still reached its module
#: scope, and an absent extra there was a collection error rather than a named
#: skip. Measured before the wrap: `pytest tests/cognition/test_appraisal_fork.py`
#: with `corvidae_cognition` hidden by a meta-path finder → `1 error during
#: collection`; after → `1 skipped`.
_UNGUARDED_DEBT: frozenset[str] = frozenset()


def _tree_unguarded_sites() -> dict[str, int]:
    """``relative/path.py:dotted.module`` → how many sites import it unguarded.

    The count is what a repeated key needs: one ledger line per grant, and an
    extra import in a file that already lists that module changes the count
    without adding a key (#1321).
    """
    extra_names = _extra_import_names()
    found: dict[str, int] = {}
    for path in _scanned_files():
        tree = ast.parse(path.read_text(), filename=str(path))
        relative = path.relative_to(_REPO_ROOT).as_posix()
        for _lineno, top, guarded, target in _import_time_imports(tree):
            if top in extra_names and top not in guarded:
                key = f"{relative}:{target}"
                found[key] = found.get(key, 0) + 1
    return found


def _ledger_grants() -> dict[str, int]:
    """Parse ``_UNGUARDED_DEBT`` into ``"path.py:dotted.module" -> count``.

    An entry with no ``#N`` grants one site, which keeps the common line short;
    ``#N`` states how many sites the ledger tolerates for that file and module,
    so a repeated key cannot quietly pre-approve a new import (#1321).
    """
    grants: dict[str, int] = {}
    for entry in _UNGUARDED_DEBT:
        key, _, count = entry.partition("#")
        grants[key] = grants.get(key, 0) + int(count or 1)
    return grants


def test_no_new_unguarded_extra_imports():
    """No test-tree module may import an extra's package unguarded, beyond debt.

    The hole that makes this necessary (#1287):
    ``tests/test_context_panel/test_render_smoke.py`` stood itself down with
    ``pytest.importorskip("playwright.async_api")`` and then imported
    ``context_panel`` bare. Where Playwright is installed and the extra is not,
    that is a collection error; where Playwright is absent the earlier skip hides
    it, and the ``web-smoke`` job installs both, so CI could never see it.
    Repairing the one reported file would leave the class open, so the predicate
    is structural, and it reads its own scope from the tree instead of a list
    somebody has to remember: the enforced names come from ``packages/*`` plus the
    root ``[project.optional-dependencies]`` minus stdlib collisions plus
    ``_REASONS``, and the scanned files are everything under ``tests/`` that can
    be imported at collection time.

    What it cannot see, stated rather than implied: a dynamic import
    (``importlib.import_module("context_panel")``), an extra reached through a
    re-export elsewhere, and an extra whose import root differs from its key
    without being a workspace package. A relative import is not a gap — extras
    install as top-level packages, so ``from .x import y`` cannot name one. A
    guard counts only in the house spelling ``with optional_extra("<literal
    name>")``; a wrapper around the helper or a name held in a constant reads as
    unguarded. That strictness is deliberate — one spelling is what keeps a skip
    honest about the exact module that is missing.
    """
    sites = _tree_unguarded_sites()
    granted = _ledger_grants()
    new_debt = sorted(
        f"{key} (x{count})" for key, count in sites.items()
        if count > granted.get(key, 0)
    )
    assert not new_debt, (
        "new unguarded extra imports (wrap them in "
        '"with optional_extra("<name>"):" before the import):\n  '
        + "\n  ".join(new_debt)
    )


def test_ledger_has_no_stale_entries():
    """A ledger line is a standing grant, so it must not outlive its import.

    Dropping these to a warning (#1320) let a stale ``path:package`` line keep
    pre-approving its file: the pair stayed in the ledger, so a *new* unguarded
    import of that package in that file compared as already-known and passed
    (#1321). Split out as its own test rather than folded back into the scan so
    the failure names whose fault it is: ledger drift, not the diff that
    happened to run first. Delete the lines it names.
    """
    sites = _tree_unguarded_sites()
    stale = sorted(
        f"{key} (granted x{grant}, found x{sites.get(key, 0)})"
        for key, grant in _ledger_grants().items()
        if sites.get(key, 0) < grant
    )
    assert not stale, (
        "stale _UNGUARDED_DEBT entries — ledger drift, not your change. The "
        "tree guards these imports or no longer has them, and a line left "
        "behind pre-approves its file; delete these from _UNGUARDED_DEBT:\n  "
        + "\n  ".join(stale)
    )


_HIDE_PLUGIN = """
import sys

class _Hide:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "context_panel":
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
        return None

sys.meta_path.insert(0, _Hide())
"""


def test_render_smoke_skips_rather_than_errors_without_context_panel(tmp_path):
    """#1287: playwright being present is not evidence that context_panel is.

    ``test_render_smoke.py`` skipped cleanly for a missing playwright and then
    imported ``context_panel`` unguarded, so a venv with playwright but without
    the extra errored at collection -- the failure mode #1281 is about. This
    collects the real module with the extra hidden and requires a clean exit.
    """
    # Without Playwright the module skips at its own importorskip and collection
    # exits 5 for that reason instead: the base job would pass this test on
    # the wrong skip. Require the environment the assertion is about.
    pytest.importorskip("playwright.async_api")
    (tmp_path / "hide_context_panel.py").write_text(_HIDE_PLUGIN)
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "hide_context_panel",
         "--collect-only", "-q", "-rs",
         "tests/test_context_panel/test_render_smoke.py"],
        cwd=root, env=env, capture_output=True, text=True,
    )
    assert "ERROR" not in proc.stdout, proc.stdout
    # 0 or 5 ("no tests collected"): the module-level skip is the wanted
    # outcome, and either way collection must not have errored.
    assert proc.returncode in (0, 5), proc.stdout + proc.stderr
    # Not just "collected nothing": the reason must be the missing extra. Compared
    # against the table's own line rather than a copy of it, so the sweep below has
    # no hand-written shape left to flag.
    assert _reason("context_panel") in proc.stdout, proc.stdout


def _hide_plugin_source(pkg: str) -> str:
    """A metapath hook that makes ``pkg`` unreadable, one file per package.

    The shape of ``_HIDE_PLUGIN`` above, generalized: the hidden name is the
    top-level extra, so sub-imports (``corvidae_cognition.goals``) are covered
    by hiding ``corvidae_cognition``.
    """
    return f"""
import sys

class _Hide:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "{pkg}":
            raise ModuleNotFoundError(f"No module named '{{name}}'", name=name)
        return None

sys.meta_path.insert(0, _Hide())
"""


def _collect_only_hidden(tmp_path, pkg: str, target: str):
    """Collect ``target`` in a subprocess with ``pkg`` hidden; the module must
    skip with its own _REASONS line, not error at collection."""
    (tmp_path / "sitecustomize.py").write_text(_hide_plugin_source(pkg))
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    return subprocess.run(
        [sys.executable, "-P", "-m", "pytest", "--collect-only", "-q", "-rs", target],
        cwd=root, env=env, capture_output=True, text=True,
    )


@pytest.mark.parametrize("pkg,target,requires", [
    ("rss_reader", "packages/rss-reader/tests/test_rss_reader.py", ("rss_reader",)),
    ("corvidae_restart", "tests/corvidae_restart/test_restart.py", ("corvidae_restart",)),
    ("corvidae_alignment", "tests/test_alignment/test_alignment_lens.py", ("corvidae_alignment",)),
    ("corvidae_cognition", "tests/test_goals_notify/test_goals_notify.py", ("corvidae_cognition",)),
    ("corvidae_cognition", "tests/test_planning/test_planning_lens.py", ("corvidae_cognition", "corvidae_planning")),
    ("corvidae_planning", "tests/test_planning/test_planning_lens.py", ("corvidae_cognition", "corvidae_planning")),
    ("corvidae_timepiece", "tests/test_timepiece/test_timepiece.py", ("corvidae_timepiece",)),
])
def test_remainder_module_skips_rather_than_errors_without_its_extra(tmp_path, pkg, target, requires):
    """#1313 remainders: each guarded module stands itself down with its own
    _REASONS line when its extra is hidden, the way the context_panel witness
    above pins for the #1287 file. A collection ERROR here is the unguarded
    import the ledger line was standing in for. The hide is only the wanted
    absence when the file's other extras are present — a planning_lens run
    with cognition missing would skip at the first guard and print the
    wrong reason — so the witness gates on the file's full requires set."""
    for mod in requires:
        pytest.importorskip(mod)
    proc = _collect_only_hidden(tmp_path, pkg, target)
    assert "ERROR" not in proc.stdout, proc.stdout
    # 0 or 5 ("no tests collected"): the module-level skip is the wanted
    # outcome, and either way collection must not have errored.
    assert proc.returncode in (0, 5), proc.stdout + proc.stderr
    assert _reason(pkg) in proc.stdout, proc.stdout


@pytest.mark.parametrize("pkg,target,requires", [
    ("rss_reader", "packages/rss-reader/tests/test_rss_reader.py", ("rss_reader",)),
    ("corvidae_restart", "tests/corvidae_restart/test_restart.py", ("corvidae_restart",)),
    ("corvidae_alignment", "tests/test_alignment/test_alignment_lens.py", ("corvidae_alignment",)),
    ("corvidae_cognition", "tests/test_goals_notify/test_goals_notify.py", ("corvidae_cognition",)),
    ("corvidae_cognition", "tests/test_planning/test_planning_lens.py", ("corvidae_cognition", "corvidae_planning")),
    ("corvidae_planning", "tests/test_planning/test_planning_lens.py", ("corvidae_cognition", "corvidae_planning")),
    ("corvidae_timepiece", "tests/test_timepiece/test_timepiece.py", ("corvidae_timepiece",)),
])
def test_remainder_module_collects_with_its_extra_installed(tmp_path, pkg, target, requires):
    """Positive control for the hidden-extra witness above: with every extra
    the file requires installed, the module must import (not skip). A guard
    that skips forever would pass the hidden witness and lose this one.
    importorskip keeps the control honest in an environment that lacks one
    of the file's extras, where the skip is the wanted outcome and there is
    nothing to control for."""
    for mod in requires:
        pytest.importorskip(mod)
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-P", "-m", "pytest", "--collect-only", "-q", "-rs", target],
        cwd=root, capture_output=True, text=True,
    )
    assert "ERROR" not in proc.stdout, proc.stdout
    # rc 0, not (0, 5): with the extras installed the module must collect its
    # tests, not silently collect nothing. The (0, 5) slack belongs to the
    # hidden witness, where a module-level skip legitimately collects zero.
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _reason(pkg) not in proc.stdout, proc.stdout


@pytest.mark.parametrize("child", [
    "tests/preflight_cleanup_child.py",
    "tests/preflight_failed_load_child.py",
    "tests/preflight_leak_child.py",
    "tests/preflight_report_child.py",
])
def test_preflight_child_runs_with_corvidae_restart_installed(tmp_path, child):
    """Positive control for the child skip witness: with the extra installed,
    the child must not stand down at the guard — the skip reason must be
    absent from its output. (The docstring once promised "argv handling, a
    usage error"; the assertion is the reason's absence, which is what a
    guard that skips forever would print.)"""
    pytest.importorskip("corvidae_restart")
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-P", str(root / child)],
        capture_output=True, text=True,
    )
    combined = proc.stdout + proc.stderr
    assert _reason("corvidae_restart") not in combined, combined


@pytest.mark.parametrize("child", [
    "tests/preflight_cleanup_child.py",
    "tests/preflight_failed_load_child.py",
    "tests/preflight_leak_child.py",
    "tests/preflight_report_child.py",
])
def test_preflight_child_skips_rather_than_errors_without_corvidae_restart(tmp_path, child):
    """The children are scripts, not collected modules: with the extra hidden,
    their module-scope guard must raise the named skip before argv parsing,
    not a bare ModuleNotFoundError. sitecustomize is the plugin route a bare
    python has; the parent (test_preflight.py) runs each child as a
    subprocess, so the skip is what a child prints when it is ever launched
    in an environment without the extra."""
    (tmp_path / "sitecustomize.py").write_text(_hide_plugin_source("corvidae_restart"))
    root = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), str(root), os.environ.get("PYTHONPATH", "")]
        ),
    }
    proc = subprocess.run(
        [sys.executable, "-P", str(root / child)],
        env=env, capture_output=True, text=True,
    )
    assert "No module named" not in proc.stderr, proc.stderr
    assert _reason("corvidae_restart") in proc.stderr, proc.stderr


def test_a_stale_ledger_entry_names_the_lines_and_fails(monkeypatch):
    """#1321: it must fail, and the message must say it is ledger drift."""
    stale = "tests/cognition/gone.py:corvidae_cognition"
    monkeypatch.setattr(
        sys.modules[__name__], "_UNGUARDED_DEBT", _UNGUARDED_DEBT | {stale}
    )
    with pytest.raises(AssertionError) as excinfo:
        test_ledger_has_no_stale_entries()
    message = str(excinfo.value)
    assert stale in message
    assert "ledger drift, not your change" in message


def _imports_of(source: str):
    return list(_import_time_imports(ast.parse(source)))


def test_module_scope_importorskip_vouches_for_its_package():
    """#1317: ``pytest.importorskip("<pkg>")`` at module scope is a guard.

    It stands the whole module down when the package is missing, which is the
    outcome ``optional_extra`` gives; only the spelling differs.
    """
    entries = _imports_of(
        "import pytest\n"
        "pytest.importorskip('corvidae_vision')\n"
        "from corvidae_vision import Vision\n"
    )
    first = next(e for e in entries if e[1] == "corvidae_vision")
    lineno, guarded = first[0], first[2]
    assert lineno == 3
    assert "corvidae_vision" in guarded


def test_importorskip_for_a_different_package_vouches_for_nothing():
    """A skip on one package must not launder an import of another."""
    entries = _imports_of(
        "import pytest\n"
        "pytest.importorskip('playwright.async_api')\n"
        "from corvidae_vision import Vision\n"
    )
    guarded = next(e for e in entries if e[1] == "corvidae_vision")[2]
    assert "corvidae_vision" not in guarded


def test_importorskip_vouches_only_for_the_imports_below_it():
    """Order matters: a skip after the import cannot have guarded it."""
    entries = _imports_of(
        "from corvidae_vision import Vision\n"
        "import pytest\n"
        "pytest.importorskip('corvidae_vision')\n"
    )
    guarded = next(e for e in entries if e[1] == "corvidae_vision")[2]
    assert "corvidae_vision" not in guarded


def test_the_ledger_literal_has_no_duplicate_lines():
    """A duplicate entry is invisible in the frozenset, so check the source.

    #1321 measured the literal holding two lines its set had already collapsed.
    """
    source = pathlib.Path(__file__).read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        if not any(getattr(t, "id", "") == "_UNGUARDED_DEBT" for t in targets):
            continue
        value = node.value
        if not isinstance(value, ast.Call):
            continue
        # An empty ledger (#1313 wrapped the last entries) is `frozenset()`,
        # with no literal to read duplicates from, and nothing to duplicate.
        entries = [e.value for e in value.args[0].elts] if value.args else []
        break
    else:  # pragma: no cover - the assignment moved
        raise AssertionError("_UNGUARDED_DEBT literal not found")
    duplicates = sorted({e for e in entries if entries.count(e) > 1})
    assert not duplicates, f"duplicate _UNGUARDED_DEBT lines: {duplicates}"


def test_a_second_site_of_a_granted_key_needs_its_count(monkeypatch):
    """The ``#N`` count is what a repeated key relies on (#1321).

    Without ``#N`` a ledger line grants exactly one site, so a second unguarded
    import of the same dotted module in the same file has to show up as new
    debt. This drives the arithmetic directly so the branch is pinned by a test
    rather than by a manual run in a dirty worktree.
    """
    key = "tests/cognition/example.py:corvidae_cognition.goals"
    monkeypatch.setattr(sys.modules[__name__], "_tree_unguarded_sites", lambda: {key: 2})
    monkeypatch.setattr(sys.modules[__name__], "_UNGUARDED_DEBT", frozenset({key}))
    with pytest.raises(AssertionError) as excinfo:
        test_no_new_unguarded_extra_imports()
    assert f"{key} (x2)" in str(excinfo.value)

    monkeypatch.setattr(sys.modules[__name__], "_UNGUARDED_DEBT", frozenset({f"{key}#2"}))
    test_no_new_unguarded_extra_imports()  # granted at that count: no failure

    monkeypatch.setattr(sys.modules[__name__], "_tree_unguarded_sites", lambda: {key: 1})
    with pytest.raises(AssertionError) as excinfo:
        test_ledger_has_no_stale_entries()
    assert "granted x2, found x1" in str(excinfo.value)


def test_no_skip_reason_is_written_outside_the_table():
    """Every skip line of the table's shape is generated by the table (#1348).

    The table owns the wording so a skip line names an installable extra and the
    command for it. A hand-written reason is how the acp marker escaped that for a
    release: it read "the ACP transport cannot be imported", so a green skip told
    the reader nothing to do. This reads the string constants of every tracked
    `.py` file and fails on any that has the table's shape outside
    `_optional_extras.py`. Tracked files only: a walk of the directory also reads
    every checkout under an ignored directory, and times out on them.

    Read through the AST rather than the file text, so an offender written as
    adjacent literals ("... extra not " "installed; ...") is still one constant
    here and is still caught, and so this test's own prose — which names the shape
    in pieces — never matches itself.

    What it enforces is a phrase convention: it catches a reason that *has* the
    table's shape and was written by hand. A hand-written reason in different words
    ("optional acp extra is missing; install it") passes, because no sweep can tell
    an honest sentence from a dishonest one — only the table can promise the extra
    and the command are named. That limit is the reason the sibling sweep checks
    structure (`optional_extra(...)` call sites) rather than prose.
    """
    pattern = re.compile(r"optional\s+\S+\s+extra not installed")
    table = (_TESTS_DIR / "_optional_extras.py").resolve()
    offenders: list[str] = []
    scanned = 0
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "*.py"],
        cwd=_REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    for rel in filter(None, tracked.split("\0")):
        path = _REPO_ROOT / rel
        if path.resolve() == table:
            continue  # the table is where the shape is allowed to live
        scanned += 1
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue  # a file this tree cannot parse is not this test's business
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and pattern.search(node.value)
            ):
                offenders.append(f"{rel}:{node.lineno}")
    assert scanned, "read no .py file in the tree; this sweep scanned nothing"
    assert not offenders, (
        f"hand-written skip reasons outside tests/_optional_extras.py: {offenders} — "
        "add the module to _EXTRAS and use requires_extra()/optional_extra() so the "
        "line names the extra and the command (#1348)"
    )
