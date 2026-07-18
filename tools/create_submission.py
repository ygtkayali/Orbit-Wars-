#!/usr/bin/env python3
"""Build a single-file Kaggle submission from main.py and main_agent."""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path


BOOTSTRAP = r'''
# ---- bundled main_agent package bootstrap ----
import sys as _submission_sys
import types as _submission_types


_MAIN_AGENT_SOURCES = {sources}
_MAIN_AGENT_PACKAGE = {package_name!r}


def _ensure_package(_name):
    _full_name = _MAIN_AGENT_PACKAGE if not _name else _MAIN_AGENT_PACKAGE + "." + _name
    _module = _submission_sys.modules.get(_full_name)
    if _module is None:
        _module = _submission_types.ModuleType(_full_name)
        _module.__file__ = "<submission.py:" + _full_name + ">"
        _module.__path__ = []
        _module.__package__ = _full_name
        _submission_sys.modules[_full_name] = _module
        if _name:
            _parent_name, _, _attr = _full_name.rpartition(".")
            setattr(_submission_sys.modules[_parent_name], _attr, _module)
    return _module


def _load_main_agent_module(_name):
    _full_name = _MAIN_AGENT_PACKAGE + "." + _name
    _module = _submission_types.ModuleType(_full_name)
    _module.__file__ = "<submission.py:" + _full_name + ">"
    _module.__package__ = _full_name.rpartition(".")[0]
    _submission_sys.modules[_full_name] = _module
    exec(compile(_MAIN_AGENT_SOURCES[_name], _module.__file__, "exec"), _module.__dict__)
    _parent_name, _, _attr = _full_name.rpartition(".")
    setattr(_submission_sys.modules[_parent_name], _attr, _module)
    return _module


_ensure_package("")
for _package_name in {package_modules!r}:
    _ensure_package(_package_name)

for _module_name in {module_order!r}:
    _full_module_name = _MAIN_AGENT_PACKAGE + "." + _module_name
    if _full_module_name not in _submission_sys.modules:
        _load_main_agent_module(_module_name)

for _init_name in {init_modules!r}:
    _package_suffix = "" if _init_name == "__init__" else _init_name[: -len(".__init__")]
    _package_module_name = _MAIN_AGENT_PACKAGE if not _package_suffix else _MAIN_AGENT_PACKAGE + "." + _package_suffix
    exec(
        compile(_MAIN_AGENT_SOURCES[_init_name], "<submission.py:" + _package_module_name + ".__init__>", "exec"),
        _submission_sys.modules[_package_module_name].__dict__,
    )

for _cleanup_name in (
    "_ensure_package",
    "_load_main_agent_module",
    "_package_name",
    "_module_name",
    "_full_module_name",
    "_init_name",
    "_package_suffix",
    "_package_module_name",
    "_cleanup_name",
    "_submission_types",
):
    globals().pop(_cleanup_name, None)
# ---- end bundled main_agent package bootstrap ----
'''


def _module_name_for_path(package_dir: Path, path: Path) -> str:
    rel = path.relative_to(package_dir)
    parts = rel.with_suffix("").parts
    return ".".join(parts)


def _is_package_init(module_name: str) -> bool:
    return module_name == "__init__" or module_name.endswith(".__init__")


def _package_name_for_init(module_name: str) -> str:
    if module_name == "__init__":
        return ""
    return module_name[: -len(".__init__")]


def _relative_import_base(module_name: str, level: int) -> str:
    parts = [] if module_name == "__init__" else module_name.split(".")
    if not _is_package_init(module_name):
        parts = parts[:-1]
    if level > 1:
        parts = parts[: -(level - 1)]
    return ".".join(parts)


def _dependency_name(base: str, imported: str | None) -> str:
    if imported:
        return f"{base}.{imported}" if base else imported
    return base


def _local_dependencies(module_name: str, source: str, known_modules: set[str]) -> set[str]:
    deps = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            base = _relative_import_base(module_name, node.level)
            if node.module:
                candidate = _dependency_name(base, node.module)
                if candidate in known_modules:
                    deps.add(candidate)
                package_init = f"{candidate}.__init__"
                if package_init in known_modules:
                    deps.add(package_init)
            else:
                for alias in node.names:
                    candidate = _dependency_name(base, alias.name)
                    if candidate in known_modules:
                        deps.add(candidate)
        elif node.module and node.module.startswith("main_agent."):
            candidate = node.module[len("main_agent."):]
            if candidate in known_modules:
                deps.add(candidate)
    deps.discard(module_name)
    return deps


def _topological_module_order(sources: dict[str, str]) -> list[str]:
    non_init = [name for name in sources if not _is_package_init(name)]
    known_non_init = set(non_init)
    deps = {
        name: _local_dependencies(name, sources[name], known_non_init)
        for name in non_init
    }
    ordered = []
    ready = sorted(name for name in non_init if not deps[name])
    while ready:
        name = ready.pop(0)
        ordered.append(name)
        for other in sorted(non_init):
            if name not in deps[other]:
                continue
            deps[other].remove(name)
            if not deps[other] and other not in ordered and other not in ready:
                ready.append(other)
                ready.sort()
    if len(ordered) != len(non_init):
        remaining = sorted(name for name in non_init if name not in ordered)
        raise RuntimeError(
            "Could not resolve main_agent module order; dependency cycle among: "
            + ", ".join(remaining)
        )
    return ordered


def _read_sources(project_root: Path) -> dict[str, str]:
    package_dir = project_root / "main_agent"
    sources = {}
    for path in sorted(package_dir.rglob("*.py")):
        module_name = _module_name_for_path(package_dir, path)
        sources[module_name] = path.read_text(encoding="utf-8")
    return sources


def _package_name_for_output(output_path: Path) -> str:
    stem = re.sub(r"\W+", "_", output_path.stem).strip("_")
    if not stem:
        stem = "submission"
    if stem[0].isdigit():
        stem = "_" + stem
    return f"_orbit_wars_{stem}_main_agent"


def _rewrite_main_imports(main_source: str, package_name: str) -> str:
    return (
        main_source
        .replace("from main_agent.", f"from {package_name}.")
        .replace("import main_agent.", f"import {package_name}.")
    )


def _ensure_agent_alias(main_source: str) -> str:
    """Inject `_agent = _agent_module.agent` after the _agent_module assignment.

    test_agent.py resets per-game state by looking up `_agent` in the wrapper's
    globals. Wrappers that load the bundled agent via importlib into `_agent_module`
    must also expose the function as `_agent` so the reset path reaches the correct
    namespace. No-op when the alias is already present.
    """
    if "_agent_module" not in main_source:
        return main_source
    if re.search(r"^_agent\s*=", main_source, re.MULTILINE):
        return main_source
    return re.sub(
        r"(_agent_module\s*=\s*[^\n]+\n)",
        r"\1_agent = _agent_module.agent\n",
        main_source,
        count=1,
    )


def build_submission(project_root: Path, output_path: Path) -> None:
    sources = _read_sources(project_root)
    module_order = _topological_module_order(sources)
    init_modules = sorted(
        (name for name in sources if _is_package_init(name)),
        key=lambda name: (name.count("."), name),
        reverse=True,
    )
    package_modules = sorted(
        _package_name_for_init(name)
        for name in init_modules
        if _package_name_for_init(name)
    )
    package_name = _package_name_for_output(output_path)
    main_source = _ensure_agent_alias(_rewrite_main_imports(
        (project_root / "main.py").read_text(encoding="utf-8"),
        package_name,
    ))
    bootstrap = BOOTSTRAP.format(
        sources=repr(sources),
        module_order=module_order,
        init_modules=init_modules,
        package_modules=package_modules,
        package_name=package_name,
    )
    output = (
        "# Auto-generated by tools/create_submission.py.\n"
        "# Do not edit this file directly; edit main.py or main_agent/*.py instead.\n\n"
        f"{bootstrap}\n\n"
        "# ---- bundled main.py ----\n"
        f"{main_source.rstrip()}\n"
    )
    output_path.write_text(output, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a single submission.py from main.py and main_agent/*.py."
    )
    parser.add_argument(
        "-o",
        "--output",
        default="submission.py",
        help="Output file path, relative to the project root unless absolute.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    build_submission(project_root, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
