#!/usr/bin/env python3
"""Lists the classes, methods and functions of each module of diffractio.

Writes docs/functions.rst, included in the Statistics page. It can be run from any folder:

    python docs/list_functions.py

Methods and functions whose name starts with _ (such as __init__ or __draw_field__) are
counted as internal and listed apart from the public ones.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def module_contents(path: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Classes with their methods, and functions defined at the top level of a module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes, functions = {}, []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
    return classes, functions


def split(names: list[str]) -> tuple[list[str], list[str]]:
    """Public and internal (starting with _) names, each sorted."""
    return sorted(n for n in names if not n.startswith("_")), sorted(n for n in names if n.startswith("_"))


def names_text(names: list[str], indent: str) -> list[str]:
    return [f"{indent}- {name}" for name in names]


def main():
    modules = sorted((ROOT / "diffractio").glob("*.py"))
    text = ["Functions", "=========", ""]
    summary = []
    for path in modules:
        classes, functions = module_contents(path)
        if not classes and not functions:
            continue
        text += [path.name, "-" * len(path.name), ""]
        num_methods = 0
        for name, methods in classes.items():
            public, internal = split(methods)
            num_methods += len(methods)
            text += [f"Class **{name}**: {len(public)} methods, {len(internal)} internal", ""]
            text += names_text(public, "  ") + [""]
            if internal:
                text += ["  Internal: " + ", ".join(internal), ""]
        if functions:
            public, internal = split(functions)
            text += [f"Functions: {len(public)}, {len(internal)} internal", ""]
            text += names_text(public, "  ") + [""]
            if internal:
                text += ["  Internal: " + ", ".join(internal), ""]
        summary.append((path.name, len(classes), num_methods, len(functions)))

    width = max(len("Module"), *(len(row[0]) for row in summary))
    line = f"{'=' * width}  {'=' * 8}  {'=' * 8}  {'=' * 9}"
    totals = ("**Total**", *(sum(row[i] for row in summary) for i in (1, 2, 3)))
    text += [
        "Summary",
        "-------",
        "",
        line,
        f"{'Module':{width}}  {'Classes':>8}  {'Methods':>8}  {'Functions':>9}",
        line,
    ]
    text += [f"{name:{width}}  {c:>8}  {m:>8}  {f:>9}" for name, c, m, f in summary + [totals]]
    text += [line, ""]
    (DOCS / "functions.rst").write_text("\n".join(text), encoding="utf-8")
    print(f"{len(summary)} modules: {totals[1]} classes, {totals[2]} methods, {totals[3]} functions")


if __name__ == "__main__":
    main()
