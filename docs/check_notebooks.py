#!/usr/bin/env python3
"""Executes the documentation notebooks affected by the changes in diffractio.

A notebook is affected when it uses a module that changed, or a module that depends on it
(imports inside the package), or when the notebook itself changed. The modules used by a
notebook are deduced from its Diffractio(kind, frame, x=..., y=..., z=...) calls and its
imports of diffractio modules.

Notebooks are executed in their own folder and are not saved. %matplotlib qt and widget
are replaced by inline, so no window is opened.

Examples (from the root of the repository):

    python docs/check_notebooks.py                 # notebooks affected by uncommitted changes
    python docs/check_notebooks.py --since main    # affected by the changes since main
    python docs/check_notebooks.py --list          # only list them
    python docs/check_notebooks.py --all           # all the notebooks
    python docs/check_notebooks.py docs/source/examples_scalar/talbot_effect.ipynb
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "diffractio"
NOTEBOOKS = ROOT / "docs" / "source"

COORDINATES = re.compile(r"\b([xyz])\s*=\s*(?!None\b)")
FACTORY_CALL = re.compile(
    r"Diffractio\(\s*['\"](scalar|vector)['\"]\s*,\s*['\"](source|mask|field)['\"]([^)]*)\)", re.S
)
AXES = re.compile(r"axes\s*=\s*['\"](X|XY|XZ|XYZ|Z)['\"]")
IMPORT = re.compile(r"^\s*(?:from\s+diffractio\.(\w+)\s+import|import\s+diffractio\.(\w+))", re.M)


def package_imports() -> dict[str, set[str]]:
    """Modules of the package imported by each module of the package.

    Imports at the top of the module count. Imports inside functions count only for utils_*
    modules (optional modules such as utils_dxf or utils_drawing3D are imported there): the
    classes imported inside functions only build the returned objects, and counting them would
    make every module depend on every class.
    """
    graph = {}
    for path in PACKAGE.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top = {id(node) for node in tree.body}
        imported = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level == 1 and node.module:
                module = node.module.split(".")[0]
            elif node.module and node.module.startswith("diffractio."):
                module = node.module.split(".")[1]
            else:
                continue
            if id(node) in top or module.startswith("utils_"):
                imported.add(module)
        graph[path.stem] = imported - {path.stem}
    return graph


def dependents(changed: set[str], graph: dict[str, set[str]]) -> set[str]:
    """Changed modules and every module that imports them, directly or not."""
    affected = set(changed)
    while True:
        new = {module for module, imported in graph.items() if imported & affected} - affected
        if not new:
            return affected
        affected |= new


def factory_modules() -> dict[tuple[str, str, str], str]:
    """Module of each class created by Diffractio, indexed by (kind, frame, axes)."""
    sys.path.insert(0, str(ROOT))
    from diffractio.diffractio import _CLASSES

    return {key: cls.__module__.split(".")[-1] for key, cls in _CLASSES.items()}


def notebook_code(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")


def modules_used(code: str, classes: dict[tuple[str, str, str], str]) -> set[str]:
    """Modules of diffractio used by the code of a notebook."""
    used = {a or b for a, b in IMPORT.findall(code)} - {"diffractio"}
    for kind, frame, arguments in FACTORY_CALL.findall(code):
        axes = AXES.search(arguments)
        if axes:
            axes = axes.group(1)
        else:
            given = {c for c in COORDINATES.findall(arguments)}
            axes = "".join(c.upper() for c in "xyz" if c in given)
        module = classes.get((kind, frame, axes))
        if module:
            used.add(module)
    if "Diffractio.load(" in code:  # the class is only known when the file is read
        used |= set(classes.values())
    return used


def changed_files(since: str) -> list[str]:
    """Files changed since a git reference (committed or not) and untracked files."""
    diff = subprocess.run(["git", "diff", "--name-only", since], cwd=ROOT, capture_output=True, text=True, check=True)
    new = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return [f for f in (diff.stdout + new.stdout).splitlines() if f]


def select_notebooks(since: str) -> tuple[list[Path], set[str]]:
    files = changed_files(since)
    changed_modules = {Path(f).stem for f in files if f.startswith("diffractio/") and f.endswith(".py")}
    affected = dependents(changed_modules, package_imports()) if changed_modules else set()
    classes = factory_modules()
    selected = []
    for path in sorted(NOTEBOOKS.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        relative = str(path.relative_to(ROOT))
        if relative in files or modules_used(notebook_code(path), classes) & affected:
            selected.append(path)
    return selected, changed_modules


def execute(path: Path, timeout: int) -> dict:
    """Executes a notebook without saving it. Returns status, time and first error."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.source = re.sub(r"(?m)^%matplotlib\s+\w+.*$", "%matplotlib inline", cell.source)
    client = NotebookClient(
        notebook, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}
    )
    start = time.time()
    result = {"notebook": str(path.relative_to(ROOT)), "status": "ok"}
    try:
        client.execute()
    except CellExecutionError:
        for index, cell in enumerate(notebook.cells):
            errors = [o for o in cell.get("outputs", []) if o.get("output_type") == "error"]
            if errors:
                result.update(status="error", cell=index, error=f"{errors[0]['ename']}: {errors[0]['evalue']}"[:300])
                break
    except CellTimeoutError:
        result.update(status="timeout")
    except DeadKernelError as error:
        result.update(status="dead kernel", error=str(error)[:300])
    result["seconds"] = round(time.time() - start, 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebooks", nargs="*", help="notebooks to execute (default: the affected ones)")
    parser.add_argument("--since", default="HEAD", help="git reference to compare with (default: HEAD)")
    parser.add_argument("--all", action="store_true", help="execute all the notebooks")
    parser.add_argument("--list", action="store_true", help="only list the notebooks, without executing them")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per cell (default: 600)")
    parser.add_argument("--results", help="file .jsonl where each result is appended")
    args = parser.parse_args()

    if args.notebooks:
        selected = [Path(n).resolve() for n in args.notebooks]
    elif args.all:
        selected = sorted(p for p in NOTEBOOKS.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
    else:
        selected, changed = select_notebooks(args.since)
        print(f"changed modules since {args.since}: {', '.join(sorted(changed)) or 'none'}")
    print(f"{len(selected)} notebooks")

    if args.list:
        for path in selected:
            print(" ", path.relative_to(ROOT))
        return

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
    failed = 0
    for path in selected:
        result = execute(path, args.timeout)
        failed += result["status"] != "ok"
        print(
            f"{result['status']:11} {result['seconds']:7.1f} s  {result['notebook']}  {result.get('error', '')}",
            flush=True,
        )
        if args.results:
            with open(args.results, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"\n{len(selected) - failed} ok, {failed} with errors")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
