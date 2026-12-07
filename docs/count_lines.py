#!/usr/bin/env python3
"""Counts the lines of the Python modules and notebooks of diffractio.

Writes docs/files_python.rst and docs/files_jupyter.rst, included in the Statistics page.
It can be run from any folder:

    python docs/count_lines.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def python_lines(path: Path) -> tuple[int, int]:
    """Total lines and lines of code (not blank and not comments) of a Python file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    code = [line for line in lines if line.strip() and not line.strip().startswith("#")]
    return len(lines), len(code)


def notebook_lines(path: Path) -> tuple[int, int]:
    """Number of code cells and lines of code of a notebook (outputs and metadata are not counted)."""
    cells = [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    code = [line for c in cells for line in "".join(c["source"]).splitlines() if line.strip()]
    return len(cells), len(code)


def table(title: str, header: tuple[str, str, str], rows: list[tuple[str, int, int]]) -> str:
    """Text of a rst page with a table and the totals."""
    rows = rows + [("**Total**", sum(r[1] for r in rows), sum(r[2] for r in rows))]
    width = max(len(header[0]), *(len(r[0]) for r in rows))
    line = f"{'=' * width}  {'=' * 10}  {'=' * 10}"
    text = [title, "=" * len(title), "", line, f"{header[0]:{width}}  {header[1]:>10}  {header[2]:>10}", line]
    text += [f"{name:{width}}  {a:>10}  {b:>10}" for name, a, b in rows]
    return "\n".join(text + [line, ""])


def main():
    modules = sorted((ROOT / "diffractio").glob("*.py"))
    tests = sorted((ROOT / "tests").glob("*.py"))
    rows_modules = [(p.name, *python_lines(p)) for p in modules]
    rows_tests = [(p.name, *python_lines(p)) for p in tests]
    text = table("Python files", ("Module", "Lines", "Code"), rows_modules)
    text += "\n" + table("Tests", ("Test file", "Lines", "Code"), rows_tests).replace("Tests\n=====", "Tests\n-----")
    (DOCS / "files_python.rst").write_text(text, encoding="utf-8")

    notebooks = sorted(p for p in (DOCS / "source").rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
    rows_notebooks = [(str(p.relative_to(DOCS / "source")), *notebook_lines(p)) for p in notebooks]
    text = table("Jupyter files", ("Notebook", "Cells", "Code"), rows_notebooks)
    (DOCS / "files_jupyter.rst").write_text(text, encoding="utf-8")

    total = lambda rows: (sum(r[1] for r in rows), sum(r[2] for r in rows))  # noqa: E731
    print(f"{len(modules)} modules: {total(rows_modules)[0]} lines, {total(rows_modules)[1]} of code")
    print(f"{len(tests)} test files: {total(rows_tests)[0]} lines, {total(rows_tests)[1]} of code")
    print(
        f"{len(notebooks)} notebooks: {total(rows_notebooks)[0]} code cells, {total(rows_notebooks)[1]} lines of code"
    )


if __name__ == "__main__":
    main()
