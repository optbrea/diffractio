# !/usr/bin/env python3

"""utils_drawing3D with versions of pyvista without pyvista._vtk.import_all (B157).

pyvista >= 0.47 loads the VTK classes lazily, and utils_drawing3D imports all of them first (B134). pyvista 0.46
loads them when it is imported and has no import_all: import diffractio.utils_drawing3D failed with AttributeError,
so no 3D drawing worked and Sphinx did not document the module.

The import is made in a new process, so the module of the other tests is not replaced.
"""

import subprocess
import sys

import pytest

pytest.importorskip("pyvista")


def import_drawing3D(patch: str) -> subprocess.CompletedProcess:
    code = f"""
import pyvista
plotting_vtk = pyvista._vtk  # pyvista.plotting._vtk in 0.46, pyvista._vtk in 0.49
{patch}
import diffractio.utils_drawing3D as module
assert hasattr(module, "load_stl")
print("calls", calls)
"""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)


def test_import_without_import_all():
    patch = "calls = []\nif hasattr(plotting_vtk, 'import_all'):\n    del plotting_vtk.import_all"
    result = import_drawing3D(patch)
    assert result.returncode == 0, result.stderr
    assert "calls []" in result.stdout


def test_import_all_is_called_when_it_exists():
    patch = "calls = []\nplotting_vtk.import_all = lambda *args, **kwargs: calls.append(1)"
    result = import_drawing3D(patch)
    assert result.returncode == 0, result.stderr
    assert "calls [1]" in result.stdout
