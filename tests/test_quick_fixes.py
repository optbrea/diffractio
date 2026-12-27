"""Small bugs fixed together: B03, B04, B05, B13, B18, B58, B61, B107, B127."""

import ast
from pathlib import Path

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
from diffractio.utils_multiprocessing import auxiliary_multiprocessing

wavelength = 0.6328 * um
root = Path(__file__).resolve().parents[1]


def small_mask():
    x = np.linspace(-10 * um, 10 * um, 21)
    z = np.linspace(0, 5 * um, 6)
    m = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    m.n = np.add.outer(np.arange(6), 10 * np.arange(21)).astype(complex)  # different value at every pixel
    return m


@pytest.mark.parametrize("position", ["center", "previous", (3 * um, 7 * um), np.array([3 * um, 7 * um])])
def test_repeat_structure(position):
    """B03 (x0, z0 undefined with 'previous'), B04 (isinstance(position, np.array)), B05 (x with len(z))."""
    m = small_mask()
    t = m.repeat_structure((3, 2), position=position)
    dx, dz = m.x[1] - m.x[0], m.z[1] - m.z[0]
    assert t.n.shape == (12, 63) and t.u.shape == (12, 63)
    np.testing.assert_allclose(np.diff(t.x), dx)  # same step: the structure is copied, not stretched
    np.testing.assert_allclose(np.diff(t.z), dz)
    np.testing.assert_array_equal(t.n, np.tile(m.n, (2, 3)))
    if isinstance(position, str) and position == "center":
        assert abs(t.x[0] + t.x[-1]) < 1e-12 and abs(t.z[0] + t.z[-1]) < 1e-12
    elif isinstance(position, str):
        assert t.x[0] == m.x[0] and t.z[0] == m.z[0]
    else:
        assert t.x[0] == position[0] and t.z[0] == position[1]


def test_repeat_structure_new_field_false():
    m = small_mask()
    n0 = m.n.copy()
    assert m.repeat_structure((2, 1), position="previous", new_field=False) is None
    np.testing.assert_array_equal(m.n, np.tile(n0, (1, 2)))
    assert len(m.x) == 42


@pytest.mark.skipif(not (root / "setup.py").exists(), reason="needs the source tree")
def test_setup_has_no_console_script_to_a_missing_module():
    """B13: setup.py declared diffractio=diffractio.cli:main, and diffractio/cli.py does not exist."""
    text = (root / "setup.py").read_text()
    assert "diffractio.cli" not in text or (root / "diffractio" / "cli.py").exists()


def test_execute_multiprocessing_one_core():
    """B18: with Ncores=1 the results were assigned to a range: TypeError."""
    result = auxiliary_multiprocessing().execute_multiprocessing(lambda v, c: v * c["a"], [1, 2, 3], {"a": 2}, Ncores=1)
    assert list(result) == [2, 4, 6]


def test_no_or_with_a_constant_string():
    """B58: `self.type == "A" or "B"` is always True."""
    for path in (root / "diffractio").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
                constants = [v for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                assert not constants, f"{path.name}:{node.lineno}"


def test_fourier_grating_x0():
    """B61: fourier_grating ignored x0."""
    x = np.linspace(-50 * um, 50 * um, 1001)
    t0 = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t0.fourier_grating(x0=0, period=20 * um, orders=[0, 1, -1], values=[0.5, 0.25, 0.25])
    t1 = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t1.fourier_grating(x0=5 * um, period=20 * um, orders=[0, 1, -1], values=[0.5, 0.25, 0.25])
    # t1(x) = t0(x - 5 um): 5 um = 50 points
    np.testing.assert_allclose(t1.u[50:], t0.u[:-50], atol=1e-12)
    assert np.abs(t1.u - t0.u).max() > 0.1


def test_XYZ_has_no_broken_RS_amplification():
    """B107: Scalar_field_XYZ.RS_amplification called a method that does not exist. Removed: use
    Scalar_field_XY.RS(z, amplification=(nx, ny))."""
    assert not hasattr(Scalar_field_XYZ, "RS_amplification")


def test_tests_create_their_folders_with_exist_ok():
    """B127: the test modules create their folder of results when they are imported. With pytest -n auto the
    workers import them at the same time: os.makedirs without exist_ok=True failed (FileExistsError) in the worker
    that arrived second, between its os.path.exists and its os.makedirs."""
    without_exist_ok = []
    for path in sorted((root / "tests").glob("test_*.py")):  # the ones that pytest imports
        for node in ast.walk(ast.parse(path.read_text())):
            is_makedirs = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "makedirs"
            )
            if is_makedirs and not any(keyword.arg == "exist_ok" for keyword in node.keywords):
                without_exist_ok.append(f"{path.name}:{node.lineno}")
    assert without_exist_ok == []
