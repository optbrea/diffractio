"""Inputs of the methods that advance plane by plane (BPM, WPM, FP_WPM). B72, B75

B72: absorbing_edges as a number (the position z where the absorbing edges start) only worked in XZ; in
Scalar_field_X.WPM, Scalar_field_XY.WPM and Scalar_field_XYZ.BPM/WPM it gave an error (or 1 was taken as True).
Now all of them use utils_math.planes_with_edges.

B75: all of them use one step dz = z[1] - z[0]: positions z that are not equispaced gave a wrong result without
any warning. Now they raise ValueError (utils_math.uniform_step).
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_math import planes_with_edges

wavelength = 0.6328 * um
z_uniform = np.linspace(0, 20 * um, 21)
z_not_uniform = np.concatenate((np.linspace(0, 10 * um, 11), np.linspace(12 * um, 20 * um, 5)))


def test_planes_with_edges():
    np.testing.assert_array_equal(planes_with_edges(False, z_uniform), 0)
    np.testing.assert_array_equal(planes_with_edges(True, z_uniform), 1)
    np.testing.assert_array_equal(planes_with_edges(5 * um, z_uniform), z_uniform >= 5 * um)
    np.testing.assert_array_equal(planes_with_edges(5, z_uniform), z_uniform >= 5 * um)  # an int is a position
    with pytest.raises(ValueError):
        planes_with_edges(np.ones(3), z_uniform)


def fn_X(x, z, wavelength):
    return np.where(np.abs(x) < 10 * um, 1.5, 1.0) + 0 * z


def fn_XY(x, y, z, wavelength):
    X, Y = np.meshgrid(x, y)
    return np.where(X**2 + Y**2 < (6 * um) ** 2, 1.5, 1.0)


def source_X():
    u0 = Diffractio("scalar", "source", x=np.linspace(-30 * um, 30 * um, 128), wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=20 * um, z0=0)
    return u0


def source_XY():
    x = np.linspace(-20 * um, 20 * um, 32)
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=15 * um, z0=0)
    return u0


def mask_XYZ(z):
    u0 = source_XY()
    u = Diffractio("scalar", "mask", x=u0.x, y=u0.y, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.n = np.stack([fn_XY(u0.x, u0.y, zi, wavelength) for zi in z]).astype(complex)  # (z, y, x)
    return u


def mask_XZ(z):
    u0 = source_X()
    u = Diffractio("scalar", "mask", x=u0.x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.n = np.array([fn_X(u0.x, zi, wavelength) for zi in z], dtype=complex)
    return u


def test_absorbing_edges_number_X_WPM():
    u_number, *_ = source_X().WPM(fn_X, z_uniform, absorbing_edges=8 * um)
    u_array, *_ = source_X().WPM(fn_X, z_uniform, absorbing_edges=planes_with_edges(8 * um, z_uniform))
    np.testing.assert_allclose(u_number.u, u_array.u)


def test_absorbing_edges_number_XY_WPM():
    u_number, *_ = source_XY().WPM(fn_XY, z_uniform, absorbing_edges=8 * um, get_u_max=False)
    u_array, *_ = source_XY().WPM(fn_XY, z_uniform, absorbing_edges=planes_with_edges(8 * um, z_uniform), get_u_max=False)
    np.testing.assert_allclose(u_number.u, u_array.u)


@pytest.mark.parametrize("method", ["BPM", "WPM"])
def test_absorbing_edges_number_XYZ(method):
    u_number, u_array = mask_XYZ(z_uniform), mask_XYZ(z_uniform)
    getattr(u_number, method)(absorbing_edges=8 * um, verbose=False)
    getattr(u_array, method)(absorbing_edges=planes_with_edges(8 * um, z_uniform), verbose=False)
    np.testing.assert_allclose(u_number.u, u_array.u)


def run_FP_WPM(z):
    u = mask_XZ(z)
    E0 = Diffractio("vector", "field", x=u.x, wavelength=wavelength)
    E0.Ex, E0.Ey = u.u0.u, 0 * u.u0.u
    E = Diffractio("vector", "field", x=u.x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.refractive_index_from_scalarXZ(u)
    E.FP_WPM(verbose=False)


runs = {
    "X.WPM": lambda z: source_X().WPM(fn_X, z),
    "XY.WPM": lambda z: source_XY().WPM(fn_XY, z),
    "XZ.WPM": lambda z: mask_XZ(z).WPM(verbose=False),
    "XZ.BPM": lambda z: mask_XZ(z).BPM(verbose=False),
    "XYZ.WPM": lambda z: mask_XYZ(z).WPM(verbose=False),
    "XYZ.BPM": lambda z: mask_XYZ(z).BPM(verbose=False),
    "vector XZ.FP_WPM": run_FP_WPM,
}


@pytest.mark.parametrize("name", runs)
def test_z_not_equispaced_raises(name):
    with pytest.raises(ValueError, match="equispaced"):
        runs[name](z_not_uniform)
    runs[name](z_uniform)  # equispaced: no error
