"""has_edges is now absorbing_edges in BPM, WPM, FP_WPM and BWPM; has_edges still works with a DeprecationWarning
(removed in 2.1) and gives the same result."""

import warnings

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 1 * um
x = np.linspace(-20 * um, 20 * um, 64)
y = np.linspace(-20 * um, 20 * um, 32)
z = np.linspace(0, 20 * um, 16)


def scalar_XZ():
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=5 * um, z0=0, theta=0.3)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    return u


def scalar_XYZ():
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=5 * um, z0=0, theta=0.3)
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.incident_field(u0)
    return u


def vector_XZ():
    u = scalar_XZ()
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex, E0.Ey = u.u0.u, np.zeros_like(u.u0.u)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.refractive_index_from_scalarXZ(u)
    return E


def vector_XYZ():
    u = scalar_XYZ()
    E0 = Diffractio("vector", "field", x=x, y=y, wavelength=wavelength)
    E0.Ex, E0.Ey = u.u0.u, np.zeros_like(u.u0.u)
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.n = u.n
    return E


def scalar_X():
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=0, w0=5 * um, z0=0, theta=0.3)
    return u


def scalar_XY():
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=5 * um, z0=0, theta=0.3)
    return u


CASES = [
    (scalar_XZ, "BPM", {}),
    (scalar_XZ, "WPM", {}),
    (scalar_XYZ, "BPM", {}),
    (scalar_XYZ, "WPM", {}),
    (vector_XZ, "FP_WPM", {}),
    (vector_XZ, "BWPM", {}),
    (vector_XYZ, "FP_WPM", {}),
    (vector_XYZ, "BWPM", {}),
    (scalar_X, "WPM", {"fn": lambda x, z, wavelength: np.ones_like(x), "zs": z}),
    (scalar_XY, "WPM", {"fn": lambda x, y, z, wavelength: np.ones((len(y), len(x))), "zs": z}),
]


def result(field):
    for name in ("u", "Ex"):
        if getattr(field, name, None) is not None:
            return getattr(field, name)


@pytest.mark.parametrize("make, method, kwargs", CASES)
def test_absorbing_edges_and_deprecated_has_edges(make, method, kwargs):
    new = make()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out_new = getattr(new, method)(absorbing_edges=10 * um, verbose=False, **kwargs)

    old = make()
    with pytest.warns(DeprecationWarning, match="has_edges"):
        out_old = getattr(old, method)(has_edges=10 * um, verbose=False, **kwargs)

    if make in (scalar_X, scalar_XY):  # WPM without storing: the first output is the final field
        a, b = out_new[0].u, out_old[0].u
    else:
        a, b = result(new), result(old)
    assert np.allclose(a, b)
