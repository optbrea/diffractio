"""B70: the absorbing edges of XY and XYZ propagation use the width of y in y, not that of x.

With Lx > Ly the super-Gaussian filter in y had the width of x, so the y edges were not absorbed.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-40 * um, 40 * um, 64)  # Lx = 80 um
y = np.linspace(-15 * um, 15 * um, 32)  # Ly = 30 um
z = np.linspace(0, 2 * um, 3)


def assert_edges_absorbed(u):
    """u has shape (len(y), len(x)): the y edge and the x edge are absorbed, the centre is not."""
    iy, ix = len(y) // 2, len(x) // 2
    assert np.abs(u[iy, ix]) > 0.9
    assert np.abs(u[iy, 0]) < 0.1  # x edge
    assert np.abs(u[0, ix]) < 0.1  # y edge


def test_WPM_XY():
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.plane_wave()

    def fn(x, y, z, wavelength):
        return np.ones((len(y), len(x), len(z)))

    u_iter, *_ = u0.WPM(fn, z, absorbing_edges=True, verbose=False)
    assert_edges_absorbed(u_iter.u)


@pytest.mark.parametrize("method", ["WPM", "BPM"])
def test_scalar_XYZ(method):
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.plane_wave()
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.incident_field(u0)
    getattr(u, method)(absorbing_edges=True, verbose=False)
    assert_edges_absorbed(u.u[:, :, -1])


def test_FP_WPM_XYZ():
    u0 = Diffractio("vector", "source", x=x, y=y, wavelength=wavelength)
    u0.constant_polarization(u=1, v=(1, 0))
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    E.incident_field(u0)
    E.FP_WPM(absorbing_edges=True, verbose=False)
    assert_edges_absorbed(E.Ex[:, :, -1])
