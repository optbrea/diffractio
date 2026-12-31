"""PWD of Scalar_field_X and Scalar_field_XY (one step, with the band limited), against RS."""

import numpy as np
import pytest

from diffractio import um
from diffractio.backend import gpu_available
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not gpu_available(), reason="needs a GPU"))]


def slit(dx, n_background=1.0, width=204.8):
    """Slit of 80 um with smooth borders."""
    N = round(width / dx)
    x = (np.arange(N) - N // 2) * dx
    u = Diffractio("scalar", "field", x=x, wavelength=wavelength, n_background=n_background)
    u.u = np.exp(-((x / 40) ** 20)).astype(complex)
    return u


def error(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("n", [1.0, 1.5])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("z", [5, 20, 300, 1000])
def test_X_is_RS_with_fine_sampling(z, device, n):
    reference = slit(0.04, n).RS(z, verbose=False).u[::16]
    assert error(slit(0.64, n).PWD(z, device=device).u, reference) < 1e-4


def test_light_does_not_come_back_through_the_other_side():
    """At 3 mm the light has left the window: without the limit, the error is 9 %."""
    z = 3000
    u = slit(0.64)
    reference = u.RS(z, verbose=False)
    assert reference.quality.min() > 1
    assert error(u.PWD(z).u, reference.u) < 5e-3


@pytest.mark.parametrize("device", DEVICES)
def test_XY(device):
    """Different sizes and steps in x and y. The field is a product of two Gaussian beams, not separable after z."""
    x, y, z = np.arange(-64, 64) * 0.8, np.arange(-50, 50) * 0.7, 200
    u = Diffractio("scalar", "field", x=x, y=y, wavelength=wavelength)
    u.u = np.exp(-(((u.X - 5) / 12) ** 2) - ((u.Y + 3) / 7) ** 2 + 0.4j * u.X)
    result = u.PWD(z, device=device)
    assert result.u.shape == (100, 128)

    fine = Diffractio(
        "scalar", "field", x=np.arange(-256, 256) * 0.2, y=np.arange(-250, 250) * 0.14, wavelength=wavelength
    )
    fine.u = np.exp(-(((fine.X - 5) / 12) ** 2) - ((fine.Y + 3) / 7) ** 2 + 0.4j * fine.X)
    reference = fine.RS(z).u[::5, ::4]
    assert error(result.u, reference) < 2e-3


def test_inverse_and_options():
    u = slit(0.64)
    there = u.PWD(50)
    assert error(there.PWD(-50).u, u.u) < 1e-3
    assert np.array_equal(u.PWD(50, matrix=True), there.u)
    assert u.PWD(50, new_field=False) is None
    assert np.array_equal(u.u, there.u)
