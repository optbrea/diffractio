"""Gaussian beams of Scalar_source_X and Scalar_source_XY against the standard definitions.

B108: the waist is at z = z0 and the plane of the source at z = 0, so with the convention exp(+i k z)
     u = A sqrt(w0x / wx) sqrt(w0y / wy) exp(-x^2/wx^2 - y^2/wy^2)
         exp(i [-k z0 + k x^2 / (2 R_x) + k y^2 / (2 R_y) + (psi_x + psi_y) / 2]),
     R = -z0 (1 + (z_R / z0)^2), psi = arctan(z0 / z_R), z_R = k w0^2 / 2. In 1D: sqrt(w0 / w) and psi / 2.
     Before, the amplitude was w0 / w (the power was not kept), the Gouy phase had the wrong sign (X) or was
     counted twice (XY), the axial phase was +2 k z0 in XY, and in XY the wavefront was centred at (0, 0)
     instead of r0 and the rotation alpha was applied before the shift r0.
"""

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
k = 2 * np.pi / wavelength


def overlap(u1, u2):
    """(|<u1, u2>| / (|u1| |u2|), phase of <u1, u2>): 1 and 0 when the fields are equal."""
    product = np.sum(np.conj(u1) * u2)
    return np.abs(product) / np.sqrt(np.sum(np.abs(u1) ** 2) * np.sum(np.abs(u2) ** 2)), np.angle(product)


def power_X(u):
    return np.sum(np.abs(u.u) ** 2) * (u.x[1] - u.x[0])


def power_XY(u):
    return np.sum(np.abs(u.u) ** 2) * (u.x[1] - u.x[0]) * (u.y[1] - u.y[0])


@pytest.fixture
def x_1D():
    return np.linspace(-500 * um, 500 * um, 4096)


@pytest.fixture
def xy():
    return np.linspace(-250 * um, 250 * um, 512), np.linspace(-200 * um, 200 * um, 400)


@pytest.mark.parametrize("z0", [0, 1 * mm, -2 * mm, 4 * mm])
def test_X_power(x_1D, z0):
    """B108: the power does not depend on z0."""
    u = Diffractio("scalar", "source", x=x_1D, wavelength=wavelength)
    u.gauss_beam(x0=30 * um, w0=20 * um, z0=z0)
    assert power_X(u) == pytest.approx(np.sqrt(np.pi / 2) * 20 * um, rel=1e-6)


@pytest.mark.parametrize("z0", [0, 1 * mm, -2 * mm, 4 * mm])
def test_XY_power(xy, z0):
    """B108: the power does not depend on z0."""
    x, y = xy
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(30 * um, -20 * um), w0=(20 * um, 12 * um), z0=z0)
    assert power_XY(u) == pytest.approx(np.pi / 2 * 20 * um * 12 * um, rel=1e-6)


def test_X_axial_phase():
    """B108: on the axis, phase -k z0 + arctan(z0 / z_R) / 2."""
    z0, w0 = 1 * mm, 20 * um
    x = np.linspace(-500 * um, 500 * um, 4097)  # x = 0 is a point of the grid
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=0, w0=w0, z0=z0)
    i = np.argmin(np.abs(x))
    expected = -k * z0 + np.arctan(z0 / (k * w0**2 / 2)) / 2
    assert np.angle(u.u[i] * np.exp(-1j * expected)) == pytest.approx(0, abs=1e-6)


def test_XY_axial_phase():
    """B108: on the axis, phase -k z0 + arctan(z0 / z_R)."""
    x = np.linspace(-250 * um, 250 * um, 513)  # (0, 0) is a point of the grid
    y = np.linspace(-200 * um, 200 * um, 401)
    z0, w0 = 1 * mm, 20 * um
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=w0, z0=z0)
    iy, ix = np.argmin(np.abs(y)), np.argmin(np.abs(x))
    expected = -k * z0 + np.arctan(z0 / (k * w0**2 / 2))
    assert np.angle(u.u[iy, ix] * np.exp(-1j * expected)) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("z", [1 * mm, 2 * mm, 3 * mm])
def test_X_propagation(x_1D, z):
    """B108: gauss_beam(z0=d) propagated a distance z with RS is gauss_beam(z0=d - z)."""
    d = 2 * mm
    u = Diffractio("scalar", "source", x=x_1D, wavelength=wavelength)
    u.gauss_beam(x0=30 * um, w0=20 * um, z0=d)
    propagated = u.RS(z=z, new_field=True, verbose=False)
    expected = Diffractio("scalar", "source", x=x_1D, wavelength=wavelength)
    expected.gauss_beam(x0=30 * um, w0=20 * um, z0=d - z)
    similarity, phase = overlap(expected.u, propagated.u)
    assert similarity > 0.9999
    assert phase == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("w0", [20 * um, (20 * um, 12 * um)])
@pytest.mark.parametrize("z0", [2 * mm, (2 * mm, 1 * mm)])
def test_XY_propagation(xy, w0, z0):
    """B108: off-centre (and elliptical, astigmatic) beam: gauss_beam(z0=d) propagated z is gauss_beam(z0=d - z)."""
    x, y = xy
    z = 1.5 * mm
    r0 = (60 * um, -40 * um)
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=r0, w0=w0, z0=z0)
    propagated = u.RS(z=z, new_field=True, verbose=False)
    z0_after = tuple(np.atleast_1d(z0) - z) if isinstance(z0, tuple) else z0 - z
    expected = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    expected.gauss_beam(r0=r0, w0=w0, z0=z0_after)
    similarity, phase = overlap(expected.u, propagated.u)
    assert similarity > 0.999
    assert phase == pytest.approx(0, abs=0.02)


def test_XY_rotated_centre(xy):
    """B108: with alpha the beam is still centred at r0."""
    x, y = xy
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(50 * um, -30 * um), w0=(30 * um, 12 * um), z0=0, alpha=np.pi / 4)
    intensity = np.abs(u.u) ** 2
    assert np.sum(intensity * u.X) / intensity.sum() == pytest.approx(50 * um, abs=1e-6)
    assert np.sum(intensity * u.Y) / intensity.sum() == pytest.approx(-30 * um, abs=1e-6)


def test_XY_is_product_of_X():
    """A beam with w0 = (w0x, w0y) and z0 = (z0x, z0y) is the product of two beams of Scalar_source_X,
    except for the axial phase: each beam of X has -k z0, and the beam of XY -k (z0x + z0y) / 2."""
    x = np.linspace(-200 * um, 200 * um, 256)
    y = np.linspace(-150 * um, 150 * um, 192)
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(20 * um, 10 * um), w0=(20 * um, 15 * um), z0=(1 * mm, 3 * mm))
    ux = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    ux.gauss_beam(x0=20 * um, w0=20 * um, z0=1 * mm)
    uy = Diffractio("scalar", "source", x=y, wavelength=wavelength)
    uy.gauss_beam(x0=10 * um, w0=15 * um, z0=3 * mm)
    axial = np.exp(1j * k * (1 * mm + 3 * mm) / 2)
    np.testing.assert_allclose(u.u, uy.u[:, None] * ux.u[None, :] * axial, rtol=1e-9, atol=1e-12)
