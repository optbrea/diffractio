"""Spherical waves of Scalar_source_X and Scalar_source_XY.

B57: Scalar_source_XY.spherical_wave multiplied exp(-i k R_x) by exp(-i k R_y), so the axial phase k z0
     appeared twice and the phase was not the one of a point source, exp(-i k R) with
     R = sqrt((x - x0)^2 + (y - y0)^2 + z0^2). normalize=True divided by abs(u.max()), the complex
     maximum taken by its real part, so the maximum of the amplitude was not 1.
"""

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
k = 2 * np.pi / wavelength


@pytest.fixture
def source_XY():
    x = np.linspace(-200 * um, 200 * um, 128)
    y = np.linspace(-150 * um, 150 * um, 96)
    return Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)


@pytest.mark.parametrize("z0", [-1 * mm, 2 * mm])
def test_XY_stigmatic_is_point_source(source_XY, z0):
    """B57: the field is exp(-i sign(z0) k R) / R, as in Scalar_source_X."""
    u = source_XY
    x0, y0 = 20 * um, -10 * um
    u.spherical_wave(r0=(x0, y0), z0=z0)
    R = np.sqrt((u.X - x0) ** 2 + (u.Y - y0) ** 2 + z0**2)
    expected = np.exp(-1j * np.sign(z0) * k * R) / R
    np.testing.assert_allclose(u.u, expected, rtol=1e-9, atol=0)


def test_XY_interference_of_two_sources(source_XY):
    """B57: two sources at z0 = -1 mm and -2 mm: phase difference on the axis k (2 mm - 1 mm), not twice."""
    u1, u2 = source_XY, source_XY.duplicate()
    u1.spherical_wave(r0=(0, 0), z0=-1 * mm)
    u2.spherical_wave(r0=(0, 0), z0=-2 * mm)
    iy, ix = np.unravel_index(np.argmin(u1.X**2 + u1.Y**2), u1.X.shape)
    difference = np.angle(u1.u[iy, ix] * np.conj(u2.u[iy, ix]))
    distance = np.sqrt(u1.X[iy, ix] ** 2 + u1.Y[iy, ix] ** 2 + np.array([1, 4]) * mm**2)
    expected = np.angle(np.exp(1j * k * (distance[0] - distance[1])))
    assert difference == pytest.approx(expected, abs=1e-6)


def test_XY_astigmatic_curvatures(source_XY):
    """z0 = (z0x, z0y): curvature 1/z0x along x and 1/z0y along y, phase on the axis k (z0x + z0y) / 2."""
    u = source_XY
    z0x, z0y = -1 * mm, -3 * mm
    u.spherical_wave(r0=(0, 0), z0=(z0x, z0y))
    R_x = np.sqrt(u.X**2 + z0x**2)
    R_y = np.sqrt(u.Y**2 + z0y**2)
    phase = k * (R_x - abs(z0x)) + k * (R_y - abs(z0y)) + k * (abs(z0x) + abs(z0y)) / 2
    expected = np.exp(1j * phase) / np.sqrt(R_x * R_y)
    np.testing.assert_allclose(u.u, expected, rtol=1e-9, atol=0)


def test_XY_same_z0_is_stigmatic(source_XY):
    """z0 = (z0, z0) is the same as z0."""
    u1, u2 = source_XY, source_XY.duplicate()
    u1.spherical_wave(r0=(0, 0), z0=-1 * mm)
    u2.spherical_wave(r0=(0, 0), z0=(-1 * mm, -1 * mm))
    np.testing.assert_allclose(u1.u, u2.u, rtol=1e-12)


def test_XY_normalize(source_XY):
    """B57: normalize=True gives maximum amplitude 1."""
    u = source_XY
    u.spherical_wave(r0=(0, 0), z0=-0.3 * mm, A=5, normalize=True)
    assert np.abs(u.u).max() == pytest.approx(1)


def test_X_normalize():
    """normalize=True gives maximum amplitude 1 also in Scalar_source_X."""
    x = np.linspace(-200 * um, 200 * um, 256)
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.spherical_wave(A=5, x0=0, z0=-0.3 * mm, normalize=True)
    assert np.abs(u.u).max() == pytest.approx(1)
