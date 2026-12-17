# !/usr/bin/env python3

"""Amplitude of Scalar_source_X.spherical_wave (B167).

In one dimension a point source is a line source (infinite in y): its wave is cylindrical, proportional to
H0(k R) ~ exp(i k R) / sqrt(R), and RS of a source of one pixel falls as 1/sqrt(R) (without the obliquity
factor). spherical_wave used the amplitude of a three-dimensional point source, 1/R. Now
A exp(-i sign(z0) k R) / sqrt(R), as each axis of the astigmatic Scalar_source_XY.spherical_wave.
"""

import numpy as np
import pytest

from diffractio import Diffractio, um

wavelength = 0.6328 * um
distance = 200 * um


def exponent(R: np.ndarray, amplitude: np.ndarray) -> float:
    """p of amplitude = C (distance / R)**p."""
    return np.polyfit(np.log(distance / R), np.log(amplitude), 1)[0]


@pytest.mark.parametrize("z0", [-distance, distance])
def test_spherical_wave_X_falls_as_one_over_sqrt_R(z0):
    x = np.linspace(-300 * um, 300 * um, 2001)
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.spherical_wave(A=1, x0=0, z0=z0)
    R = np.sqrt(x**2 + distance**2)
    assert exponent(R, np.abs(u.u)) == pytest.approx(0.5, abs=1e-6)
    assert np.abs(u.u).max() == pytest.approx(1 / np.sqrt(distance), rel=1e-6)


def test_spherical_wave_X_as_RS_of_a_line_source():
    """The amplitude of RS of a source of one pixel (kernel without obliquity, kind='0') also falls as 1/sqrt(R)."""
    x = np.linspace(-400 * um, 400 * um, 16385)
    source = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    source.u = np.zeros_like(x, dtype=complex)
    source.u[len(x) // 2] = 1
    u_RS = source.RS(z=distance, kind="0", verbose=False)

    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.spherical_wave(A=1, x0=0, z0=-distance)

    inside = np.abs(x) < 300 * um
    a_RS = np.abs(u_RS.u[inside]) / np.abs(u_RS.u[inside]).max()
    a = np.abs(u.u[inside]) / np.abs(u.u[inside]).max()
    assert np.allclose(a, a_RS, atol=2e-3)
