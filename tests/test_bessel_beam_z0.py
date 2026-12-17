# !/usr/bin/env python3

"""Scalar_source_XY.bessel_beam with z0 != 0 (B166).

The term z0 cos(theta) was added outside 1j k (...): exp(z0 cos(theta)) multiplied the amplitude (z0 = 50 um:
|u| = 5e21). z0 only shifts the phase, beta z0 with beta = k cos(alpha), so |u| <= A for any z0.
"""

import numpy as np
import pytest

from diffractio import Diffractio, degrees, um

wavelength = 0.6328 * um


@pytest.mark.parametrize("z0", [0, 1 * um, 50 * um, -20 * um])
def test_bessel_beam_amplitude_does_not_depend_on_z0(z0):
    x = np.linspace(-60 * um, 60 * um, 128)
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.bessel_beam(A=1, r0=(0, 0), alpha=1 * degrees, n=0, z0=z0)
    reference = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    reference.bessel_beam(A=1, r0=(0, 0), alpha=1 * degrees, n=0, z0=0)
    assert np.allclose(np.abs(u.u), np.abs(reference.u), rtol=1e-12, atol=1e-12)


def test_bessel_beam_phase_of_z0():
    """z0 shifts the phase by beta z0, beta = k cos(alpha)."""
    x = np.linspace(-60 * um, 60 * um, 128)
    alpha, z0 = 1 * degrees, 3 * um
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.bessel_beam(A=1, r0=(0, 0), alpha=alpha, n=0, z0=z0)
    reference = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    reference.bessel_beam(A=1, r0=(0, 0), alpha=alpha, n=0, z0=0)
    beta = 2 * np.pi / wavelength * np.cos(alpha)
    assert np.allclose(u.u, reference.u * np.exp(1j * beta * z0), rtol=1e-10, atol=1e-10)
