# !/usr/bin/env python3
"""B189: Scalar_field_XYZ.check_intensity did not return I(z) (Scalar_field_XZ.check_intensity returns it)."""

import numpy as np

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 32)
y = np.linspace(-15 * um, 15 * um, 24)
z = np.linspace(0, 10 * um, 11)


def test_check_intensity_returns_profile():
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=6 * um, z0=0)
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.WPM(verbose=False)

    profile = u.check_intensity(has_draw=False, normalized=False)
    np.testing.assert_allclose(profile, np.sum(np.abs(u.u) ** 2, axis=(1, 2)))
    normalized = u.check_intensity(has_draw=False)
    assert normalized.shape == z.shape and normalized[0] == 1
