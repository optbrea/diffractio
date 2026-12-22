# !/usr/bin/env python3
"""B191: Scalar_field_XYZ.to_Scalar_field_Z(x0, y0) took u(z) at the position with x and y swapped (the index of x0
was used in the axis of y and that of y0 in the axis of x)."""

import numpy as np

from diffractio import um
from diffractio.diffractio import Diffractio


def test_to_Scalar_field_Z_off_axis():
    x = np.linspace(-20 * um, 20 * um, 41)
    y = np.linspace(-15 * um, 15 * um, 31)
    z = np.linspace(0, 10 * um, 11)
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=0.6328 * um)
    u.u = (u.X + 100 * u.Y + 1000 * u.Z) + 0j  # a different value at every point
    _, amplitude = u.to_Scalar_field_Z(kind="amplitude", x0=8 * um, y0=-5 * um, has_draw=False)
    np.testing.assert_allclose(amplitude, np.abs(8 * um - 500 * um + 1000 * z))
