# !/usr/bin/env python3

"""Center of Scalar_mask_X.lens_spherical (B163).

The height of the surface used self.x instead of self.x - x0: x0 moved only the aperture, and the lens stayed
centered at x = 0.
"""

import numpy as np
import pytest

from diffractio import Diffractio, mm, um

wavelength = 0.6328 * um
x = np.linspace(-100 * um, 100 * um, 2001)


@pytest.mark.parametrize("focal", [1 * mm, -1 * mm])
@pytest.mark.parametrize("x0", [-30 * um, 0, 30 * um])
def test_vertex_at_x0(x0, focal):
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.lens_spherical(x0=x0, radius=50 * um, focal=focal, refractive_index=1.5)
    inside = np.abs(x - x0) < 45 * um
    a, b, _ = np.polyfit(x[inside], np.unwrap(np.angle(t.u[inside])), 2)
    assert -b / (2 * a) == pytest.approx(x0, abs=0.01 * um)
    assert np.all(t.u[np.abs(x - x0) > 50 * um] == 0)  # aperture also at x0


def test_same_as_row_of_XY():
    x0 = 30 * um
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.lens_spherical(x0=x0, radius=0, focal=1 * mm, refractive_index=1.5)
    y = np.array([-1.0, 0.0, 1.0]) * um
    t_xy = Diffractio("scalar", "mask", x=x, y=y, wavelength=wavelength)
    t_xy.lens_spherical(r0=(x0, 0), focal=1 * mm, refractive_index=1.5)
    np.testing.assert_allclose(t.u, t_xy.u[1, :], atol=1e-9)
