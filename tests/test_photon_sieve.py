"""Scalar_mask_XY.photon_sieve places the holes at their positions (B186).

Before, the mask was transposed at the end: a hole at (x0, y0) was drawn at (y0, x0), and a window that is not square
gave ValueError (shapes (ny, nx) and (nx, ny)).
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def sieve(x, y, positions, radius=10 * um):
    t0 = Diffractio("scalar", "mask", x=x, y=y, wavelength=wavelength)
    t0.circle(r0=(0, 0), radius=radius)
    t1 = Diffractio("scalar", "mask", x=x, y=y, wavelength=wavelength)
    num_points = t1.photon_sieve(t0, positions)
    return t1, num_points


def centroid(t):
    intensity = np.abs(t.u) ** 2
    return (intensity * t.X).sum() / intensity.sum(), (intensity * t.Y).sum() / intensity.sum()


@pytest.mark.parametrize("ny", [400, 200])  # square and not square
def test_hole_at_its_position(ny):
    x = np.linspace(-200 * um, 200 * um, 400)
    y = np.linspace(-100 * um, 100 * um, ny)
    t, num_points = sieve(x, y, [(100 * um, -50 * um)])
    assert t.u.shape == (ny, 400)
    assert num_points == 1
    xc, yc = centroid(t)
    assert abs(xc - 100 * um) < 1.5 * um
    assert abs(yc + 50 * um) < 1.5 * um


def test_several_holes_area():
    x = np.linspace(-200 * um, 200 * um, 512)
    y = np.linspace(-150 * um, 150 * um, 384)
    positions = [(-100 * um, 0), (0, 80 * um), (120 * um, -90 * um)]
    t, num_points = sieve(x, y, positions)
    assert num_points == 3
    area = (np.abs(t.u) ** 2).sum() * (x[1] - x[0]) * (y[1] - y[0])
    assert area == pytest.approx(3 * np.pi * (10 * um) ** 2, rel=0.03)
    for x0, y0 in positions:
        ix, iy = np.argmin(np.abs(x - x0)), np.argmin(np.abs(y - y0))
        assert abs(t.u[iy, ix]) == pytest.approx(1)
