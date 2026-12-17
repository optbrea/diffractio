# !/usr/bin/env python3

"""Non-paraxial lenses with a negative focal length (B159).

Scalar_mask_X.lens_spherical, Scalar_mask_XY.lens_spherical and Scalar_mask_XY.lens_cylindrical compute the height
of the spherical surface with R = (n - 1) f. With f < 0, h = sqrt(R**2 - r**2) - R was about 2 |R| - r**2 / (2 |R|),
with the same curvature as for f > 0: the lens was converging. Near the axis the phase must be the paraxial one,
-k r**2 / (2 f), for both signs of f.
"""

import numpy as np
import pytest

from diffractio import Diffractio, mm, um

wavelength = 0.6328 * um
k = 2 * np.pi / wavelength
focal_abs = 5 * mm


def curvature(r: np.ndarray, phase: np.ndarray) -> float:
    """Coefficient a of phase = a r**2 + c near the axis."""
    a, _, _ = np.polyfit(r, np.unwrap(phase), 2)
    return a


@pytest.mark.parametrize("focal", [focal_abs, -focal_abs])
def test_lens_spherical_X(focal):
    x = np.linspace(-50 * um, 50 * um, 1001)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.lens_spherical(x0=0, radius=0, focal=focal, refractive_index=1.5)
    assert curvature(x, np.angle(t.u)) == pytest.approx(-k / (2 * focal), rel=1e-3)


@pytest.mark.parametrize("focal", [focal_abs, -focal_abs])
def test_lens_spherical_XY(focal):
    x = np.linspace(-50 * um, 50 * um, 501)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.lens_spherical(r0=(0, 0), focal=focal, refractive_index=1.5)
    row = np.angle(t.u[x.size // 2, :])
    assert curvature(x, row) == pytest.approx(-k / (2 * focal), rel=1e-3)


@pytest.mark.parametrize("focal", [focal_abs, -focal_abs])
def test_lens_cylindrical_XY(focal):
    x = np.linspace(-50 * um, 50 * um, 501)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.lens_cylindrical(x0=0, focal=focal, refractive_index=1.5)
    row = np.angle(t.u[x.size // 2, :])
    column = np.angle(t.u[:, x.size // 2])
    assert curvature(x, row) == pytest.approx(-k / (2 * focal), rel=1e-3)
    assert np.ptp(np.unwrap(column)) < 1e-12  # no curvature along y


@pytest.mark.parametrize("focal", [focal_abs, -focal_abs])
def test_lens_spherical_XY_focus(focal):
    """A positive lens focuses at z = f; a negative one makes the beam diverge (no focus at z = |f|)."""
    x = np.linspace(-0.25 * mm, 0.25 * mm, 512)
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.plane_wave()
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.lens_spherical(r0=(0, 0), focal=focal, refractive_index=1.5, radius=0.2 * mm)
    u1 = (u0 * t).RS(z=focal_abs, verbose=False)
    peak = np.abs(u1.u[x.size // 2, x.size // 2]) ** 2
    if focal > 0:
        assert peak > 100
    else:
        assert peak < 1
