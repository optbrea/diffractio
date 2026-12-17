# !/usr/bin/env python3

"""Lens without aberrations: lens(kind='hyperbolic') of Scalar_mask_X and Scalar_mask_XY.

The paraxial phase -k r**2 / (2 f) is exact only near the axis: with exact propagation (RS, CZT) and a large
numerical aperture it has spherical aberration and the focus moves. The hyperbolic phase -k (sqrt(r**2 + f**2) - f)
sends all the points of a plane wave to the focus: the focus is at f for any aperture. kind='paraxial' is the default.
"""

import numpy as np
import pytest

from diffractio import Diffractio, um

wavelength = 0.6328 * um
k = 2 * np.pi / wavelength
focal = 100 * um


@pytest.mark.parametrize("focal_sign", [1, -1])
def test_lens_X_hyperbolic_phase(focal_sign):
    x = np.linspace(-40 * um, 40 * um, 801)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.lens(x0=5 * um, focal=focal_sign * focal, kind="hyperbolic")
    f = focal_sign * focal
    expected = -k * np.sign(f) * (np.sqrt((x - 5 * um) ** 2 + f**2) - np.abs(f))
    difference = np.angle(t.u * np.exp(-1j * expected))
    assert np.ptp(np.unwrap(difference)) < 1e-9  # the same phase but a constant


def test_lens_XY_hyperbolic_phase():
    x = np.linspace(-40 * um, 40 * um, 201)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.lens(r0=(0, 0), focal=focal, kind="hyperbolic")
    R = np.sqrt(t.X**2 + t.Y**2)
    expected = -k * (np.sqrt(R**2 + focal**2) - focal)
    difference = np.angle(t.u * np.exp(-1j * expected))
    assert np.ptp(np.unwrap(np.unwrap(difference, axis=0), axis=1)) < 1e-9


def test_lens_default_is_paraxial():
    x = np.linspace(-40 * um, 40 * um, 201)
    t1 = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t1.lens(x0=0, focal=focal)
    t2 = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t2.lens(x0=0, focal=focal, kind="paraxial")
    assert np.array_equal(t1.u, t2.u)


def test_lens_unknown_kind():
    x = np.linspace(-40 * um, 40 * um, 201)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    with pytest.raises(ValueError):
        t.lens(x0=0, focal=focal, kind="spherical")


@pytest.mark.parametrize("kind, tolerance", [("hyperbolic", 0.005), ("paraxial", None)])
def test_focus_X_large_aperture(kind, tolerance):
    """Numerical aperture about 0.45: the hyperbolic lens focuses at f, the paraxial one does not."""
    x = np.linspace(-64 * um, 64 * um, 2048)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.lens(x0=0, focal=focal, radius=50 * um, kind=kind)
    zs = np.linspace(0.6 * focal, 1.2 * focal, 601)
    intensity = np.abs(t.CZT(z=zs, xout=0.0).u) ** 2
    z_focus = zs[np.argmax(intensity)]
    if tolerance is not None:
        assert z_focus == pytest.approx(focal, rel=tolerance)
    else:
        assert abs(z_focus - focal) > 0.02 * focal  # spherical aberration of the paraxial phase
