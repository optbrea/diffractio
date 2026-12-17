# !/usr/bin/env python3

"""Aperture of Scalar_mask_X.mask_from_function and mask_from_array (B165).

radius was passed to slit(x0, size) as the width: with radius = 20 um the aperture went from -10 to 10 um. Now it is
the half width, as the radius of Scalar_mask_XY.mask_from_function and of Scalar_mask_X.lens.
"""

import numpy as np
import pytest

from diffractio import Diffractio, um

wavelength = 0.6328 * um
x = np.linspace(-50 * um, 50 * um, 1001)
radius = 20 * um


def aperture_limits(t):
    inside = x[np.abs(t.u) > 0]
    return inside.min(), inside.max()


@pytest.mark.parametrize("x0", [0, 15 * um])
def test_mask_from_function(x0):
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.mask_from_function(index=1.5, f1="0", f2="0", x0=x0, radius=radius)
    x_min, x_max = aperture_limits(t)
    assert x_min == pytest.approx(x0 - radius, abs=0.2 * um)
    assert x_max == pytest.approx(x0 + radius, abs=0.2 * um)


@pytest.mark.parametrize("x0", [0, 15 * um])
def test_mask_from_array(x0):
    profile = np.column_stack((x, np.zeros_like(x)))
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.mask_from_array(index=1.5, array1=profile, array2=profile, x0=x0, radius=radius, interp_kind="linear")
    x_min, x_max = aperture_limits(t)
    assert x_min == pytest.approx(x0 - radius, abs=0.2 * um)
    assert x_max == pytest.approx(x0 + radius, abs=0.2 * um)


def test_same_as_lens():
    """The aperture of lens (radius as half width) and of mask_from_function are the same."""
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.mask_from_function(index=1.5, f1="0", f2="0", x0=5 * um, radius=radius)
    lens = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    lens.lens(x0=5 * um, focal=1e6 * um, radius=radius)
    np.testing.assert_array_equal(np.abs(t.u) > 0, np.abs(lens.u) > 0)
