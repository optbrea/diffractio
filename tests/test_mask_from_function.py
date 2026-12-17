# !/usr/bin/env python3

"""mask_from_function of Scalar_mask_X and Scalar_mask_XY with surfaces that are numbers or constants (B161).

- Scalar_mask_X: the default surfaces f1=0, f2=0 are numbers and were passed to eval: giving only f2 raised TypeError.
- X and XY: a constant surface ('0', '1') gave a number instead of an array, and self.u[t == 0] = 0 failed.
- XY: np was not available in the expressions (NameError), as it is in X.
"""

import numpy as np
import pytest

from diffractio import Diffractio, um

wavelength = 0.6328 * um
k = 2 * np.pi / wavelength
x = np.linspace(-50 * um, 50 * um, 64)
index = 1.5
height = 1 * um


def mask_X(**kwargs):
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.mask_from_function(index=index, **kwargs)
    return t


def mask_XY(**kwargs):
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.mask_from_function(r0=(0, 0), index=index, **kwargs)
    return t


@pytest.mark.parametrize(
    "kwargs",
    [
        {"f2": "self.x * 0 + 1 * um"},  # f1 by default
        {"f1": "0", "f2": "1 * um"},
        {"f1": 0, "f2": 1 * um},
        {"f1": "0 * self.x", "f2": "np.sqrt(self.x**2 + (1 * um)**2)"},
    ],
)
def test_X(kwargs):
    t = mask_X(v_globals={"um": um}, **kwargs)
    assert t.u.shape == x.shape
    if "np.sqrt" in str(kwargs["f2"]):
        expected = np.exp(1j * k * (index - 1) * np.sqrt(x**2 + height**2))
    else:
        expected = np.exp(1j * k * (index - 1) * height) * np.ones_like(x)
    np.testing.assert_allclose(t.u, expected, atol=1e-12)


@pytest.mark.parametrize(
    "f1, f2",
    [("0", "1 * um"), (0, 1 * um), ("0 * self.X", "np.sqrt(self.X**2 + self.Y**2 + (1 * um)**2)")],
)
def test_XY(f1, f2):
    t = mask_XY(f1=f1, f2=f2, v_globals={"um": um})
    assert t.u.shape == (x.size, x.size)
    if "np.sqrt" in str(f2):
        expected = np.exp(1j * k * (index - 1) * np.sqrt(t.X**2 + t.Y**2 + height**2))
    else:
        expected = np.exp(1j * k * (index - 1) * height) * np.ones_like(t.X)
    np.testing.assert_allclose(t.u, expected, atol=1e-12)


def test_XY_aperture_still_applied():
    t = mask_XY(f1="0", f2="1 * um", radius=20 * um, v_globals={"um": um})
    outside = t.X**2 + t.Y**2 > (20 * um) ** 2
    assert np.all(t.u[outside] == 0)
    assert np.all(np.abs(t.u[~outside]) > 0.99)
