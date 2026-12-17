# !/usr/bin/env python3

"""Products of Vector_mask_XY (B160).

E * P worked (Vector_mask_XY.__rmul__: M E), but P * E raised ValueError ("other thype ... is not correct"):
__mul__ accepted 'Vector_field_XY' only in the branch of the product of two masks, which reads other.M00. A Jones
matrix times a field is M E in both orders. P1 * P2 keeps its meaning: the light crosses P1 and then P2 (M2 M1).
"""

import numpy as np
import pytest

from diffractio import Diffractio, degrees, um

wavelength = 0.6328 * um
x = np.linspace(-10 * um, 10 * um, 16)


def source():
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u=1, v=(1, 0))
    return E


def polarizer(azimuth):
    P = Diffractio("vector", "mask", x=x, y=x, wavelength=wavelength)
    P.polarizer_linear(azimuth=azimuth)
    return P


@pytest.mark.parametrize("kind", ["source", "field"])
def test_mask_times_field_equals_field_times_mask(kind):
    E = source()
    if kind == "field":
        field = Diffractio("vector", "field", x=x, y=x, wavelength=wavelength)
        field.Ex, field.Ey = E.Ex, E.Ey
        E = field
    P = polarizer(45 * degrees)
    left, right = P * E, E * P
    np.testing.assert_allclose(left.Ex, right.Ex)
    np.testing.assert_allclose(left.Ey, right.Ey)
    np.testing.assert_allclose(left.Ex, 0.5, atol=1e-12)  # Malus: (1, 0) through a polarizer at 45 degrees
    np.testing.assert_allclose(left.Ey, 0.5, atol=1e-12)


def test_product_of_masks_order():
    E = source()
    P1, P2 = polarizer(45 * degrees), polarizer(90 * degrees)
    both = (P1 * P2) * E
    one_after_other = P2 * (P1 * E)
    np.testing.assert_allclose(both.Ex, one_after_other.Ex, atol=1e-12)
    np.testing.assert_allclose(both.Ey, one_after_other.Ey, atol=1e-12)
    np.testing.assert_allclose(np.abs(both.Ey) ** 2, 0.25, atol=1e-12)


def test_number():
    P = polarizer(30 * degrees)
    for result in (P * 2, 2 * P):
        np.testing.assert_allclose(result.M00, 2 * P.M00)
        np.testing.assert_allclose(result.M11, 2 * P.M11)


@pytest.mark.parametrize("other", ["a", [1, 2]])
def test_wrong_type(other):
    P = polarizer(0)
    with pytest.raises(TypeError):
        P * other
    with pytest.raises(TypeError):
        other * P
