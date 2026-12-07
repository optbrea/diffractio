# !/usr/bin/env python3

"""Tests for get('E' | 'H' | 'fields') and draw('intensities') in the vector frames."""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 8)
y = np.linspace(-30 * um, 30 * um, 6)
z = np.linspace(0 * um, 40 * um, 5)

AXES = {
    "X": dict(x=x),
    "Z": dict(z=z),
    "XY": dict(x=x, y=y),
    "XZ": dict(x=x, z=z),
    "XYZ": dict(x=x, y=y, z=z),
}


def vector_field(frame):
    E = Diffractio("vector", "field", **AXES[frame], wavelength=wavelength)
    rng = np.random.default_rng(1)
    shape = E.Ex.shape
    E.Ex = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    E.Ey = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    E.Ez = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return E


@pytest.mark.parametrize("frame", AXES)
def test_get_E_matrices(frame):
    E = vector_field(frame)
    Ex, Ey, Ez = E.get("E")
    assert Ex is E.Ex and Ey is E.Ey and Ez is E.Ez


@pytest.mark.parametrize("frame", AXES)
def test_get_E_as_scalar_fields(frame):
    """is_matrix=False gives scalar fields of the same frame, ready to draw (B33)."""
    E = vector_field(frame)
    components = E.get("E", is_matrix=False)
    for u, matrix in zip(components, (E.Ex, E.Ey, E.Ez)):
        assert type(u).__name__ == f"Scalar_field_{frame}"
        assert u.wavelength == E.wavelength
        for axis in frame.lower():
            assert np.array_equal(getattr(u, axis), getattr(E, axis))
        assert np.array_equal(u.u, matrix)
        assert u.u is not matrix  # changing the scalar field does not change E


def test_get_fields_without_H():
    """'fields' returns (E, None) when H has not been computed (B33)."""
    E = vector_field("XY")
    (Ex, Ey, Ez), H = E.get("fields")
    assert Ex is E.Ex and H is None

    (Ex, Ey, Ez), H = E.get("fields", is_matrix=False)
    assert type(Ex).__name__ == "Scalar_field_XY" and H is None


def test_get_H_not_computed():
    E = vector_field("XY")
    with pytest.raises(ValueError, match="H"):
        E.get("H")


@pytest.mark.parametrize("frame", ["X", "Z", "XY"])
@pytest.mark.parametrize("with_Ez", [False, True])
def test_draw_intensities_returns_three_axes(frame, with_Ez):
    """Always (h1, h2, h3); h3 is None when Ez is negligible and not drawn (B34)."""
    E = vector_field(frame)
    if not with_Ez:
        E.Ez = np.zeros_like(E.Ex)
    h1, h2, h3 = E.draw(kind="intensities")
    assert h1 is not None and h2 is not None
    assert (h3 is not None) == with_Ez
