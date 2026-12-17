# !/usr/bin/env python3

"""Vertices of Scalar_mask_XY.polygon and Scalar_mask_XZ.polygon (B169).

The vertices were moved to the nearest point of the grid (nearest2) and the points inside were found with the
indexes: a vertex could move half a pixel, so the angle of a prism changed with the grid. Now the points of the
grid inside the polygon are found with their positions and the exact vertices.
"""

import numpy as np
import pytest

from diffractio import Diffractio, um

wavelength = 0.6328 * um
axis = np.linspace(-50 * um, 50 * um, 101)  # step 1 um: the vertices below are between points

rectangle = np.array([(10.4, -20.4), (30.4, -20.4), (30.4, 5.4), (10.4, 5.4)]) * um
triangle = np.array([(-40.3, -30.7), (35.2, -10.1), (-5.6, 42.9)]) * um


def inside_rectangle(a, b):
    return (a > 10.4) & (a < 30.4) & (b > -20.4) & (b < 5.4)


def inside_triangle(a, b):
    """Points on the left of the three edges (counterclockwise vertices)."""
    inside = np.ones_like(a, dtype=bool)
    for (a1, b1), (a2, b2) in zip(triangle, np.roll(triangle, -1, axis=0)):
        inside &= (a2 - a1) * (b - b1) - (b2 - b1) * (a - a1) > 0
    return inside


@pytest.mark.parametrize("name", ["rectangle", "triangle"])
def test_polygon_XY(name):
    vertices = rectangle if name == "rectangle" else triangle
    expected = inside_rectangle if name == "rectangle" else inside_triangle
    t = Diffractio("scalar", "mask", x=axis, y=axis, wavelength=wavelength)
    t.polygon(vertices)  # vertices (x, y)
    assert np.array_equal(t.u == 1, expected(t.X, t.Y))


@pytest.mark.parametrize("name", ["rectangle", "triangle"])
def test_polygon_XZ(name):
    vertices = rectangle if name == "rectangle" else triangle
    expected = inside_rectangle if name == "rectangle" else inside_triangle
    t = Diffractio("scalar", "mask", x=axis, z=axis, wavelength=wavelength)
    t.polygon(vertices=vertices, refractive_index=1.5)  # vertices (z, x)
    assert np.array_equal(t.n == 1.5, expected(t.Z, t.X))
