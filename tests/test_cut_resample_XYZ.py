"""Scalar_field_XYZ.cut_resample (B128; since B129 with the common function utils_math.cut_resample_arrays).

The arrays u and n have shape (len(y), len(x), len(z)). The grids have different numbers of points in x, y and z
and the field is off-centre, so that any swap of axes is detected.

Before B128: cropping took the indexes of x in the axis of y, and lost the last point of each axis; resampling
used the axes in the order (x, y, z) (ValueError when len(x) != len(y)), interpolated the phase (wrong values where
it jumps from -pi to pi), and interpolated n linearly (false refractive indexes at the borders of the objects).
"""

import numpy as np
import pytest

from diffractio import Diffractio

x = np.linspace(-10, 10, 41)  # step 0.5
y = np.linspace(-6, 6, 25)  # step 0.5
z = np.linspace(0, 5, 11)  # step 0.5
center = (3.0, -1.0, 2.0)


def exact_field(X, Y, Z):
    """Smooth field, off-centre, with a phase that turns several times (jumps from -pi to pi), and changes less
    than 0.4 rad between pixels (step 0.5), so that a linear interpolation is accurate."""
    gauss = np.exp(-((X - center[0]) ** 2 + (Y - center[1]) ** 2) / 8 - (Z - center[2]) ** 2 / 20)
    return gauss * np.exp(1j * (0.8 * X + 0.3 * Y + 0.6 * Z))


def field():
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=0.6)
    u.u = exact_field(u.X, u.Y, u.Z)
    # a box of n = 1.5 (off-centre)
    u.n[(np.abs(u.X - 4) < 2) & (np.abs(u.Y + 2) < 1.5) & (u.Z > 1)] = 1.5
    return u


def test_crop_axes_and_limits():
    u = field()
    c = u.cut_resample(x_limits=(-5, 5), y_limits=(-4, 4), z_limits=(1, 4), new_field=True)

    # the limits are included
    np.testing.assert_allclose(c.x[[0, -1]], (-5, 5))
    np.testing.assert_allclose(c.y[[0, -1]], (-4, 4))
    np.testing.assert_allclose(c.z[[0, -1]], (1, 4))
    assert c.u.shape == (len(c.y), len(c.x), len(c.z)) == c.n.shape == c.X.shape

    # the values are those of the field at the same points
    np.testing.assert_allclose(c.u, exact_field(c.X, c.Y, c.Z), atol=1e-14)
    np.testing.assert_array_equal(c.n == 1.5, (np.abs(c.X - 4) < 2) & (np.abs(c.Y + 2) < 1.5) & (c.Z > 1))


def test_crop_in_place():
    u = field()
    result = u.cut_resample(x_limits=(-5, 5), y_limits=(-4, 4))
    assert result is None
    np.testing.assert_allclose(u.x[[0, -1]], (-5, 5))
    np.testing.assert_allclose(u.z, z)  # z_limits not given: all z
    assert u.u.shape == (len(u.y), len(u.x), len(u.z)) == u.n.shape == u.X.shape
    np.testing.assert_allclose(u.u, exact_field(u.X, u.Y, u.Z), atol=1e-14)


@pytest.mark.parametrize("no_limits", [None, ""])
def test_no_limits_keep_the_field(no_limits):
    u = field()
    c = u.cut_resample(x_limits=no_limits, y_limits=no_limits, z_limits=no_limits, new_field=True)
    np.testing.assert_array_equal(c.x, x)
    np.testing.assert_array_equal(c.u, u.u)


def test_limits_outside_are_clipped():
    c = field().cut_resample(x_limits=(-50, 5), y_limits=(-4, 40), new_field=True)
    np.testing.assert_allclose(c.x[[0, -1]], (-10, 5))
    np.testing.assert_allclose(c.y[[0, -1]], (-4, 6))


def test_resample():
    """Resampling with len(x) != len(y): the field is interpolated at the new points, also where the phase jumps."""
    u = field()
    r = u.cut_resample(x_limits=(-5, 5), y_limits=(-4, 4), z_limits=(1, 4), num_points=(81, 33, 31), new_field=True)

    assert (len(r.x), len(r.y), len(r.z)) == (81, 33, 31)
    np.testing.assert_allclose(r.x[[0, -1]], (-5, 5))
    np.testing.assert_allclose(r.y[[0, -1]], (-4, 4))
    np.testing.assert_allclose(r.z[[0, -1]], (1, 4))
    assert r.u.shape == (33, 81, 31) == r.n.shape == r.X.shape

    # linear interpolation: error of a few % (the phase changes up to 0.4 rad between pixels)
    exact = exact_field(r.X, r.Y, r.Z)
    assert np.abs(r.u - exact).max() < 0.06 * np.abs(exact).max()

    # at the points of the old grid (steps 0.125, 0.25, 0.1 -> 0.5) the values are exact
    np.testing.assert_allclose(r.u[::2, ::4, ::5], exact[::2, ::4, ::5], atol=1e-12)


def test_resample_n_keeps_its_values():
    """n is not interpolated linearly: the new grid has only the refractive indexes of the field."""
    r = field().cut_resample(num_points=(57, 33, 17), new_field=True)
    assert set(np.unique(r.n)) <= {1.0 + 0j, 1.5 + 0j}
    inside = (np.abs(r.X - 4) < 2 - 0.25) & (np.abs(r.Y + 2) < 1.5 - 0.25) & (r.Z > 1 + 0.25)
    outside = (np.abs(r.X - 4) > 2 + 0.25) | (np.abs(r.Y + 2) > 1.5 + 0.25) | (r.Z < 1 - 0.25)
    assert np.all(r.n[inside] == 1.5) and np.all(r.n[outside] == 1.0)


def test_resample_with_one_number():
    """num_points as one number: the same for x, y and z."""
    r = field().cut_resample(num_points=20, new_field=True)
    assert (len(r.x), len(r.y), len(r.z)) == (20, 20, 20)
    assert r.u.shape == (20, 20, 20)


def test_resample_same_grid_is_the_crop():
    u = field()
    crop = u.cut_resample(x_limits=(-5, 5), y_limits=(-4, 4), z_limits=(1, 4), new_field=True)
    num_points = (len(crop.x), len(crop.y), len(crop.z))
    same = u.cut_resample(x_limits=(-5, 5), y_limits=(-4, 4), z_limits=(1, 4), num_points=num_points, new_field=True)
    np.testing.assert_allclose(same.u, crop.u, atol=1e-12)
    np.testing.assert_array_equal(same.n, crop.n)
