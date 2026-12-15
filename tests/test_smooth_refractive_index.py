"""Scalar_field_XZ.smooth_refractive_index.

B98: the filters shifted n: fftshift after the convolution, and kernels not centred on a pixel (type 1: box of
     2 p pixels; type 2: Gaussian centred between pixels with N even). Type 2 used pixels_filtering as sigma in um,
     not in pixels; type 1 swapped the names of the axes; the docstring swapped the directions of types 2 and 3;
     the convolution was circular (it mixed the opposite edges). Now the kernels are centred, in pixels, and the
     edges are extended (scipy.ndimage, mode 'nearest').
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def field_with_block(nx=200, nz=160, x_block=(-10 * um, 14 * um), z_block=(12 * um, 30 * um), n_block=1.5):
    x = np.linspace(-25 * um, 25 * um, nx)
    z = np.linspace(0, 40 * um, nz)
    u = Diffractio("scalar", "field", x=x, z=z, wavelength=wavelength)
    u.n = np.ones((nz, nx), dtype=complex)
    inside = (u.X >= x_block[0]) & (u.X <= x_block[1]) & (u.Z >= z_block[0]) & (u.Z <= z_block[1])
    u.n[inside] = n_block
    return u


def centre(weights, axis_values, axis):
    profile = weights.sum(axis=1 - axis)
    return np.sum(profile * axis_values) / profile.sum()


@pytest.mark.parametrize("nx", [200, 201])
@pytest.mark.parametrize("type_filter", [1, 2, 3])
def test_no_shift(type_filter, nx):
    """B98: the filters do not move the refractive index (centre of n - 1 in x and in z) and keep its sum."""
    u = field_with_block(nx=nx)
    before = np.real(u.n) - 1
    u.smooth_refractive_index(type_filter=type_filter, pixels_filtering=3, max_diff_filter=0.1)
    after = np.real(u.n) - 1
    assert np.abs(after - before).max() > 0.01  # it has filtered
    dx, dz = u.x[1] - u.x[0], u.z[1] - u.z[0]
    assert centre(after, u.x, axis=1) == pytest.approx(centre(before, u.x, axis=1), abs=0.01 * dx)
    assert centre(after, u.z, axis=0) == pytest.approx(centre(before, u.z, axis=0), abs=0.01 * dz)
    assert after.sum() == pytest.approx(before.sum(), rel=1e-9)


def test_directions():
    """Type 2 smooths along x (only the planes z where n changes along x); types 1 and 3 along z."""
    for type_filter, axis in [(1, 0), (2, 1), (3, 0)]:
        u = field_with_block()
        before = np.real(u.n).copy()
        u.smooth_refractive_index(type_filter=type_filter, pixels_filtering=3, max_diff_filter=0.1)
        changed = np.abs(np.real(u.n) - before) > 1e-9
        # along the other axis, the profile of n crosses the block only at its edges: count changes
        if axis == 1:
            assert changed[:, 0:5].sum() == 0 and changed.any()  # far from the block in x nothing changes
            assert not changed[0:5, :].any()  # planes without block are not filtered
        else:
            assert changed[0:5, :].sum() == 0 and changed.any()  # far from the block in z nothing changes


def test_sigma_in_pixels():
    """B98: in type 2, pixels_filtering is the width (sigma) of the Gaussian in pixels, not in um."""
    u = field_with_block()
    dx = u.x[1] - u.x[0]
    u.smooth_refractive_index(type_filter=2, pixels_filtering=2, max_diff_filter=0.1)
    iz = np.argmin(np.abs(u.z - 20 * um))
    profile = np.real(u.n[iz, :]) - 1
    left = profile[u.x < 2 * um] / 0.5
    # width 10 %...90 % of an edge smoothed by a Gaussian: 2.563 sigma
    x_left = u.x[u.x < 2 * um]
    width = np.interp(0.9, left, x_left) - np.interp(0.1, left, x_left)
    assert width == pytest.approx(2.563 * 2 * dx, rel=0.15)


def test_edges_not_mixed():
    """B98: an object at one edge of the window does not appear at the opposite edge (no circular convolution)."""
    u = field_with_block(x_block=(-25 * um, -15 * um))
    u.smooth_refractive_index(type_filter=2, pixels_filtering=4, max_diff_filter=0.1)
    assert np.abs(np.real(u.n[:, -10:]) - 1).max() < 1e-12


# B114: draw_check drew the differences of n transposed (array (z, x) with z in the horizontal axis), failed with
# type 3 (filtered positions x drawn against z), and an unknown type_filter gave UnboundLocalError


@pytest.mark.parametrize("type_filter", [1, 2, 3])
def test_draw_check(type_filter):
    import matplotlib.pyplot as plt

    u = field_with_block()
    u.smooth_refractive_index(type_filter=type_filter, pixels_filtering=3, draw_check=True)
    figures = [plt.figure(number) for number in plt.get_fignums()[-2:]]
    lines = figures[0].axes[0].lines[0]
    axis = u.x if type_filter == 3 else u.z
    np.testing.assert_array_equal(lines.get_xdata(), axis)
    image = figures[1].axes[0].images[0]
    assert image.get_array().shape == (len(u.x), len(u.z))  # rows: x (vertical axis), columns: z
    plt.close("all")


def test_unknown_type_filter():
    u = field_with_block()
    with pytest.raises(ValueError):
        u.smooth_refractive_index(type_filter=4)


# B120: draw(draw_borders=True) after smooth_refractive_index detected the borders of the smoothed index: every
# pixel of the smooth transition was a border (bands tens of pixels wide). The borders are the surfaces of the
# objects, before smoothing: smooth_refractive_index keeps them, and the drawings use them while n does not change.


def border_points_drawn(u, method="draw"):
    import matplotlib.pyplot as plt

    plt.close("all")
    if method == "draw":
        u.u = np.ones_like(u.n)
        u.draw(draw_borders=True)
    else:
        u.draw_refractive_index(draw_borders=True)
    ax = plt.gcf().axes[0]
    points = sum(len(line.get_xdata()) for line in ax.lines)
    plt.close("all")
    return points


@pytest.mark.parametrize("method", ["draw", "draw_refractive_index"])
def test_borders_of_smoothed_index_are_the_surfaces(method):
    u = field_with_block()
    sharp = border_points_drawn(u, method)
    u.smooth_refractive_index(type_filter=2, pixels_filtering=4, max_diff_filter=0.1)
    assert border_points_drawn(u, method) == sharp


def test_borders_detected_again_when_n_changes():
    u = field_with_block()
    u.smooth_refractive_index(type_filter=2, pixels_filtering=4, max_diff_filter=0.1)
    before = border_points_drawn(u)
    u.n[:, :5] = 2.0  # a new object at the edge: the stored borders are no longer valid
    assert border_points_drawn(u) != before
