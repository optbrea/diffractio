"""Masks of Scalar_mask_XY and Scalar_mask_XZ compared with the geometry that they have to draw (B218-B222)."""

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.scalar_masks_XZ import Scalar_mask_XZ
from diffractio.utils_math import laguerre_polynomial_nk

wavelength = 0.6328 * um
x = np.linspace(-50 * um, 50 * um, 201)
y = np.linspace(-40 * um, 40 * um, 161)
z = np.linspace(0 * um, 60 * um, 121)


def mask_XY():
    return Scalar_mask_XY(x, y, wavelength)


def mask_XZ(n_background=1.0):
    return Scalar_mask_XZ(x, z, wavelength, n_background)


def test_set_amplitude_keeps_the_sign():
    t = mask_XY()
    t.u = np.where(t.X > 0, 0.5, -0.25).astype(complex)
    t.set_amplitude(q=False, positive=False)
    assert np.allclose(t.u, np.where(t.X > 0, 0.5, -0.25))


def test_circular_sector_with_integer_radius():
    t1, t2 = mask_XY(), mask_XY()
    t1.circular_sector(r0=(0, 0), radii=30, angles=(0, 90 * degrees))
    t2.circular_sector(r0=(0, 0), radii=(0, 30.0), angles=(0, 90 * degrees))
    assert np.array_equal(t1.u, t2.u)
    assert np.isclose(np.sum(np.abs(t1.u)) * 0.5 * 0.5, np.pi * 30**2 / 4, rtol=0.05)


def test_bullseye_without_num_rings():
    t1, t2 = mask_XY(), mask_XY()
    kwargs = dict(r0=(0, 0), num_arms=6, period=10 * um, fill_factor=0.5)
    t1.bullseye(**kwargs)
    t2.bullseye(num_rings=0, **kwargs)
    assert np.array_equal(t1.u, t2.u)
    assert 0 < np.mean(np.abs(t1.u)) < 1


@pytest.mark.parametrize("size", [20, 20.0, (20,)])
def test_hammer_with_one_size(size):
    t1, t2 = mask_XY(), mask_XY()
    t1.hammer(r0=(0, 0), size=size, hammer_width=5 * um)
    t2.hammer(r0=(0, 0), size=(20 * um, 20 * um), hammer_width=5 * um)
    assert np.array_equal(t1.u, t2.u)


def test_laguerre_gauss_binary_phase():
    n, l, w0 = 2, 1, 20 * um
    t = mask_XY()
    t.laguerre_gauss_binary(r0=(0, 0), w0=w0, n=n, l=l)
    radial = laguerre_polynomial_nk(2 * (t.X**2 + t.Y**2) / w0**2, n, l)
    assert np.allclose(np.abs(t.u), 1)
    assert np.allclose(t.u, np.where(radial > 0, -1, 1) * np.exp(1j * l * np.arctan2(t.Y, t.X)))


@pytest.mark.parametrize("position", [(-10 * um, 20 * um), (40 * um, 50 * um)])
def test_dots_XZ_position_and_background(position):
    t = mask_XZ(n_background=1.33)
    t.dots(positions=position, refractive_index=1.5)
    (i_z,), (i_x,) = np.where(np.isclose(t.n, 1.5))
    assert np.allclose((x[i_x], z[i_z]), position)
    assert np.isclose(t.n, 1.33).sum() == t.n.size - 1


@pytest.mark.parametrize("xlim, ylim", [((-20, 20), (0, 10)), ((-45, 45), (-35, 35))])
def test_dots_regular_positions(xlim, ylim):
    t = mask_XY()
    t.dots_regular(xlim=xlim, ylim=ylim, num_data=(3, 2))
    i_y, i_x = np.where(t.u == 1)
    expected = [(x0, y0) for y0 in np.linspace(*ylim, 2) for x0 in np.linspace(*xlim, 3)]
    assert np.allclose(np.column_stack((x[i_x], y[i_y])), expected)


def test_several_dots_XZ():
    t = mask_XZ()
    x0, z0 = np.array([0.0, 40.0]), np.array([10.0, 55.0])
    t.dots(positions=(x0, z0), refractive_index=1.5)
    i_z, i_x = np.where(np.isclose(t.n, 1.5))
    assert np.allclose(x[i_x], x0) and np.allclose(z[i_z], z0)


@pytest.mark.parametrize("x_sides", [None, (-15 * um, 15 * um)])
@pytest.mark.parametrize("angle", [0, 30 * degrees, -20 * degrees])
def test_mask_from_array_rotates(angle, x_sides):
    """Two flat surfaces of width 30 um at z = -5 and 5 um from r0: a rectangle that rotates around r0."""
    r0 = (5 * um, 30 * um)
    x_surface = np.linspace(-15 * um, 15 * um, 11)
    t1, t2 = mask_XZ(), mask_XZ()
    sides = None if x_sides is None else (x_sides[0] + r0[0], x_sides[1] + r0[0])
    t1.mask_from_array(
        r0=r0,
        refractive_index=1.5,
        array1=np.array([x_surface, np.full(11, -5.0)]),
        array2=np.array([x_surface, np.full(11, 5.0)]),
        x_sides=sides,
        angle=angle,
        interp_kind="linear",
    )
    t2.square(r0=r0, size=(30 * um, 10 * um), refractive_index=1.5, angle=angle)
    different = np.sum(~np.isclose(t1.n, t2.n))
    assert np.isclose(t2.n, 1.5).sum() > 1000
    assert different < 0.1 * np.isclose(t2.n, 1.5).sum()  # only one row or column of pixels at the border
