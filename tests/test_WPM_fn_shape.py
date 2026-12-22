"""B94: WPM without storing (Scalar_field_X.WPM and Scalar_field_XY.WPM with fn(x, y, z, wavelength)) reshaped the
refractive index returned by fn: a wrong shape gave an unclear error ('cannot reshape array of size ...') or, with
the same number of points (e.g. (len(x), len(y)) instead of (len(y), len(x))), a wrong index without warning.
Now fn may return a number or the shape of the plane (with or without the axis z of length 1); any other shape
raises ValueError with the expected shape."""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_math import grid_XYZ

wavelength = 0.6328 * um
x = np.linspace(-10 * um, 10 * um, 32)
y = np.linspace(-8 * um, 8 * um, 24)
zs = np.linspace(0, 5 * um, 6)


def field_XY():
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=4 * um, z0=0)
    return u


def field_X():
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=0, w0=4 * um, z0=0)
    return u


def final_XY(fn):
    return field_XY().WPM(fn=fn, zs=zs, absorbing_edges=False)[0].u


def final_X(fn):
    return field_X().WPM(fn=fn, zs=zs, absorbing_edges=False)[0].u


def test_XY_accepted_shapes_give_the_same_field():
    plane = final_XY(lambda x_, y_, z_, wl: np.ones((len(y_), len(x_))))
    np.testing.assert_allclose(final_XY(lambda x_, y_, z_, wl: 1.0), plane)
    with_z = lambda x_, y_, z_, wl: np.ones(np.meshgrid(x_, y_, z_)[0].shape)  # (ny, nx, 1)  # noqa: E731
    np.testing.assert_allclose(final_XY(with_z), plane)
    # (1, ny, nx), as the arrays of Scalar_mask_XYZ (utils_math.grid_XYZ)
    with_z_first = lambda x_, y_, z_, wl: np.ones(grid_XYZ(x_, y_, np.atleast_1d(z_))[0].shape)  # noqa: E731
    np.testing.assert_allclose(final_XY(with_z_first), plane)


@pytest.mark.parametrize("shape", ["transposed", "1D"])
def test_XY_wrong_shape(shape):
    if shape == "transposed":
        fn = lambda x_, y_, z_, wl: np.ones((len(x_), len(y_)))  # noqa: E731
    else:
        fn = lambda x_, y_, z_, wl: np.ones(len(x_))  # noqa: E731
    with pytest.raises(ValueError, match="shape"):
        final_XY(fn)


def test_X_accepted_and_wrong_shapes():
    line = final_X(lambda x_, z_, wl: np.ones(len(x_)))
    np.testing.assert_allclose(final_X(lambda x_, z_, wl: 1.0), line)
    np.testing.assert_allclose(final_X(lambda x_, z_, wl: np.ones((len(x_), 1))), line)
    with_z = lambda x_, z_, wl: np.ones(np.meshgrid(x_, z_)[0].shape)  # (1, nx)  # noqa: E731
    np.testing.assert_allclose(final_X(with_z), line)
    with pytest.raises(ValueError, match="shape"):
        final_X(lambda x_, z_, wl: np.ones(len(x_) + 1))
