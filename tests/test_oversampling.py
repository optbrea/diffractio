# !/usr/bin/env python3

"""Tests for oversampling in the scalar frames (X, Z, XY, XZ, XYZ).

Oversampling divides every pixel into `factor` equal subpixels that keep the
value of the original pixel. The subpixels are centred inside the original
pixel, so the pixel size becomes exactly dx/factor and the mask is not
stretched.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 5)
y = np.linspace(-30 * um, 30 * um, 7)
z = np.linspace(0 * um, 40 * um, 3)

# frame -> (kind, coordinates, array axis of each coordinate in u)
FRAMES = {
    "X": ("mask", dict(x=x), dict(x=0)),
    "Z": ("field", dict(z=z), dict(z=0)),
    "XY": ("mask", dict(x=x, y=y), dict(x=1, y=0)),
    "XZ": ("mask", dict(x=x, z=z), dict(x=1, z=0)),
    "XYZ": ("mask", dict(x=x, y=y, z=z), dict(x=1, y=0, z=2)),
}
FACTORS = {"X": (3,), "Z": (3,), "XY": (2, 3), "XZ": (2, 3), "XYZ": (2, 3, 4)}


def _field(frame):
    kind, coordinates, axes = FRAMES[frame]
    u = Diffractio("scalar", kind, wavelength=wavelength, **coordinates)
    rng = np.random.default_rng(0)
    u.u = rng.random(u.u.shape) + 1j * rng.random(u.u.shape)
    if getattr(u, "n", None) is not None:
        u.n = rng.random(u.u.shape) + 1
    return u


def _expected_coordinate(values, factor):
    step = values[1] - values[0]
    offsets = (np.arange(factor) - (factor - 1) / 2) * step / factor
    return (values[:, None] + offsets[None, :]).ravel()


def _expected_array(array, factors, axes):
    result = array
    for name, factor in factors.items():
        result = result.repeat(factor, axis=axes[name])
    return result


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("use_tuple", [False, True])
def test_oversampling_shape_coordinates_and_values(frame, use_tuple):
    kind, coordinates, axes = FRAMES[frame]
    names = list(coordinates)
    factor_values = FACTORS[frame] if use_tuple else (3,) * len(names)
    factor_rate = tuple(factor_values) if use_tuple else 3
    factors = dict(zip(names, factor_values))

    u = _field(frame)
    u_old, n_old = u.u.copy(), getattr(u, "n", None)
    n_old = None if n_old is None else n_old.copy()

    result = u.oversampling(factor_rate)

    assert result is None
    for name in names:
        new = getattr(u, name)
        expected = _expected_coordinate(coordinates[name], factors[name])
        np.testing.assert_allclose(new, expected)
        step_old = coordinates[name][1] - coordinates[name][0]
        np.testing.assert_allclose(np.diff(new), step_old / factors[name])
        # the centre of the region does not move
        assert new.mean() == pytest.approx(coordinates[name].mean())

    np.testing.assert_array_equal(u.u, _expected_array(u_old, factors, axes))
    if n_old is not None:
        np.testing.assert_array_equal(u.n, _expected_array(n_old, factors, axes))

    # meshgrids, when the frame has them, agree with the new coordinates
    for name in names:
        grid = getattr(u, name.upper(), None)
        if grid is not None and len(names) > 1:
            assert grid.shape == u.u.shape
            values = np.moveaxis(grid, axes[name], 0)
            np.testing.assert_allclose(
                values.reshape(len(getattr(u, name)), -1)[:, 0], getattr(u, name))


@pytest.mark.parametrize("frame", FRAMES)
def test_oversampling_new_field_keeps_original(frame):
    u = _field(frame)
    u_old = u.u.copy()
    coordinates_old = {name: getattr(u, name).copy() for name in FRAMES[frame][1]}

    u_new = u.oversampling(2, new_field=True)

    assert u_new is not u
    assert u_new.u.size == u_old.size * 2 ** len(coordinates_old)
    np.testing.assert_array_equal(u.u, u_old)
    for name, values in coordinates_old.items():
        np.testing.assert_array_equal(getattr(u, name), values)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("factor_rate", [0, -2, 1.5, (2, 2, 2, 2)])
def test_oversampling_invalid_factor_raises(frame, factor_rate):
    u = _field(frame)
    with pytest.raises(ValueError):
        u.oversampling(factor_rate)


@pytest.mark.parametrize("frame", FRAMES)
def test_oversampling_factor_one_changes_nothing(frame):
    u = _field(frame)
    u_old = u.u.copy()
    u.oversampling(1)
    np.testing.assert_array_equal(u.u, u_old)
