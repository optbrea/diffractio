# !/usr/bin/env python3
"""Axes of the arrays of the XYZ frames since diffractio 2.0: (z, y, x).

- u, n, Ex, ... have shape (len(z), len(y), len(x)) and are contiguous: u[k] is the plane z[k] (the u of a
  Scalar_field_XY) and u[:, j, :] is the u of a Scalar_field_XZ (axes (z, x)), as in the XY and XZ frames.
- X, Y, Z are read-only views of x, y, z (utils_math.grid_XYZ): they take no memory, also after duplicate.
- The files saved before 2.0, with the axes (y, x, z), are converted when they are loaded.

The grids have different numbers of points in x, y and z, so that a swap of axes gives an error or a different
value.
"""

import os

import numpy as np
import pytest

from diffractio import um
from diffractio import utils_save
from diffractio.diffractio import Diffractio
from diffractio.utils_math import grid_XYZ

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 24)
y = np.linspace(-15 * um, 15 * um, 18)
z = np.linspace(0, 10 * um, 11)
shape = (len(z), len(y), len(x))


def different_values(X, Y, Z):
    """A different value at each point, which says where it is."""
    return X + 100 * Y + 10000 * Z + 1j * (X - Y)


def scalar_field():
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.u = different_values(u.X, u.Y, u.Z)
    u.n = 1 + 0.01 * np.abs(different_values(u.X, u.Y, u.Z))
    return u


def vector_field():
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    for i, name in enumerate(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")):
        setattr(E, name, (i + 1) * different_values(E.X, E.Y, E.Z))
    E.n = 1 + 0.01 * np.abs(different_values(E.X, E.Y, E.Z))
    return E


def test_grid_XYZ():
    X, Y, Z = grid_XYZ(x, y, z)
    for grid, values in ((X, x[None, None, :]), (Y, y[None, :, None]), (Z, z[:, None, None])):
        assert grid.shape == shape
        np.testing.assert_array_equal(grid, np.broadcast_to(values, shape))
        assert not grid.flags.writeable
        assert sorted(grid.strides)[:2] == [0, 0]  # no memory: a view of the vector


@pytest.mark.parametrize("kind", [("scalar", "field"), ("scalar", "mask"), ("vector", "field")])
def test_new_arrays_are_contiguous(kind):
    u = Diffractio(*kind, x=x, y=y, z=z, wavelength=wavelength)
    names = ("u", "n") if kind[0] == "scalar" else ("Ex", "Ey", "Ez", "n")
    for name in names:
        array = getattr(u, name)
        assert array.shape == shape
        assert array.flags.c_contiguous  # not np.zeros_like(X), which copies the strides of the view


def test_X_cannot_be_written():
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=wavelength)
    with pytest.raises(ValueError, match="read-only"):
        u.X[0, 0, 0] = 1


def test_planes_are_XY_and_XZ_fields():
    u = scalar_field()
    iz, iy, ix = 4, 7, 15
    np.testing.assert_array_equal(u.u[iz], different_values(*np.meshgrid(x, y), z[iz]))
    plane = u.to_Scalar_field_XY(iz0=iz)
    np.testing.assert_array_equal(plane.u, u.u[iz])
    cut_xz = u.to_Scalar_field_XZ(iy0=iy)
    assert cut_xz.u.shape == (len(z), len(x))
    np.testing.assert_array_equal(cut_xz.u, u.u[:, iy, :])
    np.testing.assert_array_equal(u.to_Scalar_field_XZ(iy0=iy, is_class=False, matrix=True), cut_xz.u)
    cut_yz = u.to_Scalar_field_YZ(ix0=ix)
    assert cut_yz.u.shape == (len(z), len(y))
    np.testing.assert_array_equal(cut_yz.u, u.u[:, :, ix])


@pytest.mark.parametrize("make", [scalar_field, vector_field])
def test_duplicate_keeps_the_views(make):
    u = make()
    copy = u.duplicate()
    for name in ("X", "Y", "Z"):
        grid = getattr(copy, name)
        assert not grid.flags.writeable and 0 in grid.strides
        np.testing.assert_array_equal(grid, getattr(u, name))
    assert np.shares_memory(copy.X, copy.x) and not np.shares_memory(copy.X, u.x)


def write_old_file(u, filename, names):
    """A file as diffractio 1.x wrote it (format version 1): the arrays with the axes (y, x, z) and the meshgrids
    np.meshgrid(x, y, z)."""
    old = u.duplicate()
    for name in names:
        setattr(old, name, np.ascontiguousarray(np.transpose(getattr(u, name), (1, 2, 0))))
    old.X, old.Y, old.Z = np.meshgrid(u.x, u.y, u.z)
    version = utils_save.FORMAT_VERSION
    utils_save.FORMAT_VERSION = 1
    try:
        return old.save_data(filename)
    finally:
        utils_save.FORMAT_VERSION = version


@pytest.mark.parametrize("extension", ["npz", "h5", "mat"])
@pytest.mark.parametrize("make", [scalar_field, vector_field])
def test_old_files_are_converted(tmp_path, extension, make):
    if extension == "h5":
        pytest.importorskip("h5py")
    u = make()
    names = ("u", "n") if hasattr(u, "u") else ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "n")
    filename = write_old_file(u, str(tmp_path / f"old.{extension}"), names)
    loaded = Diffractio.load(filename)
    for name in names:
        np.testing.assert_array_equal(getattr(loaded, name), getattr(u, name))
    for name in ("X", "Y", "Z"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(u, name))
        assert 0 in getattr(loaded, name).strides


def test_old_pickled_npz_is_converted(tmp_path):
    """The oldest save_data: the dictionary of the object, pickled in a .npz."""
    u = scalar_field()
    attributes = {
        "x": u.x,
        "y": u.y,
        "z": u.z,
        "wavelength": u.wavelength,
        "n_background": 1.0,
        "u": np.transpose(u.u, (1, 2, 0)),
        "n": np.transpose(u.n, (1, 2, 0)),
        "X": np.meshgrid(x, y, z)[0],
        "type": "Scalar_mask_XYZ",
    }
    filename = str(tmp_path / "very_old.npz")
    np.savez(filename, dict=np.array(attributes, dtype=object))
    loaded = Diffractio.load(filename)
    np.testing.assert_array_equal(loaded.u, u.u)
    np.testing.assert_array_equal(loaded.n, u.n)
    np.testing.assert_array_equal(loaded.X, u.X)


@pytest.mark.parametrize("make", [scalar_field, vector_field])
def test_new_files_are_not_converted(tmp_path, make):
    """A cubic grid: only the version of the file says whether its arrays must be transposed."""
    side = np.linspace(-5 * um, 5 * um, 8)
    kind = ("scalar", "mask") if make is scalar_field else ("vector", "field")
    u = Diffractio(*kind, x=side, y=side, z=side, wavelength=wavelength)
    name = "u" if kind[0] == "scalar" else "Ex"
    setattr(u, name, different_values(u.X, u.Y, u.Z))
    loaded = Diffractio.load(u.save_data(str(tmp_path / "new.npz")))
    np.testing.assert_array_equal(getattr(loaded, name), getattr(u, name))
    assert os.path.exists(tmp_path / "new.npz")
