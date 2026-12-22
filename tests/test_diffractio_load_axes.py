"""Diffractio(..., axes=...) for objects without coordinates and Diffractio.load for saved objects."""

import numpy as np
import pytest

from diffractio import Diffractio, um
from diffractio.diffractio import _CLASSES
from diffractio.scalar_fields_R import hankel_positions

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 32)
y = np.linspace(-20 * um, 20 * um, 24)
z = np.linspace(0, 40 * um, 16)
r = np.linspace(0, 20 * um, 32)
COORDINATES = {
    "X": dict(x=x),
    "XY": dict(x=x, y=y),
    "XZ": dict(x=x, z=z),
    "XYZ": dict(x=x, y=y, z=z),
    "Z": dict(z=z),
    "R": dict(r=r),
    "RZ": dict(r=r, z=z),
}


@pytest.mark.parametrize("key", list(_CLASSES), ids=lambda k: "-".join(k))
def test_axes_without_coordinates(key):
    kind, frame, axes = key
    obj = Diffractio(kind, frame, axes=axes, wavelength=wavelength)
    assert type(obj) is _CLASSES[key]
    assert obj.wavelength == wavelength


@pytest.mark.parametrize("key", list(_CLASSES), ids=lambda k: "-".join(k))
def test_axes_with_coordinates_is_the_same(key):
    kind, frame, axes = key
    obj = Diffractio(kind, frame, axes=axes, wavelength=wavelength, **COORDINATES[axes])
    assert type(obj) is _CLASSES[key]
    for name, value in COORDINATES[axes].items():
        if name == "r":  # the positions of the Hankel transform, with the same r_max and number of points
            assert np.allclose(obj.r, hankel_positions(value.max(), len(value)))
        else:
            assert np.array_equal(getattr(obj, name), value)


def test_axes_disagree_with_coordinates():
    with pytest.raises(ValueError, match="does not agree"):
        Diffractio("scalar", "mask", axes="XZ", x=x, y=y, wavelength=wavelength)


def test_axes_invalid():
    with pytest.raises(ValueError, match="axes must be"):
        Diffractio("scalar", "mask", axes="YZ", wavelength=wavelength)


def test_without_coordinates_nor_axes():
    with pytest.raises(ValueError, match="at least one"):
        Diffractio("scalar", "mask", wavelength=wavelength)


@pytest.mark.parametrize(
    "kind, frame, axes",
    [("scalar", "mask", "XY"), ("scalar", "field", "XZ"), ("scalar", "source", "X"), ("vector", "field", "XY")],
)
def test_load_restores_class_and_data(kind, frame, axes, tmp_path):
    obj = Diffractio(kind, frame, wavelength=wavelength, **COORDINATES[axes])
    if kind == "scalar":
        obj.u = np.random.default_rng(0).random(obj.u.shape) + 0j
    else:
        obj.Ex = np.random.default_rng(0).random(obj.Ex.shape) + 0j
    filename = str(tmp_path / "data.npz")
    obj.save_data(filename)

    loaded = Diffractio.load(filename)
    assert type(loaded) is type(obj)
    assert loaded.wavelength == wavelength
    field = "u" if kind == "scalar" else "Ex"
    assert np.array_equal(getattr(loaded, field), getattr(obj, field))


def test_load_unknown_file(tmp_path):
    filename = str(tmp_path / "other.npz")
    np.savez_compressed(filename, dict={"a": 1})
    with pytest.raises(ValueError, match="does not say"):
        Diffractio.load(filename)
