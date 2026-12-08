# !/usr/bin/env python3

"""Tests for the Diffractio factory (unified API)."""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.scalar_fields_X import Scalar_field_X
from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
from diffractio.scalar_fields_XZ import Scalar_field_XZ
from diffractio.scalar_fields_Z import Scalar_field_Z
from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ
from diffractio.scalar_masks_XZ import Scalar_mask_XZ
from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.vector_fields_X import Vector_field_X
from diffractio.vector_fields_XY import Vector_field_XY
from diffractio.vector_fields_XYZ import Vector_field_XYZ
from diffractio.vector_fields_XZ import Vector_field_XZ
from diffractio.vector_fields_Z import Vector_field_Z
from diffractio.vector_masks_XY import Vector_mask_XY
from diffractio.vector_sources_XY import Vector_source_XY

wavelength = 0.6328 * um
x = np.linspace(-50 * um, 50 * um, 32)
y = np.linspace(-40 * um, 40 * um, 16)
z = np.linspace(10 * um, 100 * um, 8)

AXES = {"X": dict(x=x), "XY": dict(x=x, y=y), "XZ": dict(x=x, z=z), "XYZ": dict(x=x, y=y, z=z), "Z": dict(z=z)}

VALID = [
    ("scalar", "source", "X", Scalar_source_X),
    ("scalar", "mask", "X", Scalar_mask_X),
    ("scalar", "field", "X", Scalar_field_X),
    ("scalar", "source", "XY", Scalar_source_XY),
    ("scalar", "mask", "XY", Scalar_mask_XY),
    ("scalar", "field", "XY", Scalar_field_XY),
    ("scalar", "mask", "XZ", Scalar_mask_XZ),
    ("scalar", "field", "XZ", Scalar_field_XZ),
    ("scalar", "mask", "XYZ", Scalar_mask_XYZ),
    ("scalar", "field", "XYZ", Scalar_field_XYZ),
    ("scalar", "field", "Z", Scalar_field_Z),
    ("vector", "field", "X", Vector_field_X),
    ("vector", "source", "XY", Vector_source_XY),
    ("vector", "mask", "XY", Vector_mask_XY),
    ("vector", "field", "XY", Vector_field_XY),
    ("vector", "field", "XZ", Vector_field_XZ),
    ("vector", "field", "XYZ", Vector_field_XYZ),
    ("vector", "field", "Z", Vector_field_Z),
]


@pytest.mark.parametrize("kind, frame, axes, cls", VALID, ids=[f"{k}-{f}-{a}" for k, f, a, _ in VALID])
def test_valid_combinations(kind, frame, axes, cls):
    """Each valid combination returns the right class, initialized as the class itself."""
    u = Diffractio(kind, frame, **AXES[axes], wavelength=wavelength, n_background=1.5, info="test")
    reference = cls(**AXES[axes], wavelength=wavelength, n_background=1.5, info="test")

    assert type(u) is cls
    assert u.wavelength == wavelength
    assert u.n_background == reference.n_background
    assert u.info == "test"
    for axis in axes.lower():
        np.testing.assert_array_equal(getattr(u, axis), AXES[axes][axis])


@pytest.mark.parametrize(
    "kind, frame, axes",
    [
        ("scalar", "source", "XZ"),
        ("scalar", "source", "XYZ"),
        ("scalar", "source", "Z"),
        ("scalar", "mask", "Z"),
        ("vector", "mask", "X"),
        ("vector", "source", "X"),
        ("vector", "mask", "XZ"),
        ("scalar", "sorce", "X"),
        ("vectorial", "field", "X"),
    ],
)
def test_invalid_combinations_raise(kind, frame, axes):
    """Non-existing combinations or typos raise ValueError instead of returning an empty object."""
    with pytest.raises(ValueError):
        Diffractio(kind, frame, **AXES[axes], wavelength=wavelength)


def test_no_axes_raises():
    with pytest.raises(ValueError):
        Diffractio("scalar", "field", wavelength=wavelength)


def test_error_message_lists_options():
    """The error message tells which frames exist for the given axes."""
    with pytest.raises(ValueError, match="mask.*field|field.*mask"):
        Diffractio("scalar", "source", x=x, z=z, wavelength=wavelength)


def test_usable_in_propagation():
    """Objects created with Diffractio work as the classes: slit + RS in XZ."""
    x0 = np.linspace(-50 * um, 50 * um, 256)
    z0 = np.linspace(20 * um, 200 * um, 16)

    u0 = Diffractio("scalar", "source", x=x0, wavelength=wavelength)
    u0.plane_wave()
    t0 = Diffractio("scalar", "mask", x=x0, wavelength=wavelength)
    t0.slit(x0=0, size=20 * um)
    u = Diffractio("scalar", "field", x=x0, z=z0, wavelength=wavelength)
    u.incident_field(u0 * t0)
    u.RS(num_processors=1)

    v0 = Scalar_source_X(x=x0, wavelength=wavelength)
    v0.plane_wave()
    s0 = Scalar_mask_X(x=x0, wavelength=wavelength)
    s0.slit(x0=0, size=20 * um)
    v = Scalar_field_XZ(x=x0, z=z0, wavelength=wavelength)
    v.incident_field(v0 * s0)
    v.RS(num_processors=1)

    np.testing.assert_array_equal(u.u, v.u)


@pytest.mark.parametrize(
    "args",
    [
        (x, wavelength),  # old style Scalar_source_X(x, wavelength): wavelength would become y
        (x, y, wavelength),  # wavelength would become z
    ],
)
def test_coordinates_are_keyword_only(args):
    """Coordinates and wavelength given by position raise TypeError instead of a wrong object (B55)."""
    with pytest.raises(TypeError):
        Diffractio("scalar", "source", *args)
