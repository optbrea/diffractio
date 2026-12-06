# !/usr/bin/env python3

"""Tests for parallel RS propagation in XZ and XYZ frames.

Parallel runs must give the same field as sequential runs, and must not
start a process pool (each task would copy the whole field object).
"""

import multiprocessing.pool
import pickle

import numpy as np
import pytest

from diffractio import um
from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
from diffractio.scalar_fields_XZ import Scalar_field_XZ
from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.scalar_sources_XY import Scalar_source_XY

wavelength = 0.6328 * um


@pytest.fixture
def no_process_pool(monkeypatch):
    """Fails the test if a multiprocessing.Pool is created."""

    def forbidden(*args, **kwargs):
        raise AssertionError("RS must not create a multiprocessing.Pool")

    monkeypatch.setattr(multiprocessing.pool.Pool, "__init__", forbidden)


def _field_XZ(z=None):
    x = np.linspace(-100 * um, 100 * um, 512)
    if z is None:
        z = np.linspace(10 * um, 500 * um, 64)
    u0 = Scalar_source_X(x, wavelength)
    u0.plane_wave()
    t = Scalar_mask_X(x, wavelength)
    t.slit(x0=0, size=40 * um)
    u = Scalar_field_XZ(x=x, z=z, wavelength=wavelength)
    u.incident_field(u0 * t)
    return u


def _field_XYZ():
    x = np.linspace(-50 * um, 50 * um, 64)
    y = np.linspace(-50 * um, 50 * um, 64)
    z = np.linspace(20 * um, 200 * um, 8)
    u0 = Scalar_source_XY(x, y, wavelength)
    u0.plane_wave()
    t = Scalar_mask_XY(x, y, wavelength)
    t.circle(r0=(0, 0), radius=20 * um)
    u = Scalar_field_XYZ(x=x, y=y, z=z, wavelength=wavelength)
    u.incident_field(u0 * t)
    return u


def test_RS_XZ_parallel_equals_sequential(no_process_pool):
    u_seq = _field_XZ()
    u_seq.RS(num_processors=1)

    u_par = _field_XZ()
    u_par.RS(num_processors=4)

    np.testing.assert_allclose(u_par.u, u_seq.u, rtol=1e-12, atol=1e-12)


def test_RS_XZ_parallel_equals_sequential_negative_z(no_process_pool):
    """With z < 0 and z >= 0 in the same range, each z uses its own kernel."""
    z = np.linspace(-200 * um, 300 * um, 50)

    u_seq = _field_XZ(z)
    u_seq.RS(num_processors=1)

    u_par = _field_XZ(z)
    u_par.RS(num_processors=4)

    np.testing.assert_allclose(u_par.u, u_seq.u, rtol=1e-12, atol=1e-12)


def test_RS_XYZ_parallel_equals_sequential(no_process_pool):
    u_seq = _field_XYZ()
    u_seq.RS(num_processors=1)

    u_par = _field_XYZ()
    u_par.RS(num_processors=4)

    np.testing.assert_allclose(u_par.u, u_seq.u, rtol=1e-12, atol=1e-12)


class _Example():
    def method(self, value):
        return 2 * value


def test_bound_methods_are_picklable():
    """Importing diffractio must not break pickling of bound methods."""
    import diffractio.scalar_fields_XZ  # noqa: F401

    restored = pickle.loads(pickle.dumps(_Example().method))

    assert restored(3) == 6
