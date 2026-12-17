# !/usr/bin/env python3
"""Errors that only printed a message (and went on) now raise ValueError or warn; debugging prints removed;
no bare except."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.scalar_fields_X import Scalar_field_X
from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.scalar_fields_XZ import Scalar_field_XZ
from diffractio.scalar_fields_Z import Scalar_field_Z
from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.utils_drawing import prepare_drawing
from diffractio.utils_math import distance, find_local_extrema
from diffractio.utils_multiprocessing import auxiliary_multiprocessing
from diffractio.utils_optics import MTF_ideal
from diffractio.vector_fields_XYZ import Vector_field_XYZ
from diffractio.vector_fields_Z import Vector_field_Z

wavelength = 0.6328 * um
x = np.linspace(-100 * um, 100 * um, 256)


def _square(value, constants):
    return value**2


@pytest.mark.parametrize("method", ["chirped_grating_p", "chirped_grating_q"])
def test_chirped_grating_phase_does_not_print(method, capsys):
    t = Scalar_mask_X(x, wavelength)
    getattr(t, method)(kind="phase", p0=10 * um, p1=20 * um, amp_min=0, amp_max=1, phase_max=np.pi, length=150 * um)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("method", ["chirped_grating_p", "chirped_grating_q"])
def test_chirped_grating_bad_kind_raises(method):
    t = Scalar_mask_X(x, wavelength)
    with pytest.raises(ValueError, match="kind"):
        getattr(t, method)(kind="wrong", p0=10 * um, p1=20 * um, amp_min=0, amp_max=1, phase_max=np.pi, length=150 * um)


@pytest.mark.parametrize("method", ["chirped_grating_p", "chirped_grating_q"])
def test_chirped_grating_too_long_warns(method, capsys):
    t = Scalar_mask_X(x, wavelength)
    with pytest.warns(UserWarning, match="length"):
        getattr(t, method)(
            kind="amplitude", p0=10 * um, p1=20 * um, amp_min=0, amp_max=1, phase_max=np.pi, length=1 * mm
        )
    assert capsys.readouterr().out == ""


def test_draw_bad_kind_raises():
    u_x = Scalar_field_X(x, wavelength)
    u_x.u = np.ones_like(x, dtype=complex)
    u_xy = Scalar_field_XY(x, x, wavelength)
    u_xz = Scalar_field_XZ(x, np.linspace(0, 100 * um, 32), wavelength)
    for field in (u_xy, u_xz):
        with pytest.raises(ValueError, match="kind"):
            field.draw(kind="wrong")
    with pytest.raises(ValueError, match="kind"):
        prepare_drawing(u_x.u, kind="wrong")
    v_z = Vector_field_Z(np.linspace(0, 100 * um, 32), wavelength)
    with pytest.raises(ValueError, match="kind"):
        v_z.draw(kind="wrong")


def test_draw_without_coordinates_raises():
    u_x = Scalar_field_X(x, wavelength)
    u_x.x = None
    with pytest.raises(ValueError, match="x"):
        u_x.draw()
    u_z = Scalar_field_Z(np.linspace(0, 100 * um, 32), wavelength)
    u_z.z = None
    with pytest.raises(ValueError, match="z"):
        u_z.draw()


def test_bad_kind_raises_in_utilities():
    y = np.cos(x / (10 * um))
    with pytest.raises(ValueError, match="kind"):
        find_local_extrema("wrong", y, x)
    with pytest.raises(ValueError, match="kind"):
        MTF_ideal(wavelength, 1 * mm, 10 * mm, kind="3D")


def test_add_no_overlap_does_not_print(capsys):
    u1 = Scalar_field_X(x, wavelength)
    u2 = Scalar_field_X(x, wavelength)
    u3 = Scalar_field_X(x, wavelength)
    u1.u[x < -50 * um] = 1
    u2.u[x > 50 * um] = 1
    u3.u[np.abs(x) < 10 * um] = 1
    u1.add((u2, u3), kind="no_overlap")
    assert capsys.readouterr().out == ""
    u4 = Scalar_field_X(x, wavelength)
    u4.u[np.abs(x) < 5 * um] = 1
    with pytest.raises(ValueError, match="field 1 overlaps"):
        u1.add((u3, u4), kind="no_overlap")


def test_add_distances_1D_does_not_print(capsys):
    u1 = Scalar_field_X(x, wavelength)
    u2 = Scalar_field_X(x, wavelength)
    u1.u[np.abs(x + 20 * um) < 30 * um] = 1
    u2.u[np.abs(x - 20 * um) < 30 * um] = 1
    u1.add(u2, kind="distances")
    assert capsys.readouterr().out == ""


def test_execute_multiprocessing_does_not_print(capsys):
    sc = auxiliary_multiprocessing()
    sc.execute_multiprocessing(_square, [1, 2, 3], None, 1)
    assert list(sc.result) == [1, 4, 9]
    assert capsys.readouterr().out == ""


def test_distance_arrays():
    assert distance(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == pytest.approx(5)
    p1 = np.zeros((3, 2))
    p2 = np.array([[3.0, 4.0], [6.0, 8.0], [0.0, 1.0]])
    assert distance(p1, p2) == pytest.approx([5, 10, 1])
    with pytest.raises(ValueError):
        distance(np.zeros((2, 3)), np.zeros((3, 2)))


def test_vector_XYZ_cuts_without_H():
    xs = np.linspace(-10 * um, 10 * um, 8)
    zs = np.linspace(0, 10 * um, 4)
    v = Vector_field_XYZ(xs, xs, zs, wavelength)
    v.Ex[:] = 1
    for cut in (v.to_Vector_field_XZ(y0=0), v.to_Vector_field_YZ(x0=0)):
        assert cut.Hx is None
        assert cut.Ex.shape == (len(zs), len(xs))
        assert cut.n.shape == (len(zs), len(xs))
    v.Hx, v.Hy, v.Hz = v.Ex.copy(), v.Ex.copy(), v.Ex.copy()
    assert v.to_Vector_field_XZ(y0=0).Hx.shape == (len(zs), len(xs))


@pytest.mark.parametrize("kind", ["source", "no_overlap", "refractive_index"])
def test_add_tuple_does_not_modify_self(kind):
    from diffractio.scalar_masks_XZ import Scalar_mask_XZ

    u1 = Scalar_field_X(x, wavelength)
    u2 = Scalar_field_X(x, wavelength)
    u1.u[x < -50 * um] = 1
    u2.u[x > 50 * um] = 1
    if kind == "refractive_index":
        z = np.linspace(0, 10 * um, 8)
        u1, u2 = Scalar_mask_XZ(x, z, wavelength), Scalar_mask_XZ(x, z, wavelength)
        u2.n[:] = 1.5
        original = u1.n.copy()
        from diffractio.utils_common import add

        add(u1, (u2,), kind=kind)
        assert np.array_equal(u1.n, original)
        return
    original = u1.u.copy()
    u1.add((u2,), kind=kind)
    assert np.array_equal(u1.u, original)
