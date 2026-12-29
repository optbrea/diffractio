"""VCZT gives the same vector field as VRS (verified), far enough for the approximation of CZT.

Before, Ez was the CZT of Ex0 x' z / r**2 (+ Ey0 y' z / r**2 in XY), with the positions x', y' of the
input plane only, instead of the convolution with dG/dx and dG/dy (the same error as B99 in VRS).
"""

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.scalar_fields_X import Scalar_field_X
from diffractio.vector_fields_X import Vector_field_X
from diffractio.vector_fields_XY import Vector_field_XY

wavelength = 0.6328 * um


def relative_difference(u, u_reference):
    return np.linalg.norm(u - u_reference) / np.linalg.norm(u_reference)


def slit_vector_X(x):
    """Slit of 20 um (strong diffraction, Ez large) with linear polarization at 45 degrees."""
    E = Vector_field_X(x, wavelength)
    t = np.where(np.abs(x) < 10 * um, 1.0, 0.0).astype(complex)
    E.Ex = t / np.sqrt(2)
    E.Ey = t / np.sqrt(2)
    return E


def square_vector_XY(x):
    """Square of 20 um with polarization (1, 0.5i)."""
    E = Vector_field_XY(x, x, wavelength)
    t = np.where((np.abs(E.X) < 10 * um) & (np.abs(E.Y) < 10 * um), 1.0, 0.0).astype(complex)
    E.Ex = t
    E.Ey = 0.5j * t
    return E


@pytest.mark.parametrize("z", [20 * mm, -20 * mm])
def test_VCZT_X_same_as_RS(z):
    x = np.linspace(-500 * um, 500 * um, 4097)
    E = slit_vector_X(x)
    ex = Scalar_field_X(x, wavelength)
    ex.u = E.Ex
    Ex_rs = ex.RS(z=z, kind="z", new_field=True, verbose=False).u
    Ez_rs = -ex.RS(z=z, kind="x", new_field=True, verbose=False).u

    E_czt = E.VCZT(z, x)
    assert relative_difference(E_czt.Ex, Ex_rs) < 5e-3
    assert relative_difference(E_czt.Ey, Ex_rs) < 5e-3  # Ey0 = Ex0
    assert relative_difference(E_czt.Ez, Ez_rs) < 5e-3


def test_VCZT_X_transverse():
    """div E = dEx/dx + dEz/dz = 0 in free space (centred differences, in the centre of the window)."""
    x = np.linspace(-500 * um, 500 * um, 4097)
    E = slit_vector_X(x)
    z, dz = 20 * mm, 1e-3 * um  # k dz << 1
    E0, E1, E2 = E.VCZT(z, x), E.VCZT(z - dz, x), E.VCZT(z + dz, x)
    dEx_dx = np.gradient(E0.Ex, x)
    dEz_dz = (E2.Ez - E1.Ez) / (2 * dz)
    centre = np.abs(x) < 250 * um
    div_E = (dEx_dx + dEz_dz)[centre]
    assert np.linalg.norm(div_E) / np.linalg.norm(dEx_dx[centre]) < 1e-3


@pytest.mark.parametrize("z", [3 * mm, -3 * mm])
def test_VCZT_XY_same_as_VRS(z):
    x = np.linspace(-150 * um, 150 * um, 513)
    E = square_vector_XY(x)
    E_vrs = E.VRS(z=z, new_field=True, verbose=False)
    E_czt = E.VCZT(z, x, x)
    for component in ("Ex", "Ey", "Ez"):
        error = relative_difference(getattr(E_czt, component), getattr(E_vrs, component))
        assert error < 1e-2, (component, error)


def test_VCZT_XY_lines_and_several_z_same_as_plane():
    x = np.linspace(-150 * um, 150 * um, 129)
    E = square_vector_XY(x)
    z = np.array([-3 * mm, 3 * mm, 5 * mm])
    E_xyz = E.VCZT(z, x, x)
    E_xz = E.VCZT(z, x, 0.0)
    for i, z_now in enumerate(z):
        plane = E.VCZT(float(z_now), x, x)
        line = E.VCZT(float(z_now), x, 0.0)
        for component in ("Ex", "Ey", "Ez"):
            u_plane = getattr(plane, component)
            np.testing.assert_allclose(getattr(E_xyz, component)[i], u_plane, atol=1e-6 * np.abs(plane.Ex).max())
            np.testing.assert_allclose(getattr(E_xz, component)[i, :], u_plane[64, :], atol=1e-6 * np.abs(plane.Ex).max())
            np.testing.assert_allclose(getattr(line, component), u_plane[64, :], atol=1e-6 * np.abs(plane.Ex).max())
