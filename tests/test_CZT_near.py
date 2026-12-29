"""CZT and VCZT near the mask, as in the focus of lenses with a high aperture (B242).

The distance R(x - x') was always approximated, which is only right far from the mask: at 8 - 20 um of a lens of
12.5 um the error was between 15 % and more than 100 %. Now, near the mask, the sum of RS is computed without
approximations. The reference is the direct sum of RS at some output points.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.backend import gpu_available
from diffractio.scalar_fields_X import kernelRS, kernelRSinverse
from diffractio.scalar_fields_XY import kernelRS as kernelRS_XY
from diffractio.scalar_fields_XY import kernelRSinverse as kernelRSinverse_XY
from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.vector_fields_X import Vector_field_X
from diffractio.vector_fields_XY import Vector_field_XY

wavelength = 0.6328 * um
k = 2 * np.pi / wavelength
radius = 12.5 * um

devices = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not gpu_available(), reason="no GPU"))]


def relative_difference(u, u_reference):
    return np.linalg.norm(u - u_reference) / np.linalg.norm(u_reference)


def lens_XY(focal, x0=0.0, num=126):
    """Lens without spherical aberration, with the focus at (x0, 0). Different samplings in x and y."""
    t = Scalar_mask_XY(np.linspace(-radius, radius, num), np.linspace(-radius, radius, num + 14), wavelength)
    X, Y = np.meshgrid(t.x, t.y)
    phase = -k * np.sign(focal) * np.sqrt((X - x0) ** 2 + Y**2 + focal**2)
    t.u = np.where(X**2 + Y**2 < radius**2, np.exp(1j * phase), 0)
    return t


def lens_X(focal, x0=0.0, num=251):
    t = Scalar_mask_X(np.linspace(-radius, radius, num), wavelength)
    t.u = np.exp(-1j * k * np.sign(focal) * np.sqrt((t.x - x0) ** 2 + focal**2))
    return t


def RS_direct_XY(t, z, x_points, y_points, kind="z", u=None, n=1):
    kernel = kernelRS_XY if z > 0 else kernelRSinverse_XY
    u = t.u if u is None else u
    area = (t.x[1] - t.x[0]) * (t.y[1] - t.y[0])
    G = lambda x, y: kernel(x - t.x[None, :], y - t.y[:, None], wavelength, z, n=n, kind=kind)
    return np.array([(G(x, y) * u).sum() * area for x, y in zip(x_points, y_points)])


def RS_direct_X(t, z, xout, kind="z", u=None):
    kernel = kernelRS if z > 0 else kernelRSinverse
    G = kernel(xout[:, None] - t.x[None, :], wavelength, z, n=1, kind=kind, fast=False)
    return (G * (t.u if u is None else u)).sum(axis=1) * (t.x[1] - t.x[0])


def grid(num_x, num_y, step):
    """Indexes (j, i) of some points of the output plane."""
    return [index.ravel() for index in np.meshgrid(np.arange(0, num_y, step), np.arange(0, num_x, step))]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("focal, dz, x0", [(8, 0, 0), (16, 0, 0), (-16, 0, 0), (16, -3, 0), (20, 0, 4)])
def test_CZT_XY_focus(focal, dz, x0, device):
    """In the focus, before it, with the focus out of the axis, and with z < 0."""
    t = lens_XY(focal * um, x0 * um)
    z = (focal + dz) * um
    xout, yout = np.linspace(x0 - 2, x0 + 2, 81) * um, np.linspace(-1.5, 2, 61) * um
    u = t.CZT(z, xout, yout, device=device).u
    j, i = grid(81, 61, 10)
    assert relative_difference(u[j, i], RS_direct_XY(t, z, xout[i], yout[j])) < 1e-3


def test_CZT_XY_near_coarse_sampling():
    """Input sampled with 0.4 um, more than half a wavelength: the same as the sum of RS."""
    t = lens_XY(16 * um, num=63)
    xout = np.linspace(-6, 6, 101) * um
    u = t.CZT(16 * um, xout, xout).u
    j, i = grid(101, 101, 10)
    assert relative_difference(u[j, i], RS_direct_XY(t, 16 * um, xout[i], xout[j])) < 1e-3


def test_CZT_XY_near_lines_points_and_several_z():
    t = lens_XY(16 * um)
    zs = np.array([12, 16, 20]) * um
    xout, yout = np.linspace(-2, 2, 41) * um, np.linspace(-1, 1, 21) * um
    u_xyz = t.CZT(zs, xout, yout).u
    u_xz = t.CZT(zs, xout, yout[4]).u
    for n, z in enumerate(zs):
        plane = t.CZT(float(z), xout, yout).u
        atol = 1e-3 * np.abs(plane).max()
        np.testing.assert_allclose(u_xyz[n], plane, atol=atol)
        np.testing.assert_allclose(u_xz[n], plane[4], atol=atol)
        np.testing.assert_allclose(t.CZT(float(z), xout[30], yout[4]), plane[4, 30], atol=atol)


def test_CZT_XY_near_in_a_medium():
    t = lens_XY(16 * um)
    t.n_background = 1.5
    xout = np.linspace(-2, 2, 41) * um
    j, i = grid(41, 41, 8)
    reference = RS_direct_XY(t, 12 * um, xout[i], xout[j], n=1.5)
    assert relative_difference(t.CZT(12 * um, xout, xout).u[j, i], reference) < 1e-3


@pytest.mark.parametrize("device", devices)
def test_VCZT_XY_focus(device):
    """The three components, with Ez from the exact kernels of the derivatives in x and y."""
    t = lens_XY(16 * um)
    E0 = Vector_field_XY(t.x, t.y, wavelength)
    E0.Ex, E0.Ey = t.u, 0.5j * t.u
    xout = np.linspace(-2, 2, 61) * um
    E = E0.VCZT(16 * um, xout, xout, device=device)
    j, i = grid(61, 61, 6)
    points = xout[i], xout[j]
    Ez = -RS_direct_XY(t, 16 * um, *points, kind="x", u=E0.Ex) - RS_direct_XY(t, 16 * um, *points, kind="y", u=E0.Ey)
    assert relative_difference(E.Ex[j, i], RS_direct_XY(t, 16 * um, *points)) < 1e-3
    assert relative_difference(E.Ez[j, i], Ez) < 2e-3


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("focal, dz, x0", [(8, 0, 0), (16, 0, 0), (-16, 0, 0), (16, -3, 0), (20, 0, 4)])
def test_CZT_X_focus(focal, dz, x0, device):
    """CZT and CZT_points."""
    t = lens_X(focal * um, x0 * um)
    z = (focal + dz) * um
    xout = np.linspace(x0 - 3, x0 + 2, 201) * um
    reference = RS_direct_X(t, z, xout)
    assert relative_difference(t.CZT(z, xout, device=device).u, reference) < 1e-3
    assert relative_difference(t.CZT_points(np.full(201, z), xout, device=device), reference) < 5e-3


def test_VCZT_X_focus():
    t = lens_X(16 * um)
    E0 = Vector_field_X(t.x, wavelength)
    E0.Ex = t.u
    xout = np.linspace(-2, 2, 101) * um
    E = E0.VCZT(16 * um, xout)
    assert relative_difference(E.Ex, RS_direct_X(t, 16 * um, xout)) < 1e-3
    assert relative_difference(E.Ez, -RS_direct_X(t, 16 * um, xout, kind="x")) < 2e-3


def test_continuous_between_the_two_methods():
    """The change from the near to the far method is not seen: both are close to RS."""
    t = lens_X(50 * um)
    xout = np.linspace(-10, 10, 101) * um
    for z in np.geomspace(20, 5000, 25) * um:
        assert relative_difference(t.CZT(z, xout).u, RS_direct_X(t, z, xout)) < 3e-2, z
