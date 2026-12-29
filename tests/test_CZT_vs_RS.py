"""CZT gives the same complex field as RS (verified), far enough for its approximation (B10, B100).

B10: the centre of CZT was shifted one pixel (Bluestein took the output one position later).
B100: CZT had an extra global phase, exp(i (kz - 3 pi / 4)) in X and exp(ikz) in XY, because the phase kz
was in the two RS factors (input and output) of the kernel.
B238: CZT in X used the phase k x x' / z, instead of k x x' / R(x): the light of the angle theta was at
tan(theta') = sin(theta), at any distance.
B241: the same in XY, with (x x' + y y') / z instead of (x x' + y y') / R(x, y). Also in VCZT.
B242: near the mask, the sum of RS without approximations (tests/test_CZT_near.py). The method depends on the
output window, so a line and a plane can be different, less than the error of the approximation.
"""

import numpy as np
import pytest

from diffractio import degrees, mm, um
from diffractio.backend import gpu_available
from diffractio.scalar_fields_X import kernelRS, kernelRSinverse
from diffractio.scalar_fields_XY import kernelRS as kernelRS_XY
from diffractio.scalar_fields_XY import kernelRSinverse as kernelRSinverse_XY
from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.vector_fields_XY import Vector_field_XY

wavelength = 0.6328 * um


def relative_difference(u, u_reference):
    return np.linalg.norm(u - u_reference) / np.linalg.norm(u_reference)


def slit_X(x):
    t = Scalar_mask_X(x, wavelength)
    t.slit(x0=0, size=100 * um)
    return t


def square_XY(x):
    t = Scalar_mask_XY(x, x, wavelength)
    t.square(r0=(0, 0), size=100 * um)
    return t


@pytest.mark.parametrize("z", [10 * mm, -10 * mm, 30 * mm])
def test_CZT_X_same_as_RS(z):
    x = np.linspace(-500 * um, 500 * um, 4097)
    t = slit_X(x)
    u_rs = t.RS(z=z, new_field=True, verbose=False).u
    u_czt = t.CZT(z, x).u
    assert relative_difference(u_czt, u_rs) < 5e-3


def test_CZT_X_other_output_windows():
    """Output windows smaller than the input, not centred, and an input grid that is not centred."""
    z = 10 * mm
    x = np.linspace(-400 * um, 600 * um, 4097)
    t = slit_X(x)
    u_rs = t.RS(z=z, new_field=True, verbose=False).u
    for window in [slice(1000, 3001, 4), slice(2000, 2601, 1), slice(1500, 1501, 1)]:
        u_czt = t.CZT(z, x[window])
        u_czt = u_czt.u if hasattr(u_czt, "u") else u_czt
        assert relative_difference(u_czt, u_rs[window]) < 5e-3, window


def test_CZT_X_points_same_as_CZT():
    x = np.linspace(-500 * um, 500 * um, 2049)
    t = slit_X(x)
    z = np.array([5 * mm, 10 * mm, -10 * mm, 20 * mm])
    x_points = np.array([0, 30 * um, -50 * um, 120 * um])
    u_points = t.CZT_points(z, x_points)
    for i in range(len(z)):
        u_one = t.CZT(float(z[i]), float(x_points[i]))
        np.testing.assert_allclose(u_points[i], np.squeeze(u_one), rtol=1e-10)


# large angles (B238) ---------------------------------------------------------------------------------


def two_slits_X():
    """Two slits of 1 um separated 4 um, not centred: light until 90 degrees."""
    x = np.linspace(-5 * um, 5 * um, 501)
    t = Scalar_mask_X(x, wavelength)
    t.u = np.where((np.abs(x - 1 * um) < 0.5 * um) | (np.abs(x + 3 * um) < 0.5 * um), 1.0, 0.0).astype(complex)
    return t


def RS_direct_X(t, z, xout):
    """Sum of RS with the exact kernel (Hankel function), without approximations in the distance."""
    kernel = kernelRS if z > 0 else kernelRSinverse
    G = kernel(xout[:, None] - t.x[None, :], wavelength, z, n=1, kind="z", fast=False)
    return (G * t.u).sum(axis=1) * (t.x[1] - t.x[0])


@pytest.mark.parametrize("z", [1 * mm, -1 * mm, 100 * mm])
def test_CZT_X_large_angles(z):
    """Until 60 degrees. Before, the error did not decrease with z."""
    t = two_slits_X()
    xout = np.linspace(-1, 1, 2001) * np.abs(z) * np.tan(60 * degrees)
    assert relative_difference(t.CZT(z, xout).u, RS_direct_X(t, z, xout)) < 1e-2


def test_CZT_X_large_angles_several_z_and_points():
    """Several planes, a window that is not centred and separate points give the same as one plane."""
    t = two_slits_X()
    z = np.array([1 * mm, 2 * mm, -5 * mm])
    xout = np.linspace(-0.2 * mm, 3 * mm, 801)
    u_xz = t.CZT(z, xout).u
    for i, z_now in enumerate(z):
        plane = t.CZT(float(z_now), xout).u
        assert relative_difference(plane, RS_direct_X(t, z_now, xout)) < 1e-2
        np.testing.assert_allclose(u_xz[i], plane, atol=1e-7 * np.abs(plane).max())
        points = t.CZT_points(np.full(5, z_now), xout[::200])
        np.testing.assert_allclose(points, plane[::200], atol=1e-2 * np.abs(plane).max())


@pytest.mark.parametrize("z", [5 * mm, 20 * mm, -5 * mm])
def test_CZT_XY_same_as_RS(z):
    x = np.linspace(-250 * um, 250 * um, 513)
    t = square_XY(x)
    u_rs = t.RS(z=z, new_field=True, verbose=False).u
    u_czt = t.CZT(z, x, x).u
    assert relative_difference(u_czt, u_rs) < 1e-2


# large angles in XY (B241)


def two_squares_XY():
    """Two squares of 1 um, not centred, with different windows in x and y: light until 90 degrees."""
    x = np.linspace(-5 * um, 5 * um, 201)
    y = np.linspace(-3 * um, 4 * um, 141)
    t = Scalar_mask_XY(x, y, wavelength)
    X, Y = np.meshgrid(x, y)
    square = lambda x0, y0: (np.abs(X - x0) < 0.5 * um) & (np.abs(Y - y0) < 0.5 * um)
    t.u = np.where(square(1 * um, 0) | square(-3 * um, 2 * um), 1.0, 0.0).astype(complex)
    return t


def RS_direct_XY(t, z, x_points, y_points, kind="z", u=None):
    """Sum of RS with the exact kernel at the points, without approximations in the distance."""
    kernel = kernelRS_XY if z > 0 else kernelRSinverse_XY
    u = t.u if u is None else u
    area = (t.x[1] - t.x[0]) * (t.y[1] - t.y[0])
    G = lambda x, y: kernel(x - t.x[None, :], y - t.y[:, None], wavelength, z, n=1, kind=kind)
    return np.array([(G(x, y) * u).sum() * area for x, y in zip(x_points, y_points)])


devices = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not gpu_available(), reason="no GPU"))]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("z", [1 * mm, -1 * mm, 100 * mm])
def test_CZT_XY_large_angles(z, device):
    """Until 60 degrees in x and in y (68 degrees in the corners). Before, the error did not decrease with z."""
    t = two_squares_XY()
    window = np.abs(z) * np.tan(60 * degrees)
    xout, yout = np.linspace(-window, window, 301), np.linspace(-0.2 * window, window, 241)
    u = t.CZT(z, xout, yout, device=device).u
    j, i = [index.ravel() for index in np.meshgrid(np.arange(0, 241, 20), np.arange(0, 301, 20))]
    assert relative_difference(u[j, i], RS_direct_XY(t, z, xout[i], yout[j])) < 1e-2


def test_CZT_XY_large_angles_lines_points_and_several_z():
    """Lines, points and several planes give the same as one plane."""
    t = two_squares_XY()
    zs = np.array([1 * mm, 2 * mm, -5 * mm])
    xout, yout = np.linspace(-0.2 * mm, 3 * mm, 81), np.linspace(-1 * mm, 1 * mm, 61)
    u_xyz = t.CZT(zs, xout, yout).u
    u_line = t.CZT(zs, xout, yout[10]).u
    for n, z in enumerate(zs):
        plane = t.CZT(float(z), xout, yout).u
        atol = 1e-2 * np.abs(plane).max()
        np.testing.assert_allclose(u_xyz[n], plane, atol=atol)
        np.testing.assert_allclose(u_line[n], plane[10], atol=atol)
        np.testing.assert_allclose(t.CZT(float(z), xout[70], yout[10]), plane[10, 70], atol=atol)


def test_VCZT_XY_large_angles():
    """The three components, with Ez from the exact kernels of the derivatives in x and y."""
    t = two_squares_XY()
    z = 2 * mm
    E0 = Vector_field_XY(t.x, t.y, wavelength)
    E0.Ex, E0.Ey = t.u, 0.5j * t.u
    xout = np.linspace(-1, 1, 101) * z * np.tan(60 * degrees)
    E = E0.VCZT(z, xout, xout)
    j, i = [index.ravel() for index in np.meshgrid(np.arange(0, 101, 10), np.arange(0, 101, 10))]
    points = xout[i], xout[j]
    Ez = -RS_direct_XY(t, z, *points, kind="x", u=E0.Ex) - RS_direct_XY(t, z, *points, kind="y", u=E0.Ey)
    assert relative_difference(E.Ex[j, i], RS_direct_XY(t, z, *points)) < 1e-2
    assert relative_difference(E.Ez[j, i], Ez) < 1e-2


def test_CZT_XY_lines_and_point_same_as_plane():
    x = np.linspace(-250 * um, 250 * um, 257)
    t = square_XY(x)
    z = 10 * mm
    plane = t.CZT(z, x, x).u
    i0 = 128  # x[i0] = 0
    np.testing.assert_allclose(t.CZT(z, x, 0.0).u, plane[i0, :], atol=2e-3 * np.abs(plane).max())
    np.testing.assert_allclose(t.CZT(z, 0.0, x).u, plane[:, i0], atol=2e-3 * np.abs(plane).max())
    np.testing.assert_allclose(t.CZT(z, 0.0, 0.0), plane[i0, i0], rtol=2e-3)


def test_CZT_XY_several_z_same_as_one_z():
    x = np.linspace(-250 * um, 250 * um, 129)
    t = square_XY(x)
    z = np.array([-5 * mm, 5 * mm, 10 * mm])
    u_xyz = t.CZT(z, x, x).u
    u_xz = t.CZT(z, x, 0.0).u
    for i, z_now in enumerate(z):
        plane = t.CZT(float(z_now), x, x).u
        np.testing.assert_allclose(u_xyz[i], plane, atol=2e-3 * np.abs(plane).max())
        np.testing.assert_allclose(u_xz[i, :], plane[64, :], atol=2e-3 * np.abs(plane).max())


# warning when the distance is too short for the approximation of CZT --------------------------------


def lens_XY(x, focal):
    t = Scalar_mask_XY(x, x, wavelength)
    t.lens(r0=(0, 0), radius=x.max(), focal=focal)
    return t


@pytest.mark.filterwarnings("error")
def test_CZT_X_near_does_not_warn():
    """At 2 mm, a slit of 500 um seen in +-500 um. The error was 39 % until B242."""
    x = np.linspace(-500 * um, 500 * um, 4097)
    t = Scalar_mask_X(x, wavelength)
    t.slit(x0=0, size=500 * um)
    u_czt = t.CZT(2 * mm, x, check=True).u
    assert relative_difference(u_czt, RS_direct_X(t, 2 * mm, x)) < 1e-3


def test_CZT_XY_warns_if_too_close():
    """A lens of 250 um propagated only 25 um, to a window too large for the sum of RS."""
    x = np.linspace(-125 * um, 125 * um, 512)
    t = lens_XY(x, 1 * mm)
    with pytest.warns(UserWarning, match="CZT"):
        t.CZT(25 * um, 8 * x + 60 * um, 8 * x + 60 * um, check=True)


@pytest.mark.filterwarnings("error")
def test_CZT_does_not_warn_if_far():
    x = np.linspace(-500 * um, 500 * um, 4097)
    slit_X(x).CZT(10 * mm, x, check=True)
    slit_X(x).CZT(np.array([10, 30]) * mm, x[::8], check=True)
    x = np.linspace(-125 * um, 125 * um, 512)
    t = lens_XY(x, 1 * mm)
    t.CZT(1 * mm, np.linspace(-15 * um, 15 * um, 128), np.linspace(-15 * um, 15 * um, 128), check=True)
    x = np.linspace(-250 * um, 250 * um, 257)
    square_XY(x).CZT(5 * mm, x, x, check=True)


@pytest.mark.filterwarnings("error")
def test_CZT_does_not_check_by_default():
    """The check costs about as much as CZT: only with check=True."""
    x = np.linspace(-125 * um, 125 * um, 512)
    lens_XY(x, 1 * mm).CZT(25 * um, 8 * x, 8 * x)


def test_VCZT_warns_if_too_close():
    from diffractio.vector_fields_XY import Vector_field_XY

    x = np.linspace(-125 * um, 125 * um, 512)
    E = Vector_field_XY(x, x, wavelength)
    E.Ex = lens_XY(x, 1 * mm).u
    with pytest.warns(UserWarning, match="CZT"):
        E.VCZT(25 * um, 8 * x + 60 * um, 8 * x + 60 * um, check=True)
