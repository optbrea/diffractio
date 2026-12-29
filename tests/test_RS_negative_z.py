"""B239: RS and CZT with z < 0 (inverse propagation) gave the field with the opposite sign.

The inverse kernel had the change of sign twice: in the factor of the kernel and in z, already negative. The
intensity was right, but the field after +z and -z was -u. The same in VRS, VCZT and CZT_points."""

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.backend import get_backend, gpu_available, precision
from diffractio.scalar_fields_X import kernelRS as kernelRS_X
from diffractio.scalar_fields_X import kernelRSinverse as kernelRSinverse_X
from diffractio.scalar_fields_XY import _kernel_RS
from diffractio.scalar_fields_XY import kernelRS as kernelRS_XY
from diffractio.scalar_fields_XY import kernelRSinverse as kernelRSinverse_XY
from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.vector_fields_X import Vector_field_X
from diffractio.vector_fields_XY import Vector_field_XY

needs_gpu = pytest.mark.skipif(not gpu_available(), reason="CuPy or a GPU are not available")

wavelength = 0.5 * um


def gauss_X():
    """Gaussian beam with w0 = 10 um: at 0.5 mm it is still inside the window."""
    u = Scalar_source_X(np.linspace(-100 * um, 100 * um, 1024), wavelength)
    u.gauss_beam(A=1, x0=0, w0=10 * um, z0=0)
    return u


def gauss_XY():
    x = np.linspace(-60 * um, 60 * um, 256)
    u = Scalar_source_XY(x, x, wavelength)
    u.gauss_beam(A=1, r0=(0, 0), w0=(10 * um, 10 * um), z0=(0, 0))
    return u


def factor(u, u_ref):
    """Complex factor between two fields: 1 if they are equal, -1 if the sign is the opposite."""
    return np.vdot(u_ref, u) / np.vdot(u_ref, u_ref)


@pytest.mark.parametrize("method", ["RS", "CZT"])
def test_go_and_return_X(method):
    u0 = gauss_X()
    z = 0.5 * mm
    if method == "RS":
        u = u0.RS(z=z, new_field=True).RS(z=-z, new_field=True)
    else:
        u = u0.CZT(z=z, xout=u0.x).CZT(z=-z, xout=u0.x)
    assert abs(factor(u.u, u0.u) - 1) < 0.02


@pytest.mark.parametrize("method", ["RS", "CZT"])
def test_go_and_return_XY(method):
    u0 = gauss_XY()
    z = 0.4 * mm
    if method == "RS":
        u = u0.RS(z=z, new_field=True).RS(z=-z, new_field=True)
    else:
        u = u0.CZT(z=z, xout=u0.x, yout=u0.y).CZT(z=-z, xout=u0.x, yout=u0.y)
    assert abs(factor(u.u, u0.u) - 1) < 0.02


def test_points_with_negative_z():
    """CZT_points at -z is the conjugate of the field at z, because the initial field is real."""
    x_points = np.linspace(-20 * um, 20 * um, 11)
    z_points = np.full_like(x_points, 0.5 * mm)
    u0 = gauss_X()
    u_plus = u0.CZT_points(z_points, x_points)
    u_minus = u0.CZT_points(-z_points, x_points)
    assert np.allclose(u_minus, u_plus.conj(), rtol=1e-6)


@pytest.mark.parametrize("method", ["VCZT_X", "VRS", "VCZT_XY"])
def test_vector_fields(method):
    """With a real E0 = (Ex0, 0), the field at -z is Ex(-z) = conj(Ex(z)), Ez(-z) = -conj(Ez(z))
    (Ez = -kx / kz Ex, and the conjugate changes the sign of kx)."""
    if method == "VCZT_X":
        u0 = gauss_X()
        E0 = Vector_field_X(u0.x, wavelength)
    else:
        u0 = gauss_XY()
        E0 = Vector_field_XY(u0.x, u0.y, wavelength)
    E0.Ex = u0.u.real.astype(complex)

    def propagate(z):
        if method == "VRS":
            return E0.VRS(z=z, new_field=True)
        if method == "VCZT_X":
            return E0.VCZT(z=z, xout=u0.x)
        return E0.VCZT(z=z, xout=u0.x, yout=u0.y)

    E_plus, E_minus = propagate(0.4 * mm), propagate(-0.4 * mm)
    assert np.abs(E_plus.Ez).max() > 1e-3
    assert np.allclose(E_minus.Ex, E_plus.Ex.conj(), atol=1e-6)
    assert np.allclose(E_minus.Ez, -E_plus.Ez.conj(), atol=1e-6)


@pytest.mark.parametrize("sign_z", [1, -1])
def test_inverse_kernel(sign_z):
    """The inverse kernel is the conjugate of the direct one, at |z|, with the opposite sign in the transverse
    derivatives. The sign of z is not important."""
    x = np.linspace(-20 * um, 20 * um, 41)
    z = 50 * um
    for kind, sign in (("z", 1), ("x", -1), ("0", 1)):
        for fast in (False, True):
            K = kernelRS_X(x, wavelength, z, kind=kind, fast=fast)
            K_inverse = kernelRSinverse_X(x, wavelength, sign_z * z, kind=kind, fast=fast)
            assert np.allclose(K_inverse, sign * K.conj())
    X, Y = np.meshgrid(x, x)
    for kind, sign in (("z", 1), ("x", -1), ("y", -1), ("0", 1)):
        K = kernelRS_XY(X, Y, wavelength, z, kind=kind)
        assert np.allclose(kernelRSinverse_XY(X, Y, wavelength, sign_z * z, kind=kind), sign * K.conj())


@needs_gpu
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("kind", ["z", "x", "y", "0"])
def test_kernel_XY_in_gpu(kind, sign):
    """The kernel has other code in the GPU, and another one in single precision: the same result."""
    bk = get_backend("gpu")
    x = np.linspace(-20 * um, 20 * um, 41)
    X, Y = np.meshgrid(x, x)
    z = np.array(sign * 50 * um)
    K_cpu = _kernel_RS(X, Y, wavelength, z, 1.0, kind, np, sign)
    K_gpu = bk.to_numpy(_kernel_RS(bk.asarray(X), bk.asarray(Y), wavelength, bk.asarray(z), 1.0, kind, bk.xp, sign))
    assert np.allclose(K_gpu, K_cpu, rtol=1e-10)
    with precision("single"):
        K_single = bk.to_numpy(_kernel_RS(bk.real(X), bk.real(Y), wavelength, bk.asarray(z), 1.0, kind, bk.xp, sign))
    assert K_single.dtype == np.complex64
    assert np.abs(K_single - K_cpu).max() < 1e-3 * np.abs(K_cpu).max()
