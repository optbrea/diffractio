# !/usr/bin/env python3

"""Tests for the WPM kernel (Schmidt et al., Opt. Express 24, 30188, 2016).

The reference functions below are the original implementation of the kernel,
kept here so that any optimisation of the kernel must give the same field.
"""

import warnings

import numpy as np
import pytest
from numpy.lib.scimath import sqrt as csqrt
from scipy.fftpack import fft, fft2, fftshift, ifft, ifft2, ifftshift

from diffractio import um, utils_math
from diffractio.diffractio import Diffractio
from diffractio.scalar_fields_X import PWD_kernel as PWD_X
from diffractio.scalar_fields_X import WPM_schmidt_kernel as kernel_X
from diffractio.scalar_fields_XY import PWD_kernel as PWD_XY
from diffractio.scalar_fields_XY import WPM_schmidt_kernel as kernel_XY
from diffractio.utils_math import get_k, grid_XYZ

wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength


def reference_kernel(u, n, k0, k_perp2, dz):
    """Original WPM_schmidt_kernel: one plane wave propagation per refractive index.

    ifftshift before the inverse FFT (fftshift was wrong for an odd number of points, B44).
    """
    fft_n, ifft_n = (fft, ifft) if u.ndim == 1 else (fft2, ifft2)
    u_final = np.zeros_like(u, dtype=complex)
    for n_m in np.unique(n):
        Ek = fftshift(fft_n(u))
        H = np.exp(1j * dz * csqrt(n_m**2 * k0**2 - k_perp2))
        u_final = u_final + (n == n_m) * ifft_n(ifftshift(H * Ek))
    return u_final


def refractive_indexes(kind, shape, rng):
    if kind == "discrete":
        return rng.choice([1.0, 1.5, 2.25], size=shape)
    if kind == "continuous":
        return 1 + rng.uniform(0, 1, size=shape)
    if kind == "complex":
        return rng.choice([1.0, 1.5 + 0.01j, 2.0 + 0.2j], size=shape)
    if kind == "uniform":
        return np.full(shape, 1.33)


def max_rel_error(u, ref):
    return np.abs(u - ref).max() / np.abs(ref).max()


@pytest.mark.parametrize("kind", ["discrete", "continuous", "complex", "uniform"])
def test_kernel_X(kind):
    rng = np.random.default_rng(0)
    x = np.linspace(-50 * um, 50 * um, 512)
    u = np.exp(-(x**2) / 20**2) * np.exp(1j * rng.uniform(0, 1, x.size))
    n = refractive_indexes(kind, x.shape, rng)
    k_perp2 = get_k(x, flavour="+") ** 2
    dz = 0.5 * um
    assert max_rel_error(kernel_X(u, n, k0, k_perp2, dz), reference_kernel(u, n, k0, k_perp2, dz)) < 1e-12


@pytest.mark.parametrize("kind", ["discrete", "continuous", "complex", "uniform"])
def test_kernel_XY(kind):
    rng = np.random.default_rng(1)
    x = np.linspace(-30 * um, 30 * um, 64)
    y = np.linspace(-20 * um, 20 * um, 48)
    X, Y = np.meshgrid(x, y)
    u = np.exp(-(X**2 + Y**2) / 15**2) * np.exp(1j * rng.uniform(0, 1, X.shape))
    n = refractive_indexes(kind, X.shape, rng)
    KX, KY = np.meshgrid(get_k(x, flavour="+"), get_k(y, flavour="+"))
    k_perp2 = KX**2 + KY**2
    dz = 0.5 * um
    assert max_rel_error(kernel_XY(u, n, k0, k_perp2, dz), reference_kernel(u, n, k0, k_perp2, dz)) < 1e-12


def test_WPM_XZ_same_as_reference_loop():
    """Full XZ propagation through a discrete index (lens-like) with the original kernel."""
    x = np.linspace(-40 * um, 40 * um, 256)
    z = np.linspace(0, 60 * um, 121)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(A=1, x0=0, z0=0, w0=15 * um, theta=0)

    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.n[30:80, np.abs(x) < 20 * um] = 1.5
    u.n[50:60, np.abs(x) < 8 * um] = 2.0
    n = u.n.copy()
    u.WPM(absorbing_edges=False, verbose=False)

    k_perp2 = get_k(x, flavour="+") ** 2
    dz = z[1] - z[0]
    ref = np.zeros_like(u.u)
    ref[0] = u0.u
    for j in range(1, len(z)):
        ref[j] = reference_kernel(ref[j - 1], n[j - 1], k0, k_perp2, dz)
    assert max_rel_error(u.u, ref) < 1e-12


@pytest.mark.parametrize("num_threads", [None, 1, 4])
def test_kernel_XY_threads(num_threads):
    """Many refractive indexes and a large field: the threaded path gives the same field."""
    rng = np.random.default_rng(2)
    x = np.linspace(-30 * um, 30 * um, 160)
    X, Y = np.meshgrid(x, x)
    u = np.exp(-(X**2 + Y**2) / 15**2) * np.exp(1j * rng.uniform(0, 1, X.shape))
    n = 1 + rng.integers(0, 40, X.shape) / 40 + 0.01j * rng.integers(0, 2, X.shape)
    KX, KY = np.meshgrid(get_k(x, flavour="+"), get_k(x, flavour="+"))
    k_perp2 = KX**2 + KY**2
    dz = 0.5 * um
    assert (
        max_rel_error(
            kernel_XY(u, n, k0, k_perp2, dz, num_threads=num_threads), reference_kernel(u, n, k0, k_perp2, dz)
        )
        < 1e-12
    )


@pytest.mark.parametrize("num_x", [512, 511])
@pytest.mark.parametrize("kernel", [kernel_X, PWD_X])
def test_kernel_X_identity_dz0(num_x, kernel):
    """dz = 0 gives the same field, also with an odd number of points (B44)."""
    x = np.linspace(-50 * um, 50 * um, num_x)
    u = np.exp(-(x**2) / 20**2).astype(complex)
    k_perp2 = get_k(x, flavour="+") ** 2
    n = np.ones(num_x) if kernel is kernel_X else 1.0
    assert np.abs(kernel(u, n, k0, k_perp2, 0.0) - u).max() < 1e-12


@pytest.mark.parametrize("shape", [(48, 64), (47, 63)])
@pytest.mark.parametrize("kernel", [kernel_XY, PWD_XY])
def test_kernel_XY_identity_dz0(shape, kernel):
    """dz = 0 gives the same field, also with an odd number of points (B44)."""
    x = np.linspace(-30 * um, 30 * um, shape[1])
    y = np.linspace(-20 * um, 20 * um, shape[0])
    X, Y = np.meshgrid(x, y)
    u = np.exp(-(X**2 + Y**2) / 15**2).astype(complex)
    KX, KY = np.meshgrid(get_k(x, flavour="+"), get_k(y, flavour="+"))
    n = np.ones(shape) if kernel is kernel_XY else 1.0
    assert np.abs(kernel(u, n, k0, KX**2 + KY**2, 0.0) - u).max() < 1e-12


@pytest.mark.parametrize("num_x", [256, 255])
def test_WPM_XZ_plane_wave_odd(num_x):
    """Tilted plane wave in a homogeneous medium: exact phase exp(i k (x sin + z cos)) (B44)."""
    n_medium = 1.5
    x = np.linspace(-40 * um, 40 * um, num_x)
    z = np.linspace(0, 50 * um, 51)
    # periodic in the window, so that the FFT propagation is exact
    period = num_x * (x[1] - x[0])
    kx = 2 * np.pi * 3 / period
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.u = np.exp(1j * kx * x)

    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength, n_background=n_medium)
    u.incident_field(u0)
    u.WPM(absorbing_edges=False, verbose=False)

    kz = np.sqrt((n_medium * k0) ** 2 - kx**2)
    X, Z = np.meshgrid(x, z)
    exact = np.exp(1j * (kx * X + kz * Z))
    assert np.abs(u.u - exact).max() < 1e-9


@pytest.mark.parametrize("num_x", [8, 9, 256, 255])
def test_get_k(num_x):
    """'+' (default): centred axis, as fftshift(fftfreq). '-': order of the FFT, as fftfreq."""
    x = np.linspace(-10 * um, 15 * um, num_x)
    dx = x[1] - x[0]
    k_fft = 2 * np.pi * np.fft.fftfreq(num_x, dx)
    assert np.allclose(get_k(x), np.fft.fftshift(k_fft))
    assert np.allclose(get_k(x, flavour="+"), np.fft.fftshift(k_fft))
    assert np.allclose(get_k(x, flavour="-"), k_fft)
    assert get_k(x)[num_x // 2] == 0


def test_get_k_wrong_flavour():
    with pytest.raises(ValueError, match="flavour"):
        get_k(np.linspace(0, 1, 8), flavour="+-")


def test_num_refractive_indexes():
    n = np.array([[1.0, 1.0, 1.5, 2.0], [1.33, 1.33, 1.33, 1.33], [1.0, 1.0 + 0.1j, 1.0, 1.0]])
    assert np.array_equal(utils_math.num_refractive_indexes(n, axis=0), [3, 1, 2])
    assert np.array_equal(utils_math.num_refractive_indexes(n.T, axis=1), [3, 1, 2])
    n3 = np.ones((4, 5, 3))
    n3[:, :, 1] = np.arange(20).reshape(4, 5)
    assert np.array_equal(utils_math.num_refractive_indexes(n3, axis=-1), [1, 20, 1])


@pytest.mark.parametrize(
    "num_indexes, num_pixels, warns",
    [
        ([64] * 200, 512 * 512, True),  # ~3 min with many indexes
        ([3] * 2000, 1024 * 1024, False),  # long, but few indexes: discretizing does not help
        ([500] * 200, 4096, False),  # many indexes, but fast
    ],
)
def test_warn_WPM_cost(num_indexes, num_pixels, warns):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        seconds = utils_math.warn_WPM_cost(num_indexes, num_pixels)
    assert seconds == pytest.approx(sum(num_indexes) * num_pixels * utils_math.WPM_SECONDS_PER_INDEX_PIXEL)
    assert (len(record) == 1) == warns
    if warns:
        assert "discretize" in str(record[0].message)


def xz_mask(continuous):
    x = np.linspace(-40 * um, 40 * um, 128)
    z = np.linspace(0, 20 * um, 11)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    if continuous:
        u.n = 1 + 0.5 * np.random.default_rng(3).uniform(0, 1, u.n.shape)
    else:
        u.n[3:8, np.abs(x) < 20 * um] = 1.5
    return u


@pytest.mark.parametrize("continuous", [False, True])
def test_WPM_XZ_warns_with_many_indexes(continuous, monkeypatch):
    monkeypatch.setattr(utils_math, "WPM_WARNING_SECONDS", 0.0)
    u = xz_mask(continuous)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        u.WPM(absorbing_edges=False, verbose=False)
    discretize = [w for w in record if "discretize" in str(w.message)]
    assert bool(discretize) == continuous
    if continuous:  # the warning points to the user's code, not to diffractio
        assert discretize[0].filename == __file__


@pytest.mark.parametrize("continuous", [False, True])
def test_WPM_XYZ_warns_with_many_indexes(continuous, monkeypatch):
    monkeypatch.setattr(utils_math, "WPM_WARNING_SECONDS", 0.0)
    x = np.linspace(-20 * um, 20 * um, 32)
    z = np.linspace(0, 10 * um, 6)
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.plane_wave()
    u = Diffractio("scalar", "mask", x=x, y=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    if continuous:
        u.n = 1 + 0.5 * np.random.default_rng(4).uniform(0, 1, u.n.shape)
    else:
        u.n[2:4] = 1.5
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        u.WPM(absorbing_edges=False, verbose=False)
    discretize = [w for w in record if "discretize" in str(w.message)]
    assert bool(discretize) == continuous
    if continuous:  # the warning points to the user's code, not to diffractio
        assert discretize[0].filename == __file__


@pytest.mark.parametrize("continuous", [False, True])
def test_WPM_X_without_storing_warns_with_many_indexes(continuous, monkeypatch):
    """Scalar_field_X.WPM with a function for the refractive index."""
    monkeypatch.setattr(utils_math, "WPM_WARNING_SECONDS", 0.0)
    x = np.linspace(-40 * um, 40 * um, 128)
    zs = np.linspace(0, 20 * um, 11)

    def fn(x, z, wavelength):
        if continuous:
            return 1 + 0.5 * (x - x.min()) / (x.max() - x.min())
        return np.where(np.abs(x) < 20 * um, 1.5, 1.0)

    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        u0.WPM(fn, zs, absorbing_edges=False, verbose=False)
    discretize = [w for w in record if "discretize" in str(w.message)]
    assert bool(discretize) == continuous
    if continuous:  # the warning points to the user's code, not to diffractio
        assert discretize[0].filename == __file__


@pytest.mark.parametrize("continuous", [False, True])
def test_WPM_XY_without_storing_warns_with_many_indexes(continuous, monkeypatch):
    """Scalar_field_XY.WPM with a function for the refractive index."""
    monkeypatch.setattr(utils_math, "WPM_WARNING_SECONDS", 0.0)
    x = np.linspace(-20 * um, 20 * um, 32)
    zs = np.linspace(0, 10 * um, 6)

    def fn(x, y, z, wavelength):
        # shape (len(y), len(x), 1) of np.meshgrid(x, y, z), squeezed
        X, Y, _ = np.meshgrid(x, y, z)
        if continuous:
            n = 1 + 0.5 * (X - x.min()) / (x.max() - x.min())
        else:
            n = np.where(X**2 + Y**2 < (10 * um) ** 2, 1.5, 1.0)
        return np.squeeze(n)

    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.plane_wave()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        u0.WPM(fn, zs, num_sampling=(16, 16, 6), ROI=None, absorbing_edges=False, verbose=False)
    discretize = [w for w in record if "discretize" in str(w.message)]
    assert bool(discretize) == continuous
    if continuous:  # the warning points to the user's code, not to diffractio
        assert discretize[0].filename == __file__


def lens_fn(x, y, z, wavelength):
    """Refractive index of a cylinder along z (shape (len(z), len(y), len(x)), squeezed)."""
    X, Y, Z = grid_XYZ(x, y, np.atleast_1d(z))
    n = np.where((X**2 + Y**2 < (8 * um) ** 2) & (Z > 2 * um) & (Z < 12 * um), 1.5, 1.0)
    return np.squeeze(n)


def xy_source():
    x = np.linspace(-20 * um, 20 * um, 48)
    y = np.linspace(-15 * um, 15 * um, 40)
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=10 * um, z0=0)
    return u0


@pytest.mark.parametrize("absorbing_edges", [True, False])
def test_WPM_XY_without_storing_defaults(absorbing_edges):
    """Only fn and zs: no global view, no ROI (B45). absorbing_edges=True failed (np.ones_line)."""
    u0 = xy_source()
    zs = np.linspace(0, 16 * um, 17)
    u_iter, u_out_gv, u_out_roi, u_axis_x, u_axis_z, u_max, z_max = u0.WPM(lens_fn, zs, absorbing_edges=absorbing_edges)
    assert u_out_gv is None and u_out_roi is None
    assert np.isfinite(u_iter.u).all() and np.abs(u_iter.u).max() > 0


@pytest.mark.parametrize("absorbing_edges", [True, False])
def test_WPM_XY_without_storing_same_as_XYZ(absorbing_edges):
    """The last plane is the same as Scalar_field_XYZ.WPM with the same refractive index."""
    u0 = xy_source()
    zs = np.linspace(0, 16 * um, 17)
    u_iter, u_out_gv, *_ = u0.WPM(lens_fn, zs, num_sampling=(24, 20, 9), absorbing_edges=absorbing_edges)

    u3 = Diffractio("scalar", "mask", x=u0.x, y=u0.y, z=zs, wavelength=wavelength)
    u3.incident_field(u0)
    u3.n = lens_fn(u0.x, u0.y, zs, wavelength)
    u3.WPM(absorbing_edges=absorbing_edges, verbose=False)

    assert max_rel_error(u_iter.u, u3.u[-1]) < 1e-12
    assert u_out_gv.u.shape == (9, 20, 24)
