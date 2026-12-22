"""Computing device of the algorithms (diffractio.backend): CPU and GPU give the same fields.

The GPU tests are skipped when CuPy or a GPU are not available.
"""

import subprocess
import sys

import numpy as np
import pytest

from diffractio import um
from diffractio.backend import get_backend, get_default_device, gpu_available, set_default_device
from diffractio.diffractio import Diffractio

needs_gpu = pytest.mark.skipif(not gpu_available(), reason="CuPy or a GPU are not available")

wavelength = 0.6328 * um
x = np.linspace(-50 * um, 50 * um, 256)


def relative_error(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def field_X():
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=5 * um, w0=10 * um, z0=0, theta=0.01)
    return u


def field_XY():
    u = Diffractio("scalar", "source", x=x, y=x[:200], wavelength=wavelength)
    u.gauss_beam(r0=(5 * um, 0), w0=(10 * um, 15 * um), z0=0, theta=0.01, phi=0.5)
    return u


def field_vector_XY():
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.gauss_beam(r0=(5 * um, 0), w0=(20 * um, 25 * um), z0=0, theta=0.01, phi=0.5)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.radial_wave(u=u)
    return E


def test_import_does_not_load_cupy():
    """`import diffractio` must not import CuPy: it is slow and optional."""
    code = "import sys, diffractio.diffractio; print('cupy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("device", ["cuda", "gpu:a", "cpu:0", 1])
def test_wrong_device(device):
    with pytest.raises(ValueError):
        get_backend(device)


def test_default_device():
    assert get_default_device() == "cpu"
    assert get_backend(None).name == "cpu"
    set_default_device("cpu")
    with pytest.raises(ValueError):
        set_default_device("cuda")


def test_cpu_returns_numpy():
    u = field_XY()
    v = u.fft(new_field=True, device="cpu")
    assert type(v.u) is np.ndarray


@needs_gpu
@pytest.mark.parametrize("method", ["fft", "ifft"])
@pytest.mark.parametrize("options", [{}, {"shift": False}, {"remove0": True}, {"focal": 100 * um}])
def test_fft_X(method, options):
    u = field_X()
    cpu = getattr(u, method)(new_field=True, device="cpu", **options)
    gpu = getattr(u, method)(new_field=True, device="gpu", **options)
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-13
    np.testing.assert_array_equal(gpu.x, cpu.x)
    matrix = getattr(u, method)(matrix=True, device="gpu", **options)
    assert type(matrix) is np.ndarray and relative_error(matrix, cpu.u) < 1e-13


@needs_gpu
@pytest.mark.parametrize("method", ["fft", "ifft"])
@pytest.mark.parametrize("options", [{}, {"shift": False}, {"remove0": False}, {"focal": 100 * um}, {"focal": None}])
def test_fft_XY(method, options):
    """Not square on purpose (256 x 200): it checks the order of the axes."""
    u = field_XY()
    cpu = getattr(u, method)(new_field=True, device="cpu", **options)
    gpu = getattr(u, method)(new_field=True, device="gpu", **options)
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-13
    np.testing.assert_array_equal(gpu.x, cpu.x)
    np.testing.assert_array_equal(gpu.y, cpu.y)


@needs_gpu
def test_fft_XY_in_place():
    """new_field=False changes the field itself, also on the GPU."""
    u_cpu, u_gpu = field_XY(), field_XY()
    u_cpu.fft(focal=100 * um, device="cpu")
    u_gpu.fft(focal=100 * um, device="gpu")
    assert type(u_gpu.u) is np.ndarray
    assert relative_error(u_gpu.u, u_cpu.u) < 1e-13
    np.testing.assert_array_equal(u_gpu.X, u_cpu.X)


@needs_gpu
def test_VFFT_IVFFT():
    E = field_vector_XY()
    cpu = E.duplicate().VFFT(radius=40 * um, focal=1000 * um, new_field=True, device="cpu")
    gpu = E.duplicate().VFFT(radius=40 * um, focal=1000 * um, new_field=True, device="gpu")
    back_cpu = cpu.duplicate().IVFFT(radius=40 * um, focal=1000 * um, new_field=True, device="cpu")
    back_gpu = gpu.duplicate().IVFFT(radius=40 * um, focal=1000 * um, new_field=True, device="gpu")
    for name in ("Ex", "Ey", "Ez"):
        for a, b in ((gpu, cpu), (back_gpu, back_cpu)):
            assert type(getattr(a, name)) is np.ndarray
            assert relative_error(getattr(a, name), getattr(b, name)) < 1e-12
    matrix = E.duplicate().VFFT(radius=40 * um, focal=1000 * um, matrix=True, device="gpu")
    assert type(matrix) is np.ndarray and matrix.shape == (*E.Ex.shape, 3)


@needs_gpu
def test_default_device_gpu():
    """With the GPU as default device, the calls without `device` use it and still give NumPy arrays."""
    u = field_XY()
    cpu = u.fft(new_field=True)
    try:
        set_default_device("gpu")
        gpu = u.fft(new_field=True)
    finally:
        set_default_device("cpu")
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-13


@needs_gpu
def test_backend_tools():
    bk = get_backend("gpu")
    assert get_backend("gpu") is bk
    free, total = bk.memory_info()
    assert 0 < free <= total
    a = bk.asarray(np.ones(10))
    bk.synchronize()
    bk.free_memory()
    assert type(bk.to_numpy(a)) is np.ndarray


# RS ----------------------------------------------------------------------------------------------


def RS_direct_sum(u, z, xout, yout, n=1.0):
    """Rayleigh-Sommerfeld integral as a direct Riemann sum, point by point (slow, small fields only)."""
    k = 2 * np.pi * n / u.wavelength
    dx, dy = u.x[1] - u.x[0], u.y[1] - u.y[0]
    result = np.zeros((len(yout), len(xout)), dtype=complex)
    for j, y_out in enumerate(yout):
        for i, x_out in enumerate(xout):
            R = np.sqrt((x_out - u.X) ** 2 + (y_out - u.Y) ** 2 + z**2)
            g = 1 / (2 * np.pi) * np.exp(1j * k * R) * z / R**2 * (1 / R - 1j * k)
            result[j, i] = (u.u * g).sum() * dx * dy
    return result


@pytest.mark.parametrize("amplification", [(1, 1), (2, 1)])
def test_RS_XY_direct_sum(amplification):
    """RS (FFT convolution) is the direct sum of the integral. 23 x 18 points: sizes 2N-1 = 45 and 35
    are not fast FFT sizes, so this also checks the padding to a fast size."""
    xs = np.linspace(-10 * um, 12 * um, 23)
    ys = np.linspace(-8 * um, 9 * um, 18)
    u = Diffractio("scalar", "source", x=xs, y=ys, wavelength=wavelength)
    u.gauss_beam(r0=(1 * um, 0), w0=(4 * um, 5 * um), z0=0, theta=0.05, phi=0.3)
    z = 15 * um
    out = u.RS(z=z, amplification=amplification, n=1.2, new_field=True, device="cpu")
    exact = RS_direct_sum(u, z, out.x, out.y, n=1.2)
    assert relative_error(out.u, exact) < 1e-12


@needs_gpu
@pytest.mark.parametrize(
    "options",
    [
        {"z": 500 * um},
        {"z": -500 * um},
        {"z": 500 * um, "amplification": (2, 1)},
        {"z": 500 * um, "n": 1.5, "kind": "0"},
        {"z": 500 * um, "xout": -20 * um, "yout": 10 * um},
    ],
)
def test_RS_XY(options):
    """Not square on purpose (256 x 200): it checks the order of the axes."""
    u = field_XY()
    cpu = u.RS(new_field=True, device="cpu", **options)
    gpu = u.RS(new_field=True, device="gpu", **options)
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-12
    np.testing.assert_array_equal(gpu.x, cpu.x)
    np.testing.assert_array_equal(gpu.y, cpu.y)
    np.testing.assert_array_equal(gpu.quality, cpu.quality)
    matrix = u.RS(matrix=True, device="gpu", **options)
    assert type(matrix) is np.ndarray and relative_error(matrix, cpu.u) < 1e-12


@needs_gpu
def test_RS_XY_in_place():
    u_cpu, u_gpu = field_XY(), field_XY()
    u_cpu.RS(z=500 * um, new_field=False, device="cpu")
    u_gpu.RS(z=500 * um, new_field=False, device="gpu")
    assert type(u_gpu.u) is np.ndarray
    assert relative_error(u_gpu.u, u_cpu.u) < 1e-12


def field_XYZ(zs):
    """Not square on purpose (64 x 48): it checks the order of the axes."""
    xs = np.linspace(-30 * um, 30 * um, 64)
    ys = np.linspace(-20 * um, 25 * um, 48)
    u0 = Diffractio("scalar", "source", x=xs, y=ys, wavelength=wavelength)
    u0.gauss_beam(r0=(2 * um, 0), w0=(6 * um, 8 * um), z0=0, theta=0.02, phi=0.4)
    u = Diffractio("scalar", "field", x=xs, y=ys, z=zs, wavelength=wavelength, n_background=1.2)
    u.incident_field(u0)
    return u0, u


@pytest.mark.parametrize("num_planes", [None, 1, 3])
def test_RS_XYZ_same_as_XY(num_planes):
    """XYZ.RS (FFT of u0 once, several planes together) gives the same field as XY.RS plane by plane.
    Negative and positive z (inverse and direct kernels)."""
    zs = np.array([-60, -20, 10, 40, 80, 150, 300]) * um
    u0, u = field_XYZ(zs)
    u.RS(num_planes=num_planes, device="cpu")
    for iz, z in enumerate(zs):
        plane = u0.RS(z=z, n=1.2, matrix=True, device="cpu")
        assert relative_error(u.u[:, :, iz], plane) < 1e-12


@needs_gpu
@pytest.mark.parametrize("num_planes", [None, 2])
def test_RS_XYZ(num_planes):
    zs = np.array([-60, -20, 10, 40, 80, 150, 300]) * um
    _, u_cpu = field_XYZ(zs)
    _, u_gpu = field_XYZ(zs)
    u_cpu.RS(device="cpu")
    u_gpu.RS(num_planes=num_planes, device="gpu")
    assert type(u_gpu.u) is np.ndarray
    assert relative_error(u_gpu.u, u_cpu.u) < 1e-12


@needs_gpu
@pytest.mark.parametrize("amplification", [(1, 1), (2, 1)])
def test_VRS(amplification):
    E = field_vector_XY()
    cpu = E.VRS(z=200 * um, amplification=amplification, device="cpu")
    gpu = E.VRS(z=200 * um, amplification=amplification, device="gpu")
    for name in ("Ex", "Ey", "Ez"):
        assert type(getattr(gpu, name)) is np.ndarray
        assert relative_error(getattr(gpu, name), getattr(cpu, name)) < 1e-12
    np.testing.assert_array_equal(gpu.x, cpu.x)


# RS in X and XZ (Hankel function) ----------------------------------------------------------------


def RS_X_direct_sum(u, z, xout, n=1.0):
    """1D Rayleigh-Sommerfeld integral as a direct Riemann sum: h = i k z / (2 R) H1(k R)."""
    from scipy.special import hankel1

    k = 2 * np.pi * n / u.wavelength
    dx = u.x[1] - u.x[0]
    result = np.zeros(len(xout), dtype=complex)
    for i, x_out in enumerate(xout):
        R = np.sqrt((x_out - u.x) ** 2 + z**2)
        result[i] = (u.u * 0.5j * k * z / R * hankel1(1, k * R)).sum() * dx
    return result


@pytest.mark.parametrize("amplification", [1, 3])
def test_RS_X_direct_sum(amplification):
    """X.RS (FFT convolution, padded to a fast size) is the direct sum of the integral. 51 points: 2N-1 = 101
    is not a fast FFT size."""
    xs = np.linspace(-20 * um, 22 * um, 51)
    u = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u.gauss_beam(x0=1 * um, w0=6 * um, z0=0, theta=0.05)
    out = u.RS(z=25 * um, amplification=amplification, n=1.2, new_field=True, verbose=False, device="cpu")
    exact = RS_X_direct_sum(u, 25 * um, out.x, n=1.2)
    assert relative_error(out.u, exact) < 1e-10


@needs_gpu
@pytest.mark.parametrize(
    "options",
    [
        {"z": 500 * um},
        {"z": -500 * um},
        {"z": 500 * um, "amplification": 3},
        {"z": 500 * um, "fast": True},
        {"z": 500 * um, "n": 1.5, "kind": "0"},
        {"z": 500 * um, "kind": "x"},
        {"z": 500 * um, "xout": -30 * um},
    ],
)
def test_RS_X(options):
    u = field_X()
    cpu = u.RS(new_field=True, verbose=False, device="cpu", **options)
    gpu = u.RS(new_field=True, verbose=False, device="gpu", **options)
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-10
    np.testing.assert_array_equal(gpu.x, cpu.x)
    np.testing.assert_array_equal(gpu.quality, cpu.quality)


def field_XZ(zs):
    xs = np.linspace(-40 * um, 40 * um, 301)
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.gauss_beam(x0=3 * um, w0=8 * um, z0=0, theta=0.03)
    u = Diffractio("scalar", "field", x=xs, z=zs, wavelength=wavelength, n_background=1.2)
    u.incident_field(u0)
    return u0, u


@pytest.mark.parametrize("num_processors, num_planes", [(1, None), (1, 1), (1, 3), (4, None)])
def test_RS_XZ_same_as_X(num_processors, num_planes):
    """XZ.RS (FFT of u0 once, groups of planes or threads) gives the same field as X.RS plane by plane."""
    zs = np.array([-60, -20, 10, 40, 80, 150, 300]) * um
    u0, u = field_XZ(zs)
    u.RS(num_processors=num_processors, num_planes=num_planes, device="cpu")
    for iz, z in enumerate(zs):
        plane = u0.RS(z=z, n=1.2, matrix=True, verbose=False, device="cpu")
        assert relative_error(u.u[iz, :], plane) < 1e-12


@needs_gpu
@pytest.mark.parametrize("num_planes", [None, 2])
def test_RS_XZ(num_planes):
    zs = np.array([-60, -20, 10, 40, 80, 150, 300]) * um
    _, u_cpu = field_XZ(zs)
    _, u_gpu = field_XZ(zs)
    u_cpu.RS(device="cpu")
    u_gpu.RS(num_planes=num_planes, device="gpu")
    assert type(u_gpu.u) is np.ndarray
    assert relative_error(u_gpu.u, u_cpu.u) < 1e-10


# CZT ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_out", [1, 37, 300])
def test_chirp_z_sum_direct_sum(num_out):
    """chirp_z_sum (Bluestein) gives the direct sum sum_n v_n exp(-i alpha x_n X_l), one alpha per row."""
    from diffractio.utils_math import chirp_z_sum

    rng = np.random.default_rng(1)
    x_in = np.linspace(-2, 3, 101)
    x_out = np.linspace(-3, 5, num_out) if num_out > 1 else np.array([0.7])
    v = rng.normal(size=(3, 101)) + 1j * rng.normal(size=(3, 101))
    alpha = np.array([0.3, -1.1, 2.0])[:, None]
    S = chirp_z_sum(v, x_in, x_out, alpha, get_backend("cpu"))
    direct = (v[:, None, :] * np.exp(-1j * alpha[:, :, None] * x_out[None, :, None] * x_in[None, None, :])).sum(-1)
    assert relative_error(S, direct) < 1e-12


@needs_gpu
@pytest.mark.parametrize("z", [500 * um, np.array([-300, 200, 500]) * um])
@pytest.mark.parametrize("xout", [None, 3 * um, np.linspace(-30 * um, 50 * um, 77)])
def test_CZT_X(z, xout):
    u = field_X()
    xout = u.x if xout is None else xout
    u_cpu = u.CZT(z, xout, device="cpu")
    u_gpu = u.CZT(z, xout, device="gpu")
    u_cpu, u_gpu = getattr(u_cpu, "u", u_cpu), getattr(u_gpu, "u", u_gpu)
    assert type(u_gpu) is np.ndarray
    assert relative_error(u_gpu, u_cpu) < 1e-10


@needs_gpu
def test_CZT_points():
    u = field_X()
    z = np.array([-300, 200, 500, 800]) * um
    xs = np.array([0, 10, -20, 5]) * um
    assert relative_error(u.CZT_points(z, xs, device="gpu"), u.CZT_points(z, xs, device="cpu")) < 1e-10


@needs_gpu
@pytest.mark.parametrize("z", [500 * um, np.array([-300, 200, 500]) * um])
@pytest.mark.parametrize("xout, yout", [(None, None), (2 * um, None), (np.linspace(-30 * um, 50 * um, 77), 0.0)])
def test_CZT_XY(z, xout, yout):
    u = field_XY()
    u_cpu = u.CZT(z, xout, yout, device="cpu")
    u_gpu = u.CZT(z, xout, yout, device="gpu")
    u_cpu, u_gpu = getattr(u_cpu, "u", u_cpu), getattr(u_gpu, "u", u_gpu)
    assert type(u_gpu) is np.ndarray
    assert relative_error(u_gpu, u_cpu) < 1e-10


def vector_result(E):
    """The three components of a result of VCZT (a vector field or a tuple of three numbers)."""
    return (E.Ex, E.Ey, E.Ez) if hasattr(E, "Ex") else E


@needs_gpu
@pytest.mark.parametrize("z", [500 * um, np.array([-300, 200, 500]) * um])
@pytest.mark.parametrize("xout", [None, 2 * um])
def test_VCZT_X(z, xout):
    u = field_X()
    E = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E.Ex, E.Ey = u.u, 0.5j * u.u
    cpu = vector_result(E.VCZT(z, xout, device="cpu"))
    gpu = vector_result(E.VCZT(z, xout, device="gpu"))
    for c, g in zip(cpu, gpu):
        assert relative_error(np.asarray(g), np.asarray(c)) < 1e-10


@needs_gpu
@pytest.mark.parametrize("z", [500 * um, np.array([-300, 200, 500]) * um])
@pytest.mark.parametrize("xout, yout", [(None, None), (2 * um, 0.0), (np.linspace(-30 * um, 50 * um, 77), 0.0)])
def test_VCZT_XY(z, xout, yout):
    E = field_vector_XY()
    cpu = vector_result(E.VCZT(z, xout, yout, device="cpu"))
    gpu = vector_result(E.VCZT(z, xout, yout, device="gpu"))
    for c, g in zip(cpu, gpu):
        assert type(g) is np.ndarray or np.isscalar(g)
        assert relative_error(np.asarray(g), np.asarray(c)) < 1e-10


# BPM: plane by plane, with blocks of planes in the device ------------------------------------------


def lens_XZ():
    xs = np.linspace(-60 * um, 60 * um, 512)
    zs = np.linspace(0, 150 * um, 300)
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.gauss_beam(x0=3 * um, w0=20 * um, z0=0, theta=0.02)
    u = Diffractio("scalar", "mask", x=xs, z=zs, wavelength=wavelength)
    u.incident_field(u0)
    u.incident_field(u0, z0=80 * um)  # a source inside the volume
    u.cylinder(r0=(0, 50 * um), radius=(25 * um, 25 * um), refractive_index=1.5 + 0.002j)
    return u


def lens_XYZ():
    """Not square on purpose (64 x 48): it checks the order of the axes."""
    xs = np.linspace(-30 * um, 30 * um, 64)
    ys = np.linspace(-20 * um, 25 * um, 48)
    zs = np.linspace(0, 60 * um, 40)
    u0 = Diffractio("scalar", "source", x=xs, y=ys, wavelength=wavelength)
    u0.gauss_beam(r0=(2 * um, 0), w0=(10 * um, 12 * um), z0=0, theta=0.02, phi=0.4)
    u = Diffractio("scalar", "mask", x=xs, y=ys, z=zs, wavelength=wavelength)
    u.incident_field(u0)
    u.sphere(r0=(0, 0, 25 * um), radius=(12 * um, 12 * um, 12 * um), refractive_index=1.5 + 0.002j)
    return u


@needs_gpu
@pytest.mark.parametrize("absorbing_edges", [True, False, 60 * um])
@pytest.mark.parametrize("division", [False, 70])
def test_BPM_XZ(absorbing_edges, division):
    cpu, gpu = lens_XZ(), lens_XZ()
    cpu.BPM(absorbing_edges=absorbing_edges, division=division, device="cpu")
    gpu.BPM(absorbing_edges=absorbing_edges, division=division, device="gpu")
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-10


@needs_gpu
@pytest.mark.parametrize("absorbing_edges", [True, False])
def test_BPM_XYZ(absorbing_edges):
    cpu, gpu = lens_XYZ(), lens_XYZ()
    cpu.BPM(absorbing_edges=absorbing_edges, device="cpu")
    gpu.BPM(absorbing_edges=absorbing_edges, device="gpu")
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-10


@pytest.mark.parametrize("num_planes", [1, 7, None])
def test_BPM_blocks_same_result(num_planes):
    """Blocks of planes (moved together to the device) give the same field as plane by plane."""
    reference, u = lens_XZ(), lens_XZ()
    reference.BPM(num_planes=1, device="cpu")
    u.BPM(num_planes=num_planes, device="cpu")
    np.testing.assert_allclose(u.u, reference.u, rtol=0, atol=1e-12)
    reference, u = lens_XYZ(), lens_XYZ()
    reference.BPM(num_planes=1, device="cpu")
    u.BPM(num_planes=num_planes, device="cpu")
    np.testing.assert_allclose(u.u, reference.u, rtol=0, atol=1e-12)


# WPM: the same blocks of planes as BPM, one inverse FFT for each refractive index ---------------------


@needs_gpu
@pytest.mark.parametrize("absorbing_edges", [True, False, 60 * um])
@pytest.mark.parametrize("kappa", [0.0, 0.3])
def test_WPM_XZ(absorbing_edges, kappa):
    cpu, gpu = lens_XZ(), lens_XZ()
    cpu.WPM(absorbing_edges=absorbing_edges, kappa=kappa, device="cpu")
    gpu.WPM(absorbing_edges=absorbing_edges, kappa=kappa, device="gpu")
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-10


@needs_gpu
@pytest.mark.parametrize("kappa", [0.0, 0.3])
def test_WPM_XYZ(kappa):
    cpu, gpu = lens_XYZ(), lens_XYZ()
    cpu.WPM(kappa=kappa, device="cpu")
    gpu.WPM(kappa=kappa, device="gpu")
    assert type(gpu.u) is np.ndarray
    assert relative_error(gpu.u, cpu.u) < 1e-10


@pytest.mark.parametrize("num_planes", [1, 7, None])
def test_WPM_blocks_same_result(num_planes):
    reference, u = lens_XZ(), lens_XZ()
    reference.WPM(num_planes=1, device="cpu")
    u.WPM(num_planes=num_planes, device="cpu")
    np.testing.assert_allclose(u.u, reference.u, rtol=0, atol=1e-12)
    reference, u = lens_XYZ(), lens_XYZ()
    reference.WPM(num_planes=1, device="cpu")
    u.WPM(num_planes=num_planes, device="cpu")
    np.testing.assert_allclose(u.u, reference.u, rtol=0, atol=1e-12)


def index_X(x, z, wavelength):
    """Three refractive indexes, one of them complex. Shape (len(z), len(x)), squeezed."""
    X, Z = np.meshgrid(x, z)
    core = (np.abs(X) < 25 * um) & (Z > 20 * um) & (Z < 60 * um)
    return np.squeeze(1 + 0.5 * core + (0.2 + 0.001j) * ((X > 30 * um) & (Z > 40 * um)))


def index_XY(x, y, z, wavelength):
    X, Y = np.meshgrid(x, y)
    core = (X**2 + Y**2 < (15 * um) ** 2) & (z[0] > 10 * um) & (z[0] < 40 * um)
    return 1 + 0.5 * core + (0.2 + 0.001j) * ((X > 20 * um) & (z[0] > 20 * um))


def assert_same_outputs(cpu, gpu):
    """The outputs of WPM of X and XY: fields, None or numbers."""
    for c, g in zip(cpu, gpu):
        if c is None:
            assert g is None
        elif hasattr(c, "u"):
            assert type(g.u) is np.ndarray
            assert relative_error(g.u, c.u) < 1e-10
        else:
            assert c == pytest.approx(g)


@needs_gpu
@pytest.mark.parametrize("kappa", [0.0, 0.3])
def test_WPM_X(kappa):
    xs = np.linspace(-60 * um, 60 * um, 1024)
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.gauss_beam(x0=3 * um, w0=20 * um, z0=0, theta=0.02)
    zs = np.linspace(0, 100 * um, 200)
    options = dict(
        fn=index_X, zs=zs, num_sampling=(256, 50), ROI=(xs[400:600], zs[50:150]),
        x_pos=5 * um, z_pos=50 * um, get_u_max=True, verbose=False, kappa=kappa,
    )
    assert_same_outputs(u0.WPM(device="cpu", **options), u0.WPM(device="gpu", **options))


@needs_gpu
def test_WPM_XY():
    xs = np.linspace(-30 * um, 30 * um, 64)
    ys = np.linspace(-20 * um, 25 * um, 48)
    u0 = Diffractio("scalar", "source", x=xs, y=ys, wavelength=wavelength)
    u0.gauss_beam(r0=(2 * um, 0), w0=(10 * um, 12 * um), z0=0, theta=0.02, phi=0.4)
    zs = np.linspace(0, 60 * um, 40)
    options = dict(fn=index_XY, zs=zs, z_pos=30 * um, get_u_max=True, verbose=False)
    assert_same_outputs(u0.WPM(device="cpu", **options), u0.WPM(device="gpu", **options))


def vector_lens_XZ(source_inside=True):
    """Vector field through the lens of lens_XZ, with Ex and Ey (and a source inside the volume)."""
    u = lens_XZ()
    E0 = Diffractio("vector", "field", x=u.x, wavelength=wavelength)
    E0.Ex, E0.Ey = 0.6 * u.u0.u, 0.8j * u.u0.u
    E = Diffractio("vector", "field", x=u.x, z=u.z, wavelength=wavelength)
    E.incident_field(E0)
    if source_inside:
        E.incident_field(E0, z0=80 * um)
    E.refractive_index_from_scalarXZ(u)
    return E


def vector_lens_XYZ():
    """Vector field (radial) through the lens of lens_XYZ (64 x 48)."""
    u = lens_XYZ()
    E0 = Diffractio("vector", "source", x=u.x, y=u.y, wavelength=wavelength)
    E0.radial_wave(u=u.u0)
    E = Diffractio("vector", "field", x=u.x, y=u.y, z=u.z, wavelength=wavelength)
    E.incident_field(E0)
    E.refractive_index_from_scalarXYZ(u)
    return E


def assert_same_vector_fields(gpu, cpu, rtol=1e-10):
    for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        g, c = getattr(gpu, component), getattr(cpu, component)
        assert type(g) is np.ndarray, component
        assert relative_error(g, c) < rtol, component


@needs_gpu
@pytest.mark.parametrize("absorbing_edges", [True, False, 60 * um])
@pytest.mark.parametrize("kappa", [0.0, 0.3])
def test_FP_WPM_XZ(absorbing_edges, kappa):
    cpu, gpu = vector_lens_XZ(), vector_lens_XZ()
    cpu.FP_WPM(absorbing_edges=absorbing_edges, kappa=kappa, device="cpu")
    gpu.FP_WPM(absorbing_edges=absorbing_edges, kappa=kappa, device="gpu")
    assert_same_vector_fields(gpu, cpu)


@needs_gpu
@pytest.mark.parametrize("kappa", [0.0, 0.3])
def test_FP_WPM_XYZ(kappa):
    cpu, gpu = vector_lens_XYZ(), vector_lens_XYZ()
    cpu.FP_WPM(kappa=kappa, device="cpu")
    gpu.FP_WPM(kappa=kappa, device="gpu")
    assert_same_vector_fields(gpu, cpu)


@needs_gpu
@pytest.mark.parametrize("solver, num_iterations", [("series", 1), ("series", 3), ("gmres", 3)])
def test_BWPM_XZ(solver, num_iterations):
    cpu, gpu = vector_lens_XZ(source_inside=False), vector_lens_XZ(source_inside=False)
    back_cpu = cpu.BWPM(solver=solver, num_iterations=num_iterations, kappa=0.3, device="cpu")
    back_gpu = gpu.BWPM(solver=solver, num_iterations=num_iterations, kappa=0.3, device="gpu")
    assert gpu.BWPM_iterations == cpu.BWPM_iterations
    assert_same_vector_fields(gpu, cpu)
    assert_same_vector_fields(back_gpu, back_cpu)


@needs_gpu
@pytest.mark.parametrize("solver, num_iterations", [("series", 1), ("gmres", 3)])
def test_BWPM_XYZ(solver, num_iterations):
    cpu, gpu = vector_lens_XYZ(), vector_lens_XYZ()
    back_cpu = cpu.BWPM(solver=solver, num_iterations=num_iterations, device="cpu")
    back_gpu = gpu.BWPM(solver=solver, num_iterations=num_iterations, device="gpu")
    assert gpu.BWPM_iterations == cpu.BWPM_iterations
    assert_same_vector_fields(gpu, cpu)
    assert_same_vector_fields(back_gpu, back_cpu)


@pytest.mark.parametrize("num_planes", [1, 7, None])
def test_FP_WPM_BWPM_blocks_same_result(num_planes):
    for make in (vector_lens_XZ, vector_lens_XYZ):
        reference, E = make(), make()
        reference.FP_WPM(num_planes=1, device="cpu")
        E.FP_WPM(num_planes=num_planes, device="cpu")
        assert_same_vector_fields(E, reference, rtol=1e-12)

        reference, E = make(), make()
        back_reference = reference.BWPM(num_planes=1, device="cpu")
        back = E.BWPM(num_planes=num_planes, device="cpu")
        assert_same_vector_fields(E, reference, rtol=1e-12)
        assert_same_vector_fields(back, back_reference, rtol=1e-12)
