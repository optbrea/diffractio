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
@pytest.mark.parametrize("options", [{}, {"shift": False}, {"remove0": True}, {"z": 100 * um}])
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
@pytest.mark.parametrize("options", [{}, {"shift": False}, {"remove0": False}, {"z": 100 * um}, {"z": None}])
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
    u_cpu.fft(z=100 * um, device="cpu")
    u_gpu.fft(z=100 * um, device="gpu")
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
