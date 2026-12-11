# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        backend.py
# Purpose:     Computing device of the propagation algorithms (CPU or GPU)
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------

"""Computing device of the propagation algorithms: CPU (NumPy and SciPy) or GPU (CuPy).

The fields always keep NumPy arrays. An algorithm that accepts ``device`` takes a ``Backend``, moves its
arrays to the device, computes there and gives NumPy arrays back:

    bk = get_backend(device)
    u = bk.asarray(self.u)        # to the device
    u = bk.fft(u)                 # computed in the device
    self.u = bk.to_numpy(u)       # back to the computer memory

``bk.xp`` is the module of the device (numpy or cupy): ``bk.xp.exp``, ``bk.xp.sqrt``...

*device* can be:

- ``None``: the default device, ``"cpu"`` unless changed with ``set_default_device``.
- ``"cpu"``: NumPy, and ``scipy.fft`` with several threads (``set_num_threads``).
- ``"gpu"`` or ``"gpu:N"``: CuPy on the GPU number N (0 if not given). It needs CuPy, which is optional:
  ``pip install cupy-cuda12x`` (or the package of the CUDA version of the computer).

CuPy is imported only when a GPU is asked for: ``import diffractio`` does not load it.

Example:
    >>> from diffractio.backend import gpu_available, set_default_device
    >>> if gpu_available():
    ...     set_default_device("gpu")
"""

import ctypes
import glob
import os
import sys

import numpy as np
import scipy.fft

default_device = "cpu"
num_threads = os.cpu_count() or 1
_backends = {}  # one Backend per device, created the first time it is asked for


def set_default_device(device: str):
    """Device used when an algorithm is called with ``device=None``: "cpu", "gpu" or "gpu:N"."""
    global default_device
    _name_and_number(device)  # raises an error if it is not valid
    default_device = device


def get_default_device() -> str:
    """Device used when an algorithm is called with ``device=None``."""
    return default_device


def set_num_threads(threads: int | None):
    """Number of threads of the CPU FFTs (None: all the processors)."""
    global num_threads
    num_threads = threads or os.cpu_count() or 1


def gpu_available() -> bool:
    """True if CuPy is installed and sees a GPU."""
    try:
        return _import_cupy().cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def get_backend(device: str | None = None):
    """Backend of the device ("cpu", "gpu", "gpu:N"; None: the default device)."""
    name, number = _name_and_number(device)
    key = name if name == "cpu" else f"gpu:{number}"
    if key not in _backends:
        _backends[key] = Backend(name, number)
    return _backends[key]


class Backend:
    """Array module (xp) and FFT functions of one device.

    Attributes:
        name (str): "cpu" or "gpu:N".
        xp (module): numpy or cupy.
        is_gpu (bool): True for a GPU.
    """

    def __init__(self, name: str = "cpu", number: int = 0):
        self.is_gpu = name == "gpu"
        if self.is_gpu:
            self.cp = _import_cupy()
            import cupyx.scipy.fft

            self.xp = self.cp
            self.fft_module = cupyx.scipy.fft
            self.name = f"gpu:{number}"
            self.cp.cuda.Device(number).use()  # the following CuPy arrays are created in this GPU
        else:
            self.xp = np
            self.fft_module = scipy.fft
            self.name = "cpu"

    def __repr__(self):
        return f"Backend('{self.name}')"

    # moving arrays ------------------------------------------------------------------------------

    def asarray(self, a, dtype=None):
        """Array in this device. It is copied only if it is in another device or dtype changes."""
        return self.xp.asarray(a, dtype=dtype)

    def to_numpy(self, a):
        """NumPy array in the computer memory. In a GPU it waits until the computation ends."""
        if self.is_gpu:
            return self.cp.asnumpy(a)
        return a

    # GPU memory and time -----------------------------------------------------------------------

    def synchronize(self):
        """Waits until the GPU ends its work: needed before stopping a clock. Nothing in the CPU."""
        if self.is_gpu:
            self.cp.cuda.Device().synchronize()

    def free_memory(self):
        """Gives back to the GPU the memory that CuPy keeps for reuse. Nothing in the CPU."""
        if self.is_gpu:
            self.cp.get_default_memory_pool().free_all_blocks()

    def memory_info(self):
        """(free, total) bytes of the GPU, or None in the CPU."""
        if self.is_gpu:
            return self.cp.cuda.runtime.memGetInfo()
        return None

    # FFT: in the CPU, scipy.fft with several threads ---------------------------------------------

    def fft(self, a, n=None, axis=-1, overwrite_x=False):
        """1D FFT. With n, a is padded with zeros to n points first.
        With overwrite_x=True the result may be written in a itself (less memory); a is then lost."""
        if self.is_gpu:
            return self.fft_module.fft(a, n=n, axis=axis, overwrite_x=overwrite_x)
        return self.fft_module.fft(a, n=n, axis=axis, overwrite_x=overwrite_x, workers=num_threads)

    def ifft(self, a, axis=-1, overwrite_x=False):
        """Inverse 1D FFT. With overwrite_x=True the result may be written in a itself."""
        if self.is_gpu:
            return self.fft_module.ifft(a, axis=axis, overwrite_x=overwrite_x)
        return self.fft_module.ifft(a, axis=axis, overwrite_x=overwrite_x, workers=num_threads)

    def fft2(self, a, s=None, axes=(-2, -1), overwrite_x=False):
        """2D FFT. With s = (rows, columns), a is padded with zeros to that size first.
        With overwrite_x=True the result may be written in a itself (less memory); a is then lost."""
        if self.is_gpu:
            return self.fft_module.fft2(a, s=s, axes=axes, overwrite_x=overwrite_x)
        return self.fft_module.fft2(a, s=s, axes=axes, overwrite_x=overwrite_x, workers=num_threads)

    def ifft2(self, a, axes=(-2, -1), overwrite_x=False):
        """Inverse 2D FFT. With overwrite_x=True the result may be written in a itself."""
        if self.is_gpu:
            return self.fft_module.ifft2(a, axes=axes, overwrite_x=overwrite_x)
        return self.fft_module.ifft2(a, axes=axes, overwrite_x=overwrite_x, workers=num_threads)

    # computing in groups ------------------------------------------------------------------------

    def group_size(self, bytes_per_item: float, num_items: int, reserved: float = 0) -> int:
        """Number of items (planes z, ...) that are computed together.

        In the GPU, as many as fit in 70 % of its free memory (minus `reserved` bytes); in the CPU, as many
        as fit in 1 GB. At least 1 and at most num_items.
        """
        if self.is_gpu:
            available = self.memory_info()[0] * 0.7 - reserved
        else:
            available = 1e9
        return max(1, min(int(available // bytes_per_item), num_items))

    def compute_in_groups(self, compute, indexes, group_size: int):
        """Calls compute(group) for consecutive groups of the array `indexes`, of group_size elements.

        If the memory runs out (MemoryError, also cupy.cuda.memory.OutOfMemoryError), the memory of the GPU
        is freed and the group is computed again with half the size. With groups of 1, the error is raised.
        """
        start = 0
        while start < len(indexes):
            group = indexes[start : start + group_size]
            try:
                compute(group)
            except MemoryError:
                self.free_memory()
                if group_size == 1:
                    raise MemoryError("not enough memory for one element of the computation") from None
                group_size = group_size // 2
                continue
            start += len(group)

    def fftshift(self, a, axes=None):
        return self.fft_module.fftshift(a, axes=axes)

    def ifftshift(self, a, axes=None):
        return self.fft_module.ifftshift(a, axes=axes)


def hankel1(x, xp=np):
    """Hankel function of the first kind and order 1 for real x: H1(x) = J1(x) + i Y1(x).

    Exact (Bessel functions J1 and Y1 of scipy.special, or of cupyx.scipy.special if xp is cupy), also in the
    near field. For real x it is the same as scipy.special.hankel1(1, x) and 3 times faster in the CPU.
    """
    if xp is np:
        import scipy.special as special
    else:
        import cupyx.scipy.special as special
    return special.j1(x) + 1j * special.y1(x)


def fast_len(size: int) -> int:
    """Smallest size >= size whose FFT is fast (product of small primes), in the CPU and in the GPU.

    A convolution padded with zeros up to this size gives the same result and can be much faster:
    for example 2047 = 23 * 89 is slow and 2048 = 2**11 is fast.
    """
    return scipy.fft.next_fast_len(size)


# internal ----------------------------------------------------------------------------------------


def _name_and_number(device):
    """'cpu' -> ('cpu', 0), 'gpu' -> ('gpu', 0), 'gpu:1' -> ('gpu', 1). Error for other values."""
    if device is None:
        device = default_device
    if isinstance(device, str):
        name, _, number = device.strip().lower().partition(":")
        if name == "cpu" and number == "":
            return "cpu", 0
        if name == "gpu" and number == "":
            return "gpu", 0
        if name == "gpu" and number.isdigit():
            return "gpu", int(number)
    raise ValueError(f"device must be 'cpu', 'gpu' or 'gpu:N', not {device!r}")


_cupy = None


def _import_cupy():
    """Imports CuPy the first time. Clear message if it is not installed."""
    global _cupy
    if _cupy is None:
        try:
            import cupy
        except ImportError as error:
            raise ImportError(
                "device='gpu' needs CuPy: pip install cupy-cuda12x (or the package of your CUDA version)"
            ) from error
        try:
            from cupy.cuda import cufft  # noqa: F401
        except ImportError:  # CUDA libraries installed as pip packages, not in the system
            _load_cuda_libraries_from_pip()
        _cupy = cupy
    return _cupy


def _load_cuda_libraries_from_pip():
    """Loads the CUDA libraries of the pip packages nvidia-*-cu12 (site-packages/nvidia/*/lib).

    CuPy 13 looks for libcufft, libnvrtc... only in the folders of the system. When CUDA was installed
    with pip (no CUDA toolkit in the system), loading them first makes them visible to CuPy.
    """
    for base in sys.path:
        folders = glob.glob(os.path.join(base, "nvidia", "*", "lib"))
        folders.sort(key=lambda folder: "nvjitlink" not in folder)  # nvjitlink first: cufft needs it
        for folder in folders:
            for library in sorted(glob.glob(os.path.join(folder, "lib*.so*"))):
                try:
                    ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
