# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        utils_benchmark.py
# Purpose:     Times of the algorithms with one thread and with several threads
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------

"""Benchmark of the algorithms of diffractio in the CPU, with one thread and with several threads.

There are two kinds of parallelism in the CPU, and benchmark_threads sets both to the same number of threads:

* The FFTs of scipy use several threads (``backend.set_num_threads``): RS and CZT in XY, WPM and BPM.
* Some methods compute independent parts in threads (``num_processors``): the planes z of RS in XZ and XYZ, and
  the wavelengths of WPM_polychromatic and BPM_polychromatic in XZ.

Example::

    from diffractio.utils_benchmark import benchmark_threads

    results = benchmark_threads()                     # all the cases, 1 thread and all the processors
    results = benchmark_threads(["RS_XZ", "WPM_XZ"], num_threads=(1, 2, 4, 8), size=2)

The times depend on the computer, on its load and on the libraries (scipy, MKL or OpenBLAS): the useful number is
the speedup, time with 1 thread / time with N threads.
"""

import os
import time
import warnings

import numpy as np

from . import backend
from .__init__ import um

wavelength = 0.6328 * um


def _points(num: int, size: float) -> int:
    """Number of points scaled with size (at least 16)."""
    return max(16, int(num * size))


def _RS_XY(size):
    from .scalar_masks_XY import Scalar_mask_XY

    x = np.linspace(-250 * um, 250 * um, _points(1024, size))
    t = Scalar_mask_XY(x=x, y=x, wavelength=wavelength)
    t.circle(r0=(0, 0), radius=200 * um)
    return lambda threads: t.RS(z=2000 * um, verbose=False)


def _CZT_XY(size):
    from .scalar_masks_XY import Scalar_mask_XY

    x = np.linspace(-250 * um, 250 * um, _points(2048, size))
    t = Scalar_mask_XY(x=x, y=x, wavelength=wavelength)
    t.circle(r0=(0, 0), radius=200 * um)
    xout = np.linspace(-50 * um, 50 * um, _points(512, size))
    return lambda threads: t.CZT(z=2000 * um, xout=xout, yout=xout, verbose=False)


def _RS_XZ(size):
    from .scalar_fields_XZ import Scalar_field_XZ
    from .scalar_masks_X import Scalar_mask_X

    x = np.linspace(-200 * um, 200 * um, _points(2048, size))
    z = np.linspace(100 * um, 2000 * um, _points(512, size))
    t = Scalar_mask_X(x=x, wavelength=wavelength)
    t.slit(x0=0, size=100 * um)
    u = Scalar_field_XZ(x=x, z=z, wavelength=wavelength)
    u.incident_field(t)
    return lambda threads: u.RS(verbose=False, num_processors=threads)


def _RS_XYZ(size):
    from .scalar_fields_XYZ import Scalar_field_XYZ
    from .scalar_masks_XY import Scalar_mask_XY

    x = np.linspace(-100 * um, 100 * um, _points(256, size))
    z = np.linspace(200 * um, 1000 * um, _points(64, size))
    t = Scalar_mask_XY(x=x, y=x, wavelength=wavelength)
    t.circle(r0=(0, 0), radius=60 * um)
    u = Scalar_field_XYZ(x=x, y=x, z=z, wavelength=wavelength)
    u.incident_field(t)
    return lambda threads: u.RS(verbose=False, num_processors=threads)


def _lens_XZ(size, wavelength=wavelength):
    from .scalar_masks_XZ import Scalar_mask_XZ
    from .scalar_sources_X import Scalar_source_X

    x = np.linspace(-150 * um, 150 * um, _points(4096, size))
    z = np.linspace(0, 400 * um, _points(2048, size))
    u0 = Scalar_source_X(x=x, wavelength=wavelength)
    u0.plane_wave()
    t = Scalar_mask_XZ(x=x, z=z, wavelength=wavelength, n_background=1.0)
    t.incident_field(u0)
    t.lens(
        r0=(0, 20 * um), aperture_radius=100 * um, radii=(300 * um, -300 * um), thickness=40 * um, refractive_index=1.5
    )
    return t


def _WPM_XZ(size):
    t = _lens_XZ(size)
    return lambda threads: t.WPM(verbose=False)


def _BPM_XZ(size):
    t = _lens_XZ(size)
    return lambda threads: t.BPM(verbose=False)


def _WPM_XYZ(size):
    from .scalar_masks_XYZ import Scalar_mask_XYZ
    from .scalar_sources_XY import Scalar_source_XY

    x = np.linspace(-50 * um, 50 * um, _points(256, size))
    z = np.linspace(0, 100 * um, _points(128, size))
    u0 = Scalar_source_XY(x=x, y=x, wavelength=wavelength)
    u0.plane_wave()
    t = Scalar_mask_XYZ(x=x, y=x, z=z, wavelength=wavelength, n_background=1.0)
    t.sphere(r0=(0, 0, 40 * um), radius=30 * um, refractive_index=1.5)
    t.incident_field(u0)
    return lambda threads: t.WPM(verbose=False)


def _WPM_polychromatic_XZ(size):
    wavelengths = np.linspace(0.45 * um, 0.75 * um, 8)
    spectrum = np.ones_like(wavelengths)
    small = size / 2

    def initial_field(wavelength_i):
        return _lens_XZ(small, wavelength=wavelength_i)

    t = _lens_XZ(small)
    return lambda threads: t.WPM_polychromatic(initial_field, wavelengths, spectrum, num_processors=threads)


CASES = {
    "RS_XY": (_RS_XY, "Scalar_field_XY.RS, 1024 x 1024 (FFT threads)"),
    "CZT_XY": (_CZT_XY, "Scalar_field_XY.CZT, 2048 x 2048 -> 512 x 512 (FFT threads)"),
    "RS_XZ": (_RS_XZ, "Scalar_field_XZ.RS, 2048 x 512 (planes z in num_processors threads)"),
    "RS_XYZ": (_RS_XYZ, "Scalar_field_XYZ.RS, 256 x 256 x 64 (planes z in num_processors threads)"),
    "WPM_XZ": (_WPM_XZ, "Scalar_field_XZ.WPM, 4096 x 2048, lens (FFT threads)"),
    "BPM_XZ": (_BPM_XZ, "Scalar_field_XZ.BPM, 4096 x 2048, lens (FFT threads)"),
    "WPM_XYZ": (_WPM_XYZ, "Scalar_field_XYZ.WPM, 256 x 256 x 128, sphere (FFT threads)"),
    "WPM_polychromatic_XZ": (
        _WPM_polychromatic_XZ,
        "Scalar_field_XZ.WPM_polychromatic, 8 wavelengths, 2048 x 1024 (wavelengths in num_processors threads)",
    ),
}


def benchmark_threads(
    cases: list[str] | None = None,
    num_threads: tuple[int | None, ...] = (1, None),
    size: float = 1.0,
    repeats: int = 3,
    verbose: bool = True,
) -> dict:
    """Times of the algorithms of diffractio in the CPU with different numbers of threads.

    For each number of threads, the threads of the FFTs (backend.set_num_threads) and the num_processors of the
    methods that have it are set to that number. Each case is run once before timing (imports, plans of the FFTs,
    memory), and then `repeats` times: the time is the minimum.

    Args:
        cases (list[str] | None): names of the cases (keys of CASES). None: all of them.
        num_threads (tuple[int | None, ...]): numbers of threads to compare; None is all the processors
            (os.cpu_count()). Defaults to (1, None).
        size (float): factor for the number of points of each dimension (1: the sizes of CASES; 0.25 for a quick
            check, 2 or 4 for large computers). Defaults to 1.
        repeats (int): times that each case is run for each number of threads. Defaults to 3.
        verbose (bool): prints a table with the times and the speedups. Defaults to True.

    Returns:
        dict: {case: {threads: time in seconds}}.
    """
    if cases is None:
        cases = list(CASES)
    unknown = [case for case in cases if case not in CASES]
    if unknown:
        raise ValueError(f"unknown case {unknown}: the cases are {list(CASES)}")

    num_threads = [os.cpu_count() or 1 if n is None else int(n) for n in num_threads]
    threads_before = backend.num_threads
    results = {}

    if verbose:
        print(f"{os.cpu_count()} processors, size = {size}, minimum of {repeats} runs", flush=True)
        header = f"{'case':22s}" + "".join(f"{f'{n} threads':>13s}" for n in num_threads)
        print(header + f"{'speedup':>10s}", flush=True)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for case in cases:
                run = CASES[case][0](size)
                times = {}
                for n in num_threads:
                    backend.set_num_threads(n)
                    run(n)
                    best = np.inf
                    for _ in range(repeats):
                        start = time.perf_counter()
                        run(n)
                        best = min(best, time.perf_counter() - start)
                    times[n] = best
                results[case] = times
                if verbose:
                    speedup = times[num_threads[0]] / times[num_threads[-1]]
                    line = f"{case:22s}" + "".join(f"{times[n]:12.3f}s" for n in num_threads)
                    print(line + f"{speedup:9.2f}x", flush=True)
    finally:
        backend.set_num_threads(threads_before)

    return results


__all__ = ["CASES", "benchmark_threads"]
