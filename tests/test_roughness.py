# !/usr/bin/env python3

"""Rough surfaces of utils_optics: roughness_1D and roughness_2D (B177).

roughness_2D returned an array (len(x), len(y)) instead of (len(y), len(x)), as the fields, so the masks of a
window that is not square failed (Scalar_mask_XY.roughness). Both functions convolved the noise with zeros out of
it and took the first points of the result: the standard deviation decreased near the left (and bottom) border,
down to 70 % of s, in a band about the correlation length. Now the window is taken in the center of the noise,
which has a margin of M points at each side.
"""

import numpy as np

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_optics import roughness_1D, roughness_2D


def correlation_length(h, axis, dx):
    """Distance where the autocorrelation falls to 1/e (C(r) = s**2 exp(-r**2 / t**2))."""
    h = h - h.mean()
    f = np.fft.fft(h, axis=axis)
    c = np.real(np.fft.ifft(np.abs(f) ** 2, axis=axis)).mean(axis=1 - axis)
    c = c / c[0]
    i = np.argmax(c < np.exp(-1))
    # linear interpolation between i - 1 and i
    return dx * (i - 1 + (c[i - 1] - np.exp(-1)) / (c[i - 1] - c[i]))


def test_roughness_2D_shape_not_square():
    x = np.linspace(-100 * um, 100 * um, 300)
    y = np.linspace(-50 * um, 50 * um, 120)
    h = roughness_2D(x, y, t=(10 * um, 5 * um), s=1 * um)
    assert h.shape == (len(y), len(x))

    mask = Diffractio("scalar", "mask", x=x, y=y, wavelength=0.6328 * um)
    mask.roughness(t=(10 * um, 5 * um), s=0.1 * um)
    assert mask.u.shape == (len(y), len(x))


def test_roughness_2D_std_uniform():
    np.random.seed(0)
    x = np.linspace(-100 * um, 100 * um, 160)
    y = np.linspace(-50 * um, 50 * um, 80)
    h = np.array([roughness_2D(x, y, t=15 * um, s=1 * um) for _ in range(300)])
    std_columns = h.std(axis=(0, 1))
    std_rows = h.std(axis=(0, 2))
    assert np.all(np.abs(std_columns - 1) < 0.1)
    assert np.all(np.abs(std_rows - 1) < 0.1)


def test_roughness_2D_correlation_lengths():
    np.random.seed(1)
    x = np.linspace(-200 * um, 200 * um, 512)
    y = np.linspace(-200 * um, 200 * um, 512)
    dx = x[1] - x[0]
    h = roughness_2D(x, y, t=(20 * um, 5 * um), s=1 * um)
    assert abs(correlation_length(h, axis=1, dx=dx) / (20 * um) - 1) < 0.15  # along x
    assert abs(correlation_length(h, axis=0, dx=dx) / (5 * um) - 1) < 0.15  # along y


def test_roughness_1D_std_uniform():
    np.random.seed(2)
    x = np.linspace(-100 * um, 100 * um, 400)
    h = np.array([roughness_1D(x, t=15 * um, s=1 * um) for _ in range(2000)])
    assert h.shape == (2000, len(x))
    assert np.all(np.abs(h.std(axis=0) - 1) < 0.06)
