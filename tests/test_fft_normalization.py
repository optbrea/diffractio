# !/usr/bin/env python3

"""Normalization of fft and ifft of Scalar_field_X and Scalar_field_XY with z (focal of a lens).

With z, fft gives the field at the focal plane of a lens of focal z (Fraunhofer):

    X:  u_f(x_f) = 1 / sqrt(i wavelength z) sum u(x) exp(-i k x x_f / z) dx
    XY: u_f(x_f, y_f) = 1 / (i wavelength z) sum u(x, y) exp(-i k (x x_f + y y_f) / z) dx dy

so the values do not depend on the grid and the power is kept (sum |u_f|^2 dx_f = sum |u|^2 dx). Before, fft
returned the sum of the FFT without the factor. Without z, fft is the discrete Fourier transform, as before.
"""

import numpy as np
import pytest

from diffractio import Diffractio, mm, um

wavelength = 0.6328 * um
focal = 50 * mm
radius = 0.5 * mm


@pytest.mark.parametrize("num_points, size", [(1024, 4 * mm), (4096, 4 * mm), (1024, 8 * mm)])
def test_fft_X_slit_peak(num_points, size):
    """Slit of width 2 a: u_f(0) = 2 a / sqrt(i wavelength f)."""
    x = np.linspace(-size / 2, size / 2, num_points)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.slit(x0=0, size=2 * radius)
    u_f = t.fft(z=focal, new_field=True)
    width = np.sum(np.abs(t.u) ** 2) * (x[1] - x[0])  # the slit sampled in the grid, about 2 a
    assert (np.abs(u_f.u) ** 2).max() == pytest.approx(width**2 / (wavelength * focal), rel=1e-6)


@pytest.mark.parametrize("num_points, size", [(256, 4 * mm), (512, 4 * mm), (256, 8 * mm)])
def test_fft_XY_circle_peak_is_Airy(num_points, size):
    x = np.linspace(-size / 2, size / 2, num_points)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.circle(r0=(0, 0), radius=radius)
    u_f = t.fft(z=focal, new_field=True)
    area = np.sum(np.abs(t.u) ** 2) * (x[1] - x[0]) ** 2  # the circle sampled in the grid, about pi a**2
    assert (np.abs(u_f.u) ** 2).max() == pytest.approx((area / (wavelength * focal)) ** 2, rel=1e-6)
    assert area == pytest.approx(np.pi * radius**2, rel=0.05)


def test_fft_X_keeps_power():
    x = np.linspace(-2 * mm, 2 * mm, 1024)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.slit(x0=0.2 * mm, size=0.6 * mm)
    u_f = t.fft(z=focal, new_field=True)
    power = np.sum(np.abs(t.u) ** 2) * (x[1] - x[0])
    power_f = np.sum(np.abs(u_f.u) ** 2) * (u_f.x[1] - u_f.x[0])
    assert power_f == pytest.approx(power, rel=1e-10)


def test_fft_XY_keeps_power():
    x = np.linspace(-2 * mm, 2 * mm, 256)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.square(r0=(0.2 * mm, -0.1 * mm), size=0.8 * mm)
    u_f = t.fft(z=focal, new_field=True)
    power = np.sum(np.abs(t.u) ** 2) * (x[1] - x[0]) ** 2
    power_f = np.sum(np.abs(u_f.u) ** 2) * (u_f.x[1] - u_f.x[0]) * (u_f.y[1] - u_f.y[0])
    assert power_f == pytest.approx(power, rel=1e-10)


def test_ifft_after_fft_gives_the_field():
    x = np.linspace(-2 * mm, 2 * mm, 256)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.square(r0=(0.2 * mm, -0.1 * mm), size=0.8 * mm)
    back = t.fft(z=focal, new_field=True).ifft(z=focal, new_field=True)
    assert np.allclose(back.u, t.u, atol=1e-10)
    # the same step (the origin of the centred transform is the pixel N//2, see fft_axis)
    assert back.x[1] - back.x[0] == pytest.approx(t.x[1] - t.x[0], rel=1e-12)

    t1 = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t1.slit(x0=0.2 * mm, size=0.6 * mm)
    back1 = t1.fft(z=focal, new_field=True).ifft(z=focal, new_field=True)
    assert np.allclose(back1.u, t1.u, atol=1e-10)


def test_fft_without_z_is_the_DFT():
    x = np.linspace(-2 * mm, 2 * mm, 256)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.slit(x0=0, size=0.6 * mm)
    expected = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(t.u)))
    assert np.allclose(t.fft(new_field=True).u, expected)

    t2 = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t2.square(r0=(0, 0), size=0.8 * mm)
    expected2 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(t2.u)))
    assert np.allclose(t2.fft(z=0, new_field=True).u, expected2)
    assert np.allclose(t2.fft(z=None, new_field=True).u, expected2)
