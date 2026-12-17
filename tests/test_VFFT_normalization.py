# !/usr/bin/env python3

"""Normalization of Vector_field_XY.VFFT and IVFFT (B168).

The field at the focal plane is E_f(x_f) = -i / (wavelength f) sum E_0(x) exp(-i k x x_f / f) dx dy (Debye, in the
coordinates of the lens). VFFT used the factor sin(theta_max)**2 / (wavelength f) of Jahn and Bokor (2010), written
for coordinates normalized with the radius of the pupil, without dx dy: the intensities depended on the grid and
were about 1e-12 for usual lenses. With a small numerical aperture the peak is the one of Airy,
(pi a**2 / (wavelength f))**2 for E = 1 at the lens.
"""

import numpy as np
import pytest

from diffractio import Diffractio, mm, um

wavelength = 0.6328 * um
radius, focal = 1 * mm, 50 * mm
I_airy = (np.pi * radius**2 / (wavelength * focal)) ** 2


def lens_field(num_points: int, size: float):
    x = np.linspace(-size / 2, size / 2, num_points)
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.plane_wave()
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u=u, v=(1, 0))
    return E


@pytest.mark.parametrize("num_points, size", [(512, 4 * mm), (1024, 4 * mm), (512, 8 * mm)])
def test_VFFT_peak_is_Airy(num_points, size):
    E_focus = lens_field(num_points, size).VFFT(radius=radius, focal=focal, new_field=True)
    intensity = np.abs(E_focus.Ex) ** 2 + np.abs(E_focus.Ey) ** 2 + np.abs(E_focus.Ez) ** 2
    assert intensity.max() == pytest.approx(I_airy, rel=0.02)


def test_IVFFT_after_VFFT_gives_the_field():
    E = lens_field(256, 4 * mm)
    E_focus = E.VFFT(radius=radius, focal=focal, new_field=True)
    E_back = E_focus.IVFFT(radius=radius, focal=focal, new_field=True)
    inside = np.sqrt(E.X**2 + E.Y**2) < 0.9 * radius
    assert np.allclose(E_back.Ex[inside], E.Ex[inside], atol=1e-8)
