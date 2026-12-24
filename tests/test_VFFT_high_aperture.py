# !/usr/bin/env python3

"""VFFT and IVFFT of Vector_field_XY with a high numerical aperture (B194).

The positions of VFFT at the focal plane are those of an aplanatic lens, where the light at the height r of the lens
goes to the focus with sin(theta) = r / focal, and NA = radius / focal. VFFT and IVFFT rotated the field an angle
theta = r / focal, and the factor of the solid angle used sin(theta_max) = radius / sqrt(radius**2 + focal**2): with
NA = 0.9 the maximum of |Ey|^2 was half of the correct one and that of |Ez|^2, 0.72 of it.

The reference is the integral of Richards and Wolf (1959) for light polarized along x, computed here with a
quadrature in theta.
"""

import warnings

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import jv

from diffractio import Diffractio, mm, um

wavelength = 0.6328 * um
radius = 1 * mm


def lens_field(num=1024, size=12 * mm, v=(1, 0)):
    x = (np.arange(num) - num // 2) * (size / num)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u=1, v=v)
    return E


def richards_wolf(x, y, focal, NA):
    """Ex, Ey, Ez at the focal plane of an aplanatic lens, for E = 1 along x at the lens."""
    k = 2 * np.pi / wavelength
    X, Y = np.meshgrid(x, y)
    r, phi = np.hypot(X, Y), np.arctan2(Y, X)
    theta = np.linspace(0, np.arcsin(NA), 1000)
    c, s = np.cos(theta), np.sin(theta)
    rs = np.linspace(0, r.max(), 500)

    def integral(g, order):
        values = trapezoid(np.sqrt(c) * s * g * jv(order, k * rs[:, None] * s), theta, axis=1)
        return np.interp(r, rs, values)

    I0, I1, I2 = integral(1 + c, 0), integral(s, 1), integral(1 - c, 2)
    factor = k * focal / 2
    return factor * (I0 + I2 * np.cos(2 * phi)), factor * I2 * np.sin(2 * phi), factor * 2 * I1 * np.cos(phi)


@pytest.mark.parametrize("NA", [0.5, 0.8, 0.9])
def test_VFFT_is_Richards_Wolf(NA):
    """The three components, with their absolute value (without normalization)."""
    focal = radius / NA
    F = lens_field().VFFT(radius=radius, focal=focal, new_field=True)
    ix = np.flatnonzero(np.abs(F.x) < 1.5 * um)
    window = np.ix_(ix, ix)
    reference = richards_wolf(F.x[ix], F.y[ix], focal, NA)
    for name, expected in zip(("Ex", "Ey", "Ez"), reference):
        field = np.abs(getattr(F, name)[window])
        error = np.abs(field - np.abs(expected)).max() / np.abs(expected).max()
        assert error < 0.03, f"{name}: {error:.3f}"


@pytest.mark.parametrize("NA", [0.5, 0.9])
def test_round_trip_high_NA(NA):
    """IVFFT is the inverse of VFFT, also with a high numerical aperture."""
    E = lens_field(num=256, size=4 * mm, v=(np.cos(0.5), 1j * np.sin(0.5)))
    F = E.VFFT(radius=radius, focal=radius / NA, new_field=True)
    B = F.IVFFT(radius=radius, focal=radius / NA, new_field=True)
    inside = np.hypot(E.X, E.Y) < 0.95 * radius
    for name in ("Ex", "Ey", "Ez"):
        np.testing.assert_allclose(getattr(B, name)[inside], getattr(E, name)[inside], atol=1e-9)


def test_radius_larger_than_focal():
    """NA = radius / focal > 1 does not exist: a warning, and only the light with r < focal is used."""
    E = lens_field(num=256, size=4 * mm)
    focal = 0.8 * mm
    with pytest.warns(UserWarning, match="NA"):
        F = E.VFFT(radius=radius, focal=focal, new_field=True)
    with pytest.warns(UserWarning, match="NA"):
        B = F.IVFFT(radius=radius, focal=focal, new_field=True)
    r = np.hypot(E.X, E.Y)
    assert np.all(np.isfinite(F.Ex)) and np.all(np.isfinite(B.Ex))
    np.testing.assert_allclose(B.Ex[r < 0.95 * focal], 1, atol=1e-9)
    assert np.abs(B.Ex[r >= focal]).max() == 0


def test_no_warning_with_NA_lower_than_1():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lens_field(num=128, size=4 * mm).VFFT(radius=radius, focal=2 * mm, new_field=True)
