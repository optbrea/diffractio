"""Encircled energy: fraction of the power of a beam inside a circle (XY), a slit (X) or a square (XY).

Exact references:
- Gaussian beam I = exp(-2 r^2 / w^2): EE = 1 - exp(-2 r^2 / w^2), and 86.5 % at r = w.
- Airy pattern I = (2 J1(v) / v)^2, v = a r: EE = 1 - J0(v)^2 - J1(v)^2 (Rayleigh), 83.8 % at the first zero.
- Slit I = (sin(v) / v)^2, v = a x: EE = (2/pi) (Si(2v) - sin(v)^2 / v).
"""

import numpy as np
import pytest
from scipy.special import j0, j1, jn_zeros, sici

from diffractio import mm, um
from diffractio.diffractio import Diffractio

wavelength = 0.5 * um


def field_X(x, intensity):
    u = Diffractio("scalar", "field", x=x, wavelength=wavelength)
    u.u = np.sqrt(intensity).astype(complex)
    return u


def field_XY(x, y, intensity):
    u = Diffractio("scalar", "field", x=x, y=y, wavelength=wavelength)
    u.u = np.sqrt(intensity).astype(complex)
    return u


def test_X_slit():
    a = 2.0 / um
    x = np.linspace(-500 * um, 500 * um, 200001)
    v = a * x
    u = field_X(x, np.sinc(v / np.pi) ** 2)
    radii = np.array([0.5, 1, 1.57, 3, 6]) * um
    r, EE = u.encircled_energy(radii, r0=0, power=np.pi / a)
    vr = a * r
    expected = (2 / np.pi) * (sici(2 * vr)[0] - np.sin(vr) ** 2 / vr)
    np.testing.assert_allclose(EE, expected, atol=2e-4)


def test_XY_gauss():
    w = 5 * um
    x = np.linspace(-25 * um, 25 * um, 501)
    u = field_XY(x, x, np.exp(-2 * (x[None, :] ** 2 + x[:, None] ** 2) / w**2))
    radii = np.array([1, 2.5, 5, 7.5]) * um
    _, EE = u.encircled_energy(radii, r0=(0, 0))
    np.testing.assert_allclose(EE, 1 - np.exp(-2 * radii**2 / w**2), atol=3e-3)
    assert u.radius_encircled_energy(1 - np.exp(-2), r0=(0, 0)) == pytest.approx(w, rel=5e-3)


def test_XY_airy():
    a = 1.0 / um
    x = np.linspace(-60 * um, 60 * um, 1201)
    R = np.sqrt(x[None, :] ** 2 + x[:, None] ** 2)
    v = np.where(R == 0, 1e-12, a * R)
    u = field_XY(x, x, (2 * j1(v) / v) ** 2)
    power = 4 * np.pi / a**2  # integral of (2 J1(v) / v)^2 over the plane
    first_zero = jn_zeros(1, 1)[0] / a
    radii = np.array([1, 2, first_zero / um, 6]) * um  # 10 pixels or more per radius
    _, EE = u.encircled_energy(radii, r0=(0, 0), power=power)
    expected = 1 - j0(a * radii) ** 2 - j1(a * radii) ** 2
    np.testing.assert_allclose(EE, expected, atol=4e-3)
    assert EE[2] == pytest.approx(0.838, abs=4e-3)


def test_XY_square():
    """Ensquared energy of a Gaussian beam: (erf(sqrt(2) h / w))^2 for half side h."""
    from scipy.special import erf

    w = 5 * um
    x = np.linspace(-25 * um, 25 * um, 501)
    u = field_XY(x, x, np.exp(-2 * (x[None, :] ** 2 + x[:, None] ** 2) / w**2))
    half_sides = np.array([1, 2.5, 5]) * um
    _, EE = u.encircled_energy(half_sides, r0=(0, 0), shape="square")
    np.testing.assert_allclose(EE, erf(np.sqrt(2) * half_sides / w) ** 2, atol=3e-3)


def test_centroid_and_max():
    """By default the center is the centroid of the intensity; r0='max' is the maximum."""
    w = 3 * um
    x = np.linspace(-25 * um, 25 * um, 501)
    X, Y = np.meshgrid(x, x)
    u = field_XY(x, x, np.exp(-2 * ((X - 4 * um) ** 2 + (Y + 2 * um) ** 2) / w**2))
    radius = 1 - np.exp(-2)
    assert u.radius_encircled_energy(radius) == pytest.approx(w, rel=5e-3)
    assert u.radius_encircled_energy(radius, r0="max") == pytest.approx(w, rel=5e-3)


def test_power_from_field():
    """power can be a field (the pupil, before focusing): its total power."""
    x = np.linspace(-0.5 * mm, 0.5 * mm, 1024)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    t0 = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t0.lens(x0=0, radius=0.5 * mm, focal=25 * mm)
    u1 = t0 * u0
    xout = np.linspace(-20 * um, 20 * um, 401)
    focus = u1.CZT(z=25 * mm, xout=xout, verbose=False)
    a = 2 * np.pi / wavelength * 0.5 * mm / (25 * mm)
    r = np.array([3, 8, 15]) * um
    expected = (2 / np.pi) * (sici(2 * a * r)[0] - np.sin(a * r) ** 2 / (a * r))
    _, EE = focus.encircled_energy(r, r0=0, power=u1)
    np.testing.assert_allclose(EE, expected, atol=5e-3)
    _, EE_window = focus.encircled_energy(r, r0=0)
    assert EE_window[-1] > expected[-1] + 0.03  # normalized with the window it is overestimated


def test_radius_fractions_array():
    w = 5 * um
    x = np.linspace(-25 * um, 25 * um, 501)
    u = field_XY(x, x, np.exp(-2 * (x[None, :] ** 2 + x[:, None] ** 2) / w**2))
    fractions = np.array([0.25, 0.5, 0.9])
    expected = w * np.sqrt(-np.log(1 - fractions) / 2)
    np.testing.assert_allclose(u.radius_encircled_energy(fractions, r0=(0, 0)), expected, rtol=5e-3)


def test_XZ_per_plane():
    """XZ: one curve per plane z; a Gaussian beam of width w(z) gives radius(86.5 %) = w(z)/... in 1D."""
    from scipy.special import erf

    x = np.linspace(-40 * um, 40 * um, 1601)
    z = np.array([0, 1, 2]) * um
    widths = np.array([3, 4, 6]) * um
    u = Diffractio("scalar", "field", x=x, z=z, wavelength=wavelength)
    u.u = np.exp(-(x[None, :] ** 2) / widths[:, None] ** 2).astype(complex)  # I = exp(-2 x^2 / w^2)
    radii = np.array([1, 3, 6]) * um
    _, EE = u.encircled_energy(radii, r0=0)
    assert EE.shape == (len(z), len(radii))
    np.testing.assert_allclose(EE, erf(np.sqrt(2) * radii[None, :] / widths[:, None]), atol=2e-3)
    np.testing.assert_allclose(u.radius_encircled_energy(erf(np.sqrt(2)), r0=0), widths, rtol=5e-3)


def test_XYZ_per_plane():
    x = np.linspace(-20 * um, 20 * um, 201)
    z = np.array([0, 1]) * um
    widths = np.array([3, 5]) * um
    u = Diffractio("scalar", "field", x=x, y=x, z=z, wavelength=wavelength)
    R2 = u.X**2 + u.Y**2
    u.u = np.exp(-R2 / widths[None, None, :] ** 2).astype(complex)
    np.testing.assert_allclose(u.radius_encircled_energy(1 - np.exp(-2), r0=(0, 0)), widths, rtol=1e-2)


@pytest.mark.parametrize("frame", ["X", "XY"])
def test_vector_uses_E2(frame):
    """Vector fields: |Ex|^2 + |Ey|^2 + |Ez|^2."""
    w = 5 * um
    x = np.linspace(-25 * um, 25 * um, 201)
    if frame == "X":
        E = Diffractio("vector", "field", x=x, wavelength=wavelength)
        g = np.exp(-(x**2) / w**2)
        r0 = 0
    else:
        E = Diffractio("vector", "field", x=x, y=x, wavelength=wavelength)
        g = np.exp(-(E.X**2 + E.Y**2) / w**2)
        r0 = (0, 0)
    E.Ex, E.Ey = 0.6 * g, 0.8j * g
    u = Diffractio("scalar", "field", x=x, wavelength=wavelength) if frame == "X" else None
    if frame == "X":
        u.u = g
    else:
        u = Diffractio("scalar", "field", x=x, y=x, wavelength=wavelength)
        u.u = g
    np.testing.assert_allclose(E.encircled_energy(r0=r0)[1], u.encircled_energy(r0=r0)[1], atol=1e-12)


def test_bad_shape():
    x = np.linspace(-5 * um, 5 * um, 11)
    u = field_XY(x, x, np.ones((11, 11)))
    with pytest.raises(ValueError):
        u.encircled_energy(shape="triangle")
