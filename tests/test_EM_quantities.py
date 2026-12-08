"""Electromagnetic quantities of the vector fields (get_vector) with an analytic plane wave.

TM plane wave in a medium n, direction theta in the xz plane (SI units, complex phasors e^{-i w t}):
    E = (cos theta, 0, -sin theta) e^{i k r},   H = (0, n / Z0, 0) e^{i k r}
    <S> = 1/2 Re(E x H*) = n |E|^2 / (2 Z0) along k,   <u> = 1/4 (eps0 n^2 |E|^2 + mu0 |H|^2) = eps0 n^2 |E|^2 / 2
    <S> / <u> = c / n (velocity of the energy)

B76: energy_density used eps = n^2 mu0 and no 1/4.  B77: <S> without 1/2.
B78: instantaneous S was Re(E x H), not Re(E) x Re(H).  B79: energy_density2 with incoherent units.
B80: irradiance with an unknown mode.  B81: complex n gave a complex energy density.
B82: check_energy (label in mm, the curve of u not returned).
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

from scipy.constants import c as c_light
from scipy.constants import epsilon_0 as eps0
from scipy.constants import mu_0 as mu0

Z0 = np.sqrt(mu0 / eps0)  # ohms, impedance of free space

wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength
n = 1.5
theta = 20 * degrees
L = 40 * um
N = 512
x = -L / 2 + L / N * np.arange(N)
z = np.linspace(0, 2 * um, 5)


def plane_wave(n=n):
    """Vector_field_XZ with the TM plane wave in a homogeneous medium n."""
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    X, Zm = np.meshgrid(x, z)
    kx = n.real * k0 * np.sin(theta) if np.iscomplexobj(n) else n * k0 * np.sin(theta)
    kx = 2 * np.pi * np.round(kx * L / (2 * np.pi)) / L  # integer number of periods in x
    kz = np.sqrt((n * k0) ** 2 - kx**2)
    phase = np.exp(1j * (kx * X + kz * Zm))
    s, c = kx / (n * k0), kz / (n * k0)
    E.Ex, E.Ey, E.Ez = c * phase, 0 * phase, -s * phase
    E.Hx, E.Hy, E.Hz = 0 * phase, n / Z0 * phase, 0 * phase
    E.n = n * np.ones_like(X, dtype=complex)
    return E, np.real(s), np.real(c)


def test_poynting_averaged():
    """B77: <S> = 1/2 Re(E x H*) = n |E|^2 / (2 Z0) along k."""
    E, s, c = plane_wave()
    Sx, Sy, Sz = E.get("poynting_vector_averaged")
    S = n / (2 * Z0)
    np.testing.assert_allclose(Sx, S * s, rtol=1e-12)
    np.testing.assert_allclose(Sy, 0, atol=1e-15)
    np.testing.assert_allclose(Sz, S * c, rtol=1e-12)
    np.testing.assert_allclose(E.get("poynting_total"), S, rtol=1e-12)
    np.testing.assert_allclose(E.get("irradiance"), S, rtol=1e-12)


def test_poynting_instantaneous():
    """B78: S(t=0) = Re(E) x Re(H); its mean over whole periods is <S>."""
    E, s, c = plane_wave()
    Sx, Sy, Sz = E.get("poynting_vector")
    cos2 = np.real(E.Hy / (n / Z0)) ** 2
    np.testing.assert_allclose(Sz, n / Z0 * c * cos2, atol=1e-15)
    np.testing.assert_allclose(Sx, n / Z0 * s * cos2, atol=1e-15)
    np.testing.assert_allclose(Sz.mean(axis=1), n / (2 * Z0) * c, rtol=1e-10)


def test_energy_density():
    """B76: <u> = eps0 n^2 |E|^2 / 2, real, and <S> / <u> = c / n."""
    E, _, _ = plane_wave()
    U = E.get("energy_density")
    assert not np.iscomplexobj(U)
    np.testing.assert_allclose(U, eps0 * n**2 / 2, rtol=1e-12)
    S = E.get("poynting_total")
    np.testing.assert_allclose(S / U, c_light / n, rtol=1e-12)


def test_energy_density_absorbing_medium():
    """B81: with a complex n the energy density is real (Re(eps) for the electric part)."""
    n_c = 1.5 + 0.01j
    E, _, _ = plane_wave(n_c)
    U = E.get("energy_density")
    assert not np.iscomplexobj(U)
    E2 = np.abs(E.Ex) ** 2 + np.abs(E.Ey) ** 2 + np.abs(E.Ez) ** 2
    H2 = np.abs(E.Hx) ** 2 + np.abs(E.Hy) ** 2 + np.abs(E.Hz) ** 2
    np.testing.assert_allclose(U, 0.25 * (eps0 * np.real(n_c**2) * E2 + mu0 * H2), rtol=1e-12)


def test_unknown_kinds_raise():
    """B79, B80: energy_density2 is removed and an unknown kind or mode raises ValueError."""
    E, _, _ = plane_wave()
    with pytest.raises(ValueError):
        E.get("energy_density2")
    with pytest.raises(ValueError):
        E.get("irradiance", mode="wrong")


def test_irradiance_modes():
    E, s, c = plane_wave()
    S = n / (2 * Z0)
    np.testing.assert_allclose(E.get("irradiance", mode="Sz"), S * c, rtol=1e-12)
    np.testing.assert_allclose(E.get("irradiance", mode=(1, 0, 0)), S * s, rtol=1e-12)


def test_check_energy():
    """B82: in a homogeneous medium every curve is 1; the curve of u is returned; z in um."""
    E, _, _ = plane_wave()
    curves = E.check_energy(has_draw=True)
    assert len(curves) == 4
    for curve in (curves[0], curves[1], curves[3]):
        np.testing.assert_allclose(curve, 1, rtol=1e-10)
    assert "mu" in plt.gca().get_xlabel()
    plt.close("all")
