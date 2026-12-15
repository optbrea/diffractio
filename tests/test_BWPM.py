"""BWPM (Wende et al., Opt. Express 31, 28874, 2023) with a plane wave on a half space n = 1.5.

B84: the reflection matrix used the Gamma of the transmission (|r| ~ 0.35 instead of 0.2) and its 0/0 at
kx = 0 was replaced by 0 (no reflection at normal incidence); the reflected field was propagated by
exp(i kz_s dz) and stored one plane further (Table 1: P = 1); and when it was turned back to the global
coordinates Ey, Hz changed sign and Hx did not (a mirror z -> -z changes Ez, Hx and Hy).
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_optics import fresnel_equations_kx

wavelength = 0.6328 * um
n2 = 1.5
L = 40 * um
xs = -L / 2 + L / 64 * np.arange(64)
zs = np.linspace(0, 10 * um, 401)
z_interface = 5 * um
before = (zs > 1 * um) & (zs < 4 * um)


def half_space(theta=0.0, polarization="x"):
    """BWPM of a plane wave of the FFT grid on a half space n2 for z > z_interface."""
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.plane_wave(theta=theta)
    E0 = Diffractio("vector", "field", x=xs, wavelength=wavelength)
    E0.Ex = u0.u if polarization == "x" else np.zeros_like(u0.u)
    E0.Ey = u0.u if polarization == "y" else np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=xs, z=zs, wavelength=wavelength)
    E.incident_field(E0)
    E.n[zs > z_interface, :] = n2
    back = E.BWPM(absorbing_edges=False, verbose=False)
    return E, back


@pytest.mark.parametrize("polarization", ["x", "y"])
def test_standing_wave_normal_incidence(polarization):
    """|E| oscillates between 1 - |r| and 1 + |r| before the interface, for TM and TE."""
    E, _ = half_space(0, polarization)
    field = np.abs((E.Ex if polarization == "x" else E.Ey)[before, 32])
    r = (1 - n2) / (1 + n2)
    np.testing.assert_allclose(field.max(), 1 + abs(r), atol=0.01)
    np.testing.assert_allclose(field.min(), 1 - abs(r), atol=0.01)


def test_TE_and_TM_same_standing_wave():
    """At normal incidence TE and TM are the same: the reflected Ey must not change its sign."""
    Ex, _ = half_space(0, "x")
    Ey, _ = half_space(0, "y")
    np.testing.assert_allclose(np.abs(Ex.Ex[before, 32]), np.abs(Ey.Ey[before, 32]), atol=1e-6)


def test_H_in_antiphase_with_E():
    """In the standing wave |H| is maximum where |E| is minimum (H of the reflected wave changes sign)."""
    E, _ = half_space(0, "x")
    e = np.abs(E.Ex[before, 32]) ** 2
    h = np.abs(E.Hy[before, 32]) ** 2
    assert np.corrcoef(e, h)[0, 1] < -0.95


@pytest.mark.parametrize("polarization", ["x", "y"])
def test_reflected_amplitude_oblique(polarization):
    """The reflected transverse component is |r_TM| |Ex| (TM) or |r_TE| |Ey| (TE) at the angle of the wave."""
    theta = np.arcsin(6 * wavelength / L)  # plane wave of the FFT grid, about 5.4 degrees
    _, back = half_space(theta, polarization)
    kx = np.array([2 * np.pi / wavelength * np.sin(theta)])
    _, _, r_TM, r_TE = fresnel_equations_kx(kx, wavelength, 1.0, n2, [0, 0, 1, 1], has_draw=False)
    r = r_TM[0] if polarization == "x" else r_TE[0]
    reflected = np.abs((back.Ex if polarization == "x" else back.Ey)[before, :])
    np.testing.assert_allclose(reflected, np.abs(r), rtol=0.01)


def test_reflected_field_starts_at_interface():
    """The reflected field exists only before the interface (it is stored where it is generated)."""
    _, back = half_space(0, "x")
    after = zs > z_interface + 0.1 * um
    assert np.abs(back.Ex[after, :]).max() < 1e-6
    assert np.abs(back.Ex[(zs < z_interface) & (zs > z_interface - 0.1 * um), 32]).min() > 0.15


@pytest.mark.parametrize("polarization", ["x", "y"])
def test_reflected_phase_at_interface(polarization):
    """The step from z[j - 1] to z[j] crosses the interface just after z[j - 1]: before it the field is
    exp(ikz) + r exp(-ik(z - 2 z[j - 1])), without a residual phase (it was about 2 k dz)."""
    E, _ = half_space(0, polarization)
    field = (E.Ex if polarization == "x" else E.Ey)[before, 32]
    k = 2 * np.pi / wavelength
    z = zs[before]
    (A, B), *_ = np.linalg.lstsq(np.c_[np.exp(1j * k * z), np.exp(-1j * k * z)], field, rcond=None)
    z_last_air = zs[np.argmax(zs > z_interface) - 1]
    r = (1 - n2) / (1 + n2)
    np.testing.assert_allclose(B / A, r * np.exp(2j * k * z_last_air), atol=1e-3)
