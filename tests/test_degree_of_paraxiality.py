"""Degree of paraxiality of a field.

kind='flux' (El Gawhary and Severini, Opt. Lett. 33, 1360, 2008): P = int Sz / int (c/n) <u>, the mean cosine of
the plane waves weighted with their energy (the evanescent ones count with cosine 0).
kind='energy' (Wang and Li, Phys. Lett. A 376, 1714, 2012): P = (W_t - W_z) / W_t = 2 <cos^2> / (1 + <cos^2>),
with the energies of the transverse and longitudinal components of E and H.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

wavelength = 1 * um
k0 = 2 * np.pi / wavelength
L = 60 * um
N = 1024
x = -L / 2 + L / N * np.arange(N)  # periodic grid: plane waves of the FFT grid are exact
theta = np.arcsin(15 * wavelength / L)  # about 14.5 degrees


def P_plane_wave(cos, kind):
    return cos if kind == "flux" else 2 * cos**2 / (1 + cos**2)


@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_scalar_X_plane_wave(kind):
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave(theta=theta)
    assert u.degree_of_paraxiality(kind) == pytest.approx(P_plane_wave(np.cos(theta), kind), rel=1e-10)


@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_scalar_X_normal_plane_wave_is_paraxial(kind):
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave()
    assert u.degree_of_paraxiality(kind) == pytest.approx(1, rel=1e-12)


@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_scalar_X_plane_wave_in_glass(kind):
    """In a medium the angle is that of the wave in the medium: kx = n k0 sin(theta_n)."""
    n = 1.5
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength, n_background=n)
    u.u = np.exp(1j * k0 * np.sin(theta) * x)  # kx of the bin 15, the same as in air
    cos = np.sqrt(1 - (np.sin(theta) / n) ** 2)
    assert u.degree_of_paraxiality(kind) == pytest.approx(P_plane_wave(cos, kind), rel=1e-10)


@pytest.mark.parametrize("w0", [2 * um, 0.5 * um, 0.3 * um])
def test_scalar_X_gauss_beam(w0):
    """|A(kx)|^2 = exp(-kx^2 w0^2 / 2): P_flux from the integral of the spectrum."""
    xs = np.linspace(-60 * um, 60 * um, 8192)
    u = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u.gauss_beam(x0=0, w0=w0, z0=0)

    def spectrum(kx):
        return np.exp(-(kx**2) * w0**2 / 2)

    numerator = quad(lambda kx: spectrum(kx) * np.sqrt(1 - (kx / k0) ** 2), -k0, k0)[0]
    denominator = np.sqrt(2 * np.pi) / w0  # integral of the spectrum over every kx (evanescent included)
    assert u.degree_of_paraxiality("flux") == pytest.approx(numerator / denominator, rel=1e-4)


@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_scalar_XY_plane_wave(kind):
    xs = -L / 2 + L / 128 * np.arange(128)
    u = Diffractio("scalar", "source", x=xs, y=xs, wavelength=wavelength)
    kx, ky = 2 * np.pi * 15 / L, 2 * np.pi * 8 / L  # bins of the FFT grid
    u.u = np.exp(1j * (kx * u.X + ky * u.Y))
    sin2 = (kx**2 + ky**2) / k0**2
    assert u.degree_of_paraxiality(kind) == pytest.approx(P_plane_wave(np.sqrt(1 - sin2), kind), rel=1e-10)


@pytest.mark.parametrize("polarization", ["x", "y"])
@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_vector_X_plane_wave(polarization, kind):
    """TE and TM plane waves: the same P, cos(theta) (for TM, Ez comes from the transversality)."""
    E = Diffractio("vector", "field", x=x, wavelength=wavelength)
    wave = np.exp(1j * k0 * np.sin(theta) * x)
    E.Ex = wave if polarization == "x" else np.zeros_like(wave)
    E.Ey = wave if polarization == "y" else np.zeros_like(wave)
    assert E.degree_of_paraxiality(kind) == pytest.approx(P_plane_wave(np.cos(theta), kind), rel=1e-10)


def test_vector_X_TM_less_paraxial_than_TE():
    """With the same transverse profile, a narrow TM beam has a large Ez: it is less paraxial than TE."""
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=0, w0=0.4 * um, z0=0)
    TM = Diffractio("vector", "field", x=x, wavelength=wavelength)
    TM.Ex, TM.Ey = u.u, np.zeros_like(u.u)
    TE = Diffractio("vector", "field", x=x, wavelength=wavelength)
    TE.Ex, TE.Ey = np.zeros_like(u.u), u.u
    assert TE.degree_of_paraxiality() == pytest.approx(u.degree_of_paraxiality(), rel=1e-12)
    assert TM.degree_of_paraxiality() < TE.degree_of_paraxiality() - 0.1


@pytest.mark.parametrize("polarization", ["x", "y"])
@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_vector_XZ_agrees_with_spectrum(polarization, kind):
    """In free space P(z) from the fields (FPWPM) is constant and equal to that of the incident spectrum."""
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=0, w0=0.6 * um, z0=0)
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex = u.u if polarization == "x" else np.zeros_like(u.u)
    E0.Ey = u.u if polarization == "y" else np.zeros_like(u.u)
    z = np.linspace(0, 10 * um, 51)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.FP_WPM(absorbing_edges=False, verbose=False)
    P = E.degree_of_paraxiality(kind)
    assert P.shape == z.shape
    far = z > 5 * um  # the evanescent waves have decayed
    np.testing.assert_allclose(P[far], E0.degree_of_paraxiality(kind, evanescent=False), rtol=2e-3)


@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_vector_XZ_plane_wave_in_glass(kind):
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex = np.exp(1j * k0 * np.sin(theta) * x)
    E0.Ey = np.zeros_like(E0.Ex)
    z = np.linspace(0, 4 * um, 21)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength, n_background=1.5)
    E.incident_field(E0)
    E.FP_WPM(absorbing_edges=False, verbose=False)
    cos = np.sqrt(1 - (np.sin(theta) / 1.5) ** 2)
    np.testing.assert_allclose(E.degree_of_paraxiality(kind)[1:], P_plane_wave(cos, kind), rtol=1e-6)


def test_bad_kind():
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave()
    with pytest.raises(ValueError):
        u.degree_of_paraxiality("other")


@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_vector_XY_plane_wave(kind):
    xs = -L / 2 + L / 128 * np.arange(128)
    E = Diffractio("vector", "field", x=xs, y=xs, wavelength=wavelength)
    kx, ky = 2 * np.pi * 15 / L, 2 * np.pi * 8 / L
    wave = np.exp(1j * (kx * E.X + ky * E.Y))
    E.Ex, E.Ey = 0.6 * wave, 0.8j * wave
    cos = np.sqrt(1 - (kx**2 + ky**2) / k0**2)
    assert E.degree_of_paraxiality(kind) == pytest.approx(P_plane_wave(cos, kind), rel=1e-10)


@pytest.mark.parametrize("kind", ["flux", "energy"])
def test_vector_XYZ_agrees_with_spectrum(kind):
    xs = np.linspace(-15 * um, 15 * um, 128)
    u = Diffractio("scalar", "source", x=xs, y=xs, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=(0.8 * um, 0.8 * um), z0=0)
    E0 = Diffractio("vector", "field", x=xs, y=xs, wavelength=wavelength)
    E0.Ex, E0.Ey = u.u, np.zeros_like(u.u)
    z = np.linspace(0, 6 * um, 13)
    E = Diffractio("vector", "field", x=xs, y=xs, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.FP_WPM(absorbing_edges=False, verbose=False)
    P = E.degree_of_paraxiality(kind)
    assert P.shape == z.shape
    np.testing.assert_allclose(P[z > 3 * um], E0.degree_of_paraxiality(kind, evanescent=False), rtol=5e-3)
