"""BWPM with a Gaussian beam near the Brewster angle (B162, point 2).

A Gaussian beam (w0 = 6 um) at 65 degrees on glass (n = 1.5) gave R_TM = 0.0163, which seemed wrong against
0.0148 from Fresnel averaged over the spectrum of the beam. BWPM is right: the average must weight each plane
wave with its flux along z, |Ex|^2 / cos(theta) in TM (|E|^2 = |Ex|^2 / cos^2 and the flux has cos), and
|Ey|^2 cos(theta) in TE. Near Brewster |r_TM|^2 changes fast with the angle, so the weight matters (0.0163
against 0.0130 at the central angle); in TE it hardly matters.
"""

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio
from diffractio.utils_optics import fresnel_equations_kx

wavelength = 0.6328 * um
n2 = 1.5
theta = 65 * degrees
N = 2048
L = 150 * um
x = -L / 2 + L / N * np.arange(N)
z_interface = 10 * um
z = np.linspace(0, 12 * um, 241)


@pytest.mark.parametrize("polarization", ["TM", "TE"])
def test_reflectance_of_a_gaussian_beam(polarization):
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=-z_interface * np.tan(theta), w0=6 * um, z0=0, theta=theta)  # it reaches x = 0
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex = u0.u if polarization == "TM" else np.zeros_like(u0.u)
    E0.Ey = u0.u if polarization == "TE" else np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.n[z > z_interface, :] = n2
    back = E.BWPM(absorbing_edges=True, verbose=False)

    k = 2 * np.pi / wavelength
    kx = 2 * np.pi * np.fft.fftfreq(N, L / N)
    propagating = np.abs(kx) < k
    kx = kx[propagating]
    cos = np.sqrt(1 - (kx / k) ** 2)
    _, _, r_TM, r_TE = fresnel_equations_kx(kx, wavelength, 1.0, n2, [0, 0, 1, 1], has_draw=False)
    r, weight = (r_TM, 1 / cos) if polarization == "TM" else (r_TE, cos)

    j = np.argmin(np.abs(z - z_interface / 2))
    component = (lambda F: F.Ex) if polarization == "TM" else (lambda F: F.Ey)
    incident = np.abs(np.fft.fft(component(E0))[propagating]) ** 2 * weight
    reflected = np.abs(np.fft.fft(component(back)[j])[propagating]) ** 2 * weight
    R_simulated = reflected.sum() / incident.sum()
    R_fresnel = (np.abs(r) ** 2 * incident).sum() / incident.sum()
    assert R_simulated == pytest.approx(R_fresnel, rel=0.001)
    if polarization == "TM":
        assert R_fresnel == pytest.approx(0.0163, abs=0.0003)
