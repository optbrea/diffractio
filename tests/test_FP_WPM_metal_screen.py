"""B112: FP_WPM and BWPM lit the geometrical shadow of a metallic screen (n = 0.01 + 50j).

Since B103, a plane wave evanescent in the medium of a pixel (k_perp > Re(n1) k0) is not transmitted as a
propagating wave. In a metal Re(n1) ~ 0, so at the exit plane of the screen every propagating wave was removed
except a narrow band around k_perp = 0: the pixels behind the screen got the mean value of the whole plane
(the lit part) multiplied by t ~ 2, a uniform bright field (|E|^2 ~ 1.45 where the theory gives ~0.01).
The rule of B103 is only for dielectrics, Re(n1) > Im(n1).
"""

import warnings

import numpy as np
import pytest

from diffractio import Diffractio, um

wavelength = 1 * um
n_metal = 0.01 + 50j


def _shadow_XZ(method, pol):
    x = np.linspace(-60 * um, 30 * um, 1536)
    z = np.linspace(0, 40 * um, 800)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    m = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    m.incident_field(u0)
    m.square(r0=(20 * um, 10.25 * um), size=(40 * um, 0.5 * um), refractive_index=n_metal)

    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex = u0.u if pol == "TM" else np.zeros_like(u0.u)
    E0.Ey = u0.u if pol == "TE" else np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.refractive_index_from_scalarXZ(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(E, method)(absorbing_edges=True, verbose=False)

    iz = np.argmin(np.abs(z - 35 * um))
    lit = (x > -35 * um) & (x < -25 * um)
    shadow = (x > 5 * um) & (x < 10 * um)
    I = np.abs(E.Ex[iz]) ** 2 + np.abs(E.Ey[iz]) ** 2
    return I[shadow].mean() / I[lit].mean()


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
@pytest.mark.parametrize("pol", ["TE", "TM"])
def test_metal_screen_shadow_XZ(method, pol):
    # Fresnel integrals at z - z_screen = 24.5 um, x = 5..10 um: 0.012
    assert _shadow_XZ(method, pol) < 0.03


def test_metal_screen_shadow_XYZ():
    x = np.linspace(-30 * um, 15 * um, 256)
    y = np.linspace(-4 * um, 4 * um, 8)
    z = np.linspace(0, 20 * um, 200)
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.plane_wave()
    m = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    m.n = np.ones_like(m.n)
    X = m.X if hasattr(m, "X") else np.meshgrid(x, y, z, indexing="xy")[0]
    Z = m.Z if hasattr(m, "Z") else np.meshgrid(x, y, z, indexing="xy")[2]
    m.n[(X > 0) & (Z > 5 * um) & (Z < 5.5 * um)] = n_metal

    E0 = Diffractio("vector", "field", x=x, y=y, wavelength=wavelength)
    E0.Ex = np.zeros_like(u0.u)
    E0.Ey = u0.u
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.refractive_index_from_scalarXYZ(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        E.FP_WPM(absorbing_edges=True, verbose=False)

    I = np.abs(E.Ex) ** 2 + np.abs(E.Ey) ** 2
    iz = np.argmin(np.abs(z - 18 * um))
    plane = I[..., iz] if I.shape[-1] == len(z) else I[iz]
    profile = plane.mean(axis=0) if plane.shape[-1] == len(x) else plane.mean(axis=1)
    lit = (x > -20 * um) & (x < -12 * um)
    shadow = (x > 5 * um) & (x < 8 * um)
    assert profile[shadow].mean() / profile[lit].mean() < 0.03
