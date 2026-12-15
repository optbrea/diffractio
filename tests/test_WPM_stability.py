"""WPM in structures of high contrast narrower than a few wavelengths (B74).

A glass rod (n = 1.5, 2 um wide) in air has a spurious mode of WPM at its boundaries, which grows along z.
The propagation methods warn when the power grows (sum |u|^2 for scalar fields, Poynting flux for vector
fields), and kappa (Schmidt et al. 2016) damps this mode.
"""

import warnings

import numpy as np
import pytest

from diffractio import um
from diffractio import Diffractio
from diffractio.utils_math import WPM_damping, warn_WPM_power

wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength
GROWS = "power grows"


def rod_xz(n_rod=1.5, width=2 * um, z_end=30 * um):
    x = np.arange(-8 * um, 8 * um, wavelength / 8)
    z = np.arange(0, 40 * um, wavelength / 10)
    X, Z = np.meshgrid(x, z)
    n = np.where((np.abs(X) < width / 2) & (Z > 2 * um) & (Z < z_end), n_rod, 1.0)
    return x, z, n


def scalar_xz(n_rod=1.5, width=2 * um, **kwargs):
    x, z, n = rod_xz(n_rod, width)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, z0=0, w0=1 * um)
    u = Diffractio("scalar", "field", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.n = n.astype(complex)
    u.WPM(absorbing_edges=True, **kwargs)
    return u, u0


def vector_xz(n_rod=1.5, width=2 * um, method="FP_WPM", **kwargs):
    x, z, n = rod_xz(n_rod, width)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, z0=0, w0=1 * um)
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex, E0.Ey = np.zeros_like(u0.u), u0.u
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.n = n.astype(complex)
    back = getattr(E, method)(absorbing_edges=True, **kwargs)
    return E, back


def no_power_warning(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(*args, **kwargs)
    messages = [str(w.message) for w in caught if GROWS in str(w.message)]
    assert messages == [], messages
    return result


def power_after_rod(u, u0):
    iz = np.argmin(np.abs(u.z - 35 * um))
    return np.sum(np.abs(u.u[iz]) ** 2) / np.sum(np.abs(u0.u) ** 2)


# helpers


def test_damping_band():
    kx = np.linspace(-2 * k0, 2 * k0, 401)
    n = np.array([1.0, 1.5])
    assert WPM_damping(kx, n, k0, 0.1, 0) == 1.0
    damping = WPM_damping(kx, n, k0, 0.1, 0.2)
    band = np.abs(np.abs(kx) / k0 - 1) < 0.15
    assert np.allclose(damping[band], np.exp(-0.2 * k0 * 0.1))
    assert np.all(damping[~band] == 1)


def test_warn_power():
    with pytest.warns(UserWarning, match=GROWS):
        assert warn_WPM_power(np.array([1, 1.2, 3]), 1, 0.1, "WPM") == pytest.approx(2)
    no_power_warning(warn_WPM_power, np.array([1, 0.9, 1.04]), 1, 0.05, "WPM")


# scalar


def test_scalar_XZ_narrow_rod_warns():
    with pytest.warns(UserWarning, match=GROWS):
        u, u0 = scalar_xz()
    assert power_after_rod(u, u0) > 1.5


@pytest.mark.parametrize("n_rod, width", [(1.5, 8 * um), (1.1, 2 * um)])
def test_scalar_XZ_stable_rod_no_warning(n_rod, width):
    u, u0 = no_power_warning(scalar_xz, n_rod, width)
    assert power_after_rod(u, u0) < 1.05


def test_scalar_XZ_kappa():
    u, u0 = no_power_warning(scalar_xz, kappa=0.2)
    assert power_after_rod(u, u0) < 1.05


def test_scalar_X_narrow_rod_warns():
    x, z, _ = rod_xz()

    def index(x, z, wavelength):
        X, Z = np.meshgrid(x, z)
        return np.squeeze(np.where((np.abs(X) < 1 * um) & (Z > 2 * um) & (Z < 30 * um), 1.5, 1.0))

    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, z0=0, w0=1 * um)
    with pytest.warns(UserWarning, match=GROWS):
        u0.WPM(index, z, absorbing_edges=True)
    no_power_warning(u0.WPM, index, z, absorbing_edges=True, kappa=0.2)


# vector


def flux(E, iz):
    return np.sum(np.real(E.Ex[iz] * np.conj(E.Hy[iz]) - E.Ey[iz] * np.conj(E.Hx[iz])))


def test_vector_XZ_FP_WPM_narrow_rod_warns():
    with pytest.warns(UserWarning, match=GROWS):
        E, _ = vector_xz()
    assert flux(E, np.argmin(np.abs(E.z - 35 * um))) > 1.5 * flux(E, 1)


def test_vector_XZ_FP_WPM_stable():
    E, _ = no_power_warning(vector_xz, 1.5, 8 * um)
    assert 0 < flux(E, np.argmin(np.abs(E.z - 35 * um))) < flux(E, 1)
    no_power_warning(vector_xz, kappa=0.2)


def test_vector_XZ_BWPM_narrow_rod_warns():
    with pytest.warns(UserWarning, match=GROWS):
        vector_xz(method="BWPM")
    no_power_warning(vector_xz, 1.5, 8 * um, method="BWPM")
    no_power_warning(vector_xz, method="BWPM", kappa=0.2)


def test_vector_XZ_oblique_plate_no_warning():
    """An oblique beam through a glass plate (refraction and Fresnel losses) does not warn."""
    x = np.linspace(-30 * um, 30 * um, 1024)
    z = np.linspace(0, 30 * um, 400)
    X, Z = np.meshgrid(x, z)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=-8 * um, z0=0, w0=4 * um, theta=50 * np.pi / 180)
    for Ex, Ey in ((u0.u, 0 * u0.u), (0 * u0.u, u0.u)):
        E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
        E0.Ex, E0.Ey = Ex, Ey
        for method in ("FP_WPM", "BWPM"):
            E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
            E.incident_field(E0)
            E.n = np.where((Z > 10 * um) & (Z < 20 * um), 1.5, 1.0).astype(complex)
            no_power_warning(getattr(E, method), absorbing_edges=True)


# 3D


def rod_xyz():
    x = np.arange(-4 * um, 4 * um, wavelength / 6)
    z = np.arange(0, 30 * um, wavelength / 8)
    X, Y, Z = np.meshgrid(x, x, z)
    n = np.where((X**2 + Y**2 < (1 * um) ** 2) & (Z > 2 * um) & (Z < 24 * um), 1.5, 1.0)
    return x, z, n.astype(complex)


def test_scalar_XYZ_narrow_rod_warns():
    x, z, n = rod_xyz()
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), z0=0, w0=1 * um)
    for kappa, warns in ((0, True), (0.2, False)):
        u = Diffractio("scalar", "field", x=x, y=x, z=z, wavelength=wavelength)
        u.incident_field(u0)
        u.n = n.copy()
        if warns:
            with pytest.warns(UserWarning, match=GROWS):
                u.WPM(absorbing_edges=True, kappa=kappa)
        else:
            no_power_warning(u.WPM, absorbing_edges=True, kappa=kappa)


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
def test_vector_XYZ_narrow_rod_warns(method):
    x, z, n = rod_xyz()
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), z0=0, w0=1 * um)
    E0 = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E0.constant_polarization(u=u0, v=(1, 0))
    for kappa, warns in ((0, True), (0.2, False)):
        E = Diffractio("vector", "field", x=x, y=x, z=z, wavelength=wavelength)
        E.incident_field(E0)
        E.n = n.copy()
        if warns:
            with pytest.warns(UserWarning, match=GROWS):
                getattr(E, method)(absorbing_edges=True, kappa=kappa)
        else:
            no_power_warning(getattr(E, method), absorbing_edges=True, kappa=kappa)
