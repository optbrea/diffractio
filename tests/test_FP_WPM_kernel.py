"""Kernels of the fast polarization WPM (FPWPM, Wende 2022) with plane waves that fall on the FFT grid.

B64: H = k x E / (k0 Z0) (Fertig 2010 eq. 27 without Gamma).
B65: the mean (k_perp = 0) component is propagated, not deleted (XYZ) nor approximated (XZ).
B66: in XYZ the Fresnel coefficients use k_perp, not only kx.
"""

import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

from diffractio import degrees, um
from diffractio.utils_math import get_k
from diffractio.utils_optics import fresnel_equations_kx
from diffractio.vector_fields_XYZ import FP_PWD_kernel_simple as kernel_XYZ
from diffractio.vector_fields_XZ import FP_PWD_kernel_simple as kernel_XZ

Z0 = np.sqrt(mu_0 / epsilon_0)  # ohms, impedance of free space
wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength
N = 128
L = 40 * um
x = -L / 2 + L / N * np.arange(N)  # periodic grid: plane waves of the FFT grid are exact
dz = 0.1 * um


def c(n):
    """Refractive index as the classes pass it to the kernels (complex numpy scalar)."""
    return np.complex128(n)


def plane_wave_on_grid(m):
    """kx of the bin m and the plane wave exp(i kx x)."""
    kx = 2 * np.pi * m / L
    return kx, np.exp(1j * kx * x)


def expected_H(kx, ky, kz, E):
    """H = k x E / (k0 Z0) for a plane wave."""
    Ex, Ey, Ez = E
    return (
        (ky * Ez - kz * Ey) / (k0 * Z0),
        (kz * Ex - kx * Ez) / (k0 * Z0),
        (kx * Ey - ky * Ex) / (k0 * Z0),
    )


@pytest.mark.parametrize("m", [0, 5, 20])
@pytest.mark.parametrize("polarization", ["x", "y"])
def test_H_homogeneous_XZ(m, polarization):
    """B64: in a homogeneous medium, H = k x E / (k0 Z0) for TM and TE plane waves."""
    n = 1.5
    kx, wave = plane_wave_on_grid(m)
    Ex, Ey = (wave, 0 * wave) if polarization == "x" else (0 * wave, wave)
    E, H = kernel_XZ(Ex, Ey, c(n), c(n), k0, get_k(x), wavelength, dz)

    kz = np.sqrt((n * k0) ** 2 - kx**2)
    for computed, expected in zip(H, expected_H(kx, 0, kz, E)):
        np.testing.assert_allclose(computed, expected, atol=1e-10 * n / Z0)
    # |H| = n |E| / Z0
    E2 = sum(np.abs(c) ** 2 for c in E)
    H2 = sum(np.abs(c) ** 2 for c in H)
    np.testing.assert_allclose(np.sqrt(H2), n * np.sqrt(E2) / Z0, rtol=1e-10)


@pytest.mark.parametrize("mx, my", [(0, 0), (6, 0), (0, 6), (5, 9)])
def test_H_homogeneous_XYZ(mx, my):
    """B64: in XYZ, H = k x E / (k0 Z0) for a plane wave with any direction and polarization."""
    n = 1.5
    kx, ky = 2 * np.pi * mx / L, 2 * np.pi * my / L
    X, Y = np.meshgrid(x, x)
    wave = np.exp(1j * (kx * X + ky * Y))
    E, H = kernel_XYZ(0.6 * wave, 0.8j * wave, c(n), c(n), k0, get_k(x), get_k(x), wavelength, dz)

    kz = np.sqrt((n * k0) ** 2 - kx**2 - ky**2)
    for computed, expected in zip(H, expected_H(kx, ky, kz, E)):
        np.testing.assert_allclose(computed, expected, atol=1e-10 * n / Z0)


def test_mean_component_XZ():
    """B65: a plane wave at normal incidence gets exactly the Fresnel t and the phase exp(i n2 k0 dz)."""
    n1, n2 = 1.0, 1.5
    _, wave = plane_wave_on_grid(0)
    E, _ = kernel_XZ(wave, 0 * wave, c(n1), c(n2), k0, get_k(x), wavelength, dz)
    t = 2 * n1 / (n1 + n2)
    np.testing.assert_allclose(E[0], t * np.exp(1j * n2 * k0 * dz) * wave, rtol=1e-12)


def test_mean_component_XYZ():
    """B65: in XYZ the mean component is not deleted: normal plane wave through 1 -> 1.5 gives t = 0.8."""
    n1, n2 = 1.0, 1.5
    ones = np.ones((N, N), dtype=complex)
    E, _ = kernel_XYZ(ones, 0 * ones, c(n1), c(n2), k0, get_k(x), get_k(x), wavelength, dz)
    t = 2 * n1 / (n1 + n2)
    np.testing.assert_allclose(E[0], t * np.exp(1j * n2 * k0 * dz) * ones, rtol=1e-12)
    np.testing.assert_allclose(E[1], 0, atol=1e-12)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_fresnel_tilted_XYZ(axis):
    """B66: TE plane wave tilted in x or in y through 1 -> 1.5: |E| = t_TE(theta), in both cases."""
    n1, n2 = 1.0, 1.5
    m = 8
    k_perp = 2 * np.pi * m / L
    X, Y = np.meshgrid(x, x)
    if axis == "x":
        wave = np.exp(1j * k_perp * X)
        Ex, Ey = 0 * wave, wave  # E perpendicular to the plane of incidence (xz): TE
    else:
        wave = np.exp(1j * k_perp * Y)
        Ex, Ey = wave, 0 * wave  # plane of incidence yz: TE
    E, _ = kernel_XYZ(Ex, Ey, c(n1), c(n2), k0, get_k(x), get_k(x), wavelength, dz)

    _, t_TE, _, _ = fresnel_equations_kx(np.array([k_perp]), wavelength, n1, n2, [1, 1, 0, 0], has_draw=False)
    E_TE = E[1] if axis == "x" else E[0]
    np.testing.assert_allclose(np.abs(E_TE), np.abs(t_TE[0]), rtol=1e-10)
    assert np.arcsin(k_perp / (n1 * k0)) > 5 * degrees  # really tilted
