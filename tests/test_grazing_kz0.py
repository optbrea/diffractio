"""B91: FPWPM and BWPM gave NaN everywhere when one of the FFT frequencies is exactly k_perp = n k0.

That happens when the width of the window is a whole number of wavelengths (80 um with 1 um). The kernels
divide by kz, which is 0 for that grazing component (0/0 in Gamma, x/0 in Ez and H), and the inverse FFT
spreads the NaN to the whole plane. A grazing wave carries no flux along z: it is removed.
"""

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio
from diffractio.utils_math import is_grazing

wavelength = 1 * um
L = 80 * um  # 80 wavelengths: the bin m = 80 has kx = k0
N = 512
x = -L / 2 + L / N * np.arange(N)
z = np.linspace(0, 4 * um, 21)
theta = np.arcsin(16 * wavelength / L)  # plane wave of the FFT grid, about 11.5 degrees


def incident(polarization, y=None):
    if y is None:
        u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
        E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    else:
        u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
        E0 = Diffractio("vector", "field", x=x, y=y, wavelength=wavelength)
    u0.plane_wave(theta=theta, phi=0 * degrees) if y is not None else u0.plane_wave(theta=theta)
    E0.Ex = u0.u if polarization == "x" else np.zeros_like(u0.u)
    E0.Ey = u0.u if polarization == "y" else np.zeros_like(u0.u)
    return E0


def flux(E):
    Sz = E.get("poynting_vector_averaged")[2]
    return Sz.reshape(len(E.z), -1).sum(axis=1) if Sz.ndim == 2 else Sz.sum(axis=(1, 2))


@pytest.mark.parametrize("polarization", ["x", "y"])
@pytest.mark.parametrize("method", ["FPWPM", "BWPM"])
def test_XZ_finite(polarization, method):
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(incident(polarization))
    E.n[z > 2 * um, :] = 1.5
    getattr(E, method)(absorbing_edges=False, verbose=False)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        assert np.isfinite(getattr(E, name)).all(), name


@pytest.mark.parametrize("polarization", ["x", "y"])
def test_XZ_plane_wave_flux(polarization):
    """In free space the flux of the plane wave is the same in every plane and Sz / (c u) = cos(theta)."""
    from scipy.constants import c

    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(incident(polarization))
    E.FPWPM(absorbing_edges=False, verbose=False)
    F = flux(E)
    np.testing.assert_allclose(F, F[0], rtol=1e-6)
    U = E.get("energy_density").sum(axis=1)
    np.testing.assert_allclose(F / (c * U), np.cos(theta), rtol=1e-6)


def test_XYZ_finite():
    y = -L / 2 + L / 64 * np.arange(64)
    xs = -L / 2 + L / 256 * np.arange(256)  # kx reaches k0 (bin 80)
    u0 = Diffractio("scalar", "source", x=xs, y=y, wavelength=wavelength)
    u0.plane_wave(theta=np.arcsin(8 * wavelength / L), phi=0 * degrees)
    E0 = Diffractio("vector", "field", x=xs, y=y, wavelength=wavelength)
    E0.Ex = u0.u
    E0.Ey = np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=xs, y=y, z=z[:6], wavelength=wavelength)
    E.incident_field(E0)
    E.FPWPM(absorbing_edges=False, verbose=False)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        assert np.isfinite(getattr(E, name)).all(), name


def narrow_beam(num_points, frame):
    """Gaussian beam of waist 1 wavelength, polarized along x, sampled with wavelength / 5."""
    step = 0.127 * um
    x = (np.arange(num_points) - num_points // 2) * step
    axes = {"x": x} if frame == "XZ" else {"x": x, "y": x}
    E = Diffractio("vector", "field", z=np.arange(5) * step, wavelength=5 * step, **axes)
    E0 = Diffractio("vector", "field", wavelength=5 * step, **axes)
    r2 = x**2 if frame == "XZ" else x**2 + x[:, None] ** 2
    E0.Ex = np.exp(-r2 / (5 * step) ** 2).astype(complex)
    E0.Ey = np.zeros_like(E0.Ex)
    E.incident_field(E0)
    return E


@pytest.mark.parametrize("method", ["FPWPM", "BWPM"])
@pytest.mark.parametrize("frame, num_points", [("XZ", 500), ("XYZ", 100)])
def test_grazing_with_rounding(frame, num_points, method):
    """B205: with dx = wavelength / 5 the window is a whole number of wavelengths, but by rounding kz is 1e-7 k0
    and not 0: Ez was multiplied by 1e7. The field is that of a window slightly different."""
    fields = []
    for num in (num_points, num_points - 4):
        E = narrow_beam(num, frame)
        iz = len(E.z) // 2
        E.n[iz] = 1.5
        getattr(E, method)(absorbing_edges=False, verbose=False)
        half = 10
        center = slice(num // 2 - half, num // 2 + half + 1)
        window = (slice(None), center) if frame == "XZ" else (slice(None), center, center)
        fields.append([getattr(E, name)[window] for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")])
    for value, reference in zip(*fields):
        scale = max(np.abs(reference).max(), 1e-3 * np.abs(fields[1][0]).max())
        assert np.abs(value - reference).max() < 0.03 * scale


def test_is_grazing():
    k = 2 * np.pi / wavelength
    kz = np.array([0, 1e-7, 1e-7j, 1e-3, 1e-3j, 1]) * k
    np.testing.assert_array_equal(is_grazing(kz, k), [True, True, True, False, False, False])
