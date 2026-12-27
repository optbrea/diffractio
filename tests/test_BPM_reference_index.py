"""BPM in a medium with refractive index different from 1 (B232): the diffraction step uses n_background as
reference index, exp(-i kx^2 dz / (2 k0 n)). Before, that of vacuum: the light diffracted n times more."""

import warnings

import numpy as np
import pytest

from diffractio import Diffractio, um

wavelength = 0.6328 * um
n0 = 1.5


def width(I, x):
    """Radius w of a Gaussian beam, from the second moment of the intensity."""
    return 2 * np.sqrt(np.sum(I * x**2) / np.sum(I))


def gauss_width(z, w0, n):
    return w0 * np.sqrt(1 + (z * wavelength / (np.pi * n * w0**2)) ** 2)


@pytest.mark.parametrize("n", [1.0, n0])
def test_BPM_XZ_gaussian_beam_in_a_medium(n):
    x, z = np.linspace(-60 * um, 60 * um, 1024), np.linspace(0, 200 * um, 101)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength, n_background=n)
    u0.gauss_beam(A=1, x0=0, z0=0, w0=4 * um)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength, n_background=n)
    u.incident_field(u0)
    u.BPM()
    assert width(np.abs(u.u[-1]) ** 2, x) == pytest.approx(gauss_width(z[-1], 4 * um, n), rel=0.005)


@pytest.mark.parametrize("n", [1.0, n0])
def test_BPM_XYZ_gaussian_beam_in_a_medium(n):
    x, z = np.linspace(-30 * um, 30 * um, 128), np.linspace(0, 80 * um, 21)
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength, n_background=n)
    u0.gauss_beam(A=1, r0=(0, 0), z0=0, w0=(3 * um, 3 * um))
    u = Diffractio("scalar", "mask", x=x, y=x, z=z, wavelength=wavelength, n_background=n)
    u.incident_field(u0)
    u.BPM()
    assert width((np.abs(u.u[-1]) ** 2).sum(axis=0), x) == pytest.approx(gauss_width(z[-1], 3 * um, n), rel=0.005)


def grin(n_background, g=0.01):
    """Beam displaced 5 um in n = n0 sqrt(1 - g^2 x^2): it oscillates with period 2 pi / g."""
    x, z = np.linspace(-40 * um, 40 * um, 512), np.linspace(0, 400 * um, 2001)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(A=1, x0=5 * um, z0=0, w0=8 * um)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength, n_background=n_background)
    u.n[:] = n0 * np.sqrt(1 - (g * x) ** 2)
    u.incident_field(u0)
    return u


def test_BPM_XZ_period_of_a_graded_index_guide():
    u = grin(n_background=n0)
    u.BPM()
    I = np.abs(u.u) ** 2
    half_period = u.z[np.argmin((I @ u.x) / I.sum(axis=1))]
    assert half_period == pytest.approx(np.pi / 0.01, rel=0.01)  # before, 256 um


def test_BPM_reference_vacuum_does_not_change():
    """With n_background = 1 (elements in air) the algorithm is the same as before."""
    x, z = np.linspace(-20 * um, 20 * um, 256), np.linspace(0, 20 * um, 101)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave(A=1)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.cylinder(r0=(0, 8 * um), radius=(5 * um, 5 * um), refractive_index=1.5)
    u.incident_field(u0)
    u.BPM(absorbing_edges=False)

    k0, dz = 2 * np.pi / wavelength, z[1] - z[0]
    transfer = np.exp(-1j * dz * (2 * np.pi * np.fft.fftfreq(x.size, x[1] - x[0])) ** 2 / (2 * k0))
    field = u0.u.copy()
    for n in u.n[:-1]:
        field = np.fft.ifft(np.fft.fft(field) * transfer) * np.exp(1j * k0 * dz * n)
    assert np.allclose(u.u[-1], field, atol=1e-9)


def test_BPM_inverse_in_a_medium():
    u = grin(n_background=n0)
    u.BPM(absorbing_edges=False)
    inverse = u.BPM_inverse()
    assert np.allclose(inverse.u[0], u.u0.u, atol=1e-8)


def test_BPM_warns_far_from_the_reference():
    with pytest.warns(UserWarning, match="n_background"):
        grin(n_background=1.0).BPM()


def test_BPM_does_not_warn_with_elements_in_air_or_in_the_medium():
    x, z = np.linspace(-20 * um, 20 * um, 256), np.linspace(0, 20 * um, 101)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave(A=1)
    cylinder = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    cylinder.cylinder(r0=(0, 8 * um), radius=(5 * um, 5 * um), refractive_index=1.5)
    cylinder.incident_field(u0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cylinder.BPM()
        grin(n_background=n0).BPM()


def test_warning_with_a_fiber_in_air():
    """A wide fiber with air at the edges: the light travels in the glass, so n_background = 1 is not valid."""
    x, z = np.linspace(-15 * um, 15 * um, 256), np.linspace(0, 100 * um, 64)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave(A=1)
    fiber = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    fiber.n[:, np.abs(x) < 10 * um] = 1.48
    fiber.incident_field(u0)
    with pytest.warns(UserWarning, match="n_background"):
        fiber.BPM()
