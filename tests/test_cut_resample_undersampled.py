"""cut_resample of fields with few points per wavelength (B154).

The real and imaginary parts were interpolated separately. When the phase changes by more than pi/2 between two
neighbouring points (a plane wave in a medium of high index, sampled for WPM), the interpolation passes near 0
between them: false fringes of intensity, with the period of the old grid, appeared where the intensity is uniform
(tutorial_xz: a plane wave in n = 4 with dz = 0.69 um and lambda / n = 1.25 um gave intensities from 0.13 to 1).

Now the modulus is interpolated by itself and the phase is the one of the interpolated complex field: with few
points the result is smooth, not wrong; with enough points it is the same as before.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 5 * um
k_medium = 2 * np.pi * 4 / wavelength  # n = 4
PHASE_STEP = 3.44  # radians between two points: as in tutorial_xz


def plane_wave_XZ(num_z=60, num_x=24):
    z = np.arange(num_z) * PHASE_STEP / k_medium
    x = np.linspace(-20 * um, 20 * um, num_x)
    u = Diffractio("scalar", "field", x=x, z=z, wavelength=wavelength)
    u.u = np.exp(1j * k_medium * u.Z)
    return u


@pytest.mark.parametrize("interp_kind", [(1, 1), (3, 1), (5, 1)])
def test_undersampled_plane_wave_XZ_without_fringes(interp_kind):
    u = plane_wave_XZ()
    zoom = u.cut_resample(z_limits=(u.z[5], u.z[25]), num_points=(16, 400), new_field=True, interp_kind=interp_kind)
    intensity = np.abs(zoom.u) ** 2
    assert intensity.min() > 0.99
    assert intensity.max() < 1.01


def test_undersampled_plane_wave_X_without_fringes():
    x = np.arange(60) * PHASE_STEP / k_medium
    u = Diffractio("scalar", "field", x=x, wavelength=wavelength)
    u.u = np.exp(1j * k_medium * x)
    zoom = u.cut_resample(x_limits=(x[5], x[25]), num_points=400, new_field=True)
    assert np.allclose(np.abs(zoom.u) ** 2, 1, atol=0.01)


def test_undersampled_plane_wave_XY_without_fringes():
    x = np.arange(40) * PHASE_STEP / k_medium
    u = Diffractio("scalar", "field", x=x, y=x, wavelength=wavelength)
    u.u = np.exp(1j * k_medium * (u.X + 0.5 * u.Y))
    zoom = u.cut_resample(x_limits=(x[5], x[25]), y_limits=(x[5], x[25]), num_points=(200, 200), new_field=True)
    assert np.allclose(np.abs(zoom.u) ** 2, 1, atol=0.01)


def test_undersampled_plane_wave_XYZ_without_fringes():
    x = np.linspace(-10 * um, 10 * um, 8)
    z = np.arange(30) * PHASE_STEP / k_medium
    u = Diffractio("scalar", "field", x=x, y=x, z=z, wavelength=wavelength)
    u.u = np.exp(1j * k_medium * u.Z)
    zoom = u.cut_resample(z_limits=(z[5], z[20]), num_points=(8, 8, 200), new_field=True)
    assert np.allclose(np.abs(zoom.u) ** 2, 1, atol=0.01)


def test_undersampled_vector_XZ_without_fringes():
    E = Diffractio("vector", "field", x=plane_wave_XZ().x, z=plane_wave_XZ().z, wavelength=wavelength)
    E.Ex = plane_wave_XZ().u
    E.Ey = 0.5 * plane_wave_XZ().u
    E.Ez = np.zeros_like(E.Ex)
    zoom = E.cut_resample(z_limits=(E.z[5], E.z[25]), num_points=(16, 400), new_field=True)
    assert np.allclose(np.abs(zoom.Ex) ** 2, 1, atol=0.01)
    assert np.allclose(np.abs(zoom.Ey) ** 2, 0.25, atol=0.01)


def test_well_sampled_field_as_before():
    """With enough points (a Gaussian beam with 20 points per wavelength) the field and its phase are kept."""
    x = np.linspace(-20 * um, 20 * um, 200)
    z = np.linspace(0, 20 * um, 400)  # dz = 0.05 um = lambda / n / 25
    u = Diffractio("scalar", "field", x=x, z=z, wavelength=wavelength)

    def gauss(X, Z):
        return np.exp(-(X**2) / (8 * um) ** 2) * np.exp(1j * k_medium * Z)

    u.u = gauss(u.X, u.Z)
    zoom = u.cut_resample(x_limits=(-10, 10), z_limits=(5, 15), num_points=(301, 301), new_field=True)
    exact = gauss(*np.meshgrid(zoom.x, zoom.z))
    assert np.abs(zoom.u - exact).max() < 1e-4


def test_zero_field_and_real_field():
    """A field 0 stays 0 (phase of 0 is 0, not NaN); a real field with sign changes stays real."""
    u = plane_wave_XZ()
    u.u = np.zeros_like(u.u)
    zoom = u.cut_resample(num_points=(30, 100), new_field=True)
    assert np.all(zoom.u == 0)

    u = plane_wave_XZ()
    u.u = np.cos(0.15 * k_medium * u.Z).astype(complex)  # real field, 12 points per period
    zoom = u.cut_resample(num_points=(30, 500), new_field=True)
    exact = np.cos(0.15 * k_medium * zoom.Z)
    assert np.abs(zoom.u - exact).max() < 0.02
