"""PWD of Scalar_field_X and Scalar_field_XY (one step, with the band limited), against RS."""

import warnings

import numpy as np
import pytest

from diffractio import um
from diffractio.backend import gpu_available
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not gpu_available(), reason="needs a GPU"))]


def slit(dx, n_background=1.0, width=204.8):
    """Slit of 80 um with smooth borders."""
    N = round(width / dx)
    x = (np.arange(N) - N // 2) * dx
    u = Diffractio("scalar", "field", x=x, wavelength=wavelength, n_background=n_background)
    u.u = np.exp(-((x / 40) ** 20)).astype(complex)
    return u


def error(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("n", [1.0, 1.5])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("z", [5, 20, 300, 1000])
def test_X_is_RS_with_fine_sampling(z, device, n):
    reference = slit(0.04, n).RS(z, verbose=False).u[::16]
    assert error(slit(0.64, n).PWD(z, device=device).u, reference) < 1e-4


def test_light_does_not_come_back_through_the_other_side():
    """At 3 mm the light has left the window: without the limit, the error is 9 %."""
    z = 3000
    u = slit(0.64)
    reference = u.RS(z, verbose=False)
    assert reference.quality.min() > 1
    assert error(u.PWD(z).u, reference.u) < 5e-3


@pytest.mark.parametrize("device", DEVICES)
def test_XY(device):
    """Different sizes and steps in x and y. The field is a product of two Gaussian beams, not separable after z."""
    x, y, z = np.arange(-64, 64) * 0.8, np.arange(-50, 50) * 0.7, 200
    u = Diffractio("scalar", "field", x=x, y=y, wavelength=wavelength)
    u.u = np.exp(-(((u.X - 5) / 12) ** 2) - ((u.Y + 3) / 7) ** 2 + 0.4j * u.X)
    result = u.PWD(z, device=device)
    assert result.u.shape == (100, 128)

    fine = Diffractio(
        "scalar", "field", x=np.arange(-256, 256) * 0.2, y=np.arange(-250, 250) * 0.14, wavelength=wavelength
    )
    fine.u = np.exp(-(((fine.X - 5) / 12) ** 2) - ((fine.Y + 3) / 7) ** 2 + 0.4j * fine.X)
    reference = fine.RS(z).u[::5, ::4]
    assert error(result.u, reference) < 2e-3


def test_inverse_and_options():
    u = slit(0.64)
    there = u.PWD(50)
    assert error(there.PWD(-50).u, u.u) < 1e-3
    assert np.array_equal(u.PWD(50, matrix=True), there.u)
    assert u.PWD(50, new_field=False) is None
    assert np.array_equal(u.u, there.u)


@pytest.mark.parametrize("device", DEVICES)
def test_XZ_and_XYZ_are_the_planes_of_X_and_XY(device):
    """Each plane is computed from the first one. The planes z do not need to be equidistant."""
    z = np.array([10, 60, 500, 3010])
    u = slit(0.64)
    field = Diffractio("scalar", "field", x=u.x, z=z, wavelength=wavelength, n_background=1.5)
    field.incident_field(u)
    field.PWD(device=device)
    for i in range(len(z)):
        assert np.allclose(field.u[i], u.PWD(z[i] - z[0], n=1.5, matrix=True), atol=1e-10)

    v = Diffractio("scalar", "field", x=np.arange(48) * 0.7, y=np.arange(40) * 0.8, wavelength=wavelength)
    v.u = np.exp(-(((v.X - 12) / 6) ** 2) - ((v.Y - 18) / 5) ** 2).astype(complex)
    field = Diffractio("scalar", "field", x=v.x, y=v.y, z=z, wavelength=wavelength)
    field.incident_field(v)
    field.PWD(device=device)
    for i in range(len(z)):
        assert np.allclose(field.u[i], v.PWD(z[i] - z[0], matrix=True), atol=1e-10)


def test_XZ_light_does_not_come_back():
    """The light that has left the window does not come back: comparison with RS at the last plane."""
    u = slit(0.64)
    field = Diffractio("scalar", "field", x=u.x, z=np.linspace(0, 3000, 11), wavelength=wavelength)
    field.incident_field(u)
    reference = u.RS(3000, verbose=False).u
    field.PWD()
    assert error(field.u[-1], reference) < 5e-3
    field.PWD(band_limited=False)
    assert error(field.u[-1], reference) > 0.05


def test_plane_wave_in_a_periodic_window():
    """With band_limited=False the window is periodic: a plane wave that fills it does not change."""
    x, z = np.linspace(-20, 20, 128), np.linspace(0, 100, 11)
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave()
    field = Diffractio("scalar", "field", x=x, z=z, wavelength=wavelength)
    field.incident_field(u)
    field.PWD(band_limited=False)
    assert np.allclose(abs(field.u), 1)


def number_of_warnings(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return sum("PWD: the distance is too long" in str(w.message) for w in caught)


@pytest.mark.parametrize("n", [1.0, 1.5])
def test_warning_at_long_distances(n):
    """The limit is L**2 n / (20 wavelength). Before it, the error is small; much farther, it is large."""
    u = slit(0.64, n)
    z_max = 204.8**2 * n / (20 * wavelength)
    assert number_of_warnings(lambda: u.PWD(0.99 * z_max)) == 0
    assert number_of_warnings(lambda: u.PWD(1.01 * z_max)) == 1
    assert number_of_warnings(lambda: u.PWD(-1.01 * z_max)) == 1
    near = u.PWD(0.5 * z_max)
    assert near.quality == u.quality == pytest.approx(2)  # the same criterion as RS: larger than 1 is good
    assert u.PWD(0).quality == np.inf
    assert error(u.PWD(0.99 * z_max).u, u.RS(0.99 * z_max, verbose=False).u) < 0.02
    with pytest.warns(UserWarning, match="Use RS or CZT"):
        far = u.PWD(10 * z_max).u
    assert error(far, u.RS(10 * z_max, verbose=False).u) > 0.05


def test_only_one_warning_in_XZ_and_XYZ():
    """One for the farthest plane, not one for each plane. None with the periodic window."""
    x = np.linspace(-50, 50, 64)
    z = np.linspace(0, 5000, 6)
    for axes in ({"x": x}, {"x": x, "y": x}):
        source = Diffractio("scalar", "source", wavelength=wavelength, **axes)
        source.plane_wave()
        field = Diffractio("scalar", "field", z=z, wavelength=wavelength, **axes)
        field.incident_field(source)
        assert number_of_warnings(field.PWD) == 1
        assert field.quality == source._PWD_quality(5000, 1.0) < 1
        assert number_of_warnings(lambda field=field: field.PWD(band_limited=False)) == 0
