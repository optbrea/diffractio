"""RS at z = 0 is the incident field (B235). Before, it was 0 or nan in X and XY, and nan in XZ and XYZ."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import Diffractio

WAVELENGTH = 0.6
x = np.linspace(-20, 20, 81)
y = np.linspace(-15, 15, 51)
PLANES = {"first": np.linspace(0, 400, 5), "middle": np.linspace(-400, 400, 5), "last": np.linspace(-400, 0, 5)}


def incident(**axes):
    u = Diffractio("scalar", "source", wavelength=WAVELENGTH, **axes)
    u.u = np.exp(-(u.x**2) / 50 + 0.3j * u.x) if "y" not in axes else np.exp(-(u.X**2 + 2 * u.Y**2) / 50 + 0.3j * u.X)
    return u


@pytest.mark.parametrize("axes", [{"x": x}, {"x": x, "y": y}])
def test_one_plane(axes):
    u = incident(**axes)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # neither the sampling nor divisions by 0
        result = u.RS(z=0, new_field=True)
    np.testing.assert_allclose(result.u, u.u, atol=1e-12)


def test_amplification():
    """Outside the window of the incident field there is no light."""
    u = incident(x=x)
    result = u.RS(z=0, amplification=3, new_field=True)
    np.testing.assert_allclose(result.u[len(x) : 2 * len(x)], u.u, atol=1e-10)
    np.testing.assert_allclose(result.u[: len(x)], 0, atol=1e-10)
    np.testing.assert_allclose(result.u[2 * len(x) :], 0, atol=1e-10)


def test_window_between_the_points():
    """An output window moved half a step: linear interpolation of the field."""
    u = incident(x=x)
    step = x[1] - x[0]
    result = u.RS(z=0, xout=x[0] + step / 2, new_field=True)
    np.testing.assert_allclose(result.u[:-1], (u.u[1:] + u.u[:-1]) / 2, atol=1e-12)


@pytest.mark.parametrize("num_processors", [1, 4])
@pytest.mark.parametrize("position", PLANES)
@pytest.mark.parametrize("axes", [{"x": x}, {"x": x, "y": y}])
def test_several_planes(axes, position, num_processors):
    z = PLANES[position]
    u0 = incident(**axes)
    u = Diffractio("scalar", "field", wavelength=WAVELENGTH, z=z, **axes)
    u.incident_field(u0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        u.RS(num_processors=num_processors)
    for zi, plane in zip(z, u.u):
        expected = u0.u if zi == 0 else u0.RS(z=zi, new_field=True, verbose=False).u
        np.testing.assert_allclose(plane, expected, atol=1e-10)


def test_quality_of_the_other_planes():
    """The plane z = 0 has no sampling error, but the warning for the others is kept."""
    u = Diffractio("scalar", "field", wavelength=WAVELENGTH, x=x, z=np.array([0.0, 1.0, 400.0]))
    u.incident_field(incident(x=x))
    with pytest.warns(UserWarning, match="sampling"):
        u.RS()
    assert 0 < u.quality < 1


def test_logarithm_is_drawn():
    """With nan in one plane, the whole drawing was white."""
    u = Diffractio("scalar", "field", wavelength=WAVELENGTH, x=x, z=PLANES["first"])
    u.incident_field(incident(x=x))
    u.RS()
    u.draw(logarithm=2)
    image = plt.gcf().axes[0].images[0].get_array()
    plt.close("all")
    assert np.all(np.isfinite(np.ma.filled(image, np.nan)))
