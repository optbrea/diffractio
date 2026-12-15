"""B115: Vector_field_XY.draw('param_ellipse') called polarization_ellipse, which does not exist, and the option
was ' param_ellipse' (with a space) in config: the test asked for 'param_ellipses', which XY did not know, and
draw only printed a message. Now 'param_ellipses' as in XZ, an unknown kind raises ValueError, and the azimuth
theta of the ellipse (-90..90 degrees) is drawn in that range."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 64)


def field_XY():
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=8 * um, z0=0)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u0, v=(np.cos(30 * degrees), np.sin(30 * degrees) * np.exp(0.3j)))
    return E


def field_XZ():
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=8 * um, z0=0)
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex, E0.Ey = u0.u, 0.5j * u0.u
    E = Diffractio("vector", "field", x=x, z=np.linspace(0, 10 * um, 8), wavelength=wavelength)
    E.incident_field(E0)
    E.FP_WPM(verbose=False)
    return E


@pytest.mark.parametrize("make", [field_XY, field_XZ])
def test_param_ellipses_draws_azimuth_in_its_range(make):
    plt.close("all")
    E = make()
    E.draw(kind="param_ellipses")
    images = [ax.images[0] for ax in plt.gcf().axes if ax.images]
    assert len(images) == 4  # A, B, theta, h
    theta = images[2]
    assert theta.get_clim() == (-90, 90)
    A, B, azimuth, h = E.get("params_ellipse")
    np.testing.assert_allclose(np.asarray(theta.get_array()).max(), (azimuth / degrees).max(), atol=1e-6)
    plt.close("all")


@pytest.mark.parametrize("make", [field_XY, field_XZ])
def test_unknown_kind(make):
    with pytest.raises(ValueError):
        make().draw(kind="param_elipses")
    plt.close("all")
