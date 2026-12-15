"""The phase is not drawn where there is no light (intensity below percentage_intensity of the maximum):
those pixels are NaN and the colormap draws them in CONF_DRAWING['color_no_light'] (gray), not as phase 0,
which has a colour of the cyclic colormap. XY, XZ, YZ (profile of XYZ) and 3D drawings."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from diffractio import um
from diffractio.config import CONF_DRAWING
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 64)
y = np.linspace(-15 * um, 15 * um, 48)
z = np.linspace(0 * um, 60 * um, 32)
gray = to_rgba(CONF_DRAWING["color_no_light"])


def check_image(image, light):
    """Pixels without light are masked (NaN) and drawn in gray; the others keep their phase (90 degrees)."""
    data = np.ma.masked_invalid(image.get_array())
    assert data.mask[~light].all()
    assert np.allclose(data[light], 90)
    assert np.allclose(image.get_cmap().get_bad(), gray)


def test_phase_no_light_XY():
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.u = 1j * (u.X < 0)
    u.draw(kind="phase", percentage_intensity=0.01)
    check_image(plt.gca().get_images()[0], light=(u.X < 0))
    plt.close("all")


def test_phase_no_light_XZ():
    u = Diffractio("scalar", "field", x=x, z=z, wavelength=wavelength)
    u.u = 1j * (u.X < 0)
    h = u.draw(kind="phase", percentage_intensity=0.01)
    check_image(h, light=(u.X < 0).T)
    plt.close("all")


def test_phase_no_light_YZ():
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=wavelength)
    u.u = 1j * (u.Y < 0)
    u.draw_YZ(kind="phase")
    light = (y < 0)[:, None] * np.ones(len(z), dtype=bool)
    check_image(plt.gca().get_images()[0], light=light)
    plt.close("all")


def test_phase_no_light_3D(monkeypatch):
    pv = pytest.importorskip("pyvista")
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=wavelength)
    u.u = 1j * (u.Y < 0)
    pl = u.draw(kind="phase", drawing="slider", normal="y", slice_center=(0, 7 * um, 30 * um))
    assert np.isnan(pl.mesh["scalars"]).all()
    assert np.allclose(pl.mapper.lookup_table.nan_color.float_rgba, gray)
    pl.close()


@pytest.mark.parametrize("kind", ["intensity", "amplitude", "phase", "real"])
def test_draw_YZ_kinds(kind):
    """B113: draw_YZ transposed only the intensity (phase and amplitude failed with len(y) != len(z)) and
    'real' took the 3D field, without colormap."""
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=wavelength)
    u.u = np.exp(1j * u.Y / um) * np.exp(-((u.Y - 3 * um) ** 2) / (5 * um) ** 2) * (1 + u.Z / z[-1])
    u.draw_YZ(kind=kind)
    image = plt.gca().get_images()[0]
    assert image.get_array().shape == (len(y), len(z))
    plt.close("all")
