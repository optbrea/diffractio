"""Phase drawings of the vector fields XY and XZ: the pixels without light are drawn in
CONF_DRAWING['color_no_light'] (B183).

The phase was set to 0 where the intensity is below percentage_intensity of its maximum, and 0 has a dark colour
in the cyclic colormap of the phase, so the background was not white (gray), as in the scalar phase drawings.
Now these pixels are NaN and the colormap draws them in CONF_DRAWING['color_no_light'].
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.config import CONF_DRAWING
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def field_XZ():
    x = np.linspace(-10 * um, 10 * um, 64)
    z = np.linspace(0, 20 * um, 64)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    light = np.abs(E.X) < 3 * um
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        setattr(E, name, np.where(light, np.exp(1j * E.Z), 0).astype(complex))
    return E


def field_XY():
    x = np.linspace(-10 * um, 10 * um, 64)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    light = E.X**2 + E.Y**2 < (4 * um) ** 2
    E.Ex = np.where(light, np.exp(1j * E.X), 0).astype(complex)
    E.Ey = np.where(light, np.exp(1j * E.Y), 0).astype(complex)
    E.Ez = np.where(light, 0.5 * np.exp(1j * E.X), 0).astype(complex)
    return E


def phase_images(fig):
    return [ax.images[0] for ax in fig.axes if ax.images and r"\phi" in ax.get_title()]


@pytest.mark.parametrize("field, kind", [(field_XZ, "phases"), (field_XZ, "fields"), (field_XY, "phases"), (field_XY, "fields")])
def test_no_light_is_drawn_in_color_no_light(field, kind):
    E = field()
    E.draw(kind, percentage_intensity=0.01)
    fig = plt.gcf()
    images = phase_images(fig)
    assert images, "no phase image found"
    gray = mcolors.to_rgba(CONF_DRAWING["color_no_light"])
    for image in images:
        data = np.ma.masked_invalid(image.get_array())
        assert data.mask.any(), f"{image.axes.get_title()}: the pixels without light are not NaN"
        assert np.allclose(image.get_cmap().get_bad(), gray)
    plt.close("all")
