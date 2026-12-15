"""Drawings must not change the default colormap of matplotlib.

B139: Vector_mask_XY.draw and draw_several_fields called plt.set_cmap, which also sets
     rcParams['image.cmap'] for the whole process: after drawing a vector mask, every image drawn later
     without cmap had the colormap of the mask (twilight after draw('phases')).
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.config import CONF_DRAWING
from diffractio.diffractio import Diffractio
from diffractio.utils_drawing import draw_several_fields

wavelength = 0.6328 * um
x = np.linspace(-10 * um, 10 * um, 64)


@pytest.fixture
def default_cmap():
    plt.close("all")
    with matplotlib.rc_context({"image.cmap": "viridis"}):
        yield "viridis"
    plt.close("all")


def cmaps(fig):
    return {image.get_cmap().name for ax in fig.axes for image in ax.images}


@pytest.mark.parametrize(
    "kind, colors",
    [
        ("amplitudes", ["color_intensity"]),
        ("phases", ["color_phase"]),
        ("jones", ["color_stokes"]),
        ("jones_ap", ["color_intensity", "color_phase"]),
    ],
)
def test_vector_mask_draw(default_cmap, kind, colors):
    """B139: the default colormap does not change, and each panel has its colormap."""
    mask = Diffractio("vector", "mask", x=x, y=x, wavelength=wavelength)
    mask.polarizer_linear(azimuth=30)
    mask.draw(kind)
    assert plt.rcParams["image.cmap"] == default_cmap
    names = set().union(*(cmaps(plt.figure(n)) for n in plt.get_fignums()))
    assert names == {plt.get_cmap(CONF_DRAWING[c]).name for c in colors}


def test_draw_several_fields(default_cmap):
    """B139: the default colormap does not change."""
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=5 * um, z0=0)
    draw_several_fields(fields=(u, u), titles=("(a)", "(b)"), kinds=("intensity", "phase"))
    assert plt.rcParams["image.cmap"] == default_cmap
    assert cmaps(plt.gcf()) == {plt.get_cmap(CONF_DRAWING[c]).name for c in ("color_intensity", "color_phase")}


def test_scalar_XY_field_colormap_kind(default_cmap):
    """B138: draw('field') used the colors of CONF_DRAWING; colormap_kind is the colormap of the intensity."""
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=5 * um, z0=0)
    u.draw("field", colormap_kind="viridis")
    intensity, phase = (ax.images[0].get_cmap().name for ax in plt.gcf().axes if ax.images)
    assert intensity == "viridis"
