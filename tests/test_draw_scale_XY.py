"""Option scale of the XY drawings (B179).

Before, Vector_field_XY.draw had no option scale: with scale='auto' the drawings 'intensity' and 'ellipses' gave
TypeError, and the others ignored it (always 'scaled'). Scalar_field_XY.draw(kind='field') also ignored it. Now
all of them accept scale ('scaled' by default, 'auto', 'equal', ...), as the XZ drawings.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
# a window much wider than high: 'scaled' and 'auto' give different axes
x = np.linspace(-40 * um, 40 * um, 64)
y = np.linspace(-10 * um, 10 * um, 32)
Z0 = 376.73


def scalar_XY():
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=8 * um, z0=0)
    return u


def vector_XY():
    E = Diffractio("vector", "source", x=x, y=y, wavelength=wavelength)
    E.constant_polarization(scalar_XY(), v=(1, 0.5j))
    E.Ez = 0.1 * E.Ex
    E.Hx, E.Hy, E.Hz = -E.Ey / Z0, E.Ex / Z0, 0 * E.Ex
    return E


SCALAR_KINDS = ["intensity", "amplitude", "phase", "field", "real_field"]
VECTOR_KINDS = [
    "intensity",
    "intensities",
    "intensities_rz",
    "phases",
    "fields",
    "EH",
    "E2H2",
    "stokes",
    "param_ellipses",
    "ellipses",
]


def aspects_of_images():
    """Aspect of all the axes with images (not the colorbars) of the current figure."""
    return [ax.get_aspect() for ax in plt.gcf().axes if ax.images and not hasattr(ax, "_colorbar")]


def draw_and_get_aspects(field, kind, scale):
    plt.close("all")
    field.draw(kind=kind, scale=scale)
    aspects = aspects_of_images()
    plt.close("all")
    return aspects


@pytest.mark.parametrize("kind", SCALAR_KINDS)
def test_scalar_XY_scale(kind):
    assert all(a == 1.0 for a in draw_and_get_aspects(scalar_XY(), kind, "scaled"))
    aspects = draw_and_get_aspects(scalar_XY(), kind, "auto")
    assert aspects and all(a == "auto" for a in aspects)


@pytest.mark.parametrize("kind", VECTOR_KINDS)
def test_vector_XY_scale(kind):
    assert all(a == 1.0 for a in draw_and_get_aspects(vector_XY(), kind, "scaled"))
    aspects = draw_and_get_aspects(vector_XY(), kind, "auto")
    assert aspects and all(a == "auto" for a in aspects)


@pytest.mark.parametrize("kind", VECTOR_KINDS)
def test_vector_XY_default_is_scaled(kind):
    """Without scale, the drawings keep their previous appearance."""
    plt.close("all")
    vector_XY().draw(kind=kind)
    aspects = aspects_of_images()
    plt.close("all")
    assert aspects and all(a == 1.0 for a in aspects)
