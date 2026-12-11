"""Scalar_field_XZ.draw(kind='refractive_index') draws the refractive index, as draw_refractive_index.

Before, draw printed 'bad kind parameter' and the figure did not show the refractive index, although
'refractive_index' was in its docstring (Vector_field_XZ.draw already accepted it).
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from diffractio import um
from diffractio.diffractio import Diffractio


def lens():
    x = np.linspace(-20 * um, 20 * um, 64)
    z = np.linspace(0, 40 * um, 64)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=0.6328 * um)
    u.cylinder(r0=(0, 20 * um), radius=(8 * um, 8 * um), refractive_index=1.5)
    return u


def test_draw_refractive_index_kind(capsys):
    plt.close("all")
    lens().draw(kind="refractive_index", draw_borders=True, colorbar_kind="vertical")
    assert "bad kind" not in capsys.readouterr().out
    image = plt.gca().get_images()[0].get_array()
    assert np.isclose(image.max(), 1.5)
    assert np.isclose(image.min(), 1.0)
    plt.close("all")


def test_same_as_draw_refractive_index():
    plt.close("all")
    u = lens()
    u.draw(kind="refractive_index")
    image_draw = plt.gca().get_images()[0].get_array()
    u.draw_refractive_index()
    image_method = plt.gca().get_images()[0].get_array()
    assert np.allclose(image_draw, image_method)
    plt.close("all")
