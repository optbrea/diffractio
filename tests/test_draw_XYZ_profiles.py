"""Longitudinal profiles of fields XYZ (draw_XZ, draw_YZ).

B104: Scalar_field_XYZ.draw_XZ and Vector_field_XYZ.draw_XZ, draw_YZ opened an empty figure
      (plt.figure()) before calling the draw of the XZ field, which opens its own figure:
      in Jupyter an empty "<Figure ... with 0 Axes>" appeared above the drawing.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-5 * um, 5 * um, 32)
z = np.linspace(0, 8 * um, 16)


def scalar_field_XYZ():
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=3 * um, z0=0)
    u = Diffractio("scalar", "field", x=x, y=x, z=z, wavelength=wavelength)
    u.u = np.repeat(u0.u[:, :, np.newaxis], len(z), axis=2)
    return u


def vector_field_XYZ():
    u = scalar_field_XYZ()
    E = Diffractio("vector", "field", x=x, y=x, z=z, wavelength=wavelength)
    E.Ex = u.u
    E.Ey = np.zeros_like(u.u)
    E.Ez = np.zeros_like(u.u)
    return E


@pytest.mark.parametrize(
    "field, method",
    [
        (scalar_field_XYZ, "draw_XZ"),
        (scalar_field_XYZ, "draw_YZ"),
        (vector_field_XYZ, "draw_XZ"),
        (vector_field_XYZ, "draw_YZ"),
    ],
)
def test_profile_opens_one_figure_without_empty_ones(field, method):
    plt.close("all")
    getattr(field(), method)(kind="intensity")
    figures = [plt.figure(number) for number in plt.get_fignums()]
    assert len(figures) == 1
    assert all(len(figure.axes) > 0 for figure in figures)
    plt.close("all")
