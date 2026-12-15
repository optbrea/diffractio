"""Profiles of fields XYZ (draw_XY, draw_XZ, draw_YZ).

B104: Scalar_field_XYZ.draw_XZ and Vector_field_XYZ.draw_XZ, draw_YZ opened an empty figure
      (plt.figure()) before calling the draw of the XZ field, which opens its own figure:
      in Jupyter an empty "<Figure ... with 0 Axes>" appeared above the drawing.
B123: Vector_field_XYZ.draw_XZ and draw_YZ passed their arguments by position to Vector_field_XZ.draw, whose order
      is different: draw_borders went to cut_value and filename to draw_borders (the file was never saved).
B124: Vector_field_XYZ.draw_XY passed title, has_colorbar and reduce_matrix, which Vector_field_XY.draw does not
      accept: TypeError always.
"""

import matplotlib

matplotlib.use("Agg")

import inspect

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


@pytest.mark.parametrize("method, position", [("draw_XZ", {"y0": 0}), ("draw_YZ", {"x0": 0})])
def test_vector_profile_passes_arguments_by_name(method, position, tmp_path, monkeypatch):
    """B123"""
    from diffractio.vector_fields_XZ import Vector_field_XZ

    received = {}
    original = Vector_field_XZ.draw

    def spy(self, *args, **kwargs):
        received.update(inspect.signature(original).bind(self, *args, **kwargs).arguments)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Vector_field_XZ, "draw", spy)
    filename = tmp_path / f"{method}.png"
    getattr(vector_field_XYZ(), method)(
        kind="intensity", **position, logarithm=1, normalize=True, draw_borders=False, filename=str(filename)
    )
    assert received["logarithm"] == 1
    assert received["normalize"] is True
    assert received["draw_borders"] is False
    assert received.get("cut_value") is None
    assert filename.exists()
    plt.close("all")


def test_vector_draw_XY(tmp_path):
    """B124"""
    plt.close("all")
    filename = tmp_path / "XY.png"
    vector_field_XYZ().draw_XY(z0=4 * um, kind="intensity", logarithm=1, normalize=True, filename=str(filename))
    assert len(plt.get_fignums()) == 1
    assert filename.exists()
    plt.close("all")
