# !/usr/bin/env python3

"""3D drawings of the magnitudes of Vector_field_XYZ with pyvista (Vector_field_XYZ.draw).

The magnitude (intensity, intensity of a component, energy density, irradiance) is drawn with the 3D
drawings of Scalar_field_XYZ (utils_drawing3D.draw): the scalar field passed has |u|^2 = magnitude.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from diffractio import um, utils_drawing3D
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-10 * um, 10 * um, 20)
y = np.linspace(-8 * um, 8 * um, 16)
z = np.linspace(0 * um, 30 * um, 31)

MAGNITUDES = {
    "intensity": lambda E: E.get("intensity"),
    "intensity_x": lambda E: np.abs(E.Ex) ** 2,
    "intensity_y": lambda E: np.abs(E.Ey) ** 2,
    "intensity_z": lambda E: np.abs(E.Ez) ** 2,
    "energy_density": lambda E: E.get("energy_density"),
    "irradiance": lambda E: E.get("irradiance"),
}


def vector_field(with_H: bool = True):
    """Off-centre beam with the three components of E (and of H) different, and a sphere of n = 1.5."""
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    beam = np.exp(-((E.X - 3 * um) ** 2 + (E.Y + 2 * um) ** 2) / (4 * um) ** 2) * np.exp(1j * E.Z)
    E.Ex = beam
    E.Ey = 0.5 * beam * (E.Z / z[-1])
    E.Ez = 0.2j * beam * E.X / x[-1]
    if with_H:
        E.Hx, E.Hy, E.Hz = -0.002 * E.Ey, 0.002 * E.Ex, 0.001 * E.Ez
    E.n[(E.X**2 + E.Y**2 + (E.Z - 15 * um) ** 2) < (4 * um) ** 2] = 1.5
    return E


def spy_scalar_draw(monkeypatch):
    """Keeps the scalar field and the kind that Vector_field_XYZ.draw passes to utils_drawing3D.draw."""
    received = {}
    original = utils_drawing3D.draw

    def spy(field, kind, *args, **kwargs):
        received["field"], received["kind"] = field, kind
        return original(field, kind, *args, **kwargs)

    monkeypatch.setattr(utils_drawing3D, "draw", spy)
    return received


@pytest.mark.parametrize("kind", list(MAGNITUDES))
def test_draw_magnitude(kind, monkeypatch):
    """The intensity of the scalar field drawn is the magnitude of the vector field."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    received = spy_scalar_draw(monkeypatch)
    E = vector_field()
    pl = E.draw(kind=kind, drawing="slices", show=False)
    assert received["kind"] == "intensity"
    np.testing.assert_allclose(received["field"].intensity(), MAGNITUDES[kind](E), rtol=1e-12, atol=0)
    np.testing.assert_array_equal(received["field"].n, E.n)  # for draw_borders
    pl.close()


def test_draw_refractive_index(monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    received = spy_scalar_draw(monkeypatch)
    E = vector_field()
    pl = E.draw(kind="refractive_index", drawing="volume", show=False)
    assert received["kind"] == "refractive_index"
    np.testing.assert_array_equal(received["field"].n, E.n)
    pl.close()


@pytest.mark.parametrize("drawing", ["volume", "clip", "slices", "projections", "slider", "isovalue"])
def test_draw_drawings(drawing, tmp_path, monkeypatch):
    """Every drawing of the scalar fields works with a vector magnitude, off screen, and saves the image."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    filename = tmp_path / f"{drawing}.png"
    pl = vector_field().draw(
        kind="energy_density", drawing=drawing, logarithm=2, draw_borders=True, filename=str(filename)
    )
    assert filename.exists()
    pl.close()


@pytest.mark.parametrize("kind", ["energy_density", "irradiance"])
def test_draw_without_H(kind):
    with pytest.raises(ValueError, match="H has not been computed"):
        vector_field(with_H=False).draw(kind=kind, show=False)


def test_draw_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        vector_field().draw(kind="phase", show=False)
