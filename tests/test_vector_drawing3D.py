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


@pytest.mark.parametrize("drawing", ["slices", "projections"])
def test_save_html(drawing, tmp_path, monkeypatch):
    """save_html of a vector magnitude: html file with the magnitude, without showing anything."""

    def no_show(*args, **kwargs):
        raise AssertionError("save_html must not show the drawing")

    monkeypatch.setattr(pv.Plotter, "show", no_show)
    received = spy_scalar_draw(monkeypatch)
    E = vector_field()
    filename = tmp_path / "new_dir" / "energy.html"
    path = E.save_html(str(filename), kind="energy_density", drawing=drawing, logarithm=1)

    assert path == str(filename.resolve())
    text = filename.read_text()
    assert text.lower().startswith("<!doctype html>") and "vtk" in text
    assert received["kind"] == "intensity"
    np.testing.assert_allclose(received["field"].intensity(), E.get("energy_density"), rtol=1e-12, atol=0)


def test_video_slices(tmp_path, monkeypatch):
    """video_slices of a vector magnitude: gif forward and back, with the magnitude in every frame."""
    from PIL import Image

    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    received = spy_scalar_draw(monkeypatch)
    E = vector_field()
    filename = str(tmp_path / "Ez.gif")
    path = E.video_slices(filename, kind="intensity_z", normal="z", num_frames=4, window_size=(200, 150))

    assert path == filename
    with Image.open(path) as gif:
        assert gif.n_frames == 4 + 2
        assert gif.size == (200, 150)
    np.testing.assert_allclose(received["field"].intensity(), np.abs(E.Ez) ** 2, rtol=1e-12, atol=0)


@pytest.mark.parametrize("method", ["save_html", "video_slices"])
def test_save_without_H_and_unknown_kind(method, tmp_path):
    extension = ".html" if method == "save_html" else ".gif"
    with pytest.raises(ValueError, match="H has not been computed"):
        getattr(vector_field(with_H=False), method)(str(tmp_path / f"a{extension}"), kind="irradiance")
    with pytest.raises(ValueError, match="kind"):
        getattr(vector_field(), method)(str(tmp_path / f"a{extension}"), kind="phase")
