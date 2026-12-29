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
    "poynting_total": lambda E: E.get("poynting_total"),
    "energy_density": lambda E: E.get("energy_density"),
    "irradiance": lambda E: E.get("irradiance"),
    "current_total": lambda E: E.get("current_total"),
    "absorption": lambda E: E.get("absorption"),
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
    E.n[(E.X**2 + E.Y**2 + (E.Z - 15 * um) ** 2) < (4 * um) ** 2] = 1.5 + 0.1j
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


def panel_scalars(renderer):
    """Values drawn in a panel (the meshes with data; the titles are meshes without data)."""
    values = []
    for actor in renderer.actors.values():
        mapper = getattr(actor, "mapper", None)
        dataset = getattr(mapper, "dataset", None)
        if dataset is None:
            continue
        blocks = list(dataset) if isinstance(dataset, pv.MultiBlock) else [dataset]  # 'slices': three planes
        if all("scalars" in block.array_names for block in blocks):
            scalars = np.concatenate([np.asarray(block["scalars"]) for block in blocks])
            values.append((scalars, tuple(mapper.scalar_range)))
    return values


@pytest.mark.parametrize("drawing", ["slices", "volume"])
def test_draw_intensities_panels(drawing, monkeypatch):
    """'intensities': |Ex|^2, |Ey|^2, |Ez|^2 in three panels, with a common maximum and color scale, and the
    cameras linked."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    E = vector_field()
    pl = E.draw(kind="intensities", drawing=drawing, slice_center="max", show=False)
    assert pl.shape == (1, 3)
    assert pl.renderers[0].camera is pl.renderers[1].camera is pl.renderers[2].camera

    maxima = []
    for renderer in pl.renderers:
        panel = panel_scalars(renderer)
        assert len(panel) == 1
        values, scalar_range = panel[0]
        assert scalar_range == (0.0, 1.0)
        maxima.append(values.max())
    # common maximum: Ex is the strongest component; Ey and Ez are drawn weaker
    assert maxima[0] == pytest.approx(1.0, abs=0.05)
    assert maxima[1] < 0.6 and maxima[2] < 0.3
    pl.close()


def test_draw_intensities_values():
    """With the cut planes through the field, the values drawn are |Ei|^2 / max(|Ex|^2, |Ey|^2, |Ez|^2)
    (logarithm=0) or log_scale with this common reference."""
    from diffractio.utils_drawing import log_scale

    E = vector_field()
    components = [np.abs(E.Ex) ** 2, np.abs(E.Ey) ** 2, np.abs(E.Ez) ** 2]
    reference = max(c.max() for c in components)
    for logarithm in (0, 2):
        data = utils_drawing3D.panels_data(components, logarithm)
        for drawn, component in zip(data, components):
            expected = component / reference if logarithm == 0 else log_scale(component, logarithm, reference)
            np.testing.assert_allclose(drawn, expected, rtol=1e-12, atol=1e-15)


def test_draw_intensities_saves_png(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    filename = tmp_path / "intensities.png"
    pl = vector_field().draw(kind="intensities", drawing="slices", logarithm=2, draw_borders=True, filename=str(filename))
    assert filename.exists()
    pl.close()


@pytest.mark.parametrize("drawing", ["clip", "projections", "slider", "isovalue"])
def test_draw_intensities_other_drawings(drawing):
    with pytest.raises(ValueError, match="'slices' or 'volume'"):
        vector_field().draw(kind="intensities", drawing=drawing, show=False)


@pytest.mark.parametrize("kind", ["intensities", "stokes"])
def test_video_of_panels_is_an_error(kind, tmp_path):
    with pytest.raises(ValueError, match="only drawn with draw"):
        vector_field().video_slices(str(tmp_path / "a.gif"), kind=kind)


@pytest.mark.parametrize("kind", ["intensities", "E", "stokes"])
def test_save_html_of_panels(kind, tmp_path):
    path = vector_field().save_html(str(tmp_path / "folder" / "a"), kind=kind)
    assert path.endswith(".html")
    assert (tmp_path / "folder" / "a.html").stat().st_size > 1000
    with pytest.raises(ValueError, match="only with drawing='slices'"):
        vector_field().save_html(str(tmp_path / "b"), kind=kind, drawing="projections")


def stokes_field():
    """Beam whose polarization changes along x: S1, S2 and S3 take positive and negative values."""
    E = vector_field()
    beam = np.exp(-((E.X - 3 * um) ** 2 + (E.Y + 2 * um) ** 2) / (4 * um) ** 2)
    E.Ex = beam * np.cos(E.X / (6 * um))
    E.Ey = beam * np.sin(E.X / (6 * um)) * np.exp(1j * E.Y / (3 * um))
    return E


@pytest.mark.parametrize("drawing", ["slices", "volume"])
def test_draw_stokes_panels(drawing, monkeypatch):
    """'stokes': S0, S1, S2, S3 in four panels with linked cameras. S0 between 0 and 1; S1, S2, S3, with sign,
    between -1 and 1 (diverging colormap), all divided by the maximum of S0. Two colorbars: S0 and S1-S3."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = stokes_field().draw(kind="stokes", drawing=drawing, show=False)
    assert pl.shape == (1, 4)
    assert all(renderer.camera is pl.renderers[0].camera for renderer in pl.renderers)

    for i, renderer in enumerate(pl.renderers):
        panel = panel_scalars(renderer)
        assert len(panel) == 1
        values, scalar_range = panel[0]
        if i == 0:
            assert scalar_range == (0.0, 1.0)
            assert values.min() >= 0
        else:
            assert scalar_range == (-1.0, 1.0)
            assert values.min() < -0.05 and values.max() > 0.05  # signed values are drawn
    assert len(pl.scalar_bars) == 2
    pl.close()


@pytest.mark.parametrize(
    "layout, shape", [(None, (1, 4)), ((2, 2), (2, 2)), ("2x2", (2, 2)), ("4x1", (4, 1)), ((1, 4), (1, 4)), ((2, 3), (2, 3))]
)
def test_layout_of_the_panels(layout, shape):
    """layout: rows and columns of the panels, with square panels and each title in its panel."""
    options = {} if layout is None else {"layout": layout}
    pl = stokes_field().draw(kind="stokes", drawing="slices", show=False, **options)
    rows, columns = shape
    assert tuple(pl.shape) == shape
    assert tuple(pl.window_size) == (500 * columns, 500 * rows)
    drawn = [len(renderer.actors) > 0 for renderer in pl.renderers]
    assert drawn == [i < 4 for i in range(rows * columns)]


@pytest.mark.parametrize("kind", ["intensities", "E", "poynting_vector", "poynting_vector_averaged"])
@pytest.mark.parametrize("layout, shape", [(None, (1, 3)), ("1x3", (1, 3)), ("3x1", (3, 1)), ((3, 1), (3, 1))])
def test_layout_of_three_panels(kind, layout, shape):
    """The kinds with three panels, in a row (by default) or in a column."""
    pl = vector_field().draw(kind=kind, drawing="slices", show=False, off_screen=True, layout=layout)
    assert tuple(pl.shape) == shape
    assert tuple(pl.window_size) == (500 * shape[1], 500 * shape[0])
    assert all(len(renderer.actors) > 0 for renderer in pl.renderers)
    pl.close()


@pytest.mark.parametrize("layout", [(1, 3), (0, 4), "2by2", (2, 2, 1), 4])
def test_layout_not_valid(layout):
    with pytest.raises(ValueError, match="layout"):
        stokes_field().draw(kind="stokes", drawing="slices", show=False, layout=layout)


def test_draw_stokes_values():
    """The values drawn are S_i / max(S0) (logarithm=0) or log_scale with sign and this reference."""
    from diffractio.utils_drawing import log_scale

    E = stokes_field()
    stokes = E.get("stokes")
    reference = stokes[0].max()
    for logarithm in (0, 2):
        data = utils_drawing3D.panels_data(list(stokes), logarithm)
        for drawn, S in zip(data, stokes):
            expected = S / reference if logarithm == 0 else log_scale(S, logarithm, reference)
            np.testing.assert_allclose(drawn, expected, rtol=1e-12, atol=1e-15)
        assert min(d.min() for d in data[1:]) < 0


def test_draw_stokes_saves_png(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    filename = tmp_path / "stokes.png"
    pl = stokes_field().draw(kind="stokes", drawing="slices", logarithm=1, draw_borders=True, filename=str(filename))
    assert filename.exists()
    pl.close()


@pytest.mark.parametrize("drawing", ["clip", "projections", "slider", "isovalue"])
def test_draw_stokes_other_drawings(drawing):
    with pytest.raises(ValueError, match="'slices' or 'volume'"):
        stokes_field().draw(kind="stokes", drawing=drawing, show=False)


@pytest.mark.parametrize("drawing", ["slices", "volume"])
def test_draw_E_and_EH_3D(drawing):
    """Real part of the components, with sign, E and H divided each one by its maximum, and the cameras linked."""
    x = np.linspace(-2 * um, 2 * um, 12)
    z = np.linspace(0 * um, 3 * um, 10)
    EM = Diffractio("vector", "field", x=x, y=x, z=z, wavelength=0.6 * um)
    values = np.random.default_rng(1).normal(size=(6, len(z), len(x), len(x)))
    EM.Ex, EM.Ey, EM.Ez = values[:3] * (2 + 1j)
    options = {"drawing": drawing, "off_screen": True, "show": False}
    with pytest.raises(ValueError, match="needs the magnetic field"):
        EM.draw(kind="EH", **options)
    with pytest.raises(ValueError, match="needs the magnetic field"):
        EM.draw(kind="H", **options)
    pl = EM.draw(kind="E", **options)
    assert pl.shape == (1, 3)
    pl.close()

    EM.Hx, EM.Hy, EM.Hz = values[3:] * 1e-3
    pl = EM.draw(kind="H", **options)
    assert pl.shape == (1, 3)
    pl.close()
    pl = EM.draw(kind="EH", **options)
    assert pl.shape == (2, 3)
    assert len({id(renderer.camera) for renderer in pl.renderers}) == 1
    pl.close()


def test_data_of_EH_3D(monkeypatch):
    from diffractio import utils_drawing3D

    x = np.linspace(-2 * um, 2 * um, 6)
    z = np.linspace(0 * um, 3 * um, 5)
    EM = Diffractio("vector", "field", x=x, y=x, z=z, wavelength=0.6 * um)
    values = np.random.default_rng(1).normal(size=(6, len(z), len(x), len(x)))
    EM.Ex, EM.Ey, EM.Ez = values[:3] * (2 + 1j)
    EM.Hx, EM.Hy, EM.Hz = values[3:] * 1e-3
    seen = {}
    monkeypatch.setattr(utils_drawing3D, "draw_panels", lambda f, c, titles, *a, **k: seen.update(c=c, t=titles, **k))
    EM.draw(kind="EH", drawing="slices")
    assert seen["t"] == ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"] and all(seen["signed"])
    assert np.allclose(seen["c"][:3], values[:3] / np.abs(values[:3]).max())
    assert np.allclose(seen["c"][3:], values[3:] / np.abs(values[3:]).max())


@pytest.mark.parametrize("kind, layout", [("EH", None), ("stokes", (2, 2)), ("intensities", None)])
def test_sliders_move_the_planes_of_all_the_panels(kind, layout):
    x = np.linspace(-2 * um, 2 * um, 12)
    z = np.linspace(0 * um, 3 * um, 10)
    EM = Diffractio("vector", "field", x=x, y=x, z=z, wavelength=0.6 * um)
    EM.Ex, EM.Ey, EM.Ez, EM.Hx, EM.Hy, EM.Hz = np.random.default_rng(1).normal(size=(6, len(z), 12, 12)) + 0j
    pl = EM.draw(kind=kind, drawing="slices", layout=layout, sliders=True, off_screen=True, show=False)
    widgets = getattr(getattr(pl, "widgets", None), "slider_widgets", None) or pl.slider_widgets
    assert len(widgets) == 3

    def planes(renderer):
        datasets = [getattr(getattr(actor, "mapper", None), "dataset", None) for actor in renderer.actors.values()]
        return [d for d in datasets if isinstance(d, pv.MultiBlock)]

    for axis, (widget, value) in enumerate(zip(widgets, (x[-1], -1.1 * um, 2.2 * um))):
        widget.GetRepresentation().SetValue(value)
        widget.InvokeEvent("InteractionEvent")
        for renderer in pl.renderers:
            data, edges, lines = planes(renderer)
            for mesh in (data[axis], edges[axis]):
                assert mesh.n_points > 0
                assert np.allclose(mesh.points[:, axis], value, atol=1e-4)
            assert np.allclose(lines[(axis + 1) % 3].points[:, axis], value, atol=1e-4)
    pl.close()


@pytest.mark.parametrize("drawing", ["slices", "volume"])
@pytest.mark.parametrize("kind", ["poynting_vector", "poynting_vector_averaged"])
def test_draw_poynting_components(kind, drawing, monkeypatch):
    """Sx, Sy, Sz in three panels with sign: the components of get, with their common maximum."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    received = {}
    original = utils_drawing3D.draw_panels

    def spy(field, components, titles, *args, **kwargs):
        received.update(components=components, titles=titles, signed=kwargs["signed"])
        return original(field, components, titles, *args, **kwargs)

    monkeypatch.setattr(utils_drawing3D, "draw_panels", spy)
    E = vector_field()
    pl = E.draw(kind=kind, drawing=drawing, show=False)
    assert received["titles"] == ["Sx", "Sy", "Sz"] and received["signed"] == [True] * 3
    for drawn, S in zip(received["components"], E.get(kind)):
        np.testing.assert_array_equal(drawn, S)
    assert pl.shape == (1, 3)
    pl.close()


@pytest.mark.parametrize("kind", ["poynting_vector", "poynting_vector_averaged", "poynting_total"])
def test_poynting_needs_H(kind):
    with pytest.raises(ValueError, match="magnetic field H"):
        vector_field(with_H=False).draw(kind=kind, drawing="slices", show=False)


@pytest.mark.parametrize("kind", ["poynting_vector_averaged", "poynting_total"])
def test_save_html_of_poynting(kind, tmp_path):
    pytest.importorskip("trame")
    path = vector_field().save_html(str(tmp_path / "S.html"), kind=kind)
    with open(path, encoding="utf8") as file:
        assert "<html" in file.read().lower()
