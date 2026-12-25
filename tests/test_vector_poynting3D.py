# !/usr/bin/env python3

"""3D drawings of the time averaged Poynting vector <S> = 1/2 Re(E x H*) of Vector_field_XYZ with pyvista:
arrows and streamlines (Vector_field_XYZ.draw_poynting, utils_drawing3D.vector_arrows, vector_streamlines and
draw_vectors).
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from diffractio import degrees, um, utils_drawing3D
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-10 * um, 10 * um, 21)
y = np.linspace(-8 * um, 8 * um, 17)
z = np.linspace(0 * um, 30 * um, 31)


def tilted_field(theta=20 * degrees, with_H=True):
    """Gaussian beam whose <S> is along (sin theta, 0, cos theta): E = a (cos theta, 0, -sin theta), H = a (0, 1, 0)."""
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    a = np.exp(-(E.X**2 + E.Y**2) / (5 * um) ** 2)
    E.Ex, E.Ey, E.Ez = a * np.cos(theta), 0 * a, -a * np.sin(theta)
    if with_H:
        E.Hx, E.Hy, E.Hz = 0 * a, a, 0 * a
    return E


def test_poynting_of_the_tilted_field():
    E = tilted_field(30 * degrees)
    Sx, Sy, Sz = E.get("poynting_vector_averaged")
    S = np.sqrt(Sx**2 + Sy**2 + Sz**2)
    inside = S > 0.01 * S.max()
    np.testing.assert_allclose(np.arctan2(Sx[inside], Sz[inside]), 30 * degrees, atol=1e-12)
    np.testing.assert_allclose(Sy, 0, atol=1e-15)


def sampled(num_arrows):
    """Indexes of the arrows along z, y, x (the axes of the arrays): one every step pixels, through the central
    pixel."""
    steps = [int(np.ceil(len(c) / n)) for c, n in zip((x, y, z), num_arrows)]
    starts = [(len(c) // 2) % step for c, step in zip((x, y, z), steps)]
    return steps, (
        slice(starts[2], None, steps[2]),
        slice(starts[1], None, steps[1]),
        slice(starts[0], None, steps[0]),
    )


def test_arrows_positions_and_directions():
    """One arrow every step pixels (through the centre), only where |<S>| >= percentage_intensity of its maximum in
    the plane z, along <S>, of the same length (size_arrow times the separation) and colored by |<S>| / max."""
    E = tilted_field(20 * degrees)
    vectors = E.get("poynting_vector_averaged")
    arrows = utils_drawing3D.vector_arrows(E, vectors, num_arrows=(7, 6, 10), percentage_intensity=0.1, scale=(1, 1, 1))

    S = np.sqrt(sum(v**2 for v in vectors))
    steps, sl = sampled((7, 6, 10))
    expected = S[sl] >= 0.1 * S.max(axis=(1, 2))[sl[0]][:, None, None]
    assert arrows.n_points == expected.sum()

    X, Y, Z = E.X, E.Y, E.Z
    points = np.stack((X[sl][expected], Y[sl][expected], Z[sl][expected]), axis=1)
    np.testing.assert_allclose(np.sort(arrows.points, axis=0), np.sort(points, axis=0), atol=1e-9)

    directions = arrows["vectors"] / np.linalg.norm(arrows["vectors"], axis=1)[:, None]
    np.testing.assert_allclose(directions, [[np.sin(20 * degrees), 0, np.cos(20 * degrees)]] * arrows.n_points, atol=1e-9)
    lengths = np.linalg.norm(arrows["vectors"], axis=1)
    separation = min(steps[0] * (x[1] - x[0]), steps[1] * (y[1] - y[0]), steps[2] * (z[1] - z[0]))
    np.testing.assert_allclose(lengths, 0.8 * separation)
    assert 0 < arrows["magnitude"].min() and arrows["magnitude"].max() <= 1


def test_arrows_threshold_in_each_plane():
    """A focused beam: the field before the focus is much weaker than at the focus, but it has arrows, since the
    threshold is relative to the maximum of each plane z."""
    E = tilted_field(0)
    focus = 1 + 99 * np.exp(-((E.Z - 15 * um) ** 2) / (2 * um) ** 2)  # |<S>| 100 times larger at z = 15 um
    E.Ex, E.Hy = E.Ex * np.sqrt(focus), E.Hy * np.sqrt(focus)
    vectors = E.get("poynting_vector_averaged")
    arrows = utils_drawing3D.vector_arrows(E, vectors, num_arrows=(7, 6, 10), percentage_intensity=0.1)
    steps, sl = sampled((7, 6, 10))
    planes = z[sl[0]]
    assert set(np.round(arrows.points[:, 2], 6)) == set(np.round(planes, 6))
    assert arrows["magnitude"].min() < 0.02  # far from the focus, colored weak


def test_arrows_proportional():
    E = tilted_field()
    vectors = E.get("poynting_vector_averaged")
    arrows = utils_drawing3D.vector_arrows(E, vectors, num_arrows=10, percentage_intensity=0.1, proportional=True)
    lengths = np.linalg.norm(arrows["vectors"], axis=1)
    np.testing.assert_allclose(lengths / lengths.max(), arrows["magnitude"] / arrows["magnitude"].max(), rtol=1e-9)


def test_arrows_with_scale():
    """With a scale (sx, sy, sz) of the drawing, the arrows are placed in the scaled coordinates and follow the
    scaled direction (sx Sx, sy Sy, sz Sz): they are not deformed, as they would be with set_scale."""
    E = tilted_field(20 * degrees)
    vectors = E.get("poynting_vector_averaged")
    scale = (2.0, 2.0, 0.5)
    arrows = utils_drawing3D.vector_arrows(E, vectors, num_arrows=8, scale=scale)
    plain = utils_drawing3D.vector_arrows(E, vectors, num_arrows=8, scale=(1, 1, 1))
    np.testing.assert_allclose(arrows.points, plain.points * np.array(scale), atol=1e-9)

    direction = np.array([2 * np.sin(20 * degrees), 0, 0.5 * np.cos(20 * degrees)])
    direction = direction / np.linalg.norm(direction)
    directions = arrows["vectors"] / np.linalg.norm(arrows["vectors"], axis=1)[:, None]
    np.testing.assert_allclose(directions, [direction] * arrows.n_points, atol=1e-9)


@pytest.mark.parametrize("theta", [0 * degrees, 20 * degrees])
def test_streamlines_follow_poynting(theta):
    """With <S> along (sin theta, 0, cos theta) the streamlines are straight lines with dx/dz = tan theta, y
    constant, that start at the plane seed_z (the first one) where the irradiance is high."""
    E = tilted_field(theta)
    vectors = E.get("poynting_vector_averaged")
    lines = utils_drawing3D.vector_streamlines(E, vectors, num_streamlines=20, percentage_intensity=0.1)
    assert lines.n_lines >= 10
    for i in range(lines.n_lines):
        points = lines.get_cell(i).points
        assert points[:, 2].min() == pytest.approx(z[0], abs=1e-6)
        assert np.ptp(points[:, 2]) > 0.3 * (z[-1] - z[0])
        np.testing.assert_allclose(points[:, 1], points[0, 1], atol=1e-6)
        slope = np.polyfit(points[:, 2], points[:, 0], 1)[0]
        assert slope == pytest.approx(np.tan(theta), abs=2e-3)
    assert "magnitude" in lines.array_names


def test_streamlines_seed_plane():
    E = tilted_field(0)
    vectors = E.get("poynting_vector_averaged")
    lines = utils_drawing3D.vector_streamlines(E, vectors, num_streamlines=20, seed_z=10 * um)
    starts = [lines.get_cell(i).points[:, 2].min() for i in range(lines.n_lines)]
    np.testing.assert_allclose(starts, 10 * um, atol=1e-6)


@pytest.mark.parametrize("drawing", ["arrows", "streamlines"])
def test_draw_poynting(drawing, monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    E = tilted_field()
    E.n[(E.X**2 + E.Y**2 + (E.Z - 15 * um) ** 2) < (4 * um) ** 2] = 1.5
    pl = E.draw_poynting(drawing=drawing, draw_borders=True, has_grid=True, show=False)
    meshes = [a.mapper.dataset for a in pl.renderer.actors.values() if getattr(a, "mapper", None) is not None]
    with_magnitude = [m for m in meshes if m is not None and "magnitude" in m.array_names]
    assert len(with_magnitude) == 1 and with_magnitude[0].n_points > 0
    pl.close()


def test_draw_poynting_saves_png(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    filename = tmp_path / "poynting.png"
    pl = tilted_field().draw_poynting(drawing="arrows", logarithm=1, filename=str(filename))
    assert filename.exists()
    pl.close()


def test_draw_poynting_without_H():
    with pytest.raises(ValueError, match="H has not been computed"):
        tilted_field(with_H=False).draw_poynting(show=False)


def test_draw_poynting_unknown_drawing():
    with pytest.raises(ValueError, match="'arrows' or 'streamlines'"):
        tilted_field().draw_poynting(drawing="volume", show=False)


@pytest.mark.parametrize("drawing, options, opacity", [("arrows", {}, 1), ("streamlines", {}, 0.4), ("streamlines", {"opacity": 0.8}, 0.8)])
def test_opacity_of_the_lines(drawing, options, opacity, monkeypatch):
    """The streamlines are transparent by default, the arrows are not, and opacity changes it."""
    seen = []
    original = utils_drawing3D.pv.Plotter.add_mesh
    monkeypatch.setattr(
        utils_drawing3D.pv.Plotter, "add_mesh", lambda pl, mesh, **k: seen.append(k) or original(pl, mesh, **k)
    )
    pl = tilted_field().draw_poynting(drawing=drawing, show=False, off_screen=True, **options)
    pl.close()
    assert seen[0]["opacity"] == opacity


def test_arrows_proportional_logarithm():
    """With logarithm the length follows the logarithmic scale, the same as the color, and the weak arrows are longer."""
    from diffractio.utils_drawing import log_scale

    E = tilted_field()
    options = {"num_arrows": 10, "percentage_intensity": 0.01, "proportional": True}
    vectors = E.get("poynting_vector_averaged")
    linear = utils_drawing3D.vector_arrows(E, vectors, **options)
    arrows = utils_drawing3D.vector_arrows(E, vectors, logarithm=3, **options)
    colors = log_scale(arrows["magnitude"], 3, 1.0)
    np.testing.assert_allclose(arrows["length"] / arrows["length"].max(), colors / colors.max(), rtol=1e-9)
    assert arrows["length"].max() == pytest.approx(linear["length"].max())
    assert np.all(arrows["length"] >= linear["length"] * (1 - 1e-9))
