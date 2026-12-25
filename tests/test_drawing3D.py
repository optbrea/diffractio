# !/usr/bin/env python3

"""Tests for the 3D drawings with pyvista (utils_drawing3D).

Arrays of Scalar_field_XYZ have shape (len(z), len(y), len(x)). The pyvista grid must have the
coordinates of the field: x, y and z of pyvista are x, y and z of diffractio. The grids have
different numbers of points in x, y and z, and the objects are off-centre, so that any swap of
axes is detected.
"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_drawing3D import pyvista_grid, voxelize_volume_diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 40)
y = np.linspace(-15 * um, 15 * um, 30)
z = np.linspace(0 * um, 60 * um, 61)
center = np.array([10 * um, -5 * um, 40 * um])


def sphere_mask():
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    r2 = (u.X - center[0]) ** 2 + (u.Y - center[1]) ** 2 + (u.Z - center[2]) ** 2
    u.n[r2 < (4 * um) ** 2] = 1.5
    return u


def test_pyvista_grid_coordinates():
    u = sphere_mask()
    grid = pyvista_grid(u, np.abs(u.n))

    assert grid.dimensions == (len(x), len(y), len(z))
    assert np.allclose(grid.bounds, (x[0], x[-1], y[0], y[-1], z[0], z[-1]))

    inside = grid.points[grid["scalars"] > 1.2]
    assert len(inside) == (np.abs(u.n) > 1.2).sum()
    assert np.allclose(inside.mean(axis=0), center, atol=0.5 * um)

    # value at a given point
    iy, ix, iz = 7, 31, 45
    index = grid.find_closest_point((x[ix], y[iy], z[iz]))
    assert grid["scalars"][index] == np.abs(u.n[iz, iy, ix])


def test_voxelize_axes():
    """An asymmetric box from a mesh is placed in its x, y, z positions."""
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    box = pv.Box(bounds=(5, 15, -10, -2, 30, 50)).triangulate()
    u, _ = voxelize_volume_diffractio(u, box, refractive_index=1.5)

    inside = np.abs(u.n) > 1.2
    assert u.n.shape == (len(z), len(y), len(x))
    dx, dy, dz = x[1] - x[0], y[1] - y[0], z[1] - z[0]
    assert abs(u.X[inside].min() - 5) < dx and abs(u.X[inside].max() - 15) < dx
    assert abs(u.Y[inside].min() + 10) < dy and abs(u.Y[inside].max() + 2) < dy
    assert abs(u.Z[inside].min() - 30) < dz and abs(u.Z[inside].max() - 50) < dz


@pytest.mark.parametrize("drawing", ["volume", "clip", "slices", "projections"])
@pytest.mark.parametrize("kind", ["refractive_index", "intensity"])
def test_draw(drawing, kind, tmp_path, monkeypatch):
    """Every drawing works off screen and saves the image."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    u.u = np.exp(-((u.X - center[0]) ** 2 + (u.Y - center[1]) ** 2) / (5 * um) ** 2).astype(complex)
    filename = tmp_path / f"{drawing}_{kind}.png"
    pl = u.draw(kind=kind, drawing=drawing, filename=str(filename))
    assert filename.exists()
    pl.close()


def test_draw_isometric_long_z(monkeypatch):
    """With z much longer than x, y the 3D view is oblique, not along z (tutorial_xyz), with the
    criterion of optics: z (the light) goes to the right, and x up, as in the XZ drawings."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    xs = np.linspace(-50 * um, 50 * um, 32)
    zs = np.linspace(200 * um, 2000 * um, 32)
    u = Diffractio("scalar", "mask", x=xs, y=xs, z=zs, wavelength=wavelength)
    u.u = np.ones_like(u.n, dtype=complex)
    pl = u.draw(kind="intensity", drawing="slices")
    forward = np.array(pl.camera.focal_point) - np.array(pl.camera.position)
    forward = forward / np.linalg.norm(forward)
    up = np.array(pl.camera.up)
    up = up - np.dot(up, forward) * forward  # vertical direction of the screen
    up = up / np.linalg.norm(up)
    right = np.cross(forward, up)  # horizontal direction of the screen
    assert right[2] > 0.9  # z to the right
    assert up[0] > 0.8  # x up
    assert abs(forward[2]) < 0.5  # not along z
    pl.close()


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_video_mp4_plays_in_browsers(tmp_path):
    """The mp4 of video is H.264 with yuv420p, the format that browsers (and readthedocs) play."""
    u = sphere_mask()
    u.u = np.exp(-((u.X - center[0]) ** 2 + (u.Y - center[1]) ** 2) / (5 * um) ** 2).astype(complex)
    filename = str(tmp_path / "video.mp4")
    u.video(filename=filename, fps=10, frame=False)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt",
            "-of",
            "csv=p=0",
            filename,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "h264,yuv420p"
    # the bitrate was 1e6 kbit/s: tens of MB for a short video
    assert os.path.getsize(filename) < 1_000_000


@pytest.mark.parametrize("normal", ["x", "y", "z"])
def test_draw_slider_moves_plane(normal, monkeypatch):
    """drawing='slider': the slider moves the plane along its normal, in real coordinates."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    pl = u.draw(kind="refractive_index", drawing="slider", normal=normal)
    axis = "xyz".index(normal)
    coordinates = (x, y, z)[axis]
    assert len(pl.slider_widgets) == 1
    widget = pl.slider_widgets[0]
    representation = widget.GetRepresentation()
    assert representation.GetMinimumValue() == coordinates[0]
    assert representation.GetMaximumValue() == coordinates[-1]

    # the plane follows the slider while it is dragged, not only when it is released
    value = coordinates[len(coordinates) // 3]
    representation.SetValue(value)
    widget.InvokeEvent("InteractionEvent")
    plane = pl.meshes[-1]  # the plane is the last mesh
    assert np.allclose(plane.bounds[2 * axis : 2 * axis + 2], value)
    pl.close()


def test_draw_isovalue(monkeypatch):
    """drawing='isovalue': isosurface with a slider in the range of the data, that follows the
    slider while it is dragged; options isovalue (initial value) and opacity."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    r2 = (u.X - center[0]) ** 2 + (u.Y - center[1]) ** 2 + (u.Z - center[2]) ** 2
    u.u = np.exp(-r2 / (8 * um) ** 2).astype(complex)  # intensity exp(-2 r2 / w2)
    pl = u.draw(kind="intensity", drawing="isovalue", isovalue=0.2, opacity=0.5)
    widget = pl.slider_widgets[0]
    representation = widget.GetRepresentation()
    assert np.isclose(representation.GetMinimumValue(), 0, atol=1e-6)
    assert np.isclose(representation.GetMaximumValue(), 1)
    assert np.isclose(representation.GetValue(), 0.2)

    def radius(surface):
        return np.sqrt(((surface.points - center) ** 2).sum(axis=1)).mean()

    surface = pl.meshes[-1]
    # pyvista 0.49: some actors (slider, texts) have mapper None, and the dataset of the mapper is
    # not the same Python object as pl.meshes[-1]: the actor is found by its number of points
    # (the other actor with a mapper is the outline, with 8 points)
    actor = next(
        a
        for a in pl.renderer.actors.values()
        if getattr(a, "mapper", None) is not None and a.mapper.dataset.n_points == surface.n_points
    )
    assert np.isclose(actor.prop.opacity, 0.5)
    # intensity 0.2 at r = w sqrt(ln(5) / 2) = 10.1 um
    assert abs(radius(surface) - 8 * um * np.sqrt(np.log(5) / 2)) < 1 * um

    # while dragging: intensity 0.8 at r = w sqrt(ln(1.25) / 2) = 2.7 um
    representation.SetValue(0.8)
    widget.InvokeEvent("InteractionEvent")
    assert abs(radius(pl.meshes[-1]) - 8 * um * np.sqrt(np.log(1.25) / 2)) < 1 * um
    pl.close()


@pytest.mark.parametrize("drawing", ["slices", "projections"])
def test_save_html(drawing, tmp_path, monkeypatch):
    """save_html writes a html file that opens without python, creating the directories,
    and without showing anything."""

    def no_show(*args, **kwargs):
        raise AssertionError("save_html must not show the drawing")

    monkeypatch.setattr(pv.Plotter, "show", no_show)
    u = sphere_mask()
    filename = tmp_path / "new_dir" / "subdir" / "sphere.html"
    path = u.save_html(str(filename), kind="refractive_index", drawing=drawing)

    assert path == str(filename.resolve())
    text = filename.read_text()
    assert text.startswith("<!doctype html>") or text.lower().startswith("<!doctype html>")
    assert "vtk" in text and len(text) > 100_000


@pytest.mark.parametrize("drawing", ["volume", "clip", "slider", "isovalue"])
def test_save_html_drawings_not_exported(drawing, tmp_path):
    """Volumes are not exported by pyvista to html, and sliders need python."""
    u = sphere_mask()
    with pytest.raises(ValueError, match="slices"):
        u.save_html(str(tmp_path / "a.html"), kind="refractive_index", drawing=drawing)
    assert not (tmp_path / "a.html").exists()


def renderer_meshes(pl):
    """Meshes drawn in the active subplot, in the order they were added."""
    return [
        actor.mapper.dataset
        for actor in pl.renderer.actors.values()
        if getattr(actor, "mapper", None) is not None and hasattr(actor.mapper, "dataset")
    ]


def field_with_sphere():
    u = sphere_mask()
    u.u = np.exp(-((u.X - center[0]) ** 2 + (u.Y - center[1]) ** 2) / (5 * um) ** 2).astype(complex)
    return u


@pytest.mark.parametrize("drawing", ["volume", "slices", "slider", "isovalue"])
def test_draw_borders_3D(drawing, monkeypatch):
    """draw_borders: surface of the mask (where n differs from n_background) over the intensity."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = field_with_sphere().draw(kind="intensity", drawing=drawing, draw_borders=True)
    radii = [
        np.sqrt(((m.points - center) ** 2).sum(axis=1))
        for m in pl.meshes
        if isinstance(m, pv.PolyData) and m.n_points > 0 and np.allclose(m.points.mean(axis=0), center, atol=0.5 * um)
    ]
    assert any(abs(r.mean() - 4 * um) < 0.7 * um and r.std() < 0.5 * um for r in radii)
    pl.close()


def test_draw_borders_projections(monkeypatch):
    """In the planes of 'projections' the border is the cut of the surface: a circle of radius 4 um."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = field_with_sphere().draw(
        kind="intensity", drawing="projections", draw_borders=True, slice_center=tuple(center)
    )
    for row, column in ((0, 0), (0, 1), (1, 0)):
        pl.subplot(row, column)
        radii = [
            np.sqrt(((m.points - center) ** 2).sum(axis=1))
            for m in renderer_meshes(pl)
            if isinstance(m, pv.PolyData) and m.n_lines > 0
        ]
        assert any(abs(r.mean() - 4 * um) < 0.7 * um for r in radii)
    pl.close()


def test_draw_borders_without_mask(monkeypatch):
    """Without mask (n = n_background everywhere) nothing is added and nothing fails."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.u = np.ones_like(u.n, dtype=complex)
    pl = u.draw(kind="intensity", drawing="slices", draw_borders=True)
    pl.close()


def test_projections_titles_are_meshes(monkeypatch):
    """The titles of 'projections' are 3D text meshes (exported to html), above the plane."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = field_with_sphere().draw(kind="intensity", drawing="projections")
    pl.subplot(0, 0)  # XY: y is up
    meshes = renderer_meshes(pl)
    plane, title = meshes[0], meshes[-1]
    assert title is not plane and title.n_cells > 0
    assert title.bounds[2] > plane.bounds[3]
    pl.close()


def test_projections_sliders(monkeypatch):
    """projections with sliders=True: a slider in each plane (z in XY, x in ZY, y in ZX) moves the
    plane, its border and the same plane in the 3D panel, while dragged."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = field_with_sphere().draw(kind="intensity", drawing="projections", sliders=True, draw_borders=True)
    assert len(pl.slider_widgets) == 3

    for (row, column), axis in (((0, 0), 2), ((0, 1), 0), ((1, 0), 1)):
        coordinates = (x, y, z)[axis]
        pl.subplot(row, column)
        widget = next(w for w in pl.slider_widgets if w.GetCurrentRenderer() is pl.renderer)
        representation = widget.GetRepresentation()
        assert representation.GetMinimumValue() == coordinates[0]
        assert representation.GetMaximumValue() == coordinates[-1]

        value = center[axis]  # through the centre of the sphere
        representation.SetValue(value)
        widget.InvokeEvent("InteractionEvent")

        plane = renderer_meshes(pl)[0]
        assert np.allclose(plane.bounds[2 * axis : 2 * axis + 2], value, atol=1e-6)
        lines = [m for m in renderer_meshes(pl) if isinstance(m, pv.PolyData) and m.n_lines > 0]
        radii = [np.sqrt(((m.points - center) ** 2).sum(axis=1)).mean() for m in lines]
        assert any(abs(r - 4 * um) < 0.7 * um for r in radii)

        pl.subplot(1, 1)  # 3D panel: one of its planes is at the same position
        planes = [m for m in renderer_meshes(pl) if isinstance(m, pv.PolyData) and m.n_points > 0]
        assert any(np.allclose(m.bounds[2 * axis : 2 * axis + 2], value, atol=1e-6) for m in planes)
    pl.close()


def test_projections_without_sliders(monkeypatch):
    """By default there are no sliders (the static images of the documentation stay clean)."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = field_with_sphere().draw(kind="intensity", drawing="projections")
    assert len(pl.slider_widgets) == 0
    pl.close()


@pytest.mark.parametrize("scale", [None, "equal"])
def test_projections_sliders_plane_stays_visible(scale, monkeypatch):
    """Moving a plane far from its initial position does not leave it out of the clipping range
    of the camera of its panel (the plane disappeared)."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = field_with_sphere().draw(
        kind="intensity", drawing="projections", sliders=True, scale=scale, logarithm=4, window_size=(600, 600)
    )
    pl.render()
    width, height = pl.window_size
    quadrant = (slice(0, height // 2), slice(0, width // 2))  # XY panel

    def drawn():
        return (pl.screenshot(return_img=True)[quadrant].sum(axis=2) < 700).mean()

    pl.subplot(0, 0)
    initial = drawn()
    widget = next(w for w in pl.slider_widgets if w.GetCurrentRenderer() is pl.renderer)
    for value in (z[0], z[-1]):
        widget.GetRepresentation().SetValue(value)
        widget.InvokeEvent("InteractionEvent")
        pl.render()
        assert drawn() > 0.5 * initial
    pl.close()


@pytest.mark.parametrize("normal", ["x", "y", "z"])
def test_draw_slider_at_the_borders(normal, monkeypatch):
    """At the ends of the slider the plane is drawn (a cut just at the border of the box was empty)."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = field_with_sphere()
    pl = u.draw(kind="intensity", drawing="slider", normal=normal)
    widget = pl.slider_widgets[0]
    coordinates = {"x": x, "y": y, "z": z}[normal]
    for value in (coordinates[0], coordinates[-1]):
        widget.GetRepresentation().SetValue(value)
        widget.InvokeEvent("InteractionEvent")
        assert pl.meshes[-1].n_points > 0
    pl.close()


@pytest.mark.parametrize("drawing", ["volume", "projections", "slider", "isovalue"])
def test_draw_window(drawing, monkeypatch):
    """jupyter_backend='window': separate vtk window also inside a notebook. In a notebook pyvista creates
    the plotter off screen and no window can be opened later, whatever jupyter_backend is."""
    monkeypatch.setattr(pv.global_theme, "notebook", True)  # as inside jupyter
    u = sphere_mask()
    u.u = np.ones_like(u.n, dtype=complex)

    pl = u.draw(kind="refractive_index", drawing=drawing, show=False)
    assert pl.notebook and pl.off_screen
    pl.close()

    pl = u.draw(kind="refractive_index", drawing=drawing, show=False, jupyter_backend="window")
    assert not pl.notebook and not pl.off_screen
    pl.close()


@pytest.mark.parametrize("drawing", ["volume", "slices", "projections", "slider"])
def test_draw_scalar_bar(drawing, monkeypatch):
    """The colorbar has no 'scalars' title and labels with 2 decimals, which do not overlap in the
    small 3D panel of 'projections' (the minimum, about 1e-10, was written as 1.59e-10)."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    u.u = np.exp(-((u.X - center[0]) ** 2 + (u.Y - center[1]) ** 2) / (5 * um) ** 2).astype(complex)
    pl = u.draw(kind="intensity", drawing=drawing, show=False)
    assert "scalars" not in pl.scalar_bars
    for bar in pl.scalar_bars.values():
        assert bar.GetLabelFormat() == "%.2f"
    pl.close()


def test_draw_projections_inside_panels(monkeypatch):
    """'projections' with sliders: the sliders (beside the titles) and the last label of the colorbar (at its
    right end) are inside their panels, and the sliders do not take place from the planes."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    u.u = np.ones_like(u.n, dtype=complex)
    pl = u.draw(kind="refractive_index", drawing="projections", sliders=True, show=False)
    for widget in pl.slider_widgets:
        point = widget.GetRepresentation().GetPoint1Coordinate().GetValue()
        x0, y0, x1, y1 = widget.GetCurrentRenderer().GetViewport()
        assert 0.85 <= point[1] / (y1 - y0) <= 0.95  # pyvista scales the point by the size of the panel
    for bar in pl.scalar_bars.values():
        x, width = bar.GetPosition()[0], bar.GetPosition2()[0]
        if bar.GetOrientation() == 0:  # horizontal: the last label is centred at its right end
            assert x + width <= 0.9
        else:  # vertical (3D panel): the labels are at its right
            assert x + width <= 0.92
    # the planes are as large as without sliders
    pl.subplot(0, 0)
    scale_sliders = pl.camera.parallel_scale
    pl.close()
    pl = u.draw(kind="refractive_index", drawing="projections", show=False)
    pl.subplot(0, 0)
    assert scale_sliders == pytest.approx(pl.camera.parallel_scale)
    pl.close()


@pytest.mark.parametrize("half_x", [4, 15])
def test_projections_sliders_do_not_cover_the_titles(half_x, monkeypatch):
    """In a tall and narrow plane the title is near the centre of the panel: the slider starts after it."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    x, y, z = (np.linspace(-a * um, a * um, 16) for a in (half_x, 15, 4))
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=0.6328 * um)
    u.u = np.ones_like(u.u)
    pl = u.draw(kind="intensity", drawing="projections", sliders=True, scale="scaled", show=False)
    for widget in pl.slider_widgets:
        renderer = widget.GetCurrentRenderer()
        x0, _, x1, _ = renderer.GetViewport()
        start = widget.GetRepresentation().GetPoint1Coordinate().GetValue()[0] / (x1 - x0)
        end = widget.GetRepresentation().GetPoint2Coordinate().GetValue()[0] / (x1 - x0)
        assert start < end <= 0.96
        b = renderer.actors["title of the panel"].GetBounds()
        for corner in [(p, q, r) for p in b[:2] for q in b[2:4] for r in b[4:]]:
            renderer.SetWorldPoint(*corner, 1.0)
            renderer.WorldToView()
            assert (renderer.GetViewPoint()[0] + 1) / 2 < start
        # in the image: the bar, gray, is only from start to end
        y0, y1 = renderer.GetViewport()[1::2]
        image = pl.screenshot(return_img=True)[:, :, :3].astype(int)
        height, width = image.shape[:2]
        row = image[int(height * (1 - y0 - 0.92 * (y1 - y0))), int(width * x0) + 3 : int(width * x1) - 3]
        gray = np.flatnonzero((np.ptp(row, axis=1) < 10) & (row[:, 0] > 150) & (row[:, 0] < 200)) / len(row)
        bar = gray[np.searchsorted(gray, start - 0.02) :]
        assert len(bar) and bar[0] == pytest.approx(start, abs=0.02) and np.median(np.diff(bar)) < 0.01
        assert np.count_nonzero(gray < start - 0.02) < 5  # antialiasing of the letters
    pl.close()


def focus_field():
    """Gaussian focus around center, with the sphere of sphere_mask."""
    u = sphere_mask()
    r2 = (u.X - center[0]) ** 2 + (u.Y - center[1]) ** 2
    u.u = np.exp(-r2 / (5 * um) ** 2 - (u.Z - center[2]) ** 2 / (10 * um) ** 2).astype(complex)
    return u


@pytest.mark.parametrize("normal", ["x", "y", "z"])
def test_video_slices_positions(normal):
    """Only the coordinate of normal moves, inside the field; the others stay at slice_center."""
    from diffractio.utils_drawing3D import _video_positions

    u = focus_field()
    fixed = (1 * um, 2 * um, 30 * um)
    centers = _video_positions(u, normal, fixed, np.abs(u.n), num_frames=7)
    axis = "xyz".index(normal)
    coordinates = (x, y, z)[axis]
    moving = [c[axis] for c in centers]
    assert len(centers) == 7
    assert np.all(np.diff(moving) > 0)
    assert coordinates[0] < moving[0] and moving[-1] < coordinates[-1]
    for other in {0, 1, 2} - {axis}:
        assert all(c[other] == fixed[other] for c in centers)


def test_video_slices_positions_max():
    """slice_center='max': the fixed coordinates are those of the maximum of the intensity."""
    from diffractio.utils_drawing3D import _video_positions

    u = focus_field()
    centers = _video_positions(u, "z", "max", u.intensity(), num_frames=3)
    assert np.allclose(centers[0][:2], center[:2], atol=1 * um)


@pytest.mark.parametrize("drawing", ["slices", "projections"])
def test_video_slices_gif(drawing, tmp_path, monkeypatch):
    """A gif that loops, forward and back without repeating the ends, of the size of the window."""
    from PIL import Image

    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    filename = str(tmp_path / "planes.gif")
    path = focus_field().video_slices(
        filename, drawing=drawing, normal="z", num_frames=6, window_size=(200, 150), logarithm=2
    )
    assert path == filename
    with Image.open(path) as gif:
        assert gif.n_frames == 6 + 4
        assert gif.size == (200, 150)
        assert gif.info["loop"] == 0
        frames = []
        for i in range(gif.n_frames):
            gif.seek(i)
            frames.append(np.asarray(gif.convert("RGB"), dtype=float))
    assert np.abs(frames[0] - frames[5]).mean() > 0.5  # the planes move
    np.testing.assert_array_equal(frames[4], frames[6])  # and come back


def test_video_slices_forward_only(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    path = focus_field().video_slices(
        str(tmp_path / "planes.gif"), num_frames=4, back_and_forth=False, window_size=(120, 120)
    )
    with Image.open(path) as gif:
        assert gif.n_frames == 4


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_video_slices_mp4(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    path = focus_field().video_slices(str(tmp_path / "planes.mp4"), num_frames=4, window_size=(161, 121))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,nb_read_frames",
            "-of",
            "csv=p=0",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "h264,yuv420p,6"


@pytest.mark.parametrize("options", [{"drawing": "volume"}, {"normal": "w"}, {"filename": "planes.avi"}])
def test_video_slices_errors(options, tmp_path):
    arguments = {"filename": str(tmp_path / "planes.gif"), "drawing": "slices", "normal": "z"}
    arguments.update(options)
    if not arguments["filename"].startswith(str(tmp_path)):
        arguments["filename"] = str(tmp_path / arguments["filename"])
    with pytest.raises(ValueError):
        focus_field().video_slices(**arguments)


def phase_field(phase_degrees=90):
    """Field with a constant phase in the half y < 0 and zero in y >= 0."""
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.u = np.exp(1j * phase_degrees * np.pi / 180) * (u.Y < 0)
    return u


def test_draw_is_the_3D_drawing(monkeypatch):
    """Scalar_field_XYZ.draw is the 3D drawing, as draw of X, XY and XZ draws their own dimensions."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = sphere_mask().draw(kind="refractive_index", drawing="slices")
    assert isinstance(pl, pv.Plotter)
    pl.close()


def test_draw_XYZ_deprecated(monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    with pytest.warns(DeprecationWarning, match="draw_XYZ"):
        pl = sphere_mask().draw_XYZ(kind="refractive_index", drawing="slices")
    pl.close()


@pytest.mark.parametrize("drawing", ["slices", "projections", "slider"])
@pytest.mark.parametrize("kind", ["phase", "amplitude"])
def test_draw_phase_amplitude_planes(kind, drawing, monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = phase_field().draw(kind=kind, drawing=drawing)
    pl.close()


def test_draw_phase_values(monkeypatch):
    """Phase in degrees, fixed colour range (-180, 180), and NaN (gray) where there is no light."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = phase_field(90).draw(kind="phase", drawing="slider", normal="y", slice_center=(0, -7 * um, 30 * um))
    # the plane is the last mesh added
    assert np.allclose(pl.mesh["scalars"], 90)
    assert np.allclose(pl.mapper.scalar_range, (-180, 180))
    pl.close()

    pl = phase_field(90).draw(kind="phase", drawing="slider", normal="y", slice_center=(0, 7 * um, 30 * um))
    assert np.isnan(pl.mesh["scalars"]).all()  # no light: phase not shown (gray)
    pl.close()


@pytest.mark.parametrize("drawing", ["volume", "clip", "isovalue"])
def test_draw_phase_volume_raises(drawing):
    """The phase is cyclic: -180 and 180 are the same, and a volume with opacity has no sense."""
    with pytest.raises(ValueError, match="phase"):
        phase_field().draw(kind="phase", drawing=drawing)


def test_save_html_phase(tmp_path):
    path = phase_field().save_html(str(tmp_path / "phase.html"), kind="phase", drawing="projections")
    assert os.path.exists(path)


def test_draw_phase_percentage_intensity(monkeypatch):
    """percentage_intensity, as in the XY and XZ drawings: the phase is 0 where the intensity is below
    this fraction of the maximum."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = phase_field(90)
    u.u[u.X > 0] *= 0.1  # intensity 0.01 of the maximum in x > 0
    for percentage, value_weak in ((1e-3, 90), (0.1, np.nan)):
        pl = u.draw(
            kind="phase",
            drawing="slider",
            normal="y",
            slice_center=(0, -7 * um, 30 * um),
            percentage_intensity=percentage,
        )
        plane = pl.mesh
        weak = plane.points[:, 0] > 1 * um
        assert np.allclose(plane["scalars"][weak], value_weak, equal_nan=True)
        assert np.allclose(plane["scalars"][plane.points[:, 0] < -1 * um], 90)
        pl.close()


def test_save_html_without_deprecation_warning(tmp_path):
    """Plotter.export_html is deprecated in pyvista 0.49: the html is exported with plotter.trame.export_html."""
    import warnings

    u = sphere_mask()
    with warnings.catch_warnings():
        warnings.simplefilter("error", pv.PyVistaDeprecationWarning)
        path = u.save_html(str(tmp_path / "sphere.html"), kind="refractive_index", drawing="slices")
    assert "vtk" in open(path).read()


def data_plane_actors(pl):
    """Actors of all the subplots that draw data (planes with 'scalars'), not titles, outlines or borders."""
    actors = []
    for renderer in pl.renderers:
        for actor in renderer.actors.values():
            dataset = getattr(getattr(actor, "mapper", None), "dataset", None)
            if dataset is None or not hasattr(actor, "prop"):
                continue
            blocks = list(dataset) if isinstance(dataset, pv.MultiBlock) else [dataset]
            if all("scalars" in block.array_names for block in blocks) and isinstance(blocks[0], pv.PolyData):
                actors.append(actor)
    return actors


@pytest.mark.parametrize("drawing", ["slices", "projections", "slider"])
def test_data_planes_without_lighting(drawing, monkeypatch):
    """The planes with data are drawn without lighting: their color is the value, not shaded by the light
    (a white value was drawn gray in the planes facing away from the light)."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    pl = field_with_sphere().draw(kind="intensity", drawing=drawing)
    actors = data_plane_actors(pl)
    assert actors
    assert all(actor.prop.lighting is False for actor in actors)
    pl.close()


@pytest.mark.parametrize("kind", ["intensities", "stokes"])
def test_panel_planes_without_lighting(kind, monkeypatch):
    from diffractio.utils_drawing3D import draw_panels

    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = field_with_sphere()
    intensity = np.abs(u.u) ** 2
    signed = [False, True] if kind == "stokes" else None
    pl = draw_panels(u, [intensity, intensity * u.X / x[-1]], ["a", "b"], "slices", signed=signed, show=False)
    actors = data_plane_actors(pl)
    assert len(actors) == 2
    assert all(actor.prop.lighting is False for actor in actors)
    pl.close()


def test_voxelize_without_deprecation_warning():
    """voxelize_volume_diffractio used mesh.extract_geometry, deprecated in pyvista 0.49 (B131)."""
    import warnings

    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    box = pv.Box(bounds=(5, 15, -10, -2, 30, 50)).triangulate()
    with warnings.catch_warnings():
        warnings.simplefilter("error", pv.PyVistaDeprecationWarning)
        u, _ = voxelize_volume_diffractio(u, box, refractive_index=1.5)
    assert (np.abs(u.n) > 1.2).any()


def test_outline_after_clip_scene_traversal():
    """A trame backend walks the scene of drawing 'clip' and receives the vtkOutlineFilter of the
    clip plane widget: if vtkFiltersModeling was not imported yet, VTK binds that name to
    vtkPolyDataAlgorithm for the whole process and later outlines ('slider', 'isovalue') fail (B134)."""
    code = """
import numpy as np
import pyvista as pv
import diffractio.utils_drawing3D

pl = pv.Plotter(off_screen=True)
grid = pv.ImageData(dimensions=(5, 5, 5))
grid["s"] = np.arange(125.0)
pl.add_volume_clip_plane(grid, normal="z")
props = pl.renderer.GetViewProps()
props.InitTraversal()
for _ in range(props.GetNumberOfItems()):
    prop = props.GetNextProp()
    mapper = prop.GetMapper() if hasattr(prop, "GetMapper") else None
    if mapper is not None and mapper.GetNumberOfInputPorts() and mapper.GetInputConnection(0, 0):
        mapper.GetInputAlgorithm()
pl.close()
print(grid.outline().n_points)
"""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "8"


def _plane_lighting(pl) -> list[bool]:
    """Lighting of the actors with scalars (the planes), not of the outlines and borders."""
    return [
        actor.prop.lighting
        for renderer in pl.renderers
        for actor in renderer.actors.values()
        if getattr(actor, "mapper", None) is not None
        and actor.mapper.scalar_visibility
        and actor.mapper.dataset is not None
    ]


@pytest.mark.parametrize("drawing", ["slices", "projections", "slider"])
@pytest.mark.parametrize("kind", ["refractive_index", "intensity"])
def test_planes_without_light_and_with_border(drawing, kind, monkeypatch):
    """B158: with the colormap of the refractive index the background (n = 1) is white, as the window, and the
    planes could not be seen. With light, the planes facing away were gray. Now all the planes are drawn without
    light (the color is the value) and each 3D plane has a border, a line without scalars."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    if kind == "intensity":
        u.u = np.exp(-((u.X - center[0]) ** 2 + (u.Y - center[1]) ** 2) / (5 * um) ** 2).astype(complex)
    pl = u.draw(kind=kind, drawing=drawing, show=False)
    assert not any(_plane_lighting(pl))
    meshes = []
    for renderer in pl.renderers:
        for actor in renderer.actors.values():
            dataset = getattr(getattr(actor, "mapper", None), "dataset", None)
            meshes.extend(dataset if isinstance(dataset, pv.MultiBlock) else [dataset])  # 'slices': one per plane
    borders = [
        mesh
        for mesh in meshes
        if isinstance(mesh, pv.PolyData) and mesh.n_cells and mesh.n_lines == mesh.n_cells and not mesh.array_names
    ]
    assert borders
    pl.close()


@pytest.mark.parametrize("drawing", ["slices", "projections", "slider"])
def test_drawing_fills_the_panels(drawing, monkeypatch):
    """The camera of each panel frames what is drawn (_fit_view): reset_camera of pyvista left wide margins and
    the 3D drawings looked small. What is drawn takes at least 80 % of the free part of the panel in one
    direction and is inside it. Of several planes together, the corners of each one (_prop_corners)."""
    from diffractio.utils_drawing3D import _prop_corners, _reserved_margins

    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    pl = u.draw(kind="refractive_index", drawing=drawing, show=False)
    for renderer in pl.renderers:
        props = renderer.GetViewProps()
        props.InitTraversal()
        points = []
        for _ in range(props.GetNumberOfItems()):
            prop = props.GetNextProp()
            if not (prop.IsA("vtkProp3D") and prop.GetVisibility()):
                continue
            for corner in _prop_corners(prop, prop.GetBounds()):
                renderer.SetWorldPoint(*corner, 1.0)
                renderer.WorldToView()
                points.append(renderer.GetViewPoint()[:2])
        points = np.array(points)
        left, right, bottom, top = _reserved_margins(pl, renderer)
        free = np.array((2 - 2 * left - 2 * right, 2 - 2 * bottom - 2 * top))
        assert np.max(np.ptp(points, axis=0) / free) >= 0.8
        assert points[:, 0].min() >= -1 + 2 * left - 1e-6 and points[:, 0].max() <= 1 - 2 * right + 1e-6
        assert points[:, 1].min() >= -1 + 2 * bottom - 1e-6 and points[:, 1].max() <= 1 - 2 * top + 1e-6
    pl.close()


@pytest.mark.parametrize("off_screen, notebook, closed", [(False, False, 1), (True, False, 0), (False, True, 0)])
def test_the_separate_window_is_closed(off_screen, notebook, closed):
    """B204: after show, a separate window is closed (it stayed in the screen, frozen); the other plotters are not."""
    from types import SimpleNamespace

    from diffractio.utils_drawing3D import _save_and_show

    pl = pv.Plotter(off_screen=True)
    calls = []
    fake = SimpleNamespace(
        scalar_bars={}, renderers=[], background_color=pl.background_color, off_screen=off_screen, notebook=notebook,
        show=lambda **kwargs: calls.append("show"), close=lambda: calls.append("close"),
    )
    pl.close()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("diffractio.utils_drawing3D._fit_view", lambda pl: None)
        patch.setattr("diffractio.utils_drawing3D._sliders_after_titles", lambda pl: None)
        _save_and_show(fake, "", True, "window")
    assert calls == ["show"] + ["close"] * closed
