# !/usr/bin/env python3

"""Tests for the 3D drawings with pyvista (utils_drawing3D).

Arrays of Scalar_field_XYZ have shape (len(y), len(x), len(z)). The pyvista grid must have the
coordinates of the field: x, y and z of pyvista are x, y and z of diffractio. The grids have
different numbers of points in x, y and z, and the objects are off-centre, so that any swap of
axes is detected.
"""

import os
import shutil
import subprocess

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
    u = Diffractio('scalar', 'mask', x=x, y=y, z=z, wavelength=wavelength)
    r2 = (u.X - center[0])**2 + (u.Y - center[1])**2 + (u.Z - center[2])**2
    u.n[r2 < (4 * um)**2] = 1.5
    return u


def test_pyvista_grid_coordinates():
    u = sphere_mask()
    grid = pyvista_grid(u, np.abs(u.n))

    assert grid.dimensions == (len(x), len(y), len(z))
    assert np.allclose(grid.bounds, (x[0], x[-1], y[0], y[-1], z[0], z[-1]))

    inside = grid.points[grid['scalars'] > 1.2]
    assert len(inside) == (np.abs(u.n) > 1.2).sum()
    assert np.allclose(inside.mean(axis=0), center, atol=0.5 * um)

    # value at a given point
    iy, ix, iz = 7, 31, 45
    index = grid.find_closest_point((x[ix], y[iy], z[iz]))
    assert grid['scalars'][index] == np.abs(u.n[iy, ix, iz])


def test_voxelize_axes():
    """An asymmetric box from a mesh is placed in its x, y, z positions."""
    u = Diffractio('scalar', 'mask', x=x, y=y, z=z, wavelength=wavelength)
    box = pv.Box(bounds=(5, 15, -10, -2, 30, 50)).triangulate()
    u, _ = voxelize_volume_diffractio(u, box, refractive_index=1.5)

    inside = np.abs(u.n) > 1.2
    assert u.n.shape == (len(y), len(x), len(z))
    dx, dy, dz = x[1] - x[0], y[1] - y[0], z[1] - z[0]
    assert abs(u.X[inside].min() - 5) < dx and abs(u.X[inside].max() - 15) < dx
    assert abs(u.Y[inside].min() + 10) < dy and abs(u.Y[inside].max() + 2) < dy
    assert abs(u.Z[inside].min() - 30) < dz and abs(u.Z[inside].max() - 50) < dz


@pytest.mark.parametrize("drawing", ["volume", "clip", "slices", "projections"])
@pytest.mark.parametrize("kind", ["refractive_index", "intensity"])
def test_draw_XYZ(drawing, kind, tmp_path, monkeypatch):
    """Every drawing works off screen and saves the image."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    u.u = np.exp(-((u.X - center[0])**2 + (u.Y - center[1])**2) / (5 * um)**2).astype(complex)
    filename = tmp_path / f"{drawing}_{kind}.png"
    pl = u.draw_XYZ(kind=kind, drawing=drawing, filename=str(filename))
    assert filename.exists()
    pl.close()


def test_draw_XYZ_isometric_long_z(monkeypatch):
    """With z much longer than x, y the 3D view is isometric, not along z (tutorial_xyz)."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    xs = np.linspace(-50 * um, 50 * um, 32)
    zs = np.linspace(200 * um, 2000 * um, 32)
    u = Diffractio('scalar', 'mask', x=xs, y=xs, z=zs, wavelength=wavelength)
    u.u = np.ones_like(u.n, dtype=complex)
    pl = u.draw_XYZ(kind='intensity', drawing='slices')
    direction = np.array(pl.camera.position) - np.array(pl.camera.focal_point)
    direction = direction / np.linalg.norm(direction)
    assert np.allclose(direction, np.ones(3) / np.sqrt(3), atol=1e-6)
    pl.close()


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_video_mp4_plays_in_browsers(tmp_path):
    """The mp4 of video is H.264 with yuv420p, the format that browsers (and readthedocs) play."""
    u = sphere_mask()
    u.u = np.exp(-((u.X - center[0])**2 + (u.Y - center[1])**2) / (5 * um)**2).astype(complex)
    filename = str(tmp_path / "video.mp4")
    u.video(filename=filename, fps=10, frame=False)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name,pix_fmt", "-of", "csv=p=0", filename],
                           capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == "h264,yuv420p"
    # the bitrate was 1e6 kbit/s: tens of MB for a short video
    assert os.path.getsize(filename) < 1_000_000


@pytest.mark.parametrize("normal", ["x", "y", "z"])
def test_draw_XYZ_slider_moves_plane(normal, monkeypatch):
    """drawing='slider': the slider moves the plane along its normal, in real coordinates."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    pl = u.draw_XYZ(kind='refractive_index', drawing='slider', normal=normal)
    axis = 'xyz'.index(normal)
    coordinates = (x, y, z)[axis]
    assert len(pl.slider_widgets) == 1
    widget = pl.slider_widgets[0]
    representation = widget.GetRepresentation()
    assert representation.GetMinimumValue() == coordinates[0]
    assert representation.GetMaximumValue() == coordinates[-1]

    # the plane follows the slider while it is dragged, not only when it is released
    value = coordinates[len(coordinates) // 3]
    representation.SetValue(value)
    widget.InvokeEvent('InteractionEvent')
    plane = pl.meshes[-1]  # the plane is the last mesh
    assert np.allclose(plane.bounds[2 * axis:2 * axis + 2], value)
    pl.close()


def test_draw_XYZ_isovalue(monkeypatch):
    """drawing='isovalue': isosurface with a slider in the range of the data."""
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    u = sphere_mask()
    pl = u.draw_XYZ(kind='refractive_index', drawing='isovalue')
    assert len(pl.slider_widgets) == 1
    widget = pl.slider_widgets[0]
    representation = widget.GetRepresentation()
    assert np.isclose(representation.GetMinimumValue(), 1)
    assert np.isclose(representation.GetMaximumValue(), 1.5)

    # the isosurface follows the slider while it is dragged: at 1.2 it is the sphere
    representation.SetValue(1.2)
    widget.InvokeEvent('InteractionEvent')
    surface = pl.meshes[-1]
    assert surface.n_points > 0
    assert np.allclose(np.mean(surface.points, axis=0), center, atol=0.5 * um)
    pl.close()
