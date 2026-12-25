# !/usr/bin/env python3

"""3D drawing of the polarization ellipses of Vector_field_XYZ with pyvista (Vector_field_XYZ.draw_ellipses,
utils_drawing3D.polarization_ellipses).

At each point the electric field E(t) = Re(E exp(-i w t)) draws an ellipse, in 3D when Ez is not 0.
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
NUM_POINTS = 48


def uniform_field(jones, with_gauss=True):
    """Field with the polarization jones = (Ex, Ey, Ez) at all the points, with a gaussian amplitude."""
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    a = np.exp(-(E.X**2 + E.Y**2) / (5 * um) ** 2) if with_gauss else np.ones_like(E.X)
    E.Ex, E.Ey, E.Ez = (a * component + 0j for component in jones)
    return E


def ellipses_of(E, **kwargs):
    kwargs.setdefault("num_points", NUM_POINTS)
    return utils_drawing3D.polarization_ellipses(E, (E.Ex, E.Ey, E.Ez), **kwargs)


def per_ellipse(ellipses, name=None):
    """Points (or a point array) of the ellipses, shape (number of ellipses, NUM_POINTS, ...)."""
    data = ellipses.points if name is None else np.asarray(ellipses[name])
    return data.reshape(ellipses.n_lines, NUM_POINTS, *data.shape[1:])


def test_circular_polarization():
    """Ex = 1, Ey = i: circles of radius size_ellipse times half the separation, in the planes z, with
    handedness S3 / |E|^2 = -1 (the sign of S3 of 'stokes')."""
    E = uniform_field((1, 1j, 0))
    ellipses, _ = ellipses_of(E, z0s=[5 * um, 20 * um], num_ellipses=(5, 4), size_ellipse=0.8)

    steps = (int(np.ceil(len(x) / 5)), int(np.ceil(len(y) / 4)))
    separation = min(steps[0] * (x[1] - x[0]), steps[1] * (y[1] - y[0]))
    points = per_ellipse(ellipses)
    centers = points.mean(axis=1)
    radii = np.linalg.norm(points - centers[:, None, :], axis=2)
    np.testing.assert_allclose(radii, 0.8 * separation / 2, rtol=1e-9)
    np.testing.assert_allclose(points[:, :, 2] - centers[:, None, 2], 0, atol=1e-9)
    assert set(np.round(centers[:, 2], 6)) == {5.0, 20.0}
    np.testing.assert_allclose(ellipses["handedness"], -1, atol=1e-9)


def test_linear_polarization():
    """Linear polarization at 30 degrees: segments along (cos 30, sin 30, 0), handedness 0."""
    E = uniform_field((np.cos(30 * degrees), np.sin(30 * degrees), 0))
    ellipses, _ = ellipses_of(E, z0s=[10 * um], num_ellipses=4)
    points = per_ellipse(ellipses)
    offsets = points - points.mean(axis=1)[:, None, :]
    direction = np.array([np.cos(30 * degrees), np.sin(30 * degrees), 0])
    np.testing.assert_allclose(np.cross(offsets, direction), 0, atol=1e-9)
    np.testing.assert_allclose(ellipses["handedness"], 0, atol=1e-9)


@pytest.mark.parametrize("transverse", [False, True])
def test_longitudinal_component(transverse):
    """E = (1, 0, i): the ellipse is a circle in the plane XZ; with transverse=True only (Ex, Ey) is drawn, a
    segment along x."""
    E = uniform_field((1, 0, 1j))
    ellipses, _ = ellipses_of(E, z0s=[10 * um], num_ellipses=4, transverse=transverse)
    points = per_ellipse(ellipses)
    offsets = points - points.mean(axis=1)[:, None, :]
    np.testing.assert_allclose(offsets[:, :, 1], 0, atol=1e-9)
    if transverse:
        np.testing.assert_allclose(offsets[:, :, 2], 0, atol=1e-9)
    else:
        np.testing.assert_allclose(np.ptp(offsets[:, :, 2], axis=1), np.ptp(offsets[:, :, 0], axis=1), rtol=1e-6)


def test_rotation_cones():
    """One cone per ellipse, at E(t=0) = Re(E), pointing as dE/dt(0) = Im(E) (time dependence exp(-i w t))."""
    jones = np.array([1, 0.5j, 0.2])
    E = uniform_field(jones, with_gauss=False)
    ellipses, cones = ellipses_of(E, z0s=[10 * um], num_ellipses=3)
    assert cones.n_points == ellipses.n_lines
    directions = cones["vectors"] / np.linalg.norm(cones["vectors"], axis=1)[:, None]
    expected = np.imag(jones) / np.linalg.norm(np.imag(jones))
    np.testing.assert_allclose(directions, [expected] * cones.n_points, atol=1e-9)
    starts = per_ellipse(ellipses)[:, 0, :]
    np.testing.assert_allclose(np.sort(cones.points, axis=0), np.sort(starts, axis=0), atol=1e-9)


def test_threshold_in_each_plane_and_default_planes():
    """Ellipses where |E|^2 >= percentage_intensity of its maximum in the plane z; by default 5 planes."""
    E = uniform_field((1, 1j, 0))
    E.Ex[15:] *= 0.01  # much weaker field after z = 15 um: it also has ellipses
    E.Ey[15:] *= 0.01
    ellipses, _ = ellipses_of(E, num_ellipses=(5, 4), percentage_intensity=0.1)
    centers = per_ellipse(ellipses).mean(axis=1)
    planes = np.unique(np.round(centers[:, 2], 6))
    assert len(planes) == 5 and planes.max() > 15

    intensity = np.abs(E.Ex) ** 2 + np.abs(E.Ey) ** 2
    iz = int(np.argmin(np.abs(z - planes[0])))
    steps = (int(np.ceil(len(x) / 5)), int(np.ceil(len(y) / 4)))
    sl = (slice((len(y) // 2) % steps[1], None, steps[1]), slice((len(x) // 2) % steps[0], None, steps[0]))
    expected = (intensity[iz][sl] >= 0.1 * intensity[iz].max()).sum()
    assert np.sum(np.isclose(centers[:, 2], planes[0])) == expected
    assert per_ellipse(ellipses, "intensity").max() <= 1 and per_ellipse(ellipses, "intensity").min() < 0.02


@pytest.mark.parametrize("color", ["intensity", "handedness"])
def test_draw_ellipses(color, monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    E = uniform_field((1, 0.5 + 0.5j, 0.3j))
    E.n[(E.X**2 + E.Y**2 + (E.Z - 15 * um) ** 2) < (4 * um) ** 2] = 1.5
    pl = E.draw_ellipses(z0s=[5 * um, 25 * um], color=color, draw_borders=True, has_grid=True, show=False)
    meshes = [a.mapper.dataset for a in pl.renderer.actors.values() if getattr(a, "mapper", None) is not None]
    assert any(m is not None and m.n_lines > 0 and "handedness" in m.array_names for m in meshes)
    pl.close()


def test_draw_ellipses_saves_png(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    filename = tmp_path / "ellipses.png"
    pl = uniform_field((1, 1j, 0)).draw_ellipses(logarithm=1, filename=str(filename))
    assert filename.exists()
    pl.close()


def test_draw_ellipses_unknown_color():
    with pytest.raises(ValueError, match="'intensity' or 'handedness'"):
        uniform_field((1, 0, 0)).draw_ellipses(color="phase", show=False)


@pytest.mark.parametrize("jones, counterclockwise", [((1, 1j, 0), True), ((1, -1j, 0), False)])
def test_handedness_and_sense_of_rotation(jones, counterclockwise):
    """handedness < 0 (S3 < 0): E(t) rotates counterclockwise seen from +z; > 0: clockwise."""
    E = uniform_field(jones)
    ellipses, cones = ellipses_of(E, z0s=[10 * um], num_ellipses=3)
    offsets = per_ellipse(ellipses) - per_ellipse(ellipses).mean(axis=1)[:, None, :]
    turn = np.cross(offsets[:, 0, :], offsets[:, 1, :])[:, 2]  # from t = 0 to the next point
    cone_turn = np.cross(offsets[:, 0, :], cones["vectors"])[:, 2]
    assert np.all((turn > 0) == counterclockwise) and np.all((cone_turn > 0) == counterclockwise)
    assert np.all((np.asarray(ellipses["handedness"]) < 0) == counterclockwise)


def test_limits():
    """x_limits, y_limits: the ellipses are sampled only in this region (to see a small focus), num_ellipses in it."""
    E = uniform_field((1, 1j, 0), with_gauss=False)
    limits = {"x_limits": (-3 * um, 3 * um), "y_limits": (-2 * um, 4 * um)}
    ellipses, _ = ellipses_of(E, z0s=[10 * um], num_ellipses=(3, 3), **limits)
    centers = per_ellipse(ellipses).mean(axis=1)
    assert np.all((centers[:, 0] >= -3 * um - 1e-9) & (centers[:, 0] <= 3 * um + 1e-9))
    assert np.all((centers[:, 1] >= -2 * um - 1e-9) & (centers[:, 1] <= 4 * um + 1e-9))
    assert ellipses.n_lines == 9
    assert np.any(np.isclose(centers[:, 0], 0)) and np.any(np.isclose(centers[:, 1], 1 * um))  # through the centre
    # the separation is that of the region: 7 points along x, every 3 pixels (3 um)
    radii = np.linalg.norm(per_ellipse(ellipses) - centers[:, None, :], axis=2)
    np.testing.assert_allclose(radii, 0.8 * 3 * um / 2, rtol=1e-9)


def test_draw_ellipses_with_limits(monkeypatch):
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    E = uniform_field((1, 1j, 0))
    limits = (-3 * um, 3 * um)
    pl = E.draw_ellipses(z0s=[10 * um], x_limits=limits, y_limits=limits, scale="equal", show=False)
    bounds = np.array(pl.renderer.bounds)
    assert bounds[0] >= -3.5 * um and bounds[1] <= 3.5 * um
    pl.close()


@pytest.mark.parametrize(
    "kwargs, line_width",
    [({}, 1.5), ({"num_ellipses": (9, 9)}, 2), ({"num_ellipses": (40, 40)}, 1.5), ({"line_width": 4}, 4)],
)
def test_draw_ellipses_line_width(kwargs, line_width):
    """The lines are thinner with many ellipses, unless line_width is given."""
    pl = uniform_field((1, 1j, 0)).draw_ellipses(z0s=[5 * um], off_screen=True, show=False, **kwargs)
    widths = [
        actor.prop.line_width
        for actor in pl.actors.values()
        if getattr(actor, "prop", None) and getattr(actor.prop, "render_lines_as_tubes", False)
    ]
    pl.close()
    assert widths == [line_width]
