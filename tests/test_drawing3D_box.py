"""Box with shaded walls, borders of the planes and intersections of the 3D drawings."""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from diffractio import Diffractio, um
from diffractio.utils_drawing3D import WALL_SHADES, _plane_intersections

x = np.linspace(-5 * um, 5 * um, 16)
y = np.linspace(-4 * um, 4 * um, 14)
z = np.linspace(0 * um, 20 * um, 12)
Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
BOUNDS = (x[0], x[-1], y[0], y[-1], z[0], z[-1])


@pytest.fixture
def scalar():
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=0.6 * um)
    u.u = np.exp(-(X**2 + Y**2) / 4).astype(complex)
    return u


@pytest.fixture
def vector():
    EM = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=0.6 * um)
    EM.Ex = np.exp(-(X**2 + Y**2) / 4).astype(complex)
    EM.Ey = 0.5j * EM.Ex
    EM.Ez = 0 * EM.Ex
    return EM


def walls(renderer):
    return [a for a in renderer.actors.values() if isinstance(a, pv.Actor) and a.prop.culling == "back"]


def gray_lines(renderer):
    """Actors of borders and intersections (gray)."""
    gray = pv.Color("gray").float_rgb
    return [a for a in renderer.actors.values() if isinstance(a, pv.Actor) and np.allclose(a.prop.color.float_rgb, gray)]


@pytest.mark.parametrize("drawing", ["volume", "slider", "isovalue"])
def test_box_with_walls(scalar, drawing):
    pl = scalar.draw(drawing=drawing, off_screen=True, show=False)
    actors = walls(pl.renderer)
    assert len(actors) == 6
    assert len({tuple(np.round(a.prop.color.float_rgb, 2)) for a in actors}) == len(WALL_SHADES)
    center = np.reshape(BOUNDS, (3, 2)).mean(axis=1)
    for actor in actors:  # they look inwards: only those at the back are drawn, for any camera
        wall = actor.mapper.dataset
        normal = wall.compute_normals(auto_orient_normals=False, consistent_normals=False)["Normals"][0]
        assert normal @ (center - np.array(wall.center)) > 0
    pl.close()


def test_without_box(scalar):
    pl = scalar.draw(drawing="volume", draw_box=False, off_screen=True, show=False)
    assert walls(pl.renderer) == []
    pl.close()


def test_panels_volume_and_slices(vector):
    pl = vector.draw(kind="stokes", drawing="volume", layout=(2, 2), off_screen=True, show=False)
    assert [len(walls(r)) for r in pl.renderers] == [6] * 4
    pl.close()
    pl = vector.draw(kind="stokes", drawing="slices", layout=(2, 2), off_screen=True, show=False)
    assert [len(gray_lines(r)) for r in pl.renderers] == [2] * 4  # borders and intersections
    pl.close()


def test_intersections():
    center = (1.0, -2.0, 6.0)
    lines = _plane_intersections(BOUNDS, center)
    for axis, line in enumerate(lines):
        others = [i for i in range(3) if i != axis]
        assert np.allclose(line.points[:, others], np.array(center)[others])
        assert np.allclose(np.sort(line.points[:, axis]), np.reshape(BOUNDS, (3, 2))[axis])


def test_white_and_black_planes_have_visible_border(scalar):
    """A plane of the color of the window, or black, is seen: there are pixels of its gray border."""
    for value in (0.0, 1.0):
        scalar.n = np.ones_like(scalar.u) + value * 1e-9
        pl = scalar.draw(kind="refractive_index", drawing="slices", off_screen=True, show=False, colorbar=False)
        image = pl.screenshot(None, return_img=True).astype(int)
        assert (np.abs(image[..., :3] - 128).max(axis=-1) < 10).sum() > 500
        pl.close()


@pytest.mark.parametrize("scale", [None, "equal"])
def test_slices_inside_the_window(scalar, scale):
    """The view is fitted to the planes, not to their box: they take most of the window and are not cut."""
    pl = scalar.draw(drawing="slices", scale=scale, off_screen=True, show=False, colorbar=False)
    image = pl.screenshot(None, return_img=True).astype(int)[..., :3]
    rows, columns = np.nonzero((image < 250).any(axis=-1))
    height, width = image.shape[:2]
    assert rows.min() > 0 and rows.max() < height - 1 and columns.min() > 0 and columns.max() < width - 1
    assert max(np.ptp(rows) / height, np.ptp(columns) / width) > 0.85
    pl.close()


def test_wall_shades(scalar):
    def grays(shades):
        pl = scalar.draw(drawing="volume", wall_shades=shades, off_screen=True, show=False)
        colors = [a.prop.color.float_rgb[0] for a in walls(pl.renderer)][::2]
        pl.close()
        return colors

    assert np.allclose(grays((0.3, 0.2, 0.0)), (0.7, 0.8, 1.0), atol=0.01)
    assert np.allclose(grays(0.4), 0.6, atol=0.01)
    for wrong in (1.5, (0.1, 0.2)):
        with pytest.raises(ValueError, match="wall_shades"):
            grays(wrong)


@pytest.mark.parametrize("drawing", ["slices", "projections"])
def test_box_of_planes_only_if_they_are_light(scalar, drawing):
    scalar.n = np.where(X**2 + Y**2 + (Z - 10) ** 2 < 9, 1.5, 1.0).astype(complex)
    options = {"drawing": drawing, "off_screen": True, "show": False}
    cases = (
        ("intensity", None, 0),
        ("phase", None, 0),
        ("refractive_index", None, 6),
        ("intensity", True, 6),
        ("refractive_index", False, 0),
    )
    for kind, draw_box, number in cases:
        pl = scalar.draw(kind=kind, draw_box=draw_box, **options)
        assert len(walls(pl.renderers[-1])) == number  # in 'projections', the 3D panel
        assert all(walls(r) == [] for r in list(pl.renderers)[:-1])
        pl.close()


def test_box_of_stokes_slices(vector):
    pl = vector.draw(kind="stokes", drawing="slices", off_screen=True, show=False)
    assert [len(walls(r)) for r in pl.renderers] == [0, 6, 6, 6]  # S0 is black without light
    pl.close()


@pytest.mark.parametrize("background, color", [("white", 0.0), ("black", 1.0)])
def test_colorbar_seen_over_the_background(scalar, background, color):
    pl = scalar.draw(drawing="slices", background_color=background, off_screen=True, show=False)
    for bar in pl.scalar_bars.values():
        assert np.allclose(bar.GetLabelTextProperty().GetColor(), color)
    pl.close()


@pytest.mark.parametrize("scale", [None, "equal"])
def test_grid_has_the_limits_of_the_field(scalar, vector, scale):
    """The title of the panels is not inside the grid: its labels (the limits of the field) would be displaced."""
    options = {"has_grid": True, "scale": scale, "off_screen": True, "show": False}
    for pl in (vector.draw(kind="E", drawing="slices", **options), scalar.draw(drawing="projections", **options)):
        renderer = pl.renderers[-1]
        planes = [a for a in renderer.actors.values() if a.GetBounds() and getattr(a, "use_bounds", False)]
        bounds = np.array([a.GetBounds() for a in planes if getattr(a, "mapper", None) is not None]).reshape(-1, 3, 2)
        limits = np.stack((bounds[..., 0].min(axis=0), bounds[..., 1].max(axis=0)), axis=1)
        assert np.allclose(np.reshape(renderer.cube_axes_actor.GetBounds(), (3, 2)), limits, atol=1e-3)
        pl.close()


def contours(pl, renderer, color):
    """Meshes of lines with the color of the borders of the objects."""
    color = pv.Color(color).float_rgb
    actors = [a for a in renderer.actors.values() if isinstance(a, pv.Actor) and np.allclose(a.prop.color.float_rgb, color)]
    return [a.mapper.dataset for a in actors if a.mapper.dataset.n_lines]


@pytest.mark.parametrize("kind", ["E", "stokes"])
def test_contour_of_the_objects_in_the_planes(vector, kind):
    """With draw_borders, the cut of the objects with each plane is drawn, and it moves with the sliders."""
    n = np.where(X**2 + Y**2 + ((Z - 10) / 2) ** 2 < 9, 1.5, 1.0)
    vector.n = n.astype(complex)
    options = {"border_color": "lime", "slice_center": (0, 0, 10), "off_screen": True, "show": False}
    pl = vector.draw(kind=kind, drawing="slices", draw_borders=True, sliders=True, **options)
    widgets = getattr(getattr(pl, "widgets", None), "slider_widgets", None) or pl.slider_widgets
    for position in (10.0, 13.0):
        widgets[2].GetRepresentation().SetValue(position)
        widgets[2].InvokeEvent("InteractionEvent")
        for renderer in pl.renderers:
            lines = contours(pl, renderer, "lime")
            assert len(lines) == 3
            assert np.allclose(lines[2].points[:, 2], position, atol=1e-3)
    for position in (0.0, 13.0):  # outside the object: without lines, and without error
        widgets[2].GetRepresentation().SetValue(position)
        widgets[2].InvokeEvent("InteractionEvent")
        assert len(contours(pl, pl.renderers[0], "lime")) == (2 if position == 0 else 3)
    pl.close()


def test_contour_in_scalar_slices_outside_the_object(scalar):
    scalar.n = np.where(X**2 + Y**2 + (Z - 10) ** 2 < 9, 1.5, 1.0).astype(complex)
    options = {"drawing": "slices", "draw_borders": True, "border_color": "lime", "off_screen": True, "show": False}
    for z0, number in ((10, 3), (1, 2)):
        pl = scalar.draw(slice_center=(0, 0, z0), **options)
        assert len(contours(pl, pl.renderer, "lime")) == number
        pl.close()


@pytest.mark.parametrize("drawing", ["volume", "slices"])
def test_scale(scalar, vector, drawing):
    def proportions(field, scale, **kwargs):
        pl = field.draw(drawing=drawing, scale=scale, off_screen=True, show=False, **kwargs)
        lengths = np.ptp(np.reshape(pl.renderer.bounds, (3, 2)), axis=1)
        pl.close()
        return lengths / lengths[0]

    real = (1, 0.8, 2)  # x, y, z of the field: 10, 8, 20 um
    for field, kwargs in ((scalar, {}), (vector, {"kind": "stokes"})):
        assert np.allclose(proportions(field, "auto", **kwargs), 1, atol=0.01)
        for scale in ("scaled", "equal"):
            assert np.allclose(proportions(field, scale, **kwargs), real, atol=0.01)
        assert np.allclose(proportions(field, (1, 1, 0.5), **kwargs), (1, 0.8, 1), atol=0.01)
        for wrong in ("other", (1, 2)):
            with pytest.raises(ValueError, match="scale must be"):
                proportions(field, wrong, **kwargs)
