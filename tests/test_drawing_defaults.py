"""Default options of the drawings.

B195: the arrowheads of draw('ellipses') had a fixed size (0.25 um in XY, 0.5 um in XZ): invisible in a window of 250 um,
      and larger than the ellipses in a small one.
B196: draw_borders of Scalar_field_RZ used only the real part of the refractive index, so an absorbing object with the
      real part of the background (the default mask of lens(), 1 + 2.05j) was not drawn.
B197: normalize=True wrote '(normalized)' in the colorbar, but did not change the values.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import FancyArrow

from diffractio import Diffractio, um
from diffractio.utils_drawing import normalize_draw, normalize_draw_group

wavelength = 0.6328 * um


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def vector_field(kind, size):
    a = np.linspace(-size / 2, size / 2, 64)
    axes = dict(x=a, y=a) if kind == "XY" else dict(x=a, z=a)
    E = Diffractio("vector", "source" if kind == "XY" else "field", wavelength=wavelength, **axes)
    E.Ex = np.ones((64, 64), dtype=complex)
    E.Ey = 1j * np.ones((64, 64), dtype=complex)
    E.Ez = np.zeros((64, 64), dtype=complex)
    return E


def head_sizes():
    """Sizes of the arrowheads: the width of the polygon of each arrow, which has only head (width=0)."""
    arrows = [p for p in plt.gca().patches if isinstance(p, FancyArrow)]
    return [np.linalg.norm(np.ptp(p.get_xy(), axis=0)) for p in arrows]


@pytest.mark.parametrize("kind", ["XY", "XZ"])
def test_arrowheads_scale_with_the_window(kind):
    relative = []
    for size in (2 * um, 250 * um):
        vector_field(kind, size).draw("ellipses", num_ellipses=(5, 5))
        sizes = head_sizes()
        assert len(sizes) == 25
        relative.append(np.mean(sizes) / (size / 5))
    assert relative[0] == pytest.approx(relative[1], rel=1e-6)
    assert 0.1 < relative[0] < 0.75  # visible, and smaller than the ellipse


@pytest.mark.parametrize("kind", ["XY", "XZ"])
def test_head_width_given_is_used(kind):
    E = vector_field(kind, 250 * um)
    E.draw("ellipses", num_ellipses=(5, 5), head_width=4 * um)
    small = np.mean(head_sizes())
    E.draw("ellipses", num_ellipses=(5, 5), head_width=8 * um)
    assert np.mean(head_sizes()) > 1.7 * small


def border_points(u):
    u._draw_borders(mirror=False, z_scale="um")
    contours = [c for c in plt.gca().collections if hasattr(c, "get_paths")]
    paths = [path.vertices for c in contours for path in c.get_paths() if len(path.vertices)]
    return np.concatenate(paths) if paths else np.empty((0, 2))


def test_RZ_borders_of_an_absorbing_object():
    r, z = np.linspace(0, 50 * um, 128), np.linspace(0, 40 * um, 81)
    u = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
    u.layer(z0=20 * um, depth=5 * um, refractive_index=1 + 2.05j)
    plt.figure()
    points = border_points(u)
    assert len(points) > 0
    assert points[:, 0].min() == pytest.approx(20, abs=0.6)
    assert points[:, 0].max() == pytest.approx(25, abs=0.6)


def test_RZ_borders_without_objects():
    r, z = np.linspace(0, 50 * um, 64), np.linspace(0, 40 * um, 41)
    u = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
    plt.figure()
    assert len(border_points(u)) == 0


def test_normalize_True_is_maximum():
    values = np.array([0.0, 2.0, 8.0])
    np.testing.assert_allclose(normalize_draw(values, normalize=True), [0, 0.25, 1])
    np.testing.assert_allclose(normalize_draw(values, normalize="maximum"), [0, 0.25, 1])
    np.testing.assert_array_equal(normalize_draw(values, normalize=False), values)


def test_normalize_weak_and_dark_fields():
    """The maximum had 1e-6 added: a field with weak light was not normalized to 1."""
    np.testing.assert_allclose(normalize_draw(np.array([0.0, 1e-9]), normalize=True), [0, 1])
    np.testing.assert_allclose(normalize_draw_group((np.array([1e-9]), np.array([5e-10])), 0, True), [[1], [0.5]])
    np.testing.assert_array_equal(normalize_draw(np.zeros(3), normalize=True), np.zeros(3))
    np.testing.assert_array_equal(normalize_draw_group((np.zeros(3),), 0, True)[0], np.zeros(3))


@pytest.mark.parametrize("normalize", [True, "maximum"])
@pytest.mark.parametrize("logarithm", [0, 2])
def test_components_normalized_with_their_common_maximum(normalize, logarithm):
    """A weak component is drawn weak."""
    strong, weak = np.array([0.0, 8.0]), np.array([0.0, 2.0])
    a, b = normalize_draw_group((strong, weak), logarithm, normalize)
    assert a.max() == pytest.approx(1)
    if logarithm == 0:
        assert b.max() == pytest.approx(0.25)
    assert 0 < b.max() < 0.99


def test_cut_value_after_the_normalization():
    a, _ = normalize_draw_group((np.array([0.0, 8.0]), np.array([0.0, 2.0])), 0, True, cut_value=0.5)
    assert a.max() == pytest.approx(0.5)


def test_draw_intensity_normalized():
    E = vector_field("XY", 20 * um)
    E.draw("intensity", normalize=True)
    images = [image for ax in plt.gcf().axes for image in ax.images]
    assert images[0].get_array().max() == pytest.approx(1)  # it was 2
