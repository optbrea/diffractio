"""draw_several_fields: kinds, normalize, logarithm, number of fields, layout and values returned (B234)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import Diffractio
from diffractio.config import CONF_DRAWING
from diffractio.scalar_fields_R import Scalar_field_R
from diffractio.scalar_fields_RZ import Scalar_field_RZ
from diffractio.scalar_fields_X import Scalar_field_X
from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.scalar_fields_XZ import Scalar_field_XZ
from diffractio.scalar_fields_Z import Scalar_field_Z
from diffractio.utils_drawing import draw_several_fields, log_scale


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def field(amplitude=1.0):
    u = Scalar_field_XY(np.linspace(-10, 10, 30), np.linspace(-8, 8, 24), 0.6)
    u.u = amplitude * np.exp(-(u.X**2 + u.Y**2) / 80 + 1j * u.X)
    return u


def images(axes):
    return [np.ma.filled(ax.images[0].get_array(), np.nan) for ax in axes]


def test_returns_figure_and_axes():
    fig, axes = draw_several_fields((field(), field()), titles=("a", "b"), title="both")
    assert fig is plt.gcf()
    assert [ax.get_title() for ax in axes] == ["a", "b"]
    assert fig.get_suptitle() == "both"


@pytest.mark.parametrize("kind", ["real", "real_field"])
def test_real_field_is_not_the_previous_image(kind):
    """'real_field' was in the documentation, but the image of the previous panel was drawn."""
    u = field(3)
    _, axes = draw_several_fields((u, u), kinds=("phase", kind))
    phase, real = images(axes)
    np.testing.assert_allclose(real, np.real(u.u))
    assert not np.allclose(phase, real, equal_nan=True)


@pytest.mark.parametrize("kinds", [("real_field", "intensity"), "real_field"])
def test_real_field_in_the_first_panel(kinds):
    u = field()
    _, axes = draw_several_fields((u, u), kinds=kinds)
    np.testing.assert_allclose(images(axes)[0], np.real(u.u))


@pytest.mark.parametrize("kinds", [("intensity", "contour"), ("other", "intensity"), "contour"])
def test_unknown_kind(kinds):
    with pytest.raises(ValueError, match="kind"):
        draw_several_fields((field(), field()), kinds=kinds)
    assert not plt.get_fignums()  # without an empty figure


@pytest.mark.parametrize("option", ["titles", "kinds", "logarithm"])
def test_one_value_for_each_field(option):
    values = {"titles": ("a", "b"), "kinds": ("phase", "phase"), "logarithm": (1, 2)}[option]
    with pytest.raises(ValueError, match=option):
        draw_several_fields((field(), field(), field()), **{option: values})


@pytest.mark.parametrize("normalize", [True, "maximum"])
@pytest.mark.parametrize("kind", ["intensity", "amplitude", "real"])
def test_normalize(normalize, kind):
    _, axes = draw_several_fields((field(2), field(5)), kinds=kind, normalize=normalize)
    for image in images(axes):
        assert np.abs(image).max() == pytest.approx(1)


def test_normalize_without_light():
    _, axes = draw_several_fields((field(0),), normalize=True)
    assert np.all(images(axes)[0] == 0)


def test_logarithm_for_each_field():
    u = field(2)
    intensity = np.abs(u.u) ** 2
    _, axes = draw_several_fields((u, u, u), logarithm=(0, 1, 3))
    for image, logarithm in zip(images(axes), (0, 1, 3)):
        np.testing.assert_allclose(image, log_scale(intensity, logarithm) if logarithm else intensity)


@pytest.mark.parametrize(
    "num, grid", [(1, (1, 1)), (2, (1, 2)), (3, (1, 3)), (4, (2, 2)), (5, (2, 3)), (6, (2, 3)), (7, (3, 3)), (10, (4, 3))]
)
def test_number_of_fields(num, grid):
    """With more than 6 fields it gave IndexError."""
    _, axes = draw_several_fields([field()] * num, colorbar=False)
    assert len(axes) == num
    assert axes[0].get_subplotspec().get_gridspec().get_geometry() == grid


@pytest.mark.parametrize("layout", [(3, 1), "3x1"])
def test_layout(layout):
    _, axes = draw_several_fields([field()] * 3, layout=layout, colorbar=False)
    assert axes[0].get_subplotspec().get_gridspec().get_geometry() == (3, 1)


def test_layout_too_small():
    with pytest.raises(ValueError, match="layout"):
        draw_several_fields([field()] * 3, layout=(1, 2))


def test_without_fields():
    with pytest.raises(ValueError, match="fields"):
        draw_several_fields([])


def test_the_fields_are_not_modified():
    u = field()
    before = u.u.copy()
    draw_several_fields([u] * 4, kinds=("intensity", "amplitude", "phase", "real_field"), logarithm=2, normalize=True)
    np.testing.assert_array_equal(u.u, before)


def other_field(name):
    x, z = np.linspace(-10, 10, 30), np.linspace(0, 500, 24)
    u = {
        "X": lambda: Scalar_field_X(x, 0.6),
        "Z": lambda: Scalar_field_Z(z, 0.6),
        "R": lambda: Scalar_field_R(x[x > 0], 0.6),
        "XZ": lambda: Scalar_field_XZ(x, z, 0.6),
        "RZ": lambda: Scalar_field_RZ(x[x > 0], z, 0.6),
    }[name]()
    rng = np.random.default_rng(1)
    u.u = rng.normal(size=u.u.shape) + 1j * rng.normal(size=u.u.shape)
    return u


def expected_data(u, kind):
    data = {"intensity": np.abs(u.u) ** 2, "phase": np.angle(u.u, deg=True), "real_field": np.real(u.u)}[kind]
    dark = np.abs(u.u) ** 2 < CONF_DRAWING["percentage_intensity"] * (np.abs(u.u) ** 2).max()
    return np.where(dark, np.nan if kind == "phase" else 0, data) if kind != "intensity" else data


@pytest.mark.parametrize("kind", ["intensity", "phase", "real_field"])
@pytest.mark.parametrize("name", ["XZ", "RZ"])
def test_images_with_z(name, kind):
    u = other_field(name)
    _, axes = draw_several_fields((u, u), kinds=kind)
    vertical = getattr(u, name[0].lower())
    for ax in axes:
        assert ax.images[0].get_extent() == pytest.approx((0, 500, vertical.min(), vertical.max()))
        np.testing.assert_allclose(images([ax])[0], expected_data(u, kind).T)
        assert ax.get_xlabel().startswith("z") and ax.get_ylabel().startswith(name[0].lower())


@pytest.mark.parametrize("kind", ["intensity", "phase", "real_field"])
@pytest.mark.parametrize("name", ["X", "Z", "R"])
def test_lines(name, kind):
    u = other_field(name)
    fig, axes = draw_several_fields((u, u), kinds=kind)
    assert len(fig.axes) == 2  # without colorbars
    for ax in axes:
        position, data = ax.lines[0].get_data()
        np.testing.assert_array_equal(position, getattr(u, name.lower()))
        np.testing.assert_allclose(data, expected_data(u, kind))
        assert ax.get_xlabel().startswith(name.lower())


def test_amplitude_of_lines_is_positive():
    """As in Scalar_field_X.draw."""
    u = other_field("X")
    _, axes = draw_several_fields((u,), kinds="amplitude")
    np.testing.assert_allclose(axes[0].lines[0].get_ydata(), np.abs(u.u))


def test_logarithm_and_normalize_of_lines():
    u = other_field("X")
    _, axes = draw_several_fields((u, u), logarithm=(0, 2), normalize=True)
    assert [ax.lines[0].get_ydata().max() for ax in axes] == pytest.approx([1, 1])


def test_different_fields_together():
    _, axes = draw_several_fields([field()] + [other_field(name) for name in ("X", "Z", "R", "XZ", "RZ")])
    assert [len(ax.lines) for ax in axes] == [0, 1, 1, 1, 0, 0]
    assert [len(ax.images) for ax in axes] == [1, 0, 0, 0, 1, 1]


@pytest.mark.parametrize("kind, axes", [("scalar", "xyz"), ("vector", "x"), ("vector", "xy"), ("vector", "xz")])
def test_other_fields(kind, axes):
    x = np.linspace(-9, 9, 8)
    u = Diffractio(kind, "field", wavelength=0.6, **{name: x for name in axes})
    with pytest.raises(TypeError, match=type(u).__name__):
        draw_several_fields((u,))
    assert not plt.get_fignums()


@pytest.mark.parametrize("scale, aspect_XZ", [("", "auto"), ("scaled", 1), ("equal", 1)])
def test_scale(scale, aspect_XZ):
    # the images XZ fill the panel, or have real proportions; XY always has them, and the lines never
    x, z = np.linspace(-5, 5, 32), np.linspace(0, 50, 40)
    fields = [
        Diffractio("scalar", "field", x=x, z=z, wavelength=0.5),
        Diffractio("scalar", "field", x=x, y=x, wavelength=0.5),
        Diffractio("scalar", "field", x=x, wavelength=0.5),
    ]
    for u in fields:
        u.u = np.ones_like(u.u)
    _, axes = draw_several_fields(fields, scale=scale)
    assert [ax.get_aspect() for ax in axes] == [aspect_XZ, 1, "auto"]
    assert axes[0].get_xlim() == (0, 50)
    assert axes[0].get_ylim() == (-5, 5)


def test_unknown_scale():
    with pytest.raises(ValueError, match="scale"):
        draw_several_fields([field()], scale="real")
