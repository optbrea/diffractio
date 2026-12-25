"""Kinds of draw in the fields X, Z and XZ, and default colors.

B198: Vector_field_X and Vector_field_Z: draw('fields') gave RuntimeError (plt.clim in a drawing without images).
B199: Vector_field_Z.draw('param_ellipses') gave AttributeError (it used a method that does not exist).
B200: 'intensities_rz' was in the options of Vector_field_X and Vector_field_XZ, where it does not exist.
B201: Scalar_field_X and Scalar_field_Z drew an empty figure, without error, when the kind does not exist.
B202: the vector drawings read CONF_DRAWING when diffractio was imported, so later changes had no effect. Neither had
      the changes of percentage_intensity in the scalar drawings.
B203: the refractive index of Scalar_field_XZ and Scalar_field_RZ was always drawn in blue, not with 'color_n'.
"""

import matplotlib

matplotlib.use("Agg")

from typing import get_args

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import Diffractio, config, um
from diffractio.config import CONF_DRAWING

wavelength = 0.6328 * um
a = np.linspace(-10 * um, 10 * um, 32)


@pytest.fixture(autouse=True)
def restore():
    saved = dict(CONF_DRAWING)
    yield
    CONF_DRAWING.clear()
    CONF_DRAWING.update(saved)
    plt.close("all")


def vector(axes, H=False):
    E = Diffractio("vector", "field", wavelength=wavelength, **{c: a for c in axes})
    shape = (len(a),) * len(axes)
    profile = np.exp(-(a**2) / 20) * np.ones(shape)
    E.Ex, E.Ey, E.Ez = profile + 0j, 0.5j * profile, 0.3 * profile + 0j
    if H:
        E.Hx, E.Hy, E.Hz = -E.Ey / 377, E.Ex / 377, E.Ez / 377
        E.n = np.ones(shape, dtype=complex)
    return E


def lines(ax):
    return ax.get_lines()[0].get_ydata()


def colormaps():
    axes = [ax for ax in plt.gcf().axes if ax.get_label() != "<colorbar>"]
    return {im.get_cmap().name for ax in axes for im in ax.images}


@pytest.mark.parametrize("axis", ["x", "z"])
def test_fields_1D(axis):
    E = vector(axis)
    axs = E.draw("fields")
    values = (np.abs(E.Ex) ** 2, np.abs(E.Ey) ** 2, 0 * a, 90 + 0 * a)
    for ax, value in zip(axs, values):
        np.testing.assert_allclose(lines(ax), value, atol=1e-9)
    for ax in axs[:2]:
        assert ax.get_ylim() == pytest.approx((0, 1), abs=0.02)
    for ax in axs[2:]:
        assert ax.get_ylim() == (-180, 180)
    assert [ax.get_ylabel() for ax in axs] == [r"$I_x$", r"$I_y$", r"$\phi_x$", r"$\phi_y$"]


@pytest.mark.parametrize("axis", ["x", "z"])
def test_param_ellipses_1D(axis):
    E = vector(axis)
    axs = E.draw("param_ellipses")
    np.testing.assert_allclose(lines(axs[0]), np.abs(E.Ex), atol=1e-6)  # major semiaxis
    np.testing.assert_allclose(lines(axs[1]), np.abs(E.Ey), atol=1e-6)
    h = lines(axs[3])
    assert np.all(np.abs(h) == 1)
    assert axs[3].get_ylim()[0] < -1 and axs[3].get_ylim()[1] > 1


@pytest.mark.parametrize(
    "axes, options",
    [("x", config.Draw_Vector_X_Options), ("z", config.Draw_Vector_X_Options), ("xz", config.Draw_Vector_XZ_Options)],
)
def test_all_the_options_of_the_vector_fields_can_be_drawn(axes, options):
    E = vector(axes, H=True)
    for kind in get_args(options):
        E.draw(kind)
        plt.close("all")
    with pytest.raises(ValueError, match="kind"):
        E.draw("intensities_rz")


@pytest.mark.parametrize("axis, options", [("x", config.Draw_X_Options), ("z", config.Draw_Z_Options)])
def test_kinds_of_scalar_1D(axis, options):
    u = Diffractio("scalar", "field", wavelength=wavelength, **{axis: a})
    u.u = np.exp(1j * a)
    for kind in get_args(options):
        u.draw(kind)
        assert plt.gcf().axes
        plt.close("all")
    with pytest.raises(ValueError, match="intensty"):
        u.draw("intensty")
    assert plt.get_fignums() == []  # no empty figure


@pytest.mark.parametrize("kind", ["fill", "fft"])
def test_kinds_removed_from_scalar_X(kind):
    u = Diffractio("scalar", "source", x=a, wavelength=wavelength)
    u.plane_wave()
    with pytest.raises(ValueError, match=kind):
        u.draw(kind)


COLORS = {
    "intensity": {"color_intensity"},
    "intensities": {"color_intensity"},
    "phases": {"color_phase"},
    "fields": {"color_intensity", "color_phase"},
    "stokes": {"color_intensity", "color_stokes"},
    "EH": {"color_amplitude_sign"},
    "E2H2": {"color_intensity"},
}


@pytest.mark.parametrize("axes", ["xy", "xz"])
@pytest.mark.parametrize("kind", COLORS)
def test_colors_changed_after_importing(axes, kind):
    new = dict(color_intensity="viridis", color_phase="hsv", color_stokes="PiYG", color_amplitude_sign="BrBG")
    E = vector(axes, H=True)  # created before changing the colors
    CONF_DRAWING.update(new)
    E.draw(kind)
    assert colormaps() == {new[c] for c in COLORS[kind]}


def test_color_given_is_used():
    CONF_DRAWING["color_intensity"] = "viridis"
    vector("xy").draw("intensity", color_intensity="hot")
    assert colormaps() == {"hot"}


@pytest.mark.parametrize("axes", ["xy", "xz"])
@pytest.mark.parametrize("mode, kind", [("scalar", "phase"), ("vector", "phases")])
def test_percentage_intensity_changed_after_importing(mode, kind, axes):
    def hidden():
        if mode == "vector":
            f = vector(axes)
        else:
            f = Diffractio("scalar", "field", wavelength=wavelength, **{c: a for c in axes})
            f.u = np.exp(-(a**2) / 20) * np.ones((len(a), len(a)), dtype=complex)
        f.draw(kind)
        return np.ma.count_masked(np.ma.masked_invalid(plt.gcf().axes[0].images[0].get_array()))

    CONF_DRAWING["percentage_intensity"] = 1e-9
    assert hidden() == 0
    CONF_DRAWING["percentage_intensity"] = 0.1
    assert hidden() > 0


@pytest.mark.parametrize("axes", ["xz", "rz"])
@pytest.mark.parametrize("method", ["draw", "draw_refractive_index"])
def test_color_of_the_refractive_index(axes, method):
    grid = dict(x=a, z=a) if axes == "xz" else dict(r=np.linspace(0, 10 * um, 32), z=a)
    m = Diffractio("scalar", "mask", wavelength=wavelength, **grid)
    m.n[10:20, 10:20] = 1.5
    draw = (lambda **k: m.draw("refractive_index", **k)) if method == "draw" else m.draw_refractive_index
    draw()
    assert colormaps() == {"Blues"}
    CONF_DRAWING["color_n"] = "Greens"
    draw()
    assert colormaps() == {"Greens"}
    draw(colormap_kind="Reds")
    assert colormaps() == {"Reds"}
