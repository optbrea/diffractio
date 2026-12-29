"""Drawings of Vector_field_XZ.

B85: the colorbars were built from None (fig.colorbar(id_fig) with id_fig = None): they did not show the
     range of the data (0...1 for signed fields) and E and H shared one colorbar.
B86: draw('directions') labelled the axes x, y instead of z, x.
B87: draw('arrows') had the length of the arrows in absolute units (W/m^2), so they depended on the units
     and were tiny; now the arrows of <S> are drawn over the irradiance, relative to its maximum.
B105: 11 drawings put the colorbar with fig.add_axes([...]) and then called plt.tight_layout(), which
     warned "This figure includes Axes that are not compatible with tight_layout". Now the figures
     have layout="constrained" and fig.colorbar(..., ax=axs) places the colorbar below the panels.
B138: draw('intensity', 'poynting_total', 'energy_density', 'irradiance', 'directions') accepted cmap and
     draw('ellipses', 'param_ellipses') color_intensity and color_phase, but always used CONF_DRAWING.
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


@pytest.fixture(scope="module")
def field():
    x = np.linspace(-5 * um, 5 * um, 128)
    z = np.linspace(0, 8 * um, 96)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex = 0.7 * u0.u
    E0.Ey = 0.7 * u0.u
    mask = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    mask.cylinder(r0=(0, 4 * um), radius=2.5 * um, angle=0, refractive_index=1.5)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.refractive_index_from_scalarXZ(mask)
    E.FPWPM(absorbing_edges=False, verbose=False)
    yield E
    plt.close("all")


def colorbar_ranges(fig):
    """(vmin, vmax) of every colorbar of the figure."""
    ranges = []
    for ax in fig.axes:
        cb = getattr(ax, "_colorbar", None)
        if cb is not None:
            ranges.append((cb.vmin, cb.vmax))
    return ranges


def test_EH_colorbars(field):
    """B85: one colorbar for E and another for H, symmetric, with the maxima of the fields."""
    field.draw("EH")
    fig = plt.gcf()
    E_max = max(np.abs(np.real(c)).max() for c in (field.Ex, field.Ey, field.Ez))
    H_max = max(np.abs(np.real(c)).max() for c in (field.Hx, field.Hy, field.Hz))
    ranges = colorbar_ranges(fig)
    assert len(ranges) == 2
    np.testing.assert_allclose(ranges[0], (-E_max, E_max), rtol=1e-6)
    np.testing.assert_allclose(ranges[1], (-H_max, H_max), rtol=1e-6)
    plt.close("all")


@pytest.mark.parametrize("kind", ["poynting_vector_averaged", "poynting_vector"])
def test_poynting_colorbar(field, kind):
    """B85: signed components with a symmetric colorbar at the maximum of |S|."""
    field.draw(kind)
    S = field.get(kind)
    S_max = max(np.abs(c).max() for c in S)
    (vmin, vmax), = colorbar_ranges(plt.gcf())
    np.testing.assert_allclose((vmin, vmax), (-S_max, S_max), rtol=1e-6)
    plt.close("all")


@pytest.mark.parametrize("kind, getter", [("intensity", "intensity"), ("irradiance", "irradiance"),
                                          ("energy_density", "energy_density")])
def test_positive_colorbar(field, kind, getter):
    """B85: positive magnitudes with a colorbar from 0 to their maximum."""
    field.draw(kind)
    data = field.get(getter)
    (vmin, vmax), = colorbar_ranges(plt.gcf())
    assert vmin == 0
    np.testing.assert_allclose(vmax, data.max(), rtol=1e-6)
    plt.close("all")


def test_directions_labels(field):
    """B86: the horizontal axis is z and the vertical one is x."""
    field.draw("directions")
    ax = plt.gcf().axes[0]
    assert "z" in ax.get_xlabel() and "x" in ax.get_ylabel()
    plt.close("all")


def arrows(field, **kwargs):
    field.draw("arrows", num_arrows=(20, 16), percentage_intensity=0.05, **kwargs)
    fig = plt.gcf()
    quivers = [c for ax in fig.axes for c in ax.collections if isinstance(c, matplotlib.quiver.Quiver)]
    assert len(quivers) == 1
    images = [im for ax in fig.axes for im in ax.images]
    assert len(images) >= 1  # irradiance as background
    q = quivers[0]
    visible = ~np.broadcast_to(q.Umask, q.U.shape)  # quiver keeps the mask apart and puts 1 in U, V
    U = np.where(visible, q.U, 0)
    V = np.where(visible, q.V, 0)
    return U, V, q, visible


def test_arrows(field):
    """B87: by default arrows of the same length along <S>, none where there is no light."""
    U, V, q, visible = arrows(field)
    np.testing.assert_allclose(np.hypot(U, V)[visible], 1, rtol=1e-12)
    assert 0 < visible.sum() < visible.size  # the dark regions have no arrows
    assert q.N <= 20 * 16
    Sx, _, Sz = field.get("poynting_vector_averaged")
    assert np.mean(U[visible]) > 0.5  # light goes mainly along +z
    plt.close("all")


def test_arrows_proportional(field):
    """B87: proportional=True: length |<S>| / max |<S>| (the grid of arrows may miss the maximum)."""
    U, V, _, visible = arrows(field, proportional=True)
    length = np.hypot(U, V)[visible]
    assert 0.2 < length.max() <= 1 + 1e-12
    assert length.min() >= 0.05 - 1e-12
    plt.close("all")


def test_arrows_proportional_logarithm(field):
    """With logarithm the length is the logarithmic scale of |<S>| / max |<S>|, with the same direction."""
    from diffractio.utils_drawing import log_scale

    U, V, _, visible = arrows(field, proportional=True)
    plt.close("all")
    U_log, V_log, *_ = arrows(field, proportional=True, logarithm=2)
    plt.close("all")
    length, length_log = np.hypot(U, V)[visible], np.hypot(U_log, V_log)[visible]
    np.testing.assert_allclose(length_log, log_scale(length, 2, 1.0), rtol=1e-9)
    np.testing.assert_allclose((U_log * V)[visible], (U * V_log)[visible], atol=1e-12)
    U_same, V_same, *_ = arrows(field, logarithm=2)  # without proportional, all of them with length 1
    plt.close("all")
    np.testing.assert_allclose(np.hypot(U_same, V_same)[visible], 1)


@pytest.mark.parametrize("proportional", [False, True])
def test_arrows_do_not_depend_on_units(field, proportional):
    """B87: multiplying E and H by 1000 gives the same arrows."""
    U1, V1, *_ = arrows(field, proportional=proportional)
    plt.close("all")
    scaled = field.duplicate()
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        setattr(scaled, name, 1000 * getattr(field, name))
    U2, V2, *_ = arrows(scaled, proportional=proportional)
    np.testing.assert_allclose(U1, U2, atol=1e-12)
    np.testing.assert_allclose(V1, V2, atol=1e-12)
    plt.close("all")


# B89: the density of the arrows could not be controlled as before B87 (sep_x, sep_z were lost),
#      num_arrows only accepted a tuple and percentage_intensity was swallowed by draw().


def count_arrows(field, **kwargs):
    field.draw("arrows", **kwargs)
    q = [c for ax in plt.gcf().axes for c in ax.collections if isinstance(c, matplotlib.quiver.Quiver)][0]
    visible = (~np.broadcast_to(q.Umask, q.U.shape)).sum()
    plt.close("all")
    return q.N, visible


def test_num_arrows_int(field):
    """num_arrows=10: 10 arrows along the longest side (x, 10 um) and the same separation along z (8 um),
    a square grid, as the ellipses of Vector_field_XY; a tuple gives the number along z and x (B89)."""
    field.draw("arrows", num_arrows=10)
    q = [c for ax in plt.gcf().axes for c in ax.collections if isinstance(c, matplotlib.quiver.Quiver)][0]
    z, x = np.unique(q.X), np.unique(q.Y)
    plt.close("all")
    assert len(x) == 10
    assert np.diff(z).mean() == pytest.approx(np.diff(x).mean(), rel=0.05)


def test_arrows_colorbar_near_the_image(field):
    """With scale='scaled' the colorbar is just below the image, without white space between them (B180)."""
    field.draw("arrows", scale="scaled")
    fig = plt.gcf()
    image, bar = fig.axes[0], fig.axes[1]
    fig.canvas.draw()
    gap = image.get_position().y0 - bar.get_position().y1
    plt.close("all")
    assert gap < 0.15


@pytest.mark.parametrize("num", [(5, 5), (10, 8), (30, 30)])
def test_num_arrows_controls_density(field, num):
    N, _ = count_arrows(field, num_arrows=num)
    assert 0.5 * num[0] * num[1] <= N <= num[0] * num[1]


def test_sep_x_sep_z(field):
    """B89: sep_z, sep_x (one arrow every sep pixels) as before B87."""
    N, _ = count_arrows(field, sep_z=8, sep_x=16)
    assert N == len(range(4, len(field.z), 8)) * len(range(8, len(field.x), 16))


def test_percentage_intensity_reaches_arrows(field):
    """B89: draw('arrows', percentage_intensity=...) hides the arrows of low irradiance."""
    _, many = count_arrows(field, percentage_intensity=0.01)
    _, few = count_arrows(field, percentage_intensity=0.9)
    assert few < many


def test_arrows_default_threshold(field):
    """B89: without percentage_intensity the arrows keep their 5 % threshold (not the 1e-6 of the phases)."""
    assert count_arrows(field)[1] == count_arrows(field, percentage_intensity=0.05)[1]


KINDS_COLORBAR_BELOW = [
    "intensity",
    "intensities",
    "phases",
    "E",
    "H",
    "E2H2",
    "poynting_vector",
    "poynting_vector_averaged",
    "poynting_total",
    "energy_density",
    "irradiance",
    "current",
    "current_total",
    "absorption",
    "param_ellipses",
]


@pytest.mark.parametrize("kind", KINDS_COLORBAR_BELOW)
def test_colorbar_below_without_tight_layout_warning(field, kind):
    """B105: no warning of tight_layout, and the colorbars are inside the figure and below the panels (one
    colorbar for the figure, or one under each panel, as in param_ellipses)."""
    plt.close("all")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        field.draw(kind=kind)
    fig = plt.gcf()
    fig.canvas.draw()
    colorbars = [ax for ax in fig.axes if hasattr(ax, "_colorbar")]
    panels = [ax for ax in fig.axes if not hasattr(ax, "_colorbar") and ax.get_images()]
    assert colorbars and panels
    for cb in colorbars:
        box = cb.get_position()
        assert box.y0 >= 0 and box.y1 <= 1  # inside the figure
        if box.width > box.height:  # horizontal colorbar: below the panels over it
            over = [ax.get_position() for ax in panels if ax.get_position().x0 < box.x1 and ax.get_position().x1 > box.x0]
            assert over and box.y1 <= min(p.y0 for p in over if p.y0 > box.y0) + 1e-3
    plt.close("all")


def test_borders_visible(field):
    """The points of the borders had ms=0.1 and could hardly be seen; now ms=0.5."""
    field.draw("intensity", draw_borders=True)
    ax = next(ax for ax in plt.gcf().axes if ax.images)
    assert ax.lines and ax.lines[0].get_markersize() == 0.5
    plt.close("all")


def cmaps(fig):
    """Names of the colormaps of the images of the figure."""
    return {image.get_cmap().name for ax in fig.axes for image in ax.images}


@pytest.mark.parametrize("kind", ["intensity", "poynting_total", "energy_density", "irradiance", "directions"])
def test_cmap(field, kind):
    """B138: the colormap given to draw is used."""
    plt.close("all")
    field.draw(kind, cmap="viridis")
    assert cmaps(plt.gcf()) == {"viridis"}


def test_colors_ellipses(field):
    """B138: color_intensity is used in the background of the ellipses."""
    plt.close("all")
    field.draw("ellipses", color_intensity="viridis")
    assert cmaps(plt.gcf()) == {"viridis"}


def test_colors_param_ellipses(field):
    """B138: color_intensity (A, B) and color_phase (theta, h) are used."""
    plt.close("all")
    field.draw("param_ellipses", color_intensity="viridis", color_phase="twilight")
    assert cmaps(plt.gcf()) == {"viridis", "twilight"}


# Lines of energy flow, draw('streamlines'), as Fig. 11.14 of Born and Wolf.


def lines_of(fig):
    """Vertices of the lines of the streamplot, joined segment to segment, one array (N, 2) (z, x) per line."""
    from matplotlib.collections import LineCollection

    collection = [c for ax in fig.axes for c in ax.collections if isinstance(c, LineCollection)][0]
    return [np.asarray(segment) for segment in collection.get_segments()]


def test_streamlines_of_a_plane_wave_are_straight():
    x = np.linspace(-5 * um, 5 * um, 128)
    z = np.linspace(0, 10 * um, 64)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex = u0.u
    E0.Ey = 0 * u0.u
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.FPWPM(absorbing_edges=False, verbose=False)
    fig, ax, lines = E.draw("streamlines", num_streamlines=7, seeds="uniform")
    segments = lines_of(fig)
    plt.close("all")
    assert len(segments) > 0
    for segment in segments:
        assert np.ptp(segment[:, 1]) < 1e-3 * um  # x constant along the lines


def test_streamline_seeds_power_and_uniform():
    from diffractio.utils_drawing import streamline_seeds

    x = np.linspace(-5, 5, 1001)
    z = np.linspace(0, 1, 3)
    Sz = np.tile(np.exp(-(x**2)), (3, 1))
    seeds = streamline_seeds(z, x, Sz, num_streamlines=10, seeds="power")
    assert np.all(seeds[:, 0] == z[0])
    # the same power between neighbouring lines: the seeds are the quantiles (i + 1/2) / N of the power
    edges = np.concatenate(([x[0]], (seeds[1:, 1] + seeds[:-1, 1]) / 2, [x[-1]]))
    power = [np.trapezoid(Sz[0][(x >= a) & (x <= b)], x[(x >= a) & (x <= b)]) for a, b in zip(edges[:-1], edges[1:])]
    assert np.std(power[1:-1]) / np.mean(power[1:-1]) < 0.15
    # closer where the flux is larger
    assert np.diff(seeds[:, 1])[4] < np.diff(seeds[:, 1])[0]
    uniform = streamline_seeds(z, x, Sz, num_streamlines=10, seeds="uniform", seed_z=1)
    assert np.allclose(np.diff(uniform[:, 1]), np.diff(uniform[:, 1])[0])
    assert np.all(uniform[:, 0] == 1)
    with pytest.raises(ValueError):
        streamline_seeds(z, x, Sz, seeds="random")
    with pytest.raises(ValueError):
        streamline_seeds(z, x, -Sz, seeds="power")


def test_streamlines_seeds_given_and_added(field):
    """The lines start at the given points, and add_seeds adds lines (e.g. around the vortices)."""
    from matplotlib.collections import LineCollection

    def number_of_segments(**kwargs):
        fig, ax, lines = field.draw("streamlines", **kwargs)
        n = sum(len(c.get_segments()) for c in ax.collections if isinstance(c, LineCollection))
        plt.close("all")
        return n

    one = number_of_segments(seeds=np.array([[0.5 * um, 0]]))
    two = number_of_segments(seeds=np.array([[0.5 * um, 0]]), add_seeds=np.array([[0.5 * um, -3 * um]]))
    assert 0 < one < two
    assert number_of_segments(num_streamlines=5) < number_of_segments(num_streamlines=15)


def test_streamlines_options(field):
    fig, ax, lines = field.draw("streamlines", color_lines="cyan", line_width=2, colorbar=False)
    assert np.allclose(lines.lines.get_color()[0], matplotlib.colors.to_rgba("cyan"))
    assert np.allclose(lines.lines.get_linewidth(), 2)
    assert ax.get_xlim() == pytest.approx((field.z[0], field.z[-1]))
    plt.close("all")
