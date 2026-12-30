"""partial_coherence with the degree of coherence, FWHM2D_ellipse, envelopes that do not cut the intensity, and colors
of the polarization ellipses for each sense of rotation."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from diffractio import degrees, um
from diffractio import utils_optics as uo
from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.utils_drawing import ellipse_color
from diffractio.vector_fields_XZ import Vector_field_XZ
from diffractio.vector_sources_XY import Vector_source_XY

WAVELENGTH = 0.6328 * um


# Degree of coherence -----------------------------------------------------------------------------


@pytest.mark.parametrize("degree, n, s", [(0.5, 1, None), (0.8, 1.5, None), (0.5, 1, 0.15)])
def test_degree_of_coherence_X(degree, n, s):
    np.random.seed(1)
    x = np.linspace(-500 * um, 500 * um, 1001)  # 1 um
    products = {10: [], 20: [], 200: []}
    for _ in range(300):
        u = Scalar_source_X(x, WAVELENGTH, n)
        u.plane_wave()
        u.partial_coherence(s=s, degree_of_coherence=degree, distance=20 * um, has_draw=False, verbose=False)
        for d, values in products.items():
            values.append(np.mean(u.u[d:] * np.conj(u.u[:-d])))
    measured = {d: abs(np.mean(values)) for d, values in products.items()}
    assert measured[20] == pytest.approx(degree, abs=0.03)
    assert measured[10] > measured[20] + 0.05
    sigma = 2 * np.pi * n * (WAVELENGTH / (2 * n) if s is None else s) / WAVELENGTH
    assert measured[200] == pytest.approx(np.exp(-(sigma**2)), abs=0.04)


def test_degree_of_coherence_XY():
    np.random.seed(1)
    x, y = np.linspace(-100 * um, 100 * um, 101), np.linspace(-150 * um, 150 * um, 151)  # 2 um
    along_x, along_y = [], []
    for _ in range(60):
        u = Scalar_source_XY(x, y, WAVELENGTH)
        u.plane_wave()
        u.partial_coherence(degree_of_coherence=0.5, distance=(10 * um, 20 * um), has_draw=False, verbose=False)
        along_x.append(np.mean(u.u[:, 5:] * np.conj(u.u[:, :-5])))
        along_y.append(np.mean(u.u[10:, :] * np.conj(u.u[:-10, :])))
    assert abs(np.mean(along_x)) == pytest.approx(0.5, abs=0.04)
    assert abs(np.mean(along_y)) == pytest.approx(0.5, abs=0.04)


def test_partial_coherence_with_the_roughness_does_not_change():
    x = np.linspace(-50 * um, 50 * um, 256)
    u = Scalar_source_X(x, WAVELENGTH)
    u.plane_wave()
    np.random.seed(3)
    u.partial_coherence(5 * um, 0.1 * um, False, False)
    np.random.seed(3)
    expected = np.exp(2j * np.pi / WAVELENGTH * uo.roughness_1D(x, 5 * um, 0.1 * um))
    np.testing.assert_allclose(u.u, expected)


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "give lc and s"),
        ({"lc": 5}, "give lc and s"),
        ({"degree_of_coherence": 0.5}, "together"),
        ({"distance": 5}, "together"),
        ({"lc": 5, "degree_of_coherence": 0.5, "distance": 5}, "not both"),
        ({"degree_of_coherence": 1, "distance": 5}, "between 0 and 1"),
        ({"degree_of_coherence": 0.5, "distance": 0}, "positive"),
        ({"degree_of_coherence": 0.1, "distance": 5, "s": 0.05}, "larger s"),
    ],
)
def test_partial_coherence_wrong_options(options, message):
    u = Scalar_source_X(np.linspace(-50 * um, 50 * um, 64), WAVELENGTH)
    u.plane_wave()
    with pytest.raises(ValueError, match=message):
        u.partial_coherence(has_draw=False, verbose=False, **options)


# Ellipse of the widths ---------------------------------------------------------------------------

x_beam, y_beam = np.linspace(-50, 50, 501), np.linspace(-40, 40, 321)  # dx = 0.2, dy = 0.25


def rotated_beam(angle, wx=16, wy=6, x0=3, y0=-2):
    X, Y = np.meshgrid(x_beam - x0, y_beam - y0)
    major, minor = X * np.cos(angle) + Y * np.sin(angle), -X * np.sin(angle) + Y * np.cos(angle)
    return np.exp(-2 * (major / wx) ** 2 - 2 * (minor / wy) ** 2)


@pytest.mark.parametrize("angle", [0, 30, 45, 90, -60])
@pytest.mark.parametrize("percentage", [0.5, np.exp(-2)])
def test_FWHM2D_ellipse(angle, percentage):
    major, minor, measured = uo.FWHM2D_ellipse(x_beam, y_beam, rotated_beam(angle * degrees), percentage)
    factor = np.sqrt(-2 * np.log(percentage))
    assert (major, minor) == pytest.approx((16 * factor, 6 * factor), rel=0.005)
    assert np.sin(measured - angle * degrees) == pytest.approx(0, abs=0.005)
    assert -np.pi / 2 < measured <= np.pi / 2 + 1e-9


def test_FWHM2D_ellipse_background_and_draw():
    beam = rotated_beam(30 * degrees)
    expected = uo.FWHM2D_ellipse(x_beam, y_beam, beam)
    measured = uo.FWHM2D_ellipse(x_beam, y_beam, 1 + 3 * beam, remove_background="min", has_draw=True)
    assert measured == pytest.approx(expected, rel=1e-3)
    plt.close("all")


def test_FWHM2D_ellipse_cut_by_the_window():
    with pytest.warns(UserWarning, match="cut by the window"):
        uo.FWHM2D_ellipse(x_beam, y_beam, rotated_beam(0, wx=200))
    with pytest.raises(ValueError, match="num_angles"):
        uo.FWHM2D_ellipse(x_beam, y_beam, rotated_beam(0), num_angles=2)


# Envelopes ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("period, contrast", [(100, 0.6), (30, 0.6), (30, 1.0), (15, 0.9)])
def test_envelopes_do_not_cut_the_intensity(period, contrast):
    angles = np.linspace(-10 * degrees, 10 * degrees, 8001)
    envelope = np.exp(-((angles / (4 * degrees)) ** 2))
    intensity = envelope * (1 + contrast * np.cos(2 * np.pi * period * np.sin(angles) + 0.5))
    upper, lower, _ = uo.envelopes(angles, intensity, has_draw=False)
    inside_upper, inside_lower = np.isfinite(upper), np.isfinite(lower)
    assert inside_upper.sum() > 4000 and inside_lower.sum() > 4000
    assert np.all(upper[inside_upper] >= intensity[inside_upper])
    assert np.all(lower[inside_lower] <= intensity[inside_lower])
    assert lower[inside_lower].min() >= 0
    if period < 30:  # with 5 fringes the envelope is not well defined between them
        return
    # and they are the real envelopes, not the intensity
    centre = np.abs(angles) < 6 * degrees
    np.testing.assert_allclose(upper[centre], (1 + contrast) * envelope[centre], atol=0.03)
    np.testing.assert_allclose(lower[centre], (1 - contrast) * envelope[centre], atol=0.03)


# Colors of the ellipses --------------------------------------------------------------------------


def test_ellipse_color():
    colors = ("red", "blue", "green")
    assert ellipse_color(colors, 1, 1j) == "red"  # right-handed, as py_pol
    assert ellipse_color(colors, 1, -1j) == "blue"
    assert ellipse_color(colors, 1, 1) == "green"
    assert ellipse_color(("red", "blue"), 1, 1) == "white"
    for color in ("w", "#102030", (0.1, 0.2, 0.3), (0.1, 0.2, 0.3, 0.5)):  # only one color, as before
        assert ellipse_color(color, 1, 1j) == color
    for wrong in ("no_color", ("red",), ("red", "no_color")):
        with pytest.raises(ValueError, match="color_line"):
            ellipse_color(wrong, 1, 1j)


def _colors_of_lines(ax):
    return {to_rgba(line.get_color()) for line in ax.lines}


@pytest.mark.parametrize("v, expected", [((1, 1j), "red"), ((1, -1j), "blue"), ((1, 0), "green")])
def test_draw_ellipses_with_colors(v, expected):
    x = np.linspace(-10 * um, 10 * um, 32)
    E = Vector_source_XY(x, x, WAVELENGTH)
    E.constant_polarization(v=v)
    E.draw("ellipses", num_ellipses=(4, 4), color_line=("red", "blue", "green"))
    assert to_rgba(expected) in _colors_of_lines(plt.gca())
    plt.close("all")

    EM = Vector_field_XZ(x, x, WAVELENGTH)
    EM.Ex, EM.Ey, EM.Ez = (np.full(EM.X.shape, value, dtype=complex) for value in (*v, 0))
    EM.draw("ellipses", num_ellipses=(4, 4), color_line=("red", "blue", "green"))
    assert to_rgba(expected) in _colors_of_lines(plt.gca())
    plt.close("all")
