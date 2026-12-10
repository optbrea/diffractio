"""B83: the logarithmic scale of the drawings does not depend on the units of the data.

normalize_draw applied log(logarithm |u| + 1) to the data as they are: for the vector quantities in SI
units (|<S>| ~ 1e-3 W/m^2, <u> ~ 1e-11 J/m^3) the logarithm did almost nothing, and differently for each
quantity. Now it is log(1 + L |u| / max|u|) / log(1 + L), with the sign of u, and logarithm is the
number of decades seen: L = 10**logarithm.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio.utils_drawing import log_scale, normalize_draw, normalize_draw_group

x = np.linspace(0, 1, 201)
positive = np.exp(-((x - 0.5) ** 2) / 0.01)
signed = np.cos(20 * x) * positive


@pytest.mark.parametrize("data", [positive, signed])
@pytest.mark.parametrize("units", [1e-11, 1e-3, 1, 1e6])
def test_independent_of_units(data, units):
    np.testing.assert_allclose(normalize_draw(units * data, 2), normalize_draw(data, 2), atol=1e-12)


def test_range_and_sign():
    drawn = normalize_draw(signed, 2)
    np.testing.assert_allclose(np.abs(drawn).max(), 1)
    np.testing.assert_array_equal(np.sign(drawn), np.sign(signed))
    np.testing.assert_allclose(normalize_draw(positive, 2).max(), 1)


def test_monotonic_and_compresses():
    drawn = normalize_draw(np.linspace(0, 1, 11), 2)
    assert np.all(np.diff(drawn) > 0)
    assert drawn[1] > 0.4  # 10 % of the maximum is shown at more than 40 % with logarithm=2


@pytest.mark.parametrize("decades", [0.5, 1, 2, 4, 10])
def test_logarithm_in_decades(decades):
    L = 10**decades
    np.testing.assert_allclose(log_scale(positive, decades), np.log1p(L * positive) / np.log1p(L))


def test_decades_meaning():
    """With logarithm=n, a value 10**-k of the maximum is drawn near (n - k) / n."""
    drawn = log_scale(np.array([1e-4, 1e-2, 1]), 6)
    np.testing.assert_allclose(drawn, [2 / 6, 4 / 6, 1], atol=0.01)


def test_true_is_one_decade():
    np.testing.assert_allclose(normalize_draw(positive, True), log_scale(positive, 1))


@pytest.mark.parametrize("old_value", [1e2, 1e3, 1e10])
def test_old_values_rejected(old_value):
    """Values written before (logarithm=1e2 was L=100) would mean 10**100: error, not a saturated drawing."""
    with pytest.raises(ValueError, match="decades"):
        normalize_draw(positive, old_value)


def test_without_logarithm_unchanged():
    np.testing.assert_array_equal(normalize_draw(1e-3 * positive, 0), 1e-3 * positive)


def test_zero_field():
    np.testing.assert_array_equal(normalize_draw(np.zeros(5), 1), np.zeros(5))


def test_vector_irradiance_logarithm_acts():
    """In a vector XZ drawing, logarithm=2 really compresses the irradiance (it did nothing)."""
    from diffractio import um
    from diffractio.diffractio import Diffractio

    xs = np.linspace(-5 * um, 5 * um, 64)
    zs = np.linspace(0, 4 * um, 32)
    E = Diffractio("vector", "field", x=xs, z=zs, wavelength=0.6328 * um)
    E.Ex = np.exp(-(E.X**2) / um**2).astype(complex)
    E.Ey = np.zeros_like(E.Ex)
    E.Ez = np.zeros_like(E.Ex)
    E.Hx = np.zeros_like(E.Ex)
    E.Hy = E.Ex / 376.73
    E.Hz = np.zeros_like(E.Ex)
    images = []
    for logarithm in (0, 2):
        E.draw("irradiance", logarithm=logarithm)
        images.append(plt.gcf().axes[0].images[0].get_array())
        plt.close("all")
    linear, logarithmic = (im / im.max() for im in images)
    assert (logarithmic > 0.5).sum() > 1.5 * (linear > 0.5).sum()


# Components drawn together (Ix, Iy, Iz; S0..S3; Ex, Ey, Ez) share the maximum of the logarithm: a
# weak component is drawn weak, as before B83, and not normalized to its own maximum.


def test_reference():
    drawn = normalize_draw(positive, 2, reference=10 * positive.max())
    np.testing.assert_allclose(drawn, np.log1p(1e2 * positive / (10 * positive.max())) / np.log1p(1e2))


@pytest.mark.parametrize("units", [1e-11, 1, 1e6])
def test_group_keeps_ratio(units):
    strong, weak = normalize_draw_group((units * positive, 1e-2 * units * positive), 2)
    np.testing.assert_allclose(strong.max(), 1)
    np.testing.assert_allclose(weak.max(), np.log1p(1) / np.log1p(1e2))


def test_group_signed_and_without_logarithm():
    S0, S3 = normalize_draw_group((positive, 1e-3 * signed), 2)
    np.testing.assert_array_equal(np.sign(S3), np.sign(signed))
    assert np.abs(S3).max() <= np.log1p(1e2 * 1e-3) / np.log1p(1e2)  # 2 %, not 100 %
    S0, S3 = normalize_draw_group((positive, 1e-3 * signed), 0)
    np.testing.assert_array_equal(S3, 1e-3 * signed)


def vector_XY(Ez_factor):
    from diffractio import um
    from diffractio.diffractio import Diffractio

    xs = np.linspace(-5 * um, 5 * um, 64)
    E = Diffractio("vector", "field", x=xs, y=xs, wavelength=0.6328 * um)
    E.Ex = np.exp(-(E.X**2 + E.Y**2) / um**2).astype(complex)
    E.Ey = 1j * E.Ex
    E.Ez = Ez_factor * E.Ex
    return E


def test_vector_negligible_Iz_not_drawn():
    """Iz of 1e-8 times Ix is not drawn (percentage_Ez = 1e-6), also with logarithm."""
    E = vector_XY(1e-4)
    for logarithm in (0, 2):
        h1, h2, h3 = E.draw("intensities", logarithm=logarithm)
        plt.close("all")
        assert h3 is None, logarithm


def test_vector_weak_Iz_weak():
    """Iz of 1e-2 times Ix is drawn weaker than Ix, not normalized to 1."""
    E = vector_XY(0.1)
    E.draw("intensities", logarithm=2)
    Ix, Iy, Iz = (ax.images[0].get_array() for ax in plt.gcf().axes if ax.images)
    plt.close("all")
    np.testing.assert_allclose(Ix.max(), 1)
    assert Iz.max() < 0.2


def test_vector_stokes_S3_zero():
    """Circular-free light (S3 = 0 up to rounding) is not drawn as amplified noise in S3."""
    E = vector_XY(0)
    E.Ey = E.Ex * (1 + 1e-9j)
    E.draw("stokes", logarithm=2)
    images = [ax.images[0].get_array() for ax in plt.gcf().axes if ax.images]
    plt.close("all")
    assert np.abs(images[3]).max() < 1e-3
