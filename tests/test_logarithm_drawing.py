"""B83: the logarithmic scale of the drawings does not depend on the units of the data.

normalize_draw applied log(logarithm |u| + 1) to the data as they are: for the vector quantities in SI
units (|<S>| ~ 1e-3 W/m^2, <u> ~ 1e-11 J/m^3) the logarithm did almost nothing, and differently for each
quantity. Now it is log(1 + logarithm |u| / max|u|) / log(1 + logarithm), with the sign of u.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio.utils_drawing import normalize_draw

x = np.linspace(0, 1, 201)
positive = np.exp(-((x - 0.5) ** 2) / 0.01)
signed = np.cos(20 * x) * positive


@pytest.mark.parametrize("data", [positive, signed])
@pytest.mark.parametrize("units", [1e-11, 1e-3, 1, 1e6])
def test_independent_of_units(data, units):
    np.testing.assert_allclose(normalize_draw(units * data, 1e2), normalize_draw(data, 1e2), atol=1e-12)


def test_range_and_sign():
    drawn = normalize_draw(signed, 1e2)
    np.testing.assert_allclose(np.abs(drawn).max(), 1)
    np.testing.assert_array_equal(np.sign(drawn), np.sign(signed))
    np.testing.assert_allclose(normalize_draw(positive, 1e2).max(), 1)


def test_monotonic_and_compresses():
    drawn = normalize_draw(np.linspace(0, 1, 11), 1e2)
    assert np.all(np.diff(drawn) > 0)
    assert drawn[1] > 0.4  # 10 % of the maximum is shown at more than 40 % with logarithm=1e2


def test_without_logarithm_unchanged():
    np.testing.assert_array_equal(normalize_draw(1e-3 * positive, 0), 1e-3 * positive)


def test_zero_field():
    np.testing.assert_array_equal(normalize_draw(np.zeros(5), 10), np.zeros(5))


def test_vector_irradiance_logarithm_acts():
    """In a vector XZ drawing, logarithm=1e2 really compresses the irradiance (it did nothing)."""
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
    for logarithm in (0, 1e2):
        E.draw("irradiance", logarithm=logarithm)
        images.append(plt.gcf().axes[0].images[0].get_array())
        plt.close("all")
    linear, logarithmic = (im / im.max() for im in images)
    assert (logarithmic > 0.5).sum() > 1.5 * (linear > 0.5).sum()
