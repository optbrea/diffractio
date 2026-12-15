"""B97: the vector propagators (VCZT of X and XY, VRS, VFFT) compute only E. H was left as zeros in Vector_field_X
(drawn and used as if it had been computed), Vector_field_XY had no attribute Hx (AttributeError in draw('EH')), and
Vector_field_XZ.final_field failed with TypeError when H had not been computed. Now, as in XZ and XYZ, H is None
while it has not been computed: get('H') and the drawings of H raise ValueError, and final_field copies H only if
it exists."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from diffractio import um
from diffractio.vector_fields_X import Vector_field_X
from diffractio.vector_fields_XY import Vector_field_XY
from diffractio.vector_fields_XZ import Vector_field_XZ

wavelength = 0.6 * um
x = np.linspace(-20 * um, 20 * um, 64)


def field_X():
    v = Vector_field_X(x, wavelength)
    v.Ex = np.exp(-(x**2) / 25) + 0j
    return v


def field_XY():
    v = Vector_field_XY(x, x, wavelength)
    X, Y = np.meshgrid(x, x)
    v.Ex = np.exp(-(X**2 + Y**2) / 25) + 0j
    return v


def assert_H_not_computed(field):
    assert field.Hx is None and field.Hy is None and field.Hz is None
    with pytest.raises(ValueError, match="H has not been computed"):
        field.get("H")
    assert field.get("EH")[1] is None


@pytest.mark.parametrize("z", [50 * um, np.linspace(10 * um, 50 * um, 4)])
def test_X_VCZT(z):
    assert_H_not_computed(field_X().VCZT(z))


@pytest.mark.parametrize("method", ["VCZT", "VRS"])
def test_XY_propagation(method):
    assert_H_not_computed(getattr(field_XY(), method)(50 * um))


def test_new_fields():
    assert_H_not_computed(field_X())
    assert_H_not_computed(field_XY())


@pytest.mark.parametrize("kind", ["EH", "E2H2"])
def test_XY_draw_H_not_computed(kind):
    with pytest.raises(ValueError, match="Hx is None"):
        field_XY().draw(kind=kind)


def test_X_draw_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        field_X().draw(kind="EH")


def test_XZ_final_field():
    z = np.linspace(0, 10 * um, 5)
    xz = Vector_field_XZ(x, z, wavelength)
    xz.Ex = np.ones((len(z), len(x)), complex)
    xz.Ey = np.zeros_like(xz.Ex)
    xz.Ez = np.zeros_like(xz.Ex)
    final = xz.final_field()
    assert_H_not_computed(final)
    xz.Hx, xz.Hy, xz.Hz = 2 * xz.Ex, 3 * xz.Ex, 4 * xz.Ex
    final = xz.final_field()
    np.testing.assert_allclose(final.Hy, 3 * xz.Ex[-1])


@pytest.mark.parametrize(
    "kind", ["poynting_vector", "poynting_vector_averaged", "poynting_total", "energy_density", "irradiance"]
)
@pytest.mark.parametrize("field", [field_X, field_XY])
def test_magnitudes_with_H_not_computed(field, kind):
    """B125: the magnitudes that need H failed with TypeError (abs of None) instead of the ValueError of get('H')."""
    with pytest.raises(ValueError, match="H has not been computed"):
        field().get(kind)
