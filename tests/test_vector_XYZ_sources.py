# !/usr/bin/env python3
"""B188: Vector_field_XYZ.FP_WPM and BWPM with a source placed at z0 gave NaN at every plane.

incident_field(E0, z0) set the incident field Ex0, Ey0 to None, and FP_WPM and BWPM wrote it at the first plane:
None in a complex array is NaN. Without incident field (Ex0 = None from the start) the same happened. Now, as in
Vector_field_XZ, the incident field is zero by default and a source at z0 does not remove it.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 32)
y = np.linspace(-15 * um, 15 * um, 24)
z = np.linspace(0, 12 * um, 13)
iz0 = 6


def source():
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.gauss_beam(r0=(2 * um, -1 * um), w0=8 * um, z0=0)
    E0 = Diffractio("vector", "source", x=x, y=y, wavelength=wavelength)
    E0.constant_polarization(u=u0, v=(1, 0.5j))
    return E0


def new_field():
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    E.n[:, :, iz0 + 3 :] = 1.5  # an interface after the source
    return E


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
def test_source_at_z0(method):
    """A source at z0: finite field, zero before z0 (FP_WPM, which does not reflect) and the source at z0."""
    E = new_field()
    E.incident_field(source(), z0=z[iz0])
    getattr(E, method)(verbose=False)
    for c in (E.Ex, E.Ey, E.Ez, E.Hx, E.Hy, E.Hz):
        assert np.all(np.isfinite(c))
    assert np.abs(E.Ex[:, :, iz0 + 1]).max() > 0.1
    if method == "FP_WPM":
        assert not np.any(E.Ex[:, :, :iz0])


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
def test_without_incident_field(method):
    """Without incident field and without sources the field is zero, not NaN."""
    E = new_field()
    getattr(E, method)(verbose=False)
    assert np.all(np.isfinite(E.Ex)) and not np.any(E.Ex)


def test_incident_field_and_source_at_z0():
    """The incident field at the first plane is kept when a source is placed later at z0 (as in Vector_field_XZ):
    by linearity, the result is the sum of the two propagations."""
    E0 = source()
    both = new_field()
    both.incident_field(E0)
    both.incident_field(E0, z0=z[iz0])
    both.FP_WPM(verbose=False)

    first = new_field()
    first.incident_field(E0)
    first.FP_WPM(verbose=False)

    second = new_field()
    second.incident_field(E0, z0=z[iz0])
    second.FP_WPM(verbose=False)

    assert np.all(np.isfinite(both.Ex)) and np.abs(both.Ex[:, :, iz0 + 1]).max() > 0.1
    np.testing.assert_allclose(both.Ex, first.Ex + second.Ex, atol=1e-12)
    np.testing.assert_allclose(both.Hy, first.Hy + second.Hy, atol=1e-12)
