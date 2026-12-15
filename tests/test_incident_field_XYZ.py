# !/usr/bin/env python3

"""Scalar_field_XYZ.incident_field, as in Scalar_field_XZ (B49).

- incident_field(u0): u0 is the field at the first plane (self.u0); u is not changed.
- incident_field(u0, z0): u0 is a source placed at z0, added to u; it is not the field at the
  first plane. WPM and BPM propagate it from z0: before z0 the field is zero.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 32)
y = np.linspace(-15 * um, 15 * um, 28)
z = np.linspace(0 * um, 30 * um, 31)
iz0 = 10


def gauss_source():
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.gauss_beam(r0=(2 * um, -1 * um), w0=(6 * um, 6 * um), z0=0)
    return u0


def test_incident_field_at_the_beginning():
    u0 = gauss_source()
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.incident_field(u0)
    assert u.u0 is u0
    assert not np.any(u.u)  # the field is computed by the propagation methods


@pytest.mark.parametrize("method", ["WPM", "BPM"])
def test_incident_field_at_z0(method):
    """A source at z0: zero before z0, u0 at z0, and then the same propagation as a field that
    starts at z0 (B49: it was also used as the field at z = 0)."""
    u0 = gauss_source()
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.incident_field(u0, z0=z[iz0])
    assert not np.any(u.u0.u)
    getattr(u, method)(absorbing_edges=False)

    assert np.abs(u.u[:, :, :iz0]).max() == 0
    assert np.allclose(u.u[:, :, iz0], u0.u)

    reference = Diffractio("scalar", "mask", x=x, y=y, z=z[iz0:], wavelength=wavelength)
    reference.incident_field(u0)
    getattr(reference, method)(absorbing_edges=False)
    assert np.allclose(u.u[:, :, iz0:], reference.u, atol=1e-12)


def test_incident_field_as_in_XZ():
    """The same in XZ (reference behaviour)."""
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=2 * um, w0=6 * um, z0=0)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0, z0=z[iz0])
    u.WPM(absorbing_edges=False)
    assert np.abs(u.u[:iz0]).max() == 0
    assert np.allclose(u.u[iz0], u0.u)
