"""B71: calling WPM, BPM or FP_WPM twice gives the same field (it was added to the previous one).

The sources placed inside the volume with incident_field(u0, z0) are still propagated.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 32)
y = np.linspace(-15 * um, 15 * um, 24)
z = np.linspace(0, 6 * um, 7)


def scalar_XZ(z0=None):
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=8 * um, z0=0)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0, z0=z0)
    return u


def scalar_XYZ(z0=None):
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=8 * um, z0=0)
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.incident_field(u0, z0=z0)
    return u


def vector_XZ():
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=8 * um, z0=0)
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex = u0.u
    E0.Ey = np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    return E


def vector_XYZ():
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=8 * um, z0=0)
    E0 = Diffractio("vector", "source", x=x, y=y, wavelength=wavelength)
    E0.constant_polarization(u=u0, v=(1, 0))
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    E.incident_field(E0)
    return E


CASES = [
    (scalar_XZ, "WPM", {"kind": "schmidt"}),
    (scalar_XZ, "WPM", {"kind": "scalar"}),
    (scalar_XZ, "BPM", {}),
    (scalar_XZ, "BPM", {"division": 2}),
    (scalar_XYZ, "WPM", {}),
    (scalar_XYZ, "BPM", {}),
]


@pytest.mark.parametrize("make, method, kwargs", CASES)
def test_scalar_twice(make, method, kwargs):
    u = make()
    getattr(u, method)(has_edges=False, verbose=False, **kwargs)
    first = u.u.copy()
    getattr(u, method)(has_edges=False, verbose=False, **kwargs)
    np.testing.assert_allclose(u.u, first, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("make, method", [(vector_XZ, "FP_WPM"), (vector_XZ, "BWPM"), (vector_XYZ, "FP_WPM")])
def test_vector_twice(make, method):
    E = make()
    getattr(E, method)(has_edges=False, verbose=False)
    first = [E.Ex.copy(), E.Ey.copy(), E.Ez.copy()]
    getattr(E, method)(has_edges=False, verbose=False)
    for now, before in zip([E.Ex, E.Ey, E.Ez], first):
        np.testing.assert_allclose(now, before, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("make, method, kwargs", CASES)
def test_internal_source(make, method, kwargs):
    """A source at z0 inside the volume: zero before z0, the propagated source after, twice."""
    iz = 3
    u = make(z0=z[iz])
    for _ in range(2):
        getattr(u, method)(has_edges=False, verbose=False, **kwargs)
        u_xz = u.u if u.u.ndim == 2 else np.moveaxis(u.u, -1, 0)  # (z, ...)
        assert np.abs(u_xz[:iz]).max() == 0
        assert np.abs(u_xz[iz:]).max() > 0.5


def test_internal_source_same_as_incident():
    """A source at z0 gives the same field as the incident field propagated from z0."""
    u_inner = scalar_XZ(z0=z[2])
    u_inner.WPM(has_edges=False, verbose=False)

    u_first = scalar_XZ()
    u_first.z = z[2:] - z[2]
    u_first.n = u_first.n[2:]
    u_first.u = u_first.u[2:]
    u_first.WPM(has_edges=False, verbose=False)
    np.testing.assert_allclose(u_inner.u[2:], u_first.u, atol=1e-12)



def half_space_BWPM(theta):
    """BWPM of a plane wave (Ex) on a half space n = 1.5 starting at z = 5 um."""
    xs = np.linspace(-20 * um, 20 * um, 64)
    zs = np.linspace(0, 10 * um, 201)
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.plane_wave(theta=theta)
    E0 = Diffractio("vector", "field", x=xs, wavelength=wavelength)
    E0.Ex = u0.u
    E0.Ey = np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=xs, z=zs, wavelength=wavelength)
    E.incident_field(E0)
    E.n[zs > 5 * um, :] = 1.5
    back = E.BWPM(has_edges=False, verbose=False)
    before = (zs > 1 * um) & (zs < 4 * um)
    return E, back, before


def test_BWPM_keeps_reflected_field():
    """B71 regression: BWPM propagates the reflected field with FP_WPM from inner sources.

    With the reset of FP_WPM the reflected field was lost (it was zero everywhere).
    """
    theta = np.arcsin(2 * wavelength / (40 * um))  # a plane wave of the FFT grid
    E, back, before = half_space_BWPM(theta)
    assert np.abs(back.Ex[before, 32]).min() > 0.1
    assert np.abs(E.Ex[before, 32]).max() - np.abs(E.Ex[before, 32]).min() > 0.2


@pytest.mark.xfail(reason="B84: BWPM kernel loses the mean component and the TM factor is wrong", strict=True)
def test_BWPM_reflection_normal_incidence():
    """Normal incidence on n = 1.5 (r = -0.2): before the interface |Ex| oscillates in [0.8, 1.2]."""
    E, _, before = half_space_BWPM(0)
    r = (1 - 1.5) / (1 + 1.5)
    np.testing.assert_allclose(np.abs(E.Ex[before, 32]).max(), 1 + abs(r), atol=0.02)
    np.testing.assert_allclose(np.abs(E.Ex[before, 32]).min(), 1 - abs(r), atol=0.02)
