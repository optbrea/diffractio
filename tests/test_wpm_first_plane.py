# !/usr/bin/env python3

"""Ez and H at the first plane z0 of FP_WPM and BWPM (Vector_field_XZ and Vector_field_XYZ) (B133).

They were copied from the second plane, while Ex and Ey of the first plane are the incident field: the phase
exp(i k dz) between both planes changed <S> = 1/2 Re(E x H*) at z0 by cos(k dz), which could be negative (the energy
flowing backwards). Now they are computed from the incident field at z0.
"""

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 64)
y = np.linspace(-20 * um, 20 * um, 64)
z = np.linspace(0 * um, 20 * um, 50)  # dz = 0.41 um: cos(k dz) < 0


def field(frame, theta=10 * degrees):
    """Gaussian beam tilted theta in the plane XZ, polarized along y, in vacuum."""
    if frame == "XZ":
        u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
        u0.gauss_beam(x0=0 * um, w0=8 * um, z0=0 * um, theta=theta)
        E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
        E0.Ex, E0.Ey = np.zeros_like(u0.u), u0.u
        EM = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    else:
        u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
        u0.gauss_beam(r0=(0 * um, 0 * um), w0=8 * um, z0=0 * um, theta=theta, phi=0 * degrees)
        E0 = Diffractio("vector", "source", x=x, y=y, wavelength=wavelength)
        E0.constant_polarization(u0, v=(0, 1))
        EM = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    EM.incident_field(E0)
    return EM


def first_planes(frame, array):
    """Planes z0 and z1 of an array of the field."""
    array = np.asarray(array)
    if frame == "XZ":  # (len(z), len(x))
        return array[0], array[1]
    return array[:, :, 0], array[:, :, 1]


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_poynting_at_the_first_plane(frame, method):
    """In vacuum, <S> at z0 is the same as at z1 (the beam hardly changes in dz), along the beam."""
    EM = field(frame)
    getattr(EM, method)(verbose=False)
    vectors = EM.get("poynting_vector_averaged")
    scale = max(np.abs(first_planes(frame, S)[1]).max() for S in vectors)
    for S in vectors:
        S0, S1 = first_planes(frame, S)
        np.testing.assert_allclose(S0, S1, atol=0.02 * scale)
    Sz0, _ = first_planes(frame, EM.get("poynting_vector_averaged")[2])
    assert Sz0.max() > 0 and Sz0.min() > -1e-3 * Sz0.max()


@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_H_at_the_first_plane_is_in_phase_with_E(frame):
    """Ez and H at z0 have the phase of the incident field at z0, as at the other planes: H z1 / H z0 = E z1 / E z0."""
    EM = field(frame)
    EM.FP_WPM(verbose=False)
    Ey0, Ey1 = first_planes(frame, EM.Ey)
    center = np.unravel_index(np.argmax(np.abs(Ey0)), Ey0.shape)
    ratio_E = Ey1[center] / Ey0[center]
    for H in (EM.Hx, EM.Hz):
        H0, H1 = first_planes(frame, H)
        assert H1[center] / H0[center] == pytest.approx(ratio_E, rel=0.02)


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_E_at_the_first_plane_is_the_incident_field(frame, method):
    """Vector_field_XZ copied also Ex and Ey from the second plane: the plane z0 was not the incident field."""
    EM = field(frame)
    Ex_incident, Ey_incident = (np.array(a) for a in first_planes(frame, EM.Ex)[:1] + first_planes(frame, EM.Ey)[:1])
    getattr(EM, method)(verbose=False)
    Ex0, Ey0 = first_planes(frame, EM.Ex)[0], first_planes(frame, EM.Ey)[0]
    np.testing.assert_allclose(Ex0, Ex_incident, atol=1e-12)
    np.testing.assert_allclose(Ey0, Ey_incident, atol=1e-12 * np.abs(Ey_incident).max())


@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
def test_no_power_warning_with_absorbing_edges(frame, method):
    """B136: a plane wave that fills the window loses some light at the absorbing edges of the first step. The
    reference of the power warning was the second plane (z0 was not the incident field before B133), so the
    incident field at z0 seemed a growth of 8 % (XZ) or 20 % (XYZ). The reference is now z0."""
    import warnings

    if frame == "XZ":
        u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
        u0.plane_wave()
        E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
        E0.Ex, E0.Ey = u0.u, np.zeros_like(u0.u)
        EM = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    else:
        u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
        u0.plane_wave()
        E0 = Diffractio("vector", "source", x=x, y=y, wavelength=wavelength)
        E0.constant_polarization(u0, v=(1, 0))
        EM = Diffractio("vector", "field", x=x, y=y, z=z[:16], wavelength=wavelength)
    EM.incident_field(E0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        getattr(EM, method)(absorbing_edges=True)
