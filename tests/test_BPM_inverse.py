"""B121: Scalar_field_XZ.BPM_inverse and BPM_back_propagation were not the inverse of BPM when n changes with x
(error 4 % with a square of n = 1.5, 20 % with n = 4). A BPM step is exp(i k0 dz n) after the diffraction; its
inverse with phase conjugation is the diffraction after exp(i k0 dz n), but the reversed field was propagated with
the forward order. Now the reversed propagation applies the phase first, and the inverse is exact (round-off) for
any real refractive index."""

import numpy as np
import pytest

from diffractio import um
from diffractio.scalar_masks_XZ import Scalar_mask_XZ
from diffractio.scalar_sources_X import Scalar_source_X

x = np.linspace(-25 * um, 25 * um, 256)
z = np.linspace(0, 75 * um, 256)
wavelength = 5 * um


def mask(n_square, at_start=False):
    u = Scalar_mask_XZ(x=x, z=z, wavelength=wavelength)
    u.square(r0=(0, 45 * um), size=(25 * um, 25 * um), angle=0, refractive_index=n_square)
    if at_start:
        # the refractive index also changes with x at the first and last planes
        u.square(r0=(10 * um, 0), size=(10 * um, 20 * um), angle=0, refractive_index=1.3)
        u.square(r0=(-10 * um, 75 * um), size=(10 * um, 20 * um), angle=0, refractive_index=1.2)
    return u


def gauss():
    u0 = Scalar_source_X(x=x, wavelength=wavelength)
    u0.gauss_beam(A=1, x0=-10 * um, z0=0, w0=8 * um, theta=0)
    return u0


@pytest.mark.parametrize("n_square, at_start", [(1.5, False), (4, False), (1.5, True)])
def test_BPM_inverse_gives_the_incident_field(n_square, at_start):
    u = mask(n_square, at_start)
    u0 = gauss()
    u.incident_field(u0)
    u.BPM(absorbing_edges=False)
    back = u.BPM_inverse()
    np.testing.assert_allclose(back.u, u.u, atol=1e-9 * np.abs(u0.u).max())


@pytest.mark.parametrize("n_square", [1.5, 4])
def test_BPM_back_propagation_then_BPM_gives_the_source(n_square):
    u = mask(n_square, at_start=True)
    source = gauss()
    u.incident_field(source, z0=z[-1])
    back = u.BPM_back_propagation()

    forward = mask(n_square, at_start=True)
    u0 = Scalar_source_X(x=x, wavelength=wavelength)
    u0.u = back.u[0].copy()
    forward.incident_field(u0)
    forward.BPM(absorbing_edges=False)
    np.testing.assert_allclose(forward.u[-1], source.u, atol=1e-9)
