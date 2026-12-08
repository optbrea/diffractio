"""Scalar_field_X.CZT with an array of z uses the backward kernel for each negative z (B54)."""

import numpy as np

from diffractio import Diffractio, mm, nm, um


def _field():
    x = np.linspace(-250 * um, 250 * um, 256)
    u0 = Diffractio("scalar", "source", x=x, wavelength=633 * nm)
    u0.gauss_beam(x0=0, w0=50 * um, z0=0, A=1)
    t0 = Diffractio("scalar", "mask", x=x, wavelength=633 * nm)
    t0.slit(x0=0, size=200 * um)
    return t0 * u0


def test_CZT_array_z_matches_single_z_with_negative_values():
    u1 = _field()
    xout = np.linspace(-200 * um, 200 * um, 64)
    z = np.array([-2 * mm, -1 * mm, 1 * mm, 2 * mm])

    u_xz = u1.CZT(z, xout)

    for i, z_now in enumerate(z):
        u_single = u1.CZT(float(z_now), xout)
        np.testing.assert_allclose(u_xz.u[i, :], u_single.u, rtol=1e-10, atol=1e-12)


def test_CZT_array_z_mixed_signs_one_x_position():
    u1 = _field()
    z = np.array([-1 * mm, 1 * mm])

    u_z = u1.CZT(z, 0.0)

    for i, z_now in enumerate(z):
        u_single = u1.CZT(float(z_now), 0.0)
        np.testing.assert_allclose(u_z.u[i], u_single, rtol=1e-10, atol=1e-12)
