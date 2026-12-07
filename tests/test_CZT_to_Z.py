"""Scalar_field_X.CZT at one x position along z gives a Scalar_field_Z with u of shape (num_z,) (B41)."""

import numpy as np

from diffractio import Diffractio, mm, nm


def test_CZT_X_to_Z_shape_and_DOF():
    radius = 1 * mm
    x = np.linspace(-radius, radius, 512)
    wavelength = 550 * nm
    focal = 50 * mm
    t0 = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t0.lens(x0=0, focal=focal, radius=radius)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave(A=1)

    z = np.linspace(focal - 5 * mm, focal + 5 * mm, 128)
    u_z = (t0 * u0).CZT(z, 0, 0)

    assert type(u_z).__name__ == "Scalar_field_Z"
    assert u_z.u.shape == z.shape
    dof = u_z.DOF(percentage=0.5, remove_background=True)
    assert 0 < dof < z[-1] - z[0]
