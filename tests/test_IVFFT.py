"""IVFFT of Vector_field_XY, the inverse of VFFT.

B109: IVFFT was not the inverse of VFFT (VFFT and then IVFFT gave a field with overlap 0.0003 with the initial
     one): it applied the pupil, the factor G and the angles theta = r / focal with the coordinates of the focal
     plane, as if they were the coordinates of the lens, and the output coordinates had no wavelength.
B95: IVFFT called self.pupil, which changed Ex, Ey, Ez of the field also with new_field=True.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def lens_field(num):
    """Gaussian beam, off the axis, with polarization at 30 degrees, at the lens."""
    x = (np.arange(num) - num // 2) * (40 * um / num)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.gauss_beam(r0=(3 * um, -2 * um), w0=6 * um, z0=0)
    E.constant_polarization(u=u, v=(np.cos(np.pi / 6), np.sin(np.pi / 6)))
    return E


@pytest.mark.parametrize("num", [256, 257])
@pytest.mark.parametrize("focal", [20 * um, 200 * um])
def test_round_trip(num, focal):
    """B109: VFFT and then IVFFT give the field at the lens (inside the pupil) and its coordinates."""
    radius = 15 * um
    E = lens_field(num)
    F = E.VFFT(radius=radius, focal=focal, new_field=True)
    B = F.IVFFT(radius=radius, focal=focal, new_field=True)
    np.testing.assert_allclose(B.x, E.x, atol=1e-9)
    np.testing.assert_allclose(B.y, E.y, atol=1e-9)
    inside = E.X**2 + E.Y**2 < (0.95 * radius) ** 2
    for name in ("Ex", "Ey", "Ez"):
        initial, back = getattr(E, name)[inside], getattr(B, name)[inside]
        np.testing.assert_allclose(back, initial, atol=1e-9 * np.abs(E.Ex).max())
    outside = E.X**2 + E.Y**2 > (1.05 * radius) ** 2
    assert np.abs(B.Ex[outside]).max() == 0


def test_does_not_change_the_field():
    """B95: IVFFT with new_field=True does not change the field."""
    E = lens_field(128)
    F = E.VFFT(radius=15 * um, focal=20 * um, new_field=True)
    copies = [getattr(F, name).copy() for name in ("Ex", "Ey", "Ez")]
    F.IVFFT(radius=15 * um, focal=20 * um, new_field=True)
    for name, copy in zip(("Ex", "Ey", "Ez"), copies):
        np.testing.assert_array_equal(getattr(F, name), copy)
