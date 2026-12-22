"""fft and ifft of Scalar_field_X and Scalar_field_XY: parameter focal (B181).

The parameter z of fft and ifft is the focal length of a lens (output at its focal plane), not a distance of
propagation: it is now called focal, as in Vector_field_XY.VFFT. z is still accepted, with a DeprecationWarning.
With focal=None (default) the output is in directions, sin(theta), in X and in XY. Before, z=0 (the default in XY)
kept the coordinates of the input in XY (the frequencies were drawn with the positions of the mask) and gave the
directions in X.
"""

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def axis(num, step):
    return (np.arange(num) - num // 2) * step


def field_X():
    u = Diffractio("scalar", "source", x=axis(256, 0.8 * um), wavelength=wavelength)
    u.gauss_beam(x0=10 * um, w0=20 * um, z0=0)
    return u


def field_XY():
    x = axis(128, 0.8 * um)
    u = Diffractio("scalar", "source", x=x, y=axis(96, 1.0 * um), wavelength=wavelength)
    u.gauss_beam(r0=(10 * um, -5 * um), w0=20 * um, z0=0)
    return u


def directions(x):
    return np.fft.fftshift(np.fft.fftfreq(len(x), x[1] - x[0])) * wavelength


@pytest.mark.parametrize("field", [field_X, field_XY])
def test_default_is_directions(field):
    """Without focal the output is in directions, sin(theta), in X and in XY."""
    u = field()
    f = u.fft(new_field=True)
    np.testing.assert_allclose(f.x, directions(u.x), atol=1e-15)
    if hasattr(u, "y"):
        np.testing.assert_allclose(f.y, directions(u.y), atol=1e-15)


@pytest.mark.parametrize("field", [field_X, field_XY])
def test_focal(field):
    """With focal the output is at the focal plane of the lens, positions wavelength * focal * frequency."""
    u = field()
    focal = 2 * mm
    f = u.fft(focal=focal, new_field=True)
    np.testing.assert_allclose(f.x, directions(u.x) * focal, rtol=1e-12)
    back = f.ifft(focal=focal, new_field=True)
    np.testing.assert_allclose(back.u, u.u, atol=1e-12)
    np.testing.assert_allclose(back.x, u.x, atol=1e-9)


@pytest.mark.parametrize("field", [field_X, field_XY])
def test_z_is_deprecated(field):
    """z still works, as focal, with a DeprecationWarning."""
    u = field()
    expected = u.fft(focal=2 * mm, new_field=True)
    with pytest.warns(DeprecationWarning, match="focal"):
        f = u.fft(z=2 * mm, new_field=True)
    np.testing.assert_allclose(f.u, expected.u)
    np.testing.assert_allclose(f.x, expected.x)
    with pytest.warns(DeprecationWarning, match="focal"):
        back = f.ifft(z=2 * mm, new_field=True)
    np.testing.assert_allclose(back.u, u.u, atol=1e-12)


@pytest.mark.parametrize("field", [field_X, field_XY])
def test_focal_zero(field):
    """focal=0 is not a lens: ValueError (None gives the directions)."""
    u = field()
    with pytest.raises(ValueError):
        u.fft(focal=0, new_field=True)
    with pytest.raises(ValueError):
        u.ifft(focal=0, new_field=True)


@pytest.mark.parametrize("field", [field_X, field_XY])
def test_focal_and_z(field):
    """focal and z at the same time: TypeError."""
    u = field()
    with pytest.raises(TypeError):
        u.fft(focal=1 * mm, z=1 * mm, new_field=True)
