"""fft and ifft of Scalar_field_X and Scalar_field_XY.

B56/B96: the axis of frequencies was linspace(-f_N, f_N, N), with step 1/((N - 1) dx) instead of 1/(N dx), and with
     N even the zero order was at +step/2 instead of 0. ifft applied fftshift after the transform, so fft and then
     ifft did not give the field back (a beam at x = 30 um came back at x = -170 um). Now the transforms are
     centred (ifftshift before fft and ifft, the origin is the pixel N//2) and the axes are
     fftshift(fftfreq(N, dx)) * wavelength (* z).
B59: remove0 was True by default in Scalar_field_XY (a hidden high-pass filter) and False in Scalar_field_X. Now
     False in both.
"""

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def centred_axis(num, step):
    """Axis with the origin at the pixel num // 2, as the centred FFT."""
    return (np.arange(num) - num // 2) * step


@pytest.fixture(params=[512, 513])
def x(request):
    return centred_axis(request.param, 0.8 * um)


def test_X_axis(x):
    """The axis of fft is fftshift(fftfreq(N, dx)) * wavelength (* z)."""
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave()
    dx = x[1] - x[0]
    expected = np.fft.fftshift(np.fft.fftfreq(len(x), dx)) * wavelength
    np.testing.assert_allclose(u.fft(focal=None, new_field=True).x, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(u.fft(focal=2 * mm, new_field=True).x, expected * 2 * mm, rtol=1e-12)


@pytest.mark.parametrize("order", [0, 7, -12])
def test_X_plane_wave_direction(x, order):
    """A plane wave with sin(theta) = order * wavelength / (N dx) gives one point at sin(theta)."""
    sin_theta = order * wavelength / (len(x) * (x[1] - x[0]))
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave(theta=np.arcsin(sin_theta))
    f = u.fft(focal=None, new_field=True)
    assert f.x[np.argmax(np.abs(f.u))] == pytest.approx(sin_theta, abs=1e-12)


def test_X_centred_gauss_is_real(x):
    """B56: a Gaussian centred at x = 0 has a real and positive transform (no phase (-1)^k)."""
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=0, w0=20 * um, z0=0)
    f = u.fft(focal=None, new_field=True)
    assert np.abs(np.imag(f.u)).max() < 1e-9 * np.abs(f.u).max()
    assert np.real(f.u).min() > -1e-9 * np.abs(f.u).max()


def test_X_round_trip(x):
    """B56: fft and then ifft give the same field and the same coordinates."""
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=30 * um, w0=20 * um, z0=1 * mm)
    for z in (None, 5 * mm):
        back = u.fft(focal=z, new_field=True).ifft(focal=z, new_field=True)
        np.testing.assert_allclose(back.u, u.u, atol=1e-12)
        np.testing.assert_allclose(back.x, x, atol=1e-9)


def test_X_two_fft_invert(x):
    """Two fft (4f system): the image is -i u(-x), around the pixel N//2 (fft with z is normalized: each one
    multiplies by dx / sqrt(i wavelength f), and dx dx_f N = wavelength f)."""
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.gauss_beam(x0=30 * um, w0=20 * um, z0=0)
    image = u.fft(focal=10 * mm, new_field=True).fft(focal=10 * mm, new_field=True)
    # u(-x) around the pixel i0 = N//2: index i goes to 2 i0 - i (modulo N)
    i0 = len(x) // 2
    flipped = u.u[(2 * i0 - np.arange(len(x))) % len(x)]
    np.testing.assert_allclose(image.u, -1j * flipped, atol=1e-12)
    np.testing.assert_allclose(image.x, x, atol=1e-9)


def test_X_remove0_default(x):
    """B59: remove0 is False by default: the zero order of a plane wave is kept."""
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave()
    assert np.abs(u.fft(focal=None, new_field=True).u).max() == pytest.approx(len(x))


@pytest.fixture(params=[(256, 192), (257, 193)])
def xy(request):
    nx, ny = request.param
    return centred_axis(nx, 0.8 * um), centred_axis(ny, 1.0 * um)


def test_XY_axes_and_direction(xy):
    """Axes fftshift(fftfreq) * wavelength * z, and a tilted plane wave gives one point at its direction."""
    x, y = xy
    sx = 5 * wavelength / (len(x) * (x[1] - x[0]))
    sy = -3 * wavelength / (len(y) * (y[1] - y[0]))
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.u = np.exp(2j * np.pi / wavelength * (sx * u.X + sy * u.Y))
    f = u.fft(focal=None, new_field=True)
    np.testing.assert_allclose(f.x, np.fft.fftshift(np.fft.fftfreq(len(x), x[1] - x[0])) * wavelength, atol=1e-15)
    np.testing.assert_allclose(f.y, np.fft.fftshift(np.fft.fftfreq(len(y), y[1] - y[0])) * wavelength, atol=1e-15)
    iy, ix = np.unravel_index(np.argmax(np.abs(f.u)), f.u.shape)
    assert f.x[ix] == pytest.approx(sx, abs=1e-12)
    assert f.y[iy] == pytest.approx(sy, abs=1e-12)


def test_XY_round_trip_and_remove0(xy):
    """B56, B59: fft and ifft give the field back (remove0=False by default) and the same coordinates."""
    x, y = xy
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(30 * um, -20 * um), w0=(25 * um, 15 * um), z0=1 * mm)
    for z in (None, 5 * mm):
        back = u.fft(focal=z, new_field=True).ifft(focal=z, new_field=True)
        np.testing.assert_allclose(back.u, u.u, atol=1e-12)
        np.testing.assert_allclose(back.x, x, atol=1e-9)
        np.testing.assert_allclose(back.y, y, atol=1e-9)


def test_XY_centred_gauss_is_real(xy):
    """B56: a Gaussian centred at (0, 0) has a real and positive transform."""
    x, y = xy
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=20 * um, z0=0)
    f = u.fft(focal=None, new_field=True)
    assert np.abs(np.imag(f.u)).max() < 1e-9 * np.abs(f.u).max()
    assert np.real(f.u).min() > -1e-9 * np.abs(f.u).max()


@pytest.mark.parametrize("num", [256, 257])
def test_VFFT_axes(num):
    """B96: the positions of VFFT at the focal plane are wavelength * focal * frequency (before focal * frequency,
    without the wavelength) and the focus of a centred beam is at (0, 0), as Scalar_field_XY.fft(focal=focal)."""
    x = centred_axis(num, 2.4 * mm / num)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u=1, v=(1, 0))
    focal = 10 * mm
    F = E.VFFT(radius=1 * mm, focal=focal, new_field=True)
    expected = np.fft.fftshift(np.fft.fftfreq(num, x[1] - x[0])) * wavelength * focal
    np.testing.assert_allclose(F.x, expected, rtol=1e-12)
    np.testing.assert_allclose(F.y, expected, rtol=1e-12)
    intensity = np.abs(F.Ex) ** 2 + np.abs(F.Ey) ** 2 + np.abs(F.Ez) ** 2
    iy, ix = np.unravel_index(np.argmax(intensity), intensity.shape)
    assert (F.x[ix], F.y[iy]) == (0, 0)
    # same focus as the scalar fft of the pupil (low numerical aperture)
    pupil = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    pupil.circle(r0=(0, 0), radius=1 * mm)
    scalar = np.abs(pupil.fft(focal=focal, new_field=True).u) ** 2
    np.testing.assert_allclose(np.abs(F.Ex) ** 2 / np.abs(F.Ex).max() ** 2, scalar / scalar.max(), atol=0.01)
