"""Far field of Scalar_field_X.to_far_field.

B60: to_far_field computed CZT at xout = sin(angles) z_obs, but CZT only uses xout[0], xout[-1] and len(xout):
     the field was computed on a grid uniform in x and labelled with the angles asked. Besides, the
     approximation of CZT, exp(-i k x x' / z), goes with tan(theta) on a plane. A plane wave at 20 degrees with
     angles from -40 to 40 degrees gave the maximum at 21.24 degrees. Now the far field is the Fraunhofer sum,
     u(theta) = cos(theta) sqrt(1 / (lambda z_obs)) sum u(x') exp(-i k x' sin(theta)) dx'.
"""

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
k = 2 * np.pi / wavelength


def tilted_slit(theta, size=150 * um):
    x = np.linspace(-100 * um, 100 * um, 4096)
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave(theta=theta)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t.slit(x0=0, size=size)
    return u * t


@pytest.mark.parametrize("theta", [0 * degrees, 20 * degrees, 50 * degrees])
def test_direction_of_plane_wave(theta):
    """B60: the maximum is at the angle of the plane wave, also with a wide range of angles."""
    u = tilted_slit(theta)
    angles = np.linspace(-70 * degrees, 70 * degrees, 2801)
    intensity = u.to_far_field(angles, has_draw=False, verbose=False)
    assert angles[np.argmax(intensity)] / degrees == pytest.approx(theta / degrees, abs=0.05)


def test_slit_pattern():
    """B60: slit of width a: I(theta) proportional to cos^2(theta) sinc^2(a sin(theta) / lambda)."""
    a = 10 * um
    u = tilted_slit(0, size=a)
    angles = np.linspace(-60 * degrees, 60 * degrees, 241)
    intensity = u.to_far_field(angles, has_draw=False, verbose=False)
    # a pixel more or less in the slit changes its width: use the width that the grid gives
    width = np.sum(np.abs(u.u) > 0.5) * (u.x[1] - u.x[0])
    expected = np.cos(angles) ** 2 * np.sinc(width * np.sin(angles) / wavelength) ** 2
    np.testing.assert_allclose(intensity / intensity.max(), expected / expected.max(), atol=2e-3)


def test_amplitude_as_CZT_near_the_axis():
    """Near the axis, the far field is the field that CZT gives at z_obs (same units)."""
    u = tilted_slit(0, size=20 * um)
    z_obs = 50_000 * um
    angles = np.linspace(-1 * degrees, 1 * degrees, 21)
    intensity = u.to_far_field(angles, z_obs=z_obs, has_draw=False, verbose=False)
    czt = u.CZT(z=z_obs, xout=z_obs * np.tan(angles)).intensity()
    np.testing.assert_allclose(intensity, czt, rtol=0.02, atol=0.02 * czt.max())


def test_equispaced_sines_as_direct_sum():
    """Angles equispaced in sin(theta) (chirp z-transform) give the same as any angles (direct sum)."""
    u = tilted_slit(10 * degrees, size=60 * um)
    sines = np.linspace(-0.6, 0.7, 1301)
    fast = u.to_far_field(np.arcsin(sines), has_draw=False, verbose=False)
    angles = np.arcsin(sines)
    angles[1] = angles[1] + 1e-9  # not equispaced in sin(theta): direct sum
    direct = u.to_far_field(angles, has_draw=False, verbose=False)
    np.testing.assert_allclose(fast, direct, rtol=1e-6, atol=1e-9 * direct.max())
