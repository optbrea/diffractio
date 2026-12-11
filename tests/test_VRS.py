"""Vector Rayleigh-Sommerfeld propagation (Vector_field_XY.VRS).

Ye et al. 2013: Ex and Ey are the scalar RS of Ex0 and Ey0 (kernel dG/dz), and Ez is the convolution
of Ex0 and Ey0 with dG/dx and dG/dy (kernels kind='x' and 'y'), which depend on the direction from
each input point to each output point (B99). The propagated field is transverse: div E = 0.
"""

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def spectral_derivative(f, dx, axis):
    """Derivative with FFT (exact for band limited fields, unlike finite differences)."""
    k = 2 * np.pi * np.fft.fftfreq(f.shape[axis], dx)
    shape = [1, 1]
    shape[axis] = -1
    return np.fft.ifft(1j * k.reshape(shape) * np.fft.fft(f, axis=axis), axis=axis)


def focused_beam():
    """x polarized plane wave through a strong lens: large Ez near the focus."""
    x = np.linspace(-40 * um, 40 * um, 512)
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.plane_wave()
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength)
    t.lens(r0=(0, 0), focal=60 * um, radius=35 * um)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u=u * t, v=(1, 0))
    return E


def test_VRS_divergence_free():
    """div E = dEx/dx + dEy/dy + dEz/dz = 0 near the focus (B99: 1.8e-2 with the old Ez)."""
    E0 = focused_beam()
    z0, dz = 55 * um, 0.002 * um
    dx = E0.x[1] - E0.x[0]
    E = E0.VRS(z=z0)
    E_plus = E0.VRS(z=z0 + dz)
    E_minus = E0.VRS(z=z0 - dz)

    dEx_dx = spectral_derivative(E.Ex, dx, axis=1)
    div = dEx_dx + spectral_derivative(E.Ey, dx, axis=0) + (E_plus.Ez - E_minus.Ez) / (2 * dz)
    centre = slice(160, 352)  # far from the edges of the window
    assert np.abs(div[centre, centre]).max() / np.abs(dEx_dx[centre, centre]).max() < 1e-3
    assert np.abs(E.Ez).max() > 0.2 * np.abs(E.Ex).max()  # the test has a large Ez


def test_VRS_tilted_beam():
    """A wide beam tilted an angle theta in the plane xz, polarized in x: E is perpendicular to the
    direction (sin theta, 0, cos theta), so Ez / Ex = -tan(theta) (B99: 1.8 % error with the old Ez)."""
    x = np.linspace(-150 * um, 150 * um, 512)
    theta = 10 * degrees
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=(60 * um, 60 * um), z0=0, theta=theta, phi=0 * degrees)
    E0 = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E0.constant_polarization(u=u, v=(1, 0))

    E = E0.VRS(z=100 * um)
    i = np.argmin(np.abs(x))
    ratio = E.Ez[i, i] / E.Ex[i, i]
    assert abs(ratio.real + np.tan(theta)) < 5e-3 * np.tan(theta)
    assert abs(ratio.imag) < 1e-2 * np.tan(theta)


def test_VRS_y_polarization():
    """The same beam polarized in y and rotated 90 degrees (tilted in the plane yz): Ez / Ey = -tan(theta)."""
    x = np.linspace(-150 * um, 150 * um, 512)
    theta = 10 * degrees
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=(60 * um, 60 * um), z0=0, theta=theta, phi=90 * degrees)
    E0 = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E0.constant_polarization(u=u, v=(0, 1))

    E = E0.VRS(z=100 * um)
    i = np.argmin(np.abs(x))
    ratio = E.Ez[i, i] / E.Ey[i, i]
    assert abs(ratio.real + np.tan(theta)) < 5e-3 * np.tan(theta)


@pytest.mark.parametrize("amplification", [(1, 1), (2, 1)])
def test_VRS_new_field_keeps_input(amplification):
    """With new_field=True the input field is not changed (B36: it took the axes of the output)."""
    E0 = focused_beam()
    x, y, Ex = E0.x.copy(), E0.y.copy(), E0.Ex.copy()
    E = E0.VRS(z=50 * um, amplification=amplification, new_field=True)
    np.testing.assert_array_equal(E0.x, x)
    np.testing.assert_array_equal(E0.y, y)
    np.testing.assert_array_equal(E0.Ex, Ex)
    assert E.Ex.shape == (amplification[1] * len(y), amplification[0] * len(x))
    assert len(E.x) == amplification[0] * len(x)


def test_VRS_in_place():
    """new_field=False: the field itself is propagated (same result as new_field=True)."""
    E0 = focused_beam()
    E = E0.VRS(z=50 * um, amplification=(2, 1), new_field=True)
    E0.VRS(z=50 * um, amplification=(2, 1), new_field=False)
    for name in ("x", "y", "Ex", "Ey", "Ez"):
        np.testing.assert_array_equal(getattr(E0, name), getattr(E, name))
    assert E0.X.shape == E0.Ex.shape
