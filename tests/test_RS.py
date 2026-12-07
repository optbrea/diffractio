# !/usr/bin/env python3

"""Tests for Rayleigh-Sommerfeld propagation (RS) in scalar X, XY and XZ.

RS follows F. Shen and A. Wang, "Fast-Fourier-transform based numerical
integration method for the Rayleigh-Sommerfeld diffraction formula,"
Appl. Opt. 45, 1102-1110 (2006). The FFT only speeds up a Riemann sum, so the
reference here is that same sum computed point by point (Eqs. 9 and 31), plus
the exact on-axis field behind a circular aperture (Eq. 36).
"""

import numpy as np
import pytest
from scipy.special import hankel1

from diffractio import um
from diffractio.scalar_fields_X import Scalar_field_X
from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.scalar_fields_XZ import Scalar_field_XZ

wavelength = 0.5 * um
k = 2 * np.pi / wavelength


def direct_X(field, xout, z):
    """Riemann sum of the 1D RS integral (Shen 2006, Eq. 31) at points xout."""
    dx = field.x[1] - field.x[0]
    r = np.sqrt((xout[:, None] - field.x[None, :])**2 + z**2)
    h = 0.5j * k * z / r * hankel1(1, k * r)
    return (field.u[None, :] * h).sum(axis=1) * dx


def direct_XY(field, xout, yout, z):
    """Riemann sum of the 2D RS integral (Shen 2006, Eqs. 7 and 9)."""
    dx = field.x[1] - field.x[0]
    dy = field.y[1] - field.y[0]
    Xo, Yo = np.meshgrid(xout, yout)
    Xi, Yi = np.meshgrid(field.x, field.y)
    dX = Xo.ravel()[:, None] - Xi.ravel()[None, :]
    dY = Yo.ravel()[:, None] - Yi.ravel()[None, :]
    r = np.sqrt(dX**2 + dY**2 + z**2)
    g = np.exp(1j * k * r) / (2 * np.pi * r) * (z / r) * (1 / r - 1j * k)
    u = (g * field.u.ravel()[None, :]).sum(axis=1) * dx * dy
    return u.reshape(Xo.shape)


def max_rel_error(u, ref):
    return np.abs(u - ref).max() / np.abs(ref).max()


@pytest.fixture
def slit():
    """Slit of 10 um sampled with 1024 points in 80 um (Shen 2006, Fig. 8)."""
    x = np.linspace(-40 * um, 40 * um, 1024)
    t = Scalar_field_X(x, wavelength)
    t.u[np.abs(x) < 5 * um] = 1
    return t


@pytest.fixture
def random_xy():
    """Small random complex field, not centred, so that no symmetry hides errors."""
    rng = np.random.default_rng(0)
    x = np.linspace(-3 * um, 4 * um, 16)
    y = np.linspace(-2 * um, 3 * um, 12)
    u = Scalar_field_XY(x, y, wavelength)
    u.u = rng.normal(size=u.u.shape) + 1j * rng.normal(size=u.u.shape)
    return u


class Test_RS_X:

    @pytest.mark.parametrize("z", [5 * um, 50 * um, 250 * um])
    def test_matches_direct_sum(self, slit, z):
        u = slit.RS(z=z, verbose=False)
        assert np.allclose(u.x, slit.x)
        assert max_rel_error(u.u, direct_X(slit, slit.x, z)) < 1e-10

    @pytest.mark.parametrize("d", [-20 * um, 20 * um])
    def test_shifted_output_window(self, slit, d):
        """_RS_ with xout = x[0] + d gives the field at x + d (B29)."""
        z = 50 * um
        u = slit._RS_(z=z, n=1, xout=slit.x[0] + d, verbose=False)
        assert max_rel_error(u.u, direct_X(slit, slit.x + d, z)) < 1e-10

    def test_xout_is_left_position(self, slit):
        z = 50 * um
        u = slit.RS(z=z, xout=10 * um, verbose=False)
        dx = slit.x[1] - slit.x[0]
        assert np.isclose(u.x[0], 10 * um)
        assert np.allclose(np.diff(u.x), dx)
        assert max_rel_error(u.u, direct_X(slit, u.x, z)) < 1e-10

    @pytest.mark.parametrize("amplification", [2, 3])
    def test_amplification(self, slit, amplification):
        """Output grid keeps dx, is centred on the input and is right (B29, B30)."""
        z = 50 * um
        u = slit.RS(z=z, amplification=amplification, verbose=False)
        dx = slit.x[1] - slit.x[0]
        assert len(u.x) == amplification * len(slit.x)
        assert np.allclose(np.diff(u.x), dx)
        assert np.isclose(u.x.mean(), slit.x.mean())
        assert max_rel_error(u.u, direct_X(slit, u.x, z)) < 1e-10

    def test_grid_not_centred(self):
        """With amplification=1 the output grid is the input grid."""
        x = np.linspace(100 * um, 180 * um, 512)
        t = Scalar_field_X(x, wavelength)
        t.u[np.abs(x - 140 * um) < 5 * um] = 1
        u = t.RS(z=50 * um, verbose=False)
        assert np.allclose(u.x, x)
        assert max_rel_error(u.u, direct_X(t, x, 50 * um)) < 1e-10

    def test_quality_symmetric_and_decreasing(self, slit):
        """quality depends on the largest aperture-observation distance (B31)."""
        z = 50 * um
        q0 = slit._RS_(z=z, n=1, verbose=False).quality
        q_left = slit._RS_(z=z, n=1, xout=slit.x[0] - 200 * um, verbose=False).quality
        q_right = slit._RS_(z=z, n=1, xout=slit.x[0] + 200 * um, verbose=False).quality
        dx = slit.x[1] - slit.x[0]
        assert np.isclose(q_left, q_right)
        assert q_left < q0
        # the period of the kernel is never shorter than the wavelength
        assert q_left >= wavelength / (2 * dx) * (1 - 1e-12)


class Test_RS_XY:

    @pytest.mark.parametrize("z", [2 * um, 8 * um, 20 * um])
    def test_circular_aperture_on_axis(self, z):
        """Exact on-axis field behind a circular aperture (Shen 2006, Eq. 36)."""
        radius = 10 * wavelength
        x = np.linspace(-6 * um, 6 * um, 241)  # dx = 0.1 wavelength, as in the paper
        t = Scalar_field_XY(x, x, wavelength)
        X, Y = np.meshgrid(x, x)
        t.u = (X**2 + Y**2 < radius**2).astype(complex)

        u = t.RS(z=z, verbose=False)
        i0 = len(x) // 2
        r = np.sqrt(z**2 + radius**2)
        exact = z * (np.exp(1j * k * z) / z - np.exp(1j * k * r) / r)
        assert abs(u.u[i0, i0] - exact) / abs(exact) < 2e-2

    @pytest.mark.parametrize("z", [1 * um, 10 * um])
    def test_matches_direct_sum(self, random_xy, z):
        u = random_xy.RS(z=z, verbose=False)
        ref = direct_XY(random_xy, random_xy.x, random_xy.y, z)
        assert max_rel_error(u.u, ref) < 1e-10

    def test_shifted_output_window(self, random_xy):
        z = 5 * um
        d = (2.5 * um, -1.5 * um)
        u = random_xy._RS_(z=z, n=1, xout=random_xy.x[0] + d[0],
                           yout=random_xy.y[0] + d[1], out_matrix=True)
        ref = direct_XY(random_xy, random_xy.x + d[0], random_xy.y + d[1], z)
        assert max_rel_error(u, ref) < 1e-10

    def test_xout_yout_left_position(self, random_xy):
        z = 5 * um
        u = random_xy.RS(z=z, xout=1 * um, yout=-4 * um)
        assert np.isclose(u.x[0], 1 * um) and np.isclose(u.y[0], -4 * um)
        ref = direct_XY(random_xy, u.x, u.y, z)
        assert max_rel_error(u.u, ref) < 1e-10

    def test_amplification(self, random_xy):
        z = 5 * um
        u = random_xy.RS(z=z, amplification=(2, 3))
        dx = random_xy.x[1] - random_xy.x[0]
        dy = random_xy.y[1] - random_xy.y[0]
        assert u.u.shape == (3 * len(random_xy.y), 2 * len(random_xy.x))
        assert np.allclose(np.diff(u.x), dx) and np.allclose(np.diff(u.y), dy)
        assert np.isclose(u.x.mean(), random_xy.x.mean())
        assert np.isclose(u.y.mean(), random_xy.y.mean())
        ref = direct_XY(random_xy, u.x, u.y, z)
        assert max_rel_error(u.u, ref) < 1e-10

    def test_new_field_false(self, random_xy):
        z = 5 * um
        ref = random_xy.RS(z=z, amplification=(2, 1))
        random_xy.RS(z=z, amplification=(2, 1), new_field=False)
        assert np.allclose(random_xy.x, ref.x)
        assert np.allclose(random_xy.u, ref.u)
        assert random_xy.X.shape == random_xy.u.shape

    def test_quality_symmetric(self, random_xy):
        z = 5 * um
        x0, y0 = random_xy.x[0], random_xy.y[0]
        q1 = random_xy._RS_(z=z, n=1, xout=x0 - 50 * um, yout=y0, out_matrix=False).quality
        q2 = random_xy._RS_(z=z, n=1, xout=x0 + 50 * um, yout=y0, out_matrix=False).quality
        assert np.isclose(q1, q2)


class Test_RS_XZ:

    def make(self, nx, z):
        x = np.linspace(-40 * um, 40 * um, nx)
        t = Scalar_field_X(x, wavelength)
        t.u[np.abs(x) < 5 * um] = 1
        u = Scalar_field_XZ(x, z, wavelength)
        u.incident_field(t)
        return t, u

    @pytest.mark.parametrize("nx", [7, 8, 9, 1023, 1024])
    def test_any_number_of_pixels(self, nx):
        """XZ.RS used Simpson weights that failed for nx = 3 (mod 4) (B28)."""
        _, u = self.make(nx, np.array([50 * um]))
        u.RS(verbose=False, num_processors=1)

    @pytest.mark.parametrize("num_processors", [1, 2])
    def test_same_as_X(self, num_processors):
        """Every z plane of XZ.RS is the X.RS field at that z (B28)."""
        z = np.array([-20 * um, 30 * um, 50 * um])
        t, u = self.make(1024, z)
        u.RS(verbose=False, num_processors=num_processors)
        for i, zi in enumerate(z):
            ref = t.RS(z=zi, verbose=False).u
            assert max_rel_error(u.u[i], ref) < 1e-12
