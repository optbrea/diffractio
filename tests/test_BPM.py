# !/usr/bin/env python3

"""Tests for the beam propagation method (BPM) in scalar XZ and XYZ.

BPM is paraxial and takes n_background (here, vacuum) as reference for the diffraction step (see
test_BPM_reference_index.py for other media):
    u(z + dz) = ifft(fft(u(z)) exp(-i dz kx^2 / (2 k0))) exp(i n(z) k0 dz)
so a tilted plane wave in vacuum, periodic in the window, has the exact solution
    exp(i kx x) exp(i (k0 - kx^2 / (2 k0)) z).
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength


def max_rel_error(u, ref):
    return np.abs(u - ref).max() / np.abs(ref).max()


def periodic_kx(x, order=3):
    """kx of a plane wave periodic in the window of x (exact for FFT propagation)."""
    return 2 * np.pi * order / (x.size * (x[1] - x[0]))


@pytest.mark.parametrize("num_x", [256, 255])
def test_BPM_XZ_plane_wave(num_x):
    """Even and odd numbers of points (B09); u[0] is the incident field (B46)."""
    x = np.linspace(-40 * um, 40 * um, num_x)
    z = np.linspace(0, 50 * um, 51)
    kx = periodic_kx(x)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.u = np.exp(1j * kx * x)

    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.BPM(absorbing_edges=False)

    X, Z = np.meshgrid(x, z)
    exact = np.exp(1j * (kx * X + (k0 - kx**2 / (2 * k0)) * Z))
    assert np.array_equal(u.u[0], u0.u)
    assert max_rel_error(u.u, exact) < 1e-10


@pytest.mark.parametrize("num_x", [32, 31])
def test_BPM_XYZ_plane_wave(num_x):
    """Even and odd numbers of points (B09), sign exp(+ikz) (B47), u[0] = u0 (B46)."""
    x = np.linspace(-20 * um, 20 * um, num_x)
    y = np.linspace(-15 * um, 15 * um, num_x - 4)
    z = np.linspace(0, 20 * um, 21)
    kx, ky = periodic_kx(x, 2), periodic_kx(y, -1)
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.u = np.exp(1j * (kx * u0.X + ky * u0.Y))

    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.BPM(absorbing_edges=False)

    X, Y, Z = u.X, u.Y, u.Z
    k_perp2 = kx**2 + ky**2
    exact = np.exp(1j * (kx * X + ky * Y + (k0 - k_perp2 / (2 * k0)) * Z))
    assert np.array_equal(u.u[0], u0.u)
    assert max_rel_error(u.u, exact) < 1e-10


def test_BPM_XZ_layers():
    """Refractive index that changes only with z: the phase of plane n[j-1] is added at step j."""
    x = np.linspace(-40 * um, 40 * um, 128)
    z = np.linspace(0, 30 * um, 31)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.n[10:20, :] = 1.5 + 0.01j
    n = u.n[:, 0].copy()
    u.BPM(absorbing_edges=False)

    dz = z[1] - z[0]
    phase = np.concatenate(([0], np.cumsum(n[:-1]) * k0 * dz))
    assert max_rel_error(u.u, np.exp(1j * phase)[:, None] * u0.u) < 1e-10


def converging_beam(x, y=None, f=60 * um):
    """Gaussian beam converging to z = f (exp(+ikz) convention)."""
    if y is None:
        u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
        r2 = x**2
    else:
        u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
        r2 = u0.X**2 + u0.Y**2
    u0.u = np.exp(-r2 / (25 * um) ** 2) * np.exp(-1j * k0 * r2 / (2 * f))
    return u0


def test_BPM_focus():
    """A converging beam focuses at the paraxial focus with BPM, in XZ and XYZ (B47).

    WPM, not paraxial, focuses slightly before (about 57 um for f = 60 um).
    """
    f = 60 * um
    w0 = 25 * um
    z_rayleigh = np.pi * w0**2 / wavelength
    focus_paraxial = f / (1 + (f / z_rayleigh) ** 2)

    x = np.linspace(-40 * um, 40 * um, 128)
    z = np.linspace(0, 120 * um, 121)

    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(converging_beam(x, f=f))
    u.BPM(absorbing_edges=False)
    assert abs(z[np.abs(u.u[:, 64]).argmax()] - focus_paraxial) <= 1 * um

    u = Diffractio("scalar", "mask", x=x, y=x, z=z, wavelength=wavelength)
    u.incident_field(converging_beam(x, x, f=f))
    u.BPM(absorbing_edges=False)
    assert abs(z[np.abs(u.u[:, 64, 64]).argmax()] - focus_paraxial) <= 1 * um


def test_BPM_XZ_edges_absorb():
    """With absorbing_edges the filter acts at every step, so the field at the edges decays with z."""
    x = np.linspace(-40 * um, 40 * um, 256)
    z = np.linspace(0, 50 * um, 51)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.BPM(absorbing_edges=True, pow_edge=20)

    edge = np.abs(u.u[:, 0])
    assert edge[-1] < 0.5 * edge[1]


def test_BPM_XZ_division():
    """BPM in several parts (division) gives the same field (B48)."""
    x = np.linspace(-40 * um, 40 * um, 256)
    z = np.linspace(0, 100 * um, 101)
    fields = []
    for division in (False, 7):
        u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
        u.incident_field(converging_beam(x))
        u.n[30:60, np.abs(x) < 15 * um] = 1.5
        u.BPM(absorbing_edges=True, division=division)
        fields.append(u.u)
    assert max_rel_error(fields[1], fields[0]) < 1e-12


def test_BPM_XZ_inverse():
    """BPM_inverse goes back from the last plane and gives the forward field (B48).

    Exact for a refractive index that changes only with z. The beam is off-centre to detect
    flips in x.
    """
    x = np.linspace(-40 * um, 40 * um, 256)
    z = np.linspace(0, 60 * um, 61)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=-10 * um, w0=6 * um, z0=0, theta=2 * np.pi / 180)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.n[20:40, :] = 1.5
    u.BPM(absorbing_edges=False)

    u_inverse = u.BPM_inverse()
    assert max_rel_error(u_inverse.u, u.u) < 1e-10
    assert np.array_equal(u_inverse.n, u.n)


def test_BPM_XZ_back_propagation():
    """A field placed at z0 is propagated back: at z = 0 it gives the field that produces it (B48)."""
    x = np.linspace(-40 * um, 40 * um, 256)
    z = np.linspace(0, 60 * um, 61)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=-10 * um, w0=6 * um, z0=0, theta=2 * np.pi / 180)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.incident_field(u0)
    u.BPM(absorbing_edges=False)

    v = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    v.incident_field(u.final_field(), z0=z[-1])
    v_back = v.BPM_back_propagation()
    assert max_rel_error(v_back.u, u.u) < 1e-10
