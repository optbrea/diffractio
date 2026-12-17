# !/usr/bin/env python3

"""add_thin_mask of Scalar_mask_XZ and Scalar_mask_XYZ (B132): a mask t (X or XY) is placed as num_layers planes of
refractive index n = n_background + lambda phase / (2 pi h) + i kappa, with exp(-2 pi kappa h / lambda) = |t|.
"""

import warnings

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6 * um
x = np.linspace(-10 * um, 10 * um, 32)
y = np.linspace(-5 * um, 5 * um, 16)
z = np.linspace(0 * um, 20 * um, 41)
dz = z[1] - z[0]
h = 2 * um
num_layers = int(h / dz) + 1
hj = dz * num_layers


def mask_XZ():
    return Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)


def mask_XYZ():
    return Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)


def transmittance(shape, amplitude):
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    if len(shape) == 2:
        t = Diffractio("scalar", "mask", x=x, y=y, wavelength=wavelength)
    t.u = amplitude * np.ones(shape, dtype=complex)
    return t


def layers(u, z0):
    """Refractive index of the layers of the mask, as (layer, ...) arrays."""
    iz = 0 if z0 is None else int(np.argmin(np.abs(z - z0)))
    if u.n.ndim == 2:  # XZ: (len(z), len(x))
        return u.n[iz : iz + num_layers, :], np.delete(u.n, np.s_[iz : iz + num_layers], axis=0)
    return np.moveaxis(u.n[:, :, iz : iz + num_layers], 2, 0), np.delete(u.n, np.s_[iz : iz + num_layers], axis=2)


@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
@pytest.mark.parametrize("z0", [None, 8 * um])
@pytest.mark.parametrize("amplitude", [0.5, 1.0])
def test_absorption_of_a_uniform_amplitude(frame, z0, amplitude):
    """A uniform amplitude 0.5 absorbs: before, amplitude.all() == 1 was True when no amplitude was 0, so kappa = 0
    (no absorption). In XYZ, z0=None placed the layers along y and failed."""
    u = mask_XZ() if frame == "XZ" else mask_XYZ()
    shape = (len(x),) if frame == "XZ" else (len(y), len(x))
    u.add_thin_mask(transmittance(shape, amplitude), z0=z0, h=h)

    inside, outside = layers(u, z0)
    kappa = -wavelength * np.log(amplitude) / (2 * np.pi * hj)
    np.testing.assert_allclose(inside.imag, kappa, atol=1e-12)
    np.testing.assert_allclose(inside.real, 1.0, atol=1e-12)
    np.testing.assert_allclose(np.exp(-2 * np.pi * inside.imag * hj / wavelength), amplitude, rtol=1e-12)
    assert np.all(outside == 1)


@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_zero_amplitude_without_warning(frame):
    """Where the amplitude is 0, kappa is large and log(0) does not warn."""
    u = mask_XZ() if frame == "XZ" else mask_XYZ()
    shape = (len(x),) if frame == "XZ" else (len(y), len(x))
    t = transmittance(shape, 1.0)
    t.u[..., : len(x) // 2] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        u.add_thin_mask(t, z0=8 * um, h=h)
    inside, _ = layers(u, 8 * um)
    assert np.all(inside.imag[..., : len(x) // 2] > 10)
    assert np.all(inside.imag[..., len(x) // 2 :] == 0)


def test_lens_without_gain():
    """B137: |t| of a lens is 1 + 2e-16 at some pixels (rounding), which gave kappa ~ -1e-17, a gain. The waves
    that are evanescent in the layer (diffracted by a grating before the lens, n < 1 in part of the layer) took
    then the growing branch of sqrt and WPM grew x100. A passive mask has kappa >= 0."""
    x0 = np.linspace(-400 * um, 400 * um, 4096)
    z0 = np.linspace(-5 * um, 1000 * um, 400)
    wavelength = 0.85 * um
    t_lens = Diffractio("scalar", "mask", x=x0, wavelength=wavelength)
    t_lens.lens(x0=0 * um, focal=600 * um)
    assert np.abs(t_lens.u).max() > 1  # the rounding of the test case
    t_grating = Diffractio("scalar", "mask", x=x0, wavelength=wavelength)
    t_grating.ronchi_grating(x0=0 * um, period=20 * um)

    u = Diffractio("scalar", "mask", x=x0, z=z0, wavelength=wavelength)
    u.add_thin_mask(t_grating, z0=100 * um)
    u.add_thin_mask(t_lens, z0=200 * um)
    assert u.n.imag.min() >= 0

    u0 = Diffractio("scalar", "source", x=x0, wavelength=wavelength)
    u0.plane_wave()
    u.incident_field(u0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u.WPM(absorbing_edges=600 * um, verbose=False)
    power = (np.abs(u.u) ** 2).sum(axis=1)
    assert power.max() <= power[0] * (1 + 1e-6)


def lens(shape, focal=50 * um):
    """Transmittance of a lens (X or XY), with its phase wrapped in (-pi, pi]."""
    t = transmittance(shape, 1.0)
    X = x if len(shape) == 1 else np.meshgrid(x, y)[0]
    t.u = np.exp(-1j * np.pi * X**2 / (wavelength * focal))
    return t


@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_phase_index_not_below_background(frame):
    """B156: the phase of the mask (np.angle, in (-pi, pi]) gave n < n_background in XZ (0.86 for a lens in
    3 um); XYZ already subtracted its minimum. Now both: n_background <= Re(n) <= n_background + lambda / h, and
    the transmittance of the layer is that of the mask but for a constant phase."""
    u = mask_XZ() if frame == "XZ" else mask_XYZ()
    shape = (len(x),) if frame == "XZ" else (len(y), len(x))
    t = lens(shape)
    u.add_thin_mask(t, z0=8 * um, h=h)

    inside, _ = layers(u, 8 * um)
    assert inside.real.min() >= 1 - 1e-12
    assert inside.real.max() <= 1 + wavelength / hj + 1e-12
    t_layer = np.exp(2j * np.pi * (inside[0].real - 1) * hj / wavelength)
    ratio = t_layer / t.u
    np.testing.assert_allclose(ratio, ratio.flat[0], atol=1e-10)
    np.testing.assert_allclose(np.abs(ratio), 1, atol=1e-10)


@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_unphysical_index_warns(frame):
    """B156: with h = 0 the mask is one plane of thickness dz, and its phase needs Re(n) - n_background up to
    lambda / dz (12 for the lens of the notebook masks_xz_procedures): a warning says so. With h of some
    wavelengths there is no warning, and neither for an amplitude mask (no phase)."""
    shape = (len(x),) if frame == "XZ" else (len(y), len(x))
    new = mask_XZ if frame == "XZ" else mask_XYZ

    with pytest.warns(UserWarning, match="thin mask"):
        new().add_thin_mask(lens(shape), z0=8 * um, h=0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new().add_thin_mask(lens(shape), z0=8 * um, h=h)
        new().add_thin_mask(transmittance(shape, 0.5), z0=8 * um, h=0)
