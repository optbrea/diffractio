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
