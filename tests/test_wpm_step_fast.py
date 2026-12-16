"""WPM_step with fast homogeneous planes and a cache of propagators gives the same field as before."""

import numpy as np
import pytest

from diffractio import um
from diffractio.backend import get_backend
from diffractio.scalar_fields_X import WPM_step
from diffractio.utils_math import get_k, num_refractive_indexes


def WPM_step_reference(field, n, k_perp2, k0, dz, damping):
    """WPM_step before the fast paths (one inverse FFT per index, xp.unique at every plane)."""
    fft, ifft = (np.fft.fft2, np.fft.ifft2) if field.ndim == 2 else (np.fft.fft, np.fft.ifft)
    Ek = fft(field) * damping
    result = np.zeros_like(Ek)
    for n_m in np.unique(n):
        H = np.exp(1j * dz * np.sqrt((n_m * k0) ** 2 - k_perp2 + 0j))
        result = np.where(n == n_m, ifft(H * Ek), result)
    return result


rng = np.random.default_rng(1)
k0 = 2 * np.pi / (0.6328 * um)
dz = 0.2 * um


def planes(shape):
    homogeneous = np.full(shape, 1.5 + 0.001j)
    two = np.where(rng.random(shape) > 0.5, 1.0, 1.5 + 0j)
    many = np.round(1 + rng.random(shape), 1).astype(complex)
    return {"homogeneous": homogeneous, "two": two, "many": many}


@pytest.mark.parametrize("shape", [(256,), (32, 48)])
@pytest.mark.parametrize("kind", ["homogeneous", "two", "many"])
def test_same_field(shape, kind):
    bk = get_backend("cpu")
    axes = [get_k(np.linspace(-20 * um, 20 * um, s), flavour="-") for s in shape]
    k_perp2 = axes[0] ** 2 if len(shape) == 1 else axes[1][None, :] ** 2 + axes[0][:, None] ** 2
    field = rng.random(shape) + 1j * rng.random(shape)
    n = planes(shape)[kind]

    expected = WPM_step_reference(field, n, k_perp2, k0, dz, 1.0)
    cache = {}
    for _ in range(2):  # the second time, with the propagators of the cache
        result = WPM_step(field, n, k_perp2, k0, dz, 1.0, bk, cache=cache)
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    assert len(cache) == len(np.unique(n))


def test_without_cache_as_before():
    bk = get_backend("cpu")
    k_perp2 = get_k(np.linspace(-20 * um, 20 * um, 128), flavour="-") ** 2
    field = rng.random(128) + 0j
    n = planes((128,))["two"]
    np.testing.assert_allclose(
        WPM_step(field, n, k_perp2, k0, dz, 1.0, bk), WPM_step_reference(field, n, k_perp2, k0, dz, 1.0), atol=1e-12
    )


def test_cache_limited_in_memory():
    bk = get_backend("cpu")
    k_perp2 = get_k(np.linspace(-20 * um, 20 * um, 128), flavour="-") ** 2
    field = rng.random(128) + 0j
    cache = {}
    cache_bytes = 3 * 128 * 16  # three propagators
    for value in np.linspace(1, 2, 10):
        n = np.full(128, value + 0j)
        result = WPM_step(field, n, k_perp2, k0, dz, 1.0, bk, cache=cache, cache_bytes=cache_bytes)
        np.testing.assert_allclose(result, WPM_step_reference(field, n, k_perp2, k0, dz, 1.0), atol=1e-12)
        assert len(cache) <= 3


def test_num_refractive_indexes():
    n = np.ones((5, 40), dtype=complex)
    n[1, :20] = 1.5
    n[3] = np.round(1 + rng.random(40), 1)
    n[4, 7] = 1 + 0.1j
    expected = [len(np.unique(plane)) for plane in n]
    assert list(num_refractive_indexes(n, axis=0)) == expected
    assert list(num_refractive_indexes(np.moveaxis(n, 0, -1), axis=-1)) == expected


def test_wpm_xz_lens_unchanged():
    """A whole WPM of a lens (homogeneous planes and planes with two indexes), against the reference step."""
    from diffractio.scalar_masks_XZ import Scalar_mask_XZ
    from diffractio.scalar_sources_X import Scalar_source_X

    x = np.linspace(-60 * um, 60 * um, 512)
    z = np.linspace(0, 80 * um, 200)
    wavelength = 0.6328 * um
    u0 = Scalar_source_X(x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=30 * um, z0=0, A=1, theta=0)
    t = Scalar_mask_XZ(x=x, z=z, wavelength=wavelength, n_background=1.0)
    t.incident_field(u0)
    t.lens(r0=(0, 10 * um), aperture_radius=50 * um, radii=(80 * um, -80 * um), thickness=20 * um, refractive_index=1.5)
    t.WPM(verbose=False, absorbing_edges=False)

    k_perp2 = get_k(x, flavour="-") ** 2
    dz = z[1] - z[0]
    field = u0.u.copy()
    for j in range(1, len(z)):
        field = WPM_step_reference(field, t.n[j - 1], k_perp2, 2 * np.pi / wavelength, dz, 1.0)
    np.testing.assert_allclose(t.u[-1], field, atol=1e-10)


@pytest.mark.parametrize("all_nan", [False, True])
def test_nan_index_does_not_hang(all_nan):
    """A pixel with n = nan is never equal to its index: it gets 0, as with xp.unique before (no endless loop)."""
    bk = get_backend("cpu")
    k_perp2 = get_k(np.linspace(-20 * um, 20 * um, 64), flavour="-") ** 2
    field = rng.random(64) + 0j
    n = np.full(64, np.nan + 0j) if all_nan else planes((64,))["two"]
    n[5] = np.nan
    result = WPM_step(field, n, k_perp2, k0, dz, 1.0, bk, cache={})
    np.testing.assert_allclose(result, WPM_step_reference(field, n, k_perp2, k0, dz, 1.0), atol=1e-12)
