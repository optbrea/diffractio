"""FP_WPM and BWPM with cached coefficients for each pair of indexes give the same fields as before.

The reference is the step before the cache (one call of the spectra for each pair of indexes and plane, with
fftshift), copied here and put in the modules with monkeypatch.
"""

import numpy as np
import pytest

from diffractio import vector_fields_XYZ, vector_fields_XZ
from diffractio.backend import get_backend
from tests.test_backend import vector_lens_XYZ, vector_lens_XZ


def schmidt_kernel_reference(Ex, Ey, n1, n2, spectra, fft, ifft, bk, reflection=False):
    xp = bk.xp
    Exk = xp.fft.fftshift(fft(Ex))
    Eyk = xp.fft.fftshift(fft(Ey))
    outputs = None
    for n_r in bk.to_numpy(xp.unique(n1)):
        for n_s in bk.to_numpy(xp.unique(n2)):
            if reflection and n_r == n_s:
                continue
            mask = (n1 == n_r) & (n2 == n_s)
            if not mask.any():
                continue
            fields = [ifft(xp.fft.ifftshift(a)) for a in spectra(Exk, Eyk, n_r, n_s)]
            if outputs is None:
                outputs = [xp.zeros(Ex.shape, dtype=complex) for _ in fields]
            outputs = [xp.where(mask, field, output) for field, output in zip(fields, outputs)]
    if outputs is None:
        outputs = [xp.zeros(Ex.shape, dtype=complex) for _ in range(2)]
    return outputs


def FP_XZ_reference(Ex, Ey, n1, n2, k0, kx, wavelength, dz, damping=1.0, bk=None, **kwargs):
    bk = bk or get_backend("cpu")

    def spectra(Exk, Eyk, n_r, n_s):
        return vector_fields_XZ._FP_PWD_spectra(Exk, Eyk, n_r, n_s, k0, kx, wavelength, dz, damping, bk.xp)

    Ex, Ey, Ez, Hx, Hy, Hz = schmidt_kernel_reference(Ex, Ey, n1, n2, spectra, bk.fft, bk.ifft, bk)
    return (Ex, Ey, Ez), (Hx, Hy, Hz)


def BWPM_XZ_reference(Ex, Ey, n1, n2, k0, kx, wavelength, dz, propagate=False, bk=None, only_E=False, **kwargs):
    bk = bk or get_backend("cpu")

    def spectra(Exk, Eyk, n_r, n_s):
        return vector_fields_XZ._BWPM_spectra(Exk, Eyk, n_r, n_s, k0, kx, wavelength, dz, propagate, bk.xp, only_E)

    outputs = schmidt_kernel_reference(Ex, Ey, n1, n2, spectra, bk.fft, bk.ifft, bk, reflection=True)
    if only_E:
        return outputs[0], outputs[1]
    if len(outputs) == 2:
        outputs = outputs + [bk.xp.zeros(Ex.shape, dtype=complex) for _ in range(4)]
    return tuple(outputs[:3]), tuple(outputs[3:])


def FP_XYZ_reference(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, damping=1.0, bk=None, **kwargs):
    bk = bk or get_backend("cpu")
    KX, KY = bk.xp.meshgrid(kx, ky)

    def spectra(Exk, Eyk, n_r, n_s):
        return vector_fields_XYZ._FP_PWD_spectra(Exk, Eyk, n_r, n_s, k0, KX, KY, wavelength, dz, damping, bk.xp)

    Ex, Ey, Ez, Hx, Hy, Hz = schmidt_kernel_reference(Ex, Ey, n1, n2, spectra, bk.fft2, bk.ifft2, bk)
    return (Ex, Ey, Ez), (Hx, Hy, Hz)


def BWPM_XYZ_reference(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, propagate=False, bk=None, **kwargs):
    bk = bk or get_backend("cpu")
    KX, KY = bk.xp.meshgrid(kx, ky)

    def spectra(Exk, Eyk, n_r, n_s):
        return vector_fields_XYZ._BWPM_spectra(Exk, Eyk, n_r, n_s, k0, KX, KY, wavelength, dz, propagate, bk.xp)

    return tuple(schmidt_kernel_reference(Ex, Ey, n1, n2, spectra, bk.fft2, bk.ifft2, bk, reflection=True))


COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def assert_same(new, reference):
    for component in COMPONENTS:
        a, b = getattr(new, component), getattr(reference, component)
        scale = np.max(np.abs(b)) or 1
        assert np.max(np.abs(a - b)) / scale < 1e-10, component


def vector_XZ_three_indexes():
    E = vector_lens_XZ()
    E.n[120:140, 100:300] = 2.0  # a third index, with planes of three indexes and pairs (1.5, 2), (2, 1)...
    E.n[160, 200] = 1.2  # a single pixel
    return E


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
@pytest.mark.parametrize("kappa", [0.0, 0.3])
def test_XZ(monkeypatch, method, kappa):
    E_new = vector_XZ_three_indexes()
    getattr(E_new, method)(kappa=kappa, verbose=False)

    E_ref = vector_XZ_three_indexes()
    monkeypatch.setattr(vector_fields_XZ, "FP_WPM_schmidt_kernel", FP_XZ_reference)
    monkeypatch.setattr(vector_fields_XZ, "BWPM_schmidt_kernel", BWPM_XZ_reference)
    getattr(E_ref, method)(kappa=kappa, verbose=False)
    assert_same(E_new, E_ref)


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
def test_XYZ(monkeypatch, method):
    E_new = vector_lens_XYZ()
    getattr(E_new, method)(kappa=0.3, verbose=False)

    E_ref = vector_lens_XYZ()
    monkeypatch.setattr(vector_fields_XYZ, "FP_WPM_schmidt_kernel", FP_XYZ_reference)
    monkeypatch.setattr(vector_fields_XYZ, "BWPM_schmidt_kernel", BWPM_XYZ_reference)
    getattr(E_ref, method)(kappa=0.3, verbose=False)
    assert_same(E_new, E_ref)


def test_schmidt_kernel_cache_and_nan():
    """The cache gives the same outputs the second time, and a pixel with n = nan gets 0 (as with xp.unique)."""
    bk = get_backend("cpu")
    rng = np.random.default_rng(3)
    x = 128
    kx = bk.asarray(np.fft.fftshift(np.fft.fftfreq(x, d=0.1)) * 2 * np.pi)
    k0 = 2 * np.pi / 0.6328
    Ex, Ey = rng.random(x) + 0j, rng.random(x) + 1j
    n1 = np.where(rng.random(x) > 0.5, 1.0, 1.5 + 0.01j)
    n2 = np.where(rng.random(x) > 0.3, 1.0, 2.0 + 0j)
    n2[7] = np.nan

    def spectra(Exk, Eyk, n_r, n_s):
        return vector_fields_XZ._FP_PWD_spectra(Exk, Eyk, n_r, n_s, k0, kx, 0.6328, 0.1, 1.0, bk.xp)

    reference = schmidt_kernel_reference(Ex, Ey, n1, n2, spectra, bk.fft, bk.ifft, bk)
    cache = {}
    for _ in range(2):
        outputs = vector_fields_XZ.schmidt_kernel(Ex, Ey, n1, n2, spectra, bk.fft, bk.ifft, bk, cache=cache)
        for a, b in zip(outputs, reference):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12 * np.max(np.abs(b)))
    assert len(cache) == 4  # the pairs present: (1, 1), (1, 2), (1.5, 1), (1.5, 2)
