"""FP_WPM: a plane wave that is evanescent in the first medium is not transmitted as a propagating wave. B103

At each step, FP_WPM decomposes the field in plane waves in the medium n_r of each pixel and transmits them
to the medium n_s of the next plane with the Fresnel coefficients. A plane wave with k_perp > Re(n_r) k0 is
evanescent in n_r: it does not reach the interface, and it carries no flux. Before, it was transmitted as a
propagating wave in n_s, which carries flux, with |t_TM a| close to 2 near the cut-off (a = k_r kz_s / (k_s
kz_r)), so the power of a TM beam grew at each step through a lens of n = 1.5 (x9 in 300 um). TE light
was not affected in practice: |t_TE| is close to 0 there. Now those plane waves are removed.
"""

import warnings

import numpy as np

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.vector_fields_XYZ import _FP_PWD_spectra as spectra_XYZ
from diffractio.vector_fields_XZ import _FP_PWD_spectra as spectra_XZ

wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength


def test_kernel_XZ_evanescent_to_propagating_removed():
    kx = np.array([0.0, 1.2, 1.45, 1.6]) * k0  # propagating in 1.5; evanescent in 1.0 except kx = 0
    n1 = np.full(kx.shape, 1.0 + 0j)
    n2 = np.full(kx.shape, 1.5 + 0j)
    ones = np.ones(kx.shape, dtype=complex)
    out = spectra_XZ(ones, ones, n1, n2, k0, kx, wavelength, 0.1 * um, 1.0)
    for a in out:
        assert np.all(a[1:3] == 0)  # evanescent in 1.0, propagating in 1.5
    assert np.abs(out[0][0]) > 0.5  # normal incidence is transmitted
    assert np.all(np.isfinite(np.concatenate(out)))


def test_kernel_XZ_propagating_to_evanescent_and_same_medium_unchanged():
    """Other plane waves are kept: from 1.5 to 1.0 (total reflection) and inside the same medium."""
    kx = np.array([1.2, 1.45]) * k0
    ones = np.ones(kx.shape, dtype=complex)
    out = spectra_XZ(ones, ones, np.full(2, 1.5 + 0j), np.full(2, 1.0 + 0j), k0, kx, wavelength, 0.1 * um, 1.0)
    assert np.all(np.abs(out[0]) > 0)
    out = spectra_XZ(ones, ones, np.full(2, 1.0 + 0j), np.full(2, 1.0 + 0j), k0, kx, wavelength, 0.1 * um, 1.0)
    assert np.all(np.abs(out[0]) > 0)  # evanescent to evanescent in the same medium: decays, not removed


def test_kernel_XYZ_evanescent_to_propagating_removed():
    KX = np.array([[0.0, 0.9, 1.0]]) * k0
    KY = np.array([[0.0, 0.9, 0.5]]) * k0  # k_perp = 0, 1.27 k0, 1.12 k0
    n1 = np.full(KX.shape, 1.0 + 0j)
    n2 = np.full(KX.shape, 1.5 + 0j)
    ones = np.ones(KX.shape, dtype=complex)
    out = spectra_XYZ(ones, ones, n1, n2, k0, KX, KY, wavelength, 0.1 * um, 1.0)
    for a in out:
        assert np.all(a[0, 1:] == 0)
    assert np.abs(out[0][0, 0]) > 0.5


def test_TM_power_through_cylindrical_lens_does_not_explode():
    """TM gaussian beam through a cylinder of n = 1.5: the power (flux of S_z) grew 806 % before."""
    x = np.linspace(-100 * um, 100 * um, 1024)
    z = np.linspace(0, 300 * um, 512)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=60 * um, z0=0)
    m = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    m.incident_field(u0)
    m.cylinder(r0=(0, 60 * um), radius=(40 * um, 40 * um), refractive_index=1.5)

    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex = u0.u
    E0.Ey = 0 * u0.u
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.refractive_index_from_scalarXZ(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        E.FP_WPM(verbose=False)

    Sz = np.real(E.Ex * np.conj(E.Hy) - E.Ey * np.conj(E.Hx)).sum(axis=1)
    assert Sz.max() / Sz[0] < 1.5
