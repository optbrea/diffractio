"""thin_mask_index and Scalar_mask_XZ.add_thin_mask: a phase mask has kappa = 0 (B184).

The amplitude of a phase mask (a lens) is 1 with rounding errors, 1 - 1e-16 at some points, and kappa was
-wavelength log(1 - 1e-16) / (2 pi h) > 0 there: the imaginary part of the index was not 0 at random points, and
draw_refractive_index('real'), which draws n_background where the index is complex (metals), drew random lines.
Now the amplitudes that differ from 1 by rounding are 1.
"""

import numpy as np

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_optics import thin_mask_index

wavelength = 0.85 * um
x0 = np.linspace(-20 * um, 20 * um, 1024)


def lens():
    t = Diffractio("scalar", "mask", x=x0, wavelength=wavelength)
    t.lens(x0=0, focal=100 * um)
    return t


def test_phase_mask_has_kappa_zero():
    _, kappa, _ = thin_mask_index(lens().u, wavelength, 1.0, 3 * um)
    assert np.all(kappa == 0)


def test_add_thin_mask_of_a_lens_is_real():
    uxz = Diffractio("scalar", "mask", x=x0, z=np.linspace(-5 * um, 35 * um, 256), wavelength=wavelength)
    uxz.add_thin_mask(lens(), z0=15 * um, h=3 * um)
    assert np.all(np.imag(uxz.n) == 0)
    assert np.real(uxz.n).max() > 1.2


def test_absorbing_mask_keeps_kappa():
    t = Diffractio("scalar", "mask", x=x0, wavelength=wavelength)
    t.u = 0.5 * np.ones_like(x0, dtype=complex)
    _, kappa, _ = thin_mask_index(t.u, wavelength, 1.0, 3 * um)
    np.testing.assert_allclose(kappa, -wavelength * np.log(0.5) / (2 * np.pi * 3 * um))
