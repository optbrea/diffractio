"""B20: Scalar_field_XZ.BPM_polychromatic and WPM_polychromatic accepted num_processors but ignored it (the
wavelengths were computed one after another). Now the wavelengths are computed in num_processors threads (in the
CPU), with the same result as with num_processors=1."""

import threading

import numpy as np
import pytest

from diffractio import um
from diffractio.scalar_masks_XZ import Scalar_mask_XZ
from diffractio.scalar_sources_X import Scalar_source_X

x = np.linspace(-30 * um, 30 * um, 128)
z = np.linspace(0, 40 * um, 64)
wavelengths = np.linspace(0.5 * um, 0.7 * um, 6)
spectrum = np.linspace(1, 2, len(wavelengths))


def make_initial_field(threads):
    def initial_field(wavelength):
        threads.add(threading.get_ident())
        u0 = Scalar_source_X(x, wavelength)
        u0.gauss_beam(x0=0, w0=10 * um, z0=0)
        u = Scalar_mask_XZ(x, z, wavelength, n_background=1)
        u.incident_field(u0)
        u.square(r0=(0, 20 * um), size=(20 * um, 10 * um), angle=0, refractive_index=1.5)
        return u

    return initial_field


@pytest.mark.parametrize("method", ["BPM_polychromatic", "WPM_polychromatic"])
def test_threads_and_same_result(method):
    results = {}
    for num_processors in (1, 3):
        threads = set()
        u = Scalar_mask_XZ(x, z, wavelengths[0])
        out = getattr(u, method)(make_initial_field(threads), wavelengths, spectrum, num_processors=num_processors)
        results[num_processors] = np.abs(out.u)
        if num_processors > 1:
            assert len(threads) > 1, "num_processors is ignored"
    np.testing.assert_allclose(results[3], results[1], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", ["BPM_polychromatic", "WPM_polychromatic"])
def test_result_keeps_refractive_index(method):
    """WPM_polychromatic returned a new field with n = 1 everywhere, so draw(draw_borders=True) drew no borders.
    The result keeps the refractive index of the structure (of the last wavelength), as BPM_polychromatic."""
    u = Scalar_mask_XZ(x, z, wavelengths[0])
    out = getattr(u, method)(make_initial_field(set()), wavelengths, spectrum, num_processors=1)
    reference = make_initial_field(set())(wavelengths[-1])
    np.testing.assert_array_equal(out.n, reference.n)
    assert out.wavelength == wavelengths[-1]
