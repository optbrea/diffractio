"""Functions in quarantine (diffractio.quarantine): not used by diffractio, its tests or its examples.

They still work, and each one warns with a DeprecationWarning that it will be removed in version 2.1.
"""

import numpy as np
import pytest

from diffractio import nm, um
from diffractio import quarantine


def test_quarantine_functions_work_and_warn():
    with pytest.warns(DeprecationWarning, match="get_cut_frequency"):
        freq_cut = quarantine.get_cut_frequency(wavelength=0.5 * um, diameter=10 * um, focal=100 * um)
    assert freq_cut > 0

    with pytest.warns(DeprecationWarning, match="lorentz_spectrum"):
        wavelengths = np.linspace(500 * nm, 600 * nm, 101)
        weights = quarantine.lorentz_spectrum(wavelengths, w_central=550 * nm, Dw=10 * nm, normalize=True)
    assert np.argmax(weights) == 50


def test_quarantine_lists_its_functions():
    public = [name for name in dir(quarantine) if callable(getattr(quarantine, name)) and not name.startswith("_")]
    for name in ("width_percentage", "size_from_diffraction_minima", "date_in_name", "make_video_from_file"):
        assert name in public
