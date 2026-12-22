# !/usr/bin/env python3
"""B190: Scalar_field_XYZ.search_focus took the indexes of the maximum in the wrong order: x and y were swapped
(and with more points in y than in x it could fail)."""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio


def test_search_focus_off_axis():
    x = np.linspace(-20 * um, 20 * um, 41)
    y = np.linspace(-15 * um, 15 * um, 31)
    z = np.linspace(0, 10 * um, 11)
    u = Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=0.6328 * um)
    u.u = np.exp(-((u.X - 8 * um) ** 2 + (u.Y + 5 * um) ** 2 + (u.Z - 6 * um) ** 2) / (2 * um) ** 2) + 0j
    assert u.search_focus(verbose=False) == pytest.approx((8 * um, -5 * um, 6 * um))
