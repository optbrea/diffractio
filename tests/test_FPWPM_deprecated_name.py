"""FP_WPM is the old name of FPWPM (removed in 2.2): it warns and gives the same fields."""

import numpy as np
import pytest
from py_pol.jones_vector import Jones_vector

from diffractio import Diffractio, degrees, um


def field(frame):
    x = np.linspace(-4 * um, 4 * um, 32)
    z = np.linspace(0, 2 * um, 16)
    axes = {"x": x} if frame == "XZ" else {"x": x, "y": x}
    u0 = Diffractio("scalar", "source", wavelength=0.6 * um, **axes)
    u0.gauss_beam(**({"x0": 0, "w0": 2 * um, "z0": 0} if frame == "XZ" else {"r0": (0, 0), "w0": 2 * um, "z0": 0}))
    EM = Diffractio("vector", "field", z=z, wavelength=0.6 * um, **axes)
    j0 = Jones_vector().general_azimuth_ellipticity(azimuth=30 * degrees, ellipticity=20 * degrees)
    EM.incident_field(u0=u0, j0=j0)
    return EM


@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_FP_WPM_deprecated(frame):
    new, old = field(frame), field(frame)
    new.FPWPM(absorbing_edges=False)
    with pytest.warns(DeprecationWarning, match="use FPWPM"):
        old.FP_WPM(False)
    assert np.abs(new.Ex).max() > 0
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        assert np.array_equal(getattr(new, name), getattr(old, name))
