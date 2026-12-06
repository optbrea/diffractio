# !/usr/bin/env python3

"""tests for vector_fields_Z"""

import numpy as np

from diffractio import um
from diffractio.vector_fields_Z import Vector_field_Z


def _field():
    z = np.linspace(0 * um, 100 * um, 256)
    E = Vector_field_Z(z=z, wavelength=0.6328 * um)
    E.Ex = 1. * np.ones_like(z, dtype=complex)
    E.Ey = 2j * np.ones_like(z, dtype=complex)
    E.Ez = np.zeros_like(z, dtype=complex)
    return E


class Test_Vector_fields_Z():

    def test_get_E(self):
        """get('E') returns the three components (B02: NameError)."""
        E = _field()

        Ex, Ey, Ez = E.get('E')

        np.testing.assert_array_equal(Ex, E.Ex)
        np.testing.assert_array_equal(Ey, E.Ey)
        np.testing.assert_array_equal(Ez, E.Ez)

    def test_get_intensity(self):
        """get('intensity') returns |Ex|^2 + |Ey|^2 + |Ez|^2."""
        E = _field()

        intensity = E.get('intensity')

        np.testing.assert_allclose(intensity, 5.)
