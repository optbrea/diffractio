# !/usr/bin/env python3

"""tests for scalar_fields_Z"""

import numpy as np

from diffractio import um
from diffractio.scalar_fields_Z import Scalar_field_Z


class Test_Scalar_fields_Z():

    def test_size(self):
        """size() returns the memory used by the instance in MB (B01: NameError)."""
        z = np.linspace(0 * um, 100 * um, 1024)
        u = Scalar_field_Z(z=z, wavelength=0.6328 * um)
        u.u = np.ones_like(z, dtype=complex)

        size = u.size()

        assert isinstance(size, float)
        # u alone is 1024 complex128 values = 16 KiB
        assert size >= u.u.nbytes / 1024**2
