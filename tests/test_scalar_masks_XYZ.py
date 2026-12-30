# !/usr/bin/env python3

"""
Test for scalar_sources_XYZ"""

import sys

from diffractio import degrees, np, um
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ
from diffractio.utils_tests import comparison, results_folder, save_figure_test

newpath = results_folder("scalar_masks_XYZ")


class Test_Scalar_masks_XYZ:
    def test_sphere(self):
        func_name = sys._getframe().f_code.co_name
        # filename = '{}{}'.format(newpath, func_name)

        length = 100 * um
        numdataX = 64
        numdataZ = 64

        longitud = 50 * um

        x0 = np.linspace(-length / 2, length / 2, numdataX)
        y0 = np.linspace(-length / 2, length / 2, numdataX)
        z0 = np.linspace(-longitud, longitud, numdataZ)
        wavelength = 0.55 * um

        t1 = Scalar_mask_XY(x=x0, y=y0, wavelength=wavelength)
        t1.circle(r0=(0 * um, 0 * um), radius=(20 * um, 20 * um), angle=0 * degrees)

        uxyz = Scalar_mask_XYZ(x=x0, y=y0, z=z0, wavelength=wavelength, n_background=1.0, info="")
        uxyz.sphere(r0=(0 * um, 0 * um, 0 * um), radius=(10 * um, 30 * um, 50 * um), refractive_index=2, rotation=None)
        uxyz.incident_field(t1)
        assert True


def test_cube_with_one_size():
    """B150: cube(size=10) gave TypeError (only a tuple was accepted); a number is the side of a cube."""
    x = np.linspace(-20 * um, 20 * um, 32)
    u = Scalar_mask_XYZ(x=x, y=x, z=x, wavelength=0.6328 * um)
    inside = u.cube(r0=(0, 0, 0), size=10 * um, refractive_index=1.5)
    v = Scalar_mask_XYZ(x=x, y=x, z=x, wavelength=0.6328 * um)
    inside_tuple = v.cube(r0=(0, 0, 0), size=(10 * um, 10 * um, 10 * um), refractive_index=1.5)
    assert inside.sum() > 0
    assert np.array_equal(inside, inside_tuple)
