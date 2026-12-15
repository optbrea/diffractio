"""Absorbing pupil of Scalar_mask_XZ.lens and Scalar_mask_XYZ.lens.

B73: the pupil was placed at z = r0[0] + thickness/2 - mask_thickness/2 (r0[0] is x, not z) and centred at x = 0,
     so for a lens at z = 100...120 um the pupil was at z = 5...55 um. It was not rotated with the lens either.
"""

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def lens_mask(r0, angle=0 * degrees):
    x = np.linspace(-100 * um, 100 * um, 401)
    z = np.linspace(0, 200 * um, 801)
    mask = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    mask.lens(
        r0=r0,
        aperture_radius=40 * um,
        radii=(100 * um, -100 * um),
        thickness=20 * um,
        refractive_index=1.5,
        angle=angle,
        mask=(30 * um, 1 + 2.05j),
    )
    return mask


@pytest.mark.parametrize("r0", [(0 * um, 100 * um), (20 * um, 100 * um), (-30 * um, 60 * um)])
def test_pupil_centred_on_lens(r0):
    """B73: the pupil is centred at the centre of the lens, in z and in x."""
    mask = lens_mask(r0)
    absorbing = np.imag(mask.n) > 1
    assert absorbing.any()
    z_pupil = mask.Z[absorbing]
    assert (z_pupil.min() + z_pupil.max()) / 2 == pytest.approx(r0[1] + 10 * um, abs=0.5 * um)
    # the aperture of the pupil is centred at x0: the pupil is symmetric around x0 at the centre of the lens
    iz = np.argmin(np.abs(mask.z - (r0[1] + 10 * um)))
    x_open = mask.x[~absorbing[iz, :]]
    assert (x_open.min() + x_open.max()) / 2 == pytest.approx(r0[0], abs=0.5 * um)


@pytest.mark.parametrize("angle", [0 * degrees, 20 * degrees])
def test_pupil_does_not_cover_the_lens(angle):
    """B73: no point of the lens is covered by the absorbing pupil, also when the lens is rotated."""
    mask = lens_mask((10 * um, 100 * um), angle=angle)
    glass = np.isclose(mask.n, 1.5)
    reference = lens_mask((10 * um, 100 * um), angle=angle)
    reference.n[:] = 1
    reference.lens(
        r0=(10 * um, 100 * um),
        aperture_radius=40 * um,
        radii=(100 * um, -100 * um),
        thickness=20 * um,
        refractive_index=1.5,
        angle=angle,
        mask=None,
    )
    assert np.array_equal(glass, np.isclose(reference.n, 1.5))


def test_slit_rotation_point():
    """B73: slit ignored rotation_point and always rotated around r0."""
    x = np.linspace(-100 * um, 100 * um, 401)
    z = np.linspace(0, 200 * um, 401)
    masks = []
    for rotation_point in [(0 * um, 100 * um), (0 * um, 50 * um)]:
        mask = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
        mask.slit(
            r0=(0 * um, 100 * um),
            aperture=40 * um,
            depth=10 * um,
            refractive_index=2,
            angle=30 * degrees,
            rotation_point=rotation_point,
        )
        masks.append(np.real(mask.n) > 1.5)
    assert not np.array_equal(masks[0], masks[1])


def test_pupil_XYZ():
    """B73: in Scalar_mask_XYZ.lens the pupil was a fixed circle of radius 400 um at (0, 0), with n = 2 + 2j,
    from z0 to z0 + thickness, whatever the diameter, the position and mask = (thickness, n) of the pupil."""
    x = np.linspace(-60 * um, 60 * um, 121)
    z = np.linspace(0, 200 * um, 201)
    mask = Diffractio("scalar", "mask", x=x, y=x, z=z, wavelength=wavelength)
    x0, y0, z0 = 20 * um, -10 * um, 100 * um
    mask.lens(
        r0=(x0, y0, z0),
        aperture_radius=30 * um,
        radii=(100 * um, -100 * um),
        thickness=20 * um,
        refractive_index=1.5,
        mask=(30 * um, 1 + 3j),
    )
    Y, X, Z = np.meshgrid(mask.y, mask.x, mask.z, indexing="ij")
    pupil = np.isclose(mask.n, 1 + 3j)
    assert pupil.any()
    assert (Z[pupil].min() + Z[pupil].max()) / 2 == pytest.approx(z0 + 10 * um, abs=1 * um)
    assert Z[pupil].max() - Z[pupil].min() == pytest.approx(30 * um, abs=2 * um)
    open_plane = ~pupil[:, :, np.argmin(np.abs(mask.z - (z0 + 10 * um)))]
    assert X[:, :, 0][open_plane].mean() == pytest.approx(x0, abs=1 * um)
    assert Y[:, :, 0][open_plane].mean() == pytest.approx(y0, abs=1 * um)
    assert np.sqrt(open_plane.sum() * (x[1] - x[0]) ** 2 / np.pi) == pytest.approx(30 * um, abs=1 * um)
    glass = np.isclose(mask.n, 1.5)
    assert glass.any()
