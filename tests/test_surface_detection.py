"""surface_detection: points where the refractive index changes (surfaces of the optical elements).

Scalar_field_XZ, Vector_field_XZ, Scalar_field_XY, Vector_field_XY and Scalar_field_XYZ use the common
function utils_optics.detect_surfaces.

- XYZ raised ValueError with mode=1, the default (B106: wrong shape of the zeros that completed
  numpy.diff), and returned x instead of y: n has axes (y, x, z).
- XY (a plane cut from an XYZ field) returned x and y swapped: n has axes (y, x).
- With the default min_incr=0.1 and numpy.gradient (which divides a step between two points), steps
  of n smaller than 0.2 were not detected.
- numpy.gradient marks two points at each step, so the borders were two pixels thick. With
  mode=1 (numpy.diff, now the default in all of them) there is one point at each step, along each
  axis, placed at the midpoint between the two pixels: the borders have no shift of half a pixel.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
# different axes, so that a wrong axis is detected
x = np.linspace(-10 * um, 10 * um, 64)
y = np.linspace(-15 * um, 15 * um, 96)
z = np.linspace(0, 20 * um, 80)
radius = 4 * um
center = (5 * um, -8 * um, 10 * um)


def sphere_XYZ(refractive_index=1.5):
    u = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    u.sphere(r0=center, radius=(radius, radius, radius), refractive_index=refractive_index)
    return u


def cylinder_XZ(refractive_index=1.5):
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.cylinder(r0=(center[0], center[2]), radius=(radius, radius), refractive_index=refractive_index)
    return u


def slab_XZ(refractive_index):
    """Slab between z = 5 um and z = 15 um."""
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.n[(u.Z > 5 * um) & (u.Z < 15 * um)] = refractive_index
    return u


def vector_from_scalar_XZ(u):
    E = Diffractio("vector", "field", x=u.x, z=u.z, wavelength=wavelength)
    E.n = u.n
    return E


def plane_XY(u_xyz):
    return u_xyz.to_Scalar_field_XY(z0=center[2])


def vector_from_scalar_XY(u):
    E = Diffractio("vector", "field", x=u.x, y=u.y, wavelength=wavelength)
    E.n = u.n
    return E


pixel = max(x[1] - x[0], y[1] - y[0], z[1] - z[0])


@pytest.mark.parametrize("make", [lambda: cylinder_XZ(), lambda: vector_from_scalar_XZ(cylinder_XZ())])
@pytest.mark.parametrize("mode", [0, 1])
def test_XZ_borders_on_the_circle(make, mode):
    bx, bz = make().surface_detection(mode=mode)
    assert len(bx) == len(bz) > 50
    r = np.sqrt((bx - center[0]) ** 2 + (bz - center[2]) ** 2)
    assert np.all(np.abs(r - radius) < 2 * pixel)


@pytest.mark.parametrize("make", [lambda: plane_XY(sphere_XYZ()), lambda: vector_from_scalar_XY(plane_XY(sphere_XYZ()))])
@pytest.mark.parametrize("mode", [0, 1])
def test_XY_cut_of_XYZ_borders_on_the_circle(make, mode):
    bx, by = make().surface_detection(mode=mode)
    assert len(bx) == len(by) > 50
    r = np.sqrt((bx - center[0]) ** 2 + (by - center[1]) ** 2)
    assert np.all(np.abs(r - radius) < 2 * pixel)


@pytest.mark.parametrize("mode", [0, 1])
def test_XYZ_borders_on_the_sphere(mode):
    bx, by, bz = sphere_XYZ().surface_detection(mode=mode)
    assert len(bx) == len(by) == len(bz) > 100
    r = np.sqrt((bx - center[0]) ** 2 + (by - center[1]) ** 2 + (bz - center[2]) ** 2)
    assert np.all(np.abs(r - radius) < 2 * pixel)


@pytest.mark.parametrize("refractive_index", [1.05, 1.1, 1.2, 1.5])
def test_small_steps_are_detected_with_the_default(refractive_index):
    bx, bz = slab_XZ(refractive_index).surface_detection()
    assert len(bx) == 2 * len(x)  # two faces, one point per pixel of x


def test_one_point_per_step_with_diff():
    bx, bz = slab_XZ(1.5).surface_detection(mode=1)
    assert len(np.unique(bz)) == 2  # one line of points at each face of the slab


def test_no_shift_of_half_a_pixel_with_diff():
    """A cylinder centred in a symmetric grid gives points symmetric around its center."""
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.cylinder(r0=(0, 10 * um), radius=(radius, radius), refractive_index=1.5)  # center of the grid
    bx, bz = u.surface_detection(mode=1)
    assert abs(bx.mean()) < 1e-6 * um
    assert abs(bz.mean() - 10 * um) < 1e-6 * um
    # the faces of the slab are at the midpoints of the pixels around z = 5 um and z = 15 um
    bx, bz = slab_XZ(1.5).surface_detection(mode=1)
    for z_face in (5 * um, 15 * um):
        i = np.searchsorted(z, z_face)
        assert np.any(np.isclose(bz, (z[i - 1] + z[i]) / 2))


def test_mode_not_valid():
    with pytest.raises(ValueError):
        slab_XZ(1.5).surface_detection(mode=2)
