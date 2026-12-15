"""Rotation of the masks: the rotated mask is the mask without rotation seen from rotated coordinates. B63

For each mask, n(angle, rotation_point) (XZ) or u(angle) (XY) must be the mask with angle = 0 evaluated at
the coordinates rotated around the rotation point, with the convention of __rotate__. Only the pixels at the
borders may differ.

Fixed: XZ square ignored rotation_point with a numeric angle; aspheric_surface_z, aspheric_lens, lens, biprism,
probe, super_ellipse, ronchi_grating and sine_grating had no rotation_point; probe measured its profile from length
- z0 instead of z0 (empty when z0 > length); ronchi_grating did not rotate the lines and set to the background the
rows outside the grating; square_circle was centred at (0, 0) and set to the background everything outside its
rectangle. XY regular_polygon and star rotated in the opposite direction; triangle, edge_series, circle_rough and
ring_rough rotated around the centre of the window, and super_gauss_square around (0, 0), instead of r0.
"""

import warnings

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ
from diffractio.scalar_masks_XZ import Scalar_mask_XZ

wl = 0.6328 * um
angle = 25 * degrees


def mismatch(n0, n1, X, Y, axes, p, tolerance=0.0, radius=None, sign=1):
    """Fraction of pixels where n1 differs from n0 at the coordinates rotated around p.

    Criterion of diffractio: a positive angle rotates the objects counterclockwise (right-hand rule): around +z in
    XY (from +x towards +y), around +y in XZ (from +z towards +x). The coordinates are rotated by -angle: in XY
    (first axis x, second y) sign = 1; in XZ (first axis x, second z) the rotation from z to x is sign = -1.
    """
    s = sign * angle
    Xr = p[0] + (X - p[0]) * np.cos(s) + (Y - p[1]) * np.sin(s)
    Yr = p[1] - (X - p[0]) * np.sin(s) + (Y - p[1]) * np.cos(s)
    a, b = axes
    ix = np.clip(np.rint((Xr - a[0]) / (a[1] - a[0])).astype(int), 0, len(a) - 1)
    iy = np.clip(np.rint((Yr - b[0]) / (b[1] - b[0])).astype(int), 0, len(b) - 1)
    ref = n0[iy, ix]
    inside = (Xr > a[0]) & (Xr < a[-1]) & (Yr > b[0]) & (Yr < b[-1])
    if radius is not None:
        inside &= (np.hypot(Xr - p[0], Yr - p[1]) < radius) & (np.hypot(X - p[0], Y - p[1]) < radius)
    else:
        inside &= (ref != 1) | (n1 != 1)
    return np.mean(np.abs(ref - n1)[inside] > tolerance)


# ---- XZ ----
x = np.linspace(-60 * um, 60 * um, 481)
z = np.linspace(-10 * um, 110 * um, 481)
r0 = (5 * um, 50 * um)
K_XZ = {
 "semi_plane": dict(r0=r0, refractive_index=1.5),
 "layer": dict(r0=r0, depth=15 * um, refractive_index=1.5),
 "square": dict(r0=r0, size=(30 * um, 15 * um), refractive_index=1.5),
 "cylinder": dict(r0=r0, radius=(20 * um, 10 * um), refractive_index=1.5),
 "semi_cylinder": dict(r0=r0, radius=(20 * um, 10 * um), refractive_index=1.5),
 "super_ellipse": dict(r0=r0, radius=(20 * um, 10 * um), refractive_index=1.5, n=(4, 4)),
 "aspheric_surface_z": dict(r0=r0, refractive_index=1.5, cx=1 / (30 * um), Qx=0, side="left"),
 "aspheric_lens": dict(r0=(5 * um, 40 * um), refractive_index=1.5, cx=(1 / (40 * um), -1 / (40 * um)), thickness=10 * um, aperture_radius=20 * um),
 "lens": dict(r0=(5 * um, 40 * um), aperture_radius=20 * um, radii=(40 * um, -40 * um), thickness=10 * um, refractive_index=1.5, mask=None),
 "wedge": dict(r0=r0, length=30 * um, refractive_index=1.5, angle_wedge=20 * degrees),
 "prism": dict(r0=r0, length=30 * um, refractive_index=1.5, angle_prism=40 * degrees),
 "biprism": dict(r0=r0, length=40 * um, height=8 * um, refractive_index=1.5),
 "square_circle": dict(r0=r0, R1=20 * um, R2=10 * um, s=0.8, refractive_index=1.5),
 "probe": dict(r0=r0, base=10 * um, length=20 * um, refractive_index=1.5),
 "ronchi_grating": dict(r0=(-30 * um, 50 * um), period=10 * um, fill_factor=0.5, length=60 * um, height=5 * um, Dx=0, refractive_index=1.5, heigth_substrate=5 * um, refractive_index_substrate=1.5),
 "sine_grating": dict(period=10 * um, heigth_sine=5 * um, heigth_substrate=5 * um, r0=(-30 * um, 50 * um), length=60 * um, Dx=0, refractive_index=1.5),
}

def mask_XZ(name, **kwargs):
    m = Scalar_mask_XZ(x=x, z=z, wavelength=wl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(m, name)(**K_XZ[name], **kwargs)
    return m


@pytest.mark.parametrize("point", [None, (20 * um, 30 * um)])
@pytest.mark.parametrize("name", K_XZ)
def test_rotation_XZ(name, point):
    m0 = mask_XZ(name, angle=0)
    m1 = mask_XZ(name, angle=angle, rotation_point=point)
    p = point if point is not None else K_XZ[name]["r0"]
    assert np.any(m0.n != 1)  # the mask is not empty
    assert mismatch(m0.n, m1.n, m0.X, m0.Z, (x, z), p, sign=-1) < (0.1 if name == "sine_grating" else 0.06)


@pytest.mark.parametrize("name", ["square", "aspheric_surface_z", "aspheric_lens", "biprism", "probe"])
def test_angle_tuple_XZ(name):
    """angle=(angle, point), as before, is the same as angle=angle, rotation_point=point."""
    point = (20 * um, 30 * um)
    np.testing.assert_array_equal(mask_XZ(name, angle=(angle, point)).n, mask_XZ(name, angle=angle, rotation_point=point).n)


@pytest.mark.parametrize("name", ["square_circle", "ronchi_grating"])
def test_other_objects_are_kept_XZ(name):
    m = Scalar_mask_XZ(x=x, z=z, wavelength=wl)
    m.square(r0=(-45 * um, 0), size=(10 * um, 10 * um), refractive_index=2.0)
    getattr(m, name)(**K_XZ[name], angle=angle)
    assert np.any(m.n == 2.0)


def test_XZ_same_direction_as_XYZ_around_y():
    """XZ is the plane y = 0 of XYZ: a positive angle in XZ is a positive rotation around +y in XYZ."""
    xs = np.linspace(-40 * um, 40 * um, 161)
    zs = np.linspace(0, 80 * um, 161)
    plate = Scalar_mask_XYZ(x=xs, y=xs, z=zs, wavelength=wl)
    plate.cube(r0=(0, 0, 40 * um), size=(40 * um, 40 * um, 10 * um), refractive_index=1.5,
               rotation=dict(kind="axis", angle=angle, axis=(0, 1, 0)))
    square = Scalar_mask_XZ(x=xs, z=zs, wavelength=wl)
    square.square(r0=(0, 40 * um), size=(40 * um, 10 * um), refractive_index=1.5, angle=angle)
    assert np.mean(plate.n[80, :, :].T != square.n) < 0.002
    # counterclockwise in the drawing (z horizontal, x vertical): the end at +x moves towards -z
    top = np.argwhere(square.n != 1)
    assert square.z[top[top[:, 1].argmax(), 0]] < 40 * um


def test_rotate_field_XZ_same_as_masks():
    """rotate_field uses the same criterion as the masks (before, x and z were swapped)."""
    xs = np.linspace(-40 * um, 40 * um, 161)
    zs = np.linspace(0, 80 * um, 161)
    rotated = Scalar_mask_XZ(x=xs, z=zs, wavelength=wl)
    rotated.square(r0=(0, 40 * um), size=(40 * um, 10 * um), refractive_index=1.5, angle=angle)
    m = Scalar_mask_XZ(x=xs, z=zs, wavelength=wl)
    m.square(r0=(0, 40 * um), size=(40 * um, 10 * um), refractive_index=1.5)
    m.rotate_field(angle, center_rotation=(0, 40 * um), kind="n")
    assert np.mean(m.n != rotated.n) < 0.01


# ---- XY ----
x = np.linspace(-60 * um, 60 * um, 401)
y = np.linspace(-60 * um, 60 * um, 401)
r0 = (15 * um, -10 * um)
K_XY = {  # (kwargs, expected centre)
 "square": (dict(r0=r0, size=(30 * um, 15 * um)), r0),
 "circle": (dict(r0=r0, radius=(20 * um, 10 * um)), r0),
 "triangle": (dict(r0=r0, slope=2, height=20 * um), r0),
 "regular_polygon": (dict(num_vertices=5, radius=30 * um), (0, 0)),
 "star": (dict(num_peaks=5, radii=(10 * um, 30 * um)), (0, 0)),
 "super_gauss_circular": (dict(r0=r0, radius=(20 * um, 10 * um), power=8), r0),
 "super_gauss_square": (dict(r0=r0, size=(30 * um, 15 * um), power=8), r0),
 "square_circle": (dict(r0=r0, R1=20 * um, R2=10 * um, s=0.8), r0),
 "ring": (dict(r0=r0, radius1=(10 * um, 5 * um), radius2=(20 * um, 15 * um)), r0),
 "cross": (dict(r0=r0, size=(30 * um, 8 * um)), r0),
 "prism": (dict(r0=r0, angle_wedge=1 * degrees), r0),
 "lens": (dict(r0=r0, focal=(1e3 * um, 2e3 * um), radius=40 * um), r0),
 "lens_cylindrical": (dict(x0=15 * um, focal=1e3 * um), (15 * um, 0)),
 "fresnel_lens": (dict(r0=r0, focal=(5e3 * um, 2e3 * um)), r0),
 "hyperbolic_grating": (dict(r0=r0, period=10 * um, radius=50 * um, is_binary=True), r0),
 "forked_grating": (dict(r0=r0, period=10 * um, l=2, alpha=1, kind="amplitude"), r0),
 "super_ellipse": (dict(r0=r0, radius=(20 * um, 10 * um), n=(4, 4)), r0),
 "superformula": (dict(r0=r0, radius=20 * um, n=(1, 1, 1), m=4), r0),
 "crossed_slits": (dict(r0=r0, slope=0.5), r0),
 "circle_rough": (dict(r0=r0, radius=20 * um, sigma=0), r0),
 "ring_rough": (dict(r0=r0, radius1=10 * um, radius2=20 * um, sigma=0), r0),
 "slit": (dict(x0=15 * um, size=20 * um), (15 * um, 0)),
 "sine_grating": (dict(x0=15 * um, period=20 * um), (15 * um, 0)),
 "ronchi_grating": (dict(x0=15 * um, period=20 * um), (15 * um, 0)),
 "blazed_grating": (dict(x0=15 * um, period=20 * um, phase_max=2 * np.pi), (15 * um, 0)),
 "two_levels": (dict(x_edge=15 * um), (15 * um, 0)),
 "edge_series": (dict(r0=r0, period=40 * um, a_coef=np.array([[0, 1], [10 * um, 5 * um]])), r0),
 "sinusoidal_slit": (dict(size=20 * um, x0=15 * um, amplitude=3 * um, phase=0, period=30 * um), (15 * um, 0)),
}

def mask_XY(name, angle):
    m = Scalar_mask_XY(x=x, y=y, wavelength=wl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(m, name)(**K_XY[name][0], angle=angle)
    return m


@pytest.mark.parametrize("name", K_XY)
def test_rotation_XY(name):
    m0, m1 = mask_XY(name, 0), mask_XY(name, angle)
    assert not np.allclose(m0.u, m1.u)
    assert mismatch(m0.u, m1.u, m0.X, m0.Y, (x, y), K_XY[name][1], tolerance=0.05, radius=45 * um) < 0.05
