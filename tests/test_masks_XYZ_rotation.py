# !/usr/bin/env python3

"""Rotations of the XYZ masks (rotation = dict(kind='axis' | 'point', ...)).

The direction of the axis of a cylinder (along z without rotation) is measured with the principal
component of the points inside it.

- kind='axis': the object is rotated angle around axis (right-hand rule), through point.
- kind='point': Euler angles (psi, phi, theta) of Goldstein (z-x-z): the axis z of the object goes
  to (sin(theta) sin(phi), -sin(theta) cos(phi), cos(theta)).
"""

import numpy as np
import pytest

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

x = np.linspace(-30 * um, 30 * um, 61)
y = np.linspace(-30 * um, 30 * um, 61)
z = np.linspace(0 * um, 100 * um, 101)
wavelength = 0.6328 * um
r0 = (5 * um, -3 * um, 50 * um)


def new_mask():
    return Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)


def centroid_and_axis(mask, n=2):
    inside = np.abs(mask.n - n) < 1e-6
    points = np.stack((mask.X[inside], mask.Y[inside], mask.Z[inside]), axis=1)
    centroid = points.mean(axis=0)
    _, _, v = np.linalg.svd(points - centroid, full_matrices=False)
    axis = v[0] * np.sign(v[0][2])  # pointing to +z
    return centroid, axis, inside.sum()


def cylinder(rotation):
    mask = new_mask()
    mask.cylinder(r0=r0, radius=(5 * um, 5 * um), length=40 * um, refractive_index=2, rotation=rotation)
    return mask


def test_cylinder_without_rotation():
    centroid, axis, num = centroid_and_axis(cylinder(None))
    assert num > 0
    assert np.allclose(centroid, r0, atol=0.5 * um)
    assert np.allclose(axis, (0, 0, 1), atol=1e-3)


@pytest.mark.parametrize(
    "rotation",
    [
        {"kind": "point", "point": None, "angle": (0, 0, 0)},
        {"kind": "point", "point": None, "angle": (20 * degrees, 40 * degrees, 0)},  # around z
        {"kind": "axis", "point": r0, "axis": (0, 0, 1), "angle": 35 * degrees},
    ],
)
def test_rotations_that_keep_the_cylinder(rotation):
    """Rotations around the axis of the cylinder, through its centre, do not change it (B53: it
    disappeared, shifted by r0, and with phi != 0 the matrix was not a rotation)."""
    reference = cylinder(None)
    mask = cylinder(rotation)
    different = np.mean(np.abs(mask.n - reference.n) > 1e-6)
    assert different < 0.002  # only pixels at the border


@pytest.mark.parametrize(
    "rotation, expected",
    [
        ({"kind": "axis", "point": r0, "axis": (1, 0, 0), "angle": 30 * degrees}, (0, -0.5, np.sqrt(3) / 2)),
        ({"kind": "axis", "point": r0, "axis": (0, 1, 0), "angle": 30 * degrees}, (0.5, 0, np.sqrt(3) / 2)),
        ({"kind": "point", "point": None, "angle": (0, 0, 30 * degrees)}, (0, -0.5, np.sqrt(3) / 2)),
        ({"kind": "point", "point": None, "angle": (0, 90 * degrees, 30 * degrees)}, (0.5, 0, np.sqrt(3) / 2)),
    ],
)
def test_tilted_cylinder(rotation, expected):
    """The axis of the cylinder is tilted as expected and its centre stays at r0."""
    centroid, axis, num = centroid_and_axis(cylinder(rotation))
    assert num > 0
    assert np.allclose(centroid, r0, atol=0.5 * um)
    assert np.allclose(axis, expected, atol=0.02)


def test_rotation_dict_is_not_modified():
    """The same rotation (point=None: centre of each object) can be used for several objects."""
    rotation = {"kind": "point", "point": None, "angle": (0, 0, 30 * degrees)}
    mask = new_mask()
    mask.cylinder(r0=r0, radius=5 * um, length=20 * um, refractive_index=2, rotation=rotation)
    assert rotation["point"] is None

    other = (-10 * um, 10 * um, 30 * um)
    mask = new_mask()
    mask.cylinder(r0=other, radius=5 * um, length=20 * um, refractive_index=2, rotation=rotation)
    centroid, _, _ = centroid_and_axis(mask)
    assert np.allclose(centroid, other, atol=0.5 * um)


def test_sphere_and_cube_rotated_around_their_centre():
    """Sphere: any rotation around its centre keeps it. Cube rotated 45 degrees around z: its
    width in x is the diagonal."""
    rotation = {"kind": "point", "point": None, "angle": (10 * degrees, 20 * degrees, 30 * degrees)}
    mask = new_mask()
    mask.sphere(r0=r0, radius=(10 * um, 10 * um, 10 * um), refractive_index=2, rotation=rotation)
    centroid, _, num = centroid_and_axis(mask)
    assert num > 0 and np.allclose(centroid, r0, atol=0.5 * um)

    mask = new_mask()
    mask.cube(
        r0=r0,
        size=(20 * um, 20 * um, 20 * um),
        refractive_index=2,
        rotation={"kind": "axis", "point": r0, "axis": (0, 0, 1), "angle": 45 * degrees},
    )
    inside = np.abs(mask.n - 2) < 1e-6
    width_x = mask.X[inside].max() - mask.X[inside].min()
    assert abs(width_x - 20 * um * np.sqrt(2)) < 2 * um


# the rotations are the standard ones (scipy.spatial.transform.Rotation, active rotations): the object is rotated,
# so the coordinates of the object at a position r are R^-1 (r - point)


def rotated_coordinates(rotation):
    mask = new_mask()
    Xr, Yr, Zr = mask.__XYZ_rotate__(rotation)
    point = np.asarray(rotation["point"])
    positions = np.stack((mask.X, mask.Y, mask.Z), axis=-1).reshape(-1, 3) - point
    rotated = np.stack((Xr, Yr, Zr), axis=-1).reshape(-1, 3) - point
    return positions, rotated


@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -2, 3)])
def test_axis_is_scipy_rotvec(axis):
    from scipy.spatial.transform import Rotation

    angle = 25 * degrees
    positions, rotated = rotated_coordinates({"kind": "axis", "point": r0, "axis": np.array(axis), "angle": angle})
    unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    expected = Rotation.from_rotvec(angle * unit).inv().apply(positions)
    np.testing.assert_allclose(rotated, expected, atol=1e-9)


@pytest.mark.parametrize("angles", [(10, 20, 30), (70, -40, 15), (0, 90, 30)])
def test_euler_is_scipy_ZXZ(angles):
    """angle = (psi, phi, theta): Goldstein z-x-z, phi around z, then theta around the new x, then psi around
    the new z, as Rotation.from_euler('ZXZ', [phi, theta, psi]) (intrinsic). Note the order of the tuple."""
    from scipy.spatial.transform import Rotation

    psi, phi, theta = np.radians(angles)
    positions, rotated = rotated_coordinates({"kind": "point", "point": r0, "angle": (psi, phi, theta)})
    expected = Rotation.from_euler("ZXZ", [phi, theta, psi]).inv().apply(positions)
    np.testing.assert_allclose(rotated, expected, atol=1e-9)


def test_XY_same_direction_as_XYZ_around_z():
    """XY is a plane z of XYZ: a positive angle in XY (counterclockwise) is a positive rotation around +z."""
    xs = np.linspace(-40 * um, 40 * um, 161)
    zs = np.linspace(0, 20 * um, 5)
    angle = 30 * degrees
    plate = Diffractio("scalar", "mask", x=xs, y=xs, z=zs, wavelength=wavelength)
    plate.cube(r0=(10 * um, 0, 10 * um), size=(40 * um, 10 * um, 40 * um), refractive_index=1.5,
               rotation={"kind": "axis", "point": (10 * um, 0, 10 * um), "axis": (0, 0, 1), "angle": angle})
    square = Diffractio("scalar", "mask", x=xs, y=xs, wavelength=wavelength)
    square.square(r0=(10 * um, 0), size=(40 * um, 10 * um), angle=angle)
    inside_XYZ = plate.n[:, :, 2] != 1
    inside_XY = np.abs(square.u) > 0.5
    assert inside_XY.sum() > 100
    assert np.mean(inside_XYZ != inside_XY) < 0.002
    # counterclockwise: the end at +x moves towards +y
    y_of_right_end = square.Y[inside_XY][square.X[inside_XY].argmax()]
    assert y_of_right_end > 0
