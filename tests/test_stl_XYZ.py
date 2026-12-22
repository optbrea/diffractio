# !/usr/bin/env python3
"""Tests of Scalar_mask_XYZ.stl: masks from a closed surface (mesh) in a .stl file.

The meshes (box, sphere, cylinder) are made with pyvista and compared with the analytic masks
cube, sphere and cylinder: the same voxels except some of the border.
"""

import warnings

import numpy as np
import pytest

from diffractio import degrees, mm, um
from diffractio.diffractio import Diffractio

pv = pytest.importorskip("pyvista")

wavelength = 0.6328 * um
x = np.linspace(-50 * um, 50 * um, 96)
y = np.linspace(-40 * um, 40 * um, 80)  # not symmetric with x: a transposition of the axes would be seen
z = np.linspace(-10 * um, 90 * um, 100)


def new_mask():
    return Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)


def write_mesh(tmp_path, mesh, name):
    filename = str(tmp_path / name)
    mesh.triangulate().save(filename)
    return filename


def different_fraction(inside_a, inside_b):
    """Voxels that are inside one object and not inside the other, divided by the voxels of the object."""
    return np.sum(inside_a != inside_b) / max(np.sum(inside_b), 1)


def test_previous_objects_are_kept(tmp_path):
    """B146: stl replaced the whole refractive index, so the objects inserted before disappeared."""
    filename = write_mesh(tmp_path, pv.Sphere(radius=10, center=(20, 0, 40)), "sphere.stl")
    u = new_mask()
    u.cube(r0=(-30, -25, 10), size=(10, 10, 10), refractive_index=2.0)
    cube_voxels = np.sum(np.abs(u.n - 2.0) < 1e-12)
    u.stl(filename, refractive_index=1.5)
    assert np.sum(np.abs(u.n - 2.0) < 1e-12) == cube_voxels
    assert np.sum(np.abs(u.n - 1.5) < 1e-12) > 0


def test_complex_refractive_index(tmp_path):
    """B147: after stl, n was float64, so an absorbing object inserted later lost its imaginary part."""
    filename = write_mesh(tmp_path, pv.Sphere(radius=10, center=(20, 0, 40)), "sphere.stl")
    u = new_mask()
    u.stl(filename, refractive_index=1.5)
    assert np.iscomplexobj(u.n)
    u.cube(r0=(-30, -25, 10), size=(10, 10, 10), refractive_index=1.5 + 0.1j)
    assert np.isclose(u.n.imag.max(), 0.1)

    u = new_mask()
    inside, _ = u.stl(filename, refractive_index=1.5 + 0.01j)
    assert np.allclose(u.n[inside], 1.5 + 0.01j)


def test_returns_the_points_inside(tmp_path):
    """stl returns, as the other masks, the points inside the object (and the mesh)."""
    filename = write_mesh(tmp_path, pv.Sphere(radius=10, center=(20, 0, 40)), "sphere.stl")
    u = new_mask()
    inside, mesh = u.stl(filename, refractive_index=1.5)
    assert inside.dtype == bool and inside.shape == u.n.shape
    assert np.array_equal(inside, np.abs(u.n - 1.5) < 1e-12)
    assert isinstance(mesh, pv.DataSet)


def test_same_as_analytic_masks(tmp_path):
    """An asymmetric object (box shifted in x and sphere shifted in y) gives the voxels of cube and sphere.

    The faces of the box are not on points of the grid: there cube counts the points as inside (>=) and
    VTK as outside.
    """
    box = pv.Box(bounds=(10.3, 30.3, -5, 5, 0.3, 40.3))
    sphere = pv.Sphere(radius=10, center=(-20, 15, 50), theta_resolution=120, phi_resolution=120)
    filename = write_mesh(tmp_path, box.triangulate() + sphere, "both.stl")

    u = new_mask()
    inside, _ = u.stl(filename, refractive_index=1.5)

    reference = new_mask()
    reference.cube(r0=(20.3, 0, 20.3), size=(20, 10, 40), refractive_index=1.5)
    reference.sphere(r0=(-20, 15, 50), radius=10, refractive_index=1.5)
    assert different_fraction(inside, np.abs(reference.n - 1.5) < 1e-12) < 0.01


@pytest.mark.parametrize("margin", [5 * um, (5 * um, 5 * um)])
def test_margins_number_or_tuple(tmp_path, margin):
    """B148: Dx, Dy, Dz were declared float but only a tuple worked (5 gave TypeError)."""
    filename = write_mesh(tmp_path, pv.Box(bounds=(10, 30, -5, 5, 0, 40)), "box.stl")
    u = new_mask()
    u.stl(filename, refractive_index=1.5, Dx=margin, Dy=margin, Dz=margin)
    assert np.isclose(u.x[0], 5) and np.isclose(u.x[-1], 35)
    assert np.isclose(u.y[0], -10) and np.isclose(u.y[-1], 10)
    assert np.isclose(u.z[0], -5) and np.isclose(u.z[-1], 45)
    assert u.n.shape == (len(u.z), len(u.y), len(u.x)) == u.X.shape


def test_scale(tmp_path):
    """B149: a file in mm (as CAD programs write them) gave no voxel. scale=mm converts it to um."""
    filename = write_mesh(tmp_path, pv.Sphere(radius=0.010, center=(0, 0, 0.040)), "sphere_mm.stl")

    u = new_mask()
    with pytest.warns(UserWarning, match="scale"):
        inside, _ = u.stl(filename, refractive_index=1.5)
    assert not inside.any()

    u = new_mask()
    inside, _ = u.stl(filename, refractive_index=1.5, scale=mm)
    reference = new_mask()
    reference_inside = reference.sphere(r0=(0, 0, 40 * um), radius=10 * um, refractive_index=1.5)
    assert different_fraction(inside, reference_inside) < 0.05


def test_r0(tmp_path):
    """r0 moves the centre of the object (centre of its bounding box) to r0."""
    filename = write_mesh(tmp_path, pv.Box(bounds=(0, 20, 0, 10, 0, 40)), "box.stl")
    u = new_mask()
    inside, _ = u.stl(filename, refractive_index=1.5, r0=(-15, 10, 50))
    reference = new_mask()
    reference_inside = reference.cube(r0=(-15, 10, 50), size=(20, 10, 40), refractive_index=1.5)
    assert different_fraction(inside, reference_inside) < 0.03


@pytest.mark.parametrize(
    "rotation",
    [
        dict(kind="axis", axis=(1, 0, 0), angle=30 * degrees),
        dict(kind="axis", axis=(0, 1, 1), angle=-50 * degrees),
        dict(kind="axis", axis=(1, 0, 0), angle=30 * degrees, point=(0, 0, 30)),
        dict(kind="point", angle=(20 * degrees, 40 * degrees, 60 * degrees)),
    ],
)
def test_rotation_as_analytic_cylinder(tmp_path, rotation):
    """rotation (same dictionary as the other XYZ masks) turns the mesh as cylinder turns the cylinder."""
    r0 = (5, -5, 40)
    mesh = pv.Cylinder(center=r0, direction=(0, 0, 1), radius=8, height=40, resolution=200)
    filename = write_mesh(tmp_path, mesh, "cylinder.stl")

    u = new_mask()
    inside, _ = u.stl(filename, refractive_index=1.5, rotation=rotation)
    reference = new_mask()
    reference_inside = reference.cylinder(r0=r0, radius=8, length=40, refractive_index=1.5, rotation=rotation)
    assert reference_inside.sum() > 1000
    assert different_fraction(inside, reference_inside) < 0.1


def test_rotation_dict_is_not_modified(tmp_path):
    filename = write_mesh(tmp_path, pv.Box(bounds=(0, 20, 0, 10, 0, 40)), "box.stl")
    rotation = dict(kind="axis", axis=(1, 0, 0), angle=30 * degrees)
    new_mask().stl(filename, refractive_index=1.5, rotation=rotation)
    assert rotation == dict(kind="axis", axis=(1, 0, 0), angle=30 * degrees)


def test_object_inside_does_not_warn(tmp_path):
    filename = write_mesh(tmp_path, pv.Box(bounds=(0, 20, 0, 10, 0, 40)), "box.stl")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new_mask().stl(filename, refractive_index=1.5)
