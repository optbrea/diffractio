# !/usr/bin/env python3
"""Tests of Scalar_mask_XYZ.cad: masks from CAD solids (build123d), STEP files, meshes and STL files.

The solids are compared with the analytic masks (lens, object_by_surfaces): the same voxels except some
of the surface, where the solid is triangulated.
"""

import sys

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ

pv = pytest.importorskip("pyvista")
b3d = pytest.importorskip("build123d")

wavelength = 0.6328 * um
x = np.linspace(-50 * um, 50 * um, 96)
y = np.linspace(-45 * um, 45 * um, 86)
z = np.linspace(-5 * um, 55 * um, 80)


def new_mask():
    return Scalar_mask_XYZ(x=x, y=y, z=z, wavelength=wavelength)


def different_fraction(inside_a, inside_b):
    return np.sum(inside_a != inside_b) / max(np.sum(inside_b), 1)


def biconvex_lens(R1=100.0, R2=-100.0, thickness=25.0, aperture=40.0, z0=10.0):
    """Lens made with build123d: intersection of two spheres and a cylinder (the surfaces are exact)."""
    return (
        b3d.Pos(0, 0, z0 + R1) * b3d.Sphere(abs(R1))
        & b3d.Pos(0, 0, z0 + thickness + R2) * b3d.Sphere(abs(R2))
        & b3d.Pos(0, 0, z0 + thickness / 2) * b3d.Cylinder(aperture, 2 * thickness)
    )


def part_with_holes():
    """Box with rounded vertical edges, three holes and a spherical dimple."""
    part = b3d.Pos(0, 0, 25) * b3d.Box(60, 40, 20)
    part = b3d.fillet(part.edges().filter_by(b3d.Axis.Z), radius=8)
    for x0 in (-15, 0, 15):
        part -= b3d.Pos(x0, 0, 25) * b3d.Cylinder(4, 30)
    part -= b3d.Pos(0, 0, 37) * b3d.Sphere(12)
    return part


def test_lens_same_as_analytic_lens():
    u = new_mask()
    inside, mesh = u.cad(biconvex_lens(), refractive_index=1.5)
    reference = new_mask()
    _, reference_inside = reference.lens(
        r0=(0, 0, 10), aperture_radius=40, radii=(100, -100), thickness=25, refractive_index=1.5, mask=None
    )
    assert isinstance(mesh, pv.PolyData)
    assert different_fraction(inside, reference_inside) < 0.01
    assert np.allclose(u.n[inside], 1.5)


def test_part_after_boolean_operations_is_closed():
    """After fillets and holes some points of the seams differ by rounding errors: they are merged."""
    part = part_with_holes()
    u = new_mask()
    inside, mesh = u.cad(part, refractive_index=1.5)
    assert mesh.n_open_edges == 0
    voxel = (x[1] - x[0]) * (y[1] - y[0]) * (z[1] - z[0])
    assert abs(inside.sum() * voxel - part.volume) / part.volume < 0.02


def test_step_file(tmp_path):
    lens = biconvex_lens()
    filename = str(tmp_path / "lens.step")
    b3d.export_step(lens, filename)
    inside_step, _ = new_mask().cad(filename, refractive_index=1.5)
    inside_solid, _ = new_mask().cad(lens, refractive_index=1.5)
    assert different_fraction(inside_step, inside_solid) < 0.01


def test_stl_file_and_pyvista_mesh(tmp_path):
    """A .stl file, a pyvista mesh and stl() give the same points."""
    mesh = pv.Sphere(radius=12, center=(5, -5, 25), theta_resolution=80, phi_resolution=80)
    filename = str(tmp_path / "sphere.stl")
    mesh.save(filename)
    inside_file, _ = new_mask().cad(filename, refractive_index=1.5)
    inside_mesh, _ = new_mask().cad(mesh, refractive_index=1.5)
    inside_stl, _ = new_mask().stl(filename, refractive_index=1.5)
    assert inside_file.sum() > 1000
    assert np.array_equal(inside_file, inside_mesh)
    assert np.array_equal(inside_file, inside_stl)


def test_solid_in_mm_with_scale():
    """A solid drawn in mm (as in a CAD program) is placed in um with scale=mm."""
    box = b3d.Pos(0, 0, 0.025) * b3d.Box(0.020, 0.010, 0.030)  # mm
    inside, _ = new_mask().cad(box, refractive_index=1.5, scale=mm)
    reference_inside = new_mask().cube(r0=(0, 0, 25 * um), size=(20 * um, 10 * um, 30 * um), refractive_index=1.5)
    assert different_fraction(inside, reference_inside) < 0.1


def test_r0_and_rotation_of_a_solid():
    """r0 and rotation work as in stl: a cylinder of build123d turned as cylinder() turns."""
    rotation = {"kind": "axis", "axis": (1, 0, 0), "angle": np.pi / 6}
    solid = b3d.Cylinder(8, 30)  # centred at the origin, axis z
    inside, _ = new_mask().cad(solid, refractive_index=1.5, r0=(5, -5, 25), rotation=rotation)
    reference_inside = new_mask().cylinder(r0=(5, -5, 25), radius=8, length=30, refractive_index=1.5, rotation=rotation)
    assert different_fraction(inside, reference_inside) < 0.1


def test_tolerance():
    """A coarse tolerance gives fewer triangles; the default (1/10 of the step) is close to the analytic lens."""
    _, coarse = new_mask().cad(biconvex_lens(), refractive_index=1.5, tolerance=2.0)
    _, fine = new_mask().cad(biconvex_lens(), refractive_index=1.5, tolerance=0.001)
    assert coarse.n_cells < fine.n_cells


def zernike(xs, ys, n, m, radius):
    """Zernike polynomials with the normalization of utils_math.fZernike, also outside the aperture."""
    rho = np.sqrt(xs**2 + ys**2) / radius
    theta = np.arctan2(ys, xs)
    if (n, m) == (2, 2):
        return np.sqrt(6) * rho**2 * np.cos(2 * theta)
    if (n, m) == (3, 1):
        return np.sqrt(8) * (3 * rho**3 - 2 * rho) * np.cos(theta)
    raise ValueError((n, m))


def test_zernike_polynomials_as_fZernike():
    from diffractio.utils_math import fZernike

    X, Y = np.meshgrid(np.linspace(-28, 28, 29), np.linspace(-28, 28, 29))  # inside the aperture (radius 40)
    for n, m in ((2, 2), (3, 1)):
        assert np.allclose(zernike(X, Y, n, m, 40), fZernike(X, Y, n, m, 40))


def test_freeform_lens_same_as_object_by_surfaces():
    """A plano-convex lens with a freeform surface (sphere + astigmatism + coma) made with build123d
    (B-spline surface through points) gives the voxels of object_by_surfaces with the same surface."""
    aperture, z0, thickness, R1 = 40.0, 10.0, 25.0, 120.0
    coefficients = {(2, 2): 1.5, (3, 1): 1.0}

    def sag(xs, ys):
        r2 = xs**2 + ys**2
        s = r2 / (R1 * (1 + np.sqrt(1 - r2 / R1**2)))
        for (n, m), c in coefficients.items():
            s = s + c * zernike(xs, ys, n, m, aperture)
        return s

    grid = np.linspace(-1.1 * aperture, 1.1 * aperture, 31)
    points = [[b3d.Vector(xi, yi, z0 + sag(xi, yi)) for xi in grid] for yi in grid]
    surface = b3d.Face.make_surface_from_array_of_points(points)
    blank = b3d.Pos(0, 0, z0 + thickness / 2) * b3d.Cylinder(aperture, thickness + 30)
    # 'top' of a B-spline surface follows its normal, which depends on the order of the points: both parts are
    # kept and the lens is the one above the surface (larger z)
    parts = b3d.split(blank, bisect_by=surface, keep=b3d.Keep.BOTH)
    lens = max(parts.solids(), key=lambda solid: solid.center().Z)
    lens = b3d.split(lens, bisect_by=b3d.Plane.XY.offset(z0 + thickness), keep=b3d.Keep.BOTTOM)

    inside, _ = new_mask().cad(lens, refractive_index=1.5)

    reference = new_mask()
    conditions = ["Zrot > z0 + sag(Xrot, Yrot)", "Zrot < z0 + thickness", "Xrot**2 + Yrot**2 < aperture**2"]
    v_globals = {"sag": sag, "z0": z0, "thickness": thickness, "aperture": aperture}
    reference_inside = reference.object_by_surfaces((0, 0, z0), 1.5, conditions, v_globals=v_globals)
    assert different_fraction(inside, reference_inside) < 0.02


def test_unsupported_object():
    with pytest.raises(TypeError, match="cad"):
        new_mask().cad(3.0, refractive_index=1.5)


def test_step_without_build123d(tmp_path, monkeypatch):
    filename = str(tmp_path / "lens.step")
    b3d.export_step(biconvex_lens(), filename)
    monkeypatch.setitem(sys.modules, "build123d", None)
    with pytest.raises(ImportError, match="cad"):
        new_mask().cad(filename, refractive_index=1.5)


def test_points_far_from_the_surface_are_right():
    """B182: inside_mesh used vtkSelectEnclosedPoints (pyvista method 'cell_locator', tolerance 0), whose random
    rays can cross the edges of the triangles: about 1000 points of 2 million, far from the surface (inside the
    solid, in lines), were marked outside (holes in the mask). Now the sign of the distance to the surface
    (method 'signed_distance'): only points at less than the tolerance of the triangulation can differ."""
    block = b3d.Box(120, 80, 40)
    block = b3d.fillet(block.edges().filter_by(b3d.Axis.Z), radius=20)
    block -= b3d.Pos(0, 0, 30) * b3d.Sphere(30)
    block -= b3d.Pos(40, 0, 0) * b3d.Cylinder(10, 50)

    xb = np.linspace(-79.5 * um, 79.5 * um, 160)
    zb = np.linspace(-39.5 * um, 39.5 * um, 80)
    t = Scalar_mask_XYZ(x=xb, y=xb, z=zb, wavelength=wavelength)
    inside, _ = t.cad(block, refractive_index=1.5)

    X, Y, Z = t.X, t.Y, t.Z
    ax, ay = np.abs(X) - 40, np.abs(Y) - 20
    rounded = (np.abs(X) < 60) & (np.abs(Y) < 40) & (~((ax > 0) & (ay > 0)) | (ax**2 + ay**2 < 20**2))
    exact = rounded & (np.abs(Z) < 20) & (X**2 + Y**2 + (Z - 30) ** 2 > 30**2) & ((X - 40) ** 2 + Y**2 > 10**2)

    # distance of each point to the exact surface of the solid (smallest of its pieces)
    distance = np.minimum.reduce(
        [
            np.abs(np.sqrt(X**2 + Y**2 + (Z - 30) ** 2) - 30),
            np.abs(np.sqrt((X - 40) ** 2 + Y**2) - 10),
            np.abs(np.abs(Z) - 20),
            np.abs(np.abs(X) - 60),
            np.abs(np.abs(Y) - 40),
            np.abs(np.sqrt(np.maximum(ax, 0) ** 2 + np.maximum(ay, 0) ** 2) - 20),
        ]
    )
    wrong = inside != exact
    assert np.all(distance[wrong] < 0.05 * um), f"{wrong.sum()} wrong points, up to {distance[wrong].max():.2f} um from the surface"
