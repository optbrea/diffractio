#!/usr/bin/env python3
# ruff: noqa: N999

# ----------------------------------------------------------------------
# Name:        utils_drawing3D.py
# Purpose:     Utility functions for 3D drawing operations. Pyvista has been used for the implementation
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------

# -*- coding: utf-8 -*-


import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import pyvista
import pyvista as pv
from PIL import Image
from pyvista.core.utilities.helpers import wrap

from .config import (
    CONF_DRAWING,
    Draw_pyvista_Options,
    Draw_XYZ_Options,
    Jupyter_backend_Options,
    video_isovalue_Options,
)
from .utils_drawing import EVEN_SIZE, VIDEO_FORMATS, log_scale, normalize_draw, panels_layout
from .utils_math import grid_XYZ
from .utils_typing import NDArray

# A C++ object handed to python before its VTK module is imported binds its class name to a base
# class for the whole process: the trame backend walks the scene of drawing 'clip' and gets the
# vtkOutlineFilter of the plane widget, and later outlines fail (B134). Import every class first. Only
# pyvista >= 0.47 loads the classes lazily and has import_all; older versions import them with pyvista (B157).
_import_all = getattr(pv._vtk, "import_all", None)
if _import_all is not None:
    _import_all()

# drawings made of planes: the only ones where the phase, which is cyclic, can be drawn
PLANE_DRAWINGS = ("slices", "projections", "slider")


def load_stl(filename: str, has_draw: bool = False, verbose: bool = False) -> pv.DataSet:
    """Reads a mesh (closed surface) from a file: .stl, and also .obj, .ply, .vtk and the other formats of pyvista.

    Args:
        filename (str): name of the file.
        has_draw (bool): if True, draws the mesh.
        verbose (bool): if True, prints the bounds, the volume and the centre of the mesh.

    Returns:
        pyvista.DataSet: the mesh, with the coordinates of the file.
    """
    mesh = pv.read(filename)

    if has_draw:
        mesh.plot()

    if verbose:
        print(filename)
        print("bounds (x0, x1, y0, y1, z0, z1):", mesh.bounds)
        print("volume:", mesh.volume)
        print("center:", mesh.center)
    return mesh


CAD_EXTENSIONS = (".step", ".stp", ".brep")  # read with build123d; the other files with pyvista


def read_cad(filename: str):
    """Reads a solid or a mesh from a file.

    .step, .stp and .brep files (exact solids of CAD programs) are read with build123d (pip install
    'diffractio[cad]'); .stl, .obj, .ply, .vtk and the other formats of pyvista are read as meshes.

    Args:
        filename (str): name of the file.

    Returns:
        build123d.Shape (for .step, .stp, .brep) or pyvista.DataSet (the other files).
    """
    from .utils_common import import_optional

    extension = os.path.splitext(str(filename))[1].lower()
    if extension in CAD_EXTENSIONS:
        build123d = import_optional("build123d", "cad")
        if extension == ".brep":
            return build123d.import_brep(str(filename))
        return build123d.import_step(str(filename))
    return load_stl(str(filename))


def shape_to_mesh(shape, tolerance: float, angular_tolerance: float = 0.1) -> pv.PolyData:
    """Closed triangulated surface of a build123d solid, as a pyvista mesh (in memory, without files).

    Args:
        shape (build123d.Shape): solid, for example lens = Sphere(100) & Cylinder(40, 30).
        tolerance (float): largest distance between the triangles and the exact surface, in the units of the solid.
        angular_tolerance (float): largest angle between the normals of neighbouring triangles, in radians.

    Returns:
        pyvista.PolyData: the triangulated surface.

    Note:
        Open Cascade keeps the triangulation of a solid: a later call with a coarser tolerance gives the
        same, finer triangles.
    """
    vertices, triangles = shape.tessellate(tolerance, angular_tolerance)
    points = np.array([(v.X, v.Y, v.Z) for v in vertices], dtype=float)
    triangles = np.asarray(triangles, dtype=int).reshape(-1, 3)
    faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
    # each face of the solid is triangulated apart: the points repeated at the seams are merged. After boolean
    # operations they may differ by rounding errors, so a tiny tolerance is used (fraction of the size of the solid)
    mesh = pv.PolyData(points, faces).clean(tolerance=1e-9, absolute=False)
    # a triangle with two merged points (at a pole of a sphere) becomes a line: only the triangles are kept
    return pv.PolyData(mesh.points, mesh.faces)


def pyvista_grid(self, data: NDArray) -> pv.ImageData:
    """Grid of pyvista with the coordinates of a XYZ field.

    x, y and z of pyvista are x, y and z of the field: positions, steps and origin are the same.

    Args:
        self (Scalar_field_XYZ): field with x, y, z.
        data (np.array): values with shape (len(z), len(y), len(x)), as self.u and self.n.

    Returns:
        pv.ImageData: grid with the values in 'scalars'.
    """
    num_x, num_y, num_z = len(self.x), len(self.y), len(self.z)
    grid = pv.ImageData(
        dimensions=(num_x, num_y, num_z),
        spacing=(self.x[1] - self.x[0], self.y[1] - self.y[0], self.z[1] - self.z[0]),
        origin=(self.x[0], self.y[0], self.z[0]),
    )
    # pyvista runs x first, then y, then z: the order of the arrays (len(z), len(y), len(x)) in C order
    grid["scalars"] = np.asarray(data).reshape(num_z, num_y, num_x).ravel()
    return grid


def _display_scale(self, scale) -> tuple[float, float, float]:
    """Scale of x, y, z in the drawing.

    None or 'auto': the three axes are drawn with the same length. 'scaled' or 'equal':
    real proportions, as in the 2D drawings. (sx, sy, sz): given scales.
    """
    if scale is None or (isinstance(scale, str) and scale == "auto"):
        lengths = np.array([self.x[-1] - self.x[0], self.y[-1] - self.y[0], self.z[-1] - self.z[0]])
        return tuple(float(s) for s in lengths.max() / lengths)
    if isinstance(scale, str) and scale in ("scaled", "equal"):
        return (1.0, 1.0, 1.0)
    if isinstance(scale, str) or np.shape(scale) != (3,):
        raise ValueError(f"scale must be None, 'auto', 'scaled', 'equal' or (sx, sy, sz), not {scale!r}")
    return tuple(scale)


# sliders at the bottom (the toolbar of the 'trame' backend covers the top of the view) and
# vertical scalar bar on the right
SLIDER_POINTS = ((0.1, 0.1), (0.7, 0.1))
# colorbar of the drawings: no "scalars" title, and labels that do not overlap in the small panels
SCALAR_BAR = {"title": "", "fmt": "%.2f", "position_x": 0.2, "width": 0.6}  # last label inside
SLIDER_SCALAR_BAR = {
    **SCALAR_BAR,
    "vertical": True,
    "position_x": 0.85,
    "position_y": 0.25,
    "height": 0.6,
    "width": 0.06,
}


def _mask_surface(self):
    """Surface of the mask: border of the region where n differs from n_background."""
    inside = np.abs(np.asarray(self.n) - self.n_background) > 1e-6
    if not inside.any():
        return None
    return pyvista_grid(self, inside.astype(float)).contour([0.5], scalars="scalars")


TITLE_ACTOR = "title of the panel"  # name of its actor, one in each panel


def _add_title_3d(pl, title: str, scale, color="black", size: float = 0.07):
    """Title of the active subplot as a 3D text mesh, at the top left of the current view.

    add_text is not exported to html; meshes are. The text faces the camera of the subplot and its
    height is a fraction (size) of the height of the scene.
    """
    camera = pl.camera
    direction = np.array(camera.direction)
    up = np.array(camera.up) - direction * np.dot(camera.up, direction)
    up = up / np.linalg.norm(up)
    right = np.cross(direction, up)

    b = np.array(pl.renderer.bounds).reshape(3, 2)
    corners = np.array([[b[0, i], b[1, j], b[2, k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    horizontal, vertical = corners @ right, corners @ up
    height = size * (vertical.max() - vertical.min())

    text = pv.Text3D(title, depth=0)
    text_bounds = np.array(text.bounds).reshape(3, 2)
    # height of a capital letter: the same size for all the titles, also with letters below the line (y, p)
    letter_bounds = np.array(pv.Text3D("X", depth=0).bounds).reshape(3, 2)
    local = (text.points - [text_bounds[0, 0], letter_bounds[1, 0], 0]) * height / np.ptp(letter_bounds[1])
    # with has_grid, above the labels of the axes
    gap = 0.3 if getattr(pl.renderer, "cube_axes_actor", None) is None else 3.5
    origin = (
        horizontal.min() * right + (vertical.max() + gap * height) * up + (corners.mean(axis=0) @ direction) * direction
    )
    points = origin + local[:, :1] * right + local[:, 1:2] * up
    text.points = points / np.asarray(scale, dtype=float)  # the actors are scaled by set_scale
    actor = pl.add_mesh(text, color=color, lighting=False, name=TITLE_ACTOR)
    actor.use_bounds = False  # otherwise the grid (has_grid) would extend to the title, with wrong coordinates
    if getattr(pl.renderer, "cube_axes_actor", None) is not None:
        pl.renderer.update_bounds_axes()
    pl.reset_camera()


# direction from the centre to the camera in the 'iso' view: x up, z (the light) to the right,
# seen from the side of the exit, so the planes of 'slices' do not hide the objects
ISO_DIRECTION = np.array((0.5, 1, 0.3)) / np.linalg.norm((0.5, 1, 0.3))


# shades of the walls of the box normal to x, y and z (0: color of the background, 1: color of the text)
WALL_SHADES = (0.16, 0.05, 0.10)


def _plane_edges(plane):
    """Border of a plane (or of the planes of a MultiBlock), so that a plane of the color of the window is seen."""
    if isinstance(plane, pv.MultiBlock):
        return pv.MultiBlock([_plane_edges(block) for block in plane if block is not None and block.n_points])
    edges = plane.extract_feature_edges(
        boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False
    )
    edges.clear_data()  # only lines: without the values of the plane
    return edges


def _add_lines(pl, lines, color="gray", opacity: float = 1.0, line_width: float = 2):
    """Borders of the planes, their intersections and edges of the box. By default in gray, which is seen over the
    white and the black planes. The lines are in the same position as the planes: without the offset in depth, they
    were drawn as dots."""
    actor = pl.add_mesh(lines, color=color, opacity=opacity, line_width=line_width, lighting=False)
    actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    actor.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-2.0, -8.0)
    return actor


def _plane_intersections(bounds, center) -> pv.MultiBlock:
    """Lines where the three orthogonal planes through center cut each other, inside bounds."""
    box = np.array(bounds, dtype=float).reshape(3, 2)
    lines = pv.MultiBlock()
    for axis in range(3):
        ends = np.array((center, center), dtype=float)
        ends[:, axis] = box[axis]
        lines.append(pv.Line(*ends))
    return lines


@contextmanager
def _allow_empty_mesh(pl):
    """Inside this context, add_mesh of pl accepts a mesh without points."""
    allow_empty = pl.theme.allow_empty_mesh
    pl.theme.allow_empty_mesh = True
    try:
        yield
    finally:
        pl.theme.allow_empty_mesh = allow_empty


def _plane_contours(mask_surface, center) -> pv.MultiBlock:
    """Borders of the objects in the three orthogonal planes through center (x, y, z)."""
    return pv.MultiBlock([mask_surface.slice(normal=normal, origin=center) for normal in "xyz"])


def _add_contours(pl, contours, color):
    """Lines of _plane_contours: with the surface alone, which is transparent, the objects were hardly seen."""
    for contour in contours:
        with _allow_empty_mesh(pl):  # the plane may not cut the objects
            _add_lines(pl, contour, color=color, line_width=3)


def _add_box(pl, bounds, background_color, text_color, wall_shades=None):
    """Edges of the box of the field, and its walls behind the drawing, softly shaded: a different gray for the
    walls normal to x, y and z, between the color of the background and that of the text.

    wall_shades (float | tuple | None): gray of the walls normal to x, y and z, from 0 (color of the background) to 1
        (color of the text); a number: the same for the three; None: WALL_SHADES.

    The walls look inwards and are not drawn from behind, so only the ones at the back are seen for any camera.
    """
    shades = np.asarray(WALL_SHADES if wall_shades is None else wall_shades, dtype=float)
    if shades.shape not in ((), (3,)) or not np.all((shades >= 0) & (shades <= 1)):
        raise ValueError(f"wall_shades must be a number or three (x, y, z) between 0 and 1, not {wall_shades!r}")
    background, text = pv.Color(background_color), pv.Color(text_color)
    box = np.array(bounds, dtype=float).reshape(3, 2)
    center = box.mean(axis=1)
    for axis, shade in enumerate(np.broadcast_to(shades, 3)):
        color = (1 - shade) * np.array(background.float_rgb) + shade * np.array(text.float_rgb)
        for position in box[axis]:
            corners = np.empty((4, 3))
            corners[:, axis] = position
            u, v = [i for i in range(3) if i != axis]
            corners[:, u] = box[u][[0, 1, 1, 0]]
            corners[:, v] = box[v][[0, 0, 1, 1]]
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[1])
            if normal @ (center - corners.mean(axis=0)) < 0:
                corners = corners[::-1]
            wall = pv.PolyData(corners, faces=[4, 0, 1, 2, 3])
            pl.add_mesh(wall, color=color, lighting=False, culling="back", show_scalar_bar=False)
    _add_lines(pl, pv.Box(bounds=tuple(box.ravel())).outline(), color=text_color, opacity=0.6)


def _light_planes(color, background_color) -> bool:
    """True if planes with this color are hardly seen over the window: then the walls of the box are drawn behind."""
    color, background = np.array(pv.Color(color).float_rgb), np.array(pv.Color(background_color).float_rgb)
    return bool(np.abs(color - background).max() < 0.1)


def _view_isometric(pl):
    """Oblique camera on the scaled bounds of the renderer, with the criterion of optics: the
    light comes from the left and goes to the right (z to the right) and x is up, as in the XZ
    drawings.

    camera_position = 'iso' of pyvista does not take into account set_scale, and for boxes much
    longer in z than in x, y (usual in diffractio) it looks along z.
    """
    bounds = np.array(pl.renderer.bounds).reshape(3, 2)
    center = bounds.mean(axis=1)
    diagonal = np.linalg.norm(bounds[:, 1] - bounds[:, 0])
    pl.camera.focal_point = center
    pl.camera.position = center + diagonal * ISO_DIRECTION
    pl.camera.up = (1, 0, 0)


def _isovalue_gif(grid, filename: str, opacity, cmap):
    """Saves a gif with isovalue surfaces of the grid, from low to high values and back."""
    data_max = grid["scalars"].max()
    values = np.linspace(0.05 * data_max, data_max, num=25)
    surfaces = [grid.contour([v]) for v in values]
    surface = surfaces[0].copy()

    plotter = pv.Plotter(off_screen=True)
    plotter.open_gif(filename)
    plotter.add_mesh(surface, opacity=opacity, cmap=cmap, clim=grid.get_data_range(), show_scalar_bar=False)
    plotter.add_mesh(grid.outline_corners(), color="r")
    plotter.show(auto_close=False)

    for surf in surfaces + surfaces[::-1]:
        surface.copy_from(surf)
        plotter.write_frame()
    plotter.close()


def _dilate(mask: NDArray) -> NDArray:
    """Points of a 3D bool array with True in themselves or in one of their 6 neighbours."""
    out = mask.copy()
    for axis in range(mask.ndim):
        out[(slice(None),) * axis + (slice(1, None),)] |= mask[(slice(None),) * axis + (slice(None, -1),)]
        out[(slice(None),) * axis + (slice(None, -1),)] |= mask[(slice(None),) * axis + (slice(1, None),)]
    return out


def _with_other_neighbour(mask: NDArray) -> NDArray:
    """Points of a 3D bool array with one of their 6 neighbours of the other value."""
    return _dilate(mask) & _dilate(~mask)


def inside_mesh(self, mesh, check_surface: bool = True) -> NDArray:
    """Points of the grid of a XYZ field that are inside a closed surface (mesh).

    The x, y, z coordinates of the mesh are the x, y, z of the field.

    Args:
        self (Scalar_field_XYZ): field with x, y, z.
        mesh (pyvista.DataSet): closed surface.
        check_surface (bool): check that the surface is closed and manifold. Default True.

    Returns:
        np.array of bool, shape (len(z), len(y), len(x)) as self.n: True inside the surface.

    See Also:
        pyvista.DataSetFilters.compute_implicit_distance (vtkImplicitPolyDataDistance)
    """
    mesh = wrap(mesh)

    # check and pre-process input mesh
    # filter preserves topology; extract_geometry is deprecated in pyvista 0.49
    try:
        surface = mesh.extract_surface(algorithm=None)
    except TypeError:  # pyvista < 0.49
        surface = mesh.extract_geometry()
    if not surface.faces.size:
        # we have a point cloud or an empty mesh
        raise ValueError("Input mesh must have faces for voxelization.")
    if not surface.is_all_triangles:
        # reduce chance for artifacts, see gh-1743; the data of the cells would not be valid after triangulating
        surface.clear_data()
        surface.triangulate(inplace=True)

    if check_surface and (surface.n_open_edges > 0 or not surface.is_manifold):
        raise RuntimeError("inside_mesh: the surface is not closed (it has open edges) or it is not manifold.")

    # grid with the coordinates of the field: pyvista runs x first, then y, then z
    voi = pyvista.RectilinearGrid(self.x, self.y, self.z)
    shape = (len(self.z), len(self.y), len(self.x))

    # 1. fast: vtkSelectEnclosedPoints (rays). A ray through an edge of the triangles gives a wrong count, so some
    # points far from the surface, alone or in lines, were wrong (B182)
    if hasattr(voi, "select_interior_points"):  # pyvista >= 0.47
        selection = voi.select_interior_points(
            surface, method="cell_locator", check_surface=False, locator_tolerance=0.0
        )
        selected = selection.point_data["selected_points"]
    else:
        selection = voi.select_enclosed_points(surface, tolerance=0.0, check_surface=False)
        selected = selection.point_data["SelectedPoints"]
    inside = np.asarray(selected).astype(bool).reshape(shape)

    # 2. exact: sign of the distance to the surface (negative inside), only at the points with a neighbour of the
    # other value (the surface and the wrong points), and again at the neighbours of the points that change, until
    # none changes. The points on the surface (a plane face on a plane of the grid) are inside, as in the analytic
    # masks (<=).
    size = np.linalg.norm(np.asarray(surface.bounds[1::2]) - np.asarray(surface.bounds[0::2]))
    checked = np.zeros(shape, dtype=bool)
    candidates = _with_other_neighbour(inside)
    while candidates.any():
        index = np.nonzero(candidates)
        points = np.column_stack((self.x[index[2]], self.y[index[1]], self.z[index[0]]))
        distance = pyvista.PolyData(points).compute_implicit_distance(surface).point_data["implicit_distance"]
        new = np.asarray(distance) <= 1e-9 * size
        changed = np.zeros(shape, dtype=bool)
        changed[index] = new != inside[index]
        inside[index] = new
        checked[index] = True
        candidates = _dilate(changed) & ~checked

    return inside


def voxelize_volume_diffractio(self, mesh, refractive_index, check_surface=True):
    """Voxelize mesh into the refractive index of a XYZ mask.

    Points of the grid (x, y, z) inside the mesh get refractive_index; the others keep their value, so the
    objects inserted before are kept (B146). The x, y, z coordinates of the mesh are the x, y, z of the mask.

    Args:
        self (Scalar_mask_XYZ): mask with x, y, z.
        mesh (pyvista.DataSet): mesh to voxelize.
        refractive_index (float, complex): refractive index inside the mesh.
        check_surface (bool): check that the surface is closed and manifold. Default True.

    Returns:
        self (Scalar_mask_XYZ): mask with the new refractive index.
        voi (pyvista.RectilinearGrid): grid with 'InsideMesh' in its cells.

    See Also:
        inside_mesh, pyvista.voxelize
    """
    inside = inside_mesh(self, mesh, check_surface)
    self.n[inside] = refractive_index

    # cells within the mesh get refractive_index
    voi = pyvista.RectilinearGrid(self.x, self.y, self.z)
    points = np.argwhere(inside.ravel())
    voi["InsideMesh"] = self.n_background * np.ones(voi.n_cells)
    if len(points):
        cell_ids = np.unique(voi.extract_points(points)["vtkOriginalCellIds"])
        voi["InsideMesh"][cell_ids] = np.real(refractive_index)

    return self, voi


def _slice_center(self, slice_center, data) -> tuple:
    """Position (x, y, z) of the planes: None, centre of the field; 'max', maximum of data; or (x, y, z)."""
    if slice_center is None:
        return ((self.x[-1] + self.x[0]) / 2, (self.y[-1] + self.y[0]) / 2, (self.z[-1] + self.z[0]) / 2)
    if isinstance(slice_center, str) and slice_center == "max":
        iz, iy, ix = np.unravel_index(np.argmax(data), np.shape(data))
        return (self.x[ix], self.y[iy], self.z[iz])
    return tuple(slice_center)


def draw(
    self,
    kind: Draw_XYZ_Options = "intensity",
    drawing: Draw_pyvista_Options = "volume",
    has_grid: bool = False,
    filename: str = "",
    logarithm: float = 0.0,
    jupyter_backend: Jupyter_backend_Options | None = None,
    **kwargs,
):
    """Draws the intensity or the refractive index of a XYZ field with pyvista.

    x, y and z of the drawing are x, y and z of the field.

    Args:
        kind (str, optional): "intensity", "amplitude", "phase" or "refractive_index". The phase
            is drawn in degrees, with a cyclic colormap, and gray (CONF_DRAWING['color_no_light']) where the intensity
            is below percentage_intensity of its maximum; only in 'slices', 'projections'
            and 'slider' (-180 and 180 are the same phase, so volumes and isosurfaces have no
            sense). Defaults to 'intensity'.
        drawing (str, optional): 'volume', 'clip', 'slices', 'projections' (planes XY, ZY and ZX
            through the centre, and the three of them in 3D), 'slider' (plane moved with a
            slider, normal to the axis given by normal), 'isovalue' (isosurface with a slider for
            the value) or 'video_isovalue' (gif in filename). Defaults to 'volume'.
            The sliders need an interactive window or the 'trame' backend with the kernel running.
        has_grid (bool, optional): add grid. Defaults to False.
        filename (str, optional): saves images: html, png or svg. Defaults to ''.
        logarithm (float): decades of the logarithmic scale of the intensity (see utils_drawing.log_scale).
        jupyter_backend (str, optional): in a notebook, None: pyvista default (see
            pv.set_jupyter_backend); 'static': png; 'html': interactive, kept when the notebook
            is saved; 'trame': interactive, needs the kernel running; 'window': separate vtk
            window, as in a .py, and the cell waits until it is closed; 'none': not shown.
            Defaults to None.
        **kwargs: percentage_intensity (phase: fraction of the maximum intensity below which the
            phase is not shown; None: CONF_DRAWING['percentage_intensity']), opacity ('sigmoid'), cmap, background_color, camera_position ('iso'),
            scale (None or 'auto': same length of the three axes; 'scaled' or 'equal': real proportions;
            or (sx, sy, sz)), slice_center (position (x, y, z) of the planes of 'slices' and
            'projections', and initial position of 'slider'; None: centre of the field; 'max':
            position of the maximum), normal ('x', 'y' or 'z': plane of 'slider'; 'z'),
            isovalue (initial value of 'isovalue'; middle of the range), opacity of 'isovalue'
            (number between 0 and 1),
            sliders (True: in 'projections', a slider in each plane to move it; False),
            draw_borders (True: surface of the mask, where n differs from n_background; lines in
            the planes of 'projections'), border_color ('deepskyblue'), off_screen (True: no
            window), show (False: the drawing is built and saved, but not shown), colorbar (False: without
            colorbars), draw_box (box of the field with shaded walls; None: always in 'volume', 'clip', 'slider' and
            'isovalue', and in 'slices' and 'projections' only if the planes have the color of the window, as in the
            refractive index; True or False: with or without it),
            wall_shades (gray of the walls normal to x, y, z, from 0, the background, to 1: (0.16, 0.05, 0.10)).

    Returns:
        pyvista.Plotter
    """

    opacity = kwargs.get("opacity", "sigmoid")
    background_color = kwargs.get("background_color", (1.0, 1.0, 1.0))
    camera_position = kwargs.get("camera_position", "iso")
    scale = _display_scale(self, kwargs.get("scale", None))
    off_screen = kwargs.get("off_screen", None)  # None: pyvista default
    # in a notebook pyvista creates the plotter off screen: a window is only possible from here
    notebook = False if jupyter_backend == "window" else None  # None: pyvista default
    border_color = kwargs.get("border_color", "deepskyblue")
    mask_surface = _mask_surface(self) if kwargs.get("draw_borders", False) else None

    def add_borders(pl, normal=None, origin=None):
        """Surface of the mask, or its cut with a plane (lines) in the flat panels."""
        if mask_surface is None:
            return
        if normal is None:
            pl.add_mesh(mask_surface, color=border_color, opacity=0.3)
        else:
            lines = mask_surface.slice(normal=normal, origin=origin)
            if lines.n_points > 0:
                pl.add_mesh(lines, color=border_color, line_width=2)

    clim = None  # None: range of the data
    nan_color = CONF_DRAWING["color_no_light"]  # phase: pixels without light
    data_center = None  # data for slice_center='max'; None: data
    if kind == "intensity":
        intensity = self.intensity()
        intensity = intensity / intensity.max()
        data = normalize_draw(intensity, logarithm)
        cmap = kwargs.get("cmap", "gist_heat")

    elif kind == "amplitude":
        amplitude = np.abs(self.u)
        amplitude = amplitude / amplitude.max()
        data = normalize_draw(amplitude, logarithm)
        cmap = kwargs.get("cmap", CONF_DRAWING["color_amplitude"])

    elif kind == "phase":
        if drawing not in PLANE_DRAWINGS:
            raise ValueError(
                f"the phase is drawn only in planes ('slices', 'projections' or 'slider'), not in {drawing!r}: "
                "it is cyclic (-180 and 180 are the same), so volumes and isosurfaces have no sense"
            )
        # as in the XY and XZ drawings: no phase where the intensity is below this fraction of the maximum
        percentage_intensity = kwargs.get("percentage_intensity", None)
        if percentage_intensity is None:
            percentage_intensity = CONF_DRAWING["percentage_intensity"]
        intensity = self.intensity()
        data = np.angle(self.u) * 180 / np.pi
        data[intensity < percentage_intensity * intensity.max()] = np.nan  # no light: CONF_DRAWING["color_no_light"]
        cmap = kwargs.get("cmap", CONF_DRAWING["color_phase"])
        clim = (-180.0, 180.0)
        data_center = intensity

    elif kind == "refractive_index":
        data = np.abs(self.n)
        cmap = kwargs.get("cmap", CONF_DRAWING["color_n"])

    else:
        raise ValueError(f"kind must be 'intensity', 'amplitude', 'phase' or 'refractive_index', not {kind!r}")

    # 3D planes without light, for all the kinds: the color is the value (with light, the planes facing away were
    # gray). The background n = 1 of the refractive index is white in its colormap, the color of the window (B158):
    # a thin border shows each plane.
    plane_options = {"lighting": False}

    # text and grid in black over light backgrounds, in white over dark ones
    text_color = "black" if np.mean(pv.Color(background_color).float_rgb) > 0.5 else "white"

    grid = pyvista_grid(self, data)
    bounds = (self.x[0], self.x[-1], self.y[0], self.y[-1], self.z[0], self.z[-1])

    center = _slice_center(self, kwargs.get("slice_center", None), data if data_center is None else data_center)

    def planes_need_box() -> bool:
        """By default, 'slices' and 'projections' have box if most of the field has the color of the window."""
        has_box = kwargs.get("draw_box", None)
        if has_box is not None:
            return has_box
        if kind == "phase":  # gray without light: seen over the window, and not over the gray walls
            return False
        low, high = clim if clim is not None else (np.nanmin(data), np.nanmax(data))
        level = (np.nanmedian(data) - low) / (high - low) if high > low else 0.0
        return _light_planes(plt.get_cmap(cmap)(float(level))[:3], background_color)

    def add_box(pl):
        if kwargs.get("draw_box", None) is not False:
            _add_box(pl, bounds, background_color, text_color, kwargs.get("wall_shades"))

    def set_view(pl, camera, ranges=bounds, parallel=False):
        pl.set_scale(*scale, reset_camera=False)
        if has_grid is True:
            # labels with the real coordinates, also when the axes are scaled
            pl.show_grid(axes_ranges=list(ranges), xtitle="x (um)", ytitle="y (um)", ztitle="z (um)", color=text_color)
        if camera == "iso":
            _view_isometric(pl)
        else:
            pl.camera_position = camera
        if parallel:
            pl.enable_parallel_projection()
        pl.reset_camera()

    if drawing == "volume":
        pl = pv.Plotter(off_screen=off_screen, notebook=notebook)
        add_box(pl)
        pl.add_volume(grid, cmap=cmap, opacity=opacity, shade=False, scalar_bar_args=SCALAR_BAR)
        add_borders(pl)
        set_view(pl, camera_position)

    elif drawing == "clip":
        pl = pv.Plotter(off_screen=off_screen, notebook=notebook)
        add_box(pl)
        pl.add_volume_clip_plane(grid, normal="z", opacity=opacity, cmap=cmap, scalar_bar_args=SCALAR_BAR)
        add_borders(pl)
        set_view(pl, camera_position)

    elif drawing == "slices":
        pl = pv.Plotter(off_screen=off_screen, notebook=notebook)
        slices = grid.slice_orthogonal(x=center[0], y=center[1], z=center[2])
        if planes_need_box():
            add_box(pl)
        pl.add_mesh(slices, cmap=cmap, clim=clim, nan_color=nan_color, scalar_bar_args=SCALAR_BAR, **plane_options)
        _add_lines(pl, _plane_edges(slices))
        _add_lines(pl, _plane_intersections(bounds, center), opacity=0.4, line_width=1)
        add_borders(pl)
        if mask_surface is not None:
            _add_contours(pl, _plane_contours(mask_surface, center), border_color)
        set_view(pl, camera_position)

    elif drawing == "projections":
        pl = pv.Plotter(shape=(2, 2), off_screen=off_screen, notebook=notebook)
        if clim is None:
            clim = (float(np.min(data)), float(np.max(data)))
        position = list(center)
        # planes of the flat panels and of the 3D panel, and borders of the flat panels
        planes = {normal: grid.slice(normal=normal, origin=position) for normal in "xyz"}
        planes_3D = {normal: grid.slice(normal=normal, origin=position) for normal in "xyz"}
        edges_3D = {normal: _plane_edges(plane) for normal, plane in planes_3D.items()}
        intersections = _plane_intersections(bounds, position)
        edges = {normal: _plane_edges(plane) for normal, plane in planes.items()}  # of the flat panels
        borders = {
            normal: (mask_surface.slice(normal=normal, origin=position) if mask_surface is not None else None)
            for normal in "xyz"
        }

        panels = (
            ((0, 0), "XY", "z", "xy"),
            ((0, 1), "ZY", "x", "zy"),
            ((1, 0), "ZX", "y", "zx"),
            ((1, 1), "XYZ", None, "iso"),
        )
        for (row, column), title, normal, camera in panels:
            pl.subplot(row, column)
            if normal is None:
                if planes_need_box():
                    add_box(pl)
                for normal_3D, plane in planes_3D.items():
                    pl.add_mesh(
                        plane,
                        cmap=cmap,
                        clim=clim,
                        nan_color=nan_color,
                        scalar_bar_args=SLIDER_SCALAR_BAR,  # vertical: the panel is wider than the drawing
                        **plane_options,
                    )
                    _add_lines(pl, edges_3D[normal_3D])
                _add_lines(pl, intersections, opacity=0.4, line_width=1)
                add_borders(pl)
                if mask_surface is not None:
                    _add_contours(pl, borders.values(), border_color)
                set_view(pl, camera, bounds)
            else:
                pl.add_mesh(
                    planes[normal], cmap=cmap, clim=clim, nan_color=nan_color, lighting=False, show_scalar_bar=False
                )
                _add_lines(pl, edges[normal])
                if borders[normal] is not None:
                    with _allow_empty_mesh(pl):  # the plane may not cut the mask
                        pl.add_mesh(borders[normal], color=border_color, line_width=2)
                set_view(pl, camera, planes[normal].bounds, parallel=True)
            _add_title_3d(pl, title, scale, color=text_color)

        if kwargs.get("sliders", False) is True:

            def move_planes(value, normal):
                axis = "xyz".index(normal)
                coordinates = (self.x, self.y, self.z)[axis]
                # slightly inside the box: a cut just at its border may be empty
                margin = 1e-6 * (coordinates[-1] - coordinates[0])
                position[axis] = min(max(value, coordinates[0] + margin), coordinates[-1] - margin)
                planes[normal].copy_from(grid.slice(normal=normal, origin=position))
                planes_3D[normal].copy_from(grid.slice(normal=normal, origin=position))
                edges_3D[normal].copy_from(_plane_edges(planes_3D[normal]))
                edges[normal].copy_from(_plane_edges(planes[normal]))
                for line, moved in zip(intersections, _plane_intersections(bounds, position)):
                    line.copy_from(moved)
                if borders[normal] is not None:
                    borders[normal].copy_from(mask_surface.slice(normal=normal, origin=position))
                # the plane has moved in depth: otherwise it may be out of the clipping range of
                # the camera and disappear
                for renderer in pl.renderers:
                    renderer.reset_camera_clipping_range()

            # x in the panel ZY, y in ZX and z in XY: the slider moves the plane of its panel
            panel_of = {normal: panel for panel, _, normal, _ in panels}
            _add_panel_sliders(
                pl,
                (self.x, self.y, self.z),
                position,
                lambda axis, value: move_planes(value, "xyz"[axis]),
                [panel_of[normal] for normal in "xyz"],
                text_color,
            )

    elif drawing == "slider":
        normal = kwargs.get("normal", "z")
        axis = "xyz".index(normal)
        coordinates = (self.x, self.y, self.z)[axis]
        if clim is None:
            clim = (float(np.min(data)), float(np.max(data)))

        pl = pv.Plotter(off_screen=off_screen, notebook=notebook)
        add_box(pl)
        plane = grid.slice(normal=normal, origin=center)
        edges = _plane_edges(plane)
        _add_lines(pl, edges)  # before the plane: the plane is the last mesh (pl.mesh)
        pl.add_mesh(
            plane, cmap=cmap, clim=clim, nan_color=nan_color, scalar_bar_args=SLIDER_SCALAR_BAR, **plane_options
        )
        add_borders(pl)

        def move_plane(value):
            origin = list(center)
            # slightly inside the box: a cut just at its border may be empty
            margin = 1e-6 * (coordinates[-1] - coordinates[0])
            origin[axis] = min(max(value, coordinates[0] + margin), coordinates[-1] - margin)
            plane.copy_from(grid.slice(normal=normal, origin=origin))
            edges.copy_from(_plane_edges(plane))
            pl.renderer.reset_camera_clipping_range()

        pl.add_slider_widget(
            move_plane,
            [coordinates[0], coordinates[-1]],
            value=center[axis],
            title=f"{normal} (um)",
            fmt="%.1f",
            color=text_color,
            pointa=SLIDER_POINTS[0],
            pointb=SLIDER_POINTS[1],
            style="modern",
            interaction_event="always",
        )  # while dragging, not only on release
        set_view(pl, camera_position)

    elif drawing == "isovalue":
        # own slider: add_mesh_isovalue of pyvista only updates when the slider is released
        value_range = (float(np.min(data)), float(np.max(data)))
        value = kwargs.get("isovalue", (value_range[0] + value_range[1]) / 2)
        surface_opacity = opacity if isinstance(opacity, (int, float)) else 1.0

        pl = pv.Plotter(off_screen=off_screen, notebook=notebook)
        add_box(pl)
        surface = grid.contour([value], scalars="scalars")
        pl.add_mesh(surface, cmap=cmap, clim=value_range, opacity=surface_opacity, scalar_bar_args=SLIDER_SCALAR_BAR)
        add_borders(pl)

        def change_isovalue(value):
            surface.copy_from(grid.contour([value], scalars="scalars"))

        pl.add_slider_widget(
            change_isovalue,
            value_range,
            value=value,
            title="isovalue",
            fmt="%.2f",
            color=text_color,
            pointa=SLIDER_POINTS[0],
            pointb=SLIDER_POINTS[1],
            style="modern",
            interaction_event="always",
        )
        set_view(pl, camera_position)

    elif drawing == "video_isovalue":
        _isovalue_gif(grid, filename, opacity, cmap)
        return None

    else:
        raise ValueError(
            "drawing must be 'volume', 'clip', 'slices', 'projections', 'slider', "
            f"'isovalue' or 'video_isovalue', not {drawing!r}"
        )

    pl.set_background(background_color, all_renderers=True)
    return _save_and_show(pl, filename, kwargs.get("show", True), jupyter_backend, kwargs.get("colorbar", True))


def _slider_widgets(pl) -> list:
    """Sliders of the plotter, in any version of pyvista."""
    widgets = getattr(getattr(pl, "widgets", None), "slider_widgets", None)
    return getattr(pl, "slider_widgets", []) if widgets is None else widgets


def _reserved_margins(pl, renderer) -> tuple[float, float, float, float]:
    """Fractions of the panel (left, right, bottom, top) taken by its colorbars and sliders."""
    left, right, bottom, top = 0.0, 0.0, 0.0, 0.0
    for actor in renderer.actors.values():
        if actor.IsA("vtkScalarBarActor") and actor.GetVisibility():
            (x, y), height = actor.GetPosition(), actor.GetPosition2()[1]
            if actor.GetOrientation() == 0 and y < 0.5:  # horizontal, below: with the labels above it
                bottom = max(bottom, y + height + 0.06)
            elif actor.GetOrientation() == 1 and x > 0.5:  # vertical, at the right: with the labels at its right
                right = max(right, 1 - x + 0.04)
    for widget in _slider_widgets(pl):
        if widget.GetCurrentRenderer() is not renderer:
            continue
        representation = widget.GetRepresentation()
        # 'normalized display' of the slider is relative to its renderer: the panel. With its title and value
        y = representation.GetPoint1Coordinate().GetValue()[1]
        _, low, _, high = renderer.GetViewport()  # y is a fraction of the window: here, of the panel
        if y / (high - low) > 0.8:  # beside the title of the panel, which already has its place
            continue
        if y < 0.5:
            bottom = max(bottom, y + 0.12)
        else:
            top = max(top, 1 - y + 0.12)
    return left, right, bottom, top


def _prop_corners(prop, bounds) -> list:
    """Corners of the box of an object of the scene; for several planes together (MultiBlock), those of each one:
    three crossed planes take much less of the window than the box that contains them."""
    boxes = [np.array(bounds)]
    dataset = getattr(getattr(prop, "mapper", None), "dataset", None)
    if isinstance(dataset, pv.MultiBlock):
        total = np.array(dataset.bounds).reshape(3, 2)
        drawn = np.array(bounds).reshape(3, 2)  # scaled by set_scale
        size = np.ptp(total, axis=1)
        factor = np.ptp(drawn, axis=1) / np.where(size > 0, size, 1.0)
        boxes = [
            (drawn[:, :1] + (np.array(block.bounds).reshape(3, 2) - total[:, :1]) * factor[:, None]).ravel()
            for block in dataset
            if block is not None and block.n_points
        ]
    return [(x, y, z) for box in boxes for x in box[:2] for y in box[2:4] for z in box[4:]]


def _shared_margins(pl, renderer) -> tuple[float, float, float, float]:
    """_reserved_margins, the largest ones of the panels with the same camera: the view is common to all of them."""
    camera = renderer.GetActiveCamera()
    linked = [other for other in pl.renderers if other.GetActiveCamera() is camera]
    return tuple(max(values) for values in zip(*(_reserved_margins(pl, other) for other in linked)))


def _add_panel_sliders(pl, coordinates, center, move_plane, panels, text_color):
    """Three sliders, x, y and z, for the planes of all the panels: one in each of the first three panels, at the
    right of its title, where they do not take place from the drawing.

    Args:
        coordinates (tuple): arrays x, y, z.
        center (tuple): initial position of the planes.
        move_plane (function): move_plane(axis, position), called while a slider is dragged.
        panels (list): (row, column) of the three panels.
        text_color: color of the texts.
    """
    for axis, (name, panel) in enumerate(zip("xyz", panels)):
        low, high = float(coordinates[axis][0]), float(coordinates[axis][-1])
        margin = 1e-6 * (high - low)  # slightly inside the box: a cut just at its border may be empty

        def move(value, axis=axis, low=low + margin, high=high - margin):
            move_plane(axis, min(max(value, low), high))

        pl.subplot(*panel)
        pl.add_slider_widget(
            move,
            [low, high],
            value=float(center[axis]),
            title="",  # it would be below, over the drawing: the name is in the value
            fmt=f"{name} = %.1f um",
            color=text_color,
            pointa=(0.35, 0.92),
            pointb=(0.95, 0.92),
            slider_width=0.03,
            tube_width=0.02,
            style="modern",
            interaction_event="always",
        )


def _fit_view(pl, fill: float = 0.92):
    """Camera of each panel moved and zoomed so that what is drawn (objects, planes, grid and title) takes the
    fraction fill of the free part of the panel (without colorbars and sliders). reset_camera of pyvista uses the
    bounding sphere and leaves a wide margin: the drawings looked small."""
    for renderer in pl.renderers:
        # corners of each object, not of the box of all: in oblique views that box is much larger than the drawing
        corners = []
        props = renderer.GetViewProps()
        props.InitTraversal()
        for _ in range(props.GetNumberOfItems()):
            prop = props.GetNextProp()
            bounds = prop.GetBounds() if prop.IsA("vtkProp3D") and prop.GetVisibility() else None
            if bounds is None or bounds[0] > bounds[1]:
                continue
            corners.extend(_prop_corners(prop, bounds))
        if not corners:  # nothing visible
            continue
        # the labels of the axes (has_grid) are around the box, and their size is not known here
        panel_fill = 0.75 * fill if getattr(renderer, "cube_axes_actor", None) is not None else fill
        left, right, bottom, top = _shared_margins(pl, renderer)
        target_x, target_y = (-1 + 2 * left, 1 - 2 * right), (-1 + 2 * bottom, 1 - 2 * top)
        camera = renderer.GetActiveCamera()
        renderer.ComputeAspect()
        width, height = renderer.GetSize()
        aspect = width / height if height else 1.0

        def view_box():
            points = []
            for corner in corners:
                renderer.SetWorldPoint(*corner, 1.0)
                renderer.WorldToView()
                points.append(renderer.GetViewPoint()[:2])
            points = np.array(points)
            return points.min(axis=0), points.max(axis=0)

        for _ in range(3):  # with perspective, the zoom changes a little the box: a few iterations
            low, high = view_box()
            size = np.maximum(high - low, 1e-12)
            camera.Zoom(panel_fill * min(np.ptp(target_x) / size[0], np.ptp(target_y) / size[1]))
            low, high = view_box()
            shift = np.array((np.mean(target_x), np.mean(target_y))) - (low + high) / 2
            if camera.GetParallelProjection():
                half_height = camera.GetParallelScale()
            else:
                half_height = camera.GetDistance() * np.tan(np.radians(camera.GetViewAngle()) / 2)
            direction = np.array(camera.GetDirectionOfProjection())
            up = np.array(camera.GetViewUp())
            up = up - (up @ direction) * direction
            up /= np.linalg.norm(up)
            right_vector = np.cross(direction, up)
            move = -(shift[0] * half_height * aspect * right_vector + shift[1] * half_height * up)
            camera.SetPosition(*(np.array(camera.GetPosition()) + move))
            camera.SetFocalPoint(*(np.array(camera.GetFocalPoint()) + move))
        renderer.ResetCameraClippingRange()


def _sliders_after_titles(pl):
    """The sliders beside the titles (_add_panel_sliders) start after them: in a tall and narrow plane the title is
    near the centre of the panel. To be used when the view is already fitted."""
    for widget in _slider_widgets(pl):
        renderer = widget.GetCurrentRenderer()
        title = renderer.actors.get(TITLE_ACTOR) if renderer is not None else None
        start = widget.GetRepresentation().GetPoint1Coordinate()
        end = widget.GetRepresentation().GetPoint2Coordinate().GetValue()[0]
        x, y, _ = start.GetValue()
        x0, y0, x1, y1 = renderer.GetViewport() if renderer is not None else (0, 0, 1, 1)
        if title is None or y / (y1 - y0) <= 0.8:
            continue
        corners = []
        for corner in _prop_corners(title, title.GetBounds()):
            renderer.SetWorldPoint(*corner, 1.0)
            renderer.WorldToView()
            corners.append(renderer.GetViewPoint()[:2])
        right, top = (np.max(corners, axis=0) + 1) / 2  # fractions of the panel
        if top > y / (y1 - y0) - 0.03:  # at the height of the slider, not below it
            start.SetValue(min(max(x, (right + 0.04) * (x1 - x0)), end - 0.2 * (x1 - x0)), y)
            widget.GetRepresentation().Modified()  # otherwise it is drawn at the previous position


def _save_and_show(pl, filename: str, show: bool, jupyter_backend, colorbar: bool = True):
    """Saves the drawing (html, png or svg, by the extension of filename) and shows it (unless show is False).

    colorbar (bool): if False, the colorbars (scalar bars) are removed. The 3D drawings have only True or False:
    the orientation of their colorbars is fixed. B153
    """
    if colorbar is not True and colorbar is not False and colorbar is not None:
        raise ValueError(f"colorbar of the 3D drawings must be True or False, not {colorbar!r}")
    if not colorbar:
        for title in list(pl.scalar_bars.keys()):
            pl.remove_scalar_bar(title)
    for bar in pl.scalar_bars.values():  # seen over the background
        light = np.mean(pl.background_color.float_rgb) > 0.5
        for text in (bar.GetLabelTextProperty(), bar.GetTitleTextProperty()):
            text.SetColor((0.0, 0.0, 0.0) if light else (1.0, 1.0, 1.0))
    _fit_view(pl)
    _sliders_after_titles(pl)
    if filename[-4:] == "html":
        # pyvista >= 0.49: plotter.trame.export_html (Plotter.export_html is deprecated); before, Plotter.export_html
        trame = getattr(pl, "trame", None)
        if trame is not None:
            trame.export_html(filename)
        else:
            pl.export_html(filename)

    if show is False:
        return pl

    # the png is taken while showing: a screenshot after show loses texts and background
    pl.show(
        screenshot=filename if filename[-3:] == "png" else None,
        auto_close=False,
        jupyter_backend=None if jupyter_backend == "window" else jupyter_backend,
    )

    if filename[-3:] == "svg":
        pl.save_graphic(filename)

    # separate window: when the user closes it, VTK only stops its events (auto_close=False) and the window would stay
    # in the screen, frozen, until the end of python (in a notebook, of the kernel) (B204)
    if not pl.off_screen and not pl.notebook:
        pl.close()

    return pl


def panels_data(components: list, logarithm: float = 0.0) -> list:
    """Components drawn together in panels (``|Ex|^2``, ``|Ey|^2``, ``|Ez|^2``; S0, S1, S2, S3), divided by their common
    maximum modulus, or in logarithmic scale with it as reference and the sign kept: a weak component is drawn
    weak.

    Args:
        components (list): real arrays (S1, S2, S3 have sign).
        logarithm (float): decades of the logarithmic scale (see utils_drawing.log_scale). 0: linear.

    Returns:
        list: the components, between 0 and 1 (or -1 and 1 with sign).
    """
    reference = max(float(np.max(np.abs(component))) for component in components)
    if reference == 0:
        return [np.zeros_like(component, dtype=float) for component in components]
    if logarithm > 0:
        return [log_scale(component, logarithm, reference) for component in components]
    return [component / reference for component in components]


def draw_panels(
    self,
    components: list,
    titles: list,
    drawing: str = "slices",
    has_grid: bool = False,
    filename: str = "",
    logarithm: float = 0.0,
    jupyter_backend: Jupyter_backend_Options | None = None,
    signed: list | None = None,
    **kwargs,
):
    """Draws several components of a XYZ field side by side (one panel each), with the same color scale and the
    cameras linked: rotating or zooming a panel moves all of them.

    Args:
        self: field XYZ with the coordinates x, y, z (and n and n_background for draw_borders).
        components (list): real arrays with the shape of the field (len(z), len(y), len(x)), as ``|Ex|^2``, ``|Ey|^2``,
            ``|Ez|^2`` or S0, S1, S2, S3. They are divided by their common maximum modulus (see panels_data).
        titles (list): title of each panel.
        drawing (str): 'slices' (three orthogonal planes through slice_center) or 'volume'.
        has_grid (bool): add grid.
        filename (str): saves the drawing: html, png or svg.
        logarithm (float): decades of the logarithmic scale (see utils_drawing.log_scale).
        jupyter_backend (str): as in draw.
        signed (list | None): for each panel, True if its component has sign (S1, S2, S3): drawn between -1 and 1
            with the colormap cmap_signed ('seismic'), transparent at 0 in 'volume', and with its own colorbar.
            None: no component has sign.
        **kwargs: opacity ('sigmoid'), cmap, cmap_signed, background_color, camera_position ('iso'), scale,
            slice_center (None: centre; 'max': maximum of the sum of the components without sign, or of the
            squares if all have sign; or (x, y, z)),
            draw_borders, border_color, off_screen, show, as in draw; layout: (rows, columns) of the panels, or a
            text as '2x2' (None: all in a row); sliders (True: in 'slices', three sliders that move the planes x, y
            and z in all the panels; they need a window or the 'trame' backend; False); draw_box (box of
            the field with shaded walls; None: in 'volume', and in 'slices' only in the panels with light planes, as
            S1, S2 and S3; True or False: with or without it),
            wall_shades (gray of the walls normal to x, y, z, from 0, the background, to 1: (0.16, 0.05, 0.10));
            window_size ((500 * columns, 500 * rows) pixels).

    Returns:
        pyvista.Plotter
    """
    if drawing not in ("slices", "volume"):
        raise ValueError(f"draw_panels: drawing must be 'slices' or 'volume', not {drawing!r}")

    opacity = kwargs.get("opacity", "sigmoid")
    cmap = kwargs.get("cmap", "gist_heat")
    background_color = kwargs.get("background_color", (1.0, 1.0, 1.0))
    camera_position = kwargs.get("camera_position", "iso")
    scale = _display_scale(self, kwargs.get("scale", None))
    notebook = False if jupyter_backend == "window" else None  # as in draw
    border_color = kwargs.get("border_color", "deepskyblue")
    mask_surface = _mask_surface(self) if kwargs.get("draw_borders", False) else None
    text_color = "black" if np.mean(pv.Color(background_color).float_rgb) > 0.5 else "white"

    if signed is None:
        signed = [False] * len(components)
    cmap_signed = kwargs.get("cmap_signed", "seismic")
    opacity_signed = np.abs(np.linspace(-1, 1, 21))  # transparent at 0, opaque at -1 and 1

    data = panels_data(components, logarithm)
    unsigned = [component for component, has_sign in zip(components, signed) if not has_sign]
    center = _slice_center(self, kwargs.get("slice_center", None), sum(unsigned) if unsigned else sum(np.square(c) for c in components))
    # a colorbar in the last panel of each group (without and with sign); different titles, as pyvista joins the
    # ranges of the colorbars with the same title
    last = {has_sign: i for i, has_sign in enumerate(signed)}

    bounds = (self.x[0], self.x[-1], self.y[0], self.y[-1], self.z[0], self.z[-1])
    rows, columns = panels_layout(kwargs.get("layout", None), len(data))
    window_size = kwargs.get("window_size", (500 * columns, 500 * rows))  # square panels
    pl = pv.Plotter(
        shape=(rows, columns), off_screen=kwargs.get("off_screen", None), notebook=notebook, window_size=window_size
    )
    has_sliders = drawing == "slices" and kwargs.get("sliders", False) is True
    contours = None  # borders of the objects in the planes, the same in all the panels
    if drawing == "slices" and mask_surface is not None:
        contours = _plane_contours(mask_surface, center)
    drawn = []  # grid, planes, borders and intersections of each panel: moved with the sliders
    for i, (values, title) in enumerate(zip(data, titles)):
        pl.subplot(*divmod(i, columns))
        grid = pyvista_grid(self, values)
        has_sign = signed[i]
        options = {
            "cmap": cmap_signed if has_sign else cmap,
            "clim": (-1.0, 1.0) if has_sign else (0.0, 1.0),  # the same in all the panels of a group
            "show_scalar_bar": i == last[has_sign],
            "scalar_bar_args": {**SLIDER_SCALAR_BAR, "title": " " if has_sign else ""},
        }
        if drawing == "slices":
            slices = grid.slice_orthogonal(x=center[0], y=center[1], z=center[2])
            has_box = kwargs.get("draw_box", None)
            if has_box is None:  # color of the zones without light
                without_light = plt.get_cmap(options["cmap"])(0.5 if has_sign else 0.0)[:3]
                has_box = _light_planes(without_light, background_color)
            if has_box:
                _add_box(pl, bounds, background_color, text_color, kwargs.get("wall_shades"))
            edges, intersections = _plane_edges(slices), _plane_intersections(bounds, center)
            pl.add_mesh(slices, lighting=False, **options)
            _add_lines(pl, edges)
            _add_lines(pl, intersections, opacity=0.4, line_width=1)
            drawn.append((grid, slices, edges, intersections))
        else:
            if kwargs.get("draw_box", None) is not False:
                _add_box(pl, bounds, background_color, text_color, kwargs.get("wall_shades"))
            pl.add_volume(grid, opacity=opacity_signed if has_sign else opacity, shade=False, **options)
        if mask_surface is not None:
            pl.add_mesh(mask_surface, color=border_color, opacity=0.3)
        if contours is not None:
            _add_contours(pl, contours, border_color)

        pl.set_scale(*scale, reset_camera=False)
        if has_grid is True:
            pl.show_grid(axes_ranges=list(bounds), xtitle="x (um)", ytitle="y (um)", ztitle="z (um)", color=text_color)
        if camera_position == "iso":
            _view_isometric(pl)
        else:
            pl.camera_position = camera_position
        pl.reset_camera()
        _add_title_3d(pl, title, scale, color=text_color)

    if has_sliders:
        position = list(center)

        def move_plane(axis, value):
            position[axis] = value
            if contours is not None:
                contours[axis].copy_from(mask_surface.slice(normal="xyz"[axis], origin=position))
            for grid, slices, edges, intersections in drawn:
                plane = grid.slice(normal="xyz"[axis], origin=position)
                slices[axis].copy_from(plane)
                edges[axis].copy_from(_plane_edges(plane))
                for line, moved in zip(intersections, _plane_intersections(bounds, position)):
                    line.copy_from(moved)
            for renderer in pl.renderers:  # otherwise, a plane may be out of the clipping range of the camera
                renderer.reset_camera_clipping_range()

        panels = [divmod(i, columns) for i in range(3)]
        _add_panel_sliders(pl, (self.x, self.y, self.z), center, move_plane, panels, text_color)

    pl.link_views()  # the same camera in all the panels
    pl.set_background(background_color, all_renderers=True)
    return _save_and_show(pl, filename, kwargs.get("show", True), jupyter_backend, kwargs.get("colorbar", True))


def _vector_grid(self, vectors) -> pv.ImageData:
    """Grid of pyvista with the vector field (vx, vy, vz) in 'vectors' and ``|v|`` / ``max|v|`` in 'magnitude'."""
    vx, vy, vz = (np.asarray(v, dtype=float) for v in vectors)
    magnitude = np.sqrt(vx**2 + vy**2 + vz**2)
    maximum = magnitude.max()
    grid = pyvista_grid(self, magnitude / maximum if maximum > 0 else magnitude)
    grid.rename_array("scalars", "magnitude")
    # the same order as pyvista_grid: x first, then y, then z
    grid["vectors"] = np.stack([np.asarray(v).ravel() for v in (vx, vy, vz)], axis=1)
    return grid


def vector_arrows(
    self,
    vectors,
    num_arrows: int | tuple[int, int, int] = (8, 8, 16),
    percentage_intensity: float = 0.05,
    size_arrow: float = 0.8,
    proportional: bool = False,
    scale=(1.0, 1.0, 1.0),
    logarithm: float = 0.0,
) -> pv.PolyData:
    """Arrows of a vector field of a XYZ field (as the Poynting vector), as in the arrows of Vector_field_XZ.

    One arrow every step pixels along x, y, z (through the central pixel), only where ``|v|`` >= percentage_intensity
    of its maximum in the plane z (a focused beam has arrows also far from the focus). By default all
    the arrows have the same length, size_arrow times their separation (the color gives ``|v|``); with proportional=True
    the longest one has this length.

    The points and the arrows are in the coordinates of the drawing, scaled by scale: the direction of an arrow is
    (sx vx, sy vy, sz vz), tangent to the flow in the scaled drawing, and the arrows are not deformed (as they would
    be with Plotter.set_scale).

    Args:
        self: field XYZ with the coordinates x, y, z.
        vectors (tuple): (vx, vy, vz), arrays with the shape (len(z), len(y), len(x)).
        num_arrows (int or (int, int, int)): approximate number of arrows along x, y and z.
        percentage_intensity (float): no arrows where ``|v|`` is below this fraction of its maximum in the plane z.
        size_arrow (float): length of the arrows, in units of their separation.
        proportional (bool): if True, the length is proportional to ``|v|``, or to its logarithmic scale (logarithm).
        scale ((float, float, float)): scale of x, y, z in the drawing.
        logarithm (float): decades of the logarithmic scale of the length, with proportional=True (see
            utils_drawing.log_scale), the same as the color. 0: linear.

    Returns:
        pv.PolyData: points (centres of the arrows), 'vectors' (arrows in the drawing, with their length),
            'length' and 'magnitude' (``|v|`` / ``max|v|``).
    """
    if np.isscalar(num_arrows):
        num_arrows = (num_arrows,) * 3
    coordinates = (self.x, self.y, self.z)
    steps = [max(1, int(np.ceil(len(c) / n))) for c, n in zip(coordinates, num_arrows)]
    # arrays (len(z), len(y), len(x)); the sampling passes through the central pixel (axis of the beams)
    starts = [(len(c) // 2) % step for c, step in zip(coordinates, steps)]
    sl = tuple(slice(starts[axis], None, steps[axis]) for axis in (2, 1, 0))

    vx, vy, vz = (np.asarray(v, dtype=float)[sl] for v in vectors)
    magnitude = np.sqrt(vx**2 + vy**2 + vz**2)
    total = np.sqrt(sum(np.asarray(v, dtype=float) ** 2 for v in vectors))
    maximum = total.max()
    # threshold relative to the maximum of each plane z: a focused beam has arrows also far from the focus
    plane_maximum = total.max(axis=(1, 2))[sl[0]][:, None, None]
    shown = (magnitude >= percentage_intensity * plane_maximum) & (magnitude > 0)
    if not shown.any():
        raise ValueError("vector_arrows: no arrows, the vector field is zero in the sampled points")

    X, Y, Z = grid_XYZ(self.x, self.y, self.z)
    sx, sy, sz = (float(s) for s in scale)
    points = np.stack((X[sl][shown] * sx, Y[sl][shown] * sy, Z[sl][shown] * sz), axis=1)
    directions = np.stack((vx[shown] * sx, vy[shown] * sy, vz[shown] * sz), axis=1)
    directions = directions / np.linalg.norm(directions, axis=1)[:, None]

    separation = min(steps[i] * (coordinates[i][1] - coordinates[i][0]) * (sx, sy, sz)[i] for i in range(3))
    lengths = size_arrow * separation * np.ones(len(points))
    if proportional:
        relative = magnitude[shown] / maximum
        if logarithm > 0:  # the same scale as the color
            relative = log_scale(relative, logarithm, 1.0)
        lengths = lengths * relative / relative.max()

    arrows = pv.PolyData(points)
    arrows["vectors"] = directions * lengths[:, None]
    arrows["length"] = lengths
    arrows["magnitude"] = magnitude[shown] / maximum
    return arrows


def vector_streamlines(
    self, vectors, num_streamlines: int = 100, seed_z: float | None = None, percentage_intensity: float = 0.05
) -> pv.PolyData:
    """Streamlines of a vector field of a XYZ field (as the Poynting vector): lines tangent to the vector, which
    start at the plane z = seed_z, where ``|v|`` >= percentage_intensity of its maximum in this plane, and follow the
    vector forward.

    Args:
        self: field XYZ with the coordinates x, y, z.
        vectors (tuple): (vx, vy, vz), arrays with the shape (len(z), len(y), len(x)).
        num_streamlines (int): approximate number of lines.
        seed_z (float | None): position z of the starting points. None: the first plane.
        percentage_intensity (float): the lines start where ``|v|`` is above this fraction of its maximum in the plane.

    Returns:
        pv.PolyData: lines in the coordinates of the field, with 'magnitude' (``|v|`` / ``max|v|``).
    """
    grid = _vector_grid(self, vectors)
    iz = 0 if seed_z is None else int(np.argmin(np.abs(self.z - seed_z)))
    vx, vy, vz = (np.asarray(v, dtype=float)[iz] for v in vectors)
    magnitude = np.sqrt(vx**2 + vy**2 + vz**2)
    candidates = magnitude >= percentage_intensity * magnitude.max()
    if magnitude.max() == 0 or not candidates.any():
        raise ValueError(f"vector_streamlines: the vector field is zero at z = {self.z[iz]}")

    # starting points: a regular sub-grid of the region with light, with about num_streamlines points
    step = max(1, round(np.sqrt(candidates.sum() / num_streamlines)))
    iy, ix = np.nonzero(candidates)
    iy0, ix0 = int(np.median(iy)) % step, int(np.median(ix)) % step  # the sub-grid passes through the centre
    chosen = ((iy - iy0) % step == 0) & ((ix - ix0) % step == 0)
    seeds = pv.PolyData(np.stack((self.x[ix[chosen]], self.y[iy[chosen]], np.full(chosen.sum(), self.z[iz])), axis=1))

    lengths = np.array([self.x[-1] - self.x[0], self.y[-1] - self.y[0], self.z[-1] - self.z[0]])
    lines = grid.streamlines_from_source(
        seeds,
        vectors="vectors",
        integration_direction="forward",
        max_length=4 * np.linalg.norm(lengths),
        max_steps=100000,
        initial_step_length=0.2,
        integrator_type=45,
    )
    return lines


def draw_vectors(
    self,
    vectors,
    drawing: str = "arrows",
    has_grid: bool = False,
    filename: str = "",
    logarithm: float = 0.0,
    jupyter_backend: Jupyter_backend_Options | None = None,
    **kwargs,
):
    """Draws a vector field of a XYZ field (as the Poynting vector) with arrows or streamlines, colored by ``|v|``.

    The drawing is made in the scaled coordinates (scale), so the arrows and the tubes are not deformed; the grid
    gives the real coordinates.

    Args:
        self: field XYZ with the coordinates x, y, z (and n and n_background for draw_borders).
        vectors (tuple): (vx, vy, vz), arrays with the shape (len(z), len(y), len(x)).
        drawing (str): 'arrows' (see vector_arrows) or 'streamlines' (see vector_streamlines).
        has_grid (bool): add grid.
        filename (str): saves the drawing: html, png or svg.
        logarithm (float): decades of the logarithmic scale of the color ``|v|`` (see utils_drawing.log_scale), and of
            the length of the arrows with proportional=True.
        jupyter_backend (str): as in draw.
        **kwargs: num_arrows, size_arrow, proportional (arrows); num_streamlines, seed_z, tube_radius (fraction of the
            diagonal of the drawing, 0.0015) (streamlines); opacity (arrows 1, streamlines 0.4); percentage_intensity (0.05); cmap ('plasma'),
            background_color, camera_position ('iso'), scale (None: the three axes with the same length; 'scaled';
            or (sx, sy, sz)), draw_borders, border_color, off_screen, show, window_size, title,
            draw_box (False: without the box and its shaded walls),
            wall_shades (gray of the walls normal to x, y, z, from 0, the background, to 1: (0.16, 0.05, 0.10)).

    Returns:
        pyvista.Plotter
    """
    if drawing not in ("arrows", "streamlines"):
        raise ValueError(f"draw_vectors: drawing must be 'arrows' or 'streamlines', not {drawing!r}")

    cmap = kwargs.get("cmap", "plasma")
    background_color = kwargs.get("background_color", (1.0, 1.0, 1.0))
    camera_position = kwargs.get("camera_position", "iso")
    scale = np.array(_display_scale(self, kwargs.get("scale", None)), dtype=float)
    percentage_intensity = kwargs.get("percentage_intensity", 0.05)
    notebook = False if jupyter_backend == "window" else None  # as in draw
    text_color = "black" if np.mean(pv.Color(background_color).float_rgb) > 0.5 else "white"
    bounds = np.array([self.x[0], self.x[-1], self.y[0], self.y[-1], self.z[0], self.z[-1]], dtype=float)
    scaled_bounds = bounds * np.repeat(scale, 2)
    diagonal = np.linalg.norm(scaled_bounds[1::2] - scaled_bounds[::2])

    if drawing == "arrows":
        arrows = vector_arrows(
            self,
            vectors,
            num_arrows=kwargs.get("num_arrows", (8, 8, 16)),
            percentage_intensity=percentage_intensity,
            size_arrow=kwargs.get("size_arrow", 0.8),
            proportional=kwargs.get("proportional", False),
            scale=scale,
            logarithm=logarithm,
        )
        mesh = arrows.glyph(orient="vectors", scale="length", factor=1.0, geom=pv.Arrow(start=(-0.5, 0, 0)))
    else:
        lines = vector_streamlines(
            self,
            vectors,
            num_streamlines=kwargs.get("num_streamlines", 100),
            seed_z=kwargs.get("seed_z", None),
            percentage_intensity=percentage_intensity,
        )
        lines.points = lines.points * scale
        mesh = lines.tube(radius=kwargs.get("tube_radius", 0.0015) * diagonal)

    magnitude = np.asarray(mesh["magnitude"])
    colors = log_scale(magnitude, logarithm, 1.0) if logarithm > 0 else magnitude

    pl = pv.Plotter(off_screen=kwargs.get("off_screen", None), notebook=notebook, window_size=kwargs.get("window_size"))
    opacity = kwargs.get("opacity", 1.0 if drawing == "arrows" else 0.4)  # the lines do not hide the rest
    pl.add_mesh(mesh, scalars=colors, cmap=cmap, clim=(0.0, 1.0), opacity=opacity, scalar_bar_args=SCALAR_BAR)
    if opacity < 1:  # transparent objects sorted by depth
        pl.enable_depth_peeling()
    if kwargs.get("draw_box", None) is not False:
        _add_box(pl, scaled_bounds, background_color, text_color, kwargs.get("wall_shades"))
    if kwargs.get("draw_borders", False):
        mask_surface = _mask_surface(self)
        if mask_surface is not None:
            mask_surface.points = mask_surface.points * scale
            pl.add_mesh(mask_surface, color=kwargs.get("border_color", "deepskyblue"), opacity=0.3)
    if has_grid is True:
        pl.show_grid(axes_ranges=list(bounds), xtitle="x (um)", ytitle="y (um)", ztitle="z (um)", color=text_color)
    if camera_position == "iso":
        _view_isometric(pl)
    else:
        pl.camera_position = camera_position
    pl.reset_camera()
    if kwargs.get("title"):
        _add_title_3d(pl, kwargs["title"], (1.0, 1.0, 1.0), color=text_color)

    pl.set_background(background_color)
    return _save_and_show(pl, filename, kwargs.get("show", True), jupyter_backend, kwargs.get("colorbar", True))


def _default_planes(z, num_planes: int = 5) -> np.ndarray:
    """num_planes positions z, equally spaced inside the field (centres of num_planes equal intervals)."""
    return z[0] + (np.arange(num_planes) + 0.5) * (z[-1] - z[0]) / num_planes


def polarization_ellipses(
    self,
    fields,
    z0s=None,
    num_ellipses: int | tuple[int, int] = (21, 21),
    size_ellipse: float = 0.8,
    percentage_intensity: float = 0.05,
    num_points: int = 48,
    transverse: bool = False,
    scale=(1.0, 1.0, 1.0),
    x_limits: tuple[float, float] | None = None,
    y_limits: tuple[float, float] | None = None,
) -> tuple[pv.PolyData, pv.PolyData]:
    """Polarization ellipses of the electric field of a XYZ field in some planes z.

    At each point the field E(t) = Re(E exp(-i w t)) draws an ellipse: in the plane XY with (Ex, Ey) and in 3D when
    Ez is not 0. The ellipses are drawn one every some pixels along x and y (through the central pixel), only where
    ``|E|^2`` >= percentage_intensity of its maximum in the plane z. All of them have the same size (the color gives the
    intensity), as the ellipses of Vector_field_XY.draw('ellipses'). The centres are in the coordinates of the
    drawing (scaled by scale), and the ellipses keep their shape: they are not deformed by the scale.

    Args:
        self: field XYZ with the coordinates x, y, z.
        fields (tuple): (Ex, Ey, Ez), complex arrays with the shape (len(z), len(y), len(x)).
        z0s (list | None): positions z of the planes (the nearest planes of the field). None: 5 planes equally
            spaced.
        num_ellipses (int or (int, int)): approximate number of ellipses along x and y.
        size_ellipse (float): largest semi-axis of the ellipses, in units of half their separation.
        percentage_intensity (float): no ellipses where ``|E|^2`` is below this fraction of its maximum in the plane.
        num_points (int): points of each ellipse.
        transverse (bool): if True, only (Ex, Ey): the ellipses are in the planes z.
        scale ((float, float, float)): scale of x, y, z in the drawing.
        x_limits, y_limits ((float, float) | None): region of the ellipses (to see a small focus); num_ellipses are in
            this region. None: the whole field.

    Returns:
        (pv.PolyData, pv.PolyData): the ellipses, closed lines (num_points points each, in order), with the point
            arrays 'intensity' (``|E|^2`` / ``max|E|^2``) and 'handedness' (S3 / ``|E|^2``, between -1 and 1, with the
            sign of S3
            of 'stokes': < 0, (Ex, Ey) rotates counterclockwise seen from +z, against the propagation; 0: linear
            transverse polarization); and the cones of the sense of rotation: points E(0) with 'vectors'
            along dE/dt(0) = Im(E), the same arrays and 'ellipticity' (2 ``|Re(E) x Im(E)|`` / ``|E|^2``, 0 for linear
            polarization, 1 for circular). field_data of the ellipses: 'z_planes' (positions of the
            planes in the drawing) and 'semi_axis'.
    """
    Ex, Ey, Ez = (np.asarray(field, dtype=complex) for field in fields)
    if transverse:
        Ez = np.zeros_like(Ex)
    if np.isscalar(num_ellipses):
        num_ellipses = (num_ellipses, num_ellipses)
    z0s = _default_planes(self.z) if z0s is None else np.atleast_1d(z0s)
    planes = np.unique([int(np.argmin(np.abs(self.z - z0))) for z0 in z0s])

    # indexes of the ellipses along x and y: one every step pixels of the region, through its central pixel
    indexes, steps = [], []
    for coordinates, limits, number in zip((self.x, self.y), (x_limits, y_limits), num_ellipses):
        inside = np.arange(len(coordinates))
        if limits is not None:
            inside = inside[(coordinates >= min(limits)) & (coordinates <= max(limits))]
        step = max(1, int(np.ceil(len(inside) / number)))
        indexes.append(inside[(len(inside) // 2) % step :: step])
        steps.append(step)
    sl = np.ix_(indexes[1], indexes[0])  # arrays (len(y), len(x))
    sx, sy, sz = (float(s) for s in scale)
    separation = min(steps[0] * (self.x[1] - self.x[0]) * sx, steps[1] * (self.y[1] - self.y[0]) * sy)
    semi_axis = size_ellipse * separation / 2

    intensity = np.abs(Ex) ** 2 + np.abs(Ey) ** 2 + np.abs(Ez) ** 2
    maximum = intensity.max()
    X, Y = np.meshgrid(self.x, self.y)
    times = 2 * np.pi * np.arange(num_points) / num_points  # w t

    centers, jones, values = [], [], []
    for iz in planes:
        plane_intensity = intensity[iz][sl]
        shown = (plane_intensity >= percentage_intensity * plane_intensity.max()) & (plane_intensity > 0)
        count = shown.sum()
        centers.append(np.stack((X[sl][shown] * sx, Y[sl][shown] * sy, np.full(count, self.z[iz] * sz)), axis=1))
        jones.append(np.stack([E[iz][sl][shown] for E in (Ex, Ey, Ez)], axis=1))
        values.append(plane_intensity[shown])
    centers, jones, values = np.concatenate(centers), np.concatenate(jones), np.concatenate(values)
    if len(centers) == 0:
        raise ValueError("polarization_ellipses: no ellipses, the field is zero in the sampled points")

    # E(t) = Re(E exp(-i w t)) = Re(E) cos(w t) + Im(E) sin(w t), with the largest semi-axis = semi_axis
    curves = np.real(jones[:, None, :] * np.exp(-1j * times)[None, :, None])
    size = np.linalg.norm(curves, axis=2).max(axis=1)
    curves = curves / size[:, None, None] * semi_axis
    points = (centers[:, None, :] + curves).reshape(-1, 3)

    num = len(centers)
    lines = np.hstack([np.full((num, 1), num_points + 1), np.arange(num * num_points).reshape(num, num_points)])
    lines = np.hstack([lines, lines[:, 1:2]])  # closed
    ellipses = pv.PolyData(points, lines=lines.ravel())

    handedness = 2 * np.imag(jones[:, 0] * np.conj(jones[:, 1])) / values  # S3 / |E|^2
    ellipses["intensity"] = np.repeat(values / maximum, num_points)
    ellipses["handedness"] = np.repeat(handedness, num_points)
    ellipses.field_data["z_planes"] = self.z[planes] * sz  # in the drawing
    ellipses.field_data["semi_axis"] = [semi_axis]

    cones = pv.PolyData(centers + curves[:, 0, :])
    cones["vectors"] = np.imag(jones) / size[:, None] * semi_axis  # dE/dt at t = 0, as the curves
    cones["intensity"] = values / maximum
    cones["handedness"] = handedness
    # 2 |Re(E) x Im(E)| / |E|^2: 0 for linear polarization (no sense of rotation), 1 for circular
    cones["ellipticity"] = 2 * np.linalg.norm(np.cross(np.real(jones), np.imag(jones)), axis=1) / values
    return ellipses, cones


def draw_ellipses(
    self,
    fields,
    z0s=None,
    color: str = "intensity",
    has_grid: bool = False,
    filename: str = "",
    logarithm: float = 0.0,
    jupyter_backend: Jupyter_backend_Options | None = None,
    **kwargs,
):
    """Draws the polarization ellipses of the electric field of a XYZ field in some planes z (see
    polarization_ellipses), with a cone at each ellipse for the sense of rotation.

    Args:
        self: field XYZ with the coordinates x, y, z (and n and n_background for draw_borders).
        fields (tuple): (Ex, Ey, Ez).
        z0s (list | None): positions z of the planes. None: 5 planes equally spaced.
        color (str): 'intensity': ``|E|^2`` / max (cmap 'plasma', logarithm); 'handedness': S3 / ``|E|^2``, -1 to 1
            (cmap 'coolwarm', 0 for linear polarization).
        has_grid (bool): add grid.
        filename (str): saves the drawing: html, png or svg.
        logarithm (float): decades of the logarithmic scale of the intensity (color='intensity').
        jupyter_backend (str): as in draw.
        **kwargs: num_ellipses ((21, 21)), size_ellipse (0.8), percentage_intensity (0.05), num_points (48),
            transverse (False), x_limits, y_limits (region of the ellipses and of the drawing; None: the whole field),
            line_width (None: 2 for 9 ellipses per side, down to 1.5 for 21 or more),
            size_cone (0.5 of the semi-axis; 0: no cones), cmap, scale,
            camera_position ('iso'), draw_borders, border_color, background_color, off_screen, show, window_size,
            draw_box (False: without the box and its shaded walls),
            wall_shades (gray of the walls normal to x, y, z, from 0, the background, to 1: (0.16, 0.05, 0.10)),
            title.

    Returns:
        pyvista.Plotter
    """
    if color not in ("intensity", "handedness"):
        raise ValueError(f"draw_ellipses: color must be 'intensity' or 'handedness', not {color!r}")

    background_color = kwargs.get("background_color", (1.0, 1.0, 1.0))
    camera_position = kwargs.get("camera_position", "iso")
    notebook = False if jupyter_backend == "window" else None  # as in draw
    text_color = "black" if np.mean(pv.Color(background_color).float_rgb) > 0.5 else "white"
    # region drawn: the limits of the ellipses, if given
    bounds = np.array([self.x[0], self.x[-1], self.y[0], self.y[-1], self.z[0], self.z[-1]], dtype=float)
    for i, limits in ((0, kwargs.get("x_limits", None)), (2, kwargs.get("y_limits", None))):
        if limits is not None:
            bounds[i] = max(bounds[i], min(limits))
            bounds[i + 1] = min(bounds[i + 1], max(limits))
    scale = kwargs.get("scale", None)
    if scale is None or (isinstance(scale, str) and scale == "auto"):  # the three sides of the region, equal
        lengths = bounds[1::2] - bounds[::2]
        scale = lengths.max() / lengths
    scale = np.array(_display_scale(self, scale), dtype=float)
    scaled_bounds = bounds * np.repeat(scale, 2)

    ellipses, cones = polarization_ellipses(
        self,
        fields,
        z0s,
        num_ellipses=kwargs.get("num_ellipses", (21, 21)),
        size_ellipse=kwargs.get("size_ellipse", 0.8),
        percentage_intensity=kwargs.get("percentage_intensity", 0.05),
        num_points=kwargs.get("num_points", 48),
        transverse=kwargs.get("transverse", False),
        scale=scale,
        x_limits=kwargs.get("x_limits", None),
        y_limits=kwargs.get("y_limits", None),
    )

    def colors(mesh):
        if color == "handedness":
            return np.asarray(mesh["handedness"])
        values = np.asarray(mesh["intensity"])
        return log_scale(values, logarithm, 1.0) if logarithm > 0 else values

    if color == "handedness":
        cmap, clim = kwargs.get("cmap", "coolwarm"), (-1.0, 1.0)
    else:
        cmap, clim = kwargs.get("cmap", "plasma"), (0.0, 1.0)

    line_width = kwargs.get("line_width", None)
    if line_width is None:  # thinner lines when there are many ellipses, since they are smaller
        line_width = float(np.interp(np.max(kwargs.get("num_ellipses", (21, 21))), (9, 21), (2.0, 1.5)))

    pl = pv.Plotter(off_screen=kwargs.get("off_screen", None), notebook=notebook, window_size=kwargs.get("window_size"))
    pl.add_mesh(
        ellipses,
        scalars=colors(ellipses),
        cmap=cmap,
        clim=clim,
        line_width=line_width,
        render_lines_as_tubes=True,
        scalar_bar_args=SCALAR_BAR,
    )
    size_cone = kwargs.get("size_cone", 0.5) * float(ellipses.field_data["semi_axis"][0])
    rotating = np.asarray(cones["ellipticity"]) > 0.01
    if size_cone > 0 and rotating.any():  # no cone for linear polarization: no sense of rotation
        cones = cones.extract_points(rotating, adjacent_cells=False, include_cells=False).cast_to_poly_points()
        geometry = pv.Cone(direction=(1, 0, 0), height=size_cone, radius=0.35 * size_cone, resolution=16)
        glyphs = cones.glyph(orient="vectors", scale=False, geom=geometry)
        pl.add_mesh(glyphs, scalars=colors(glyphs), cmap=cmap, clim=clim, show_scalar_bar=False)

    # outlines of the planes of the ellipses and of the field
    for z_plane in ellipses.field_data["z_planes"]:
        plane_bounds = (*scaled_bounds[:4], z_plane, z_plane)
        pl.add_mesh(pv.Box(bounds=plane_bounds).outline(), color=text_color, opacity=0.3)
    if kwargs.get("draw_box", None) is not False:
        _add_box(pl, scaled_bounds, background_color, text_color, kwargs.get("wall_shades"))
    if kwargs.get("draw_borders", False):
        mask_surface = _mask_surface(self)
        if mask_surface is not None:
            mask_surface.points = mask_surface.points * scale
            mask_surface = mask_surface.clip_box(list(scaled_bounds), invert=False)  # in the region drawn
            if mask_surface.n_points > 0:
                pl.add_mesh(mask_surface, color=kwargs.get("border_color", "deepskyblue"), opacity=0.3)
    if has_grid is True:
        pl.show_grid(axes_ranges=list(bounds), xtitle="x (um)", ytitle="y (um)", ztitle="z (um)", color=text_color)
    if camera_position == "iso":
        _view_isometric(pl)
    else:
        pl.camera_position = camera_position
    pl.reset_camera()
    if kwargs.get("title"):
        _add_title_3d(pl, kwargs["title"], (1.0, 1.0, 1.0), color=text_color)

    pl.set_background(background_color)
    return _save_and_show(pl, filename, kwargs.get("show", True), jupyter_backend, kwargs.get("colorbar", True))


def html_path(filename: str) -> str:
    """Absolute path of a html file, with its extension. Its directory is created if it does not exist."""
    path = os.path.abspath(os.path.expanduser(filename))
    if not path.endswith(".html"):
        path = path + ".html"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def save_html(
    self, filename: str, kind: Draw_XYZ_Options = "intensity", drawing: str = "slices", logarithm: float = 0.0, **kwargs
) -> str:
    """Saves the 3D drawing in a html file, interactive (rotate, move and zoom with the mouse),
    that is opened with any browser, without python.

    Args:
        filename (str): name of the file, with its directory. The directories are created if they
            do not exist.
        kind (str): "intensity", "amplitude", "phase" or "refractive_index".
        drawing (str): 'slices' or 'projections'. pyvista does not export volumes ('volume',
            'clip') to html, and the sliders ('slider', 'isovalue') need python.
        logarithm (float): decades of the logarithmic scale of the intensity (see utils_drawing.log_scale).
        **kwargs: options of draw (cmap, scale, slice_center, camera_position, ...).

    Returns:
        str: absolute path of the html file.
    """
    if drawing not in ("slices", "projections"):
        raise ValueError(
            f"save_html: drawing must be 'slices' or 'projections', not {drawing!r}. "
            "pyvista does not export volumes to html and the sliders need python."
        )

    path = html_path(filename)
    kwargs.update(off_screen=True, show=False)
    pl = draw(self, kind=kind, drawing=drawing, filename=path, logarithm=logarithm, **kwargs)
    pl.close()
    return path


def _video_positions(self, normal: str, slice_center, data, num_frames: int) -> list:
    """Positions (x, y, z) of the planes in the frames of video_slices: the coordinate of normal goes
    through the field, slightly inside (a cut at the border may be empty); the others are those of
    slice_center."""
    axis = "xyz".index(normal)
    coordinates = (self.x, self.y, self.z)[axis]
    step = (coordinates[-1] - coordinates[0]) / (len(coordinates) - 1)
    center = _slice_center(self, slice_center, data)
    positions = []
    for value in np.linspace(coordinates[0] + step, coordinates[-1] - step, num_frames):
        position = list(center)
        position[axis] = value
        positions.append(tuple(position))
    return positions


def video_slices(
    self,
    filename: str,
    kind: Draw_XYZ_Options = "intensity",
    drawing: str = "slices",
    normal: str = "z",
    num_frames: int = 50,
    back_and_forth: bool = True,
    fps: int = 12,
    window_size: tuple[int, int] = (600, 600),
    logarithm: float = 0.0,
    **kwargs,
) -> str:
    """Saves a gif (or webm, mp4) with the planes of 'slices' or 'projections' moving through the field.

    The plane normal to the axis normal goes from one side of the field to the other (and back, if
    back_and_forth); the other two planes stay at slice_center. The camera does not move.

    Args:
        filename (str): name of the file, .gif, .webm or .mp4 (these two need the program ffmpeg; .webm plays
            also in VS Code, .mp4 does not). The directories
            are created if they do not exist.
        kind (str): "intensity", "amplitude", "phase" or "refractive_index".
        drawing (str): 'slices' or 'projections'.
        normal (str): 'x', 'y' or 'z': axis along which the plane moves.
        num_frames (int): positions of the plane. With back_and_forth, the video has
            2 * num_frames - 2 frames and loops without jumps.
        back_and_forth (bool): if True, the plane goes and comes back.
        fps (int): frames per second.
        window_size (tuple[int, int]): size of the frames in pixels (width, height).
        logarithm (float): decades of the logarithmic scale of the intensity (see utils_drawing.log_scale).
        **kwargs: options of draw (slice_center, draw_borders, scale, cmap, camera_position, ...).

    Returns:
        str: absolute path of the file.

    Example:

    .. code-block:: python

        u.video_slices("focus.gif", drawing="slices", normal="z", logarithm=3, draw_borders=True)
    """
    if drawing not in ("slices", "projections"):
        raise ValueError(f"video_slices: drawing must be 'slices' or 'projections', not {drawing!r}")
    if normal not in ("x", "y", "z"):
        raise ValueError(f"video_slices: normal must be 'x', 'y' or 'z', not {normal!r}")

    path = os.path.abspath(os.path.expanduser(filename))
    extension = os.path.splitext(path)[1].lower()
    if extension not in (".gif", ".webm", ".mp4"):
        raise ValueError(f"video_slices: filename must be .gif, .webm or .mp4, not {extension!r}")
    if extension != ".gif" and shutil.which("ffmpeg") is None:
        raise RuntimeError(f"video_slices: a {extension} file needs the program ffmpeg; save a .gif instead")
    os.makedirs(os.path.dirname(path), exist_ok=True)

    data = np.abs(self.n) if kind == "refractive_index" else self.intensity()  # for slice_center="max"
    positions = _video_positions(self, normal, kwargs.pop("slice_center", None), data, num_frames)

    kwargs.update(off_screen=True, show=False)
    images = []
    for position in positions:
        pl = draw(self, kind=kind, drawing=drawing, logarithm=logarithm, slice_center=position, **kwargs)
        pl.window_size = window_size
        images.append(pl.screenshot(return_img=True))
        pl.close()
    if back_and_forth:
        images = images + images[-2:0:-1]  # the ends are not repeated: the loop has no stops

    if extension == ".gif":
        # one palette for all the frames, from a mosaic of some of them: the colors do not flicker and
        # only the pixels that change are saved (4 times smaller than a palette per frame)
        sample = images[:: max(1, len(images) // 12)]
        palette = Image.fromarray(np.concatenate(sample, axis=1)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        frames = [Image.fromarray(image).quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0, optimize=True)
    else:
        with tempfile.TemporaryDirectory() as folder:
            for i, image in enumerate(images):
                Image.fromarray(image).save(os.path.join(folder, f"f{i:05d}.png"))
            # VP9 (.webm) or H.264 (.mp4) with yuv420p (utils_drawing.VIDEO_FORMATS); both sizes must be even
            codec, options = VIDEO_FORMATS[extension]
            command = ["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", os.path.join(folder, "f%05d.png")]
            command += EVEN_SIZE + ["-c:v", codec] + options + [path]
            subprocess.run(command, check=True)
    return path


def video_isovalue(self, filename: str, kind: video_isovalue_Options = "refractive_index", **kwargs):
    """Saves a gif with isovalue surfaces of the intensity or the refractive index.

    Args:
        filename (str): filename of the gif.
        kind (str, optional): "intensity" or "refractive_index". Defaults to 'refractive_index'.
        **kwargs: opacity ('sigmoid'), cmap.
    """

    opacity = kwargs.get("opacity", "sigmoid")

    if kind == "intensity":
        data = self.intensity()
        data = data / data.max()
        cmap = kwargs.get("cmap", "hot")
    elif kind == "refractive_index":
        data = np.abs(self.n)
        data = data - data.min()
        data = data / data.max()
        cmap = kwargs.get("cmap", CONF_DRAWING["color_n"])
    else:
        raise ValueError(f"kind must be 'intensity' or 'refractive_index', not {kind!r}")

    _isovalue_gif(pyvista_grid(self, data), filename, opacity, cmap)
