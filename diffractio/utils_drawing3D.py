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

import numpy as np
import pyvista
import pyvista as pv
from PIL import Image
from pyvista.core.utilities.helpers import wrap

from .config import CONF_DRAWING, Draw_pyvista_Options, Draw_XYZ_Options, Jupyter_backend_Options, video_isovalue_Options
from .utils_drawing import log_scale, normalize_draw
from .utils_typing import NDArray

# drawings made of planes: the only ones where the phase, which is cyclic, can be drawn
PLANE_DRAWINGS = ("slices", "projections", "slider")


def load_stl(
    filename: str, has_draw: bool = False, verbose: bool = False
):  # -> tuple[MultiBlock | UnstructuredGrid | DataSet | pyvista_n...:
    """
    load_stl _summary_

    _extended_summary_

    Args:
        filename (str): _description_
        has_draw (bool, optional): _description_. Defaults to False.
        verbose (bool, optional): _description_. Defaults to False.

    Returns:
        _type_: mesh
    """

    mesh = pv.read(filename)

    if has_draw:
        mesh.plot()

    if verbose:
        print(filename)
        print("bounds")
        print(mesh.bounds)
        print("volume")
        print(mesh.volume)
        print("center")
        print(mesh.center)
    return mesh


def pyvista_grid(self, data: NDArray) -> pv.ImageData:
    """Grid of pyvista with the coordinates of a XYZ field.

    x, y and z of pyvista are x, y and z of the field: positions, steps and origin are the same.

    Args:
        self (Scalar_field_XYZ): field with x, y, z.
        data (np.array): values with shape (len(y), len(x), len(z)), as self.u and self.n.

    Returns:
        pv.ImageData: grid with the values in 'scalars'.
    """
    num_x, num_y, num_z = len(self.x), len(self.y), len(self.z)
    grid = pv.ImageData(
        dimensions=(num_x, num_y, num_z),
        spacing=(self.x[1] - self.x[0], self.y[1] - self.y[0], self.z[1] - self.z[0]),
        origin=(self.x[0], self.y[0], self.z[0]),
    )
    # pyvista runs x first, then y, then z: shape (len(z), len(y), len(x)) in C order
    data = np.asarray(data).reshape(num_y, num_x, num_z)
    grid["scalars"] = np.transpose(data, axes=(2, 0, 1)).ravel()
    return grid


def _display_scale(self, scale) -> tuple[float, float, float]:
    """Scale of x, y, z in the drawing.

    None or 'auto': the three axes are drawn with the same length. 'equal': real proportions.
    (sx, sy, sz): given scales.
    """
    if scale is None or (isinstance(scale, str) and scale == "auto"):
        lengths = np.array([self.x[-1] - self.x[0], self.y[-1] - self.y[0], self.z[-1] - self.z[0]])
        return tuple(float(s) for s in lengths.max() / lengths)
    if isinstance(scale, str) and scale == "equal":
        return (1.0, 1.0, 1.0)
    return tuple(scale)


# sliders at the bottom (the toolbar of the 'trame' backend covers the top of the view) and
# vertical scalar bar on the right
SLIDER_POINTS = ((0.1, 0.1), (0.7, 0.1))
# colorbar of the drawings: no "scalars" title, and labels that do not overlap in the small panels
SCALAR_BAR = {"title": "", "fmt": "%.2f", "position_x": 0.2, "width": 0.6}  # last label inside
SLIDER_SCALAR_BAR = {**SCALAR_BAR, "vertical": True, "position_x": 0.85, "position_y": 0.25, "height": 0.6, "width": 0.06}


def _mask_surface(self):
    """Surface of the mask: border of the region where n differs from n_background."""
    inside = np.abs(np.asarray(self.n) - self.n_background) > 1e-6
    if not inside.any():
        return None
    return pyvista_grid(self, inside.astype(float)).contour([0.5], scalars="scalars")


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
    origin = (
        horizontal.min() * right + (vertical.max() + 0.3 * height) * up + (corners.mean(axis=0) @ direction) * direction
    )
    points = origin + local[:, :1] * right + local[:, 1:2] * up
    text.points = points / np.asarray(scale, dtype=float)  # the actors are scaled by set_scale
    pl.add_mesh(text, color=color)
    pl.reset_camera()


# direction from the centre to the camera in the 'iso' view: x up, z (the light) to the right,
# seen from the side of the exit, so the planes of 'slices' do not hide the objects
ISO_DIRECTION = np.array((0.5, 1, 0.3)) / np.linalg.norm((0.5, 1, 0.3))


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


def voxelize_volume_diffractio(self, mesh, refractive_index, check_surface=True):
    """Voxelize mesh into the refractive index of a XYZ mask.

    Points of the grid (x, y, z) inside the mesh get refractive_index; the others n_background.
    The x, y, z coordinates of the mesh are the x, y, z of the mask.

    Args:
        self (Scalar_mask_XYZ): mask with x, y, z.
        mesh (pyvista.DataSet): mesh to voxelize.
        refractive_index (float): refractive index inside the mesh.
        check_surface (bool): check that the surface is closed and manifold. Default True.

    Returns:
        self (Scalar_mask_XYZ): mask with the new refractive index.
        voi (pyvista.RectilinearGrid): grid with 'InsideMesh' in its cells.

    See Also:
        pyvista.voxelize, pyvista.DataSetFilters.select_enclosed_points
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
        # reduce chance for artifacts, see gh-1743
        surface.triangulate(inplace=True)

    # grid with the coordinates of the mask: pyvista runs x first, then y, then z
    voi = pyvista.RectilinearGrid(self.x, self.y, self.z)

    # select_enclosed_points is deprecated in pyvista 0.49; select_interior_points with 'cell_locator' is the same
    # vtkSelectEnclosedPoints
    if hasattr(voi, "select_interior_points"):  # pyvista >= 0.47
        selection = voi.select_interior_points(
            surface, method="cell_locator", check_surface=check_surface, locator_tolerance=0.0
        )
        selected = selection.point_data["selected_points"]
    else:
        selection = voi.select_enclosed_points(surface, tolerance=0.0, check_surface=check_surface)
        selected = selection.point_data["SelectedPoints"]
    inside = np.asarray(selected).astype(bool)
    inside = inside.reshape(len(self.z), len(self.y), len(self.x))
    # to the shape of diffractio: (len(y), len(x), len(z))
    inside = np.transpose(inside, axes=(1, 2, 0))

    # cells within the mesh get refractive_index
    cell_ids = np.unique(voi.extract_points(np.argwhere(np.asarray(selected)))["vtkOriginalCellIds"])
    voi["InsideMesh"] = self.n_background * np.ones(voi.n_cells)
    voi["InsideMesh"][cell_ids] = refractive_index

    self.n = self.n_background + (refractive_index - self.n_background) * inside

    return self, voi


def _slice_center(self, slice_center, data) -> tuple:
    """Position (x, y, z) of the planes: None, centre of the field; 'max', maximum of data; or (x, y, z)."""
    if slice_center is None:
        return ((self.x[-1] + self.x[0]) / 2, (self.y[-1] + self.y[0]) / 2, (self.z[-1] + self.z[0]) / 2)
    if isinstance(slice_center, str) and slice_center == "max":
        iy, ix, iz = np.unravel_index(np.argmax(data), np.shape(data))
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
            scale (None or 'auto': same length of the three axes; 'equal': real proportions;
            or (sx, sy, sz)), slice_center (position (x, y, z) of the planes of 'slices' and
            'projections', and initial position of 'slider'; None: centre of the field; 'max':
            position of the maximum), normal ('x', 'y' or 'z': plane of 'slider'; 'z'),
            isovalue (initial value of 'isovalue'; middle of the range), opacity of 'isovalue'
            (number between 0 and 1),
            sliders (True: in 'projections', a slider in each plane to move it; False),
            draw_borders (True: surface of the mask, where n differs from n_background; lines in
            the planes of 'projections'), border_color ('deepskyblue'), off_screen (True: no
            window), show (False: the drawing is built and saved, but not shown).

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

    # text and grid in black over light backgrounds, in white over dark ones
    text_color = "black" if np.mean(pv.Color(background_color).float_rgb) > 0.5 else "white"

    grid = pyvista_grid(self, data)
    bounds = (self.x[0], self.x[-1], self.y[0], self.y[-1], self.z[0], self.z[-1])

    center = _slice_center(self, kwargs.get("slice_center", None), data if data_center is None else data_center)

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
        pl.add_volume(grid, cmap=cmap, opacity=opacity, shade=False, scalar_bar_args=SCALAR_BAR)
        add_borders(pl)
        set_view(pl, camera_position)

    elif drawing == "clip":
        pl = pv.Plotter(off_screen=off_screen, notebook=notebook)
        pl.add_volume_clip_plane(grid, normal="z", opacity=opacity, cmap=cmap, scalar_bar_args=SCALAR_BAR)
        add_borders(pl)
        set_view(pl, camera_position)

    elif drawing == "slices":
        pl = pv.Plotter(off_screen=off_screen, notebook=notebook)
        pl.add_mesh(
            grid.slice_orthogonal(x=center[0], y=center[1], z=center[2]),
            cmap=cmap,
            clim=clim,
            nan_color=nan_color,
            lighting=False,  # the color is the value, not shaded by the light
            scalar_bar_args=SCALAR_BAR,
        )
        add_borders(pl)
        set_view(pl, camera_position)

    elif drawing == "projections":
        pl = pv.Plotter(shape=(2, 2), off_screen=off_screen, notebook=notebook)
        if clim is None:
            clim = (float(np.min(data)), float(np.max(data)))
        position = list(center)
        # planes of the flat panels and of the 3D panel, and borders of the flat panels
        planes = {normal: grid.slice(normal=normal, origin=position) for normal in "xyz"}
        planes_3D = {normal: grid.slice(normal=normal, origin=position) for normal in "xyz"}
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
                for plane in planes_3D.values():
                    pl.add_mesh(
                        plane, cmap=cmap, clim=clim, nan_color=nan_color, lighting=False, scalar_bar_args=SCALAR_BAR
                    )
                add_borders(pl)
                set_view(pl, camera, bounds)
            else:
                pl.add_mesh(
                    planes[normal], cmap=cmap, clim=clim, nan_color=nan_color, lighting=False, show_scalar_bar=False
                )
                if borders[normal] is not None:
                    allow_empty = pl.theme.allow_empty_mesh
                    pl.theme.allow_empty_mesh = True  # the plane may not cut the mask
                    try:
                        pl.add_mesh(borders[normal], color=border_color, line_width=2)
                    finally:
                        pl.theme.allow_empty_mesh = allow_empty
                set_view(pl, camera, planes[normal].bounds, parallel=True)
            _add_title_3d(pl, title, scale, color=text_color)
            if normal is not None and kwargs.get("sliders", False) is True:
                pl.camera.zoom(0.8)  # room below the plane for the slider and its title

        if kwargs.get("sliders", False) is True:

            def move_planes(value, normal):
                axis = "xyz".index(normal)
                coordinates = (self.x, self.y, self.z)[axis]
                # slightly inside the box: a cut just at its border may be empty
                margin = 1e-6 * (coordinates[-1] - coordinates[0])
                position[axis] = min(max(value, coordinates[0] + margin), coordinates[-1] - margin)
                planes[normal].copy_from(grid.slice(normal=normal, origin=position))
                planes_3D[normal].copy_from(grid.slice(normal=normal, origin=position))
                if borders[normal] is not None:
                    borders[normal].copy_from(mask_surface.slice(normal=normal, origin=position))
                # the plane has moved in depth: otherwise it may be out of the clipping range of
                # the camera and disappear
                for renderer in pl.renderers:
                    renderer.reset_camera_clipping_range()

            for (row, column), title, normal, camera in panels[:3]:
                pl.subplot(row, column)
                axis = "xyz".index(normal)
                coordinates = (self.x, self.y, self.z)[axis]
                pl.add_slider_widget(
                    lambda value, normal=normal: move_planes(value, normal),
                    [coordinates[0], coordinates[-1]],
                    value=position[axis],
                    title=f"{normal} (um)",
                    fmt="%.1f",
                    color=text_color,
                    pointa=(0.1, 0.12),  # high enough for the title below the slider
                    pointb=(0.9, 0.12),
                    style="modern",
                    interaction_event="always",
                )

    elif drawing == "slider":
        normal = kwargs.get("normal", "z")
        axis = "xyz".index(normal)
        coordinates = (self.x, self.y, self.z)[axis]
        if clim is None:
            clim = (float(np.min(data)), float(np.max(data)))

        pl = pv.Plotter(off_screen=off_screen, notebook=notebook)
        pl.add_mesh(grid.outline(), color=text_color)
        plane = grid.slice(normal=normal, origin=center)
        pl.add_mesh(plane, cmap=cmap, clim=clim, nan_color=nan_color, lighting=False, scalar_bar_args=SLIDER_SCALAR_BAR)
        add_borders(pl)

        def move_plane(value):
            origin = list(center)
            # slightly inside the box: a cut just at its border may be empty
            margin = 1e-6 * (coordinates[-1] - coordinates[0])
            origin[axis] = min(max(value, coordinates[0] + margin), coordinates[-1] - margin)
            plane.copy_from(grid.slice(normal=normal, origin=origin))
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
        pl.add_mesh(grid.outline(), color=text_color)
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
    return _save_and_show(pl, filename, kwargs.get("show", True), jupyter_backend)


def _save_and_show(pl, filename: str, show: bool, jupyter_backend):
    """Saves the drawing (html, png or svg, by the extension of filename) and shows it (unless show is False)."""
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

    return pl


def panels_data(components: list, logarithm: float = 0.0) -> list:
    """Components drawn together in panels (|Ex|^2, |Ey|^2, |Ez|^2; S0, S1, S2, S3), divided by their common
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
        components (list): real arrays with the shape of the field (len(y), len(x), len(z)), as |Ex|^2, |Ey|^2,
            |Ez|^2 or S0, S1, S2, S3. They are divided by their common maximum modulus (see panels_data).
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
            slice_center (None: centre; 'max': maximum of the sum of the components without sign; or (x, y, z)),
            draw_borders, border_color, off_screen, show, as in draw; window_size ((500 * number of panels, 500)
            pixels).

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
    center = _slice_center(self, kwargs.get("slice_center", None), sum(unsigned) if unsigned else components[0])
    # a colorbar in the last panel of each group (without and with sign); different titles, as pyvista joins the
    # ranges of the colorbars with the same title
    last = {has_sign: i for i, has_sign in enumerate(signed)}

    window_size = kwargs.get("window_size", (500 * len(data), 500))  # square panels
    pl = pv.Plotter(
        shape=(1, len(data)), off_screen=kwargs.get("off_screen", None), notebook=notebook, window_size=window_size
    )
    for i, (values, title) in enumerate(zip(data, titles)):
        pl.subplot(0, i)
        grid = pyvista_grid(self, values)
        has_sign = signed[i]
        options = {
            "cmap": cmap_signed if has_sign else cmap,
            "clim": (-1.0, 1.0) if has_sign else (0.0, 1.0),  # the same in all the panels of a group
            "show_scalar_bar": i == last[has_sign],
            "scalar_bar_args": {**SCALAR_BAR, "title": " " if has_sign else ""},
        }
        if drawing == "slices":
            pl.add_mesh(grid.slice_orthogonal(x=center[0], y=center[1], z=center[2]), lighting=False, **options)
        else:
            pl.add_volume(grid, opacity=opacity_signed if has_sign else opacity, shade=False, **options)
        if mask_surface is not None:
            pl.add_mesh(mask_surface, color=border_color, opacity=0.3)

        pl.set_scale(*scale, reset_camera=False)
        if has_grid is True:
            bounds = (self.x[0], self.x[-1], self.y[0], self.y[-1], self.z[0], self.z[-1])
            pl.show_grid(axes_ranges=list(bounds), xtitle="x (um)", ytitle="y (um)", ztitle="z (um)", color=text_color)
        if camera_position == "iso":
            _view_isometric(pl)
        else:
            pl.camera_position = camera_position
        pl.reset_camera()
        _add_title_3d(pl, title, scale, color=text_color)

    pl.link_views()  # the same camera in all the panels
    pl.set_background(background_color, all_renderers=True)
    return _save_and_show(pl, filename, kwargs.get("show", True), jupyter_backend)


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

    path = os.path.abspath(os.path.expanduser(filename))
    if not path.endswith(".html"):
        path = path + ".html"
    os.makedirs(os.path.dirname(path), exist_ok=True)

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
    """Saves a gif (or mp4) with the planes of 'slices' or 'projections' moving through the field.

    The plane normal to the axis normal goes from one side of the field to the other (and back, if
    back_and_forth); the other two planes stay at slice_center. The camera does not move.

    Args:
        filename (str): name of the file, .gif or .mp4 (needs the program ffmpeg). The directories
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
    if extension not in (".gif", ".mp4"):
        raise ValueError(f"video_slices: filename must be .gif or .mp4, not {extension!r}")
    if extension == ".mp4" and shutil.which("ffmpeg") is None:
        raise RuntimeError("video_slices: an mp4 needs the program ffmpeg; save a .gif instead")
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
        frames[0].save(
            path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0, optimize=True
        )
    else:
        with tempfile.TemporaryDirectory() as folder:
            for i, image in enumerate(images):
                Image.fromarray(image).save(os.path.join(folder, f"f{i:05d}.png"))
            # H.264 with yuv420p, which browsers play; both sizes must be even
            command = ["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", os.path.join(folder, "f%05d.png")]
            command += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", path]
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

