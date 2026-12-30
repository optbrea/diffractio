# !/usr/bin/env python3


# ----------------------------------------------------------------------
# Name:        utils_drawing.py
# Purpose:     Utility functions for drawing operations
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""Functions for drawing"""

# flake8: noqa


import os
import warnings
from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.colors import is_color_like
from matplotlib.layout_engine import ConstrainedLayoutEngine, PlaceHolderLayoutEngine

from .__init__ import degrees, mm
from .config import CONF_DRAWING, bool_raise_exception
from .utils_common import is_empty
from .utils_optics import field_parameters
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt

MAX_DECADES = 20  # largest logarithm (decades) in log_scale

# codec and options of ffmpeg for each kind of video. Even sizes: yuv420p needs them.
# .webm (VP9): browsers, readthedocs and VS Code. .mp4 (H.264): browsers and readthedocs, but not VS Code.
# .avi: the default codec of ffmpeg (does not play in browsers).
VIDEO_FORMATS = {
    ".webm": ("libvpx-vp9", ["-pix_fmt", "yuv420p", "-b:v", "0", "-crf", "34", "-row-mt", "1", "-cpu-used", "4"]),
    ".mp4": ("libx264", ["-pix_fmt", "yuv420p"]),
    ".avi": ("mpeg4", []),
}
EVEN_SIZE = ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]


def video_writer(filename: str, fps: float):
    """Writer of matplotlib for a video, chosen by the extension of filename.

    Args:
        filename (str): .webm (VP9, plays in browsers, readthedocs and VS Code), .mp4 (H.264 with yuv420p: browsers
            and readthedocs, not VS Code), .avi or .gif (Pillow, without ffmpeg).
        fps (float): frames per second.

    Returns:
        matplotlib.animation.AbstractMovieWriter: writer for animation.save or writer.saving.
    """
    from matplotlib import animation

    extension = os.path.splitext(filename)[1].lower()
    if extension == ".gif":
        return animation.PillowWriter(fps=fps)
    if extension not in VIDEO_FORMATS:
        raise ValueError(f"video: the file must be .webm, .mp4, .avi or .gif, not {extension!r}")
    if not animation.FFMpegWriter.isAvailable():
        raise RuntimeError(f"video: a {extension} file needs the program ffmpeg; save a .gif instead")
    codec, options = VIDEO_FORMATS[extension]
    return animation.FFMpegWriter(fps=fps, codec=codec, extra_args=options + EVEN_SIZE)

# labels of the axes of the drawings: positions in um
X_LABEL = r"x ($\mu$m)"
Y_LABEL = r"y ($\mu$m)"
Z_LABEL = r"z ($\mu$m)"

# units of the electromagnetic magnitudes (SI; positions in um)
UNITS = {
    "E": "V/m",
    "H": "A/m",
    "E2": r"V$^2$/m$^2$",
    "H2": r"A$^2$/m$^2$",
    "S": r"W/m$^2$",
    "u": r"J/m$^3$",
    "J": r"A/m$^2$",
    "q": r"W/m$^3$",
    "angle": r"$^\circ$",
}


COLORBAR_SHRINK = 0.8  # length of the colorbars / width of the images below which they are
COLORBAR_ASPECT = 20  # length / thickness of a colorbar under one image (x the number of images it spans)
COLORBAR_PAD = 0.03  # gap between the images and the colorbar, in fraction of the images (B180)
COLORBAR_PAD_WITHOUT_LAYOUT = {"horizontal": 0.25, "vertical": 0.05}  # the same, in a figure without layout engine


COLORBAR_ORIENTATIONS = ("vertical", "horizontal")
_colorbar_orientation = "horizontal"  # orientation of add_colorbar, set by colorbar_setting; None: no colorbars


def ellipse_color(color_line, Ex: complex, Ey: complex):
    """Color of a polarization ellipse, according to its sense of rotation.

    Args:
        color_line: a color of matplotlib, for all the ellipses; (right, left) or (right, left, linear), the colors of
            the right-handed, left-handed and linear polarizations (linear: white by default); or 'handedness', which
            is ('cyan', 'lime', 'white').
        Ex, Ey (complex): electric field at the point.

    Returns:
        color of matplotlib. The handedness follows py_pol: (1, i) is right-handed (S3 < 0) and (1, -i) is left-handed.
        It is drawn as linear when ``|S3| / S0`` < 0.01.
    """
    if isinstance(color_line, str) and color_line == "handedness":
        color_line = ("cyan", "lime", "white")
    if is_color_like(color_line):
        return color_line
    if isinstance(color_line, str) or len(color_line) not in (2, 3) or not all(is_color_like(c) for c in color_line):
        raise ValueError(
            f"color_line = {color_line!r}: it must be a color, (right, left), (right, left, linear) or 'handedness'."
        )
    right, left, linear = (*color_line, "white")[:3]
    S0 = abs(Ex) ** 2 + abs(Ey) ** 2
    S3 = 2 * np.imag(Ex * np.conjugate(Ey))
    if abs(S3) < 0.01 * S0 or S0 == 0:
        return linear
    return right if S3 < 0 else left


def colorbar_option(colorbar=True, default: str = "vertical", function: str = "draw", **deprecated) -> str | None:
    """Orientation of the colorbar of a drawing, from its option colorbar (the same in all the drawings).

    Args:
        colorbar (bool, str or None): False or None: without colorbar; True: the usual orientation of the
            drawing (default); 'vertical' or 'horizontal'.
        default (str): usual orientation of the drawing.
        function (str): name of the drawing, for the messages.
        **deprecated: old names of the option (has_colorbar, colorbar_kind), removed in 2.2: if one is not None,
            its value is used instead of colorbar, with a DeprecationWarning. B153

    Returns:
        str | None: 'vertical', 'horizontal' or None (without colorbar).
    """
    for name, value in deprecated.items():
        if value is not None:
            warnings.warn(
                f"{function}: {name} is deprecated and will be removed in 2.2, use colorbar "
                "(False, True, 'vertical' or 'horizontal').",
                DeprecationWarning,
                stacklevel=3,
            )
            colorbar = value

    if colorbar is None or colorbar is False or (isinstance(colorbar, str) and colorbar in ("", "False")):
        return None  # "" and "False" were values of has_colorbar and colorbar_kind
    if colorbar is True:
        return default
    if isinstance(colorbar, str) and colorbar in COLORBAR_ORIENTATIONS:
        return colorbar
    raise ValueError(f"{function}: colorbar must be False, True, 'vertical' or 'horizontal', not {colorbar!r}")


@contextmanager
def colorbar_setting(orientation: str | None):
    """Orientation of the colorbars drawn with add_colorbar inside the block (None: without colorbars).

    The vector drawings have many panels and colorbars: their option colorbar is applied with this block
    around the whole drawing.
    """
    global _colorbar_orientation
    previous = _colorbar_orientation
    _colorbar_orientation = orientation
    try:
        yield
    finally:
        _colorbar_orientation = previous


def add_colorbar(image, ax=None, label: str = "", ticks=None, fig=None):
    """Colorbar of the drawings: horizontal, below the images it refers to, and with the same thickness
    relative to one image in all the drawings. Inside colorbar_setting('vertical') it is vertical, at the right
    of the images, and inside colorbar_setting(None) it is not drawn.

    Args:
        image: matplotlib image of the colorbar.
        ax (Axes or array of Axes): images below which the colorbar is drawn (one, a row, or all the figure).
            None: the current axes.
        label (str): label of the colorbar (colorbar_label).
        ticks (list | None): ticks of the colorbar.
        fig (Figure | None): figure. None: the figure of the axes.

    Returns:
        Colorbar, or None without colorbar.
    """
    if _colorbar_orientation is None:
        return None
    if ax is None:
        ax = plt.gca()
    axes = np.atleast_1d(ax).ravel()
    if fig is None:
        fig = axes[0].figure
    rows = len({round(a.get_position().y0, 3) for a in axes})  # images one above the other
    columns = len({round(a.get_position().x0, 3) for a in axes})  # images side by side
    # height / width of the group of images of the colorbar, when they have a fixed aspect ('scaled')
    scaled = all(a.get_aspect() == 1.0 for a in axes)
    height_width = _height_width(axes[0]) * rows / columns if scaled else 1.0
    # a colorbar along a short side of the images would be too short: all that side and only 3 ticks
    if _colorbar_orientation == "vertical":
        short = height_width < 1 / 1.5
    else:
        short = height_width > 1.5

    # Layout 'compressed' (B180): an image with a fixed aspect ('scaled') is smaller than its axes, and without
    # it the colorbar was as long as the axes, longer than the image and far from it (much white space).
    # 'compressed' places the images and their colorbars together. Not with one vertical colorbar for each of
    # several images in a row (e.g. stokes), where the images became very small, nor with a horizontal colorbar
    # below narrow images, where the colorbar was too short to read its numbers.
    one_colorbar_for_all = len(axes) >= _number_of_cells(axes[0])
    if _colorbar_orientation == "horizontal":
        if not short:
            _set_compressed_layout(fig)
        short = short and _is_compressed(fig)
    elif one_colorbar_for_all:
        _set_compressed_layout(fig)
    # with a layout engine the gap is small; without it, a fraction of the height of the images: room for the
    # ticks and the label of the axis x
    with_layout = isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine)
    pad = COLORBAR_PAD if with_layout else COLORBAR_PAD_WITHOUT_LAYOUT[_colorbar_orientation]

    if _colorbar_orientation == "vertical":
        colorbar = fig.colorbar(
            image,
            ax=ax,
            orientation="vertical",
            location="right",
            shrink=1.0 if short else COLORBAR_SHRINK,
            aspect=COLORBAR_ASPECT * rows,
            pad=pad,
            ticks=ticks,
            label=label,
        )
    else:
        # wide images: the space kept for the colorbar (by default 15 % of the axes) is reduced, otherwise it
        # remains as a gap between the images and the colorbar
        wide = min(1.0, max(0.4, 1.5 * height_width))
        colorbar = fig.colorbar(
            image,
            ax=ax,
            orientation="horizontal",
            location="bottom",
            shrink=1.0 if short else COLORBAR_SHRINK,
            fraction=0.15 * wide,
            aspect=COLORBAR_ASPECT * columns / wide,
            pad=pad,
            ticks=ticks,
            label=label,
        )
    if short and ticks is None:
        colorbar.locator = plt.MaxNLocator(nbins=3)
    return colorbar


def _number_of_cells(ax) -> int:
    """Number of images of the grid of subplots of some axes (1 for an axes without grid). The images drawn
    later are counted too (e.g. the colorbar of the first image of stokes is drawn before the others)."""
    spec = ax.get_subplotspec()
    if spec is None:
        return 1
    rows, columns = spec.get_gridspec().get_geometry()
    return rows * columns


def panels_layout(layout: tuple[int, int] | str | None, num_panels: int) -> tuple[int, int]:
    """Rows and columns of the panels of a drawing.

    Args:
        layout (tuple, str or None): (rows, columns), or a text as '2x2'. None: all the panels in a row.
        num_panels (int): number of panels to draw.

    Returns:
        tuple: (rows, columns)
    """
    if layout is None:
        return 1, num_panels
    try:
        rows, columns = (int(n) for n in (layout.lower().split("x") if isinstance(layout, str) else layout))
    except (TypeError, ValueError):
        raise ValueError(f"layout must be (rows, columns) or a text as '2x2', not {layout!r}") from None
    if rows < 1 or columns < 1 or rows * columns < num_panels:
        raise ValueError(f"layout {layout!r} has not enough places for {num_panels} panels")
    return rows, columns


def _set_compressed_layout(fig) -> bool:
    """Layout 'compressed' for a figure (B180). matplotlib does not allow it in a figure that already has a
    colorbar placed without it: that figure keeps its layout.

    Returns:
        bool: True if the figure has the layout 'compressed'.
    """
    if not _is_compressed(fig):
        try:
            fig.set_layout_engine("compressed")
        except RuntimeError:  # colorbars placed without layout engine
            pass
    return _is_compressed(fig)


def _is_compressed(fig) -> bool:
    """True if the figure has the layout 'compressed' ('constrained' with compress=True)."""
    engine = fig.get_layout_engine()
    return isinstance(engine, ConstrainedLayoutEngine) and getattr(engine, "_compress", False)


def _without_layout_engine(fig) -> bool:
    """True if the figure has no layout engine (after tight_layout matplotlib leaves a 'placeholder')."""
    engine = fig.get_layout_engine()
    return engine is None or isinstance(engine, PlaceHolderLayoutEngine)


def _height_width(ax) -> float:
    """Height / width of the data shown in some axes (1 for a square image)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return abs(y1 - y0) / abs(x1 - x0) if x1 != x0 else 1.0


def tight_layout(fig=None):
    """plt.tight_layout(), only in a figure without layout engine: in a figure with layout 'compressed' (the
    horizontal colorbars, B180) tight_layout would undo it.

    Args:
        fig (Figure | None): figure. None: the current figure.
    """
    if fig is None:
        fig = plt.gcf()
    if _without_layout_engine(fig):
        fig.tight_layout()


def subplots_adjust(*args, fig=None, **kwargs):
    """plt.subplots_adjust(), only in a figure without layout engine (see tight_layout, B180)."""
    if fig is None:
        fig = plt.gcf()
    if _without_layout_engine(fig):
        fig.subplots_adjust(*args, **kwargs)


def colorbar_label(magnitude: str, unit: str = "", logarithm: float = 0, normalize: bool | str = False) -> str:
    """Label of a colorbar: the magnitude and its units, or the scale when it has no units.

    Args:
        magnitude (str): name or symbol of the magnitude, e.g. r"$|E|^2$".
        unit (str): units of the magnitude (UNITS), "" if it has none.
        logarithm (float): decades of the logarithmic scale (log_scale), 0 if linear: the values are relative
            (0 to 1) and have no units.
        normalize (bool or str): normalization of normalize_draw: the values have no units.

    Returns:
        str: e.g. "$|E|^2$ (V$^2$/m$^2$)", "$|E|^2$ (log, 2 decades)", "$|E|^2$ (normalized)".
    """
    if logarithm and logarithm > 0:
        decades = 1 if logarithm is True else logarithm
        return f"{magnitude} (log, {decades:g} decade{'s' if decades != 1 else ''})"
    if normalize not in (False, None, ""):
        return f"{magnitude} (normalized)"
    return f"{magnitude} ({unit})" if unit else magnitude



def phase_colormap(cmap=None):
    """Colormap for the phase, with the pixels without light (NaN) in CONF_DRAWING['color_no_light'].

    In a cyclic colormap phase 0 has a colour, so the pixels without light are NaN and not 0.

    Args:
        cmap (str or Colormap): colormap; None or "": CONF_DRAWING['color_phase'].

    Returns:
        Colormap
    """
    if cmap in (None, "", []):
        cmap = CONF_DRAWING["color_phase"]
    cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    return cmap.with_extremes(bad=CONF_DRAWING["color_no_light"])


def draw2D(
    image: NDArrayFloat,
    x: NDArrayFloat,
    y: NDArrayFloat,
    xlabel: str = r"$x  (\mu m)$",
    ylabel: str = r"$y  (\mu m)$",
    title: str = "",
    color: str = "YlGnBu",  # YlGnBu  seismic
    interpolation: str = "bilinear",  # 'bilinear', 'nearest'
    scale: str = "scaled",
    reduce_matrix: str = "standard",
    range_scale: str = "um",
    verbose: bool = False,
) -> tuple:
    """makes a drawing of XY

    Args:
        image (numpy.array): image to draw
        x (numpy.array): positions x
        y (numpy.array): positions y
        xlabel (str): label for x
        ytlabel (str): label for y
        title (str): title
        color (str): color
        interpolation (str): 'bilinear', 'nearest'
        scale (str): kind of axis (None, 'equal', 'scaled', etc.)
        range_scale (str): 'um' o 'mm'
        verbose (bool): if True prints information

    Returns:
        id_fig: handle of figure
        IDax: handle of axis
        IDimage: handle of image
    """
    # the rows of image are y
    image = _reduce_image(image, reduce_matrix, verbose)

    id_fig = plt.figure()
    IDax = id_fig.add_subplot(111)

    if range_scale == "um":
        extension = (x[0], x[-1], y[0], y[-1])
    else:
        extension = (x[0] / mm, x[-1] / mm, y[0] / mm, y[-1] / mm)
        xlabel = "x (mm)"
        ylabel = "y (mm)"

    IDimage = plt.imshow(image, interpolation=interpolation, aspect="auto", origin="lower", extent=extension)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.suptitle(title)
    plt.axis(extension)
    set_scale(IDax, scale)
    IDimage.set_cmap(color)
    plt.tight_layout()
    return id_fig, IDax, IDimage


def set_scale(ax, scale: str | None):
    """Scale of the axes of a drawing. B227

    Args:
        ax: axes of matplotlib
        scale (str): 'scaled' (same scale in both axes, the box changes), 'equal' (same scale, the limits change),
            'auto'... '' or None: it does not change. In subplots that share both axes, the limits cannot change, and
            'equal' is drawn as 'scaled'.
    """
    if is_empty(scale):
        return
    if scale == "equal":
        shared = [group.get_siblings(ax) for group in (ax.get_shared_x_axes(), ax.get_shared_y_axes())]
        if all(len(siblings) > 1 for siblings in shared):
            scale = "scaled"
    ax.axis(scale)


def _reduce_image(image, reduce_matrix="standard", verbose: bool = False):
    """Takes less points of large images, to draw them faster.

    Args:
        image (numpy.array): 2D image
        reduce_matrix (str or (int, int)): 'standard': between 500 and 1000 points in each axis, if it has more.
            (int, int): steps in the first and in the second axis of image. "" or None: all the points
        verbose (bool): if True prints the size
    """
    if is_empty(reduce_matrix):
        steps = 1, 1
    elif reduce_matrix == "standard":
        # each axis with its own number of points. B226
        steps = [max(1, num // 500) for num in image.shape]
    else:
        steps = reduce_matrix
    image = image[:: steps[0], :: steps[1]]

    if verbose is True:
        print(f"image size {image.shape}")
    return image


def draw2D_axes(
    image,
    x,
    y,
    ax=None,
    xlabel=r"x ($\mu$m)",
    ylabel=r"y ($\mu$m)",
    title="",
    cmap="YlGnBu",  # YlGnBu  seismic
    interpolation="bilinear",  # 'bilinear', 'nearest'
    scale="scaled",
    reduce_matrix="standard",
    range_scale="um",
    verbose=False,
):
    """Draws an image in the given axes. Used by the vector fields: it is draw2D_XY and draw2D_xz.

    Args:
        image (numpy.array): image to draw, with shape (len(x), len(y))
        x (numpy.array): positions of the horizontal axis (x in XY, z in XZ)
        y (numpy.array): positions of the vertical axis (y in XY, x in XZ)
        ax (): axis. If None, in a new figure
        xlabel (str): label for x
        ylabel (str): label for y
        title (str): title
        cmap (str): colormap
        interpolation (str): 'bilinear', 'nearest'
        scale (str): kind of axis ('', 'equal', 'scaled', etc.)
        reduce_matrix (str or (int, int)): see _reduce_image
        range_scale (str): 'um' o 'mm'
        verbose (bool): if True prints information

    Returns:
        id_fig: handle of figure
        IDax: handle of axis
        IDimage: handle of image
    """
    image = _reduce_image(image, reduce_matrix, verbose)

    if ax is None:
        id_fig = plt.figure()
        ax = id_fig.add_subplot(111)
    else:
        id_fig = None

    if range_scale == "um":
        extension = (x[0], x[-1], y[0], y[-1])
    else:
        extension = (x[0] / mm, x[-1] / mm, y[0] / mm, y[-1] / mm)
        xlabel = "x (mm)"
        ylabel = "y (mm)"

    IDimage = ax.imshow(image.transpose(), interpolation=interpolation, aspect="auto", origin="lower", extent=extension)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    set_scale(ax, scale)

    IDimage.set_cmap(cmap)

    return id_fig, ax, IDimage


def phase_with_light(E, intensity, percentage_intensity: float | None = None):
    """Phase of a field for the drawings, in degrees, and nan (CONF_DRAWING['color_no_light']) where there is no light.

    Args:
        E (numpy.array): complex field
        intensity (numpy.array): intensity, or amplitude, compared with its maximum
        percentage_intensity (float | None): minimum, relative to the maximum. If None, that of CONF_DRAWING
    """
    if percentage_intensity is None:
        percentage_intensity = CONF_DRAWING["percentage_intensity"]
    phase = np.angle(E) / degrees
    phase[intensity < percentage_intensity * intensity.max()] = np.nan
    return phase


def row_of_field(field, name: str, logarithm, normalize, draw_z: bool = True, squared: bool = False):
    """Row of draw_components with the components of E or H.

    Args:
        field (Vector_field_XY | Vector_field_XZ): field
        name (str): 'E' or 'H'
        logarithm, normalize
        draw_z (bool): if False, only the components x and y. The limits are always those of the three components
        squared (bool): if True, ``|E|^2``, else the real part, with symmetric limits (B117)
    """
    components = [getattr(field, name + c) for c in "xyz"]
    components = [np.abs(F) ** 2 if squared else np.real(F) for F in components]
    components = normalize_draw_group(components, logarithm, normalize)
    maximum = np.max(np.abs(components))

    if squared:
        titles = [f"{name}$_{c}^2$" for c in "xyz"]
        label = colorbar_label(f"$|{name}_i|^2$", UNITS[name + "2"], logarithm, normalize)
    else:
        titles = [f"{name}$_{c}$" for c in "xyz"]
        label = colorbar_label(f"Re(${name}_i$)", UNITS[name], logarithm, normalize)
    num = 3 if draw_z is True else 2
    return components[:num], titles[:num], 0 if squared else -maximum, maximum, label


def draw_components(
    field, rows: list, x, y, xlabel: str, ylabel: str, cmap: str, figsize: tuple, draw_borders: bool, scale: str, **kwargs
):
    """Drawings of the components of E and H of Vector_field_XY and Vector_field_XZ: a row for each field, with the
    same limits and one colorbar for each row, since they have different units (B85).

    Args:
        field (Vector_field_XY | Vector_field_XZ): field, to draw its borders
        rows (list): (components, titles, minimum, maximum, label of the colorbar) of each row. The components are
            real arrays with shape (len(x), len(y))
        x, y (numpy.array): positions of the horizontal and vertical axes
        xlabel, ylabel (str): labels, only in the panels of the bottom and of the left
        cmap (str): colormap
        figsize (tuple): size of the figure, in units of rcParams["figure.figsize"]
        draw_borders (bool): draws the borders of the objects. kwargs: options of draw_edges
        scale (str): see set_scale

    Returns:
        fig, axs: axs is an array of one or two dimensions, as in plt.subplots
    """
    tx, ty = rcParams["figure.figsize"]
    fig, axs = plt.subplots(
        layout="constrained",
        nrows=len(rows),
        ncols=len(rows[0][0]),
        sharex=True,
        sharey=True,
        squeeze=False,
        figsize=(figsize[0] * tx, figsize[1] * ty),
    )
    for i, (components, titles, minimum, maximum, label) in enumerate(rows):
        for j, (component, title) in enumerate(zip(components, titles)):
            _, _, id_image = draw2D_axes(
                component,
                x,
                y,
                ax=axs[i, j],
                xlabel=xlabel if i == len(rows) - 1 else "",
                ylabel=ylabel if j == 0 else "",
                title=title,
                cmap=cmap,
                scale=scale,
            )
            draw_edges(field, axs[i, j], draw_borders, **kwargs)
            id_image.set_clim(minimum, maximum)
        add_colorbar(id_image, axs[i, :], label=label)
    return fig, axs[0] if len(rows) == 1 else axs


def draw_several_fields(
    fields: list,
    titles: tuple[str] | str = "",
    title: str = "",
    figsize: tuple[float, float] | None = None,
    kinds: tuple[str] | str = "",
    logarithm: tuple[float] | float = False,
    normalize: bool | str = False,
    colorbar: bool | str | None = True,
    layout: tuple[int, int] | str | None = None,
    scale: str = "",
):
    """Draws several fields in subplots, to compare them. Each one has its own color scale.

    Args:
        fields (tuple): list with several scalar fields, masks or sources: XY, XZ, RZ (images, z is horizontal),
            X, Z or R (lines). They can be of different kinds.
        titles (tuple): list with titles
        title (str): suptitle
        figsize (tuple or None): size of the figure. If None, according to the number of fields.
        kinds (tuple or str): kind of each drawing, or one for all: 'intensity' (default), 'amplitude', 'phase',
            'real_field' (or 'real'). The phase is in degrees.
        logarithm (float | tuple): if > 0, decades of the logarithmic scale (see log_scale), one for all the
            fields or one for each field
        normalize (bool or str): False, True or 'maximum' (maximum of each field = 1), 'mean'. Not for 'phase'.
        colorbar (bool, str or None): False: without colorbars; True: one horizontal colorbar under each
            field; 'vertical' or 'horizontal'.
        layout (tuple, str or None): (rows, columns), or a text as '2x2'. None: according to the number of fields,
            with 3 columns at most.
        scale (str): 'scaled' or 'equal' (the same): real proportions in the images XZ and RZ, as in their draw.
            '' (default): they fill the panel. The images XY always have real proportions, and the lines do not use it.

    Returns:
        tuple: figure, list with the axes of the fields
    """
    orientation = colorbar_option(colorbar, "horizontal", "draw_several_fields")

    def axes_of(u):
        return "".join(name for name in "rxyz" if hasattr(u, name))

    if scale not in ("", "scaled", "equal"):
        raise ValueError(f"draw_several_fields: scale must be '', 'scaled' or 'equal', not {scale!r}")

    num_fields = len(fields)
    if num_fields == 0:
        raise ValueError("draw_several_fields: there are no fields to draw")
    for u in fields:
        if not hasattr(u, "u") or axes_of(u) not in ("x", "z", "r", "xy", "xz", "rz"):
            raise TypeError(
                f"draw_several_fields: the fields must be scalar in X, Z, R, XY, XZ or RZ, not {type(u).__name__}"
            )

    def one_for_each(values, name):
        if isinstance(values, str) or np.isscalar(values):
            return [values] * num_fields
        if len(values) < num_fields:
            raise ValueError(f"draw_several_fields: {len(values)} {name} for {num_fields} fields")
        return values

    titles = one_for_each(titles, "titles")
    kinds = one_for_each("intensity" if is_empty(kinds) else kinds, "kinds")
    logarithm = one_for_each(logarithm, "logarithm")

    colormaps = {
        "intensity": CONF_DRAWING["color_intensity"],
        "amplitude": CONF_DRAWING["color_amplitude"],
        "phase": phase_colormap(CONF_DRAWING["color_phase"]),
        "real_field": CONF_DRAWING["color_real"],
        "real": CONF_DRAWING["color_real"],
    }
    for kind in kinds:
        if kind not in colormaps:
            raise ValueError(
                f"draw_several_fields: kind must be 'intensity', 'amplitude', 'phase' or 'real_field', not {kind!r}"
            )

    if layout is None:
        num_columns = 2 if num_fields == 4 else min(num_fields, 3)
        num_rows = -(-num_fields // num_columns)
        sizes = {1: (10, 8), 2: (10, 5), 3: (11, 5), 4: (9, 7)}
        size = sizes.get(num_fields, (12, 4.5 * num_rows))
    else:
        num_rows, num_columns = panels_layout(layout, num_fields)
        size = (4 * num_columns, 4.5 * num_rows)

    fig = plt.figure(figsize=size if figsize is None else figsize, facecolor="w", edgecolor="k")
    axes = []
    for i, (u, kind) in enumerate(zip(fields, kinds)):
        axes.append(fig.add_subplot(num_rows, num_columns, i + 1))
        names = axes_of(u)
        amplitude, intensity, phase = field_parameters(u.u, has_amplitude_sign=len(names) == 2)
        dark = intensity < CONF_DRAWING["percentage_intensity"] * intensity.max()

        if kind == "phase":
            data = phase / degrees
            data[dark] = np.nan  # no light
        else:
            if kind == "intensity":
                data = intensity
            elif kind == "amplitude":
                data = amplitude
            else:
                data = np.where(dark, 0, np.real(u.u))
            data = normalize_draw(data, logarithm[i], normalize)

        if titles[i] != "":
            plt.title(titles[i], fontsize=24)

        if len(names) == 1:
            position = getattr(u, names)
            plt.plot(position, data, "k")
            plt.xlim(position[0], position[-1])
            plt.xlabel(rf"{names} ($\mu m$)")
            if kind == "phase":
                plt.ylim(-180, 180)
            elif kind in ("intensity", "amplitude"):
                plt.ylim(bottom=0)
            continue

        horizontal, vertical = (u.x, u.y) if names == "xy" else (u.z, getattr(u, names[0]))
        extension = (horizontal.min(), horizontal.max(), vertical.min(), vertical.max())
        plt.imshow(
            data if names == "xy" else data.T,
            interpolation="bilinear",
            aspect="auto",
            origin="lower",
            extent=extension,
            cmap=colormaps[kind],
        )
        if names == "xy":
            plt.axis("scaled")
        else:
            plt.xlabel(r"z ($\mu m$)")
            plt.ylabel(rf"{names[0]} ($\mu m$)")
            if scale != "":
                plt.axis("scaled")  # 'equal' of matplotlib changes the limits
        plt.axis(extension)
        if orientation is not None:
            # under the label of z in XZ and RZ
            place = {"pad": 0.2} if names != "xy" and orientation == "horizontal" else {}
            plt.colorbar(orientation=orientation, fraction=0.046, **place)
        if kind == "phase":
            plt.clim(-180, 180)

    plt.suptitle(title, fontsize=26)
    if any(axes_of(u) != "xy" for u in fields):  # place for the labels
        fig.tight_layout()
    return fig, axes


def log_scale(u, logarithm: float, reference: float | None = None):
    """Logarithmic scale for drawing, independent of the units of u (B83).

    log(1 + L ``|u|`` / reference) / log(1 + L), with L = 10**logarithm and the sign of u: the result is in
    [-1, 1]. logarithm is the number of decades seen below the maximum: a value 10**-k of the maximum is
    drawn at about (logarithm - k) / logarithm when k is well below logarithm (logarithm=2: 1 % of the
    maximum is drawn at 15 %). Below 10**-logarithm the scale becomes linear down to 0, so zeros and
    negative values (real field) are drawn.

    It is the log stretch of astronomy images (astropy.visualization.LogStretch, with a = L) and, with the
    sign, the bi-symmetric log transformation of J. B. W. Webber, Meas. Sci. Technol. 24, 027001 (2013).

    Args:
        u (np.array): real data
        logarithm (float): decades, > 0 (True = 1). Before, logarithm was L itself: values above 20 raise
            ValueError, as logarithm=1e2 written for L = 100 would draw a saturated image.
        reference (float | None): value drawn as 1. If None, ``max|u|``. Components drawn together use
            their common maximum, so that a weak component is drawn weak.

    Returns:
        np.array: data in logarithmic scale
    """
    if logarithm > MAX_DECADES:
        raise ValueError(
            f"logarithm={logarithm}: logarithm is now the number of decades drawn (L = 10**logarithm), "
            f"at most {MAX_DECADES}. For the old logarithm=L, use log10(L), e.g. 1e2 -> 2."
        )
    L = 10.0 ** float(logarithm)
    u = np.real(u)
    u_max = np.abs(u).max() if reference is None else reference
    if u_max == 0:
        return np.zeros_like(u, dtype=float)
    return np.sign(u) * np.log1p(L * np.abs(u) / u_max) / np.log1p(L)


def normalize_draw(
    u,
    logarithm: float | bool = False,
    normalize: bool = False,
    reference: float | None = None,
):
    """
    Gets a field and changes its characteristics for drawing

    Args:
        u (field): field
        logarithm (float): if > 0, logarithmic scale with this number of decades (see log_scale)
        normalize (str or bool): False, True or 'maximum' (maximum 1), 'mean'
        reference (float | None): value drawn as 1 by the logarithm. If None, ``max|u|`` (see log_scale)
    """

    u = np.real(u)

    if logarithm > 0:
        u = log_scale(u, logarithm, reference)

    if normalize is False:
        pass
    elif normalize is True or normalize == "maximum":
        u = u / (np.abs(u).max() or 1)  # a field without light stays 0
    elif normalize == "mean":
        u = u / u.mean()

    return u


def normalize_draw_group(
    components: tuple, logarithm: float | bool = False, normalize: bool = False
) -> list:
    """normalize_draw of components drawn together (Ix, Iy, Iz; S0, S1, S2, S3; Ex, Ey, Ez), with a common
    maximum for the logarithm and for normalize: a weak component is drawn weak and not normalized to its own maximum.

    Args:
        components (tuple): real or complex arrays (the real part is drawn)
        logarithm (float): if > 0, decades of the logarithmic scale (see log_scale)
        normalize (str or bool): False, True or 'maximum' (the common maximum is 1), 'mean'

    Returns:
        list: the components prepared for drawing
    """
    reference = max(np.abs(np.real(component)).max() for component in components)
    if normalize is True or normalize == "maximum":
        components = [normalize_draw(component, logarithm, reference=reference) for component in components]
        maximum = max(np.abs(component).max() for component in components) or 1
        return [normalize_draw(component / maximum) for component in components]
    return [normalize_draw(component, logarithm, normalize, reference) for component in components]


class Draw_vector_1D:
    """Drawings of the vector fields along a line, common to Vector_field_X and Vector_field_Z.

    The class that inherits has the fields Ex, Ey, Ez, the method get, and _draw_axis: "x" or "z", the name of its axis.
    In all the functions, logarithm and normalize are those of normalize_draw.
    """

    _draw_axis = "x"

    def __draw1__(self, data: NDArrayFloat, ylabel: str = "", title: str = ""):
        """Draws data along the axis, in the current subplot.

        Args:
            data (numpy.array): array with drawing
            ylabel (str): ylabel
            title (str): title of drawing
        """
        axis = getattr(self, self._draw_axis)
        plt.plot(axis, data, "k", lw=2)
        plt.xlim(axis[0], axis[-1])
        plt.ylim(ymin=0)
        plt.xlabel(rf"{self._draw_axis} ($\mu$m)")
        plt.ylabel(ylabel)
        plt.title(title)

    def _draw_panels(self, panels: list, num_rows: int, num_columns: int) -> tuple:
        """Draws several magnitudes in a new figure.

        Args:
            panels (list): (data, ylabel, (minimum, maximum)) of each subplot
            num_rows (int): rows of subplots
            num_columns (int): columns of subplots

        Returns:
            tuple: axes of the subplots
        """
        tx, ty = rcParams["figure.figsize"]
        plt.figure(figsize=(num_columns * tx, num_rows * ty))

        axes = []
        for i, (data, ylabel, limits) in enumerate(panels):
            axes.append(plt.subplot(num_rows, num_columns, i + 1))
            self.__draw1__(data, ylabel)
            plt.ylim(*limits)

        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
        plt.tight_layout()
        return tuple(axes)

    def __draw_intensity__(self, logarithm: float, normalize: bool):
        """Draws the intensity."""
        axis = getattr(self, self._draw_axis)
        intensity = normalize_draw(self.get("intensity"), logarithm, normalize)

        plt.figure()
        h1 = plt.subplot(1, 1, 1)
        plt.plot(axis, intensity, "k", lw=2)
        plt.xlim(axis[0], axis[-1])
        plt.ylim(ymin=0)
        plt.xlabel(rf"{self._draw_axis} ($\mu$m)", fontsize=16)
        plt.ylabel(f"I({self._draw_axis})", fontsize=16)
        return h1

    def __draw_intensities__(self, logarithm: float, normalize: bool):
        """Draws the intensities of Ex, Ey and Ez. If that of Ez is less than 1 % of the maximum, it is not drawn."""
        intensities = [np.abs(E) ** 2 for E in (self.Ex, self.Ey, self.Ez)]
        intensities = normalize_draw_group(intensities, logarithm, normalize)
        maximum = np.max([intensity.max() for intensity in intensities])

        panels = [(I, rf"$I_{c}$", (0, maximum)) for I, c in zip(intensities, "xyz")]
        if intensities[2].max() < 0.01 * maximum:
            return (*self._draw_panels(panels[:2], 1, 2), None)
        return self._draw_panels(panels, 1, 3)

    def __draw_phases__(self):
        """Draws the phases of Ex, Ey and Ez, 0 where there is almost no light. If the intensity of Ez is less than 1 %
        of the maximum, it is not drawn."""
        percentage_intensity = CONF_DRAWING["percentage_intensity"]

        panels, maxima = [], []
        for E, c in zip((self.Ex, self.Ey, self.Ez), "xyz"):
            intensity = np.abs(E) ** 2
            phase = np.angle(E)
            phase[intensity < percentage_intensity * intensity.max()] = 0
            panels.append((phase / degrees, rf"$\phi_{c}$", (-180, 180)))
            maxima.append(intensity.max())

        if maxima[2] < 0.01 * max(maxima):
            panels = panels[:2]
        return self._draw_panels(panels, 1, len(panels))

    def __draw_fields__(self, logarithm: float, normalize: bool):
        """Draws the intensities and the phases of Ex and Ey."""
        percentage_intensity = CONF_DRAWING["percentage_intensity"]

        intensities = [np.abs(E) ** 2 for E in (self.Ex, self.Ey)]
        intensities = normalize_draw_group(intensities, logarithm, normalize)
        maximum = np.max([intensity.max() for intensity in intensities])

        panels = [(I, rf"$I_{c}$", (0, maximum)) for I, c in zip(intensities, "xy")]
        for E, intensity, c in zip((self.Ex, self.Ey), intensities, "xy"):
            phase = np.angle(E)
            phase[intensity < percentage_intensity * intensity.max()] = 0
            panels.append((phase / degrees, rf"$\phi_{c}$", (-180, 180)))
        return self._draw_panels(panels, 2, 2)

    def __draw_stokes__(self, logarithm: float, normalize: bool):
        """Draws the Stokes parameters S0, S1, S2 and S3."""
        stokes = normalize_draw_group(self.get("stokes"), logarithm, normalize)
        maximum = stokes[0].max()

        panels = [(S, rf"$S_{i}$", (0 if i == 0 else -maximum, maximum)) for i, S in enumerate(stokes)]
        return self._draw_panels(panels, 2, 2)

    def __draw_param_ellipse__(self, logarithm: float, normalize: bool):
        """Draws the parameters of the polarization ellipses: semiaxes A and B, angle and handedness."""
        A, B, theta, h = self.get("params_ellipse")
        maximum = max(A.max(), B.max())

        panels = [
            (A, "$A$", (0, maximum)),
            (B, "$B$", (0, maximum)),
            (theta / degrees, r"$\phi$", (-180, 180)),
            (h, "$h$", (-1.1, 1.1)),  # handedness: -1, 0 or 1
        ]
        return self._draw_panels(panels, 2, 2)


def prepare_drawing(u, kind: str = "intensity", logarithm: float | bool = False, normalize: bool = False):
    """It is necessary that figure is previously defined: plt.figure()

    Args:
        u - field
        kind - 'intensity', 'amplitude', 'phase'
        logarithm - decades of the logarithmic scale (see log_scale), 0 or False: linear
        normalize: False, 'maximum', 'intensity', 'area'

    Returns:
        Returns (numpy.array): I_drawing for direct plotting
    """
    amplitude, intensity, phase = field_parameters(u)

    if kind == "intensity":
        I_drawing = intensity
        I_drawing = normalize_draw(I_drawing, logarithm, normalize)
        # plt.title('Intensity')
    elif kind == "amplitude":
        I_drawing = amplitude
        I_drawing = normalize_draw(I_drawing, logarithm, normalize)
        # plt.title('Amplitude')
    elif kind == "phase":
        I_drawing = phase
        # plt.title('phase')
    else:
        raise ValueError(f"prepare_drawing: kind must be 'intensity', 'amplitude' or 'phase', not {kind!r}")
    return I_drawing


def planes_of_video(
    u: NDArrayComplex,
    kind: str = "intensity",
    logarithm: float | bool = False,
    normalize: bool | str = False,
    has_sign: bool = True,
    no_light: float = np.nan,
    percentage_intensity: float | None = None,
):
    """Data of each plane z for the videos, prepared as in the image of that plane, with common limits.

    Args:
        u (np.array): field, the first index is z: (z, y, x) or (z, x).
        kind (str): 'intensity', 'amplitude', 'phase' or 'real'.
        logarithm (float): if > 0, decades of the logarithmic scale (see log_scale). Not used in 'phase'.
        normalize (bool or str): False: all the planes have the same scale, with the maximum of all of them. True or
            'maximum': each plane is divided by its maximum, as its image. 'mean': by its mean. Not used in 'phase'.
        has_sign (bool): if True, the amplitude has sign, as in the XY images; if False, it is positive, as in X.
        no_light (float): phase of the points without light: nan (gray in the images) or 0.
        percentage_intensity (float | None): points without light: intensity below this fraction of the maximum of
            the plane. None: the one of CONF_DRAWING.

    Returns:
        plane (function): plane(iz) gives the data of the plane iz.
        (float, float): limits for the drawing, the same for all the planes.
    """
    if kind not in ("intensity", "amplitude", "phase", "real"):
        raise ValueError(f"kind = {kind!r} is not valid in video: use 'intensity', 'amplitude', 'phase' or 'real'.")
    if percentage_intensity is None:
        percentage_intensity = CONF_DRAWING["percentage_intensity"]

    def values(iz):
        if kind == "real":
            return np.real(u[iz])
        amplitude, intensity, phase = field_parameters(u[iz], has_amplitude_sign=has_sign)
        if kind == "phase":
            return np.where(intensity < percentage_intensity * intensity.max(), no_light, phase)
        return intensity if kind == "intensity" else amplitude

    if kind == "phase":
        return values, (-np.pi, np.pi)

    indexes = range(len(u))
    # common maximum of all the planes, for the logarithm, unless each plane is normalized
    reference = max(np.abs(values(iz)).max() for iz in indexes) if normalize is False else None

    def plane(iz):
        data = values(iz)
        if not np.any(data):  # a plane without light stays 0
            return np.zeros(data.shape)
        return normalize_draw(data, logarithm, normalize, reference)

    maximum = max(np.abs(plane(iz)).max() for iz in indexes) or 1
    with_sign = kind == "real" or (kind == "amplitude" and has_sign)
    return plane, (-maximum if with_sign else 0, maximum)


def reduce_matrix_size(
    reduce_matrix: str | tuple[int], x: NDArrayFloat, y: NDArrayFloat, image: NDArrayFloat, verbose: bool = False
):
    """Reduces the size of matrix for drawing purposes. If the matrix is very big, the drawing process is slow.

    Args:
        reduce_matrix (str or (int, int)): if str: 'standard', if (int, int) reduction_factor.
        x (np.array): array with x.
        y (np.array): array with y or z
        image (np.array): image to reduce the size.
        verbose (bool): if True, prints info

    Returns:
        (np.array): reduced image
    """
    image_ini = image.shape
    if is_empty(reduce_matrix):
        pass
    elif reduce_matrix == "standard":
        # each axis with its own number of points: the rows of image are y. B228
        steps = [num // 500 for num in image.shape]

        if min(steps) > 2:
            image = image[:: steps[0], :: steps[1]]
        else:
            pass
    else:
        image = image[:: reduce_matrix[0], :: reduce_matrix[1]]

    if verbose:
        print(f"reduce_matrix_size: size ini = {image_ini}, size_final = {image.shape}")
    return image


def streamline_seeds(
    z: NDArrayFloat, x: NDArrayFloat, Sz: NDArrayFloat, num_streamlines: int = 21, seeds: str = "power", seed_z=None
) -> NDArrayFloat:
    """Starting points (z, x) of the lines of energy flow, in the plane z = seed_z.

    Args:
        z, x (np.array): positions, with Sz of shape (len(z), len(x)).
        Sz (np.array): component z of the time averaged Poynting vector.
        num_streamlines (int): number of lines.
        seeds (str): 'power': the same power flows between two neighbouring lines, so that each tube of the flow
            carries the same energy and the lines are closer where the flux is larger; 'uniform': equally spaced
            along x, where Sz > 0.
        seed_z (float | None): plane of the starting points. None: the first plane, z[0].

    Returns:
        np.array: (num_streamlines, 2) array of points (z, x).
    """
    iz = 0 if seed_z is None else int(np.argmin(np.abs(z - seed_z)))
    flux = np.clip(Sz[iz], 0, None)
    fractions = (np.arange(num_streamlines) + 0.5) / num_streamlines
    if seeds == "power":
        cumulative = np.concatenate(([0], np.cumsum((flux[1:] + flux[:-1]) / 2 * np.diff(x))))
        if cumulative[-1] <= 0:
            raise ValueError(f"streamline_seeds: there is no energy flow towards +z at z = {z[iz]}")
        x_seeds = np.interp(fractions * cumulative[-1], cumulative, x)
    elif seeds == "uniform":
        lit = x[flux > 0]
        x_seeds = lit.min() + fractions * (lit.max() - lit.min())
    else:
        raise ValueError(f"streamline_seeds: seeds must be 'power' or 'uniform', not {seeds!r}")
    return np.column_stack((np.full(num_streamlines, z[iz]), x_seeds))


def draw_streamlines(
    ax,
    z: NDArrayFloat,
    x: NDArrayFloat,
    Sz: NDArrayFloat,
    Sx: NDArrayFloat,
    num_streamlines: int = 21,
    seeds: str | NDArrayFloat = "power",
    seed_z: float | None = None,
    add_seeds: NDArrayFloat | None = None,
    percentage_intensity: float = 0.001,
    color: str = "w",
    line_width: float = 0.75,
    arrow_size: float = 1.0,
):
    """Draws lines of energy flow, tangent to (Sz, Sx), as Fig. 11.14 of Born and Wolf (Principles of Optics):
    the lines of the time averaged Poynting vector of a XZ field, or of any vector field given by its components.

    Args:
        ax (Axes): axes of the drawing, with z horizontal and x vertical.
        z, x (np.array): equally spaced positions.
        Sz, Sx (np.array): components of the vector field, of shape (len(z), len(x)).
        num_streamlines (int): number of lines from the plane seed_z (with seeds 'power' or 'uniform').
        seeds (str or np.array): 'power' (the same power between neighbouring lines), 'uniform' (equally spaced),
            see streamline_seeds, or an array (N, 2) of starting points (z, x).
        seed_z (float | None): plane of the starting points. None: z[0].
        add_seeds (np.array | None): other starting points (N, 2) (z, x), e.g. to draw the closed lines around
            the vortices of the flow, which are not reached from seed_z.
        percentage_intensity (float): the lines stop where ``|S|`` is below this fraction of its maximum (0.001):
            there the direction of S is numerical noise.
        color (str): color of the lines.
        line_width (float): width of the lines.
        arrow_size (float): size of the arrows on the lines (0: without arrows).

    Returns:
        matplotlib.streamplot.StreamplotSet
    """
    if isinstance(seeds, str):
        start = streamline_seeds(z, x, Sz, num_streamlines, seeds, seed_z)
    else:
        start = np.atleast_2d(np.asarray(seeds, dtype=float))
    if add_seeds is not None:
        start = np.vstack((start, np.atleast_2d(np.asarray(add_seeds, dtype=float))))

    S = np.sqrt(Sz**2 + Sx**2)
    dark = S < percentage_intensity * S.max()
    U = np.ma.masked_where(dark, Sz).T  # streamplot: shape (len(x), len(z)), x of the drawing is z
    V = np.ma.masked_where(dark, Sx).T
    # inside the domain: streamplot does not accept points on its border
    start[:, 0] = np.clip(start[:, 0], z[0] + 1e-6 * (z[-1] - z[0]), z[-1] - 1e-6 * (z[-1] - z[0]))
    start[:, 1] = np.clip(start[:, 1], x[0] + 1e-6 * (x[-1] - x[0]), x[-1] - 1e-6 * (x[-1] - x[0]))
    return ax.streamplot(
        z,
        x,
        U,
        V,
        start_points=start,
        integration_direction="both",
        broken_streamlines=False,
        color=color,
        linewidth=line_width,
        arrowsize=arrow_size,
        density=4,
    )


def draw_edges(vector_field, plt, draw_borders: bool = True, color: str = "w.", ms: float = 0.5) -> None:
    """Draws the borders of the refractive index of the field over the current drawing.

    Args:
        vector_field (Vector_field_XY | Vector_field_XZ): field with refractive index.
        plt (matplotlib.pyplot | matplotlib.axes.Axes): where the borders are drawn.
        draw_borders (bool, optional): If True, draws the borders. Defaults to True.
        color (str, optional): format of the points. Defaults to 'w.'.
        ms (float, optional): size of the points of the borders. Defaults to 0.5.
    """
    min_incr: float = 0.0005

    if draw_borders is True:
        vector_field.borders = np.array(vector_field.borders)
        vector_field.surface_detection(1, min_incr)
        border0 = vector_field.borders[0]
        border1 = vector_field.borders[1]

        plt.plot(border1, border0, color, ms=ms)

        # idea to draw the refractive index with a 2d colormap
        # h1 = plt.imshow(np.abs(vector_field.n.transpose()),
        #         interpolation='bilinear',
        #         aspect='auto',
        #         origin='lower', alpha=0.25, cmap=CONF_DRAWING['color_n'])
