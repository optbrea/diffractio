# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        utils_dxf.py
# Purpose:     Common functions to dxf files. It mainly uses ezdxf package
#
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Copyright:   (c) Luis Miguel Sanchez-Brea AOCG / UCM
# License:     GPLv3 License
# ----------------------------------------------------------------------
# EZDXF by Manfred Moitzi


from __future__ import annotations

import io
import warnings

import ezdxf
from ezdxf import bbox, recover
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from PIL import Image

from . import np, plt


def set_pixel_size(fig: plt.Figure, size: tuple[int, int]):
    """Changes the size of a figure, to save it with a number of pixels.

    Args:
        fig (plt.Figure): figure
        size (tuple[int, int]): pixels (horizontal, vertical)

    Returns:
        (plt.Figure): the same figure
    """
    x, y = size
    fig.set_size_inches(x / fig.dpi, y / fig.dpi)
    return fig


def pixel_borders(positions) -> tuple[float, float]:
    """Borders of an image whose pixels have their centers at these (equispaced) positions."""
    half = (positions[-1] - positions[0]) / (len(positions) - 1) / 2
    return positions[0] - half, positions[-1] + half


def units_to_um(units: str) -> float:
    """Size in um of the unit of a DXF file: 'um', 'mm' or 'inches'."""
    factors = {"um": 1, "mm": 1000, "inches": 25400}
    if units not in factors:
        raise ValueError(f"dxf: units must be 'um', 'mm' or 'inches', not {units!r}")
    return factors[units]


def binarize(image, center_level=128):
    """Image with only 0 and 1.

    Args:
        image (np.array): image
        center_level (int, optional): the pixels above this level are 1. Defaults to 128.

    Returns:
        (np.array): array of the same type
    """

    return (np.asarray(image) > center_level).astype(np.asarray(image).dtype)


def load_dxf(
    filename_dxf: str,
    num_pixels: tuple[int, int],
    verbose: bool = False,
    axes: tuple | None = None,
):
    """Draws the model space of a DXF file, and returns it as an image of 0 and 1.

    Args:
        filename_dxf (str): name of the file
        num_pixels (tuple[int, int]): pixels (horizontal, vertical)
        verbose (bool, optional): if True, prints the size of the drawing. Defaults to False.
        axes (tuple[np.array, np.array] | None): positions of the pixels (horizontal, vertical), in the units of the
            file: the drawing is at its coordinates, whatever the number of pixels is. If None, the drawing fills
            the image.

    Returns:
        (np.array): image, with shape (vertical, horizontal). The first row is the top of the drawing
        (np.array): (x, y) of the lower left corner of the drawing, in the units of the file
        (np.array): (x, y) of the upper right corner
        (Modelspace): model space of ezdxf
    """
    try:
        doc, auditor = recover.readfile(filename_dxf)
    except OSError as error:
        raise OSError(f"load_dxf: {filename_dxf} is not a DXF file or it cannot be read") from error
    except ezdxf.DXFStructureError as error:
        raise ValueError(f"load_dxf: {filename_dxf} is an invalid or corrupted DXF file") from error

    # The auditor.errors attribute stores severe errors, which may raise exceptions when rendering.
    if auditor.has_errors:
        raise ValueError(f"load_dxf: {filename_dxf} has errors that cannot be repaired: {auditor.errors[0].message}")

    msp = doc.modelspace()
    fig: plt.Figure = plt.figure()
    ax: plt.Axes = fig.add_axes([0, 0, 1, 1])
    ctx = RenderContext(doc)
    ctx.current_layout_properties.set_colors(bg="#000000")
    Frontend(ctx, MatplotlibBackend(ax)).draw_layout(msp, finalize=True)
    ax.margins(0)
    set_pixel_size(fig, num_pixels)

    bounding_box = bbox.extents(msp, cache=bbox.Cache())
    if not bounding_box.has_data:
        plt.close(fig)
        raise ValueError(f"load_dxf: {filename_dxf} has nothing to draw")
    p_min = np.array(bounding_box.extmin)[:2]
    p_max = np.array(bounding_box.extmax)[:2]

    # the scale is that of the coordinates, not that of the pixels, which are not always square (B236)
    ax.set_aspect("auto")
    if axes is None:
        limits = [(p_min[0], p_max[0]), (p_min[1], p_max[1])]
    else:
        limits = [pixel_borders(positions) for positions in axes]
        if any(low > p_max[i] or high < p_min[i] for i, (low, high) in enumerate(limits)):
            warnings.warn(
                f"load_dxf: the drawing, from {p_min} to {p_max} in the units of the file, is out of the window. "
                "Check units and the positions of the mask.",
                stacklevel=3,
            )
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])

    with io.BytesIO() as file:  # in memory: nothing is written in the working folder
        fig.savefig(file, format="png", facecolor="#000000", edgecolor="#FFFFFF")
        image = np.array(Image.open(file).convert("RGB"))[:, :, 0].astype(int)
    plt.close(fig)

    if verbose:
        print("p_min = ", p_min)
        print("p_max = ", p_max)
        print("frame size: ", image.shape[::-1])

    return binarize(image, 128), p_min, p_max, msp
