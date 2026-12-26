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


def binarize(image, center_level=128):
    """Image with only 0 and 1.

    Args:
        image (np.array): image
        center_level (int, optional): the pixels above this level are 1. Defaults to 128.

    Returns:
        (np.array): array of the same type
    """

    return (np.asarray(image) > center_level).astype(np.asarray(image).dtype)


def load_dxf(filename_dxf: str, num_pixels: tuple[int, int], verbose: bool = False):
    """Draws the model space of a DXF file, and returns it as an image of 0 and 1.

    Args:
        filename_dxf (str): name of the file
        num_pixels (tuple[int, int]): pixels (horizontal, vertical)
        verbose (bool, optional): if True, prints the size of the drawing. Defaults to False.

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
    with io.BytesIO() as file:  # in memory: nothing is written in the working folder
        fig.savefig(file, format="png", facecolor="#000000", edgecolor="#FFFFFF")
        image = np.array(Image.open(file).convert("RGB"))[:, :, 0].astype(int)
    plt.close(fig)

    bounding_box = bbox.extents(msp, cache=bbox.Cache())
    p_min = np.array(bounding_box.extmin)[:2]
    p_max = np.array(bounding_box.extmax)[:2]

    if verbose:
        print("p_min = ", p_min)
        print("p_max = ", p_max)
        print("frame size: ", image.shape[::-1])

    return binarize(image, 128), p_min, p_max, msp
