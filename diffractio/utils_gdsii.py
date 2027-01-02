# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        utils_gdsii.py
# Purpose:     Functions to write and read GDSII files, for the fabrication of masks. It uses gdstk
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------
"""
GDSII files: polygons in layers, the format used to fabricate masks by lithography.

They are used by ``Scalar_mask_XY.save_gdsii`` and ``Scalar_mask_XY.gdsii``. Lengths are in micrometres.

A layer is an image of True and False, with the pixels of the mask. The positions x, y are those of the centers of the
pixels, so each pixel goes from x - dx/2 to x + dx/2.

Reference: L. H. Gabrielli, gdstk, https://github.com/heitzmann/gdstk
"""

import gdstk

from .__init__ import np

UM = 1e-6  # unit of the files, in meters


def pixels_to_polygons(inside, x, y, layer: int = 1) -> list:
    """Polygons with the exact shape of the pixels. They are rectangles that touch, without overlapping.

    Args:
        inside (np.array): bool, shape (len(y), len(x)).
        x, y (np.array): positions of the centers of the pixels.
        layer (int): layer of the polygons.

    Returns:
        list: gdstk.Polygon.
    """
    dx, dy = x[1] - x[0], y[1] - y[0]
    closed = np.zeros((inside.shape[0], inside.shape[1] + 2), dtype=np.int8)
    closed[:, 1:-1] = inside
    change = np.diff(closed, axis=1)
    rows, starts = np.nonzero(change == 1)  # segments of each row, in order: columns from start to end - 1
    ends = np.nonzero(change == -1)[1]
    if len(rows) == 0:
        return []
    # the equal segments of consecutive rows are joined in one rectangle
    order = np.lexsort((rows, ends, starts))
    rows, starts, ends = rows[order], starts[order], ends[order]
    new = np.ones(len(rows), dtype=bool)
    new[1:] = (np.diff(starts) != 0) | (np.diff(ends) != 0) | (np.diff(rows) != 1)
    first = np.nonzero(new)[0]
    last = np.append(first[1:], len(rows)) - 1
    left, right = x[0] + (starts[first] - 0.5) * dx, x[0] + (ends[first] - 0.5) * dx
    low, high = y[0] + (rows[first] - 0.5) * dy, y[0] + (rows[last] + 0.5) * dy
    return [gdstk.rectangle((a, b), (c, d), layer=layer) for a, b, c, d in zip(left, low, right, high)]


def contour_to_polygons(function, x, y, layer: int = 1, precision: float = 1e-3) -> list:
    """Polygons of the region where function >= 0, with smooth edges, that cross the pixels.

    Args:
        function (np.array): values at the centers of the pixels, shape (len(y), len(x)).
        x, y (np.array): positions of the centers of the pixels.
        layer (int): layer of the polygons.
        precision (float): precision of the positions (um).

    Returns:
        list: gdstk.Polygon. Those with holes are cut, so that they have only one edge.
    """
    dx, dy = x[1] - x[0], y[1] - y[0]
    extended = np.pad(function, 1, mode="edge")  # the edge pixels are complete: it is cut below
    polygons = gdstk.contour(extended, 0, 1, precision / max(dx, dy), layer=layer)
    for polygon in polygons:
        polygon.scale(dx, dy)
        polygon.translate(x[0] - dx, y[0] - dy)
    frame = gdstk.rectangle((x[0] - dx / 2, y[0] - dy / 2), (x[-1] + dx / 2, y[-1] + dy / 2))
    return gdstk.boolean(polygons, frame, "and", precision, layer=layer)


def polygons_to_pixels(polygons, x, y):
    """Image of the polygons: True in the pixels whose center is inside any of them.

    Args:
        polygons (list): gdstk.Polygon, or arrays of vertices with shape (number, 2).
        x, y (np.array): positions of the centers of the pixels.

    Returns:
        np.array: bool, shape (len(y), len(x)).
    """
    shape = len(y), len(x)
    vertices = [np.asarray(getattr(polygon, "points", polygon)) for polygon in polygons]
    if not vertices:
        return np.zeros(shape, dtype=bool)
    begin = np.concatenate(vertices)
    end = np.concatenate([np.roll(points, -1, axis=0) for points in vertices])
    owner = np.repeat(np.arange(len(vertices)), [len(points) for points in vertices])

    # rows crossed by each edge: those with low <= y < high
    dx, dy = x[1] - x[0], y[1] - y[0]
    row = lambda position: np.clip(np.ceil((position - y[0]) / dy - 1e-6), 0, shape[0]).astype(int)
    low, high = row(np.minimum(begin[:, 1], end[:, 1])), row(np.maximum(begin[:, 1], end[:, 1]))
    number = high - low
    edge = np.repeat(np.arange(len(begin)), number)
    rows = np.arange(len(edge)) - np.repeat(np.cumsum(number) - number, number) + low[edge]
    slope = (end[edge, 0] - begin[edge, 0]) / (end[edge, 1] - begin[edge, 1])
    crossing = begin[edge, 0] + slope * (y[0] + rows * dy - begin[edge, 1])

    # in each row, the polygon is between the crossings 1 and 2, 3 and 4...
    order = np.lexsort((crossing, rows, owner[edge]))
    rows = rows[order]
    columns = np.clip(np.ceil((crossing[order] - x[0]) / dx - 1e-6), 0, shape[1]).astype(int)
    count = np.zeros((shape[0], shape[1] + 1), dtype=np.int64)
    np.add.at(count, (rows[::2], columns[::2]), 1)
    np.add.at(count, (rows[1::2], columns[1::2]), -1)
    return np.cumsum(count, axis=1)[:, :-1] > 0


def phase_layers(levels: int, process: str = "etchings") -> dict:
    """Phase and levels of each layer, for a mask of phase with several levels: 0, 2 pi / levels, 4 pi / levels...

    Args:
        levels (int): number of levels.
        process (str): 'etchings': each layer is a step of the fabrication, and the phases of the layers are summed:
            pi, pi/2, pi/4... With N layers there are 2**N levels. 'levels': each layer is a level, without overlaps.

    Returns:
        dict: phase of the layer (radians): list of the levels where the layer is.
    """
    step = 2 * np.pi / levels
    if levels < 2:
        raise ValueError(f"levels must be 2 or more, not {levels}")
    if process == "levels":
        return {level * step: [level] for level in range(1, levels)}
    if process != "etchings":
        raise ValueError(f"process must be 'etchings' or 'levels', not {process!r}")
    number = round(np.log2(levels))
    if 2**number != levels:
        raise ValueError(f"with process='etchings', levels must be 2, 4, 8, 16..., not {levels}")
    bits = [2**k for k in reversed(range(number))]
    return {bit * step: [level for level in range(levels) if level & bit] for bit in bits}


def phase_function(phase, chosen: list, levels: int) -> list:
    """Functions that are positive where the phase is nearer to the chosen levels than to the others.

    They are smooth, also where the phase jumps from 2 pi to 0, so their contours are smooth edges of the layers.

    Args:
        phase (np.array): phase (radians), without rounding.
        chosen (list): levels of the layer, sorted.
        levels (int): total number of levels.

    Returns:
        list: np.array, one for each group of consecutive levels.
    """
    step = 2 * np.pi / levels
    groups = np.split(np.array(chosen), np.nonzero(np.diff(chosen) != 1)[0] + 1)
    return [np.cos(phase - group.mean() * step) - np.cos(len(group) * step / 2) for group in groups]


def write_gdsii(filename: str, polygons: list, name: str = "MASK"):
    """Writes the polygons in a GDSII file, with only one cell. Unit: 1 um; precision: 1 nm.

    Args:
        filename (str): name of the file.
        polygons (list): gdstk.Polygon, with their layers.
        name (str): name of the cell.
    """
    library = gdstk.Library("diffractio", unit=UM, precision=1e-9)
    library.new_cell(name).add(*polygons)
    library.write_gds(filename)


def read_gdsii(filename: str, cell: str | None = None) -> dict:
    """Polygons of a GDSII file, with the references to other cells and the paths.

    Args:
        filename (str): name of the file.
        cell (str | None): name of the cell. None: the main one.

    Returns:
        dict: number of the layer: list of arrays of vertices (um), with shape (number, 2).
    """
    with open(filename, "rb") as file:  # gdstk only prints a message if the file is wrong
        if file.read(4)[2:] != b"\x00\x02":
            raise ValueError(f"{filename} is not a GDSII file")
    library = gdstk.read_gds(filename, unit=UM)
    cells = {c.name: c for c in library.cells if hasattr(c, "get_polygons")}
    if cell is None:
        main = library.top_level()
        if len(main) != 1:
            raise ValueError(f"{filename} has {len(main)} main cells: choose one of {sorted(cells)}")
        cell = main[0].name
    if cell not in cells:
        raise ValueError(f"{filename} has not the cell {cell!r}, only {sorted(cells)}")
    layers = {}
    for polygon in cells[cell].get_polygons():
        layers.setdefault(polygon.layer, []).append(polygon.points)
    return dict(sorted(layers.items()))
