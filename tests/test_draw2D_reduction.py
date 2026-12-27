"""Points drawn in large images: each axis is reduced according to its own number of points (B226)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio.utils_drawing import draw2D
from diffractio.vector_fields_XY import draw2D_XY
from diffractio.vector_fields_XZ import draw2D_xz


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def size_drawn(function, num_x, num_y, **kwargs):
    """(horizontal, vertical) points of the drawing."""
    image = np.zeros((num_x, num_y))
    if function is draw2D:  # its rows are y
        image = image.T
    _, _, id_image = function(image, np.arange(num_x), np.arange(num_y), **kwargs)
    rows, columns = id_image.get_array().shape
    return columns, rows


@pytest.mark.parametrize("function", [draw2D, draw2D_XY, draw2D_xz])
@pytest.mark.parametrize(
    "size, expected", [((5000, 100), (500, 100)), ((100, 5000), (100, 500)), ((300, 200), (300, 200))]
)
def test_reduction_of_each_axis(function, size, expected):
    assert size_drawn(function, *size) == expected
    assert size_drawn(function, *size, reduce_matrix="") == size


def test_draw2D_XY_color():
    _, _, id_image = draw2D_XY(np.zeros((5, 4)), np.arange(5), np.arange(4), color="hot")
    assert id_image.get_cmap().name == "hot"
