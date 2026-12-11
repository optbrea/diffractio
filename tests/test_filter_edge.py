"""utils_math.filter_edge_1D and filter_edge_2D: 1 at the center and decreasing towards the borders.

With an odd exponent the base (2 (x - x_center) / Dx) was negative at the left side, so the power was
negative and the filter was larger than 1 there.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.utils_math import filter_edge_1D, filter_edge_2D

x = np.linspace(-50 * um, 50 * um, 101)


@pytest.mark.parametrize("exponent", [2, 3, 7, 32])
def test_filter_edge_1D_is_symmetric_and_at_most_1(exponent):
    f = filter_edge_1D(x, size=1.1, exponent=exponent)
    assert f.max() <= 1
    assert np.allclose(f, f[::-1])


@pytest.mark.parametrize("exponent", [3, 32])
def test_filter_edge_2D_is_symmetric_and_at_most_1(exponent):
    f = filter_edge_2D(x, x, size=1.1, exponent=exponent)
    assert f.max() <= 1
    assert np.allclose(f, f[::-1, ::-1])
