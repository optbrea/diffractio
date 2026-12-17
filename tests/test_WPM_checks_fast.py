# !/usr/bin/env python3
"""Faster count of refractive indexes before WPM (num_refractive_indexes): same results."""

import numpy as np
import pytest

from diffractio.utils_math import num_refractive_indexes


def _sorted_count(n, axis):
    """Previous implementation: number of different values of each plane, sorting."""
    planes = np.moveaxis(np.asarray(n), axis, 0).reshape(n.shape[axis], -1)
    return np.array([1 + (np.diff(np.sort(p)) != 0).sum() for p in planes])


@pytest.mark.parametrize("levels", [1, 2, 3, 40])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_num_refractive_indexes_as_sorting(levels, axis):
    rng = np.random.default_rng(levels)
    n = (1 + 0.5 * rng.integers(0, levels, (24, 20, 12))).astype(complex)
    n[..., ::3] = 1.0  # homogeneous planes along the last axis
    n[0, 0, :] = 1.2 + 0.01j  # complex values
    assert np.array_equal(num_refractive_indexes(n, axis), _sorted_count(n, axis))
