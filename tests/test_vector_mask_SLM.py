"""B102: Vector_mask_XY.SLM converted the levels of the mask with np.int_(mask.u * (N - 1)): with a complex mask
(the masks are complex) it dropped the imaginary part with a ComplexWarning, and it truncated instead of rounding,
so a level k / (N - 1) could fall in the state k - 1 (2/3 * 3 = 1.9999999 -> 1)."""

import warnings

import numpy as np
import pytest
from py_pol.jones_matrix import Jones_matrix

from diffractio import um
from diffractio.diffractio import Diffractio

N = 4
x = np.linspace(-10 * um, 10 * um, 4 * N)


def states():
    """N Jones matrices that can be told apart: M00 = 1, 2, 3, 4."""
    values = np.arange(1, N + 1, dtype=complex)
    zeros = np.zeros(N, dtype=complex)
    jones = Jones_matrix("SLM")
    jones.from_components([values, zeros, zeros, np.ones(N, dtype=complex)])
    return jones


def slm(levels):
    mask = Diffractio("scalar", "mask", x=x, y=x[:1], wavelength=0.6328 * um)
    mask.u = np.asarray(levels, dtype=complex).reshape(1, -1)
    vector = Diffractio("vector", "mask", x=x, y=x[:1], wavelength=0.6328 * um)
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        vector.SLM(mask, states())
    return np.real(vector.M00).ravel()


def test_each_level_goes_to_its_state():
    levels = np.repeat(np.arange(N) / (N - 1), len(x) // N)  # 0, 1/3, 2/3, 1
    np.testing.assert_array_equal(slm(levels), np.repeat(np.arange(1, N + 1), len(x) // N))


def test_levels_are_rounded_and_clipped():
    levels = np.linspace(0, 1.2, len(x))  # above 1: the last level
    expected = np.clip(np.rint(levels * (N - 1)), 0, N - 1) + 1
    np.testing.assert_array_equal(slm(levels), expected)
