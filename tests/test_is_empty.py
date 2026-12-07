"""Tests of utils_common.is_empty, which replaces comparisons such as ``z0 in (None, "", [])``."""

import numpy as np
import pytest

from diffractio.utils_common import is_empty


@pytest.mark.parametrize("value", [None, "", [], ()])
def test_empty_values(value):
    assert is_empty(value)
    assert is_empty(value, zero=True)


@pytest.mark.parametrize(
    "value", [np.float64(10.0), np.float64(0.0), 0, 0.0, 5, "standard", [1], (512, 256), np.zeros(3)]
)
def test_not_empty_values(value):
    """numpy numbers and arrays do not raise ValueError (numpy >= 2)."""
    assert not is_empty(value)


@pytest.mark.parametrize("value", [0, 0.0, np.float64(0.0), np.int64(0)])
def test_zero_is_empty_only_with_zero(value):
    assert is_empty(value, zero=True)
