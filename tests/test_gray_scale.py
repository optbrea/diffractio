"""gray_scale of Scalar_mask_X and Scalar_mask_XY: strips of equal width (when the number of points allows it),
complex field as the other masks, error with more levels than points, and levels in amplitude or intensity."""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um


def mask_X(num_points=1024):
    return Diffractio("scalar", "mask", x=np.linspace(0, 250 * um, num_points), wavelength=wavelength)


def mask_XY(num_points=512):
    x = np.linspace(-100 * um, 100 * um, num_points)
    return Diffractio("scalar", "mask", x=x, y=x[:300], wavelength=wavelength)


@pytest.mark.parametrize("make", [mask_X, mask_XY])
def test_equal_widths_and_complex(make):
    t = make()
    t.gray_scale(num_levels=16, level_min=0.2, level_max=1)
    row = t.u if t.u.ndim == 1 else t.u[0]
    values, counts = np.unique(row.real, return_counts=True)
    assert len(values) == 16
    assert counts.min() == counts.max()  # 1024 and 512 points are multiples of 16
    assert np.isclose(row[0], 0.2) and np.isclose(row[-1], 1)
    assert np.iscomplexobj(t.u)


def test_widths_differ_at_most_one_pixel():
    t = mask_X(1000)
    t.gray_scale(num_levels=16)
    _, counts = np.unique(t.u.real, return_counts=True)
    assert counts.max() - counts.min() <= 1


@pytest.mark.parametrize("make", [mask_X, mask_XY])
def test_more_levels_than_points(make):
    t = make(64)
    with pytest.raises(ValueError, match="num_levels"):
        t.gray_scale(num_levels=128)


@pytest.mark.parametrize("make", [mask_X, mask_XY])
def test_levels_in_intensity(make):
    t = make()
    t.gray_scale(num_levels=5, level_min=0, level_max=1, kind="intensity")
    row = t.u if t.u.ndim == 1 else t.u[0]
    assert np.allclose(np.unique(np.abs(row) ** 2), np.linspace(0, 1, 5))

    t.gray_scale(num_levels=5, level_min=0, level_max=1, kind="amplitude")
    row = t.u if t.u.ndim == 1 else t.u[0]
    assert np.allclose(np.unique(np.abs(row)), np.linspace(0, 1, 5))

    with pytest.raises(ValueError, match="kind"):
        t.gray_scale(num_levels=5, kind="phase")
