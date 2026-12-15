"""cut_resample in XY keeps the x and y axes (issue #5, tests of PR #9 by go165).

XY fields store y along rows and x along columns. The fields are analytic, so the cut and the
resampled fields are compared with their exact values, on square and rectangular grids.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from diffractio import Diffractio


def _electric_components(x, y):
    return (
        (4 + 0.3 * x + 0.1 * y) * np.exp(1j * (0.2 * x - 0.3 * y)),
        (3 - 0.2 * x + 0.4 * y) * np.exp(1j * (0.4 * x + 0.1 * y)),
        (2 + 0.1 * x - 0.2 * y) * np.exp(1j * (-0.1 * x + 0.2 * y)),
    )


@pytest.mark.parametrize(
    ("input_points", "output_points"),
    [((9, 7), None), ((9, 9), None), ((9, 7), (5, 8)), ((9, 9), (6, 6))],
)
@pytest.mark.parametrize("new_field", [False, True])
def test_cut_resample_keeps_xy_axes(input_points, output_points, new_field):
    x = np.linspace(-2, 3, input_points[0])
    y = np.linspace(-3, 1, input_points[1])
    field = Diffractio("vector", "field", x=x, y=y, wavelength=0.633)
    original_components = _electric_components(*np.meshgrid(x, y))
    field.Ex, field.Ey, field.Ez = original_components

    x_limits = (x[1], x[-2])
    y_limits = (y[2], y[-1])
    result = field.cut_resample(x_limits, y_limits, output_points, new_field)
    if new_field:
        assert_allclose(field.x, x)
        assert_allclose(field.y, y)
        components = field.Ex, field.Ey, field.Ez
        for actual, expected in zip(components, original_components):
            assert_allclose(actual, expected)
    else:
        result = field

    if output_points is None:
        expected_x, expected_y = x[1:-1], y[2:]  # the limits x[1], x[-2], y[2], y[-1] are included (B129)
    else:
        expected_x = np.linspace(*x_limits, output_points[0])
        expected_y = np.linspace(*y_limits, output_points[1])
    expected_X, expected_Y = np.meshgrid(expected_x, expected_y)
    assert_allclose(result.x, expected_x)
    assert_allclose(result.y, expected_y)
    assert_allclose(result.X, expected_X)
    assert_allclose(result.Y, expected_Y)
    components = result.Ex, result.Ey, result.Ez
    expected_components = _electric_components(expected_X, expected_Y)
    # cut: the same values; resampling: cubic spline of the real and imaginary parts (B129)
    tolerance = 1e-13 if output_points is None else 1e-3
    for actual, expected in zip(components, expected_components):
        assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def test_scalar_cut_keeps_physical_xy_axes():
    x = np.linspace(-2, 3, 9)
    y = np.linspace(-3, 1, 7)
    field = Diffractio("scalar", "field", x=x, y=y, wavelength=0.633)
    field.u = _electric_components(*np.meshgrid(x, y))[0]

    cropped = field.cut_resample((x[1], x[-2]), (y[2], y[-1]), new_field=True)

    assert_allclose(cropped.x, x[1:-1])  # the limits are included (B129)
    assert_allclose(cropped.y, y[2:])
    expected = _electric_components(*np.meshgrid(cropped.x, cropped.y))[0]
    assert_allclose(cropped.u, expected)
