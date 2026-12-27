"""get_RS_minimum_z and quality_factor (X and XY) did not use the criterion of RS (RS_quality, Shen and Wang 2006,
Eq. 22), which gives the warning 'quality < 1 ... see get_RS_minimum_z': in XY, a window of 250 um with 256 points
and 0.6238 um gave z_min = 350 um, but RS warned until 1057 um (quality 0.45 at 350 um). quality_factor gave 2
times (X) and 2.8 times (XY) the quality of RS. Now they are the inverse of RS_quality and RS_quality itself."""

import warnings

import numpy as np
import pytest

from diffractio import um
from diffractio.scalar_fields_X import RS_quality
from diffractio.scalar_fields_X import get_RS_minimum_z as get_RS_minimum_z_X
from diffractio.scalar_fields_X import quality_factor as quality_factor_X
from diffractio.scalar_fields_XY import get_RS_minimum_z as get_RS_minimum_z_XY
from diffractio.scalar_fields_XY import quality_factor as quality_factor_XY
from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.scalar_sources_XY import Scalar_source_XY

wavelength = 0.6238 * um


def rs_warns(u, z):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        u.RS(z=z, verbose=False)
    return any("too coarse" in str(w.message) for w in caught)


@pytest.mark.parametrize("quality", [1.0, 2.0])
def test_XY_minimum_z_is_the_limit_of_RS(quality):
    x = np.linspace(-125 * um, 125 * um, 256)
    u = Scalar_source_XY(x=x, y=x, wavelength=wavelength)
    u.plane_wave()
    z_min = u.get_RS_minimum_z(quality=quality, verbose=False)
    dx = x[1] - x[0]
    rho_max = np.hypot(x[-1] - x[0], x[-1] - x[0])
    assert RS_quality(rho_max, z_min, wavelength, dx) == pytest.approx(quality, rel=1e-9)
    if quality == 1.0:
        assert z_min == pytest.approx(1056.5, rel=1e-3)
        assert not rs_warns(u, z_min)  # it warned by rounding: 'quality 1.00 < 1'
        assert not rs_warns(u, 1.01 * z_min)
        assert rs_warns(u, 0.95 * z_min)
    function = get_RS_minimum_z_XY(
        x[-1] - x[0], x[-1] - x[0], len(x), len(x), wavelength, quality=quality, verbose=False
    )
    assert function == pytest.approx(z_min, rel=1e-9)


@pytest.mark.parametrize("quality", [1.0, 2.0])
def test_X_minimum_z_is_the_limit_of_RS(quality):
    x = np.linspace(-250 * um, 250 * um, 1024)
    u = Scalar_source_X(x=x, wavelength=wavelength)
    u.plane_wave()
    z_min = u.get_RS_minimum_z(quality=quality, verbose=False)
    dx = x[1] - x[0]
    assert RS_quality(x[-1] - x[0], z_min, wavelength, dx) == pytest.approx(quality, rel=1e-9)
    if quality == 1.0:
        assert not rs_warns(u, z_min)  # it warned by rounding: 'quality 1.00 < 1'
        assert not rs_warns(u, 1.01 * z_min)
        assert rs_warns(u, 0.95 * z_min)
    function = get_RS_minimum_z_X(x[-1] - x[0], len(x), wavelength, quality=quality, verbose=False)
    assert function == pytest.approx(z_min, rel=1e-9)


def test_no_warning_at_minimum_z():
    """At z_min the quality can be 1 - 1e-16: RS warned 'quality 1.00 < 1' in the notebook quality_factor."""
    for num_x in range(100, 200):
        x = np.linspace(-500 * um, 500 * um, num_x)
        u = Scalar_source_X(x=x, wavelength=0.5 * um)
        u.plane_wave()
        assert not rs_warns(u, u.get_RS_minimum_z(verbose=False))


def test_minimum_z_zero_when_always_good():
    """A fine sampling is good at any distance: z_min = 0."""
    x = np.linspace(-5 * um, 5 * um, 256)
    u = Scalar_source_X(x=x, wavelength=wavelength)
    assert u.get_RS_minimum_z(verbose=False) == 0


def test_quality_factor_same_as_RS():
    x = np.linspace(-125 * um, 125 * um, 256)
    dx, range_x = x[1] - x[0], x[-1] - x[0]
    z = 500 * um
    assert quality_factor_XY(range_x, range_x, len(x), len(x), z, wavelength) == pytest.approx(
        RS_quality(np.hypot(range_x, range_x), z, wavelength, dx), rel=1e-12
    )
    assert quality_factor_X(range_x, len(x), z, wavelength) == pytest.approx(
        RS_quality(range_x, z, wavelength, dx), rel=1e-12
    )
