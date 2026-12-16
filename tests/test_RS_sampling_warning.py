"""RS warns when the sampling is too coarse (quality < 1), in X, XY, XZ and XYZ, also with verbose=False. B62

Before, Scalar_field_XZ.RS printed "- Needs denser sampling" with print (also with verbose=False), and X and XY
only printed it with verbose=True: a propagation with quality 0.41 gave wrong results without any warning.
Now all of them use warnings.warn (which can be filtered or turned into an error) and print nothing.
"""

import warnings

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
z_bad = 5 * um  # quality < 1 with a step of 1 um in a window of 200 um
z_good = 50 * um  # quality > 1 with a step of 0.25 um in a window of 50 um


def source_X(x):
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u.plane_wave()
    return u


def source_XY(x):
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.plane_wave()
    return u


def run_X(x, z):
    return source_X(x).RS(z=z, verbose=False)


def run_XY(x, z):
    return source_XY(x).RS(z=z, verbose=False)


def run_XZ(x, z):
    u = Diffractio("scalar", "field", x=x, z=np.array([z, 2 * z]), wavelength=wavelength)
    u.incident_field(source_X(x))
    u.RS(verbose=False, num_processors=1)
    return u


def run_XYZ(x, z):
    u = Diffractio("scalar", "field", x=x, y=x, z=np.array([z, 2 * z]), wavelength=wavelength)
    u.incident_field(source_XY(x))
    u.RS(verbose=False)
    return u


cases = {"X": (run_X, 201), "XY": (run_XY, 65), "XZ": (run_XZ, 201), "XYZ": (run_XYZ, 65)}


@pytest.mark.parametrize("kind", cases)
def test_coarse_sampling_warns(kind, capsys):
    run, num = cases[kind]
    x = np.linspace(-100 * um, 100 * um, num) if num == 201 else np.linspace(-32 * um, 32 * um, num)
    with pytest.warns(UserWarning, match="RS"):
        run(x, z_bad)
    assert "Needs denser sampling" not in capsys.readouterr().out


@pytest.mark.parametrize("kind", cases)
def test_fine_sampling_does_not_warn(kind):
    run, _ = cases[kind]
    x = np.linspace(-25 * um, 25 * um, 201) if kind in ("X", "XZ") else np.linspace(-8 * um, 8 * um, 65)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(x, z_good)


@pytest.mark.parametrize("kind", cases)
def test_verbose_false_prints_nothing(kind, capsys):
    """B144: Scalar_field_XYZ.RS printed 'time in RS= ...' also with verbose=False."""
    run, _ = cases[kind]
    x = np.linspace(-25 * um, 25 * um, 201) if kind in ("X", "XZ") else np.linspace(-8 * um, 8 * um, 65)
    run(x, z_good)
    assert capsys.readouterr().out == ""
