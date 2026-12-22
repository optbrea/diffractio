"""Hermite-Gauss and Laguerre-Gauss beams of Scalar_source_XY (B185).

The phase of the curvature was exp(i k r^2 / R) instead of exp(i k r^2 / (2 R)): the wavefront had twice the
curvature, so the beam given at a distance z - z0 from its waist did not propagate as that beam (a HG10 with
w0 = 8 um and its waist at 700 um had its waist at 400 um, with w0 = 4.3 um). laguerre_beam had also the Gouy
phase (1 + n) arctan(z / zR) instead of (2 n + |l| + 1) arctan(z / zR), and (sqrt(2) r / w)^l instead of ^|l|.

The beam computed by the source at a distance d from the waist must be the beam at the waist propagated d with
RS, also for superpositions of modes (relative Gouy phases).
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-100 * um, 100 * um, 512)
w0 = 10 * um
distance = 300 * um


def overlap(a, b):
    return np.abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))


def hermite(z, orders):
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    total = 0
    for n, m in orders:
        u.hermite_gauss_beam(r0=(0, 0), A=1, w0=w0, n=n, m=m, z=z, z0=0)
        total = total + u.u
    u.u = total
    return u


def laguerre(z, orders):
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    total = 0
    for n, l in orders:
        u.laguerre_beam(r0=(0, 0), A=1, w0=w0, n=n, l=l, z=z, z0=0)
        total = total + u.u
    u.u = total
    return u


@pytest.mark.parametrize("orders", [[(1, 0)], [(2, 1)], [(1, 0), (0, 2)]])
def test_hermite_gauss_propagates_as_the_source(orders):
    propagated = hermite(0, orders).RS(z=distance, new_field=True, verbose=False)
    assert overlap(propagated.u, hermite(distance, orders).u) > 0.999


@pytest.mark.parametrize("orders", [[(0, 1)], [(1, 2)], [(0, -2)], [(0, 2), (1, 0)]])
def test_laguerre_gauss_propagates_as_the_source(orders):
    propagated = laguerre(0, orders).RS(z=distance, new_field=True, verbose=False)
    assert overlap(propagated.u, laguerre(distance, orders).u) > 0.999


def test_hermite_gauss_waist_position():
    """A HG10 with its waist at z0 = 400 um: the second moment width along x is smallest there."""
    z = np.linspace(150 * um, 750 * um, 13)
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.hermite_gauss_beam(r0=(0, 0), A=1, w0=w0, n=1, m=0, z=0, z0=400 * um)
    widths = []
    for zi in z:
        intensity = np.abs(u0.RS(z=zi, new_field=True, verbose=False).u) ** 2
        widths.append(np.sqrt((intensity * u0.X**2).sum() / intensity.sum()))
    c, b, _ = np.polyfit(z, np.array(widths) ** 2, 2)
    assert -b / (2 * c) == pytest.approx(400 * um, rel=0.02)
