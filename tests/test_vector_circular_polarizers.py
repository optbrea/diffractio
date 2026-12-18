# !/usr/bin/env python3

"""Circular polarizers of Vector_mask_XY (B176).

RCP and LCP had M11 = 0.5j instead of 0.5, so they were not projectors (P P != P, and the light of the other
handedness was not blocked), and their off-diagonal elements were swapped with respect to RCP2LCP and LCP2RCP.
RCP2LCP and LCP2RCP had M11 = -0.5j instead of -0.5. Now the four follow py_pol: RCP is (1, i)/sqrt(2) and LCP is
(1, -i)/sqrt(2).
"""

import numpy as np
import pytest
from py_pol.jones_vector import Jones_vector

from diffractio import degrees, um
from diffractio.diffractio import Diffractio

x = np.linspace(-10 * um, 10 * um, 8)
wavelength = 0.6328 * um


def mask(method):
    m = Diffractio("vector", "mask", x=x, y=x, wavelength=wavelength)
    getattr(m, method)()
    return m


def matrix(m):
    return np.array([[m.M00[0, 0], m.M01[0, 0]], [m.M10[0, 0], m.M11[0, 0]]])


def jones(kind):
    v = Jones_vector(kind)
    v.circular_light(kind=kind)
    return v.M.ravel()


r, l = jones("r"), jones("l")


@pytest.mark.parametrize("method", ["RCP", "LCP"])
def test_circular_polarizers_are_projectors(method):
    P = matrix(mask(method))
    np.testing.assert_allclose(P @ P, P, atol=1e-15)
    np.testing.assert_allclose(P, P.conj().T, atol=1e-15)


@pytest.mark.parametrize(
    "method, transmitted, blocked, output",
    [("RCP", r, l, r), ("LCP", l, r, l), ("RCP2LCP", r, l, l), ("LCP2RCP", l, r, r)],
)
def test_circular_polarizers_with_py_pol_handedness(method, transmitted, blocked, output):
    M = matrix(mask(method))
    np.testing.assert_allclose(M @ blocked, 0, atol=1e-15)
    np.testing.assert_allclose(M @ transmitted, output, atol=1e-15)


def test_circular_polarizers_on_fields():
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u=1, v=r)
    assert np.allclose((E * mask("RCP")).intensity(), E.intensity())
    assert np.allclose((E * mask("LCP")).intensity(), 0)

    E.constant_polarization(u=1, v=(1, 0))
    for method in ("RCP", "LCP"):
        assert np.allclose((E * mask(method)).intensity(), 0.5 * E.intensity())


def test_q_plate_decomposition_eq_10():
    """Davis et al. (2015), Eq. (10): M_q(pi) = exp(i 2q theta) P_RCP->LCP + exp(-i 2q theta) P_LCP->RCP."""
    q_plate = Diffractio("vector", "mask", x=x, y=x, wavelength=wavelength)
    q_plate.q_plate(r0=(0, 0), q=0.5, phi=np.pi, theta=0 * degrees)
    theta = np.arctan2(q_plate.Y, q_plate.X)
    P_RL, P_LR = mask("RCP2LCP"), mask("LCP2RCP")
    for name in ("M00", "M01", "M10", "M11"):
        # q_plate follows Eq. (4) of the paper: M_q(pi) has the global phase -i
        expected = -1j * (np.exp(1j * theta) * getattr(P_RL, name) + np.exp(-1j * theta) * getattr(P_LR, name))
        np.testing.assert_allclose(getattr(q_plate, name), expected, atol=1e-14)
