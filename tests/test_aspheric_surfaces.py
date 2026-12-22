"""Surfaces of Scalar_mask_XZ.aspheric_lens, lens and aspheric_surface_z follow the standard sag. B110, B111

    z(x) = c x^2 / (1 + sqrt(1 - (1 + Q) c^2 x^2)) + a2 x^4 + a3 x^6 + a4 x^8 + ...

B110: in aspheric_lens (and lens) the parameters were written in the formula as text, and -0.025**2 is -(0.025**2) in
Python: a negative curvature changed the sign of c^2. With sqrt(1 + ...) in the second surface, the biconvex lens was
right by chance; concave surfaces and meniscus lenses were wrong.
B111: aspheric_surface_z had a2 and a3 inside the square root and a4 in the denominator.
The aspheric coefficients are now a list of any length, a = (a2, a3, ...), one for each surface in the lenses (before,
a2, ..., a4 in aspheric_surface_z and a2, ..., a7 in aspheric_lens).
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-30 * um, 30 * um, 241)
z = np.linspace(-20 * um, 60 * um, 1601)
dz = z[1] - z[0]


def sag(c, Q, a, xs):
    s = c * xs**2 / (1 + np.sqrt(1 - (1 + Q) * c**2 * xs**2))
    for i, ai in enumerate(a):
        s = s + ai * xs ** (4 + 2 * i)
    return s


def edges(n, value):
    """first and last z where n == value, for each x (nan if none)."""
    inside = n == value
    first = np.full(len(x), np.nan)
    last = np.full(len(x), np.nan)
    for j in range(len(x)):
        iz = np.flatnonzero(inside[:, j])
        if iz.size:
            first[j], last[j] = z[iz[0]], z[iz[-1]]
    return first, last


@pytest.mark.parametrize(
    "radii",
    [(40 * um, -40 * um), (30 * um, -60 * um), (50 * um, 1e12), (-40 * um, 40 * um), (40 * um, 60 * um), (-60 * um, -40 * um)],
)
def test_lens_surfaces_are_spheres(radii):
    m = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    thickness = 10 * um
    m.lens(r0=(0, 10 * um), aperture_radius=20 * um, radii=radii, thickness=thickness, refractive_index=1.5, mask=None)
    # the lens is between the two surfaces: with concave surfaces, thicker at the edges
    first, last = edges(m.n, 1.5)
    xs = np.abs(x) < 15 * um
    c1, c2 = 1 / radii[0], 1 / radii[1]
    np.testing.assert_allclose(first[xs], 10 * um + sag(c1, 0, [], x[xs]), atol=1.5 * dz)
    np.testing.assert_allclose(last[xs], 10 * um + thickness + sag(c2, 0, [], x[xs]), atol=1.5 * dz)


@pytest.mark.parametrize("c", [1 / (40 * um), -1 / (40 * um)])
def test_aspheric_surface_z_coefficients(c):
    Q, a = -0.5, (2e-6, 1e-9, 1e-12, 1e-14, 2e-17)  # up to a6 x^12
    m = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    m.aspheric_surface_z(r0=(0, 10 * um), refractive_index=1.5, cx=c, Qx=Q, side="left", a=a)
    _, last = edges(m.n, 1.5)  # side="left": the material is at z < surface
    xs = np.abs(x) < 20 * um
    np.testing.assert_allclose(last[xs], 10 * um + sag(c, Q, a, x[xs]), atol=1.5 * dz)


def test_aspheric_lens_coefficients():
    """any number of coefficients for each surface: here up to a8 x^16 in the first one."""
    c, Q = (1 / (40 * um), -1 / (60 * um)), (-0.5, 0.3)
    a = ((0, 0, 0, 0, 0, 0, 1e-21), (1e-6,))
    m = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    thickness = 10 * um
    m.aspheric_lens(r0=(0, 10 * um), angle=0, refractive_index=1.5, cx=c, thickness=thickness, aperture_radius=20 * um, Qx=Q, a=a)
    first, last = edges(m.n, 1.5)
    xs = np.abs(x) < 19 * um
    np.testing.assert_allclose(first[xs], 10 * um + sag(c[0], Q[0], a[0], x[xs]), atol=1.5 * dz)
    np.testing.assert_allclose(last[xs], 10 * um + thickness + sag(c[1], Q[1], a[1], x[xs]), atol=1.5 * dz)


def test_aspheric_lens_XYZ_coefficients():
    xs3 = np.linspace(-30 * um, 30 * um, 61)
    zs3 = np.linspace(-20 * um, 60 * um, 801)
    c, Q = (1 / (40 * um), -1 / (60 * um)), (-0.5, 0.3)
    a = ((0, 0, 0, 0, 0, 0, 1e-21), (1e-6,))
    m = Diffractio("scalar", "mask", x=xs3, y=xs3, z=zs3, wavelength=wavelength)
    thickness = 10 * um
    m.aspheric_lens(r0=(0, 0, 10 * um), refractive_index=1.5, thickness=thickness, cx=c, aperture_radius=20 * um, Qx=Q, a=a)
    cut = m.n[:, 30, :].T  # y = 0: (x, z)
    dz3 = zs3[1] - zs3[0]
    for j, xj in enumerate(xs3):
        if abs(xj) > 15 * um:
            continue
        iz = np.flatnonzero(cut[j] == 1.5)
        assert abs(zs3[iz[0]] - (10 * um + sag(c[0], Q[0], a[0], xj))) < 1.5 * dz3
        assert abs(zs3[iz[-1]] - (10 * um + thickness + sag(c[1], Q[1], a[1], xj))) < 1.5 * dz3


@pytest.mark.parametrize("radii", [(40 * um, -40 * um), (-40 * um, 40 * um), (40 * um, 60 * um)])
def test_lens_XYZ_surfaces_are_spheres(radii):
    """Scalar_mask_XYZ.lens: the cut y = 0 has the same surfaces (B110 in XYZ: sqrt(1 + ...) in the second surface)."""
    xs3 = np.linspace(-30 * um, 30 * um, 61)
    zs3 = np.linspace(-20 * um, 60 * um, 801)
    m = Diffractio("scalar", "mask", x=xs3, y=xs3, z=zs3, wavelength=wavelength)
    thickness = 10 * um
    m.lens(r0=(0, 0, 10 * um), aperture_radius=20 * um, radii=radii, thickness=thickness, refractive_index=1.5, mask=None)
    cut = m.n[:, 30, :].T  # y = 0: (x, z)
    dz3 = zs3[1] - zs3[0]
    for j, xj in enumerate(xs3):
        if abs(xj) > 15 * um:
            continue
        iz = np.flatnonzero(cut[j] == 1.5)
        assert abs(zs3[iz[0]] - (10 * um + sag(1 / radii[0], 0, [], xj))) < 1.5 * dz3
        assert abs(zs3[iz[-1]] - (10 * um + thickness + sag(1 / radii[1], 0, [], xj))) < 1.5 * dz3
