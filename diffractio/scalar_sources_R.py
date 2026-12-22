# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_sources_R.py
# Purpose:     Light sources with rotational symmetry, u(r) exp(i m phi)
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_source_R: light sources with rotational symmetry, u(r) exp(i m phi), at a plane z.

Created with ``Diffractio("scalar", "source", r=r, wavelength=wavelength, m=0)``. It has all the methods of
Scalar_field_R. The angular order m of the source is that of the object: a vortex beam of charge l is
created with m = l.

Main methods: ``plane_wave``, ``gauss_beam``, ``laguerre_beam``, ``bessel_beam``, ``spherical_wave``.
"""
# flake8: noqa

from scipy.special import eval_genlaguerre, jv

from .__init__ import np
from .config import bool_raise_exception
from .scalar_fields_R import Scalar_field_R
from .utils_common import check_none
from .utils_typing import NDArrayFloat


class Scalar_source_R(Scalar_field_R):
    """Class for light sources with rotational symmetry.

    Args:
        r (numpy.array): radial positions (only r_max and the number of points are used, see Scalar_field_R).
        wavelength (float): wavelength of the incident field.
        n_background (float): refractive index of background.
        info (str): String with info about the simulation.
        m (int): angular order: the field is u(r) exp(i m phi). Defaults to 0.
    """

    def __init__(
        self,
        r: NDArrayFloat | None = None,
        wavelength: float = 0,
        n_background: float = 1.0,
        info: str = "",
        m: int = 0,
    ):
        super().__init__(r, wavelength, n_background, info, m)
        self.type = "Scalar_source_R"

    def _k(self) -> float:
        return 2 * np.pi * self.n_background / self.wavelength

    @check_none("r", raise_exception=bool_raise_exception)
    def plane_wave(self, A: float = 1.0, z0: float = 0.0):
        """Plane wave along z (it needs m = 0): u = A exp(i k z0).

        Args:
            A (float): amplitude.
            z0 (float): phase shift k z0.
        """
        if self.m != 0:
            raise ValueError("a plane wave along z has m = 0")
        self.u = A * np.exp(1j * self._k() * z0) * np.ones_like(self.r, dtype=complex)

    @check_none("r", raise_exception=bool_raise_exception)
    def gauss_beam(self, w0: float, z0: float = 0.0, A: float = 1.0):
        """Gaussian beam with its waist w0 at z = z0 (z0 > 0: converging beam at z = 0), as
        Scalar_source_XY.gauss_beam: A (w0 / w) exp(-r^2 / w^2) exp(i [k z + k r^2 / (2 R(z)) - arctan(z / zR)]),
        with z = -z0 at the plane z = 0.

        For m != 0 it is the Laguerre-Gauss beam of radial order 0 (laguerre_beam).

        Args:
            w0 (float): waist (radius at 1/e^2 of the intensity).
            z0 (float): position of the waist.
            A (float): maximum amplitude at the waist (m = 0).
        """
        self.laguerre_beam(w0, n=0, z0=z0, A=A)

    @check_none("r", raise_exception=bool_raise_exception)
    def laguerre_beam(self, w0: float, n: int = 0, z0: float = 0.0, A: float = 1.0):
        """Laguerre-Gauss beam of radial order n and angular order m (that of the object, l in
        Scalar_source_XY.laguerre_beam), with its waist at z = z0:

            A (w0 / w) (sqrt(2) r / w)^abs(m) L_n^abs(m)(2 r^2 / w^2) exp(-r^2 / w^2)
            exp(i [k z + k r^2 / (2 R(z)) - (2 n + abs(m) + 1) arctan(z / zR)]),  with z = -z0 at the plane z = 0.

        Args:
            w0 (float): waist.
            n (int): radial order.
            z0 (float): position of the waist (z0 > 0: converging beam at z = 0).
            A (float): amplitude.
        """
        k = self._k()
        z = -z0  # the plane z = 0 seen from the waist
        zR = k * w0**2 / 2
        w = w0 * np.sqrt(1 + (z / zR) ** 2)
        curvature = 0.0 if z == 0 else 1 / (z + zR**2 / z)
        m = abs(self.m)
        r2 = self.r**2
        amplitude = A * (w0 / w) * (np.sqrt(2) * self.r / w) ** m * eval_genlaguerre(n, m, 2 * r2 / w**2)
        phase = k * z + k * r2 * curvature / 2 - (2 * n + m + 1) * np.arctan(z / zR)
        self.u = amplitude * np.exp(-r2 / w**2) * np.exp(1j * phase)

    @check_none("r", raise_exception=bool_raise_exception)
    def bessel_beam(self, A: float, alpha: float, radius: float = 0.0):
        """Bessel beam of order m: A J_m(k sin(alpha) r), the beam produced by an axicon, as
        Scalar_source_XY.bessel_beam.

        Args:
            A (float): amplitude.
            alpha (float): angle of the plane waves with the axis.
            radius (float): radius of the aperture. If 0, no aperture.
        """
        self.u = A * jv(self.m, self._k() * np.sin(alpha) * self.r).astype(complex)
        if radius > 0:
            self.u[self.r > radius] = 0

    @check_none("r", raise_exception=bool_raise_exception)
    def spherical_wave(self, z0: float, A: float = 1.0, radius: float = 0.0, normalize: bool = False):
        """Spherical wave from a point on the axis at z = z0 (z0 < 0: diverging, z0 > 0: converging at z = 0).
        It needs m = 0.

            u = A exp(-i sign(z0) k sqrt(r^2 + z0^2)) / sqrt(r^2 + z0^2)

        Args:
            z0 (float): position of the point.
            A (float): amplitude.
            radius (float): radius of the aperture. If 0, no aperture.
            normalize (bool): if True, the maximum amplitude is A.
        """
        if self.m != 0:
            raise ValueError("a spherical wave from a point on the axis has m = 0")
        distance = np.sqrt(self.r**2 + z0**2)
        self.u = A * np.exp(-1j * np.sign(z0) * self._k() * distance) / distance
        if normalize:
            self.u = A * self.u / np.abs(self.u).max()
        if radius > 0:
            self.u[self.r > radius] = 0
