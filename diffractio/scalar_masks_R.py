# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_masks_R.py
# Purpose:     Thin masks with rotational symmetry, t(r)
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_mask_R: thin masks with rotational symmetry, t(r).

Created with ``Diffractio("scalar", "mask", r=r, wavelength=wavelength)``. It has all the methods of
Scalar_field_R. A mask multiplies a field: ``u1 = u0 * t``. A mask does not depend on phi; if the field has m != 0,
the mask is created with the same m, so that both have the same positions r.

Functions of the module: ``lens_optical_path``.

Main methods: ``one_level``, ``circle``, ``ring``, ``rings``, ``lens``, ``fresnel_lens``, ``diffractive_lens``,
``axicon``, ``thin_element``.
"""
# flake8: noqa

from collections.abc import Callable

from .__init__ import np
from .config import bool_raise_exception
from .scalar_fields_R import Scalar_field_R
from .utils_common import check_none
from .utils_typing import NDArrayFloat


def lens_optical_path(r: NDArrayFloat, focal: float, kind: str = "paraxial") -> NDArrayFloat:
    """Optical path h(r) that a thin lens of focal length f subtracts: its phase is -k h(r).

    Args:
        r (numpy.array): radii.
        focal (float): focal length (< 0: diverging lens).
        kind (str): 'paraxial', h = r^2 / (2 f), or 'hyperbolic', h = sign(f) (sqrt(r^2 + f^2) - abs(f)), a lens without
            aberrations.

    Returns:
        numpy.array: h(r).
    """
    if kind == "paraxial":
        return r**2 / (2 * focal)
    if kind == "hyperbolic":
        return np.sign(focal) * (np.sqrt(r**2 + focal**2) - np.abs(focal))
    raise ValueError(f"kind must be 'paraxial' or 'hyperbolic', not {kind!r}")


class Scalar_mask_R(Scalar_field_R):
    """Class for thin masks with rotational symmetry.

    Args:
        r (numpy.array): radial positions (only r_max and the number of points are used, see Scalar_field_R).
        wavelength (float): wavelength of the incident field.
        n_background (float): refractive index of background.
        info (str): String with info about the simulation.
        m (int): angular order of the field that crosses the mask (it fixes the positions r). Defaults to 0.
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
        self.type = "Scalar_mask_R"

    def _aperture(self, radius: float) -> NDArrayFloat:
        """1 inside the radius (all the window if radius is 0)."""
        if radius > 0:
            return (self.r <= radius).astype(float)
        return np.ones_like(self.r)

    @check_none("r", raise_exception=bool_raise_exception)
    def one_level(self, level: float | complex = 0.0):
        """Constant mask: t = level."""
        self.u = level * np.ones_like(self.r, dtype=complex)

    @check_none("r", raise_exception=bool_raise_exception)
    def circle(self, radius: float):
        """Circular aperture: t = 1 for r <= radius."""
        self.u = self._aperture(radius).astype(complex)

    @check_none("r", raise_exception=bool_raise_exception)
    def ring(self, radius1: float, radius2: float):
        """Annular aperture: t = 1 for radius1 <= r <= radius2."""
        self.u = ((self.r >= radius1) & (self.r <= radius2)).astype(complex)

    @check_none("r", raise_exception=bool_raise_exception)
    def rings(self, inner_radius: NDArrayFloat, outer_radius: NDArrayFloat):
        """Several annular apertures: t = 1 for inner_radius[i] <= r <= outer_radius[i]."""
        t = np.zeros_like(self.r, dtype=bool)
        for r1, r2 in zip(np.atleast_1d(inner_radius), np.atleast_1d(outer_radius)):
            t |= (self.r >= r1) & (self.r <= r2)
        self.u = t.astype(complex)

    @check_none("r", raise_exception=bool_raise_exception)
    def lens(self, focal: float, radius: float = 0.0, kind: str = "paraxial"):
        """Thin lens: t = exp(-i k h(r)), as Scalar_mask_XY.lens (without its constant phase).

        Args:
            focal (float): focal length, measured in the medium n_background (< 0: diverging lens).
            radius (float): radius of the aperture. If 0, no aperture.
            kind (str): 'paraxial', h = r^2 / (2 f), or 'hyperbolic', h = sqrt(r^2 + f^2) - f, a lens without
                aberrations.
        """
        k = 2 * np.pi * self.n_background / self.wavelength
        self.u = self._aperture(radius) * np.exp(-1j * k * lens_optical_path(self.r, focal, kind))

    @check_none("r", raise_exception=bool_raise_exception)
    def fresnel_lens(
        self,
        focal: float,
        levels: tuple[float, float] = (1.0, 0.0),
        kind: str = "amplitude",
        phase: float = np.pi,
        radius: float = 0.0,
    ):
        """Binary Fresnel zone plate, as Scalar_mask_XY.fresnel_lens: the zones where sin(k r^2 / (2 f)) > 0
        have levels[0] (amplitude) or phase 'phase' (phase); the others levels[1] or 0.

        Args:
            focal (float): focal length, measured in the medium n_background.
            levels (float, float): transmittances of the zones, for kind='amplitude'.
            kind (str): 'amplitude' or 'phase'.
            phase (float): phase of the zones, for kind='phase'.
            radius (float): radius of the aperture. If 0, no aperture.
        """
        k = 2 * np.pi * self.n_background / self.wavelength
        zones = np.sin(k * self.r**2 / (2 * focal)) > 0
        if kind == "amplitude":
            t = np.where(zones, levels[0], levels[1]).astype(complex)
        elif kind == "phase":
            t = np.exp(1j * phase * zones)
        else:
            raise ValueError(f"kind must be 'amplitude' or 'phase', not {kind!r}")
        self.u = self._aperture(radius) * t

    @check_none("r", raise_exception=bool_raise_exception)
    def diffractive_lens(
        self,
        focal: float,
        radius: float = 0.0,
        wavelength0: float | None = None,
        order: int = 1,
        num_levels: int | None = None,
        kind: str = "paraxial",
    ):
        """Diffractive (kinoform) lens in the thin element approximation: the phase of the lens of focal length
        f, wrapped to [0, 2 pi order) at the design wavelength. At another wavelength the phase is scaled as the
        height of the surface: phase(lambda) = phase(lambda0) lambda0 / lambda (dispersion of the material is not
        taken into account).

        Args:
            focal (float): focal length at the design wavelength, measured in the medium n_background.
            radius (float): radius of the aperture. If 0, no aperture.
            wavelength0 (float | None): design wavelength. Defaults to None (the wavelength of the mask).
            order (int): diffraction order of the design (height of the zones: order wavelengths of optical path).
            num_levels (int | None): if not None, the phase is quantized in num_levels levels (multilevel lens).
            kind (str): 'paraxial' or 'hyperbolic', as in lens.

        Returns:
            numpy.array: height profile h(r) in units of the optical path of order wavelengths (0 to 1), to build
            the surface in Scalar_mask_RZ.
        """
        if wavelength0 is None:
            wavelength0 = self.wavelength
        k0 = 2 * np.pi * self.n_background / wavelength0
        path = lens_optical_path(self.r, focal, kind)
        # fraction of the zone: 1 at the start of each zone, decreasing to 0 at its end
        fraction = 1 - np.mod(k0 * path / (2 * np.pi * order), 1)
        if num_levels is not None:
            fraction = np.floor(fraction * num_levels) / num_levels
        phase = 2 * np.pi * order * fraction * wavelength0 / self.wavelength
        self.u = self._aperture(radius) * np.exp(1j * phase)
        return fraction

    @check_none("r", raise_exception=bool_raise_exception)
    def axicon(self, refractive_index: float, angle: float, radius: float = 0.0):
        """Refractive axicon: t = exp(-i k0 (n - n_background) r tan(angle)), as Scalar_mask_XY.axicon.

        Args:
            refractive_index (float): refractive index of the axicon.
            angle (float): angle of the cone surface.
            radius (float): radius of the aperture. If 0, no aperture.
        """
        k0 = 2 * np.pi / self.wavelength
        self.u = self._aperture(radius) * np.exp(
            -1j * k0 * (refractive_index - self.n_background) * self.r * np.tan(angle)
        )

    @check_none("r", raise_exception=bool_raise_exception)
    def thin_element(self, height: Callable | NDArrayFloat, refractive_index: complex, radius: float = 0.0):
        """Thin element approximation of a surface of height h(r): t = exp(i k0 (n - n_background) h(r)).

        Args:
            height (callable or numpy.array): height h(r) (a function of r or its values at the positions r).
            refractive_index (complex): refractive index of the element (with absorption if complex).
            radius (float): radius of the aperture. If 0, no aperture.
        """
        h = height(self.r) if callable(height) else np.asarray(height)
        k0 = 2 * np.pi / self.wavelength
        self.u = self._aperture(radius) * np.exp(1j * k0 * (refractive_index - self.n_background) * h)
