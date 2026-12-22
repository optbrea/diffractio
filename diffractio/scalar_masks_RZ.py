# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_masks_RZ.py
# Purpose:     Objects with rotational symmetry, defined by their refractive index n(r, z)
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_mask_RZ: objects with rotational symmetry around the z axis, defined by their refractive index n(r, z).

Created with ``Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)``. It has all the methods of
Scalar_field_RZ: after defining the objects, the incident field is given with ``incident_field`` and the
light is propagated with ``WPM``.

All the objects are built with ``object_between_surfaces``: the points between two surfaces z_front(r) and
z_back(r), inside a radius. The names and the arguments are those of Scalar_mask_XYZ (an object of
revolution), with the position z0 on the axis instead of r0 = (x0, y0, z0).

Main methods: ``object_between_surfaces``, ``semi_plane``, ``layer``, ``cylinder``,
``sphere``, ``aspheric_lens``, ``lens``, ``diffractive_lens``.
"""
# flake8: noqa

from collections.abc import Callable

from .__init__ import np, um
from .config import bool_raise_exception
from .scalar_fields_RZ import Scalar_field_RZ
from .scalar_masks_R import lens_optical_path
from .utils_common import check_none
from .utils_math import aspheric_sag, thick_lens_focal
from .utils_typing import NDArrayFloat


class Scalar_mask_RZ(Scalar_field_RZ):
    """Class for objects with rotational symmetry, defined by their refractive index n(r, z).

    Args:
        r (numpy.array): radial positions (only r_max and the number of points are used, see Scalar_field_R).
        z (numpy.array): equidistant positions along z.
        wavelength (float): wavelength of the incident field.
        n_background (float): refractive index of background.
        info (str): String with info about the simulation.
        m (int): angular order of the field. Defaults to 0.
    """

    def __init__(
        self,
        r: NDArrayFloat | None = None,
        z: NDArrayFloat | None = None,
        wavelength: float | None = None,
        n_background: float = 1.0,
        info: str = "",
        m: int = 0,
    ):
        super().__init__(r, z, wavelength, n_background, info, m)
        self.type = "Scalar_mask_RZ"

    @check_none("r", "z", "n", raise_exception=bool_raise_exception)
    def object_between_surfaces(
        self,
        z_front: Callable | float | None,
        z_back: Callable | float | None,
        refractive_index: complex,
        radius: float | None = None,
    ) -> NDArrayFloat:
        """Object between two surfaces: n = refractive_index where z_front(r) <= z < z_back(r) and r <= radius.

        Args:
            z_front (callable, numpy.array, float or None): position of the first surface: a function of r, its
                values at the positions r, a number (plane) or None (from the start of the window).
            z_back (callable, float or None): position of the second surface, as z_front (None: to the end).
            refractive_index (complex): refractive index of the object.
            radius (float | None): radius of the object. Defaults to None (all the window).

        Returns:
            numpy.array: bool array (z, r) with the points inside the object.
        """

        def surface(value, default):
            if value is None:
                return np.full(self.r.shape, default)
            if callable(value):
                return np.asarray(value(self.r), dtype=float)
            if np.ndim(value) == 0:
                return np.full(self.r.shape, float(value))
            value = np.asarray(value, dtype=float)
            if value.shape != self.r.shape:
                raise ValueError("a surface given as an array must have the values at the positions r")
            return value

        front = surface(z_front, -np.inf)
        back = surface(z_back, np.inf)
        Z = self.z[:, None]
        with np.errstate(invalid="ignore"):
            inside = (Z >= front[None, :]) & (Z < back[None, :])
        if radius is not None:
            inside &= self.r[None, :] <= radius
        self.n[inside] = refractive_index
        return inside

    def semi_plane(self, z0: float, refractive_index: complex) -> NDArrayFloat:
        """Medium from z0 to the end of the window."""
        return self.object_between_surfaces(z0, None, refractive_index)

    def layer(self, z0: float, depth: float, refractive_index: complex, radius: float | None = None) -> NDArrayFloat:
        """Layer between z0 and z0 + depth (a disc if radius is given)."""
        return self.object_between_surfaces(z0, z0 + depth, refractive_index, radius)

    def cylinder(self, z0: float, radius: float, length: float, refractive_index: complex) -> NDArrayFloat:
        """Cylinder (rod) along z, from z0 to z0 + length, as Scalar_mask_XYZ.cylinder."""
        return self.object_between_surfaces(z0, z0 + length, refractive_index, radius)

    def sphere(self, z0: float, radius: float, refractive_index: complex) -> NDArrayFloat:
        """Sphere centred at (r = 0, z0), as Scalar_mask_XYZ.sphere."""
        with np.errstate(invalid="ignore"):
            half = np.sqrt(radius**2 - self.r**2)
        return self.object_between_surfaces(z0 - half, z0 + half, refractive_index, radius)

    def aspheric_lens(
        self,
        z0: float,
        aperture_radius: float,
        cx: tuple[float, float],
        thickness: float,
        refractive_index: complex,
        Qx: tuple[float, float] = (0.0, 0.0),
        a: tuple[tuple, tuple] = ((), ()),
        mask: tuple[float, complex] | None = (50 * um, 1 + 2.05j),
    ) -> tuple[float, NDArrayFloat]:
        """Aspheric lens: its first surface has its vertex at z0, the second at z0 + thickness (utils_math.aspheric_sag),
        as Scalar_mask_XYZ.aspheric_lens.

        Args:
            z0 (float): position of the vertex of the first surface.
            aperture_radius (float): radius of the lens.
            cx (float, float): curvatures 1/R of the two surfaces (> 0: centre of curvature at larger z; 0: plane).
            thickness (float): distance between the vertices.
            refractive_index (complex): refractive index of the lens.
            Qx (float, float): conic constants of the surfaces (0 sphere, -1 paraboloid).
            a (tuple, tuple): aspheric coefficients of each surface, of r^4, r^6, ... (see utils_math.aspheric_sag).
            mask (float, complex) | None: if not None, (width, refractive index) of an absorbing ring around the
                lens, between z0 and z0 + thickness. Defaults to (50 * um, 1 + 2.05j), as Scalar_mask_XYZ.

        Returns:
            focal (float): paraxial focal length (thick lens formula), measured in the medium n_background.
            inside (numpy.array): bool array (z, r) with the points inside the lens.
        """
        sag1 = aspheric_sag(self.r, cx[0], Qx[0], a[0])
        sag2 = aspheric_sag(self.r, cx[1], Qx[1], a[1])
        inside = self.object_between_surfaces(
            lambda r: z0 + sag1, lambda r: z0 + thickness + sag2, refractive_index, aperture_radius
        )
        if mask is not None:
            width, n_mask = mask
            ring = (self.r[None, :] > aperture_radius) & (self.r[None, :] <= aperture_radius + width)
            ring = ring & (self.z[:, None] >= z0) & (self.z[:, None] < z0 + thickness)
            self.n[ring] = n_mask
        focal = thick_lens_focal(cx, thickness, refractive_index, n0=self.n_background)
        return focal, inside

    def lens(
        self,
        z0: float,
        aperture_radius: float,
        radii: tuple[float, float],
        thickness: float,
        refractive_index: complex,
        mask: tuple[float, complex] | None = (50 * um, 1 + 2.05j),
    ) -> tuple[float, NDArrayFloat]:
        """Spherical lens, defined by the radii of curvature of its two surfaces and its thickness, as
        Scalar_mask_XYZ.lens.

        Args:
            z0 (float): position of the vertex of the first surface.
            aperture_radius (float): radius of the lens.
            radii (float, float): radii of curvature (> 0: centre of curvature at larger z; np.inf: plane).
            thickness (float): distance between the vertices.
            refractive_index (complex): refractive index of the lens.
            mask (float, complex) | None: absorbing ring around the lens (see aspheric_lens).

        Returns:
            focal (float): paraxial focal length, measured in the medium n_background.
            inside (numpy.array): bool array (z, r) with the points inside the lens.
        """
        c = tuple(0.0 if np.isinf(R) else 1 / R for R in radii)
        return self.aspheric_lens(z0, aperture_radius, c, thickness, refractive_index, mask=mask)

    def diffractive_lens(
        self,
        z0: float,
        focal: float,
        radius: float,
        refractive_index: complex,
        wavelength0: float | None = None,
        order: int = 1,
        num_levels: int | None = None,
        kind: str = "paraxial",
        side: str = "exit",
        substrate: float | None = None,
    ) -> float:
        """Diffractive (kinoform) lens, as in Schmidt et al. 2017: the phase of the lens of focal length f (the
        thin lens of Scalar_mask_R.lens), wrapped in zones of order design wavelengths of optical path; the height
        of the zones is order wavelength0 / (n - n_background).

        Args:
            z0 (float): position of the vertex of the relief (the thickest point, at r = 0).
            focal (float): focal length at the design wavelength, measured in the medium n_background.
            radius (float): radius of the lens. Outside it the surface is at the base of the relief.
            refractive_index (complex): refractive index of the lens.
            wavelength0 (float | None): design wavelength. Defaults to None (the wavelength of the object).
            order (int): diffraction order of the design.
            num_levels (int | None): if not None, the relief has num_levels steps in each zone (multilevel lens).
            kind (str): 'paraxial' (phase k r^2 / (2 f)) or 'hyperbolic' (without aberrations).
            side (str): 'exit': the relief is on the exit face, the light comes through the material (substrate at
                z < z0), as in the article; 'entrance': the relief is on the entrance face (material at z > z0).
            substrate (float | None): thickness of the substrate behind the relief. Defaults to None (the
                material reaches the edge of the window).

        Returns:
            float: height of the zones.
        """
        if wavelength0 is None:
            wavelength0 = self.wavelength
        height = order * wavelength0 / (np.real(refractive_index) - np.real(self.n_background))
        k = 2 * np.pi * np.real(self.n_background) / wavelength0
        path = lens_optical_path(self.r, focal, kind)
        fraction = 1 - np.mod(k * path / (2 * np.pi * order), 1)  # 1 at the start of each zone
        if num_levels is not None:
            fraction = np.floor(fraction * num_levels) / num_levels
        fraction = np.where(self.r <= radius, fraction, 0.0)
        depth = height * (1 - fraction)  # 0 at the vertex
        if side == "exit":
            start = None if substrate is None else z0 - height - substrate
            self.object_between_surfaces(start, lambda r: z0 - depth, refractive_index)
        elif side == "entrance":
            end = None if substrate is None else z0 + height + substrate
            self.object_between_surfaces(lambda r: z0 + depth, end, refractive_index)
        else:
            raise ValueError(f"side must be 'exit' or 'entrance', not {side!r}")
        return height
