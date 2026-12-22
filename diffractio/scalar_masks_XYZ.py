# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_masks_XYZ.py
# Purpose:     Define Scalar_mask_XYZ class for creating 3D scalar masks
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_mask_XYZ: objects in a volume XYZ, written in the refractive index n(x, y, z), for BPM, WPM and PWD.

Created with ``Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength, n_background=1.0)``. Its
parent is Scalar_field_XYZ: it has all its methods (incident_field, propagation, 3D drawing).

Lengths are in micrometres (um = 1). n and u have shape (len(z), len(y), len(x)): n[k, j, i] is the refractive
index at (x[i], y[j], z[k]), and n[k] is the plane z[k].

Main methods:

    * General: ``mask_from_function``, ``object_by_surfaces``, ``add_thin_mask``, ``extrude_mask_XY``,
      ``extrude_mask_XZ``, ``stl``
    * Objects: ``sphere``, ``cube``, ``cylinder``, ``lens``, ``aspheric_lens``
"""

# flake8: noqa

import os
import warnings

from .__init__ import degrees, np, plt, um
from .config import bool_raise_exception
from .scalar_fields_XYZ import Scalar_field_XYZ
from .scalar_masks_XY import Scalar_mask_XY
from .scalar_masks_XZ import Scalar_mask_XZ
from .utils_common import check_none, import_optional
from .utils_math import aspheric_sag, evaluate, grid_XYZ, nearest, thick_lens_focal
from .utils_optics import thin_mask_index
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt


class Scalar_mask_XYZ(Scalar_field_XYZ):
    def __init__(
        self,
        x: NDArrayFloat | None = None,
        y: NDArrayFloat | None = None,
        z: NDArrayFloat | None = None,
        wavelength: float | None = None,
        n_background: float = 1.0,
        info: str = "",
    ):
        super().__init__(x, y, z, wavelength, n_background, info)
        self.type = "Scalar_mask_XYZ"

    @check_none("X", "Y", "Z", "n", raise_exception=bool_raise_exception)
    def mask_from_function(
        self,
        r0: tuple[float, float, float],
        refractive_index: complex | float | str,
        fs: tuple[str],
        rotation: dict | None,
        v_globals: dict | None = None,
    ):
        """
        Phase mask defined between two surfaces f1 and f1: h(x,z)=f2(x,z)-f1(x,z)

        Args:
            r0 (float, float): location of the mask
            refractive_index (float, str): can be a number or a function n(x,z)
            fs (tuple[str]): functions that delimits the volume
            rotation (dict): dictionary with the rotation parameters
            v_globals (dict): dict with global variables
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        if rotation is not None:
            if rotation.get("point") is None:  # centre of the object; the dict is not modified
                rotation = {**rotation, "point": r0}

            Xrot, Yrot, Zrot = self.__XYZ_rotate__(rotation)
        else:
            Xrot, Yrot, Zrot = self.X, self.Y, self.Z

        v_locals = {"self": self, "np": np, "degrees": degrees, "um": um, "Xrot": Xrot, "Yrot": Yrot, "Zrot": Zrot}

        F = [evaluate(fi, v_locals, v_globals) for fi in fs]

        inside = np.ones(self.X.shape, dtype=bool)
        for i, Fi in enumerate(F):
            inside = np.bitwise_and(inside.astype(bool), Fi.astype(bool))

        self.n[inside] = refractive_index
        return inside

    @check_none("X", "Y", "Z", raise_exception=bool_raise_exception)
    def object_by_surfaces(
        self,
        r0: tuple[float, float, float],
        refractive_index: float,
        Fs,
        rotation: dict | None = None,
        v_globals: dict | None = None,
    ):
        """Mask defined by n surfaces given in array Fs={f1, f2,    h(x,y,z)=f1(x,y,z)*f2(x,y,z)*....*fn(x,y,z)

        Args:
            r0 (float, float, float): location of the mask
            refractive_index (float, str): can be a number or a function n(x, y,z)
            Fs (tuple): conditions as str that will be computed using eval
            array1 (numpy.array): array (x,y,z) that delimits the second surface
            v_globals (dict): dict with global variables
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        x0, y0, z0 = r0

        if rotation is not None:
            if rotation.get("point") is None:  # centre of the object; the dict is not modified
                rotation = {**rotation, "point": r0}

            Xrot, Yrot, Zrot = self.__XYZ_rotate__(rotation)
        else:
            Xrot, Yrot, Zrot = self.X, self.Y, self.Z

        v_locals = {
            "self": self,
            "np": np,
            "degrees": degrees,
            "um": um,
            "Xrot": Xrot,
            "Yrot": Yrot,
            "Zrot": Zrot,
            "x0": x0,
            "y0": y0,
            "z0": z0,
        }

        conditions = [evaluate(fi, v_locals, v_globals) for fi in Fs]

        inside = conditions[0]
        for cond in conditions:
            inside = inside & cond

        self.n[inside] = refractive_index
        return inside

    def add_thin_mask(self, t, z0: float | None = None, h: float = 0.0, has_draw: bool = False):
        """Places a thin mask t as a layer of refractive index n = n_background + delta_n + i kappa.

        The layer has num_layers = int(h / dz) + 1 planes, of thickness hj = num_layers dz, and its transmittance
        is t but for a constant phase: delta_n = wavelength phase / (2 pi hj), with the phase of t shifted to start
        at 0 (delta_n >= 0), and exp(-2 pi kappa hj / wavelength) = ``|t|`` (utils_optics.thin_mask_index).
        With h = 0 the layer is one plane, and a phase up to 2 pi needs delta_n up to wavelength / dz, which no
        material has (a warning is given): in WPM it works as an ideal thin mask. For a physical layer use h of at
        least one wavelength for a phase of 2 pi.

        Args:
            t (Scalar_mask_XY): transmittance of the mask.
            z0 (float): position of the first plane of the layer. If None, at the beginning.
            h (float): thickness of the mask. If h=0, the mask is one plane.
            has_draw (bool): if True, it draws the real and imaginary part of the refractive index.
        """

        dz = self.z[1] - self.z[0]
        num_layers = int(h / dz) + 1
        hj = dz * num_layers

        n_real, kappa, phase = thin_mask_index(t.u, self.wavelength, self.n_background, hj, kappa_opaque=100.0)
        n_complex = n_real + 1j * kappa

        if has_draw:
            fig, axs = plt.subplots(1, 3)
            axs[0].imshow(n_real)
            axs[1].imshow(kappa)
            axs[2].imshow(phase)

        iz = 0 if z0 is None else nearest(self.z, z0)[0]
        # n has shape (len(z), len(y), len(x)): the layers are along the first axis
        self.n[iz : iz + num_layers] = n_complex[None, ...]

    def extrude_mask_XY(
        self,
        txy: Scalar_mask_XY,
        refractive_index: float | complex | None,
        z0: float | None = None,
        z1: float | None = None,
        keep_rest=True,
        v_globals: dict | None = None,
    ):
        """
        Converts a Scalar_mask_X in volumetric between z0 and z1 by growing between these two planes.

        Args:
            t (Scalar_mask_X): an amplitude mask of type Scalar_mask_X.
            refractive_index (float, str): can be a number or a function n(x,z). If none It just substitutes
            z0 (float): initial position of mask
            z1 (float): final position of mask
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        if z0 == None:
            iz0 = 0
        else:
            iz0, _, _ = nearest(vector=self.z, number=z0)

        if z1 == None:
            iz1 = len(self.z)
        else:
            iz1, _, _ = nearest(vector=self.z, number=z1)

        num_layers = iz1 - iz0

        layer = txy.u
        layer = layer.astype(complex)

        # zone= np.tile(layer,(1,1,num_layers)).reshape(len(self.y), len(self.x), num_layers)
        # print(zone.shape)

        # print(self.n.shape)
        # self.n[:,:,iz0:iz1] =zone
        # self.n = self.n.astype(complex)

        for index in range(iz0, iz1):
            i_mask = np.abs(txy.u) > 0
            i_background = np.logical_not(i_mask)
            layer[i_mask] = refractive_index
            if keep_rest is False:
                layer[i_background] = txy.n_background
            else:
                layer[i_background] = self.n[index][i_background]
            self.n[index] = layer

        self.n = self.n.astype(complex)

    def extrude_mask_XZ(
        self,
        txz: Scalar_mask_XZ,
        y0: float | None,
        y1: float | None,
        refractive_index: float | None,
        n_new: float | None = None,
        v_globals: dict | None = None,
    ):
        """
        Converts a Scalar_mask_X in volumetric between z0 and z1 by growing between these two planes
        Args:
            t (Scalar_mask_X): an amplitude mask of type Scalar_mask_X.
            y0 (float): initial  position of mask
            z1 (float): final position of mask
            refractive_index (float, None): If None takes the value of txz.n directly.
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        if y0 == None:
            iy0 = 0
        else:
            iy0, _, _ = nearest(vector=self.y, number=y0)

        if y1 == None:
            iy1 = len(self.y)
        else:
            iy1, _, _ = nearest(vector=self.y, number=y1)

        i_mask = np.abs(txz.n) > txz.n_background
        i_background = np.logical_not(i_mask)

        layer = txz.n

        if refractive_index is not None:
            if n_new is not None:
                layer[i_mask] = n_new
            else:
                layer[i_mask] = refractive_index

        layer[i_background] = self.n_background

        self.n[:, iy0:iy1, :] = layer[:, None, :]  # layer: (z, x)
        self.n = self.n.astype(complex)

    # @check_none('X', 'Y', 'Z', raise_exception=bool_raise_exception)
    def sphere(
        self,
        r0: tuple[float, float, float],
        radius: float | tuple[float, float, float],
        refractive_index: float,
        rotation: dict | None = None,
    ) -> bool:
        """Inserts a sphere, or an ellipsoid if radius has three values. Where it is, the previous objects are replaced.

        Args:
            r0 (float, float, float): (x0, y0, z0) centre of the sphere, for example (0*um, 0*um, 0*um)
            radius (float or (float, float, float)): radius, or semi-axes along x, y, z of an ellipsoid
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            rotation (dict): kind: 'axis' or 'point'
                            if 'axis': angle (float, right-hand rule) and axis (tuple[float,float,float])
                            if 'point': angle (psi, phi, theta) (Euler z-x-z, __XYZ_rotate_point__) and point (x, y, z)

        Returns:
            inside (np.array of bool): points inside the sphere.
        """

        x0, y0, z0 = r0

        if isinstance(radius, (float, int, complex)):
            radius = (radius, radius, radius)

        radiusx, radiusy, radiusz = radius

        if rotation is not None:
            if rotation.get("point") is None:  # centre of the object; the dict is not modified
                rotation = {**rotation, "point": r0}

            Xrot, Yrot, Zrot = self.__XYZ_rotate__(rotation)
        else:
            Xrot, Yrot, Zrot = self.X, self.Y, self.Z

        variables = dict(Xrot=Xrot, Yrot=Yrot, Zrot=Zrot, x0=x0, y0=y0, z0=z0)
        variables.update(radiusx=radiusx, radiusy=radiusy, radiusz=radiusz)
        inside = evaluate(
            "(Xrot - x0) ** 2 / radiusx**2 + (Yrot - y0) ** 2 / radiusy**2 + (Zrot - z0) ** 2 / radiusz**2 < 1",
            variables,
        )

        self.n[inside] = refractive_index

        return inside

    @check_none("X", "Y", "Z", raise_exception=bool_raise_exception)
    def cube(
        self,
        r0: tuple[float, float, float],
        size: float | tuple[float, float, float],
        refractive_index: float,
        rotation: dict | None = None,
    ) -> bool:
        """Inserts a rectangular box (a cube if size is one number). Where it is, the previous objects are replaced.

        Args:
            r0 (float, float, float): (x0, y0, z0) centre of the box, for example (0*um, 0*um, 0*um)
            size (float or (float, float, float)): sizes of the box along x, y, z; one number: a cube
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            rotation (dict): kind: 'axis' or 'point'
                            if 'axis': angle (float, right-hand rule) and axis (tuple[float,float,float])
                            if 'point': angle (psi, phi, theta) (Euler z-x-z, __XYZ_rotate_point__) and point (x, y, z)

        """
        x0, y0, z0 = r0

        # one number (or a tuple of one number): a cube of that side
        if np.isscalar(size):
            size = (size, size, size)
        elif len(size) == 1:
            size = (size[0], size[0], size[0])

        size_x, size_y, size_z = size

        if rotation is not None:
            if rotation.get("point") is None:  # centre of the object; the dict is not modified
                rotation = {**rotation, "point": r0}

            Xrot, Yrot, Zrot = self.__XYZ_rotate__(rotation)
        else:
            Xrot, Yrot, Zrot = self.X, self.Y, self.Z

        limits = dict(x1=x0 - size_x / 2, x2=x0 + size_x / 2, y1=y0 - size_y / 2, y2=y0 + size_y / 2)
        limits.update(z1=z0 - size_z / 2, z2=z0 + size_z / 2)
        inside = evaluate(
            "(Xrot >= x1) & (Xrot <= x2) & (Yrot >= y1) & (Yrot <= y2) & (Zrot >= z1) & (Zrot <= z2)",
            dict(Xrot=Xrot, Yrot=Yrot, Zrot=Zrot, **limits),
        )
        self.n[inside] = refractive_index

        return inside

    @check_none("X", "Y", "Z", raise_exception=bool_raise_exception)
    def cylinder(
        self,
        r0: tuple[float],
        radius: tuple[float],
        length: float,
        refractive_index: float,
        rotation: dict | None = None,
    ):
        """Insert a cylinder in background. If something previous, is removed.

        Args:
            r0 (float, float, float): (x0, y0,z0) Location of the square, for example (0*um, 0*um, 0*um)
            radius (float,float): x,y, size of the circular part of cylinder
            length (float): length of cylidner
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            rotation (dict): kind: 'axis' or 'point'
                            if 'axis': angle (float, right-hand rule) and axis (tuple[float,float,float])
                            if 'point': angle (psi, phi, theta) (Euler z-x-z, __XYZ_rotate_point__) and point (x, y, z)

        """

        if isinstance(radius, (float, int, complex)):
            radius = (radius, radius)

        x0, y0, z0 = r0
        radiusx, radiusy = radius

        if rotation is not None:
            if rotation.get("point") is None:  # centre of the object; the dict is not modified
                rotation = {**rotation, "point": r0}

            Xrot, Yrot, Zrot = self.__XYZ_rotate__(rotation)
        else:
            Xrot, Yrot, Zrot = self.X, self.Y, self.Z

        z1, z2 = z0 - length / 2, z0 + length / 2
        inside = evaluate(
            "((Xrot - x0) ** 2 / radiusx**2 + (Yrot - y0) ** 2 / radiusy**2 <= 1) & (Zrot >= z1) & (Zrot <= z2)",
            dict(Xrot=Xrot, Yrot=Yrot, Zrot=Zrot, x0=x0, y0=y0, radiusx=radiusx, radiusy=radiusy, z1=z1, z2=z2),
        )

        self.n[inside] = refractive_index

        return inside

    def aspheric_lens(
        self,
        r0: tuple[float, float, float],
        aperture_radius: float,
        cx: tuple[float, float],
        thickness: float,
        refractive_index: complex | float | str,
        Qx: tuple[float, float] = (0, 0),
        a: tuple[tuple[float, ...], tuple[float, ...]] = ((), ()),
        mask: tuple | None = None,
        rotation: dict | None = None,
    ):
        """Aspheric lens: material between two aspheric surfaces of revolution, with a circular aperture of radius
        `aperture_radius`. The axis of the lens is parallel to z.

        Args:
            r0 (float, float, float): (x0, y0, z0) position of the vertex of the first surface.
            aperture_radius (float): radius of the aperture of the lens.
            cx (float, float): curvatures at the vertices, 1/R, of the two surfaces (0 for a plane).
            thickness (float): distance between the vertices of the two surfaces.
            refractive_index (float, complex, str): refractive index of the lens.
            Qx (float, float): conic constants of the two surfaces (0 sphere, -1 paraboloid). Defaults to (0, 0).
            a (tuple, tuple): aspheric coefficients of each surface, ((a2, a3, ...), (a2, a3, ...)), of r^4, r^6, ...:
                any number of them. Defaults to ((), ()) (conic surfaces).
            mask (tuple | None): if not None, (thickness, refractive index) of an absorbing pupil around the lens,
                centred at the centre of the lens (not rotated). Defaults to None.
            rotation (dict | None): kind: 'axis' or 'point'.
                if 'axis': angle (float, right-hand rule) and axis (tuple[float, float, float]);
                if 'point': angle (psi, phi, theta) (Euler z-x-z, __XYZ_rotate_point__) and point (x, y, z).
                Defaults to None (no rotation).

        Reference:
            Standard sag of an aspheric surface, z(r) = c r^2 / (1 + sqrt(1 - (1 + Q) c^2 r^2)) + a2 r^4 + a3 r^6 + ...:
            ISO 10110-12 (Optics and photonics. Preparation of drawings for optical elements and systems. Part 12:
            Aspheric surfaces) and https://en.wikipedia.org/wiki/Aspheric_lens. See utils_math.aspheric_sag.
            Focal length (thick lens formula, paraxial): https://en.wikipedia.org/wiki/Focal_length

        Example:
            rotation = dict(kind='axis', point=(0, 0, 0), axis=(1, 0, 0), angle=5 * degrees)

        Returns:
            focal (float): focal length (thick lens formula, in the medium n_background; nan for a gradient index).
            inside (numpy.array): bool array with the positions inside the lens.
        """
        x0, y0, z0 = r0

        R = "np.sqrt((Xrot - xc)**2 + (Yrot - yc)**2)"
        Fs = [
            f"Zrot > z1 + aspheric_sag({R}, c1, Q1, a1)",
            f"Zrot < z2 + aspheric_sag({R}, c2, Q2, a2)",
            f"{R} < aperture_radius",
        ]
        # the values are variables of the conditions, not text inside them (B110)
        v_globals = dict(
            np=np,
            aspheric_sag=aspheric_sag,
            xc=x0,
            yc=y0,
            z1=z0,
            z2=z0 + thickness,
            c1=cx[0],
            c2=cx[1],
            Q1=Qx[0],
            Q2=Qx[1],
            a1=a[0],
            a2=a[1],
            aperture_radius=aperture_radius,
        )

        inside = self.object_by_surfaces(r0, refractive_index, Fs, rotation, v_globals=v_globals)

        if mask is not None:
            # absorbing pupil around the lens, centred at the centre of the lens (it is not rotated)
            mask_thickness, mask_n = mask
            pupil_xy = Scalar_mask_XY(x=self.x, y=self.y, wavelength=self.wavelength)
            pupil_xy.circle(r0=(x0, y0), radius=(aperture_radius, aperture_radius))
            pupil_xy.u = 1 - pupil_xy.u
            z_pupil = z0 + thickness / 2 - mask_thickness / 2
            self.extrude_mask_XY(txy=pupil_xy, z0=z_pupil, z1=z_pupil + mask_thickness, refractive_index=mask_n)

        focal = thick_lens_focal(cx, thickness, refractive_index, n0=self.n_background)
        return focal, inside

    def lens(
        self,
        r0: tuple[float, float, float],
        aperture_radius: float,
        radii: tuple[float, float],
        thickness: float,
        refractive_index: complex | float | str,
        mask: tuple | None = (50 * um, 1 + 2.05j),
        rotation: dict | None = None,
    ):
        """Spherical lens, defined by the radii of curvature of its two surfaces and its thickness. The axis of the
        lens is parallel to z.

        Args:
            r0 (float, float, float): (x0, y0, z0) position of the vertex of the first surface.
            aperture_radius (float): radius of the aperture of the lens.
            radii (float, float): radii of curvature of the two surfaces (> 0: centre of curvature at larger z).
            thickness (float): distance between the vertices of the two surfaces.
            refractive_index (float, complex, str): refractive index of the lens.
            mask (tuple | None): if not None, (thickness, refractive index) of an absorbing pupil around the lens,
                centred at the centre of the lens (not rotated). Defaults to (50 * um, 1 + 2.05j).
            rotation (dict | None): see aspheric_lens. Defaults to None (no rotation).

        Reference:
            Surfaces: see aspheric_lens (standard sag, ISO 10110-12).
            Focal length (thick lens formula, paraxial): https://en.wikipedia.org/wiki/Focal_length

        Example:
            rotation = dict(kind='axis', point=(0, 0, 0), axis=(1, 0, 0), angle=5 * degrees)

        Returns:
            focal (float): focal length (thick lens formula, in the medium n_background; nan for a gradient index).
            inside (numpy.array): bool array with the positions inside the lens.
        """
        cx = (1 / radii[0], 1 / radii[1])
        return self.aspheric_lens(
            r0=r0,
            aperture_radius=aperture_radius,
            cx=cx,
            thickness=thickness,
            refractive_index=refractive_index,
            mask=mask,
            rotation=rotation,
        )

    @check_none("x", "y", "z", raise_exception=bool_raise_exception)
    def cad(
        self,
        shape,
        refractive_index: complex | float,
        scale: float = 1.0,
        r0: tuple[float, float, float] | None = None,
        rotation: dict | None = None,
        Dx: float | tuple[float, float] | None = None,
        Dy: float | tuple[float, float] | None = None,
        Dz: float | tuple[float, float] | None = None,
        tolerance: float | None = None,
        has_draw: bool = False,
        verbose: bool = False,
    ):
        """Inserts an object made with a CAD program or with build123d. The points of the grid inside the object
        get refractive_index; the other points keep their value, so the objects inserted before are kept.

        The object can be:

        * a solid of build123d (pip install 'diffractio[cad]'), for example Sphere(100) & Cylinder(40, 30);
        * a file .step, .stp or .brep (exact solids of CAD programs, read with build123d);
        * a file .stl, .obj, .ply, .vtk... (closed surface made of triangles, read with pyvista);
        * a mesh of pyvista (closed surface).

        A solid is triangulated (its surface is approximated by triangles) and the points of the grid inside the
        triangulated surface are found with VTK. The object is transformed in this order: its coordinates are
        multiplied by scale, it is moved so that its centre (centre of its bounding box) is at r0, and it is rotated.

        Args:
            shape (build123d.Shape, str or pyvista.DataSet): the object, or the name of its file.
            refractive_index (float, complex): refractive index inside the object.
            scale (float): the coordinates of the object are multiplied by scale. Defaults to 1 (the object is in
                um). CAD programs usually work in mm: scale=mm.
            r0 (float, float, float) | None: position of the centre of the object. Defaults to None (the positions
                of the object).
            rotation (dict | None): as in the other XYZ masks, an active rotation of the object:
                kind 'axis': angle (float, right-hand rule) and axis (tuple[float, float, float]);
                kind 'point': angle (psi, phi, theta) (Euler z-x-z, __XYZ_rotate_point__).
                The rotation is around 'point', by default the centre of the object. Defaults to None.
            Dx, Dy, Dz (float, (float, float) or None): if not None, the frame along x, y or z is changed to the size
                of the object plus these margins (one number, or (before, after)), with the same number of points.
                Then the field and the refractive index are set again: the objects inserted before are removed.
            tolerance (float | None): for a solid, largest distance between the triangles and its exact surface, in
                um. Defaults to None: 1/10 of the smallest step of the grid.
            has_draw (bool): if True, draws the mesh (after scale, r0 and rotation).
            verbose (bool): if True, prints the bounds, the volume and the centre of the mesh.

        Returns:
            inside (np.array of bool): points of the grid inside the object, with the shape of self.n.
            mesh (pyvista.DataSet): the triangulated surface after scale, r0 and rotation.

        Example:
            >>> from build123d import Cylinder, Pos, Sphere
            >>> lens = Pos(0, 0, 110) * Sphere(100) & Pos(0, 0, -65) * Sphere(100) & Pos(0, 0, 22) * Cylinder(40, 50)
            >>> inside, mesh = u.cad(lens, refractive_index=1.5)
            >>> inside, mesh = u.cad("part.step", refractive_index=1.5, scale=mm, r0=(0, 0, 50 * um))
        """
        from .utils_drawing3D import inside_mesh, read_cad, shape_to_mesh

        name = shape if isinstance(shape, (str, os.PathLike)) else type(shape).__name__
        if isinstance(shape, (str, os.PathLike)):
            shape = read_cad(shape)

        pv = import_optional("pyvista", "3d")
        if isinstance(shape, pv.DataSet):  # mesh of pyvista (it also has a method tessellate)
            mesh = shape.copy()
        elif hasattr(shape, "tessellate"):  # solid of build123d
            if tolerance is None:
                tolerance = min(self.x[1] - self.x[0], self.y[1] - self.y[0], self.z[1] - self.z[0]) / 10
            mesh = shape_to_mesh(shape, tolerance / scale)
        else:
            raise TypeError(f"cad needs a solid of build123d, a mesh of pyvista or a file, not {type(shape).__name__}")

        points = np.asarray(mesh.points, dtype=float) * scale

        # centre of the bounding box of the object
        centre = (points.min(axis=0) + points.max(axis=0)) / 2
        if r0 is not None:
            points = points + (np.asarray(r0, dtype=float) - centre)
            centre = np.asarray(r0, dtype=float)

        if rotation is not None:
            point = rotation.get("point")
            point = centre if point is None else np.asarray(point, dtype=float)
            rotation_matrix = _rotation_matrix(rotation)
            # active rotation of the object around point
            points = (points - point) @ rotation_matrix.T + point

        mesh.points = points

        # new frame: size of the object plus the margins, with the same number of points
        bounds = (points.min(axis=0), points.max(axis=0))
        margins = (Dx, Dy, Dz)
        if any(margin is not None for margin in margins):
            axes = [self.x, self.y, self.z]
            for i, margin in enumerate(margins):
                if margin is not None:
                    before, after = (margin, margin) if np.isscalar(margin) else margin
                    axes[i] = np.linspace(bounds[0][i] - before, bounds[1][i] + after, len(axes[i]))
            self.x, self.y, self.z = axes
            self.X, self.Y, self.Z = grid_XYZ(self.x, self.y, self.z)
            self.u = np.zeros(self.X.shape, dtype=complex)
            self.n = self.n_background * np.ones(self.X.shape, dtype=complex)

        if has_draw:
            mesh.plot()
        if verbose:
            print(name)
            print("bounds (x0, x1, y0, y1, z0, z1):", mesh.bounds)
            print("volume:", mesh.volume)
            print("center:", mesh.center)

        inside = inside_mesh(self, mesh)
        if not np.iscomplexobj(self.n):
            self.n = self.n.astype(complex)
        self.n[inside] = refractive_index

        if not inside.any():
            warnings.warn(
                f"cad: no point of the grid is inside the object ({name}), with bounds {mesh.bounds}. "
                "Check scale (an object in mm needs scale=mm), r0 and the size of the frame.",
                UserWarning,
                stacklevel=3,
            )

        return inside, mesh

    def stl(
        self,
        filename: str,
        refractive_index: complex | float,
        scale: float = 1.0,
        r0: tuple[float, float, float] | None = None,
        rotation: dict | None = None,
        Dx: float | tuple[float, float] | None = None,
        Dy: float | tuple[float, float] | None = None,
        Dz: float | tuple[float, float] | None = None,
        has_draw: bool = False,
        verbose: bool = False,
    ):
        """Inserts an object defined by a closed surface in a file (.stl, .obj, .ply, .vtk...).
        The same as cad(filename, ...): see cad for the parameters.

        Returns:
            inside (np.array of bool): points of the grid inside the object, with the shape of self.n.
            mesh (pyvista.DataSet): the mesh after scale, r0 and rotation.

        Example:
            >>> inside, mesh = u.stl("part.stl", refractive_index=1.5, scale=mm, r0=(0, 0, 50 * um))
        """
        return self.cad(filename, refractive_index, scale, r0, rotation, Dx, Dy, Dz, None, has_draw, verbose)


def _rotation_matrix(rotation: dict) -> NDArrayFloat:
    """Matrix of the active rotation of a XYZ object, with the conventions of Scalar_field_XYZ.__XYZ_rotate__:
    kind 'axis', scipy Rotation.from_rotvec(angle * axis / ``|axis|``); kind 'point', angles (psi, phi, theta) and
    scipy Rotation.from_euler('ZXZ', [phi, theta, psi])."""
    from scipy.spatial.transform import Rotation

    if rotation["kind"] == "axis":
        axis = np.asarray(rotation["axis"], dtype=float)
        return Rotation.from_rotvec(rotation["angle"] * axis / np.linalg.norm(axis)).as_matrix()
    if rotation["kind"] == "point":
        psi, phi, theta = rotation["angle"]
        return Rotation.from_euler("ZXZ", [phi, theta, psi]).as_matrix()
    raise ValueError(f"rotation kind must be 'axis' or 'point', not {rotation['kind']!r}")
