#!/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_masks_XZ.py
# Purpose:     Defines the Scalar_mask_XZ class for working with XZ scalar masks
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_mask_XZ: objects in a plane XZ, written in the refractive index n(x, z), for BPM, WPM and PWD.

Created with ``Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength, n_background=1.0)``. Its parent
is Scalar_field_XZ: it has all its methods (incident_field, propagation, drawing).

Lengths are in micrometres (um = 1). n and u have shape (len(z), len(x)): n[k, i] is the refractive index at
(x[i], z[k]).

Main methods:

    * General: ``mask_from_function``, ``mask_from_array``, ``object_by_surfaces``, ``add_surfaces``,
      ``extrude_mask``, ``add_thin_mask``, ``image``, ``dxf``, ``discretize_refractive_index``,
      ``insert_array_masks``, ``repeat_structure``
    * Objects: ``semi_plane``, ``layer``, ``square``, ``slit``, ``shaped_slit``, ``slit_vertex``,
      ``cylinder``, ``semi_cylinder``, ``super_ellipse``, ``square_circle``, ``polygon``, ``dots``, ``probe``,
      ``rough_sheet``
    * Prisms and lenses: ``lens``, ``aspheric_lens``, ``aspheric_surface_z``, ``wedge``, ``prism``,
      ``biprism``
    * Gratings: ``ronchi_grating``, ``sine_grating``, ``blazed_grating``, ``multilevel_grating``
"""

# flake8: noqa

from copy import deepcopy

import matplotlib.image as mpimg
import matplotlib.path as mpath
import scipy.ndimage as ndimage
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve

from diffractio.scalar_masks_XY import Scalar_mask_XY


from .__init__ import degrees, np, plt, sp, um
from .config import bool_raise_exception
from .utils_typing import npt, Any, NDArray, NDArrayFloat, NDArrayComplex
from .utils_math import aspheric_sag, nearest, nearest2, thick_lens_focal
from .utils_optics import refractive_index, roughness_1D
from .utils_common import check_none, import_optional
from .scalar_fields_XZ import Scalar_field_XZ
from .scalar_masks_X import Scalar_mask_X


def _angle_and_rotation_point(angle, rotation_point, r0):
    """(angle, rotation_point) of a mask. angle may also be (angle, rotation_point), as before. If rotation_point
    is None, r0. B63"""
    if isinstance(angle, (tuple, list)):
        angle, rotation_point = angle
    if rotation_point is None:
        rotation_point = r0
    return angle, rotation_point


class Scalar_mask_XZ(Scalar_field_XZ):
    """Class for working with XZ scalar masks.

    Args:
        x (numpy.array): linear array with equidistant positions.
            The number of data is preferibly :math:`2^n` .
        z (numpy.array): linear array with equidistant positions for z values
        wavelength (float): wavelength of the incident field
        n_background (float): refractive index of background
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n`.
        self.z (numpy.array): linear array with equidistant positions for z values
        self.wavelength (float): wavelength of the incident field.
        self.u0 (numpy.array): (x) size x - field at the last z position
        self.u (numpy.array): (x,z) complex field
        self.n_background (numpy.array): (x,z) refractive index
        self.info (str): String with info about the simulation
    """

    def __init__(
        self,
        x: NDArrayFloat | None = None,
        z: NDArrayFloat | None = None,
        wavelength: float | None = None,
        n_background: float = 1.0,
        info: str = "",
    ):
        """inits a new experiment:
        x: numpy array with x locations
        z: numpy array with z locations
        wavelength: wavelength of light
        n_backgraound: refractive index of background
        info: text to describe the instance of the class"""
        super().__init__(x, z, wavelength, n_background, info)
        self.type = "Scalar_mask_XZ"

    def add_thin_mask(self, t, z0: float | None = None, h: float = 0.0, has_draw: bool = False):
        """Incident field for the experiment. It takes a Scalar_source_X field

        Args:
            t (Scalar_source_X): field produced by Scalar_source_X (or a X field)
            z0 (float): position of the incident field. if None, '', [], is at the beginning
            h (float): thickness of the mask. If h=0, then the mask is a thin mask.
            has_draw (bool): if True, it draws the real and imaginary part of the refractive index.
        """

        # a passive mask: |t| > 1 (e.g. 1 + 2e-16 by rounding in a lens) would be a gain, kappa < 0, and the
        # waves evanescent in the layer would grow in WPM (B137)
        amplitude = np.minimum(np.abs(t.u), 1.0)

        phase = np.angle(t.u)

        dz = self.z[1] - self.z[0]
        num_layers = int(h / dz) + 1

        hj = dz * num_layers

        n_real = self.n_background + self.wavelength * phase / (2 * np.pi * hj)

        # exp(-2 pi kappa hj / wavelength) = amplitude; large kappa (opaque) where the amplitude is 0
        transparent = amplitude > 0
        kappa = np.full(amplitude.shape, 10000.0)
        kappa[transparent] = -self.wavelength * np.log(amplitude[transparent]) / (2 * np.pi * hj)

        n_complex = n_real + 1j * kappa

        if has_draw:
            fig, axs = plt.subplots(2)
            fig.suptitle("Vertically stacked subplots")
            axs[0].plot(self.x, n_real)
            axs[1].plot(self.x, kappa)

        if z0 is None:
            self.n[0:num_layers] = n_complex
        else:
            iz, _, _ = nearest(self.z, z0)
            self.n[iz : iz + num_layers, :] = n_complex

    @check_none("x", "z", raise_exception=bool_raise_exception)
    def object_by_surfaces(
        self,
        rotation_point: tuple[float, float],
        refractive_index: complex | float | str,
        Fs: list,
        angle: float,
        v_globals: dict | None = None,
        verbose: bool = False,
    ):
        """Mask defined by n surfaces given in array Fs={f1, f2, ....}.
        h(x,z)=f1(x,z)*f2(x,z)*....*fn(x,z)


        Args:
            rotation_point (float, float): location of the mask
            refractive_index (float, str): can be a number or a function n(x,z)
            Fs (tuple): conditions as str that will be computed using eval
            angle (float): angle of rotation (radians)
            v_globals (dict): global variables for the conditions of Fs (evaluated with numexpr or eval)
            verbose (bool): shows data if true
        """
        v_globals = {} if v_globals is None else dict(v_globals)
        import numexpr as ne

        # rotation of the coordinates
        Xrot, Zrot = self.__rotate__(angle, rotation_point)

        v_locals = {"self": self, "degrees": degrees, "um": um, "np": np}

        v_locals["Xrot"] = Xrot
        v_locals["Zrot"] = Zrot

        conditions = []
        for fi in Fs:
            try:
                result_condition = ne.evaluate(fi, v_globals, v_locals)
            except:
                result_condition = eval(fi, v_globals, v_locals)

            conditions.append(result_condition)

        # points inside all the surfaces
        inside = conditions[0]
        for cond in conditions:
            inside = inside & cond

        if verbose is True:
            print(("n = {}".format(refractive_index)))

        if isinstance(refractive_index, (int, float, complex)):
            self.n[inside] = refractive_index
            return inside
        else:
            v_locals = {"self": self, "np": np, "degrees": degrees, "um": um}
            tmp_refractive_index = refractive_index

            v_locals["X"] = Xrot
            v_locals["Z"] = Zrot

            refractive_index = eval(tmp_refractive_index, v_globals, v_locals)
            self.n[inside] = refractive_index[inside]
            return inside

    @check_none("x", "z", raise_exception=bool_raise_exception)
    def extrude_mask(
        self,
        t,
        z0: float,
        z1: float,
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        v_globals: dict | None = None,
    ):
        """
        Converts a Scalar_mask_X in volumetric between z0 and z1 by growing between these two planes
        Args:
            t (Scalar_mask_X): an amplitude mask of type Scalar_mask_X.
            z0 (float): initial  position of mask
            z1 (float): final position of mask
            refractive_index (float, str): can be a number or a function n(x,z)
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        iz0, value, distance = nearest(vector=self.z, number=z0)
        iz1, value, distance = nearest(vector=self.z, number=z1)

        if isinstance(refractive_index, (int, float, complex)):
            n_is_number = True
            # refractive_index = refractive_index * np.ones((iz1 - iz0))
        else:
            n_is_number = False
            v_locals = {"self": self, "np": np, "degrees": degrees, "um": um}
            tmp_refractive_index = refractive_index

        for i, index in enumerate(range(iz0, iz1)):
            if n_is_number is False:
                v_locals["z"] = self.z[index]
                v_locals["x"] = self.x

                refractive_index = eval(tmp_refractive_index, v_globals, v_locals)

            self.n = self.n.astype(complex)
            self.n[index, :] = refractive_index * (1 - t.u)
            self.n[index, :] = self.n[index, :] + self.n_background * t.u

    def mask_from_function(
        self,
        r0: tuple[float, float],
        refractive_index: complex | float | str,
        f1,
        f2,
        z_sides: tuple[float],
        angle: float,
        r_rot: tuple[float, float] | None = None,
        v_globals: dict | None = None,
    ):
        """
        Phase mask defined between two surfaces f1 and f1: h(x,z)=f2(x,z)-f1(x,z)

        Args:
            r0 (float, float): location of the mask
            refractive_index (float, str): can be a number or a function n(x,z)
            f1 (str): function that delimits the first surface
            f2 (str): function that delimits the second surface
            z_sides (float, float): limiting upper and lower values in z,
            angle (float): angle of rotation (radians)
            r_rot (float, float): rotation point. If None then r_rot = r0.
            v_globals (dict): dict with global variables
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        v_locals = {"self": self, "np": np, "degrees": degrees, "um": um}

        if r_rot == None:
            r_rot = r0

        F2 = eval(f2, v_globals, v_locals)
        F1 = eval(f1, v_globals, v_locals)

        Xrot, Zrot = self.__rotate__(angle, r_rot)

        inside = (Xrot > z_sides[0]) & (Xrot < z_sides[1]) & (Zrot < F2) & (Zrot > F1)
        self.n[inside] = refractive_index
        return inside

    @check_none("x", "z", raise_exception=bool_raise_exception)
    def mask_from_array(
        self,
        r0=(0 * um, 0 * um),
        refractive_index=1.5,
        array1: NDArrayFloat | None = None,
        array2: NDArrayFloat | None = None,
        x_sides: tuple[float, float] | None = None,
        angle: float = 0 * degrees,
        v_globals: dict | None = None,
        interp_kind: str = "quadratic",
        has_draw: bool = False,
    ):
        """Mask defined between two surfaces given by arrays (x,z): h(x,z)=f2(x,z)-f1(x,z).
        For the definion of f1 and f2 from arrays is performed an interpolation

        Args:
            r0 (float, float): location of the mask
            refractive_index (float, str): can be a number or a function n(x,z)
            array1 (numpy.array): array (x,z) that delimits the first surface
            array2 (numpy.array): array (x,z) that delimits the second surface
            x_sides (float, float): limiting upper and lower values in x,
            angle (float): angle of rotation (radians): TODO -> not working
            v_globals (dict): dict with global variables -> TODO perhaps it is not necessary
            interp_kind: 'linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic'
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        x_c, z_c = r0

        f1_interp = interp1d(
            array1[0, :] + x_c,
            array1[1, :] + z_c,
            kind=interp_kind,
            bounds_error=False,
            fill_value=1,  # array1[1,0] + z_c, assume_sorted=False,
        )

        f2_interp = interp1d(
            array2[0, :] + x_c,
            array2[1, :] + z_c,
            kind=interp_kind,
            bounds_error=False,
            fill_value=1,  # array2[1,0] + z_c, assume_sorted=False,
        )

        F1 = f1_interp(self.x)
        F2 = f2_interp(self.x)

        if has_draw is True:
            plt.figure()
            plt.plot(self.x, F1, "b")
            plt.plot(self.x, F2, "r")

        Xrot, Zrot = self.__rotate__(angle, r0)

        i_z1, _, _ = nearest2(self.z, F1)
        i_z2, _, _ = nearest2(self.z, F2)
        inside1 = np.zeros_like(self.n, dtype=bool)
        for i, xi in enumerate(self.x):
            inside1[i_z1[i] : i_z2[i], i] = True

        if x_sides is None:
            self.n[inside1] = refractive_index
            return inside1

        else:
            inside2 = Xrot < x_sides[1]
            inside3 = Xrot > x_sides[0]

            self.n[inside1 * inside2 * inside3] = refractive_index
            return inside1 * inside2 * inside3

    # @check_none('x', 'z', raise_exception=bool_raise_exception)
    # def mask_from_array_proposal(
    #     self,
    #     r0: tuple[float, float] = (0*um, 0*um),
    #     refractive_index_substrate: float | float = 1.5,
    #     refractive_index_mask: float | float = None,
    #     array1: NDArrayFloat | float = None,
    #     array2: NDArrayFloat | float = None,
    #     x_sides: tuple[float, float] = None,
    #     angle: float = 0*degrees,
    #     v_globals: dict = {},
    #     interp_kind: str = "quadratic",
    #     has_draw: bool = False,
    # ):
    #     """Mask defined between two surfaces given by arrays (x,z): h(x,z)=f2(x,z)-f1(x,z).
    #     For the definion of f1 and f2 from arrays is performed an interpolation

    #     Args:
    #         r0 (float, float): location of the mask
    #         refractive_index_mask (float, str): can be a number or a function n(x,z)
    #         refractive_index_substrate (float, str): can be a number or a function n(x,z)

    #         array1 (numpy.array): array (x,z) that delimits the first surface
    #         array2 (numpy.array): array (x,z) that delimits the second surface
    #         x_sides (float, float): limiting upper and lower values in x,
    #         angle (float): angle of rotation (radians): TODO -> not working
    #         v_globals (dict): dict with global variables -> TODO perhaps it is not necessary
    #         interp_kind: 'linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic'
    #     """

    #     x0, z0 = r0

    #     f1_interp = interp1d(
    #         array1[:, 0] + x0,
    #         array1[:, 1] + z0,
    #         kind=interp_kind,
    #         bounds_error=False,
    #         fill_value=array1[0, 1] + z0,
    #         assume_sorted=True,
    #     )

    #     f2_interp = interp1d(
    #         array2[:, 0] + x0,
    #         array2[:, 1] + z0,
    #         kind=interp_kind,
    #         bounds_error=False,
    #         fill_value=array2[0, 1] + z0,
    #         assume_sorted=True,
    #     )

    #     F1 = f1_interp(self.x)
    #     F2 = f2_interp(self.x)

    #     if has_draw is True:
    #         plt.figure()
    #         plt.plot(self.x, F1)
    #         plt.plot(self.x, F2, "r")

    #     Xrot, Zrot = self.__rotate__(angle, r0)

    #     i_z1, _, _ = nearest2(self.z, F1)
    #     i_z2, _, _ = nearest2(self.z, F2)
    #     inside = np.zeros_like(self.n, dtype=bool)

    #     for i, xi in enumerate(self.x):
    #         minor, mayor = min(i_z1[i], i_z2[i]), max(i_z1[i], i_z2[i])
    #         inside[i, minor:mayor] = True

    #     if refractive_index_mask not in (None, "", []):
    #         inside_substrate = np.zeros_like(self.u)
    #         z_subst_0 = np.max(F1)
    #         z_subst_1 = np.min(F2)

    #         i_z1, _, _ = nearest(self.z, z_subst_0)
    #         i_z2, _, _ = nearest(self.z, z_subst_1)
    #         inside_substrate[:, i_z1:i_z2] = refractive_index_substrate

    #     if x_sides is None:
    #         self.n[inside] = refractive_index_mask
    #         if refractive_index_mask not in (None, "", []):
    #             inside_substrate[:, i_z1:i_z2] = refractive_index_substrate
    #             self.n[inside_substrate] = refractive_index_substrate

    #         return inside

    #     else:
    #         inside2 = Xrot < x_sides[1]
    #         inside3 = Xrot > x_sides[0]

    #         self.n[inside * inside2 * inside3] = refractive_index_mask
    #         self.n[inside_substrate] = refractive_index_substrate

    #         return inside * inside2 * inside3

    @check_none("x", "z", raise_exception=bool_raise_exception)
    def insert_array_masks(
        self,
        txz,
        refractive_index: float,
        space: tuple[float],
        margin: tuple[float] | float = 0,
        angle: float = 0 * degrees,
    ):
        """Generates a matrix of shapes given in txz.

        Args:
            txz (Scalar_mask_XZ): Mask of the desired figure to be drawn
            space (float, float) or (float): spaces between figures.
            margin (float, float) or (float): extra space outside the mask
            angle (float): Angle to rotate the matrix of circles

        Returns:
            (int): number of points in the mask
        """

        if isinstance(space, (int, float)):
            delta_x, delta_z = (space, space)
        else:
            delta_x, delta_z = space

        if isinstance(margin, (float, int)):
            margin_x, margin_z = (margin, margin)
        else:
            margin_x, margin_z = margin

        assert delta_x > 0 and delta_z > 0

        nj = np.zeros_like(self.X)

        X = margin_x + np.arange(self.x.min(), self.x.max() + delta_x, delta_x)
        Z = margin_z + np.arange(self.z.min(), self.z.max() + delta_z, delta_z)

        mask = txz.n - txz.n_background

        for i, x_i in enumerate(X):
            i_xcercano, _, _ = nearest(self.x, x_i)
            for j, z_j in enumerate(Z):
                j_zcercano, _, _ = nearest(self.z, z_j)
                if x_i < self.x.max() and x_i > self.x.min() and z_j < self.z.max() and z_j > self.z.min():
                    nj[i_xcercano, j_zcercano] = 1

        n_new = fftconvolve(nj, mask, mode="same")
        # u[u > 1] = refractive_index
        self.n = n_new + self.n_background
        return self

    # @check_none('x', 'z', 'u', raise_exception=bool_raise_exception)
    def repeat_structure(self, num_repetitions: tuple[int, int], position: str = "center", new_field: bool = True):
        """Repeat the structure (n x m) times.

        Args:
            num_repetitions (int, int): Number of repetitions of the mask
            position (string or number,number): 'center' (centred at (0, 0)), 'previous' (starts at the first
                point of the structure) or (x, z) of the first point.
            new_field (bool): If True, a new mask is produced, else, the mask is modified.

        Returns:
            Scalar_mask_XZ if new_field is True, else None.

        """

        n_new = np.tile(self.n, (num_repetitions[1], num_repetitions[0]))

        # the structure is copied: the same step dx, dz (B05), num_repetitions times the number of points
        dx = self.x[1] - self.x[0]
        dz = self.z[1] - self.z[0]
        x_new = np.arange(num_repetitions[0] * len(self.x)) * dx
        z_new = np.arange(num_repetitions[1] * len(self.z)) * dz

        if isinstance(position, str) and position == "center":
            x_new = x_new - (x_new[-1] + x_new[0]) / 2
            z_new = z_new - (z_new[-1] + z_new[0]) / 2
        elif isinstance(position, str) and position == "previous":  # starts where the structure starts (B03)
            x_new = x_new + self.x[0]
            z_new = z_new + self.z[0]
        else:  # (x, z) of the first point (B04)
            x_new = x_new + position[0]
            z_new = z_new + position[1]

        if new_field is True:
            t_new = Scalar_mask_XZ(x=x_new, z=z_new, wavelength=self.wavelength, n_background=self.n_background)
            t_new.n = n_new
            return t_new

        self.x = x_new
        self.z = z_new
        self.X, self.Z = np.meshgrid(x_new, z_new)
        self.n = n_new
        self.u = np.zeros_like(n_new, dtype=complex)

    # @check_none('x', 'z', 'u', raise_exception=bool_raise_exception)
    def add_surfaces(
        self,
        fx,
        x_sides: tuple[float, float],
        refractive_index: complex | float | str,
        min_incr: float = 0.1,
        angle: float = 0 * degrees,
    ):
        """A topography fx is added to one of the faces of object u (self.n).

        Args:
            u (Scalar_mask_XZ): topography
            fx (numpy.array, numpy.array):  [x1, fx1], [x2, fx2] array with topography to add
            x_sides (float, float): positions of edges
            refractive_index (float, str): refractive index: number of string
            min_incr (float): minimum variation of refractive index to detect edge.
            angle (float (float, float)): angle and optative rotation angle.
        """

        z0 = self.z
        x0 = self.x
        len_z = len(z0)
        len_x = len(x0)

        # plt.figure()
        # plt.imshow(np.abs(self.n).transpose(), aspect="auto")

        diff1a = np.diff(np.abs(self.n), axis=0)
        diff1a = np.append(diff1a, np.zeros((1, len_x)), axis=0)

        # print(diff1a.shape, len_x)
        # plt.figure()
        # plt.plot(diff1a)

        iz_l, ix_l = (diff1a > min_incr).nonzero()
        iz_r, ix_r = (diff1a < -min_incr).nonzero()

        # plt.figure()
        # plt.plot(ix_l, iz_l, 'r.')
        # plt.plot(ix_r, iz_r, 'b.')

        x_lens_l = x0[ix_l]
        h_lens_l = z0[iz_l]

        x_lens_r = x0[ix_r]
        h_lens_r = z0[iz_r]

        fx1, fx2 = fx

        if fx1 is not None:
            x_1, h_1 = fx1  # first surface
            h_1_new = np.interp(x_lens_l, x_1, h_1)
            h_lens_l = h_lens_l + h_1_new
        if fx2 is not None:
            x_2, h_2 = fx2  # second surface
            h_2_new = np.interp(x_lens_r, x_2, h_2)
            h_lens_r = h_lens_r + h_2_new

        len_z1 = len(x_lens_l)
        fx1_n = np.concatenate((x_lens_l, h_lens_l)).reshape(2, len_z1)

        len_z2 = len(x_lens_r)
        fx2_n = np.concatenate((x_lens_r, h_lens_r)).reshape(2, len_z2)

        # plt.figure()
        # plt.plot(fx1_n[:,0], fx1_n[:,1], 'g.')
        # plt.plot(fx2_n[:,0], fx2_n[:,1], 'k.')

        previous_profile = self.borders
        self.clear_refractive_index()

        self.mask_from_array(
            r0=(0 * um, 0 * um),
            refractive_index=refractive_index,
            array1=fx1_n,
            array2=fx2_n,
            x_sides=x_sides,
            angle=0 * degrees,
            interp_kind="linear",
            has_draw=False,
        )

        self.surface_detection()
        new_profile = self.borders

        return previous_profile, new_profile

    @check_none("n", raise_exception=bool_raise_exception)
    def discretize_refractive_index(
        self,
        num_layers: tuple[int, int] | None = None,
        n_layers: NDArrayComplex | complex = None,
        new_field: bool = False,
    ):
        """Takes a refractive index an discretize it according refractive indexes.

        Args:
            num_layers ((int,int), optional): number of layers (for real and imaginary parts), without counting background. Defaults to None.
                By default, both parameters are None, but one of then must be filled. If both are present, num_layers is considered
            n_layers (np.array, optional): array with refractive indexes to discretize. Defaults to None.
            new_field (bool): If True, it generates a new field.

        Returns:
            (np.array): refractive indexes selected.
        """

        def _discretize_(refractive_index: NDArrayComplex, n_layers: int):
            """internal function to discretize the refractive index

            Args:
                refractive_index (NDArrayComplex): refractive index
                n_layers (int): number of layers

            Returns:
                NDArrayComplex: discretized refractive index
            """
            n_new = np.zeros_like(refractive_index, dtype=float)

            i_n, _, _ = nearest2(n_layers, refractive_index)
            i_n = i_n.reshape(refractive_index.shape)

            for i, n in enumerate(n_layers):
                n_new[i_n == i] = n_layers[i]

            return n_new

        if num_layers is not None:
            if isinstance(num_layers, int):
                num_layers = (num_layers, 1)

        n_real = np.around(self.n.real, 4)
        kappa = np.around(self.n.imag, 4)

        if num_layers[0] is not None:
            if num_layers[0] > 1:
                repeated_values = np.unique(n_real)
                repeated_values = np.delete(repeated_values, np.where(repeated_values == self.n_background))

                n_min, n_max = repeated_values.min(), repeated_values.max()
                n_layers = np.linspace(n_min, n_max, num_layers[0])
                n_layers = np.append(n_layers, self.n_background)
                n_layers = np.unique(n_layers)
                n_new = _discretize_(n_real, n_layers)
            else:
                n_new = n_real
        else:
            n_new = n_real

        if num_layers[1] is not None:
            if num_layers[1] > 1:
                repeated_values = np.unique(kappa)

                k_min, k_max = repeated_values.min(), repeated_values.max()
                k_layers = np.linspace(k_min, k_max, num_layers[1])
                k_layers = np.unique(k_layers)
                k_new = _discretize_(kappa, k_layers)
            else:
                k_new = np.zeros_like(kappa)
                k_new[kappa > kappa.max() / 2] = kappa.max()
        else:
            k_new = kappa

        if new_field is True:
            t_new = self.duplicate()
            t_new.u = np.zeros_like(t_new.u)
            t_new.n = n_new + 1j * k_new
            return t_new
        else:
            self.n = n_new + 1j * k_new

    def image(self, filename: str, n_max: float, n_min: float, angle: float = 0 * degrees, invert: bool = False):
        """Converts an image file in an xz-refractive index matrix.
        If the image is gray-scale the refractive index is gradual between n_min and n_max.
        If the image is color, we get the first Red frame

        Args:
            filename (str): filename of the image
            n_max (float): maximum refractive index
            n_min (float): minimum refractive index
            angle (float): angle to rotate the image in radians
            invert (bool): if True the image is inverted

        TODO: Now it is only possible that image size is equal to XZ, change using interpolation
            Rotation position
        """

        image3D = mpimg.imread(filename)
        if len(image3D.shape) > 2:
            image = image3D[:, :, 0]
        else:
            image = image3D

        # angle is in degrees
        image = ndimage.rotate(image, angle * 180 / np.pi, reshape=False)
        image = np.array(image)
        image = (image - image.min()) / (image.max() - image.min())

        if invert is False:
            image = image.max() - image
        self.n = n_min + image * (n_max - n_min)

    def dxf(
        self,
        filename_dxf: str,
        n_max: float,
        n_min: float,
        num_pixels: tuple[int, int] | None = None,
        extent: tuple[float] | None = None,
        units: str = "um",
        invert: bool = False,
        verbose: bool = False,
    ):
        """Loads a dxf file. Internally it has the extension of the drawing, so it is not required to generate x,y spaces. It is possible with extent, but then the file is scaled. Warning: Dxf files are usually in mm. and diffractio works in um. To generate .u, a temporal .png file is generated.

        Args:
            filename_dxf (str): DXF filename .dxf
            num_pixels (tuple[int, int] | None, optional): If . Defaults to None.
            extent (_type_, optional): _description_. Defaults to None.
            units (str, optional): _description_. Defaults to 'mm'.
            invert (bool, optional): _description_. Defaults to False.
            filename_png (str, optional): _description_. Defaults to 'new.png'.
            has_draw (bool, optional): _description_. Defaults to True.
            verbose (bool, optional): _description_. Defaults to True.
        """
        import_optional("ezdxf", "dxf")
        from .utils_dxf import load_dxf

        if self.x is not None:
            num_pixels = len(self.z), len(self.x)

        image_new, p_min, p_max, msp = load_dxf(filename_dxf, num_pixels, verbose)
        image_new = np.flipud(image_new)
        image_new = np.transpose(image_new)

        if units == "mm":
            p_min = p_min * 1000
            p_max = p_max * 1000
        elif units == "inches":
            p_min = p_min * 25400
            p_max = p_max * 25400

        if self.x is None:
            if extent is None:
                self.z = np.linspace(p_min[0], p_max[0], num_pixels[0])
                self.x = np.linspace(p_min[1], p_max[1], num_pixels[1])
                self.X, self.Z = np.meshgrid(self.x, self.z)
                self.n = self.n_background * np.ones_like(self.X)
                self.u = np.zeros_like(self.X, dtype=complex)
            else:
                self.z = np.linspace(extent[2], extent[3], num_pixels[0])
                self.x = np.linspace(extent[0], extent[1], num_pixels[1])
                self.X, self.Z = np.meshgrid(self.x, self.z)
                self.n = self.n_background * np.ones_like(self.X)
                self.u = np.zeros_like(self.X, dtype=complex)

        if invert is True:
            image_new = 1 - image_new

        self.n = self.n + image_new * (n_max - n_min)
        # TODO: n_min is not used: the index goes from n_background to n_background + (n_max - n_min)

    @check_none("x", "z", "X", raise_exception=bool_raise_exception)
    def dots(self, positions: tuple[float, float], refractive_index: float = 1.0):
        """Generates 1 or several point masks at positions r0

        Args:
            positions (float, float) or (np.array, np.array): (x,z) point or points where mask is 1
            refractive_index (float): refractive index
        """
        x0, z0 = positions
        n = np.zeros_like(self.X)

        if type(positions[0]) in (int, float):
            i_x0, _, _ = nearest(self.x, x0)
            i_z0, _, _ = nearest(self.z, z0)
            n[i_x0, i_z0] = refractive_index
        else:
            i_x0s, _, _ = nearest2(self.x, x0)
            i_z0s, _, _ = nearest2(self.z, z0)
            for i_x0, i_z0 in zip(i_x0s, i_z0s):
                n[i_x0, i_z0] = refractive_index

        self.n = n
        return self

    def semi_plane(
        self,
        r0: tuple[float, float],
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Inserts a semi-cylinder in background (x>x0). If something else previous, it is removed.

        Args:
            r0=(x0,z0) (float,float): Location of the same plane.
            refractive_index (float, str): refractive index.
            angle (float): angle of rotation of the semi-plane, in radians
            rotation_point (float, float). Rotation point
        """

        x0, z0 = r0
        if rotation_point is None:
            rotation_point = r0  # DUDA

        cond1 = "Zrot>{}".format(z0)

        Fs = [cond1]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={})
        return inside

    def layer(
        self,
        r0: tuple[float, float],
        depth: float,
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Insert a layer. If it is something else previous, it is removed.

        Args:
        r0 (float, float): (x0,z0) Location of the same plane, for example (0*um, 20*um)
        depth (float): depth of the layer
        refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
        angle (float): angle of rotation of the semi-plane, in radians
        rotation_point (float, float). Rotation point
        """

        x0, z0 = r0
        if rotation_point is None:
            rotation_point = r0

        cond1 = "Zrot>{}".format(z0)
        cond2 = "Zrot<{}".format(z0 + depth)

        Fs = [cond1, cond2]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={})
        return inside

    def square(
        self,
        r0: tuple[float, float],
        size: tuple[float, float],
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Insert a square in background. Anything previous, is removed.

        Args:
            r0 (float, float): (x0,z0) Location of the square, for example (0*um, 20*um)
            size (float, float): x,z size of the square
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle (float): angle of rotation of the semi-plane, in radians
            rotation_point (float, float). Rotation point
        """

        x0, z0 = r0

        if isinstance(size, (float, int, complex)):
            sizex, sizez = size, size
        else:
            sizex, sizez = size

        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, r0)

        # Definition of square/square
        xmin = x0 - sizex / 2
        xmax = x0 + sizex / 2
        zmin = z0 - sizez / 2
        zmax = z0 + sizez / 2

        cond1 = "Xrot<{}".format(xmax)
        cond2 = "Xrot>{}".format(xmin)
        cond3 = "Zrot<{}".format(zmax)
        cond4 = "Zrot>{}".format(zmin)

        Fs = [cond1, cond2, cond3, cond4]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={"np": np})

        return inside

    @check_none("n", raise_exception=bool_raise_exception)
    def slit(
        self,
        r0: tuple[float, float],
        aperture: float,
        depth: float,
        refractive_index: complex | float | str,
        refractive_index_center: complex | float | str = "",
        angle: float = 0,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Insert a slit in background.

        Args:
            r0 (float, float): (x0,z0) Location of the square, for example (0*um, 20*um)
            aperture (float): length of the opened part of the slit
            depth (float): depth of the slit
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            refractive_index_center (float, str?): refractive index of center
                if refractive_index_center='', [], 0 then we copy what it was previously at aperture
            angle (float): angle of rotation of the semi-plane, in radians
            rotation_point (float, float). Rotation point
        """

        x0, z0 = r0
        if rotation_point is None:
            rotation_point = r0

        n_back = deepcopy(self.n)

        cond1 = "Zrot>{}".format(z0)
        cond2 = "Zrot<{}".format(z0 + depth)
        cond3 = "Xrot<{}".format(x0 + aperture / 2)
        cond4 = "Xrot>{}".format(x0 - aperture / 2)

        Fs1 = [cond1, cond2]

        inside_slit = self.object_by_surfaces(rotation_point, refractive_index, Fs1, angle, v_globals={})

        Fs2 = [cond1, cond2, cond3, cond4]
        if refractive_index_center not in ("", [], 0):
            inside = self.object_by_surfaces(rotation_point, refractive_index_center, Fs2, angle, v_globals={})
        elif refractive_index_center in ("", [], 0):
            inside = self.object_by_surfaces(rotation_point, 1, Fs2, angle, v_globals={})
            self.n[inside] = n_back[inside]
        return inside_slit != inside

    def shaped_slit(
        self,
        z0: float,
        depth: float,
        aperture: float,
        refractive_index: complex,
        n: tuple[int, int] = (2, 2),
        vertex: float = None,
    ):
        """
        Creates a mask with differently shaped edges, based on a superellipse.

        Args:
            z0 (float): position of the slit along the z axes.
            depth (float): depth of the slit (z axis).
            vertex (float): length of the slit's tip (x axis).
            aperture (float): slit separation (x axis).
            refractive_index (complex): refractive index of the slit material.
            n (float, float) =  degrees of freedom of the next equation, n = (n1, n2)

        Note:
                n1 = n2 = 1: for a square
                n1 = n2 = 2: for a circle
                n1 = n2 = 0.5: for a superellipse

        To do:
            Add the possibility to rotate the slit and modify the location of the aperture in x axis.

        Returns:
            t0 : slit mask with triangular edges.
        """

        if vertex == None:
            vertex = depth / 2

        frame_xz = dict(x=self.x, z=self.z, wavelength=self.wavelength)

        t0 = Scalar_mask_XZ(**frame_xz)

        t0.super_ellipse(
            r0=((-(aperture / 2) - vertex), (z0 + (depth / 2))),
            radius=(depth / 2, vertex),
            refractive_index=refractive_index,
            n=n,
            angle=-90 * degrees,
        )
        t0.super_ellipse(
            r0=(((aperture / 2) + vertex), (z0 + (depth / 2))),
            radius=(depth / 2, vertex),
            refractive_index=refractive_index,
            n=n,
            angle=90 * degrees,
        )
        t0.slit(r0=(0 * um, z0), aperture=aperture + (vertex * 2), depth=depth, refractive_index=refractive_index)

        self.n = t0.n

    def slit_vertex(
        self,
        z0: float,
        depth: float,
        vertex: float,
        aperture: float,
        vertex_percentage: float,
        refractive_index: complex,
    ):
        """
        Generates a slit mask with a sharp tip whose position can be adjusted.

        Args:
            z0 (float): position of the slit along the z axes.
            depth (float): depth of the slit (z axis).
            vertex (float): length of the slit's tip (x axis).
            aperture (float): slit separation (x axis).
            vertex_percentage (float): Ranges from 0 to 100, where 0 represents the beginning of the slit and 100 represents the end.
            refractive_index (complex): refractive index of the slit material.

        To do:
            Add the possibility to rotate the slit and modify the location of the aperture in x axis.

        Returns:
            t0 : slit mask with triangular edges.
        """

        half_separation = aperture / 2
        value = (vertex_percentage * depth) / 100

        # Definition of the coordinates (top part):

        p1 = (z0, (self.x[-1]))
        p2 = (z0, (half_separation + vertex))
        p3 = ((z0 + value), half_separation)
        p4 = ((z0 + depth), (half_separation + vertex))
        p5 = ((z0 + depth), (self.x[-1]))

        top_vertex_position = np.array([p1, p2, p3, p4, p5])

        # Definition of the coordinates (bottom part):

        q1 = (z0, (self.x[-0]))
        q2 = (z0, (-half_separation - vertex))
        q3 = ((z0 + value), -half_separation)
        q4 = ((z0 + depth), (-half_separation - vertex))
        q5 = ((z0 + depth), (self.x[-0]))

        bottom_vertex_position = np.array([q1, q2, q3, q4, q5])

        t0 = Scalar_mask_XZ(self.x, self.z, self.wavelength)
        t0.polygon(vertices=top_vertex_position, refractive_index=refractive_index)
        t0.polygon(vertices=bottom_vertex_position, refractive_index=refractive_index)

        self.n = t0.n

    def cylinder(
        self,
        r0: tuple[float, float],
        radius: tuple[float, float],
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Insert a cylinder in background.

        Args:
            r0 (float, float): (x0,z0) Location of the cylinder, for example (0*um, 20*um)
            radius (float, float): radius x,y of the cylinder (ellipsoid)
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle (float): angle of rotation of the semi-plane, in radians
            rotation_point (float, float). Rotation point
        """

        x0, z0 = r0
        if rotation_point is None:
            rotation_point = r0

        if isinstance(radius, (float, int, complex)):
            radiusx, radiusz = (radius, radius)
        else:
            radiusx, radiusz = radius

        cond = "(Xrot - {})**2 / {}**2 + (Zrot- {})**2 / {}**2 < 1".format(x0, radiusx, z0, radiusz)

        Fs = [cond]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={})
        return inside

    def semi_cylinder(
        self,
        r0: tuple[float, float],
        radius: tuple[float, float],
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Insert a semi_cylinder in background.

        Args:
            r0 (float, float): (x0,z0) Location of the square, for example (0*um, 20*um)
            radius (float, float): radius x,y of the cylinder (ellipsoid)
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle (float): angle of rotation of the semi-plane, in radians
            rotation_point (float, float). Rotation point
        """

        x0, z0 = r0
        if rotation_point is None:
            rotation_point = r0

        if isinstance(radius, (float, int, complex)):
            radiusx, radiusz = (radius, radius)
        else:
            radiusx, radiusz = radius

        cond1 = "Zrot>{}".format(z0)
        cond2 = "(Xrot - {})**2 / {}**2 + (Zrot- {})**2 / {}**2 < 1".format(x0, radiusx, z0, radiusz)

        Fs = [cond1, cond2]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={})
        return inside

    def super_ellipse(
        self,
        r0: tuple[float, float],
        radius: float,
        refractive_index: complex,
        n: tuple[int, int] = (2, 2),
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Super_ellipse. Abs((Xrot - x0) / radiusx)^n1 + Abs((Zrot - z0)) / radiusz )^n2

        Args:
            r0 (float, float): center of super_ellipse
            radius (float, float): radius of the super_ellipse
            refractive_index (complex): refractive index of the suèr_ellipse
            n (float, float) =  degrees of freedom of the next equation, n = (n1, n2)
            angle (float): angle of rotation in radians

        Note:
            n1 = n2 = 1: for a square
            n1 = n2 = 2: for a circle
            n1 = n2 = 0.5: for a superellipse

        References:
            https://en.wikipedia.org/wiki/Superellipse


        Example:
            super_ellipse(r0=(0*um, 0*um), radius=(250*um, 125*um), angle=0*degrees)
        """

        if isinstance(r0, (float, int)):
            x0, z0 = (r0, r0)
        else:
            x0, z0 = r0

        if isinstance(n, (int, float)):
            nx, nz = (n, n)
        else:
            nx, nz = n

        assert nx > 0 and nz > 0

        if isinstance(radius, (float, int)):
            radiusx, radiusz = (radius, radius)
        else:
            radiusx, radiusz = radius

        # Rotation of the super-ellipse
        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, (x0, z0))
        Xrot, Zrot = self.__rotate__(angle, rotation_point)

        # Definition of transmittance
        inside = (np.abs((Xrot - x0) / radiusx) ** nx + np.abs((Zrot - z0) / radiusz) ** nz) < 1

        self.n[inside] = refractive_index

        return inside

    def aspheric_surface_z(
        self,
        r0: tuple[float, float],
        refractive_index: complex | float | str,
        cx: float,
        Qx: float = 0,
        a: tuple[float, ...] = (),
        side: str = "left",
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Aspheric surface: the material fills one side of the surface.

        Args:
            r0 (float, float): (x0, z0) position of the vertex.
            refractive_index (float, complex, str): refractive index of the material.
            cx (float): curvature at the vertex, 1/R (0 for a plane).
            Qx (float): conic constant (0 sphere, -1 paraboloid). Defaults to 0.
            a (tuple[float, ...]): aspheric coefficients (a2, a3, a4, ...) of x^4, x^6, x^8, ...: any number of them.
                Defaults to () (conic surface).
            side (str): 'left': material at z < surface; 'right': material at z > surface. Defaults to 'left'.
            angle (float): rotation angle, counterclockwise around +y. Defaults to 0.
            rotation_point (float, float) | None: centre of the rotation. Defaults to None (r0).

        Reference:
            Standard sag of an aspheric surface, z(x) = c x^2 / (1 + sqrt(1 - (1 + Q) c^2 x^2)) + a2 x^4 + a3 x^6 + ...:
            ISO 10110-12 (Optics and photonics. Preparation of drawings for optical elements and systems. Part 12:
            Aspheric surfaces) and https://en.wikipedia.org/wiki/Aspheric_lens. See utils_math.aspheric_sag.

        Returns:
            numpy.array: bool array with the positions inside the material.
        """
        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, r0)

        if side == "left":
            cond = "Zrot < z0 + aspheric_sag(Xrot - x0, cx, Qx, a)"
        elif side == "right":
            cond = "Zrot > z0 + aspheric_sag(Xrot - x0, cx, Qx, a)"
        else:
            raise ValueError("side must be 'left' or 'right', not {}".format(side))

        # the values are variables of the condition, not text inside it (B110)
        v_globals = dict(aspheric_sag=aspheric_sag, x0=r0[0], z0=r0[1], cx=cx, Qx=Qx, a=a)

        inside = self.object_by_surfaces(rotation_point, refractive_index, [cond], angle, v_globals=v_globals)
        return inside

    def aspheric_lens(
        self,
        r0: tuple[float, float],
        aperture_radius: float,
        cx: tuple[float, float],
        thickness: float,
        refractive_index: complex | float | str,
        Qx: tuple[float, float] = (0, 0),
        a: tuple[tuple[float, ...], tuple[float, ...]] = ((), ()),
        mask: tuple | None = None,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Aspheric lens: material between two aspheric surfaces, with a transversal aperture of radius `aperture_radius`.

        Args:
            r0 (float, float): (x0, z0) position of the vertex of the first surface.
            aperture_radius (float): radius of the aperture of the lens (half of its width in x).
            cx (float, float): curvatures at the vertices, 1/R, of the two surfaces (0 for a plane).
            thickness (float): distance between the vertices of the two surfaces.
            refractive_index (float, complex, str): refractive index of the lens.
            Qx (float, float): conic constants of the two surfaces (0 sphere, -1 paraboloid). Defaults to (0, 0).
            a (tuple, tuple): aspheric coefficients of each surface, ((a2, a3, ...), (a2, a3, ...)), of x^4, x^6, ...:
                any number of them. Defaults to ((), ()) (conic surfaces).
            mask (tuple | None): if not None, (thickness, refractive index) of an absorbing pupil around the lens,
                centred at the centre of the lens and rotated with it. Defaults to None.
            angle (float): rotation angle, counterclockwise around +y. Defaults to 0.
            rotation_point (float, float) | None: centre of the rotation. Defaults to None (r0).

        Reference:
            Standard sag of an aspheric surface, z(x) = c x^2 / (1 + sqrt(1 - (1 + Q) c^2 x^2)) + a2 x^4 + a3 x^6 + ...:
            ISO 10110-12 (Optics and photonics. Preparation of drawings for optical elements and systems. Part 12:
            Aspheric surfaces) and https://en.wikipedia.org/wiki/Aspheric_lens. See utils_math.aspheric_sag.
            Focal length (thick lens formula, paraxial): https://en.wikipedia.org/wiki/Focal_length

        Returns:
            focal (float): focal length (thick lens formula, in the medium n_background; nan for a gradient index).
            inside (numpy.array): bool array with the positions inside the lens.
        """
        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, r0)

        Fs = [
            "Zrot > z1 + aspheric_sag(Xrot - x0, c1, Q1, a1)",
            "Zrot < z2 + aspheric_sag(Xrot - x0, c2, Q2, a2)",
            "abs(Xrot - x0) < aperture_radius",
        ]
        # the values are variables of the conditions, not text inside them (B110)
        v_globals = dict(
            aspheric_sag=aspheric_sag,
            x0=r0[0],
            z1=r0[1],
            z2=r0[1] + thickness,
            c1=cx[0],
            c2=cx[1],
            Q1=Qx[0],
            Q2=Qx[1],
            a1=a[0],
            a2=a[1],
            aperture_radius=aperture_radius,
        )

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals=v_globals)

        if mask is not None:
            mask_thickness, mask_n = mask
            # absorbing pupil centred at the centre of the lens, rotated with it
            self.slit(
                r0=(r0[0], r0[1] + thickness / 2 - mask_thickness / 2),
                aperture=2 * aperture_radius,
                depth=mask_thickness,
                refractive_index=mask_n,
                angle=angle,
                rotation_point=rotation_point,
            )

        focal = thick_lens_focal(cx, thickness, refractive_index, n0=self.n_background)
        return focal, inside

    def lens(
        self,
        r0: tuple[float, float],
        aperture_radius: float,
        radii: tuple[float, float],
        thickness: float,
        refractive_index: complex | float | str,
        mask: tuple | None = (50 * um, 1 + 2.05j),
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Spherical lens, defined by the radii of curvature of its two surfaces and its thickness.

        Args:
            r0 (float, float): (x0, z0) position of the vertex of the first surface.
            aperture_radius (float): radius of the aperture of the lens (half of its width in x).
            radii (float, float): radii of curvature of the two surfaces (> 0: centre of curvature at larger z).
            thickness (float): distance between the vertices of the two surfaces.
            refractive_index (float, complex, str): refractive index of the lens.
            mask (tuple | None): if not None, (thickness, refractive index) of an absorbing pupil around the lens,
                centred at the centre of the lens and rotated with it. Defaults to (50 * um, 1 + 2.05j).
            angle (float): rotation angle, counterclockwise around +y. Defaults to 0.
            rotation_point (float, float) | None: centre of the rotation. Defaults to None (r0).

        Reference:
            Surfaces: see aspheric_lens (standard sag, ISO 10110-12).
            Focal length (thick lens formula, paraxial): https://en.wikipedia.org/wiki/Focal_length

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
            angle=angle,
            rotation_point=rotation_point,
        )

    def wedge(
        self,
        r0: tuple[float, float],
        length,
        refractive_index: complex | float | str,
        angle_wedge: float,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Insert a wedge pointing towards the light beam

        Args:
            r0 (float, float): (x0,z0) Location of the square, for example (0*um, 20*um)
            length (float): length of the long part (z direction)
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle_wedge (float), angle of the wedge in radians
            angle (float): angle of rotation of the semi-plane, in radians
            rotation_point (float, float). Rotation point
        """

        x0, z0 = r0
        if rotation_point is None:
            rotation_point = r0

        cond1 = "Xrot>{}".format(x0)
        cond2 = "Zrot<({}+{})".format(z0, length)
        cond3 = "(Xrot-{})<{}*(Zrot-{})".format(x0, np.tan(angle_wedge), z0)
        Fs = [cond1, cond2, cond3]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={})
        return inside

    def prism(
        self,
        r0: tuple[float, float],
        length: float,
        refractive_index: complex | float | str,
        angle_prism: float,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Similar to wedge but the use is different. Also the angle is usually different. One of the sides is parallel to x=x0.

        Args:
            r0 (float, float): (x0,z0) Location of the square, for example (0*um, 20*um)
            length (float): length of the long part (z direction)
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle_prism (float), angle of the prism in radians
            angle (float): angle of rotation of the semi-plane, in radians
            rotation_point (float, float). Rotation point
        """

        x0, z0 = r0
        if rotation_point is None:
            rotation_point = r0

        cond1 = "Xrot>{}".format(x0)
        cond2 = "Zrot-({})>{}*(Xrot-{})".format(z0, np.tan(angle_prism / 2), x0)
        cond3 = "Zrot-({})<{}*(Xrot-{})".format(z0 + length, np.tan(np.pi - angle_prism / 2), x0)

        Fs = [cond1, cond2, cond3]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={})
        return inside

    def biprism(
        self,
        r0: tuple[float, float],
        length: float,
        height: float,
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Fresnel biprism.

        Args:
            r0 (float, float): (x0,z0) Location of the square, for example (0*um, 20*um)
            length (float): length of the long part (z direction)
            height (float): height of biprism
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle (float): angle of rotation of the semi-plane, in radians
        """

        x0, z0 = r0
        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, r0)

        orientation = 1
        if orientation == 1:
            cond1 = "Zrot>{}".format(z0)
            cond2 = "Zrot-({})<{}*(Xrot-{})".format(z0 + height, -2 * height / length, x0)
            cond3 = "Zrot-({})<{}*(Xrot-{})".format(z0 + height, 2 * height / length, x0)
        else:
            cond1 = "Zrot<{}".format(z0)
            cond2 = "Zrot-({})>{}*(Xrot-{})".format(z0 - height, -2 * height / length, x0)
            cond3 = "Zrot-({})>{}*(Xrot-{})".format(z0 - height, +2 * height / length, x0)

        Fs = [cond1, cond2, cond3]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={})
        return inside

    def polygon(self, vertices: np.ndarray, refractive_index: complex):
        """
        Draws a polygon with the vertices given in a Nx2 numpy array.

        Args:
            vertices (np.array): mask refractive indexNx2 array with the z,x positions of the vertices.
            refractive_index (complex) : refractive index of the material

        """

        num_z, num_x = self.n.shape

        verticesz, _, _ = nearest2(self.x, vertices[:, 1])
        verticesx, _, _ = nearest2(self.z, vertices[:, 0])

        i_vertices = np.column_stack((verticesx, verticesz))

        # Create the coordinates of the matrix
        coordinates = np.column_stack((np.repeat(np.arange(num_z), num_x), np.tile(np.arange(num_x), num_z)))

        # Create the Path object of the polygon
        path = mpath.Path(i_vertices)

        # Verifies if each matrix's point is inside the polygon
        in_polygon = path.contains_points(coordinates)

        # Determines whether each matrix point lies within the polygon
        self.n[in_polygon.reshape((num_z, num_x))] = refractive_index

    def square_circle(
        self,
        r0: tuple,
        R1: float,
        R2: float,
        s: float,
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Between circle and square, depending on fill factor s

        s=0 circle, s=1 square

        Args:
            r0 (float, float): center of square_circle
            R1 (float): radius of first axis
            R2 (float): radius of first axis
            s (float): [0-1] shape parameter: s=0 circle, s=1 square
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle (float): angle of rotation in radians

        Reference:
            M. Fernandez Guasti, M. De la Cruz Heredia "diffraction pattern of a circle/square aperture" J.Mod.Opt. 40(6) 1073-1080 (1993)

        """
        x0, z0 = r0
        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, r0)

        # centred at r0 and limited to a rectangle 3 R1 x 3 R2 (the curve is open for s > 0). Before, it was
        # centred at (0, 0) and everything outside the rectangle, also other objects, was set to the background. B63
        X, Z = "(Xrot-({}))".format(x0), "(Zrot-({}))".format(z0)
        Fs = [
            "({X}**2/{R1}**2 + {Z}**2/{R2}**2 - {s}**2*{X}**2*{Z}**2/({R1}**2*{R2}**2)) < 1".format(X=X, Z=Z, R1=R1, R2=R2, s=s),
            "np.abs({})<{}".format(X, 1.5 * R1),
            "np.abs({})<{}".format(Z, 1.5 * R2),
        ]
        return self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={"np": np})

    def ronchi_grating(
        self,
        r0: tuple[float, float],
        period: float,
        fill_factor: float,
        length: float,
        height: float,
        Dx: float,
        refractive_index: complex | float | str,
        heigth_substrate: float,
        refractive_index_substrate: float,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Insert a ronchi grating in background.

        Args:
            r0 (float, float): (x0,z0) Location of the square, for example (0*um, 20*um)
            period (float): period of the grating
            fill_factor (float): [0,1], fill factor of the grating
            length (float): length of the grating
            height (float): height of the grating
            Dx (float): displacement of grating with respect x=0
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            heigth_substrate (float): height of the substrate
            refractive_index_substrate (float, str): refractive index of substrate,  1.5 + 1.0j
            angle (float): angle of rotation of the semi-plane, in radians
        """
        x0, z0 = r0
        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, r0)

        # substrate: a rectangle centred at r0; lines: from the top of the substrate, where
        # cos(2 pi (x - Dx) / period) <= cos(pi fill_factor), as Scalar_mask_X.ronchi_grating. Before, the lines
        # were extruded without rotation and the rows outside the grating were set to the background. B63
        if heigth_substrate > 0:
            self.square(r0, (length, heigth_substrate), refractive_index_substrate, angle, rotation_point)

        z_base = z0 + heigth_substrate / 2
        Fs = [
            "np.abs(Xrot-({}))<{}".format(x0, length / 2),
            "Zrot>={}".format(z_base),
            "Zrot<{}".format(z_base + height),
            "np.cos(2*np.pi*(Xrot-({}))/{})<={}".format(Dx, period, np.cos(np.pi * fill_factor)),
        ]
        return self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals={"np": np})

    def sine_grating(
        self,
        period: float,
        heigth_sine: float,
        heigth_substrate: float,
        r0: tuple[float, float],
        length: float,
        Dx: float,
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Insert a sine grating in background.

        Args:
            period (float): period of the grating
            fill_factor (float): [0,1], fill factor of the grating
            heigth_sine (float): height of the grating
            heigth_substrate (float): height of the substrate
            r0 (float, float): (x0,z0) Location of the square, for example (0*um, 20*um)
            length (float): length of the grating
            Dx (float): displacement of grating with respect x=0
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle (float): angle of rotation of the semi-plane, in radians
        """

        x0, z0 = r0
        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, r0)
        Xrot, Zrot = self.__rotate__(angle, rotation_point)

        c1 = Zrot < z0 + heigth_substrate - heigth_sine / 2 + heigth_sine / 2 * np.cos(
            2 * np.pi * (Xrot - x0 - Dx) / period
        )
        c2 = Zrot > z0
        conditionZ = c1 * c2  # a cosine profile limited by z0, not a sine
        conditionX = (Xrot > x0 - length / 2) * (Xrot < x0 + length / 2)
        inside = conditionZ * conditionX
        self.n[inside] = refractive_index
        return inside

    def blazed_grating(
        self, r0: tuple[float, float], period: float, blazed_order: int, refractive_index: float, thickness: float
    ):
        """
        Creates a blazed grating optimized for a given diffraction order.

        Args:
            r0 (tuple[float, float]): Position of the initial point of the blazed grating (x, z).
            period (float): Period of the grating.
            blazed_order (int): Diffraction order for which the blaze is optimized.
                The sign of the order determines the direction of the blaze (example, +1 or −1).
            refractive_index (float): Refractive index of the blazed grating material.
            thickness (float): Thickness of the grating.
        """

        x0 = r0[0]
        z0 = r0[1]
        x = self.x

        h_max = blazed_order * self.wavelength / (refractive_index - 1)
        height = ((x - x0) % period) / period * h_max

        z2 = np.ones_like(height)
        z2 *= thickness

        profile_1 = np.array((x, -height))
        profile_2 = np.array((x, z2))

        self.mask_from_array(
            r0=(x0, z0),
            refractive_index=refractive_index,
            array1=profile_1,
            array2=profile_2,
            x_sides=(x[0], x[-1]),
            interp_kind="linear",
        )

    def multilevel_grating(
        self, r0: tuple, period: float, num_levels: int, target_order: int, refractive_index: float, thickness: float
    ):
        """
        Creates a multilevel grating optimized for a given diffraction order.

        Args:
            r0 (tuple[float, float]): Position of the initial point of the grating (x, z).
            period (float): Period of the grating.
            num_levels (int): Number of discrete height levels used to approximate the continuous blazed profile.
            target_order (int): Diffraction order for which the blaze is optimized.
                The sign of the order determines the direction of the blaze (example, +1 or −1).
            refractive_index (float): Refractive index of the grating material.
            thickness (float): Thickness of the grating.
        """

        x0, z0 = r0
        x = self.x

        h_max = target_order * self.wavelength / (refractive_index - 1)
        height_continuous = ((x - x0) % period) / period * h_max

        delta_h = h_max / num_levels
        height_quantized = delta_h * np.floor(height_continuous / delta_h)

        bottom = np.full_like(height_quantized, thickness)

        profile_1 = np.array((x, -height_quantized))
        profile_2 = np.array((x, bottom))

        self.mask_from_array(
            r0=(x0, z0),
            refractive_index=refractive_index,
            array1=profile_1,
            array2=profile_2,
            x_sides=(x[0], x[-1]),
            interp_kind="linear",
        )

    def probe(
        self,
        r0: tuple[float, float],
        base: float,
        length: float,
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Probe with a sinusoidal shape.

        Args:
            r0 (float, float): (x0,z0) position of the center of base, for example (0*um, 20*um)
            base (float): base of the probe
            length (float): length of the graprobeing
            Dx (float): displacement of grating with respect x=0
            refractive_index (float, str): refractive index , for example: 1.5 + 1.0j
            angle (float): angle of rotation of the semi-plane, in radians
        """

        x0, z0 = r0
        angle, rotation_point = _angle_and_rotation_point(angle, rotation_point, r0)

        # cosine profile from z0: length at x0 and 0 at x0 +- base/2 (before, from length - z0)
        cond1 = "Zrot<{}+{}/2*(1+np.cos(2*np.pi*(Xrot-{})/{}))".format(z0, length, x0, base)
        cond2 = "Xrot<{}".format(x0 + base / 2)
        cond3 = "Xrot>{}".format(x0 - base / 2)
        cond4 = "Zrot>{}".format(z0)
        Fs = [cond1, cond2, cond3, cond4]
        v_globals = {"self": self, "np": np, "degrees": degrees, "um": um}
        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, angle, v_globals=v_globals)
        return inside

    @check_none("x", "z", raise_exception=bool_raise_exception)
    def rough_sheet(
        self,
        r0: tuple[float, float],
        size: float,
        t: float,
        s: float,
        refractive_index: complex | float | str,
        angle: float = 0 * degrees,
        rotation_point: tuple[float, float] | None = None,
    ):
        """Sheet with one of the surface rough.

        Args:
            r0 (float, float):(x0,z0) Location of cylinder, for example (0*um, 20*um)
            size (float, float): (sizex, sizez) size of the sheet
            s (float): std roughness
            t (float): correlation length of roughness
            refractive_index (float, str): refractive index
            angle (float): angle
            rotation_point (float, float): rotation point

        Returns:
            (numpy.array): inside, indexes [iz,ix] of surface

        References:
            According to Ogilvy p.224
        """

        x0, z0 = r0
        if rotation_point is None:
            rotation_point = r0

        if isinstance(size, (float, int, complex)):
            sizex, sizez = size, size
        else:
            sizex, sizez = size

        k = 2 * np.pi / self.wavelength
        xmin = x0 - sizex / 2
        xmax = x0 + sizex / 2

        # I do not want to touch the previous

        n_back = deepcopy(self.n)

        h_corr = roughness_1D(self.x, t, s)

        fx = h_corr / (k * (refractive_index - 1))  # heights

        cond1 = "Zrot>{}".format(z0)
        cond2 = "Xrot<{}".format(xmax)
        cond3 = "Xrot>{}".format(xmin)

        Fs = [cond1, cond2, cond3]

        inside = self.object_by_surfaces(rotation_point, refractive_index, Fs, 0, v_globals={})

        i_z, _, _ = nearest2(self.z, z0 + sizez - fx)
        i_final = len(self.z)
        for i in range(len(self.x)):
            self.n[i_z[i] : i_final, i] = n_back[i_z[i] : i_final, i]

        if angle != 0:
            self.rotate_field(angle, rotation_point, n_background=self.n_background)
        return inside
