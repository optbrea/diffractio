# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_fields_XZ.py
# Purpose:     Class for working with XZ scalar fields
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_field_XZ: scalar field in a plane XZ, with a refractive index n(x, z); z is the propagation axis.

Created with ``Diffractio("scalar", "field", x=x, z=z, wavelength=wavelength)``. It is the parent of
Scalar_mask_XZ, which has all its methods.

Lengths are in micrometres (um = 1). u, n, X and Z have shape (len(z), len(x)): u[k, i] is the field at (x[i],
z[k]).

Main attributes:

    * x, z (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * n (numpy.array): refractive index.
    * u0 (Scalar_field_X): incident field, at the first z.
    * u (numpy.array): complex field.
    * X, Z (numpy.array): positions of each point (numpy.meshgrid).
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``clear_refractive_index``, ``normalize``,
      ``cut_resample``, ``oversampling``, ``rotate_field``, ``mask_field``, ``smooth_refractive_index``,
      ``refractive_index_from_scalar_mask_XY``, ``save_data``, ``load_data``
    * Propagation: ``incident_field``, ``RS``, ``BPM``, ``BPM_inverse``, ``BPM_back_propagation``, ``PWD``,
      ``WPM``, ``fast_propagation``, ``RS_polychromatic``, ``BPM_polychromatic``, ``WPM_polychromatic``,
      ``final_field``
    * Parameters: ``intensity``, ``average_intensity``, ``check_intensity``, ``encircled_energy``,
      ``radius_encircled_energy``, ``beam_widths``, ``search_focus``, ``detect_index_variations``,
      ``surface_detection``, ``profile_longitudinal``, ``profile_transversal``
    * Drawing: ``draw``, ``draw_refractive_index``, ``draw_incident_field``, ``draw_profiles_interactive``,
      ``video``, ``video_wave``
"""

import copy
import hashlib
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from matplotlib import animation, cm
from numpy import concatenate, pi
from numpy.lib.scimath import sqrt as csqrt
from scipy.fft import fft, fftshift
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .__init__ import degrees, mm, np, num_threads_default, plt, seconds, um
from .backend import get_backend
from .config import (
    CONF_DRAWING,
    Draw_interactive_Options,
    Draw_refractive_index_Options,
    Draw_X_Options,
    Draw_XZ_Options,
    bool_raise_exception,
    get_scalar_options,
)
from .scalar_fields_X import PWD_kernel, RS_planes, RS_quality, Scalar_field_X, WPM_step
from .scalar_masks_X import Scalar_mask_X
from .scalar_sources_X import Scalar_source_X
from .utils_common import (
    add,
    check_none,
    get_date,
    get_instance_size_MB,
    get_scalar,
    is_empty,
    oversampling,
    print_progress,
    rmul,
)
from .utils_drawing import colorbar_option, normalize_draw, phase_colormap, planes_of_video, prepare_drawing, video_writer
from .utils_math import (
    WPM_POWER_TOLERANCE_SCALAR,
    WPM_damping,
    absorbing_edges_option,
    cut_resample_arrays,
    evaluate,
    extend_field,
    get_k,
    nearest,
    num_refractive_indexes,
    outside_padding,
    padded_coordinates,
    planes_with_edges,
    reduce_to_1,
    rotate_image,
    spline_degree,
    uniform_step,
    warn_BPM_reference,
    warn_PWD_quality,
    warn_RS_quality,
    warn_WPM_cost,
    warn_WPM_power,
    warn_WPM_sampling,
)
from .utils_optics import FWHM1D, beam_width_1D, detect_surfaces, field_parameters, normalize_field
from .utils_optics import encircled_energy as _encircled_energy
from .utils_optics import radius_encircled_energy as _radius_encircled_energy
from .utils_save import load_into, save_object
from .utils_typing import NDArrayComplex, NDArrayFloat



def _fingerprint(n) -> str:
    """Hash of the refractive index, to know if it has changed since the borders were detected."""
    return hashlib.blake2b(np.ascontiguousarray(n).view(np.uint8), digest_size=16).hexdigest()


class Scalar_field_XZ:
    """Class for working with XZ scalar fields.

    Args:
        x (numpy.array): linear array with equidistant positions.
            The number of data is preferibly :math:`2^n` .
        z (numpy.array): linear array with equidistant positions for z values
        wavelength (float): wavelength of the incident field
        n_background (float): refractive index of background
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions.
            The number of data is preferibly :math:`2^n` .
        self.z (numpy.array): linear array with equidistant positions for z values
        self.wavelength (float): wavelength of the incident field.
        self.u0 (numpy.array): (x) size x - field at the last z position
        self.u (numpy.array): (x,z) complex field
        self.n_background (numpy.array): (x,z) refractive index
        self.fast (bool): if True fast algorithm (approx. Hankle function)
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
        self.x = x
        self.z = z
        self.wavelength = wavelength
        self.n_background = n_background
        self.fast = False
        self.quality = 0
        self.borders = None
        self.CONF_DRAWING = CONF_DRAWING

        if x is not None and z is not None:
            self.X, self.Z = np.meshgrid(x, z)
            self.u0 = Scalar_field_X(x, wavelength)
            self.u = np.zeros_like(self.X, dtype=complex)
            self.n = n_background * np.ones(np.shape(self.X), dtype=complex)
        else:
            self.X = None
            self.Z = None
            self.u0 = None
            self.u = None
            self.n = None

        self.borders = None

        self.info = info
        self.reduce_matrix = "standard"  # 'None, 'standard', (5,5)
        self.type = "Scalar_field_XZ"
        self.date = get_date()

    @check_none("x", "z", "u", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents main data of the attributes"""

        Imin = (np.abs(self.u) ** 2).min()
        Imax = (np.abs(self.u) ** 2).max()
        phase_min = (np.angle(self.u)).min() / degrees
        phase_max = (np.angle(self.u)).max() / degrees
        n_min = np.abs(self.n).min()
        n_max = np.abs(self.n).max()
        kappa_min = np.imag(self.n).min()
        kappa_max = np.imag(self.n).max()
        print(f"{self.type}\n - x:  {self.x.shape},   z:  {self.z.shape},   u:  {self.u.shape}")
        print(
            f" - xmin:       {self.x[0]:2.2f} um,  xmax:      {self.x[-1]:2.2f} um,  Dx:   {self.x[1] - self.x[0]:2.2f} um"
        )
        print(
            f" - zmin:       {self.z[0]:2.2f} um,  zmax:      {self.z[-1]:2.2f} um,  Dz:   {self.z[1] - self.z[0]:2.2f} um"
        )
        print(f" - nmin:       {n_min:2.2f},     nmax:      {n_max:2.2f}")
        print(rf" - kappa_min:       {kappa_min:2.2f},     kappa_max:      {kappa_max:2.2f}")
        print(f" - Imin:       {Imin:2.2f},     Imax:      {Imax:2.2f}")
        print(f" - phase_min:  {phase_min:2.2f} deg, phase_max: {phase_max:2.2f} deg")

        print(f" - wavelength: {self.wavelength:2.2f} um")
        print(f" - date:       {self.date}")
        if self.info != "":
            print(f" - info:       {self.info}")
        return ""

    @check_none("x", "z", "u", raise_exception=bool_raise_exception)
    def __add__(self, other, kind: str = "standard"):
        """Adds two Scalar_field_XZ. For example two light sources or two masks.

        Args:
            other (Vector_field_X): 2nd field to add
            kind (str): instruction how to add the fields: ['source', 'mask', 'phases', 'no_overlap', 'distances'].
                - 'source': adds the fields as they are
                - 'mask': adds the fields as complex numbers and then normalizes so that the maximum amplitude is 1.
                - 'phases': adds the phases and then normalizes so that the maximum amplitude is 1.
                - 'np_overlap': adds the fields as they are. If the sum of the amplitudes is greater than 1, an error is produced
                - 'distances': adds the fields as they are. If the fields overlap, the field with the smallest distance is kept.

        Returns:
            Scalar_field_XZ: `u3 = u1 + u2`
        """

        u = add(self, other, kind="source")
        u.n = self.n + other.n

        return u

    @check_none("x", "z", "u", raise_exception=bool_raise_exception)
    def __sub__(self, other):
        """Subtract two Scalar_field_x. For example two light sources or two masks.

        Args:
            other (Scalar_field_X): field to subtract

        Returns:
            Scalar_field_X: `u3 = u1 - u2`
        """

        u3 = Scalar_field_XZ(self.x, self.z, self.wavelength, self.n_background)
        u3.n = self.n
        u3.u = self.u - other.u
        return u3

    @check_none("x", "z", "u", raise_exception=bool_raise_exception)
    def __rmul__(self, number: float | complex | int):
        """Multiply a field by a number.  For example  :math: `u_1(x)= m * u_0(x)`.

        Args:
            number (float | complex | int): number to multiply the field.
            kind (str): instruction how to add the fields: ['intensity', 'amplitude', 'phase'].
                - 'intensity': Multiply the intensity of the field by the number.
                - 'amplitude': Multiply the amplitude of the field by the number.
                - 'phase': Multiply the phase of the field by the number.

        Returns:
            Scalar_field_XYZ:
        """

        if self.type == "Scalar_mask_XZ":
            t = rmul(self, number, kind="intensity")
        elif self.type == "Scalar_field_XZ":
            t = rmul(self, number, kind="amplitude")

        return t

    @check_none("x", "z", "u", raise_exception=bool_raise_exception)
    def rmul(self, number, kind):
        """Multiply a field by a number.  For example  :math: `u_1(x)= m * u_0(x)`.

        This function is general for all the SCALAR modules of the package. After, this function is called by the rmul method of each class.
        When module is for sources, any value for the number is valid. When module is for masks, the modulus is <=1.

        The kind parameter is used to specify how to multiply the field. The options are:
        - 'intensity': Multiply the intensity of the field by the number.
        - 'amplitude': Multiply the amplitude of the field by the number.
        - 'phase': Multiply the phase of the field by the number.

        Args:
            number (float | complex | int): number to multiply the field.
            kind (str): instruction how to add the fields: ['intensity', 'amplitude', 'phase'].
                - 'intensity': Multiply the intensity of the field by the number.
                - 'amplitude': Multiply the amplitude of the field by the number.
                - 'phase': Multiply the phase of the field by the number.

        Returns:
            The field multiplied by the number.
        """

        t = rmul(self, number, kind)

        return t

    @check_none("x", "z", raise_exception=bool_raise_exception)
    def __rotate__(self, angle: float, position=None):
        """Rotation of X,Z with respect to position

        Args:
            angle (float): angle to rotate, in radians
            position (float, float): position of center of rotation
        """

        if position is None:
            x0 = (self.x[-1] + self.x[0]) / 2
            z0 = (self.z[-1] + self.z[0]) / 2
        else:
            # rotation
            x0, z0 = position

        # a positive angle rotates the objects counterclockwise around +y (from +z towards +x), as XY around +z
        # and XYZ around +y (right-hand rule). The coordinates are rotated by -angle. B63
        variables = dict(X=self.X, Z=self.Z, x0=x0, z0=z0, c=np.cos(angle), s=np.sin(angle))
        Xrot = evaluate("x0 + (X - x0) * c - (Z - z0) * s", variables)
        Zrot = evaluate("z0 + (X - x0) * s + (Z - z0) * c", variables)
        return Xrot, Zrot

    def size(self, verbose: bool = False):
        """returns the size of the instance in MB.

        Args:
            verbose (bool, optional): prints size in Mb. Defaults to False.

        Returns:
            float: size in MB
        """

        return get_instance_size_MB(self, verbose)

    def reduce_to_1(self):
        """All the values greater than 1 pass to 1. This is used for Scalar_masks when we add two masks."""

        self = reduce_to_1(self)

    def duplicate(self, clear: bool = False):
        """Duplicates the instance.

        Args:
            clear (bool): if True, it clears the field.

        Returns:
            Scalar_field_XZ: duplicated instance
        """

        new_field = copy.deepcopy(self)

        if clear is True:
            new_field.clear_field()

        return new_field

    def refractive_index_from_scalar_mask_XY(self, mask_XY, refractive_index_max: float):
        """Transforms XY mask into XZ mask.
            - Areas with value 0 pass to n_background.
            - When transmittance of mask_XY  is 1, pass to refractive_index_max.

        Args:
            mask_XY (diffractio.Scalar_mask_XY): mask
            refractive_index_max (float): real and imaginary part of maximum refractive index.

        Returns:
            _type_: _description_
        """

        self.x = mask_XY.x
        self.z = mask_XY.y
        self.X, self.Z = np.meshgrid(self.x, self.z)
        self.u = np.zeros_like(self.X, dtype=complex)

        self.n = mask_XY.u * refractive_index_max
        self.n[self.n < 1] = self.n_background

    @check_none("x", "z", "u", "n", raise_exception=bool_raise_exception)
    def rotate_field(
        self, angle: float, center_rotation: tuple[float, float], kind: str = "all", n_background: float = 1.0
    ):
        """Rotates the refractive index and/or the field an angle around a point, with the same criterion as the
        masks (__rotate__): a positive angle is counterclockwise around +y (from +z towards +x).

        Args:
            angle (float): angle to rotate, in radians
            center_rotation (float, float): (x, z) position of the centre of rotation
            kind (str): 'all', 'n', 'field'
            n_background (float): refractive index of the zones that come from outside the window

        Before, x and z were swapped in rotate_image (a remnant of the old (nx, nz) arrays), and every index
        below 1.2 was set to the background. B63
        """
        from scipy.ndimage import map_coordinates

        Xrot, Zrot = self.__rotate__(angle, center_rotation)
        # pixel coordinates (row = z, column = x) of the point of the unrotated image seen at each pixel
        coordinates = [(Zrot - self.z[0]) / (self.z[1] - self.z[0]), (Xrot - self.x[0]) / (self.x[1] - self.x[0])]

        def rotate(image, order, fill):
            real = map_coordinates(np.real(image), coordinates, order=order, mode="constant", cval=np.real(fill))
            imag = map_coordinates(np.imag(image), coordinates, order=order, mode="constant", cval=np.imag(fill))
            return real + 1j * imag

        if kind in ("n", "all"):
            self.n = rotate(self.n, 0, n_background)  # nearest pixel: the values of n are kept
            self.surface_detection(has_draw=False)

        if kind in ("field", "all"):
            self.u = rotate(self.u, 1, 0)

    @check_none("u", raise_exception=bool_raise_exception)
    def clear_field(self):
        """clear field"""
        self.u = np.zeros(np.shape(self.u), dtype=complex)

    @check_none("X", raise_exception=bool_raise_exception)
    def clear_refractive_index(self):
        """clear refractive index n(x,z)=n_background"""

        self.n = self.n_background * np.ones_like(self.X, dtype=complex)

    def normalize(self, kind="amplitude", new_field: bool = False):
        """Normalizes the field so that intensity.max()=1.

        Args:
            kind (str): 'amplitude', or 'intensity'
            new_field (bool): If False the computation goes to self.u. If True a new instance is produced

        Returns
            u (numpy.array): normalized optical field
        """
        return normalize_field(self, kind, new_field)

    @check_none("x", raise_exception=bool_raise_exception)
    def mask_field(self, size_edge: float = 0):
        """
        mask the incident field at the edges, each edge is masked size_edge

        Args:
            size_edge (float): size of edges
        """

        L = self.x[-1] - self.x[0]
        x_center = (self.x[-1] + self.x[0]) / 2
        mask = Scalar_mask_X(x=self.x, wavelength=self.wavelength)
        mask.slit(x0=x_center, size=L - 2 * size_edge)
        self.u0.u = self.u0.u * mask.u

    @check_none("n", raise_exception=bool_raise_exception)
    def smooth_refractive_index(
        self, type_filter: int = 2, pixels_filtering: int = 10, max_diff_filter: float = 0.1, draw_check: bool = False
    ):
        """
        Technique to remove artifacts in BPM propagation.

        The filters are centred on a pixel (they do not move n) and the edges of the window are extended.
        The surfaces of the objects before smoothing are kept in self.borders, and draw(draw_borders=True) and
        draw_refractive_index(draw_borders=True) use them while n does not change: the borders of the smoothed
        index would be bands as wide as the transition.

        Useful for BPM. Not for WPM: the smoothed index has many different values and WPM computes one
        propagation for each of them in each plane z, so it becomes very slow. With WPM, discretize the index
        instead (Scalar_mask_XZ.discretize_refractive_index).

        Args:
            type_filter (int): 1 - box along z, everywhere; 2 - Gaussian along x, only in the planes z where n
                changes along x (selective); 3 - box along z, only in the positions x where n changes along z
                (selective)
            pixels_filtering (int): half width of the box (2 pixels_filtering + 1 pixels) or sigma of the
                Gaussian, in pixels
            max_diff_filter (float): maximum difference of n in profile between two adjancted pixels to use selective filtering
            draw_check (bool): draw the differences.

        Returns:
            (float): percentage_filtered
            (np.array): filtered_lines

        References:
            Robert McLeod "Numerical Methods in Photonics Lecture Notes"  University of Colorado at Boulder, pag 204 (15/54)
        """

        if type_filter not in (1, 2, 3):
            raise ValueError(f"type_filter must be 1, 2 or 3, not {type_filter}")

        if draw_check is True:
            n_initial = deepcopy(self.n)

        # the surfaces are those of the objects before smoothing: the drawings use them while n does not change
        # (B120: the borders of the smoothed index are bands as wide as the transition)
        surfaces = self.surface_detection(1, 0.0005)

        num_filtered = 0

        # filters centred on a pixel, with the edges of the window extended (no circular convolution)
        def smooth(n, axis, kind):
            if kind == "box":
                function = lambda values: uniform_filter1d(
                    values, size=2 * pixels_filtering + 1, axis=axis, mode="nearest"
                )
            else:
                function = lambda values: gaussian_filter1d(values, sigma=pixels_filtering, axis=axis, mode="nearest")
            return function(np.real(n)) + 1j * function(np.imag(n))

        if type_filter == 1:
            # box of 2 pixels_filtering + 1 pixels along z, everywhere
            filtered_lines = np.ones_like(self.z)
            self.n = smooth(self.n, axis=0, kind="box")
            percentage_filtered = 100

        elif type_filter == 2:
            # Gaussian along x (sigma = pixels_filtering pixels), only in the planes z where n changes along x
            filtered_lines = np.zeros_like(self.z)
            for i in range(len(self.z)):
                if np.abs(np.diff(self.n[i, :])).max() > max_diff_filter:
                    filtered_lines[i] = 1
            rows = filtered_lines == 1
            self.n[rows, :] = smooth(self.n[rows, :], axis=1, kind="gauss")
            num_filtered = int(rows.sum())
            percentage_filtered = 100 * num_filtered / len(self.z)

        elif type_filter == 3:
            # box of 2 pixels_filtering + 1 pixels along z, only in the positions x where n changes along z
            filtered_lines = np.zeros_like(self.x)
            for i in range(len(self.x)):
                if np.abs(np.diff(self.n[:, i])).max() > max_diff_filter:
                    filtered_lines[i] = 1
            columns = filtered_lines == 1
            self.n[:, columns] = smooth(self.n[:, columns], axis=0, kind="box")
            num_filtered = int(columns.sum())
            percentage_filtered = 100 * num_filtered / len(self.x)

        self.borders = surfaces
        self._borders_of_n = _fingerprint(self.n)

        if draw_check is True:
            # type 3 detects positions x, types 1 and 2 planes z
            positions, label = (self.x, r"x ($\mu m$)") if type_filter == 3 else (self.z, r"z ($\mu m$)")
            plt.figure()
            plt.plot(positions, filtered_lines)
            plt.xlabel(label)
            plt.ylabel("filtered zone")
            plt.title("detection of edges", fontsize=24)

            index_differences = np.abs(self.n - n_initial).T  # (x, z): z in the horizontal axis

            extension = [self.z[0], self.z[-1], self.x[0], self.x[-1]]

            plt.figure()

            h1 = plt.imshow(
                index_differences, interpolation="bilinear", aspect="auto", origin="lower", extent=extension
            )
            plt.xlabel(r"z ($\mu m$)")
            plt.ylabel(r"x ($\mu m$)")

            plt.axis(extension)
            h1.set_cmap(cm.gray_r)
            plt.title("smooth_refractive_index: n variations", fontsize=24)

        return percentage_filtered, filtered_lines

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the Scalar_field_XZ in a file .npz, .mat or .h5 (chosen by the extension).

        The meshgrids and the drawing configuration are not saved (see utils_save). The object is not changed.

        Args:
            filename (str): name of the file, with extension .npz, .mat or .h5 (.h5 needs h5py).
            add_name (str): text added to the name, before the extension. If 'date', the date and hour.
            description (str): text stored in the file. load_data returns it.
            verbose (bool): if True, prints the name of the file.

        Returns:
            (str): name of the file written.

        Example:
            >>> u.save_data("field.h5", description="focus of the lens")
        """
        return save_object(self, filename, add_name, description, verbose)

    def load_data(self, filename: str, verbose: bool = False) -> dict:
        """Loads in this Scalar_field_XZ a file written by save_data (.npz, .mat or .h5).

        To load a file without creating the object first: Diffractio.load(filename).

        Args:
            filename (str): name of the file.
            verbose (bool): if True, prints the class, the description and the attributes loaded.

        Returns:
            (dict): information of the file: "class", "description", "date" and "diffractio_version".
        """
        return load_into(self, filename, verbose)

    @check_none("x", "z", "u")
    def oversampling(self, factor_rate: int | tuple = 2, new_field: bool = False):
        """Divides every pixel into smaller subpixels with the same value.

        Each pixel of size dx is divided into `factor` subpixels of size dx/factor,
        centred inside the original pixel, so the pixel structure (for example of an
        SLM) is kept exactly. Unlike cut_resample, it does not interpolate.

        Args:
            factor_rate (int | tuple): integer factor for all the axes, or one
                integer per axis in the order of the frame name. Defaults to 2.
            new_field (bool): if True, returns a new field and self is not
                changed. Defaults to False.

        Returns:
            The new field if new_field is True, else None.
        """
        if new_field is True:
            return oversampling(self.duplicate(), factor_rate)
        oversampling(self, factor_rate)

    @check_none("x", "z", "u", raise_exception=bool_raise_exception)
    def cut_resample(
        self,
        x_limits: tuple[float, float] | None = None,
        z_limits: tuple[float, float] | None = None,
        num_points: int | tuple[int, int] | None = None,
        new_field: bool = False,
        interp_kind: tuple[int, int] = (3, 1),
    ):
        """Cuts the field to the region x_limits, z_limits and, with num_points, resamples it.

        The limits are included. Limits outside the field are clipped to its borders. Without num_points, the points
        of the field inside the limits are kept, without interpolation. With num_points, the field is interpolated at
        num_points equidistant points from the first limit to the second: its real and imaginary parts (the jumps of
        the phase from -pi to pi do not matter; with fewer than about 4 points per wavelength, its modulus by
        itself, without false fringes: see utils_math.cut_resample_arrays), and the refractive
        index takes the value of the nearest point (a mask keeps its refractive indexes).

        Args:
            x_limits (float, float): (x0, x1) limits in x. None or '': the whole field.
            z_limits (float, float): (z0, z1) limits in z. None or '': the whole field.
            num_points (int or (int, int)): numbers of points in x and z, or one number for both. None, 0 or '':
                no resampling, only cut.
            new_field (bool): if True returns a new Scalar_field_XZ; if False the field is changed.
            interp_kind (int, int): degree of the spline of the field: 1 (linear), 3 (cubic) or 5 (quintic). The
                second number is not used.

        Returns:
            Scalar_field_XZ if new_field is True, else None.
        """
        if np.ndim(num_points) == 1 and len(num_points) == 2:
            num_points = (num_points[1], num_points[0])  # in the order of the arrays (z, x)
        (z_new, x_new), arrays = cut_resample_arrays(
            [self.z, self.x], {"u": self.u, "n": self.n}, [z_limits, x_limits], num_points, spline_degree(interp_kind)
        )

        if new_field is True:
            field = Scalar_field_XZ(x=x_new, z=z_new, wavelength=self.wavelength, n_background=self.n_background)
            field.u = arrays["u"]
            field.n = arrays["n"]
            return field

        self.x, self.z = x_new, z_new
        self.X, self.Z = np.meshgrid(x_new, z_new)
        self.u = arrays["u"]
        self.n = arrays["n"]
        self.borders = None  # the borders of the old region

    @check_none("x", "z", "u", raise_exception=bool_raise_exception)
    def incident_field(self, u0, z0: float | None = None):
        """Incident field for the experiment. It takes a Scalar_source_X field

        Args:
            u0 (Scalar_source_X): field produced by Scalar_source_X (or a X field)
            z0 (float): position of the incident field. if None, '', [], is at the beginning
        """

        if is_empty(z0):
            self.u0 = u0
        else:
            iz, _, _ = nearest(self.z, z0)
            self.u[iz, :] = self.u[iz, :] + u0.u
            # WPM and BPM start from these sources (B71)
            if getattr(self, "u_sources", None) is None or self.u_sources.shape != self.u.shape:
                self.u_sources = np.zeros_like(self.u)
            self.u_sources[iz, :] = self.u_sources[iz, :] + u0.u

    def _restart_from_sources(self):
        """Internal: before WPM and BPM, u only has the sources placed with incident_field(u0, z0).

        Otherwise a second propagation is added to the field of the first one (B71).
        """
        sources = getattr(self, "u_sources", None)
        if sources is None:
            self.u = np.zeros_like(self.u)
        elif sources.shape != self.u.shape:
            raise ValueError("the sources of incident_field(u0, z0) do not fit u: call incident_field again")
        else:
            self.u = sources.copy()

    @check_none("x", "z", "u")
    def final_field(self):
        """Returns the final field as a Scalar_field_X."""

        u_final = Scalar_field_X(
            x=self.x,
            wavelength=self.wavelength,
            n_background=self.n_background,
            info=f"from final_field at z0= {self.z[-1]} um",
        )
        u_final.u = self.u[-1, :]
        return u_final

    @check_none("u", raise_exception=bool_raise_exception)
    def encircled_energy(self, radii: NDArrayFloat | None = None, r0=None, power=None):
        """Encircled energy at each plane z (see the method of the fields of one plane).

        Args:
            radii (np.array or None): radii. None: 256 radii up to the size of the window.
            r0: center, the same for every plane. None: centroid of each plane; 'max': maximum of each plane.
            power (float, field or None): power of the whole beam (e.g. the incident field). None: the power
                inside the window at each plane.

        Returns:
            radii (np.array), encircled energy (np.array of shape (len(z), len(radii))).
        """
        intensity = self.intensity()
        energies = []
        for j in range(len(self.z)):
            radii_j, energy = _encircled_energy(intensity[j], self.x, None, radii, r0, power, "circle")
            energies.append(energy)
        return radii_j, np.array(energies)

    def radius_encircled_energy(self, fractions: float | NDArrayFloat = 0.5, r0=None, power=None):
        """Radius that encloses a fraction of the power at each plane z (see encircled_energy).

        Returns:
            np.array: radii, of shape (len(z),) or (len(z), len(fractions)).
        """
        intensity = self.intensity()
        return np.array(
            [
                _radius_encircled_energy(intensity[j], self.x, None, fractions, r0, power, "circle")
                for j in range(len(self.z))
            ]
        )

    def get(self, kind: get_scalar_options):
        """Get parameters from Scalar field.

        Args:
            kind (str): 'intensity', 'phase', 'field'

        Returns:
            matrices with required values
        """

        data = get_scalar(self, kind)
        return data

    def _propagate_outside(self, method: str, **kwargs):
        """Internal: absorbing_edges='outside'. The window is extended in x (OUTSIDE_FACTOR), with the
        refractive index of its edges (an object that reaches the edge continues), the incident field continues
        (extend_field: a plane wave that fills the window is not cut by its edges), the sources are zero in the
        added part, the light is propagated with the absorbing mask, which falls in the added part, and the
        field is cut to the window."""
        pad = outside_padding(len(self.x))
        x_big = padded_coordinates(self.x, pad)
        big = Scalar_field_XZ(x=x_big, z=self.z, wavelength=self.wavelength, n_background=self.n_background)
        big.n = np.pad(self.n, ((0, 0), (pad, pad)), mode="edge")
        big.u0 = Scalar_field_X(x=x_big, wavelength=self.wavelength, n_background=self.n_background)
        big.u0.u = extend_field(self.u0.u, pad)
        sources = getattr(self, "u_sources", None)
        if sources is not None:
            big.u_sources = np.pad(sources, ((0, 0), (pad, pad)))
        big.u = np.zeros((len(self.z), len(x_big)), dtype=complex)

        getattr(big, method)(absorbing_edges=True, **kwargs)
        self.u = big.u[:, pad : pad + len(self.x)]

    def _BPM_filters(self, absorbing_edges, pow_edge: float):
        """Internal: for each z, whether the absorbing edges are used (0 or 1), and the edge filter."""
        has_filter = planes_with_edges(absorbing_edges, self.z)

        width_edge = 0.9 * (self.x[-1] - self.x[0]) / 2
        x_center = (self.x[-1] + self.x[0]) / 2
        filter_function = np.exp(-((np.abs(self.x - x_center) / width_edge) ** pow_edge))
        return has_filter, filter_function

    @check_none("x", "z", "n")
    def __BPM__(
        self,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        matrix: bool = False,
        verbose: bool = False,
        device: str | None = None,
        num_planes: int | None = None,
        phase_first: bool = False,
    ):
        """Beam propagation method (BPM): one call of step_by_step for all the planes (see BPM).

        phase_first: the step is the diffraction after exp(i k0 dz n), instead of exp(i k0 dz n) after the
        diffraction. It is the inverse, with phase conjugation, of the forward step (see _reversed).
        """
        dn = np.abs(np.diff(self.n).max())
        dz = uniform_step(self.z, "BPM")

        q1 = (0.25 * self.wavelength / 2 * dn / dz, 0.25 * (self.x[-1] - self.x[0]) ** 2 / self.wavelength / dz)
        self.quality = q1

        k0 = 2 * np.pi / self.wavelength
        # kx in the order of the FFT (no shifts), for even and odd numbers of points
        kx = get_k(self.x, flavour="-")
        has_filter, filter_function = self._BPM_filters(absorbing_edges, pow_edge)

        bk = get_backend(device)
        # paraxial transfer function of the medium of reference (n_background) for one step dz
        transfer = bk.asarray(np.exp(-1j * dz * kx**2 / (2 * k0 * np.real(self.n_background))))

        def step(field, n):
            if phase_first:
                return bk.ifft(bk.fft(field * bk.xp.exp(1j * k0 * dz * n)) * transfer)
            return bk.ifft(bk.fft(field) * transfer) * bk.xp.exp(1j * k0 * dz * n)

        self._restart_from_sources()
        self.u[0, :] = self.u0.u
        step_by_step(self.u, self.n, step, filter_function, has_filter, bk, num_planes, verbose, "BPM")

        if matrix is True:
            return self.u

    @check_none("x", "z", "n")
    def BPM(
        self,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        division: bool = False,
        matrix: bool = False,
        verbose: bool = False,
        device: str | None = None,
        num_planes: int | None = None,
        has_edges=None,
    ):
        """Beam propagation method (BPM).

        Paraxial split-step method, with n_background as reference index for the diffraction step. In a medium
        (a fiber, a graded index), n_background has to be close to its mean refractive index: a warning is given
        if it is not. For elements in air, n_background = 1.
        u[0] is the incident field u0. Fields already in u (incident_field with z0) are added at
        their planes and propagated, as in WPM.

        Args:
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index continues
                at the edges, the absorbing mask is in the added part, and the result is cut back to the
                window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.2).
            pow_edge (float): If absorbing_edges, power of the supergaussian
            division (False, int): If False nothing, else divides the BPM algorithm in executions of `division` steps. Same result as without division.
            matrix (bool): if True returns a matrix else
            verbose (bool): shows data process by screen
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            num_planes (int | None): planes moved together to the device (n and the field); None: as many as fit
                in the memory. The result does not depend on it.

        References:
        Algorithm in "Engineering optics with matlab" pag 119.
        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        if isinstance(absorbing_edges, str) and absorbing_edges == "outside":
            self._propagate_outside(
                "BPM", pow_edge=pow_edge, division=division, verbose=verbose, device=device, num_planes=num_planes
            )
            if matrix is True:
                return self.u
            return

        warn_BPM_reference(self.n, self.n_background)
        t1 = time.time()

        if division is False:
            self.__BPM__(absorbing_edges, pow_edge, False, verbose, device, num_planes)

        else:
            has_filter, _ = self._BPM_filters(absorbing_edges, pow_edge)
            self._restart_from_sources()
            num_z = len(self.z)
            start = 0
            while start < num_z - 1:
                # each part starts at the last plane of the previous one
                stop = min(start + division, num_z - 1)
                if verbose is True:
                    print_progress(stop, num_z - 1)

                sl = slice(start, stop + 1)
                ui = Scalar_field_XZ(x=self.x, z=self.z[sl], wavelength=self.wavelength, n_background=self.n_background)
                ui.n = self.n[sl, :]
                ui.u = self.u[sl, :].copy()
                ui.u_sources = self.u[sl, :].copy()
                if start == 0:
                    ui.u0 = self.u0
                else:
                    ui.u0 = Scalar_field_X(x=self.x, wavelength=self.wavelength, n_background=self.n_background)
                    ui.u0.u = self.u[start, :].copy()

                ui.__BPM__(has_filter[sl], pow_edge, False, False, device, num_planes)
                self.u[sl, :] = ui.u
                start = stop

        if verbose is True:
            t2 = time.time()
            print(f"Time = {t2 - t1:2.2f} s, time/loop = {(t2 - t1) / len(self.z) * 1000:2.4} ms")

        if matrix is True:
            return self.u

    def _reversed(self, u: NDArrayComplex):
        """Internal: field with phase conjugation and z reversed, and refractive index of each step.

        Forward step j - 1 -> j: u[j] = exp(i k0 dz n[j - 1]) D u[j - 1], with D the diffraction. Its inverse,
        conjugated, is conj(u[j - 1]) = D exp(i k0 dz n[j - 1]) conj(u[j]): the reversed field is propagated with
        phase_first=True (__BPM__) and the reversed step k - 1 -> k uses n[N - 1 - k] (N planes).
        """
        c_reversed = Scalar_field_XZ(x=self.x, z=self.z, wavelength=self.wavelength, n_background=self.n_background)
        c_reversed.n = np.roll(np.flipud(self.n), -1, axis=0)
        c_reversed.u = np.conjugate(np.flipud(u))
        c_reversed.u_sources = c_reversed.u.copy()
        c_reversed.u0 = Scalar_field_X(x=self.x, wavelength=self.wavelength, n_background=self.n_background)
        c_reversed.u0.u = c_reversed.u[0, :].copy()
        return c_reversed

    def _from_reversed(self, c_reversed):
        """Internal: undoes _reversed after the propagation."""
        c_reversed.n = self.n.copy()
        c_reversed.u = np.conjugate(np.flipud(c_reversed.u))
        c_reversed.u0 = Scalar_field_X(x=self.x, wavelength=self.wavelength, n_background=self.n_background)
        c_reversed.u0.u = c_reversed.u[0, :].copy()
        return c_reversed

    @check_none("x", "z", "n")
    def BPM_inverse(self, verbose: bool = False):
        """
        Beam propagation method (BPM) in inverse mode: from the field at the last plane, the field
        that produces it is obtained (phase conjugation and propagation from the last plane to the
        first one). For a refractive index without absorption (and BPM without absorbing edges) it gives
        the forward field, up to round-off.

        Args:
            verbose (bool): shows data process by screen

        Returns:
            Scalar_field_XZ: field in the same orientation as the forward propagation.

        References:
            Algorithm in "Engineering optics with matlab" pag 119
        """

        u_last = np.zeros_like(self.u)
        u_last[-1, :] = self.u[-1, :]
        c_inverse = self._reversed(u_last)
        c_inverse.__BPM__(absorbing_edges=False, verbose=verbose, phase_first=True)
        return self._from_reversed(c_inverse)

    def BPM_back_propagation(self, verbose: bool = False):
        """
        Beam propagation method (BPM). The fields in self.u (for example placed with
        incident_field(u0, z0)) are propagated backwards: the field that generates them is obtained.

        Args:
            verbose (bool): shows data process by screen

        Returns:
            Scalar_field_XZ: field in the same orientation as the forward propagation.

        References:
            Algorithm in "Engineering optics with matlab" pag 119
        """

        c_backpropagation = self._reversed(self.u)
        c_backpropagation.__BPM__(absorbing_edges=False, verbose=verbose, phase_first=True)
        return self._from_reversed(c_backpropagation)

    def RS(
        self,
        xout: float | None = None,
        verbose: bool = False,
        num_processors: int = num_threads_default,
        num_planes: int | None = None,
        device: str | None = None,
    ):
        """Rayleigh Sommerfeld propagation algorithm (Shen and Wang 2006).

        Every plane z is the field given by Scalar_field_X.RS at that distance, on the same x grid.
        The FFT of the incident field self.u0 is computed once. The planes are independent: in the CPU
        they are computed with several threads (num_processors), and in the GPU (or with num_processors=1)
        in groups of num_planes (the kernel of all the planes of a group and their FFTs together).

        Args:
            xout (float): not used; the output grid is always self.x. Kept for compatibility.
            verbose (bool): shows the quality of algorithm (>1 good)
            num_processors (int): number of threads used to compute the z positions in parallel, in the CPU
                (default: num_threads_default, at most 8; with all the logical cores RS may be slower). If 1 (and
                always in the GPU), the planes are computed in groups of num_planes.
            num_planes (int | None): number of planes z computed together. None: as many as fit in the
                free memory of the GPU, or in 1 GB in the CPU. If the GPU runs out of memory, the
                computation is repeated with groups of half the size.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            Processing time
        """

        time1 = time.time()

        dx = self.x[1] - self.x[0]

        # x - varsigma for all pairs (Shen 2006, Eq. 35). Output grid = input grid.
        # A plain Riemann sum, as in Scalar_field_X.RS: every plane is the X.RS field.
        xext = concatenate((self.x[0] - self.x[:0:-1], self.x - self.x[0]))

        z_min = np.abs(self.z[self.z != 0]).min(initial=np.inf)  # z = 0 is the incident field
        self.quality = RS_quality(np.abs(xext).max(), z_min, self.wavelength / self.n_background, dx)

        warn_RS_quality(self.quality, verbose)

        bk = get_backend(device)
        U_fft = bk.fft(bk.asarray(self.u0.u), n=self.u0.RS_fft_size())

        def compute(group):
            """RS to the planes self.z[group] (all with the same sign of z)."""
            planes = RS_planes(U_fft, xext, self.z[group], self.wavelength, self.n_background, "z", self.fast, bk)
            self.u[group, :] = bk.to_numpy(planes)

        # the positive z use kernelRS and the negative ones kernelRSinverse: separate groups
        groups_by_sign = (np.flatnonzero(self.z > 0), np.flatnonzero(self.z <= 0))
        if num_processors > 1 and not bk.is_gpu:
            # Threads, not processes: they share memory, so the field is not copied for each z.
            # FFT and kernels release the GIL.
            with ThreadPoolExecutor(max_workers=num_processors) as executor:
                list(executor.map(lambda i: compute([i]), range(len(self.z))))
        else:
            if num_planes is None:
                # each plane needs about 4 arrays of the padded size (kernel, distances and intermediate results)
                num_planes = bk.group_size(4 * U_fft.nbytes, len(self.z), reserved=U_fft.nbytes)
            for indexes in groups_by_sign:
                bk.compute_in_groups(compute, indexes, num_planes)
        U_fft = None  # frees the memory of the FFT
        bk.free_memory()

        time2 = time.time()

        if verbose is True:
            print(f"time in RS= {time2 - time1}. num proc= {num_processors}")

        return self.u

    @check_none("x", "z", "u")
    def PWD(
        self,
        n: float | None = None,
        matrix: bool = False,
        verbose: bool = False,
        band_limited: bool = True,
        device: str | None = None,
    ):
        """Plane wave decomposition (PWD): propagation in a homogeneous medium of refractive index n.

        Each plane is computed in one step from the first one, as Scalar_field_X.PWD: the window is extended with
        zeros, and the plane waves that would come back through the other side are removed. The planes z do not need
        to be equidistant. At long distances, when the quality of RS is larger than 1, RS is better.
        The attribute quality, of the farthest plane, is larger than 1 if the distance is adequate for the window. If
        not, there is a warning.

        Args:
            n (float | None): refractive index. If None, it is n_background.
            matrix (bool): if True returns the field u.
            verbose (bool): if True prints the progress.
            band_limited (bool): if False, the window is periodic, as before version 2.2: the light that leaves through
                one side comes back through the other. It is useful for periodic fields, as a plane wave or a grating
                with an integer number of periods in the window. Then z must be equidistant, and device is not used.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        References:
            1. K. Matsushima and T. Shimobaba, "Band-Limited Angular Spectrum Method for Numerical Simulation of
               Free-Space Propagation in Far and Near Fields," Opt. Express 17, 19662 (2009).
            2. S. Schmidt et al., "Wave-optical modeling beyond the thin-element-approximation," Opt. Express 24,
               30188 (2016), for band_limited=False.
        """
        n = self.n_background if n is None else n
        num_steps = len(self.z)
        self.clear_field()
        self.u[0] = self.u0.u
        if band_limited:
            self.quality = self.u0._PWD_quality(np.abs(self.z - self.z[0]).max(), n)  # the farthest plane
            warn_PWD_quality(self.quality)
            for i in range(1, num_steps):
                self.u[i] = self.u0._PWD(self.z[i] - self.z[0], n, device)
                if verbose:
                    print_progress(i, num_steps - 1)
        else:
            dz = uniform_step(self.z, "PWD")
            k0 = 2 * np.pi / self.wavelength
            k_perp2 = get_k(self.x, flavour="+") ** 2
            for i in range(num_steps - 1):
                self.u[i + 1] = PWD_kernel(self.u[i], n, k0, k_perp2, dz)
                if verbose:
                    print_progress(i + 1, num_steps - 1)

        if matrix is True:
            return self.u

    @check_none("x", "z")
    def WPM(
        self,
        kind: str = "schmidt",
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        matrix: bool = False,
        verbose: bool = False,
        kappa: float = 0.0,
        device: str | None = None,
        num_planes: int | None = None,
        has_edges=None,
    ):
        """
        WPM Method. 'schmidt method is very fast, only needs discrete number of refractive indexes'


        Args:
            kind (str): 'schmidt', 'scalar'
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index continues
                at the edges, the absorbing mask is in the added part, and the result is cut back to the
                window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.2).
            pow_edge (float): If absorbing_edges, power of the supergaussian
            matrix (bool): if True returns a matrix else
            verbose (bool): If True prints information
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest
                refractive index, which removes a spurious mode of WPM in structures of high contrast narrower
                than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
                Only for kind='schmidt'.
            num_planes (int | None): planes moved together to the device (n and the field); None: as many as fit
                in the memory. The result does not depend on it.

        A warning is given if the power sum ``|u|^2`` grows along z, which happens in these structures.

        References:

            1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

            2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.

        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        if isinstance(absorbing_edges, str) and absorbing_edges == "outside":
            self._propagate_outside(
                "WPM", kind=kind, pow_edge=pow_edge, verbose=verbose, kappa=kappa, device=device, num_planes=num_planes
            )
            if matrix is True:
                return self.u
            return

        k0 = 2 * np.pi / self.wavelength
        x = self.x
        z = self.z
        dz = uniform_step(z, "WPM")
        warn_WPM_sampling(self.n, self.wavelength, dz, axis_z=0, method="WPM", verbose=verbose)

        self._restart_from_sources()
        self.u[0, :] = self.u0.u
        has_sources = np.any(self.u[1:] != 0)
        kx = get_k(x, flavour="+")  # centred, for kind='scalar'
        k_perp = kx

        has_filter = planes_with_edges(absorbing_edges, self.z)

        width_edge = 0.95 * (self.x[-1] - self.x[0]) / 2
        x_center = (self.x[-1] + self.x[0]) / 2

        filter_function = np.exp(-((np.abs(self.x - x_center) / width_edge) ** pow_edge))

        if kind == "schmidt":
            warn_WPM_cost(num_refractive_indexes(self.n[:-1], axis=0), len(self.x))

        t1 = time.time()

        if kind == "schmidt":
            bk = get_backend(device)
            k_perp2 = bk.asarray(get_k(x, flavour="-") ** 2)  # order of the FFT

            k_perp = bk.xp.sqrt(k_perp2)
            cache = {}  # propagators of each refractive index, computed once

            def step(field, n):
                damping = WPM_damping(k_perp, n, k0, dz, kappa, bk.xp)
                return WPM_step(field, n, k_perp2, k0, dz, damping, bk, cache=cache)

            step_by_step(self.u, self.n, step, filter_function, has_filter, bk, num_planes, verbose, "WPM")

        elif kind == "scalar":
            if get_backend(device).is_gpu:
                raise ValueError("WPM with kind='scalar' is only computed in the CPU")
            for j in range(1, len(self.z)):
                filter_edge = filter_function if has_filter[j] else 1
                damping = WPM_damping(kx, self.n[j - 1, :], k0, dz, kappa)
                Nj, KP = np.meshgrid(self.n[j - 1, :], k_perp)
                X, UJ = np.meshgrid(x, fftshift(fft(self.u[j - 1, :])) * damping)

                kz = csqrt((Nj * k0) ** 2 - KP**2)
                Pj = np.exp(1j * kz * dz)

                WXj = UJ * np.exp(1j * KP * (X - x[0]))

                uj = np.mean(WXj * Pj, 0)
                self.u[j, :] = self.u[j, :] + uj * filter_edge

        t2 = time.time()
        if verbose is True:
            print(f"Time = {t2 - t1:2.2f} s, time/loop = {(t2 - t1) / len(self.z) * 1000:2.4} ms")
            get_instance_size_MB(self, verbose)

        if not has_sources:  # sources inside add power
            power = np.sum(np.abs(self.u) ** 2, axis=1)
            warn_WPM_power(power, power[0], WPM_POWER_TOLERANCE_SCALAR, "WPM")

        if matrix is True:
            return self.u

    def RS_polychromatic(
        self,
        initial_field,
        wavelengths: NDArrayFloat,
        spectrum: NDArrayFloat or None = None,
        verbose: bool = False,
        num_processors: int = num_threads_default,
    ):
        """Rayleigh Sommerfeld propagation algorithm for polychromatic light.

        Args:
            initial_field (Scalar_field_X): function with only input variable wavelength
            wavelengths (numpy.array): array with wavelengths
            spectrum (numpy.array): array with spectrum. if '' then uniform_spectrum
            verbose (bool): shows the quality of algorithm (>1 good)
            num_processors (int): number of threads used by RS for each wavelength

        Returns:
            Scalar_field_XZ: self.u=sqrt(Intensities) - no phase is stored, only intensity
        """
        if isinstance(spectrum, np.ndarray):
            pass
        elif spectrum in ("", None, [], 0):
            spectrum = np.ones_like(wavelengths)

        I_final = np.zeros_like(self.u, dtype=float)
        u_temp = Scalar_field_XZ(self.x, self.z, self.wavelength, self.n_background)
        for i, wavelength in enumerate(wavelengths):
            if verbose:
                print_progress(i + 1, len(wavelengths))
            u_temp.wavelength = wavelength
            self.u = np.zeros_like(self.X, dtype=complex)
            u_ini = initial_field(wavelength)
            u_temp.clear_field()
            u_temp.incident_field(u_ini)
            u_temp.RS(verbose=verbose, num_processors=num_processors)
            I_final = I_final + spectrum[i] * np.abs(u_temp.u) ** 2

        u_temp.u = np.sqrt(I_final)
        return u_temp

    @check_none("x", "z", "u")
    def BPM_polychromatic(
        self,
        initial_field,
        wavelengths: NDArrayFloat,
        spectrum: NDArrayFloat,
        verbose: bool = False,
        num_processors: int = 4,
    ):
        """BPM propagation algorithm for polychromatic light

        Args:
            initial_field (function): initial_field(wavelength) returns the Scalar_field_XZ (incident field and
                refractive index) for that wavelength
            wavelengths (numpy.array): array with wavelengths
            spectrum (numpy.array): array with spectrum. if '' then uniform_spectrum
            verbose (bool): shows the quality of algorithm (>1 good)
            num_processors (int): number of threads that compute the wavelengths in parallel, in the CPU (1 in the GPU).
                initial_field is called from these threads.

        Returns:
            Scalar_field_XZ: self.u=sqrt(Intensities) - no phase is stored, only intensity
        """

        if isinstance(spectrum, np.ndarray):
            pass
        elif spectrum in ("", None, [], 0):
            spectrum = np.ones_like(wavelengths)

        I_final, u_temp = _polychromatic_intensity(initial_field, wavelengths, spectrum, "BPM", num_processors)
        u_temp.u = np.sqrt(I_final)
        return u_temp

    @check_none("x", "z", "u")
    def WPM_polychromatic(
        self,
        initial_field,
        wavelengths: NDArrayFloat,
        spectrum: NDArrayFloat,
        verbose: bool = False,
        num_processors: int = 4,
    ):
        """WPM propagation algorithm for polychromatic light

        Args:
            initial_field (function): initial_field(wavelength) returns the Scalar_field_XZ (incident field and
                refractive index) for that wavelength
            wavelengths (numpy.array): array with wavelengths
            spectrum (numpy.array): array with spectrum. if '' then uniform_spectrum
            verbose (bool): shows the quality of algorithm (>1 good)
            num_processors (int): number of threads that compute the wavelengths in parallel, in the CPU (1 in the GPU).
                initial_field is called from these threads.

        Returns:
            Scalar_field_XZ: self.u=sqrt(Intensities) - no phase is stored, only intensity
        """

        if isinstance(spectrum, np.ndarray):
            pass
        elif spectrum in ("", None, [], 0):
            spectrum = np.ones_like(wavelengths)

        # the field of the last wavelength keeps the refractive index (for draw_borders), as in BPM_polychromatic
        I_final, u_final = _polychromatic_intensity(initial_field, wavelengths, spectrum, "WPM", num_processors)
        u_final.u = np.sqrt(I_final)
        self.u = u_final.u
        return u_final

    @check_none("x", "z", "u")
    def fast_propagation(self, mask_xz, num_pixels_slice: int = 1024, verbose: bool = False):
        """combines RS and BPM"" to generate the final field

        Args:
            mask_xz (Scalar_mask_XZ): function that returns Scalar_mask_XZ
            num_pixels_slice (int): num of slices for each BPM propagation
            verbose (bool): If True prints info.

        Returns:
            u_current, fields_BPM, transitions
        """

        # check which parts are constant
        z_transitions, algorithm, refr_index_RS = self._detect_transitions_()

        if verbose:
            print(f"z_transitions={z_transitions}")
            print(f"algorithm={algorithm}")
            print(f"refr_index_RS={refr_index_RS}")
        transitions = (z_transitions, algorithm, refr_index_RS)

        fields_BPM = []
        u_current = Scalar_source_X(x=self.x, wavelength=self.wavelength)
        u_current.u = self.u0.u

        for i_zone in range(len(z_transitions) - 1):
            if algorithm[i_zone] == "RS":  # jump
                distance = z_transitions[i_zone + 1] - z_transitions[i_zone]
                if verbose:
                    print(f"i={i_zone}, distance = {distance:2.2f} um")
                u_current.RS(
                    z=distance, n=refr_index_RS[i_zone], kind="z", fast=self.fast, new_field=False, verbose=False
                )
                # u_current.draw()
            else:  # genero experimento para BPM
                x0 = self.x
                z0 = np.linspace(z_transitions[i_zone], z_transitions[i_zone + 1], num_pixels_slice)
                u1 = mask_xz(x0, z0, u_current, self.wavelength, self.n_background)
                # u1.draw_refractive_index(scale='equal')
                u1.BPM()
                u1.draw(draw_borders=False)
                fields_BPM.append(u1)
                u_current = u1.final_field()
        return u_current, fields_BPM, transitions

    @check_none("u")
    def intensity(self):
        """Returns the intensity of the field

        Returns:
            (np.array): intensity of the field.
        """

        return np.abs(self.u) ** 2

    @check_none("x", "u")
    def average_intensity(self, has_draw: bool = False):
        """Returns average intensity as: (np.abs(self.u)**2).mean()

        Args:
            has_draw(bool): If True draws data.

        Returns:
            intensity_mean (np.array): z array with average intensity at each plane z.

        """
        intensity_mean = (np.abs(self.u) ** 2).mean(axis=0)
        if has_draw is True:
            plt.figure()
            plt.plot(self.x, intensity_mean)

        return intensity_mean

    @check_none("x", "z", "u")
    def check_intensity(self, has_draw: bool = True, normalized: bool = True):
        """
        Checks that intensity distribution is not lost by edges. It can be executed after a RS or BPM propagation.

        Args:
            has_draw (bool): Draws the intensity
            normalized (bool): Draws it normalized

        Returns:
            (np.array): array with intensity I(z)
        """

        intensity_prof = np.sum((np.abs(self.u) ** 2), axis=1)
        I_max = intensity_prof[0]
        if normalized is True:
            intensity_prof = intensity_prof / I_max
        if has_draw is True:
            plt.figure()
            plt.plot(self.z / mm, intensity_prof, "k")
            plt.grid()
            plt.xlabel(r"$z\,(mm)$")
            plt.ylabel(r"$I(z)$")
            plt.ylim(bottom=0)
            plt.xlim(self.z[0] / mm, self.z[-1] / mm)

        return intensity_prof

    @check_none("x", "z", "n")
    def detect_index_variations(self, n_edge: float, incr_n: float = 0.1):
        """In a XZ masks, detects refractive index variations.

        Parameters:
            n_edge (float):
            incr_n (float): refractive index variation to detect

        Returns:
            x_lens_l (np.array): x for left edge.
            h_lens_l (np.array): h for left edge.
            x_lens_r (np.array): x for right edge.
            h_lens_r (np.array): h for right edge.
        """
        z_new = self.z
        x_new = self.x

        iborders = np.real(self.n) > n_edge
        iborders = iborders + 0.0000001

        # surface detection
        diff1a = np.diff(iborders, axis=1)

        # each size
        ix_l, iz_l = (diff1a > incr_n).nonzero()
        ix_r, iz_r = (diff1a < -incr_n).nonzero()

        x_lens_l = x_new[ix_l]
        h_lens_l = z_new[iz_l]

        x_lens_r = x_new[ix_r]
        h_lens_r = z_new[iz_r]
        return x_lens_l, h_lens_l, x_lens_r, h_lens_r

    @check_none("x", "z", "n")
    def _detect_transitions_(self, min_variation: float = 1e-10):
        """Detects transitions areas and algorithms between RS and BPM.

        Args:
            min_variation (float): min index variation to detect

        Returns:
            (list floats) : z_transitions, positions z of transitions
            (list str) : algorithms, "RS" or "BPM"
            (list floats) : refr_index_RS, refractive indexes for RS
        """
        # margin to be sure that BPM starts before the object, not late
        dz_bpm = 25 * um

        variation = np.std(np.abs(self.n), axis=0)

        z_transitions = [self.z[0]]
        num_transition = 0

        # is the first plane RS (homogeneous) or BPM?
        if variation[0] < 1e-12:
            # print(("init {} - {}".format(variation[0], self.z[0])))
            algorithm = ["RS"]
            refr_index_RS = [self.n[0, 0]]
        else:
            # print(("init {} - {}".format(variation[0], self.z[0])))
            algorithm = ["BPM"]
            refr_index_RS = [-1]

        # print((self.z[1:]))
        for i, zi in enumerate(self.z[1:]):
            if i == len(self.z) - 2:  # for the last one if RS. store last one
                # print("a, the last one")
                # print((algorithm[-1]))
                # a new line has to be computed anyway
                num_transition = num_transition + 1
                z_transitions.append(zi)
                algorithm.append("RS")
                refr_index_RS.append(self.n[0, i])

            elif algorithm[num_transition] == "RS" and variation[i] > min_variation:
                # create new transition
                # print(("c {} - {} -> BPM".format(variation[i], self.z[i])))
                num_transition = num_transition + 1
                z_transitions.append(self.z[i] - dz_bpm)
                algorithm.append("BPM")
                refr_index_RS.append(-1)

            elif algorithm[num_transition] == "BPM" and variation[i] < min_variation:
                # create new transition
                # print(("d {} - {} -> RS".format(variation[i], self.z[i])))
                num_transition = num_transition + 1
                z_transitions.append(self.z[i] + dz_bpm)
                algorithm.append("RS")
                refr_index_RS.append(self.n[0, i])

        return z_transitions, algorithm, refr_index_RS

    @check_none("x", "z", "n")
    def surface_detection(self, mode: int = 1, min_incr: float = 0.01, has_draw: bool = False):
        """Detects the points where the refractive index changes (surfaces of the optical elements).

        It uses utils_optics.detect_surfaces. The points are stored in self.borders.

        Args:
            mode (int): 1 - numpy.diff: a point at each step of ``|n|``, along each axis, at the midpoint
                between the two pixels. 0 - numpy.gradient: pixels where ``|gradient of |n||`` > min_incr.
            min_incr (float): minimum change of ``|n|`` between neighbour pixels.
            has_draw (bool): If True, it draws the points.

        Returns:
            (np.array): (x, z) of the points.
        """
        z_points, x_points = detect_surfaces(self.n, (self.z, self.x), mode, min_incr)  # n has axes (z, x)
        self.borders = np.array((x_points, z_points))

        if has_draw:
            plt.figure()
            plt.plot(z_points, x_points, "k.", ms=1)
            plt.xlabel(r"z ($\mu$m)")
            plt.ylabel(r"x ($\mu$m)")

        return self.borders

    def _borders_for_drawing(self, min_incr: float):
        """Borders drawn with draw_borders: those kept by smooth_refractive_index (the surfaces before
        smoothing) while n has not changed since, otherwise detected now (B120)."""
        if getattr(self, "_borders_of_n", None) is not None and self._borders_of_n == _fingerprint(self.n):
            return self.borders
        self._borders_of_n = None
        return self.surface_detection(1, min_incr, has_draw=False)

    @check_none("x", "z", "u")
    def draw(
        self,
        kind: Draw_XZ_Options = "intensity",
        logarithm: float = 0.0,
        normalize: bool = False,
        draw_borders: bool = False,
        filename: str = "",
        scale: str = "",
        min_incr: float = 0.0005,
        reduce_matrix: str = "standard",
        colorbar: bool | str | None = False,
        colormap_kind: str = "",
        z_scale: str = "um",
        edge_matrix: NDArrayFloat | None = None,
        interpolation: str = "bilinear",
        percentage_intensity: float | None = None,
        colorbar_kind: str | None = None,
        **kwargs,
    ):
        """Draws  XZ field.

        Args:
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase', 'real', 'refractive_index'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            draw_borders (bool): If True draw edges of objects
            filename (str): if not '' stores drawing in file,
            scale (str): '', 'scaled', 'equal', scales the XY drawing
            min_incr: incrimum increment in refractive index for detecting edges
            reduce_matrix (int, int), 'standard' or False: when matrix is enormous, we can reduce it only for drawing purposes. If True, reduction factor
            colorbar (bool, str or None): False or None: without colorbar; True or 'vertical': vertical colorbar;
                'horizontal'. Defaults to False.
            colorbar_kind: deprecated name of colorbar (removed in 2.2).
            z_scale (str): 'mm', 'um'
            edge_matrix (numpy.array): positions of borders
            interpolation(str): methods = [None, 'none', 'nearest', 'bilinear', 'bicubic', 'spline16', 'spline36', 'hanning', 'hamming', 'hermite', 'kaiser', 'quadric', 'catrom', 'gaussian', 'bessel', 'mitchell', 'sinc', 'lanczos']
            percentage_intensity (None or number): If None it takes from CONF_DRAWING['percentage_intensity'], else uses this value
        """

        # the same option in all the drawings (B153): before, colorbar_kind=True gave ValueError
        orientation = colorbar_option(colorbar, "vertical", "Scalar_field_XZ.draw", colorbar_kind=colorbar_kind)

        if kind == "refractive_index":
            # the refractive index has its own method (colormap, borders, real or imaginary part)
            if colormap_kind in ("", [], None, True):
                colormap_kind = self.CONF_DRAWING["color_n"]
            return self.draw_refractive_index(
                draw_borders=draw_borders,
                filename=filename,
                scale=scale,
                min_incr=min_incr,
                reduce_matrix=reduce_matrix,
                colorbar=orientation or False,
                colormap_kind=colormap_kind,
                edge_matrix=edge_matrix,
            )

        if reduce_matrix is False:
            amplitude, intensity, phase = field_parameters(self.u, True)

        elif reduce_matrix == "standard":
            num_x = len(self.x)
            num_z = len(self.z)
            reduction_x = int(num_x / 2000)
            reduction_z = int(num_z / 2000)

            if reduction_x == 0:
                reduction_x = 1
            if reduction_z == 0:
                reduction_z = 1
            u_new = self.u[::reduction_x, ::reduction_z]
            amplitude, intensity, phase = field_parameters(u_new, True)
        else:
            u_new = self.u[:: reduce_matrix[0], :: reduce_matrix[1]]
            amplitude, intensity, phase = field_parameters(u_new, True)

        if z_scale == "um":
            extension = [self.z[0], self.z[-1], self.x[0], self.x[-1]]
        elif z_scale == "mm":
            extension = [self.z[0] / mm, self.z[-1] / mm, self.x[0], self.x[-1]]

        if percentage_intensity is None:
            percentage_intensity = CONF_DRAWING["percentage_intensity"]

        plt.figure()

        if kind == "intensity":
            I_drawing = intensity
            I_drawing = normalize_draw(I_drawing, logarithm, normalize)
        elif kind == "amplitude":
            I_drawing = amplitude
            I_drawing = normalize_draw(I_drawing, logarithm, normalize)
        elif kind == "phase":
            phase = phase / degrees
            phase[intensity < percentage_intensity * (intensity.max())] = np.nan  # no light: gray

            I_drawing = phase
        elif kind == "real":
            I_drawing = np.real(self.u)
        else:
            raise ValueError(f"draw: kind must be 'amplitude', 'intensity', 'phase' or 'real', not {kind!r}")

        h1 = plt.imshow(
            I_drawing.transpose(),
            interpolation=interpolation,
            aspect="auto",
            origin="lower",
            extent=extension,
            **kwargs,
        )

        if z_scale == "um":
            plt.xlabel(r"z ($\mu m$)")
        elif z_scale == "mm":
            plt.xlabel(r"z (mm)")

        plt.ylabel(r"x ($\mu m$)")

        if colormap_kind in ("", [], None, True):
            if kind == "intensity":
                colormap_kind = self.CONF_DRAWING["color_intensity"]
            if kind == "amplitude":
                colormap_kind = self.CONF_DRAWING["color_amplitude"]
            if kind == "phase":
                colormap_kind = self.CONF_DRAWING["color_phase"]
            if kind == "real":
                colormap_kind = self.CONF_DRAWING["color_real"]

        if kind == "intensity":
            climits = I_drawing.min(), I_drawing.max()
        if kind == "amplitude":
            climits = -I_drawing.max(), I_drawing.max()
        if kind == "phase":
            climits = -180, 180
        if kind == "real":
            climits = -I_drawing.max(), I_drawing.max()

        plt.axis(extension)

        if orientation is not None:
            plt.colorbar(orientation=orientation, shrink=0.66)

        if kind == "phase":
            colormap_kind = phase_colormap(colormap_kind)  # pixels without light in gray
        h1.set_cmap(colormap_kind)  # OrRd # Reds_r gist_heat
        plt.clim(climits)

        if scale != "":
            plt.axis(scale)

        if draw_borders is True:
            if edge_matrix is None:
                border0, border1 = self._borders_for_drawing(min_incr)
            else:
                border0, border1 = edge_matrix

            plt.plot(border1, border0, "w.", ms=0.5)

        if filename != "":
            plt.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.1)

        return h1

    @check_none("x", "z", "n")
    def draw_refractive_index(
        self,
        kind: Draw_refractive_index_Options = "all",
        draw_borders: bool = False,
        title: str = "",
        filename: str = "",
        scale: str = "",
        min_incr: float = 0.01,
        reduce_matrix: str = "standard",
        colorbar: bool | str | None = False,
        colormap_kind: str | None = None,
        edge_matrix: NDArrayFloat | None = None,
        colorbar_kind: str | None = None,
    ):
        """Draws refractive index.

        Args:
            kind (str): 'all', 'real', 'imag'
            draw_borders (bool): If True draw edges of objects
            filename (str): if not '' stores drawing in file,
            title (str): title of drawing
            scale (str): '', 'scaled', 'equal', scales the XY drawing
            min_incr: minimum increment in refractive index for detecting edges
            reduce_matrix (int, int), 'standard' or False: when matrix is enormous, we can reduce it only for drawing purposes. If True, reduction factor
            colorbar (bool, str or None): False or None: without colorbar; True or 'vertical': vertical colorbar;
                'horizontal'. Defaults to False.
            colormap_kind: colormap. Defaults to None (CONF_DRAWING['color_n']).
            edge_matrix (numpy.array): positions of borders
            colorbar_kind: deprecated name of colorbar (removed in 2.2).
        """
        if colormap_kind in ("", None):
            colormap_kind = self.CONF_DRAWING["color_n"]

        orientation = colorbar_option(
            colorbar, "vertical", "Scalar_field_XZ.draw_refractive_index", colorbar_kind=colorbar_kind
        )

        plt.figure()
        extension = [self.z[0], self.z[-1], self.x[0], self.x[-1]]

        if kind == "all":
            n_draw = np.abs(self.n)
        elif kind == "real":
            n_draw = np.real(self.n).copy()  # np.real gives a view: without copy, self.n is modified. B230
            n_draw[np.abs(np.imag(self.n)) > 0] = np.real(self.n_background)
        elif kind == "imag":
            n_draw = np.imag(self.n)

        if reduce_matrix is False:
            h1 = plt.imshow(
                n_draw.transpose(), interpolation="bilinear", aspect="auto", origin="lower", extent=extension
            )
        elif reduce_matrix == "standard":
            num_x = len(self.x)
            num_z = len(self.z)
            reduction_x = int(num_x / 2000)
            reduction_z = int(num_z / 2000)

            if reduction_x == 0:
                reduction_x = 1
            if reduction_z == 0:
                reduction_z = 1
            n_new = n_draw[::reduction_z, ::reduction_x]
            h1 = plt.imshow(
                n_new.transpose(),
                # if self.borders is None or edge_matrix is None:
                #     self.surface_detection(1, min_incr, reduce_matrix)
                #     border0 = self.borders[0]
                #     border1 = self.borders[1]
                # if edge_matrix is not None:
                #     border0, border1 = edge_matrix          interpolation='bilinear',
                aspect="auto",
                origin="lower",
                extent=extension,
            )
        else:
            n_new = n_draw[:: reduce_matrix[0], :: reduce_matrix[1]]
            h1 = plt.imshow(
                n_new.transpose(),
                interpolation="bilinear",
                # if self.borders is None or edge_matrix is None:
                #     self.surface_detection(1, min_incr, reduce_matrix)
                #     border0 = self.borders[0]
                #     border1 = self.borders[1]
                # if edge_matrix is not None:
                #     border0, border1 = edge_matrix          aspect='auto',
                origin="lower",
                extent=extension,
            )

        plt.xlabel(r"z ($\mu m$)")
        plt.ylabel(r"x ($\mu m$)")
        plt.title(title)
        if n_draw.min() < 1:
            if n_draw.max() > 100:
                plt.clim(0, 100)
            else:
                plt.clim(0, n_draw.max())
        elif n_draw.min() > 1:
            if n_draw.max() > 100:
                plt.clim(n_draw.min(), 100)
            else:
                plt.clim(n_draw.min(), n_draw.max())

        plt.axis(extension)
        h1.set_cmap(colormap_kind)  # flag OrRd # Reds_r gist_heat # gist_heat

        if orientation is not None:
            plt.colorbar(orientation=orientation, shrink=0.66)

        if scale != "":
            plt.axis(scale)

        if draw_borders is True:
            if edge_matrix is None:
                border0, border1 = self._borders_for_drawing(min_incr)
            else:
                border0, border1 = edge_matrix
            plt.plot(border1, border0, "c.", ms=0.25)

        if filename != "":
            plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)

        return h1

    @check_none("x")
    def draw_incident_field(
        self, kind: Draw_X_Options = "intensity", logarithm: float = 0.0, normalize: bool = False, filename: str = ""
    ):
        """Draws incident field self.u0

        Args:
            kind (str): type of drawing: 'amplitude', 'intensity', 'field', 'phase'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            filename (str): if not '' stores drawing in file,
        """

        u_inc = Scalar_field_X(x=self.x, wavelength=self.wavelength, n_background=1, info="incident_field")
        u_inc.u = self.u0.u
        u_inc.draw(kind, logarithm, normalize, filename=filename)

    @check_none("x", "z", "u")
    def profile_longitudinal(
        self,
        kind: str = "intensity",
        x0: float = 0 * um,
        logarithm: float = 0.0,
        normalize: bool = False,
        z_scale: str = "um",
        has_draw: bool = True,
        filename: str = "",
    ):
        """Determine and draws longitudinal profile

        Args:
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase', 'refractive_index'
            x0 (float): profile that passes through x=x0
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'intensity', 'area'
            has_draw (bool): If True, draws, False only returns profile
            filename (str): if not '' stores drawing in file

        Returns:
            numpy.array: profile
        """

        imenor, _, _ = nearest(vector=self.x, number=x0)

        if z_scale == "um":
            factor = 1
            xlabel = "z (um)"

        elif z_scale == "mm":
            factor = 1000
            xlabel = "z (mm)"

        if kind == "refractive_index":
            n_profile = np.abs(self.n[:, imenor])
            I_drawing = n_profile
        else:
            u = np.squeeze(self.u[:, imenor])
            I_drawing = prepare_drawing(u, kind, logarithm, normalize)
            amplitude, intensity, phase = field_parameters(u)

        if has_draw is True:
            plt.figure(facecolor="w", edgecolor="k")
            plt.plot(self.z / factor, I_drawing, "k", linewidth=2)  # 'k-o'
            plt.axis([self.z[0] / factor, self.z[-1] / factor, I_drawing.min(), I_drawing.max()])

            plt.xlabel(xlabel)
            plt.ylabel(rf"I(z, x = {x0:2.2f} $\mu$m)")

            if filename != "":
                plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)

        if kind == "intensity":
            output = intensity
        elif kind == "amplitude":
            output = amplitude
        elif kind == "phase":
            output = phase
        elif kind == "refractive_index":
            output = n_profile
        else:
            output = None
        return output

    @check_none("x", "z", "u")
    def profile_transversal(
        self,
        kind: str = "intensity",
        z0: float = 0 * um,
        logarithm: float = 0.0,
        normalize: bool = False,
        new_field: bool = False,
        has_draw: bool = True,
        filename: str = "",
    ):
        """Determine and draws transversal profile.

        Args:
            kind (str): type of drawing:  'amplitude', 'intensity', 'phase', 'refractive_index'
            z0 (float): profile that passes through z=z0
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'intensity', 'area'
            draw (bool): If True, draws, False only returns profile
            filename (str): if not '' stores drawing in file,

        Returns:
            numpy.array: profile
        """

        imenor, _, _ = nearest(vector=self.z, number=z0)

        if kind == "refractive_index":
            n_profile = np.abs(self.n[imenor, :])
            I_drawing = n_profile
        else:
            u = np.squeeze(self.u[imenor, :])
            I_drawing = prepare_drawing(u, kind, logarithm, normalize)
            amplitude, intensity, phase = field_parameters(u)

        if has_draw is True:
            plt.figure(facecolor="w", edgecolor="k")
            plt.plot(self.x, I_drawing, "k", linewidth=2)  # 'k-o'
            plt.axis([self.x[0], self.x[-1], I_drawing.min(), I_drawing.max()])
            text = "I(z=%d um, x)" % (z0)
            plt.xlabel(r"x ($\mu$m)")
            plt.ylabel(text)

            if filename != "":
                plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)

        if new_field is True:
            u_x = Scalar_field_X(
                x=self.x, wavelength=self.wavelength, n_background=self.n_background, info=f"transversal_profile_z={z0}"
            )
            u_x.u = u
            return u_x
        else:
            if kind == "intensity":
                output = intensity
            elif kind == "amplitude":
                output = amplitude
            elif kind == "phase":
                output = phase
            elif kind == "refractive_index":
                output = n_profile
            else:
                output = None
        return output

    @check_none("x", "z", "u")
    def search_focus(self, verbose=True):
        """Search for location of maximum.

        Args:
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase', 'refractive_index'
            x0 (float): profile that passes through x=x0
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'intensity', 'area'
            draw (bool): If True, draws, False only returns profile
            filename (str): if not '' stores drawing in file,

        Returns:
            (x,z): positions of focus
        """
        intensity = np.abs(self.u) ** 2

        iz, ix = np.unravel_index(intensity.argmax(), intensity.shape)
        if verbose is True:
            print(f"x = {self.x[ix]:2.3f} um, z = {self.z[iz]:2.3f} um")
        return self.x[ix], self.z[iz]

    @check_none("x", "z", "u")
    def beam_widths(
        self,
        kind="FWHM1D",
        has_draw: tuple[bool] = [True, False],
        z_scale: str = "um",
        percentage: float = 0.5,
        remove_background: str | None = None,
        verbose: bool = False,
    ):
        """Computes the beam width for all the distances z.
        Args:
            kind (str): kind of algorithm: 'sigma4', 'FWHM1D'
            has_draw (bool, bool): First for complete analysis, second for all FWHM2D computations
            percentage (float): (0-1) percentage for the beam detection
            remove_background=None,
            verbose (bool): prints info

        Returns:
            (numpy.array) widths:  for each distance z
            (numpy.array) positions_center: positions of centers for each z
        """

        if z_scale == "um":
            factor = 1
            xlabel = "z (um)"

        elif z_scale == "mm":
            factor = 1000
            xlabel = "z (mm)"

        widths = np.zeros_like(self.z)
        positions_center = np.zeros_like(self.z)

        for i, zi in enumerate(self.z):
            field = np.abs(self.u[i, :])
            if kind == "sigma4":
                widths[i], positions_center[i] = beam_width_1D(field, self.x)
            elif kind == "FWHM1D":
                intensity = np.abs(field) ** 2
                widths[i] = FWHM1D(
                    self.x, intensity, percentage=percentage, remove_background=remove_background, has_draw=has_draw[1]
                )

        if has_draw[0] is True:
            plt.figure()
            plt.plot(self.z / factor, widths, "r", label="axis")
            plt.xlabel(xlabel)
            plt.ylabel(r"widths ($\mu$m)")
            plt.legend()

        if verbose:
            print(f"width = {widths} um")

        return widths, positions_center

    @check_none("x", "z", "u")
    def video(
        self,
        kind: str = "intensity",
        z_min: float | None = None,
        z_max: float | None = None,
        logarithm: float = 0.0,
        normalize: bool = False,
        time_video: float = 10 * seconds,
        frames_reduction: int = 5,
        filename: str = "video.avi",
        dpi: int = 100,
    ):
        """Generates a video in the z dimension. Each frame is as the drawing of Scalar_field_X.draw in its plane z.

        Args:
            kind (str): 'intensity', 'amplitude', 'phase' or 'real'
            z_min (float):
            z_max (float):
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool or str): False: all the planes have the same scale. True or 'maximum': each plane is divided
                by its maximum, as in its drawing. 'mean': by its mean. It is not used in 'phase'.
            time_video (float):
            frames_reduction (int):
            filename (str): .webm (plays also in VS Code), .mp4, .avi or .gif (see utils_drawing.video_writer)
            dpi (int):
        """

        # as Scalar_field_X.draw: the phase is 0 where there is no light
        profile, limits = planes_of_video(
            self.u, kind, logarithm, normalize, has_sign=False, no_light=0, percentage_intensity=0.001
        )
        if z_min is None:
            z_min = self.z[0]
        if z_max is None:
            z_max = self.z[-1]

        imin, _, _ = nearest(self.z, z_min)
        imax, _, _ = nearest(self.z, z_max)

        fig = plt.figure()
        ax = fig.add_subplot(111, autoscale_on=False)
        ax.grid()
        (hdl_line,) = ax.plot([], [], "k", lw=2)
        ax.set_title("", transform=ax.transAxes)
        plt.xlim(self.x[0], self.x[-1])
        margin = 0 if kind == "phase" else 0.05 * limits[1]
        plt.ylim(limits[0] - (margin if limits[0] < 0 else 0), limits[1] + margin)

        def init():
            hdl_line.set_data([], [])
            ax.set_title("")
            return hdl_line

        def animate(i):

            hdl_line.set_data(self.x, profile(i))
            ax.set_title(rf"$z = {self.z[i]:2.0f} \mu m$")
            return i

        ani = animation.FuncAnimation(
            fig, animate, list(range(imin, imax + 1, frames_reduction)), interval=25, blit=False, init_func=init
        )

        fps = max(1, int(len(self.z) / (time_video * frames_reduction)))

        ani.save(filename, writer=video_writer(filename, fps), dpi=dpi)
        plt.close()

    @check_none("x", "z", "u")
    def video_wave(
        self,
        filename: str = "wave.gif",
        periods: int = 1,
        frames_period: int = 24,
        fps: float = 12,
        gain: float = 1.0,
        dpi: int = 100,
        **kwargs,
    ):
        """Video of the wave in motion: the real part of u exp(-i w t), with the image of draw(kind='real').

        The last frame continues in the first one, so the video can be repeated without a jump.

        Args:
            filename (str): .gif, .webm (plays also in VS Code), .mp4 or .avi (see utils_drawing.video_writer)
            periods (int): number of periods of the wave. One is enough for a .gif, which is repeated.
            frames_period (int): frames of each period.
            fps (float): frames per second.
            gain (float): the limits of the colors are the maximum of the amplitude divided by gain. Larger than 1, to
                see the weak light around a focus.
            dpi (int): resolution.
            **kwargs: options of draw, for example draw_borders=True, scale='scaled', z_scale='mm', colormap_kind.

        Example:
            field.WPM()
            field.video_wave("lens.gif", draw_borders=True, gain=3)
        """
        step = np.abs(np.diff(self.z)).max() if len(self.z) > 1 else 0
        n_max = 1 if self.n is None else np.real(self.n).max()
        if step > self.wavelength / n_max / 2:
            warnings.warn(
                f"video_wave: the wave is not seen well, since the step in z is {step:.3g} um, and it should be lower"
                f" than half a wavelength in the medium, {self.wavelength / n_max / 2:.3g} um.",
                stacklevel=2,
            )

        image = self.draw(kind="real", **kwargs)
        maximum = np.abs(self.u).max() or 1
        image.set_clim(-maximum / gain, maximum / gain)
        u = self.u.transpose()

        def animate(i):
            image.set_data(np.real(u * np.exp(-2j * np.pi * i / frames_period)))
            return (image,)

        ani = animation.FuncAnimation(image.figure, animate, periods * frames_period, blit=False)
        ani.save(filename, writer=video_writer(filename, fps), dpi=dpi)
        plt.close(image.figure)

    @check_none("x", "z", "u")
    def draw_profiles_interactive(
        self, kind: Draw_interactive_Options = "intensity", logarithm: float = 0.0, normalize: bool = False
    ):
        """Draws profiles interactivey. Only transversal

        Args:
            kind (str): 'intensity', 'amplitude', 'phase'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
        """

        global l2a, zZ, I_drawing, z, h1, x, log1, norm1
        plt.figure()
        (h1,) = plt.plot([self.z[0], self.z[0]], [self.x[0], self.x[-1]], lw=2, color="w")

        I_drawing = prepare_drawing(self.u, kind, logarithm, normalize)

        log1 = logarithm
        norm1 = normalize

        z_actual = self.z[0]
        x = self.x
        ix, iz = np.unravel_index(I_drawing.argmax(), I_drawing.shape)

        extension = [self.x[0], self.x[-1], I_drawing.min(), I_drawing.max()]

        imenor, value, distance = nearest(vector=self.z, number=z_actual)
        I_drawing_actual = np.squeeze(I_drawing[imenor, :])

        z = self.z

        plt.subplots_adjust(left=0.15, bottom=0.25)
        plt.axis(extension)
        (l2a,) = plt.plot(self.x, I_drawing_actual, lw=2, color="k")
        axcolor = "lightgoldenrodyellow"
        axS = plt.axes([0.15, 0.15, 0.75, 0.03], facecolor=axcolor)
        zZ = plt.Slider(axS, "z (um)", self.z[0], self.z[-1], valinit=self.z.min())
        zZ.on_changed(__update__)


def step_by_step(u, n, step, filter_edge, has_filter, bk, num_planes=None, verbose=False, name=""):
    """Internal: propagation plane by plane (BPM, WPM) along the first axis of u and n (the planes z).

    u[0] is the incident field and u[j] the sources at the plane j (zero if there are none). The step j - 1 -> j is

        field = step(u[j - 1], n[j - 1])   (* filter_edge if has_filter[j])
        u[j] = u[j] + field

    where step works with arrays in the device of bk (1D planes for XZ, 2D planes for XYZ). u is changed in place
    (it may be a view, as np.moveaxis(u, -1, 0) in XYZ). Each step needs the previous one, so the planes cannot be
    computed at the same time: blocks of num_planes planes of u and n are moved together to the device (None: as
    many as fit in the memory) and the field of the last plane stays in the device.
    """
    filter_edge = bk.asarray(filter_edge)
    num_z = u.shape[0]
    if num_planes is None:
        num_planes = bk.group_size(3 * u[0].nbytes, num_z)

    field = bk.asarray(u[0])
    for start in range(1, num_z, num_planes):
        stop = min(start + num_planes, num_z)
        if verbose is True:
            print_progress(stop - 1, num_z - 1, f"{name}: ")
        # contiguous blocks: the planes of XYZ are views with strides (np.moveaxis), slower in every operation
        n_block = bk.asarray(np.ascontiguousarray(n[start - 1 : stop - 1]))
        u_block = bk.asarray(np.ascontiguousarray(u[start:stop], dtype=complex))  # the sources
        for i in range(stop - start):
            field = step(field, n_block[i])
            if has_filter[start + i]:
                field = field * filter_edge
            field = u_block[i] + field
            u_block[i] = field
        u[start:stop] = bk.to_numpy(u_block)
    bk.free_memory()


def __update__(val: float):
    """for making videos."""
    zz = zZ.val
    i_z_min, value, distance = nearest(vector=z, number=zz)
    I_drawing_profile = np.squeeze(I_drawing[i_z_min, :])

    I_drawing_profile = normalize_draw(I_drawing_profile, log1, norm1)
    l2a.set_ydata(I_drawing_profile)
    plt.draw()


def _polychromatic_intensity(initial_field, wavelengths, spectrum, method: str, num_processors: int):
    """Sum of spectrum[i] * ``|u|**2`` of the fields initial_field(wavelengths[i]) propagated with method ('BPM' or
    'WPM').

    The wavelengths are computed in num_processors threads (1 in the GPU) and summed in their order, so the result
    does not depend on num_processors. Returns the intensity and the field of the last wavelength.
    """

    def propagate(wavelength):
        u_temp = initial_field(wavelength)
        getattr(u_temp, method)(verbose=False)
        return u_temp

    def add(fields):
        I_final, u_temp = 0, None
        for weight, u_temp in zip(spectrum, fields):
            I_final = I_final + weight * np.abs(u_temp.u) ** 2
        return I_final, u_temp

    num_threads = 1 if get_backend(None).is_gpu else max(1, min(int(num_processors), len(wavelengths)))
    if num_threads == 1:
        return add(map(propagate, wavelengths))
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        return add(executor.map(propagate, wavelengths))
