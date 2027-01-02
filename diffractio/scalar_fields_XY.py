# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_fields_XY.py
# Purpose:     Class and methods for handling XY scalar fields
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_field_XY: scalar field in a plane XY.

Created with ``Diffractio("scalar", "field", x=x, y=y, wavelength=wavelength)``. It is the parent of
Scalar_source_XY and Scalar_mask_XY, which have all its methods.

Lengths are in micrometres (um = 1). u, X and Y have shape (len(y), len(x)): u[j, i] is the field at (x[i],
y[j]).

Main attributes:

    * x, y (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * u (numpy.array): complex field.
    * X, Y (numpy.array): positions of each point (numpy.meshgrid).
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``conjugate``, ``normalize``, ``cut_resample``,
      ``oversampling``, ``rotate``, ``apodization``, ``save_data``, ``load_data``, ``save_mask``
    * Amplitude and phase: ``get_amplitude``, ``get_phase``, ``remove_phase``, ``binarize``, ``discretize``,
      ``pupil``
    * Propagation: ``fft``, ``ifft``, ``RS``, ``PWD``, ``CZT``, ``WPM``
    * Parameters: ``intensity``, ``average_intensity``, ``encircled_energy``, ``radius_encircled_energy``,
      ``beam_width_4s``, ``search_focus``, ``MTF``, ``MTF_profile``, ``MTF_radial``, ``MTF_profiles``,
      ``degree_of_paraxiality``, ``get_RS_minimum_z``, ``get_edges``, ``get_mask_size``, ``surface_detection``
    * Profiles and drawing: ``profile``, ``profile_angle``, ``draw_profile``, ``draw``, ``video``,
      ``send_image_screen``

Functions of the module: ``kernelRS``, ``kernelRSinverse``, ``kernelFresnel``, ``PWD_kernel``,
``WPM_schmidt_kernel``, ``quality_factor``.
"""

import copy
import datetime
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple

import scipy.ndimage
from matplotlib import animation, rcParams
from numpy.lib.scimath import sqrt as csqrt
from scipy.fft import fft2, fftshift, ifft2, ifftshift
from scipy.signal import czt

from .__init__ import degrees, mm, np, num_threads_default, plt, seconds, um
from .backend import complex_dtype, fast_len, get_backend
from .config import (
    CONF_DRAWING,
    Draw_XY_Options,
    Save_mask_Options,
    bool_raise_exception,
    get_scalar_options,
    options_pupil,
)
from .scalar_fields_X import PWD_transfer_function, RS_minimum_z, RS_quality, Scalar_field_X, WPM_step, delta_kernel, fft_axis, fft_focal
from .scalar_fields_XZ import Scalar_field_XZ
from .scalar_fields_Z import Scalar_field_Z
from .utils_common import (
    add,
    check_none,
    get_date,
    get_instance_size_MB,
    get_scalar,
    import_optional,
    is_empty,
    oversampling,
    print_progress,
    rmul,
    warn_user,
)
from .utils_drawing import (
    colorbar_option,
    draw2D,
    normalize_draw,
    phase_colormap,
    prepare_drawing,
    reduce_matrix_size,
    tight_layout,
    video_writer,
    set_scale,
)
from .utils_math import (
    PWD_quality,
    WPM_POWER_TOLERANCE_SCALAR,
    WPM_damping,
    absorbing_edges_option,
    ExactAxis,
    chirp_z_sum,
    czt_phase_error,
    cut_resample_arrays,
    evaluate,
    extend_field,
    get_edges,
    get_k,
    index_on_plane,
    nearest,
    nearest2,
    outside_padding,
    padded_coordinates,
    planes_with_edges,
    reduce_to_1,
    rotate_image,
    spline_degree,
    uniform_step,
    warn_PWD_quality,
    warn_RS_quality,
    warn_WPM_cost,
    warn_WPM_power,
)
from .utils_optics import beam_width_2D, degree_of_paraxiality, detect_surfaces, field_parameters, normalize_field
from .utils_optics import encircled_energy as _encircled_energy
from .utils_optics import radius_encircled_energy as _radius_encircled_energy
from .utils_save import load_into, save_object
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt



class Scalar_field_XY:
    """Class for working with XY scalar fields.

    Args:
        x (numpy.np.array): linear np.array with equidistant positions. The number of data is preferibly :math:`2^n` .
        y (numpy.np.array): linear np.array with equidistant positions for y values
        wavelength (float): wavelength of the incident field
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.np.array): linear np.array with equidistant positions. The number of data is preferibly :math:`2^n` .
        self.y (numpy.np.array): linear np.array with equidistant positions for y values
        self.wavelength (float): wavelength of the incident field.
        self.u (numpy.np.array): (x,z) complex field
        self.info (str): String with info about the simulation
    """

    # flake8: noqa

    def __init__(
        self,
        x: NDArrayFloat | None = None,
        y: NDArrayFloat | None = None,
        wavelength: float = 0.0,
        n_background: float = 1.0,
        info: str = "",
    ):
        self.x = x
        self.y = y
        self.wavelength = wavelength
        self.n_background = n_background
        if x is not None and y is not None:
            self.X, self.Y = np.meshgrid(x, y)
            self.u = np.zeros(np.shape(self.X), dtype=complex)
        else:
            self.X = None
            self.Y = None
            self.u = None

        self.n = None
        self.borders = None

        self.info = info
        self.reduce_matrix = "standard"  # 'None, 'standard', (5,5)
        self.type = "Scalar_field_XY"
        self.date = get_date()
        self.quality = 0
        self.CONF_DRAWING = CONF_DRAWING

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents main data of the attributes"""

        Imin = (np.abs(self.u) ** 2).min()
        Imax = (np.abs(self.u) ** 2).max()
        phase_min = (np.angle(self.u)).min() / degrees
        phase_max = (np.angle(self.u)).max() / degrees
        print(f"{self.type}\n - x:  {self.x.shape},   y:  {self.y.shape},   u:  {self.u.shape}")
        print(
            f" - xmin:       {self.x[0]:2.2f} um,  xmax:      {self.x[-1]:2.2f} um,  Dx:   {self.x[1] - self.x[0]:2.2f} um"
        )
        print(
            f" - ymin:       {self.y[0]:2.2f} um,  ymax:      {self.y[-1]:2.2f} um,  Dy:   {self.y[1] - self.y[0]:2.2f} um"
        )
        print(f" - Imin:       {Imin:2.2f},     Imax:      {Imax:2.2f}")
        print(f" - phase_min:  {phase_min:2.2f} deg, phase_max: {phase_max:2.2f} deg")

        print(f" - wavelength: {self.wavelength:2.2f} um")
        print(f" - date:       {self.date}")
        if self.info != "":
            print(f" - info:       {self.info}")
        return ""

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def __add__(self, other):
        """Adds two Scalar_field_x. For example two light sources or two masks.

        Args:
            other (Scalar_field_X): 2nd field to add
            kind (str): instruction how to add the fields: ['source', 'mask', 'phases', 'distances', 'no_overlap].

        Returns:
            Scalar_field_X: `u3 = u1 + u2`
        """

        if self.type == "Scalar_mask_XY":
            t = add(self, other, kind="mask")
        else:  # Scalar_source_XY and Scalar_field_XY
            t = add(self, other, kind="source")

        t.type = self.type

        return t

    def add(self, other, kind):
        """Adds two Scalar_field_xy. For example two light sources or two masks.

        Args:
            other (Scalar_field_XY): 2nd field to add
            kind (str): instruction how to add the fields: ['source', 'mask', 'phases', 'distances', 'no_overlap].
            - 'source': adds the fields as they are
            - 'mask': adds the fields as complex numbers and then normalizes so that the maximum amplitude is 1.
            - 'phases': adds the phases and then normalizes so that the maximum amplitude is 1.
            - 'np_overlap': adds the fields as they are. If the sum of the amplitudes is greater than 1, an error is produced
            - 'distances': adds the fields as they are. If the fields overlap, the field with the smallest distance is kept.


        Returns:
            Scalar_field_XY: `u3 = u1 + u2`
        """

        t = add(self, other, kind)
        return t

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def __sub__(self, other):
        """Subtract two Scalar_field_XY. For example two light sources or two masks

        Args:
            other (Scalar_field_X): field to subtract

        Returns:
            Scalar_field_X: `u3 = u1 - u2`
        """
        u3 = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
        u3.u = self.u - other.u
        return u3

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def __mul__(self, other):
        """Multiply two fields. For example  :math:`u_1(x)= u_0(x)*t(x)`

        Args:
            other (Scalar_field_X): field to multiply

        Returns:
            Scalar_field_X: :math:`u_1(x)= u_0(x)*t(x)`
        """
        new_field = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
        new_field.u = self.u * other.u
        new_field.type = self.type

        return new_field

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def __rmul__(self, number: float | complex | int):
        """Multiply a field by a number.  For example  :math: `u_1(x)= m * u_0(x)`.

        Args:
            number (float | complex | int): number to multiply the field.
            kind (str): instruction how to add the fields: ['intensity', 'amplitude', 'phase'].
                - 'intensity': Multiply the intensity of the field by the number.
                - 'amplitude': Multiply the amplitude of the field by the number.
                - 'phase': Multiply the phase of the field by the number.

        Returns:
            Scalar_field_X:
        """

        if self.type == "Scalar_mask_XY":
            t = rmul(self, number, kind="intensity")
        else:  # Scalar_source_XY and Scalar_field_XY
            t = rmul(self, number, kind="amplitude")

        return t

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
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

    @check_none("x", "y", "X", "Y", "u", raise_exception=bool_raise_exception)
    def __rotate__(self, angle: float, position: tuple[float, float] | None = None):
        """Rotation of X,Y with respect to position

        Args:ing
            angle (float): angle to rotate, in radians
            position (float, float): position of center of rotation
        """

        if position is None:
            x0 = (self.x[-1] + self.x[0]) / 2
            y0 = (self.y[-1] + self.y[0]) / 2
        else:
            x0, y0 = position

        variables = dict(X=self.X, Y=self.Y, x0=x0, y0=y0, c=np.cos(angle), s=np.sin(angle))
        Xrot = evaluate("(X - x0) * c + (Y - y0) * s", variables)
        Yrot = evaluate("-(X - x0) * s + (Y - y0) * c", variables)
        return Xrot, Yrot

    def size(self, verbose: bool = False):
        """returns the size of the instance in MB.

        Args:
            verbose (bool, optional): prints size in Mb. Defaults to False.

        Returns:
            float: size in MB
        """

        return get_instance_size_MB(self, verbose)

    @check_none("u", raise_exception=bool_raise_exception)
    def conjugate(self, new_field: bool = True):
        """Conjugates the field"""

        if new_field is True:
            u_new = self.duplicate()
            u_new.u = np.conj(self.u)
            return u_new
        else:
            self.u = np.conj(self.u)

    def duplicate(self, clear: bool = False):
        """Duplicates the instance"""
        # new_field = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
        # new_field.u = self.u
        # tipo = type(self)
        # new_field = tipo(self)
        new_field = copy.deepcopy(self)
        if clear is True:
            new_field.clear_field()
        return new_field

    def reduce_to_1(self):
        """All the values greater than 1 pass to 1. This is used for Scalar_masks when we add two masks."""

        self = reduce_to_1(self)

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def rotate(self, angle: float, position: tuple[float, float] | None = None, new_field: bool = False):
        """Rotation of X,Y with respect to position. If position is not given, rotation is with respect to the center of the image

        Args:
            angle (float): angle to rotate, in radians
            position (float, float): position of center of rotation
        """

        if position is None:
            x0 = (self.x[-1] + self.x[0]) / 2
            y0 = (self.y[-1] + self.y[0]) / 2
        else:
            x0, y0 = position

        center_rotation = y0, x0

        u_real_rotate = rotate_image(self.x, self.y, np.real(self.u), -angle * 180 / np.pi, center_rotation)
        u_imag_rotate = rotate_image(self.x, self.y, np.imag(self.u), -angle * 180 / np.pi, center_rotation)
        u_rotate = u_real_rotate + 1j * u_imag_rotate

        if new_field is True:
            u_new = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
            u_new.u = u_rotate
            return u_new
        else:
            self.u = u_rotate

    @check_none("x", "y", "X", "Y", raise_exception=bool_raise_exception)
    def apodization(self, power: int = 10):
        """Multiply field by an apodizer. The apodizer is a super_gauss function.

        Args:
            power (int, optional): size of apodization. Defaults to 10.

        """

        width_x = (self.x[-1] - self.x[0]) / 2
        width_y = (self.y[-1] - self.y[0]) / 2

        center_x = (self.x[-1] + self.x[0]) / 2
        center_y = (self.y[-1] + self.y[0]) / 2

        t = np.exp(
            -(np.abs((self.X - center_x) / width_x) ** power) - np.abs((self.Y - center_y) / width_y) ** power
        )
        self.u = self.u * t

    @check_none("u", raise_exception=bool_raise_exception)
    def clear_field(self):
        """Removes the field: self.u=0."""

        self.u = np.zeros_like(self.u, dtype=complex)

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the Scalar_field_XY in a file .npz, .mat or .h5 (chosen by the extension).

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
        """Loads in this Scalar_field_XY a file written by save_data (.npz, .mat or .h5).

        To load a file without creating the object first: Diffractio.load(filename).

        Args:
            filename (str): name of the file.
            verbose (bool): if True, prints the class, the description and the attributes loaded.

        Returns:
            (dict): information of the file: "class", "description", "date" and "diffractio_version".
        """
        return load_into(self, filename, verbose)

    @check_none("u", raise_exception=bool_raise_exception)
    def save_mask(
        self,
        filename: str = "",
        kind: Save_mask_Options = "amplitude",
        binarize: bool = False,
        cmap: str = "gray",  # or cm
        info: str = "",
    ):
        """Create a mask in a file, for example, ablation or litography engraver

        Args:
            filename (str): file name
            kind (str): save amplitude, phase or intensity. If intensity it is normalized to (0,1)
            binarize (bool): If True convert the mask in (0,1) levels
            cmap (str): colormap. (gray)
            info (str): info of the mask

        Returns:
            float: area (in um**2)
        """

        # filename for txt
        name = filename.split(".")
        filename_txt = name[0] + ".txt"

        # image
        plt.figure()
        filter = np.abs(self.u) > 0

        if kind == "amplitude":
            mask = np.abs(self.u)

        elif kind == "phase":
            mask = np.angle(self.u)
            mask = (mask - mask.min()) / (mask.max() - mask.min())
            mask = mask * filter

        elif kind == "intensity":
            mask = np.abs(self.u) ** 2
            cmap = "hot"

        if binarize is True:
            mask_min = mask.min()
            mask_max = mask.max()
            mask_mean = (mask_max + mask_min) / 2

            mask2 = np.zeros_like(mask)
            mask2[mask < mask_mean] = 0
            mask2[mask >= mask_mean] = 1

            mask = mask2

        plt.imsave(filename, mask, cmap=cmap, dpi=100, origin="lower")
        plt.close()

        # important data
        ofile = open(filename_txt, "w")
        ofile.write("filename %s\n" % filename)
        ofile.write(f"date: {datetime.date.today()}\n")
        if info is not None:
            ofile.write("\ninfo:\n")
            ofile.write(info)
        ofile.write("\n\n")
        ofile.write("mask length: %i x %i\n" % (len(self.x), len(self.y)))
        ofile.write("x0 = %f *um, x1 = %f *um, Deltax = %f *um\n" % (self.x.min(), self.x[-1], self.x[1] - self.x[0]))
        ofile.write("y0 = %f *um, y1 = %f *um, Deltay = %f *um\n" % (self.y.min(), self.y[-1], self.y[1] - self.y[0]))

        ofile.write("wavelength = %f *um" % self.wavelength)
        ofile.close()

        return mask

    @check_none("x", "y", "u")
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

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def cut_resample(
        self,
        x_limits: tuple[float, float] | None = None,
        y_limits: tuple[float, float] | None = None,
        num_points: int | tuple[int, int] | None = None,
        new_field: bool = False,
        interp_kind: tuple[int, int] = (3, 1),
    ):
        """Cuts the field to the region x_limits, y_limits and, with num_points, resamples it.

        The limits are included. Limits outside the field are clipped to its borders. Without num_points, the points
        of the field inside the limits are kept, without interpolation. With num_points, the field is interpolated at
        num_points equidistant points from the first limit to the second: its real and imaginary parts (the jumps of
        the phase from -pi to pi do not matter; with fewer than about 4 points per wavelength, its modulus by
        itself, without false fringes: see utils_math.cut_resample_arrays), and the refractive
        index takes the value of the nearest point (a mask keeps its refractive indexes).

        Args:
            x_limits (float, float): (x0, x1) limits in x. None or '': the whole field.
            y_limits (float, float): (y0, y1) limits in y. None or '': the whole field.
            num_points (int or (int, int)): numbers of points in x and y, or one number for both. None, 0 or '':
                no resampling, only cut.
            new_field (bool): if True returns a new Scalar_field_XY; if False the field is changed.
            interp_kind (int, int): degree of the spline of the field: 1 (linear), 3 (cubic) or 5 (quintic). The
                second number is not used.

        Returns:
            Scalar_field_XY if new_field is True, else None.
        """
        if np.ndim(num_points) == 1 and len(num_points) == 2:
            num_points = (num_points[1], num_points[0])  # in the order of the arrays (y, x)
        (y_new, x_new), arrays = cut_resample_arrays(
            [self.y, self.x], {"u": self.u, "n": self.n}, [y_limits, x_limits], num_points, spline_degree(interp_kind)
        )

        if new_field is True:
            field = Scalar_field_XY(x=x_new, y=y_new, wavelength=self.wavelength, n_background=self.n_background)
            field.u = arrays["u"]
            field.n = arrays["n"]
            return field

        self.x, self.y = x_new, y_new
        self.X, self.Y = np.meshgrid(x_new, y_new)
        self.u = arrays["u"]
        self.n = arrays["n"]
        self.borders = None  # the borders of the old region

    def incident_field(self, u0):
        """Incident field for the experiment. It takes a Scalar_source_X field.

        Args:
            u0 (Scalar_source_X): field produced by Scalar_source_X (or a X field)
        """
        self.u = u0.u

    @check_none("u", raise_exception=bool_raise_exception)
    def degree_of_paraxiality(self, kind: str = "flux", evanescent: bool = True) -> float:
        """Degree of paraxiality of the field, from its plane wave spectrum in the background medium.

        Args:
            kind (str): 'flux' (El Gawhary and Severini 2008): mean cosine of the plane waves, weighted with
                their energy; 'energy' (Wang and Li 2012): (W_t - W_z) / W_t.
            evanescent (bool): for kind='flux', if False the evanescent waves are left out.

        Returns:
            float: 1 for a plane wave along z, smaller when the spectrum widens.
        """
        return degree_of_paraxiality(
            [self.u], self.x, self.y, self.wavelength, self.n_background, kind, vector=False, evanescent=evanescent
        )

    def encircled_energy(
        self,
        radii: NDArrayFloat | None = None,
        r0: float | tuple[float, float] | str | None = None,
        power=None,
        shape: str = "circle",
    ):
        """Fraction of the power of the beam inside a circle (or square) of each radius.

        Args:
            radii (np.array or None): radii. None: 256 radii up to the size of the window.
            r0: center. None: centroid of the intensity; 'max': maximum of the intensity.
            power (float, field or None): power of the whole beam, for instance the field before focusing.
                None: the power inside the window, which overestimates the encircled energy when part of the
                light is outside the window.
            shape (str): 'circle' or 'square' (ensquared energy).

        Returns:
            radii (np.array), encircled energy (np.array): fraction of the power, in [0, 1].
        """
        return _encircled_energy(self.intensity(), self.x, self.y, radii, r0, power, shape)

    def radius_encircled_energy(
        self,
        fractions: float | NDArrayFloat = 0.5,
        r0: float | tuple[float, float] | str | None = None,
        power=None,
        shape: str = "circle",
    ):
        """Radius that encloses a fraction of the power of the beam (see encircled_energy).

        For a Gaussian beam the radius of 86.5 % (1 - exp(-2)) is its 1/e^2 radius w; the first dark ring of the
        Airy pattern encloses 83.8 %.

        Returns:
            float or np.array: radii for the fractions, nan if a fraction is not reached in the window.
        """
        return _radius_encircled_energy(self.intensity(), self.x, self.y, fractions, r0, power, shape)

    def get(self, kind: get_scalar_options):
        """Get parameters from Scalar field.

        Args:
            kind (str): 'intensity', 'phase', 'field'

        Returns:
            matrices with required values
        """

        data = get_scalar(self, kind)
        return data

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def get_mask_size(self, threshold=0, has_draw=False, verbose=False):
        """get_mask_size. Computes the size of the mask in x and y directions.

        Args:
            threshold (float, optional): % of maximum intensity to determine size, if not binary. Defaults to 0.
            has_draw (bool, optional): it draws profiles. Defaults to False.
            verbose (bool, optional): It shows the size. Defaults to False.

        Returns:
            (float, float): size in micrometers of the mask in x and y directions
        """

        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]

        intensity = self.intensity()

        profile_x = intensity.sum(axis=0)
        profile_x = profile_x / np.max(profile_x)
        profile_x_normalized = profile_x / np.max(profile_x)
        profile_x_normalized[profile_x_normalized < threshold] = 0
        profile_x_normalized[profile_x_normalized >= threshold] = 1

        profile_y = intensity.sum(axis=1)
        profile_y = profile_y / np.max(profile_y)
        profile_y_normalized = profile_y / np.max(profile_y)
        profile_y_normalized[profile_y_normalized < threshold] = 0
        profile_y_normalized[profile_y_normalized >= threshold] = 1

        if has_draw:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].plot(self.x, profile_x)
            axes[0].plot(self.x, profile_x_normalized)
            axes[0].set_title("Intensity profile_x")
            axes[0].set_xlabel(r"$x (\mu m)$")
            axes[1].plot(self.y, profile_y)
            axes[1].plot(self.y, profile_y_normalized)
            axes[1].set_title("Intensity profile_y")
            axes[0].set_ylabel(r"$y (\mu m)$")
            plt.tight_layout()

        non_zero_indices_x = np.nonzero(profile_x_normalized)[0]
        if len(non_zero_indices_x) == 0:
            return None, None
        first_non_zero_index_x = non_zero_indices_x[0]
        last_non_zero_index_x = non_zero_indices_x[-1]

        non_zero_indices_y = np.nonzero(profile_y_normalized)[0]
        if len(non_zero_indices_y) == 0:
            return None, None
        first_non_zero_index_y = non_zero_indices_y[0]
        last_non_zero_index_y = non_zero_indices_y[-1]

        size_x = (last_non_zero_index_x - first_non_zero_index_x) * dx
        size_y = (last_non_zero_index_y - first_non_zero_index_y) * dy

        if verbose:
            if size_x > 1 * mm or size_y > 1 * mm:
                print(f"mask size: {size_x / mm:2.2f} mm, {size_y / mm:2.2f} mm")
            else:
                print(f"mask size: {size_x / um:2.2f} um, {size_y / um:2.2f} um")

        return size_x, size_y

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def pupil(
        self,
        r0: tuple[float, float] | None = None,
        radius: float | tuple[float, float] | None = None,
        angle: float = 0 * degrees,
        kind: options_pupil = "direct",
    ):
        """place a pupil in the field. If r0 or radius are None, they are computed using the x,y parameters.

        Args:
            r0 (float, float): center of circle/ellipse
            radius (float, float) or (float): radius of circle/ellipse
            angle (float): angle of rotation in radians
            kind (str): 'direct' or 'inverse'. If direct, the pupil is dark. If inverse, the pupil is clear (removes everything outside radius, but transmission is 1).
        """

        if r0 is None:
            x0 = (self.x[-1] + self.x[0]) / 2
            y0 = (self.y[-1] + self.y[0]) / 2
            r0 = (x0, y0)

        if radius is None:
            radiusx = (self.x[-1] - self.x[0]) / 2
            radiusy = (self.y[-1] - self.y[0]) / 2
            radius = (radiusx, radiusy)

        x0, y0 = r0

        if isinstance(radius, (float, int, complex)):
            radiusx, radiusy = (radius, radius)
        else:
            radiusx, radiusy = radius

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        pupil0 = np.zeros(np.shape(self.X))
        inside = (Xrot) ** 2 / (radiusx + 1e-15) ** 2 + (Yrot) ** 2 / (radiusy**2 + 1e-15) < 1
        pupil0[inside] = 1
        self.u = self.u * pupil0
        if kind == "inverse":
            self.u[~inside] = 1
        return self

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def fft(
        self,
        focal: float | None = None,
        shift: bool = True,
        remove0: bool = False,
        matrix: bool = False,
        new_field: bool = False,
        device: str | None = None,
        z: float | None = None,
    ):
        """Fast Fourier Transform (FFT) of the field.

        Centred transform: the origin of x and y is the pixel (Ny//2, Nx//2) (ifftshift before the FFT), so a
        field centred at (0, 0) with even symmetry has a real transform, and ifft gives the field back. The
        coordinates are fftshift(fftfreq(N, d)) * wavelength (* focal), see scalar_fields_X.fft_axis.

        Args:
            focal (float | None): focal length of the lens (output in positions at its focal plane). If None, the
                output is in directions, sin(theta), and it is the discrete Fourier transform. With focal the
                output is the field at the focal plane (Fraunhofer, normalized, so it does not depend on the grid
                and the power is kept): u_f = 1 / (i wavelength f) sum u exp(-i k (x x_f + y y_f) / f) dx dy,
                with the wavelength in the medium n_background.
            shift (bool): if True, fftshift is performed (zero frequency at the centre). If False, the values and
                the coordinates are in the order of numpy.fft (zero frequency at index 0, not sorted).
            remove0 (bool): if True, the zero frequency is removed
            matrix (bool):  if True only matrix is returned. if False, returns Scalar_field_XY
            new_field (bool): if True returns Scalar_field_XY, else it puts in self
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            z (float | None): deprecated, use focal.

        Returns:
            (np.array or Scalar_field_XY or None): FFT of the input field
        """
        focal = fft_focal(focal, z)

        bk = get_backend(device)
        ttf1 = bk.fft2(bk.ifftshift(bk.asarray(self.u)))

        if remove0 is True:
            ttf1[0, 0] = 0

        if shift is True:
            ttf1 = bk.fftshift(ttf1)
        ttf1 = bk.to_numpy(ttf1)

        wavelength = self.wavelength / self.n_background  # wavelength in the medium
        if focal is not None:
            # field at the focal plane of a lens (Fraunhofer): u_f = 1 / (i wavelength f) sum u dx dy
            dx = self.x[1] - self.x[0]
            dy = self.y[1] - self.y[0]
            ttf1 = ttf1 * dx * dy / (1j * wavelength * focal)

        if matrix is True:
            return ttf1

        x_new = fft_axis(self.x, wavelength, focal, shift)
        y_new = fft_axis(self.y, wavelength, focal, shift)

        if new_field is True:
            field_output = Scalar_field_XY(x_new, y_new, self.wavelength, self.n_background)
            field_output.u = ttf1
            return field_output
        else:
            self.u = ttf1
            self.x = x_new
            self.y = y_new
            self.X, self.Y = np.meshgrid(self.x, self.y)

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def ifft(
        self,
        focal: float | None = None,
        shift: bool = True,
        remove0: bool = False,
        matrix: bool = False,
        new_field: bool = False,
        device: str | None = None,
        z: float | None = None,
    ):
        """Inverse Fast Fourier Transform (ifft) of the field: the inverse of fft, with the same focal and shift,
        so fft and then ifft give the same field and the same coordinates.

        The output is centred (origin at the pixel (Ny//2, Nx//2)), with coordinates
        fftshift(fftfreq(N, d)) * wavelength (* focal), see scalar_fields_X.fft_axis.

        Args:
            focal (float | None): focal length of the lens, as in fft. If None, the input is in directions,
                sin(theta). With focal the output is divided by the factor of fft, so fft and then ifft give the
                same field.
            shift (bool): if True, the input is centred (as fft with shift=True); if False, in the order of numpy.fft.
            remove0 (bool): if True, the value at the origin of the output is removed
            matrix (bool):  if True only matrix is returned. If False, returns Scalar_field_XY
            new_field (bool): if True returns Scalar_field_XY, else puts in self
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            z (float | None): deprecated, use focal.

        Returns:
            (np.array or Scalar_field_XY or None): inverse FFT of the input field
        """
        focal = fft_focal(focal, z)

        bk = get_backend(device)
        ttf1 = bk.asarray(self.u)
        if shift is True:
            ttf1 = bk.ifftshift(ttf1)
        ttf1 = bk.ifft2(ttf1)

        if remove0 is True:
            ttf1[0, 0] = 0

        ttf1 = bk.to_numpy(bk.fftshift(ttf1))

        wavelength = self.wavelength / self.n_background  # wavelength in the medium
        x_new = fft_axis(self.x, wavelength, focal, shift=True)
        y_new = fft_axis(self.y, wavelength, focal, shift=True)
        if focal is not None:
            # inverse of fft: divided by the factor of fft, with the steps at the lens
            dx = x_new[1] - x_new[0]
            dy = y_new[1] - y_new[0]
            ttf1 = ttf1 * (1j * wavelength * focal) / (dx * dy)

        if matrix is True:
            return ttf1

        if new_field is True:
            field_output = Scalar_field_XY(x_new, y_new, self.wavelength, self.n_background)
            field_output.u = ttf1
            return field_output
        else:
            self.u = ttf1
            self.x = x_new
            self.y = y_new
            self.X, self.Y = np.meshgrid(self.x, self.y)

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def _RS_(
        self,
        z: float,
        n: float,
        new_field: bool = True,
        out_matrix: bool = False,
        kind: str = "z",
        xout: float | None = None,
        yout: float | None = None,
        verbose: bool = False,
        device: str | None = None,
        U_fft=None,
    ):
        r"""Rayleigh-Sommerfeld propagation to one output window of the same size as the input.

        The Rayleigh-Sommerfeld integral
        :math:`U(x,y,z)=\iint U(\varsigma,\eta,0)\,g(x-\varsigma,y-\eta,z)\,d\varsigma d\eta`,
        with :math:`g=\frac{1}{2\pi}\frac{e^{ikr}}{r}\frac{z}{r}\left(\frac{1}{r}-ik\right)`,
        is computed as a Riemann sum by means of a linear convolution with FFT
        (Shen and Wang 2006, Eqs. 7-15). No Fresnel or paraxial approximation is made.

        The output window has the same number of points and the same steps as the input.
        It starts at (xout, yout).

        Args:
            z (float): distance to observation plane. If z<0 inverse propagation is executed
            n (float): refractive index
            new_field (bool): if False the computation goes to self.u. If True a new instance is produced
            out_matrix (bool): if True returns a numpy.array with the result
            kind (str): 'z', 'x', 'y' or '0': kernel (see kernelRS)
            xout (float): first position of the output window in x. If None, self.x[0].
            yout (float): first position of the output window in y. If None, self.y[0].
            verbose (bool): if True it writes to shell
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            U_fft (array | None): FFT of the field padded to RS_fft_shape, in the device. RS computes it
                once for all the windows. If None, it is computed here.

        Returns:
            (Scalar_field_XY or numpy.array or None)

        Note:
            self.quality > 1 means that the sampling is fine enough (see RS_quality).

        References:
            F. Shen and A. Wang, "Fast-Fourier-transform based numerical integration method for the Rayleigh-Sommerfeld diffraction formula," Appl. Opt., vol. 45, no. 6, pp. 1102-1110, 2006.
        """

        if xout is None:
            xout = self.x[0]
        if yout is None:
            yout = self.y[0]

        xout = self.x + xout - self.x[0]
        yout = self.y + yout - self.y[0]

        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]

        # x - varsigma and y - eta for all pairs (Shen 2006, Eqs. 13-14)
        xext = np.concatenate((xout[0] - self.x[:0:-1], xout - self.x[0]))
        yext = np.concatenate((yout[0] - self.y[:0:-1], yout - self.y[0]))

        rho_max = np.sqrt(np.abs(xext).max() ** 2 + np.abs(yext).max() ** 2)
        self.quality = RS_quality(rho_max, z, self.wavelength / n, max(dx, dy))

        if U_fft is None:  # called alone: RS checks all its windows together
            warn_RS_quality(self.quality, verbose)

        bk = get_backend(device)
        if U_fft is None:
            U_fft = bk.fft2(bk.complex(self.u), s=self.RS_fft_shape())
        u_out = RS_planes(U_fft, xext, yext, [z], self.wavelength, n, kind, bk)[0]
        u_out = bk.to_numpy(u_out)

        if out_matrix is True:  # RS puts it in its complex128 matrix (one conversion)
            return u_out
        u_out = u_out.astype(complex, copy=False)  # stored in complex128, also in single precision

        if new_field is True:
            field_output = Scalar_field_XY(xout, yout, self.wavelength, n)
            field_output.u = u_out
            field_output.quality = self.quality
            return field_output
        else:
            self.x = xout
            self.y = yout
            self.X, self.Y = np.meshgrid(self.x, self.y)
            self.u = u_out

    def RS_fft_shape(self) -> tuple[int, int]:
        """Size of the FFTs of RS: at least (2 * len(y) - 1, 2 * len(x) - 1), rounded up to a fast size."""
        return fast_len(2 * len(self.y) - 1), fast_len(2 * len(self.x) - 1)

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def RS(
        self,
        z: float,
        amplification: tuple[int, int] = (1, 1),
        n: float | None = None,
        new_field: bool = True,
        matrix: bool = False,
        xout: float | None = None,
        yout: float | None = None,
        kind: str = "z",
        verbose: bool = False,
        device: str | None = None,
    ):
        """Fast-Fourier-Transform method for numerical integration of diffraction Rayleigh-Sommerfeld formula.

        If the field has N*M points, the result also has N*M points with the same steps.
        With `amplification` = (i, j) the output window has (i*N)*(j*M) points with the same steps,
        computed as i*j windows of N*M points (Shen and Wang 2006, Sec. 4.D).

        Args:
            z (float): distance to observation plane. if z<0 inverse propagation is executed
            amplification (int, int): number of windows in x and y direction
            n (float | None): refractive index of the medium. If None, self.n_background.
            new_field (bool): if False the computation goes to self.u, if True a new instance is produced.
            matrix(Bool): if True returns a matrix, else a Scalar_field_XY
            xout (float): first (left) position of the output window in x. If None, the output
                window is centred on the input window.
            yout (float): first (lower) position of the output window in y. If None, the output
                window is centred on the input window.
            kind (str): 'z', 'x', 'y' or '0': kernel (see kernelRS)
            verbose (bool): if True it writes to shell
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            If matrix is True: numpy.array
            If new_field is True: Scalar_field_XY
            Else: None

        Note:
            self.quality > 1 means that the sampling is fine enough (one value per window).
            If not (short distances), use PWD, or a finer sampling.

        References:
            F. Shen and A. Wang, "Fast-Fourier-transform based numerical integration method for the Rayleigh-Sommerfeld diffraction formula," Appl. Opt., vol. 45, no. 6, pp. 1102-1110, 2006.
        """

        if n is None:
            n = self.n_background
        amplification_x, amplification_y = amplification
        num_pixels_x = len(self.x)
        num_pixels_y = len(self.y)
        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]
        num_total_x = amplification_x * num_pixels_x
        num_total_y = amplification_y * num_pixels_y

        if xout is None:
            xout = (self.x[0] + self.x[-1]) / 2 - (num_total_x - 1) / 2 * dx
        if yout is None:
            yout = (self.y[0] + self.y[-1]) / 2 - (num_total_y - 1) / 2 * dy

        x0 = xout + np.arange(num_total_x) * dx
        y0 = yout + np.arange(num_total_y) * dy

        # the FFT of the field is the same for all the windows: computed once
        bk = get_backend(device)
        U_fft = bk.fft2(bk.complex(self.u), s=self.RS_fft_shape())

        u_field = np.zeros((num_total_y, num_total_x), dtype=complex)
        qualities = np.zeros((amplification_y, amplification_x))
        for i in range(amplification_x):
            xshape = slice(i * num_pixels_x, (i + 1) * num_pixels_x)
            for j in range(amplification_y):
                yshape = slice(j * num_pixels_y, (j + 1) * num_pixels_y)
                u_field[yshape, xshape] = self._RS_(
                    z=z,
                    n=n,
                    out_matrix=True,
                    kind=kind,
                    xout=x0[i * num_pixels_x],
                    yout=y0[j * num_pixels_y],
                    verbose=verbose,
                    device=device,
                    U_fft=U_fft,
                )
                qualities[j, i] = self.quality
        warn_RS_quality(qualities.min(), verbose)
        del U_fft
        bk.free_memory()  # gives the memory back to the GPU (it is large)

        if matrix is True:
            return u_field

        if new_field is True:
            field_output = Scalar_field_XY(x=x0, y=y0, wavelength=self.wavelength, n_background=n)
            field_output.u = u_field
            field_output.quality = qualities
            return field_output
        else:
            self.x = x0
            self.y = y0
            self.X, self.Y = np.meshgrid(self.x, self.y)
            self.u = u_field
            self.quality = qualities

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def PWD(
        self,
        z: float,
        n: float | None = None,
        new_field: bool = True,
        matrix: bool = False,
        device: str | None = None,
    ):
        """Plane wave decomposition (PWD) with the band limited: propagation in a homogeneous medium in one step.

        The field is decomposed in plane waves with the FFT, and each one gets the phase kz z. The window is extended
        with zeros to twice its size, and the plane waves that would come back through the other side are removed.

        It complements RS: at short distances RS needs a very fine sampling (its kernel oscillates fast, quality < 1),
        while PWD only needs the sampling of the field. At long distances few plane waves remain, and the error of PWD
        grows slowly: when the quality of RS is larger than 1, RS is the better option. The attribute
        quality is larger than 1 if the distance is adequate for the window. If not, there is a warning.

        Args:
            z (float): distance. If z < 0, inverse propagation (without the evanescent waves).
            n (float | None): refractive index of the medium. If None, self.n_background.
            new_field (bool): if True returns a new field; else the field changes.
            matrix (bool): if True, returns a numpy.array.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            Scalar_field_XY, numpy.array (matrix=True) or None (new_field=False).

        References:
            K. Matsushima and T. Shimobaba, "Band-Limited Angular Spectrum Method for Numerical Simulation of
            Free-Space Propagation in Far and Near Fields," Opt. Express 17, 19662 (2009).
        """
        n = self.n_background if n is None else n
        self.quality = self._PWD_quality(z, n)
        warn_PWD_quality(self.quality)
        u_new = self._PWD(z, n, device)
        if matrix:
            return u_new
        if not new_field:
            self.u = u_new
            return None
        field = Scalar_field_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=n)
        field.u = u_new
        field.quality = self.quality
        return field

    def _PWD_quality(self, z: float, n: float) -> float:
        """Internal: quality of PWD at a distance z. It is also used by Scalar_field_XYZ.PWD."""
        dx, dy = self.x[1] - self.x[0], self.y[1] - self.y[0]
        return PWD_quality(z, [len(self.x) * dx, len(self.y) * dy], [dx, dy], self.wavelength / np.real(n))

    def _PWD(self, z: float, n: float, device: str | None = None) -> NDArrayComplex:
        """Internal: field at a distance z with PWD, without warnings. It is also used by Scalar_field_XYZ.PWD."""
        num_x, dx = len(self.x), self.x[1] - self.x[0]
        num_y, dy = len(self.y), self.y[1] - self.y[0]
        bk = get_backend(device)
        kx = bk.asarray(2 * np.pi * np.fft.fftfreq(2 * num_x, dx))[None, :]
        ky = bk.asarray(2 * np.pi * np.fft.fftfreq(2 * num_y, dy))[:, None]
        limits = [(kx, num_x * dx), (ky, num_y * dy)]
        H = PWD_transfer_function(2 * np.pi * n / self.wavelength, kx**2 + ky**2, z, limits, bk.xp)
        spectrum = bk.fft2(bk.asarray(self.u), s=(2 * num_y, 2 * num_x))
        return bk.to_numpy(bk.ifft2(spectrum * H)[:num_y, :num_x])

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def WPM(
        self,
        fn,
        zs: NDArrayFloat,
        num_sampling: tuple[int, int, int] | None = None,
        ROI: tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat] | None = None,
        r_pos: float | None = None,
        z_pos: float | None = None,
        get_u_max: bool = True,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        matrix: bool = False,
        verbose: bool = False,
        kappa: float = 0.0,
        device: str | None = None,
        has_edges=None,
    ):
        """WPM method used for very dense sampling. It does not storages the intensity distribution at propagation, but only selected areas. The areas to be stored are:
            - global view with a desired sampling given by num_sampling.
            - intensity at the last plane.
            - Intensity at plane with maximum intensity (focus of a lens, for example)
            - Region of interest given by ROI.

        Args:
            fn (function): fn(x, y, z, wavelength) returns the refractive index at the plane z: a number or an
                array with shape (len(y), len(x)), axes of length 1 allowed (as np.meshgrid(x, y, z), (len(y),
                len(x), 1), or utils_math.grid_XYZ(x, y, z), (1, len(y), len(x)), as the arrays of XYZ).
                Other shapes, e.g. (len(x), len(y)), raise ValueError.
            zs (np.array): np.linspace with positions z where to evaluate the field.
            num_sampling (int, int, int) or None: (len_x, len_y, len_z) of the global view, a small
                XYZ field stored during the propagation. If None, it is not stored.
            ROI (np.array, np.array, np.array) or None: x, y and z positions of a region of interest
                stored with high density. If None, it is not stored.
            r_pos (float, float) or None: If not None, the field along z at (x, y) = r_pos is stored.
            z_pos (float or None): If not None, the field at the plane z_pos is stored.
            get_u_max (bool): If True, returns field at z position with maximum intensity.
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index continues
                at the edges, the absorbing mask is in the added part, and the result is cut back to the
                window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.2).
            pow_edge (float): If absorbing_edges, power of the supergaussian.
            matrix (bool): not used.
            verbose (bool): If True prints information.
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest
                refractive index, which removes a spurious mode of WPM in structures of high contrast narrower
                than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
                The field stays in the device; only the stored parts are moved to the computer.

        Returns:
            u_iter (Scalar_field_XY): field at the last plane
            u_out_gv (Scalar_field_XYZ or None): global view
            u_out_roi (Scalar_field_XYZ or None): field at ROI positions
            u_axis_x (Scalar_field_Z or None): field along z at r_pos
            u_axis_z (Scalar_field_XY or None): field at z_pos
            u_max (Scalar_field_XY or None): field at the plane with maximum intensity
            z_max (float or None): position with maximum intensity

        References:

            1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

            2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.

        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        # absorbing_edges='outside': the field is computed in a window extended in x and y (fn gives the
        # refractive index there), with the absorbing mask in the added part, and only the window is stored
        outside = isinstance(absorbing_edges, str) and absorbing_edges == "outside"
        pad_x = outside_padding(len(self.x)) if outside else 0
        pad_y = outside_padding(len(self.y)) if outside else 0
        x_work = padded_coordinates(self.x, pad_x)
        y_work = padded_coordinates(self.y, pad_y)
        window = (slice(pad_y, pad_y + len(self.y)), slice(pad_x, pad_x + len(self.x)))
        if outside:
            absorbing_edges = True

        from diffractio.scalar_fields_XYZ import Scalar_field_XYZ

        k0 = 2 * np.pi / self.wavelength
        x = self.x
        y = self.y
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        dz = uniform_step(zs, "WPM")

        u_iter = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)

        bk = get_backend(device)
        xp = bk.xp
        # kx**2 + ky**2 in the order of the FFT
        k_perp2 = bk.asarray(get_k(x_work, flavour="-")[None, :] ** 2 + get_k(y_work, flavour="-")[:, None] ** 2)
        k_perp = bk.xp.sqrt(k_perp2)
        cache = {}  # propagators of each refractive index, computed once

        has_filter = planes_with_edges(absorbing_edges, zs)

        width_edge_x = 0.95 * (x_work[-1] - x_work[0]) / 2
        width_edge_y = 0.95 * (y_work[-1] - y_work[0]) / 2  # B70
        x_center = (x_work[-1] + x_work[0]) / 2
        y_center = (y_work[-1] + y_work[0]) / 2

        filter_x = np.exp(-((np.abs(x_work[None, :] - x_center) / width_edge_x) ** pow_edge))
        filter_y = np.exp(-((np.abs(y_work[:, None] - y_center) / width_edge_y) ** pow_edge))
        filter_function = filter_x * filter_y

        u_iter = self.duplicate()

        # Each stored part is a list of output planes and the plane zs[j] of each one (nearest2 may repeat a
        # plane: then it is stored in all its planes). Plane 0 is the incident field. B69
        if get_u_max is True:
            u_max = self.duplicate()
            I_max = -1.0
            z_max = zs[0]
        else:
            u_max = None
            z_max = None

        # field along z at (x, y) = r_pos
        if r_pos is not None:
            from diffractio.scalar_fields_Z import Scalar_field_Z

            x_pos, y_pos = r_pos
            u_axis_x = Scalar_field_Z(zs, self.wavelength)
            index_x_axis, _, _ = nearest(x_work, x_pos)
            index_y_axis, _, _ = nearest(y_work, y_pos)
        else:
            u_axis_x = None

        # field at the plane z = z_pos
        if z_pos is not None:
            u_axis_z = self.duplicate()
            index_zpos, _, _ = nearest(zs, z_pos)
        else:
            u_axis_z = None

        # global view and region of interest: (field, indexes along y and x (meshgrid), plane of each z)
        stored = []
        u_out_gv, u_out_roi = None, None
        if num_sampling is not None:
            len_x, len_y, len_z = num_sampling
            xout_gv = np.linspace(x[0], x[-1], len_x)
            yout_gv = np.linspace(y[0], y[-1], len_y)
            zout_gv = np.linspace(zs[0], zs[-1], len_z)
            u_out_gv = Scalar_field_XYZ(xout_gv, yout_gv, zout_gv, self.wavelength, info="from WPM_no_storage_2D")
            indexes_X, indexes_Y = np.meshgrid(nearest2(x_work, xout_gv)[0], nearest2(y_work, yout_gv)[0])
            stored.append((u_out_gv, indexes_Y, indexes_X, nearest2(zs, zout_gv)[0]))
        if ROI is not None:
            xout_roi, yout_roi, zout_roi = ROI
            u_out_roi = Scalar_field_XYZ(xout_roi, yout_roi, zout_roi, self.wavelength, info="from WPM_no_storage_2D")
            indexes_X, indexes_Y = np.meshgrid(nearest2(x_work, xout_roi)[0], nearest2(y_work, yout_roi)[0])
            stored.append((u_out_roi, indexes_Y, indexes_X, nearest2(zs, zout_roi)[0]))
        for u_out, *_ in stored:
            u_out.n = np.ones_like(u_out.u)

        t1 = time.time()
        num_steps = len(zs)
        power_0 = np.sum(np.abs(self.u) ** 2)
        power = power_0

        field = bk.asarray(extend_field(self.u, (pad_y, pad_x)))
        filter_function = bk.asarray(filter_function)
        for j in range(num_steps):
            # refractive index at the plane zs[j]: it is stored with the field and used for the step to zs[j + 1]
            refractive_index = index_on_plane(
                fn(x_work, y_work, np.array([zs[j]]), self.wavelength), (len(y_work), len(x_work)),
                "fn(x, y, z, wavelength)"
            )
            if j == 0:
                # estimated with the first plane
                warn_WPM_cost(np.full(num_steps - 1, np.unique(refractive_index).size), x.size * y.size)
            else:
                power = max(power, float(xp.sum(xp.abs(field) ** 2)))

            # only the stored parts of the field are moved to the computer
            if r_pos is not None:
                u_axis_x.u[j] = complex(field[index_y_axis, index_x_axis])

            if z_pos is not None and j == index_zpos:
                u_axis_z.u = bk.to_numpy(field[window])

            for u_out, indexes_Y, indexes_X, indexes_z in stored:
                planes = np.flatnonzero(indexes_z == j)
                if planes.size > 0:
                    u_out.u[planes] = bk.to_numpy(field[bk.asarray(indexes_Y), bk.asarray(indexes_X)])[None]
                    u_out.n[planes] = refractive_index[indexes_Y, indexes_X][None]

            if get_u_max is True:
                current_intensity = float(xp.max(xp.abs(field[window]) ** 2))
                if current_intensity > I_max:
                    I_max = current_intensity
                    u_max.u = bk.to_numpy(field[window])
                    z_max = zs[j]

            if j == num_steps - 1:
                break

            n = bk.asarray(refractive_index)
            damping = WPM_damping(k_perp, n, k0, dz, kappa, xp)
            field = WPM_step(field, n, k_perp2, k0, dz, damping, bk, cache=cache)
            if has_filter[j + 1]:
                field = field * filter_function

            if verbose is True:
                print_progress(j + 1, num_steps - 1)

        t2 = time.time()

        if verbose is True:
            print(f"Time = {t2 - t1:2.2f} s, time/loop = {(t2 - t1) / num_steps * 1000:2.4} ms")
            get_instance_size_MB(self, verbose)

        warn_WPM_power(np.array([power]), power_0, WPM_POWER_TOLERANCE_SCALAR, "WPM")

        u_iter.u = bk.to_numpy(field[window])
        bk.free_memory()
        return u_iter, u_out_gv, u_out_roi, u_axis_x, u_axis_z, u_max, z_max

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def CZT(
        self,
        z: float,
        xout: NDArrayFloat | None = None,
        yout: NDArrayFloat | None = None,
        verbose: bool = False,
        device: str | None = None,
        check: bool = False,
    ):
        r"""Chirped Z Transform algorithm for XY Scheme. z, xout, and yout parameters can be numbers or arrays.
        The output Scheme depends on this input parameters.

        The code for this algorithm is based on "Hu, Yanlei, et al. "Efficient full-path optical calculation of scalar and
        vector diffraction using the Bluestein method." Light: Science & Applications 9.1 (2020): 119."

        However, the convolution Kernel has been changed to Rayleigh-Sommerfeld. The distance between the points
        is R ~ R(x, y) + R(x', y') - ``|z|`` - (x x' + y y') / R(x, y), so the RS kernel G is approximately

            G(x - x', y - y', z) ~ C(z) G(x, y, z) G(x', y', z) exp(-i k (x x' + y y') / R(x, y)),    C(z) = i lambda ``|z|`` exp(-i k z)

        (C(z) removes the phase kz and the amplitude of one of the two kernels). x / R and y / R are the direction
        cosines of the output point. The sums in x' and y' are computed with the chirp z-transform
        (utils_math.chirp_z_sum). Good approximation far enough from the mask (as Fresnel), also at large angles.

        Near the mask (as in the focus of a lens with a high aperture), when the error of this phase is larger than
        0.1 rad, the sum of RS is computed without approximations, also with FFTs, if the output window is not
        too large (up to 20 times the points of the input or of the output). Then, as in RS, the steps of x and y must
        be small enough for the field.

        With large angles, the directions of the output points are not equispaced: the sum is computed at equispaced
        directions and it is interpolated (relative error of about 1e-7), which takes several
        times longer (0.3 s for 1024 x 1024 points in the CPU).

        Args:
            z (float): diffraction distance
            xout (np.array): x np.array with positions of the output plane (equispaced)
            yout (np.array): y np.array with positions of the output plane (equispaced)
            verbose (bool): If True, it prints the time.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            check (bool): If True, the result is compared with the direct sum of RS at a few output points (in the plane with the smallest ``|z|``) and a warning is given if the error is larger than 5 %: z too short for the approximation of CZT. It costs about as much as CZT, or more for large fields.

        Returns:
            u_out: Scalar_field_** depending of the input scheme. When all the parameters are numbers, it returns the complex field at that point.


        References:
                [Light: Science and Applications, 9(1), (2020)]
        """
        time1 = time.time()

        if xout is None:
            xout = self.x

        if yout is None:
            yout = self.y

        zs = np.atleast_1d(np.asarray(z, dtype=float))
        xs = np.atleast_1d(np.asarray(xout, dtype=float))
        ys = np.atleast_1d(np.asarray(yout, dtype=float))
        num_z, num_x, num_y = len(zs), len(xs), len(ys)

        # the light propagates in the medium n_background: the RS kernel in a medium n is the kernel in vacuum
        # with the wavelength in the medium, wavelength / n
        wavelength_medium = self.wavelength / self.n_background
        u_zs = CZT_planes(self.u, self.x, self.y, wavelength_medium, zs, xs, ys, get_backend(device), check)

        if verbose:
            print(f"CZT: num x, num y, num z = {num_x}, {num_y}, {num_z}, time = {time.time() - time1:2.4f} s")

        if num_z == 1:
            if num_x == 1 and num_y == 1:
                return u_zs[0, 0, 0]
            if num_y == 1:
                u_out = Scalar_field_X(xs, self.wavelength, self.n_background)
                u_out.u = u_zs[0, 0, :]
                return u_out
            if num_x == 1:
                u_out = Scalar_field_X(ys, self.wavelength, self.n_background)
                u_out.u = u_zs[0, :, 0]
                return u_out
            u_out = Scalar_field_XY(xs, ys, self.wavelength, self.n_background)
            u_out.u = u_zs[0]
            return u_out

        if num_x == 1 and num_y == 1:
            u_out = Scalar_field_Z(zs, self.wavelength, self.n_background)
            u_out.u = u_zs[:, 0, 0]
            return u_out
        if num_y == 1:
            u_out = Scalar_field_XZ(xs, zs, self.wavelength, self.n_background)
            u_out.u = u_zs[:, 0, :]
            return u_out
        if num_x == 1:
            u_out = Scalar_field_XZ(ys, zs, self.wavelength, self.n_background)
            u_out.u = u_zs[:, :, 0]
            return u_out

        from diffractio.scalar_fields_XYZ import Scalar_field_XYZ

        u_out = Scalar_field_XYZ(xs, ys, zs, self.wavelength, self.n_background)
        u_out.u = u_zs  # shape (num_z, num_y, num_x)
        return u_out

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def profile(
        self,
        point1: tuple[float, float] | str = "",
        point2: tuple[float, float] | str = "",
        npixels: int | None = None,
        kind: str = "intensity",
        order: int = 2,
        has_draw: bool = False,
    ):
        """Determine profile in image. If points are not given, then image is shown and points are obtained clicking.

        Args:
            point1 (float, float): initial point. if '' get from click
            point2 (float, float): final point. if '' get from click
            npixels (int): number of pixels for interpolation
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase'
            order (int): order for interpolation

        Returns:
            numpy.np.array: profile
            numpy.np.array: z values for profile
            (float, float): point1
            (float, float): point2
        """

        if npixels is None:
            npixels = len(self.x)

        if point1 == "" or point2 == "":
            self.draw(kind=kind)
            print("coordinates to given: click twice")
            point1, point2 = plt.ginput(2)

        x1, y1 = point1
        x2, y2 = point2

        ix1, value, distance = nearest(self.x, x1)
        ix2, value, distance = nearest(self.x, x2)
        iy1, value, distance = nearest(self.y, y1)
        iy2, value, distance = nearest(self.y, y2)

        x = np.linspace(ix1, ix2, npixels)
        y = np.linspace(iy1, iy2, npixels)

        if kind == "intensity":
            image = np.abs(self.u) ** 2
        elif kind == "amplitude":
            image = np.real(self.u)
        elif kind == "phase":
            image = np.angle(self.u)  # / np.pi
            image[image == 1] = -1

        h = np.linspace(0, np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2), npixels)
        h = h - h[-1] / 2

        z_profile = scipy.ndimage.map_coordinates(image.transpose(), np.vstack((x, y)), order=order)
        z_profile[-1] = z_profile[-2]

        if has_draw is True:
            plt.figure()
            plt.plot(h, z_profile, "k", lw=2)
            plt.xlabel("h (profile)")
            plt.ylabel(kind)
            plt.axis([h.min(), h.max(), z_profile.min(), z_profile.max()])

        return h, z_profile, point1, point2

    def profile_angle(
        self,
        r0: tuple[float, float],
        angle: float = 0.0,
        kind: str = "intensity",
        length: float | None = None,
        npixels: int = 500,
        fill_value=np.nan,
        has_draw: bool | int = False,
    ):
        """
        Extract a 1D profile from a 2D image along a line.
        image: 2D numpy array with shape (ny, nx)
        x: 1D array of x coordinates (len nx)
        y: 1D array of y coordinates (len ny)
        r0: tuple (x0, y0) starting point (center of profile)
        angle: line angle w.r.t x axis (degrees by default)
        length: total length of profile (if None, set to max(image extent))
        num: number of sample points along the line
        degrees: whether `angle` is in degrees (True) or radians (False)
        fill_value: value used when sample point is outside the image bounds
        has_draw: if True, draws the profile and the line on the image

        Returns:
            x_coords, y_coords, t, vals
            - x_coords, y_coords: arrays of sample coordinates
            - t: distances along the line (centered, from -length/2 .. +length/2)
            - vals: interpolated image values at the sample coords
        """

        x0, y0 = r0

        if kind == "phase":
            image = np.angle(self.u)
        elif kind == "intensity":
            image = self.intensity()
        elif kind == "amplitude":
            image = np.real(self.u)
        elif kind == "field":
            image = self.u
        else:
            raise ValueError(f"Unknown kind: {kind}")

        value_range = image.max() - image.min()

        # default length: cover full image diagonal if not provided
        if length is None:
            lx = self.x.max() - self.x.min()
            ly = self.y.max() - self.y.min()
            length = np.hypot(lx, ly)

        s_line = np.linspace(-length / 2.0, length / 2.0, npixels)
        dx = np.cos(angle)
        dy = np.sin(angle)
        x_coords = x0 + s_line * dx
        y_coords = y0 + s_line * dy

        vals = _bilinear_interpolate(image, x_coords, y_coords, self.x, self.y, fill_value=fill_value)

        if has_draw == True or has_draw == 1:
            plt.figure(figsize=(8, 4))
            plt.subplot(1, 2, 1)
            plt.imshow(
                image, extent=[self.x.min(), self.x.max(), self.y.min(), self.y.max()], origin="lower", cmap="gray"
            )
            plt.plot(x_coords, y_coords, "-r", lw=1)
            plt.scatter([x_coords[0], x_coords[-1]], [y_coords[0], y_coords[-1]], c="r")
            plt.xlim(self.x.min(), self.x.max())
            plt.ylim(self.y.min(), self.y.max())
            plt.xlabel(r"x ($\mu$m)")
            plt.ylabel(r"y ($\mu$m)")

            plt.subplot(1, 2, 2)
            plt.plot(s_line, vals)
            plt.xlabel(r"s $(\mu m)$")
            plt.ylabel(f"profile ({kind})")
            plt.tight_layout()
            plt.xlim(s_line.min(), s_line.max())
            plt.ylim(image.min() - 0.01 * value_range, image.max() + 0.01 * value_range)
            plt.grid("on")

        elif has_draw == 2:
            plt.figure()
            plt.plot(s_line, vals)
            plt.xlabel(r"s $(\mu m)$")
            plt.ylabel(f"profile ({kind})")
            plt.xlim(s_line.min(), s_line.max())
            plt.ylim(image.min() - 0.01 * value_range, image.max() + 0.01 * value_range)
            plt.grid("on")

        return x_coords, y_coords, s_line, vals

    @check_none("x", raise_exception=bool_raise_exception)
    def draw_profile(
        self,
        point1: tuple[float, float] | str = "",
        point2: tuple[float, float] | str = "",
        npixels: int | None = None,
        kind: str = "intensity",
        order: int = 2,
    ):
        """Draws profile in image.

        **Deprecated:** use profile with has_draw=True instead.

        If points are not given, then image is shown and points are obtained clicking.

        Args:
            point1 (float): initial point. if '' get from click
            point2 (float): final point. if '' get from click
            npixels (int): number of pixels for interpolation
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase'
            order (int): order for interpolation

        Returns:
            numpy.np.array: profile
            numpy.np.array: z values for profile
            (float, float): point1
            (float, float): point2
        """

        if npixels is None:
            npixels = len(self.x)

        h, z_profile, point1, point2 = self.profile(point1, point2, npixels, kind, order, True)

        return h, z_profile, point1, point2

    def get_edges(
        self, kind_transition: str = "amplitude", min_step: float = 0, verbose: bool = False, filename: str = ""
    ):
        """
        Determine locations of edges for a binary mask. Valid for litography engraving of gratings.

        Args:
            kind_transition:'amplitude' 'phase'.
            min_step: minimum step for consider a transition

        Returns:
            type_transition: np.array with +1, -1 with raising or falling edges
            pos_transition: positions x of transitions
            raising: positions of raising
            falling: positions of falling
        """

        pos_transitions, type_transitions, raising, falling = get_edges(
            self.x, self.u, kind_transition, min_step, verbose, filename
        )
        return pos_transitions, type_transitions, raising, falling

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def search_focus(self, kind: str = "moments", verbose: bool = True):
        """Search for location of maximum intensity.

        Args:
            kind (str): 'moments' or 'maximum'
            verbose (bool): If True prints information.

        Returns:
            (x,y): positions of focus
        """

        if kind == "maximum":
            intensity = np.abs(self.u) ** 2
            ix, iy = np.unravel_index(intensity.argmax(), intensity.shape)
            pos_x, pos_y = self.x[ix], self.y[iy]
        elif kind == "moments":
            _, _, _, moments = beam_width_2D(self.x, self.y, np.abs(self.u) ** 2, has_draw=False)
            pos_x, pos_y, _, _, _ = moments

        if verbose is True:
            print(f"x = {pos_x:2.3f} um, y = {pos_y:2.3f} um")

        return pos_x, pos_y

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def MTF(self, fx: np.ndarray, fy: np.ndarray, incoherent: bool = False, has_draw: bool = False) -> np.ndarray:
        """Compute 2D MTF using CZT for arbitrary frequency grids.

        Args:
            fx: 1D array of desired fx frequency samples.  The frequencies are in cycles/mm.
            fy: 1D array of desired fy frequency samples. The frequencies are in cycles/mm.
            incoherent: If True, compute MTF from intensity; else from complex field.
            has_draw: If True, plot the resulting 2D MTF as an image.
            Returns:
                mtf2d: 2D array of MTF values (My x Mx).
        """

        fx = fx / 1000  # convert from cycles/um to cycles/mm
        fy = fy / 1000  # convert from cycles/um to cycles/mm

        Nx = len(self.x)
        Ny = len(self.y)

        # prepare intensity (incoherent) or complex field (coherent)
        if incoherent:
            s = np.abs(self.u) ** 2
        else:
            s = self.u.astype(np.complex128)

        # check uniform grids and compute spacing and origins
        x = self.x
        y = self.y
        if x.size != Nx or y.size != Ny:
            raise ValueError("x and y lengths must match field shape (Nx, Ny)")
        dxs = np.diff(x)
        dys = np.diff(y)
        dx = dxs.mean()
        dy = dys.mean()
        if not np.allclose(dxs, dx, rtol=1e-6, atol=1e-12):
            raise ValueError("x must be (approximately) uniformly sampled")
        if not np.allclose(dys, dy, rtol=1e-6, atol=1e-12):
            raise ValueError("y must be (approximately) uniformly sampled")
        x0 = x[0]
        y0 = y[0]

        dfx = fx[1] - fx[0]
        dfy = fy[1] - fy[0]
        Mx = fx.size
        My = fy.size
        fx0 = fx[0]
        fy0 = fy[0]

        # CZT parameters for x-axis: w_x = exp(-2j*pi*dfx*dx) ; a_x = 1 (we handle x0 prefactor separately)
        w_x = np.exp(-2j * np.pi * dfx * dx)
        a_x = 1.0
        # CZT along x for each row: compute Mx freq samples per row
        # precompute phase factor for x0: pref_x[k] = exp(-2j*pi*(fx0 + k*dfx)*x0)
        pref_x = np.exp(-2j * np.pi * (fx0 + np.arange(Mx) * dfx) * x0)

        # Allocate intermediate array (Ny x Mx)
        Sx = np.zeros((Ny, Mx), dtype=complex)
        # For each row, compute CZT of sequence s[row, :] * exp(-2j*pi*fx0 * n * dx) with w = w_x and m = Mx
        n = np.arange(Nx)
        phase_f0_x = np.exp(-2j * np.pi * fx0 * n * dx)
        for iy in range(Ny):
            row = s[iy, :] * phase_f0_x
            Srow = czt(row, Mx, w=w_x, a=1.0)  # returns length Mx array
            Sx[iy, :] = pref_x * Srow  # apply x0 prefactor across k

        # Now for each fx index k we have a column Sx[:, k] as function of y; apply CZT along y to get fy samples
        w_y = np.exp(-2j * np.pi * dfy * dy)
        pref_y = np.exp(-2j * np.pi * (fy0 + np.arange(My) * dfy) * y0)
        mtf2d = np.zeros((My, Mx), dtype=float)
        m = np.arange(Ny)
        phase_f0_y = np.exp(-2j * np.pi * fy0 * m * dy)
        for kx in range(Mx):
            col = Sx[:, kx] * phase_f0_y  # length Ny complex
            # czt along y produces My samples for this kx
            Sy = czt(col, My, w=w_y, a=1.0)
            # apply y0 prefactor and store magnitude later
            Sy = pref_y * Sy
            mtf2d[:, kx] = np.abs(Sy)

        # normalize so OTF at (0,0) = 1 if (0,0) is inside sampled grid
        # find index of fx=0 and fy=0 if present (within tolerance) to normalize; otherwise normalize to max
        ix0 = np.argmin(np.abs(fx - 0.0)) if np.any(np.isclose(fx, 0.0, atol=1e-12)) else None
        iy0 = np.argmin(np.abs(fy - 0.0)) if np.any(np.isclose(fy, 0.0, atol=1e-12)) else None
        if ix0 is not None and iy0 is not None:
            norm = mtf2d[iy0, ix0] if mtf2d[iy0, ix0] != 0 else mtf2d.max()
        else:
            norm = mtf2d.max() if mtf2d.max() != 0 else 1.0
        mtf2d = mtf2d / norm

        if has_draw:
            """Plot 2D MTF as image with fx horizontal axis (cycles/unit) and fy vertical."""
            extent = (fx[0] * 1000, fx[-1] * 1000, fy[0] * 1000, fy[-1] * 1000)
            plt.figure(figsize=(6, 5))
            plt.imshow(mtf2d, origin="lower", extent=extent, aspect="equal", cmap="hot", vmin=0, vmax=1)
            plt.xlabel("fx (cycles / mm)")
            plt.ylabel("fy (cycles / mm)")
            plt.title("MTF")

        return mtf2d

    def MTF_profile(
        self,
        fx: np.ndarray,
        fy: np.ndarray,
        angle: float = 0.0,
        length: float | None = None,
        npixels: int = 1024,
        incoherent: bool = False,
        has_draw: bool | list = False,
        mtf_ideal: Tuple[np.ndarray, np.ndarray] = None,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """MTF profile at a given angle.

        Args:
            fx (np.ndarray): Frequency coordinates in x (cycles/mm).
            fy (np.ndarray): Frequency coordinates in y (cycles/mm).
            angle (float, optional): Angle in radians for the profile direction. Defaults to 0.0.
            length (float | None, optional): Maximum frequency of the profile, from -length to length, in cycles/mm.
                If None, up to the border of fx and fy. Out of fx and fy the MTF is nan. Defaults to None.
            npixels (int, optional): Number of pixels in the profile. Defaults to 1024.
            incoherent (bool, optional): Whether to compute incoherent MTF. Defaults to False.
            has_draw (bool | list, optional): Whether to plot the profile. Defaults to False.
            mtf_ideal (Tuple[np.ndarray, np.ndarray], optional): Ideal MTF for comparison. Defaults to None.
        Returns:
            Tuple[np.ndarray, np.ndarray]: Frequencies and MTF profile values.
                freqs_profile (np.ndarray): 1D array of spatial frequencies along the profile (cycles/mm).
                mtf_profile (np.ndarray): 1D array of MTF values along the profile (0 to 1).

        """

        from diffractio.diffractio import Diffractio

        mtf2d = self.MTF(fx, fy, incoherent=incoherent, has_draw=False)

        u_mtf = Diffractio("scalar", "field", x=fx, y=fy, wavelength=self.wavelength)
        u_mtf.u = mtf2d

        if length is None:
            # up to the border of the frequencies, in the direction of the profile. B224
            cos, sin = np.abs(np.cos(angle)), np.abs(np.sin(angle))
            length = min(np.abs(fx).max() / max(cos, 1e-12), np.abs(fy).max() / max(sin, 1e-12))
        length = length * 2

        x_coords, y_coords, freqs_profile, mtf_profile = u_mtf.profile_angle(
            r0=(0, 0), angle=angle, kind="amplitude", length=length, npixels=npixels, has_draw=False
        )

        if has_draw:
            plt.figure()
            plt.plot(freqs_profile, mtf_profile, "r", label="MTF profile")
            if mtf_ideal is not None:
                freqs_ideal, mtf_ideal_vals = mtf_ideal
                plt.plot(freqs_ideal, mtf_ideal_vals, "k--", label="MTF ideal")
            plt.xlabel("Frequency (cycles/mm)")
            plt.ylabel("MTF")
            plt.title("1D MTF Profiles")
            plt.xlim(0, freqs_profile.max())
            plt.ylim(-0.01, 1.01)
            plt.grid()
            plt.legend()

        return freqs_profile, mtf_profile

    def MTF_radial(
        self,
        fx: np.ndarray,
        fy: np.ndarray,
        incoherent: bool = False,
        has_draw: bool | list = False,
        mtf_ideal: Tuple[np.ndarray, np.ndarray] = None,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """Calculates the radial average of the Modulation Transfer Function (MTF) from a 2D MTF.

        Args:
            fx (np.ndarray): 1D array of spatial frequencies in the x-direction (cycles/mm).
            fy (np.ndarray): 1D array of spatial frequencies in the y-direction (cycles/mm).
            incoherent (bool, optional): If True, calculates the incoherent MTF. Defaults to False.
            has_draw (bool | list, optional): If True, plots the radial average MTF. Defaults to False.
            mtf_ideal (Tuple[np.ndarray, np.ndarray], optional): Tuple containing ideal MTF frequencies and values for comparison. Defaults to None.

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing:
                - frad (np.ndarray): 1D array of radial spatial frequencies (cycles/mm).
                - mtf_rad (np.ndarray): 1D array of radial average MTF values

        """

        mtf2d = self.MTF(fx, fy, incoherent=incoherent, has_draw=False)

        # find central indices (closest to zero freq) if 0 included; else central index
        ix0 = np.argmin(np.abs(fx - 0.0)) if np.any(np.isclose(fx, 0.0, atol=1e-12)) else fx.size // 2
        iy0 = np.argmin(np.abs(fy - 0.0)) if np.any(np.isclose(fy, 0.0, atol=1e-12)) else fy.size // 2
        horiz = mtf2d[iy0, :]  # MTF vs fx at fy ~ 0
        vert = mtf2d[:, ix0]  # MTF vs fy at fx ~ 0

        # radial average
        FX, FY = np.meshgrid(fx, fy)
        FR = np.sqrt(FX**2 + FY**2)
        fr_flat = FR.ravel()
        mtf_flat = mtf2d.ravel()
        fmax = fr_flat.max()
        nbins = max(200, int(min(fx.size, fy.size)))
        bins = np.linspace(0, fmax, nbins + 1)
        frad = 0.5 * (bins[:-1] + bins[1:])
        mtf_rad = np.empty(nbins)
        for i in range(nbins):
            sel = (fr_flat >= bins[i]) & (fr_flat < bins[i + 1])
            if np.any(sel):
                mtf_rad[i] = mtf_flat[sel].mean()
            else:
                mtf_rad[i] = np.nan

        # rings without frequencies: interpolated from the others. B223
        empty = np.isnan(mtf_rad)
        mtf_rad[empty] = np.interp(frad[empty], frad[~empty], mtf_rad[~empty])

        if has_draw:
            plt.figure()
            plt.plot(frad, mtf_rad, "b-", label="radial average")
            if mtf_ideal is not None:
                freqs_ideal, mtf_ideal_vals = mtf_ideal
                plt.plot(freqs_ideal, mtf_ideal_vals, "k--", label="MTF ideal")
            plt.xlabel("Spatial Frequency (cycles/mm)")
            plt.ylabel("Radial Average MTF")
            plt.xlim(0, frad[-1])
            plt.ylim(-0.01, 1.01)
            plt.grid()
            plt.legend()

        return (frad, mtf_rad)

    def MTF_profiles(
        self,
        fx: np.ndarray,
        fy: np.ndarray,
        angles: list | np.ndarray,
        length: float | None = None,
        npixels: int = 1024,
        incoherent: bool = False,
        has_draw: bool | list = False,
        mtf_ideal: Tuple[np.ndarray, np.ndarray] = None,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        """Return central horizontal and vertical cuts through the 2D MTF and a radial average.

        Args:
            fx (np.ndarray): 1D array of spatial frequencies in x (cycles/mm).
            fy (np.ndarray): 1D array of spatial frequencies in y (cycles/mm).
            angles (list | np.ndarray): List or array of angles (in radians) at which to compute MTF profiles.
            length (float | None, optional): Maximum frequency of the profiles, from -length to length, in cycles/mm.
                If None, up to the border of fx and fy. Out of fx and fy the MTF is nan. Defaults to None.
            npixels (int, optional): Number of pixels in the profile. Defaults to 1024.
            incoherent (bool, optional): Whether to compute incoherent MTF. Defaults to False.
            has_draw (bool | list, optional): Whether to plot the MTF profiles. Defaults to False.
            mtf_ideal (Tuple[np.ndarray, np.ndarray], optional): Tuple of (frequencies, MTF values) for ideal MTF to plot for comparison. Defaults to None.

        Returns:
            Tuple[np.ndarray, np.ndarray]: 2D arrays of frequencies and MTF profiles for each angle.
                all_freqs (np.ndarray): 2D array where each row corresponds to frequencies for a profile at a given angle.
                all_mtf_profiles (np.ndarray): 2D array where each row corresponds to MTF values for a profile at a given angle.
        """

        for i, angle in enumerate(angles):
            freqs_profile, mtf_profile = self.MTF_profile(
                fx,
                fy,
                angle=angle,
                length=length,
                npixels=npixels,
                incoherent=incoherent,
                has_draw=False,
                mtf_ideal=mtf_ideal,
            )
            if i == 0:
                all_freqs = freqs_profile
                all_mtf_profiles = mtf_profile[np.newaxis, :]
            else:
                all_freqs = np.vstack((all_freqs, freqs_profile[np.newaxis, :]))
                all_mtf_profiles = np.vstack((all_mtf_profiles, mtf_profile[np.newaxis, :]))

        if has_draw:
            plt.figure()
            for i, angle in enumerate(angles):
                plt.plot(all_freqs[i, :], all_mtf_profiles[i, :], label=f"{angle / degrees:2.2f} $^o$")
            if mtf_ideal is not None:
                freqs_ideal, mtf_ideal_vals = mtf_ideal
                plt.plot(freqs_ideal, mtf_ideal_vals, "k--", label="MTF ideal")
            plt.xlabel("Frequency (cycles/mm)")
            plt.ylabel("MTF")
            plt.title("1D MTF Profiles at Different Angles")
            plt.xlim(0, all_freqs.max())
            plt.ylim(-0.01, 1.01)
            plt.grid()
            plt.legend(title="angle")

        return all_freqs, all_mtf_profiles

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def beam_width_4s(self, has_draw: bool = True, verbose: bool = False):
        """Returns the beam width parameters according to ISO11146.

        Args:
            has_draw (bool): If True, it draws
            verbose (bool): If True, it prints data

        Returns:
            (float): dx width x
            (float): dy width y
            (float): principal_axis, angle
            (str): (x_mean, y_mean, x2_mean, y2_mean, xy_mean), Moments

        References:

            * https://en.wikipedia.org/wiki/Beam_diameter
            * http://www.auniontech.com/ueditor/file/20170921/1505982360689799.pdf
        """

        dx, dy, principal_axis, (x_mean, y_mean, x2_mean, y2_mean, xy_mean) = beam_width_2D(
            self.x, self.y, np.abs(self.u) ** 2, has_draw=False
        )

        if has_draw is True:
            from matplotlib.patches import Ellipse

            self.draw()
            # principal_axis is the direction of the largest width. B225
            major, minor, angle = max(dx, dy), min(dx, dy), principal_axis / degrees
            ellipse = Ellipse(xy=(x_mean, y_mean), width=major, height=minor, angle=angle)
            ellipse2 = Ellipse(xy=(x_mean, y_mean), width=major / 2, height=minor / 2, angle=angle)
            ellipse3 = Ellipse(xy=(x_mean, y_mean), width=major / 4, height=minor / 4, angle=angle)

            ax = plt.gca()
            ax.add_artist(ellipse)
            ellipse.set_clip_box(ax.bbox)
            ellipse.set_facecolor("none")
            ellipse.set_alpha(0.75)
            ellipse.set_edgecolor("yellow")
            ellipse.set_linewidth(1.5)

            ax.add_artist(ellipse2)
            ellipse2.set_clip_box(ax.bbox)
            ellipse2.set_facecolor("none")
            ellipse2.set_alpha(0.75)
            ellipse2.set_edgecolor("red")
            ellipse2.set_linewidth(1.5)

            ax.add_artist(ellipse3)
            ellipse3.set_clip_box(ax.bbox)
            ellipse3.set_facecolor("none")
            ellipse3.set_alpha(0.75)
            ellipse3.set_edgecolor("black")
            ellipse3.set_linewidth(1.5)

            x0 = self.x[0]
            y0 = self.y[0]
            plt.plot(x0, y0, "yellow", label=r"4$\sigma$")
            plt.plot(x0, y0, "red", label=r"2$\sigma$")
            plt.plot(x0, y0, "black", label=r"1$\sigma$")
            plt.legend()

        if verbose is True:
            print(f"Beam waist (1s): dx = {dx / um:.2f} um, dy = {dy / um:.2f} um")
            print(f"Principal axis angle: {principal_axis / degrees:.2f} degrees")
            print(f"x_mean = {x_mean:2.3f} um, y_mean = {y_mean:2.3f} um")
            print(
                f"x2_mean = {x2_mean:2.3f} um^2, y2_mean = {y2_mean:2.3f} um^2, xy_mean = {xy_mean:2.3f} um^2"
            )

        return dx, dy, principal_axis, (x_mean, y_mean, x2_mean, y2_mean, xy_mean)

    @check_none("u", raise_exception=bool_raise_exception)
    def intensity(self):
        """Returns intensity."""

        intensity = np.abs(self.u) ** 2
        return intensity

    @check_none("u", raise_exception=bool_raise_exception)
    def average_intensity(self, verbose: bool = False):
        """Returns average intensity as: (np.abs(self.u)**2).sum() / num_data.

        Args:
            verbose(bool): If True prints data.
        """

        average_intensity = (np.abs(self.u) ** 2).mean()
        if verbose is True:
            print(f"average intensity={average_intensity} W/m")

        return average_intensity

    @check_none("u", raise_exception=bool_raise_exception)
    def send_image_screen(self, id_screen: int, kind: str = "amplitude"):
        """Takes the images and sends the images to a screen in full size.

        Args:
            id_screen(hdl): handle to screen
            kind('str'): 'amplitude', 'intensity', 'phase'
        """
        screeninfo = import_optional("screeninfo", "slm")
        cv2 = import_optional("cv2", "slm")
        if sys.platform.startswith("linux"):
            # cv2 and PySide6 bring their own Qt: use the plugins of PySide6 if it is installed.
            try:
                from PySide6.QtCore import QLibraryInfo

                os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
                os.environ.pop("QT_QPA_FONTDIR", None)
            except ImportError:
                pass

        amplitude, intensity, phase = field_parameters(self.u)

        if kind == "amplitude":
            image = amplitude
        elif kind == "intensity":
            image = intensity
        elif kind == "phase":
            phase = (phase + np.pi) % (2 * np.pi) - np.pi

            image = phase + np.pi
            image[0, 0] = 0
            image[0, 1] = 2 * np.pi
            image = image / (2 * np.pi)

        print(f"send_image_screen: max={image.max()}. min={image.min()}")

        screen = screeninfo.get_monitors()[id_screen]
        window_name = "projector"
        cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
        cv2.moveWindow(window_name, screen.x - 1, screen.y - 1)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(window_name, image)
        cv2.waitKey()
        cv2.destroyAllWindows()

    @check_none("u", raise_exception=bool_raise_exception)
    def get_amplitude(self, matrix: bool = False, new_field: bool = False):
        """Gets the amplitude of the field.

        Args:
            matrix (bool): if True numpy.matrix is returned
            new_field (bool): if True it returns a new Scalar_field_XY

        Returns:
            if New_field is True: Scalar_field_X
            if matrix is True: numpy.np.array
        """
        amplitude = abs(self.u)

        if matrix is True:
            return amplitude

        if new_field is True:
            u_out = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
            u_out.u = amplitude
            return u_out

        else:
            self.u = amplitude

    @check_none("u", raise_exception=bool_raise_exception)
    def get_phase(self, matrix: bool = False, new_field: bool = False):
        """Gets the phase of the field.

        Args:
            matrix(bool): if True numpy.matrix is returned
            new_field(bool): if True it returns a new Scalar_field_XY

        Returns:
            if New_field is True: Scalar_field_X.
            if Matrix is True: numpy.np.array.
        """
        phase = np.exp(1j * np.angle(self.u))

        if matrix is True:
            return phase

        if new_field is True:
            u_out = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
            u_out.u = phase
            return u_out

        else:
            self.u = phase

    @check_none("u", raise_exception=bool_raise_exception)
    def remove_phase(self, sign: bool = False, matrix: bool = False, new_field: bool = False):
        """Removes the phase of the field. Amplitude is kept.

        Args:
            sign (bool): If True, sign is kept, else, it is removed
            matrix (bool): if True numpy.matrix is returned
            new_field (bool): if True it returns a new Scalar_field_XY

        Returns:
            if New_field is True: Scalar_field_X.
            if Matrix is True: numpy.np.array.
        """

        amplitude = np.abs(self.u)
        phase = np.angle(self.u)

        if sign is False:
            only_amplitude = amplitude
        elif sign is True:
            only_amplitude = np.sign(phase) * amplitude

        if matrix is True:
            return only_amplitude

        if new_field is True:
            u_out = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
            u_out.u = only_amplitude
            return u_out

        else:
            self.u = only_amplitude

    @check_none("u", raise_exception=bool_raise_exception)
    def binarize(
        self,
        kind: str = "amplitude",
        bin_level: float | None = None,
        level0: float | None = None,
        level1: float | None = None,
        new_field: bool = False,
        matrix: bool = False,
    ):
        """Changes the number of points in field, maintaining the area.

        Args:
            kind (str): 'amplitude' or 'phase'
            bin_level (float): value of cut. If None, the cut is in the mean value
            level0 (float): minimum value. If None, minimum value of field
            level1 (float): maximum value. If None, maximum value of field
            new_field (bool): if True returns new field
            matrix (bool): if True it returns a matrix

        Returns:
            Scalar_field_XY: if new_field is True returns Scalar_field_XY
        """

        amplitude = self.get_amplitude(matrix=True, new_field=False)
        phase = self.get_phase(matrix=True, new_field=False)

        if kind == "amplitude":
            amplitude_binarized = amplitude
            maximum = amplitude.max()
            minimum = amplitude.min()
            if bin_level is None:
                bin_level = (maximum + minimum) / 2
            if level0 is None:
                level0 = minimum
            if level1 is None:
                level1 = maximum

            amplitude_binarized[amplitude <= bin_level] = level0
            amplitude_binarized[amplitude > bin_level] = level1
            u_binarized = amplitude_binarized * phase

        if kind == "phase":
            phase_binarized = phase
            maximum = phase.max()
            minimum = phase.min()
            if bin_level is None:
                bin_level = (maximum + minimum) / 2
            if level0 is None:
                level0 = minimum
            if level1 is None:
                level1 = maximum

            phase_binarized[phase <= bin_level] = level0
            phase_binarized[phase > bin_level] = level1
            u_binarized = amplitude * phase_binarized

        if new_field is False and matrix is False:
            self.u = u_binarized
            return self.u

        if new_field is False and matrix is True:
            return u_binarized

        if new_field is True:
            cn = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
            cn.u = u_binarized
            return cn

    @check_none("u", raise_exception=bool_raise_exception)
    def discretize(
        self,
        kind: str = "amplitude",
        num_levels: int = 2,
        factor: float = 1,
        phase_initial: float = 0,
        new_field: bool = True,
        matrix: bool = False,
    ):
        """Discretize in a number of levels equal to num_levels.

        Args:
            kind (str): "amplitude" or "phase"
            num_levels (int): number of levels for the discretization
            factor (float): from the level, how area is binarized. if 1 everything is binarized,
            phase_initial (float): phase added before discretizing the phase (radians)
            new_field (bool): if True returns new field
            matrix (bool): if True it returns a matrix

        Returns:
            Scalar_field_XY: if new_field is True returns Scalar_field_XY
        """

        if kind == "amplitude":
            heights = np.linspace(0, 1, num_levels)
            posX = 256 / num_levels

            amplitude = self.get_amplitude(matrix=True, new_field=False)
            phase = self.get_phase(matrix=True, new_field=False)
            discretized_image = amplitude

            dist = factor * posX

            for i in range(num_levels):
                center = posX / 2 + i * posX
                above_min = amplitude * 256 > center - dist / 2
                below_max = amplitude * 256 <= center + dist / 2
                Trues = above_min * below_max
                discretized_image[Trues] = center / 256

            u_binarized = discretized_image * phase

        if kind == "phase":
            ang = np.angle(self.get_phase(matrix=True, new_field=False)) + phase_initial + np.pi
            ang = ang % (2 * np.pi)
            amplitude = self.get_amplitude(matrix=True, new_field=False)

            heights = np.linspace(0, 2 * np.pi, num_levels + 1)

            dist = factor * (heights[1] - heights[0])

            discretized_image = np.exp(1j * ang)

            for i in range(num_levels + 1):
                center = heights[i]
                above_min = ang > (center - dist / 2)
                below_max = ang <= (center + dist / 2)
                Trues = above_min * below_max
                discretized_image[Trues] = np.exp(1j * center)  # - np.pi

            Trues = ang > (center + dist / 2)
            discretized_image[Trues] = np.exp(1j * heights[0])  # - np.pi

            phase = np.angle(discretized_image) / np.pi
            phase[phase == 1] = -1
            phase = phase - phase.min()
            discretized_image = np.exp(1j * np.pi * phase)

            u_binarized = amplitude * discretized_image

        if new_field is False and matrix is False:
            self.u = u_binarized
            return

        if new_field is True:
            cn = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
            cn.u = u_binarized
            return cn

        if matrix is True:
            return u_binarized

    @check_none("u", raise_exception=bool_raise_exception)
    def normalize(self, kind="amplitude", new_field: bool = False):
        """Normalizes the field so that intensity.max()=1.

        Args:
            kind (str): 'amplitude', or 'intensity'
            new_field (bool): If False the computation goes to self.u. If True a new instance is produced

        Returns
            u (numpy.array): normalized optical field
        """
        return normalize_field(self, kind, new_field)

    @check_none("x", "y", "n")
    def surface_detection(self, mode: int = 1, min_incr: float = 0.01, has_draw: bool = False):
        """Detects the points where the refractive index changes (surfaces of the optical elements).

        It uses utils_optics.detect_surfaces. The points are stored in self.borders.

        Args:
            mode (int): 1 - numpy.diff: a point at each step of ``|n|``, along each axis, at the midpoint
                between the two pixels. 0 - numpy.gradient: pixels where ``|gradient of |n||`` > min_incr.
            min_incr (float): minimum change of ``|n|`` between neighbour pixels.
            has_draw (bool): If True, it draws the points.

        Returns:
            (np.array): (x, y) of the points.
        """
        y_points, x_points = detect_surfaces(self.n, (self.y, self.x), mode, min_incr)  # n has axes (y, x)
        self.borders = np.array((x_points, y_points))

        if has_draw:
            plt.figure()
            plt.plot(x_points, y_points, "k.", ms=1)
            plt.xlabel(r"x ($\mu$m)")
            plt.ylabel(r"y ($\mu$m)")

        return self.borders

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def get_RS_minimum_z(self, n: float | None = None, quality: float = 1.0, verbose=True):
        """Smallest distance z at which RS has the sampling quality given (see RS_quality): RS warns at smaller z.

        Args:
            n (float | None): refractive index of the surrounding medium. If None, self.n_background.
            quality (float, optional): quality. Defaults to 1.
            verbose (bool, optional): prints info. Defaults to True.

        Returns:
            z_min (float): smallest z with quality >= quality (0 if any z).
        """

        if n is None:
            n = self.n_background

        # the output window is the input window, as in RS
        rho_max = np.hypot(self.x[-1] - self.x[0], self.y[-1] - self.y[0])
        dx = max(self.x[1] - self.x[0], self.y[1] - self.y[0])
        z_min = RS_minimum_z(rho_max, self.wavelength / n, dx, quality)

        if verbose:
            if z_min > 1000:
                print(f"z min = {z_min / mm:2.2f} mm")
            else:
                print(f"z min = {z_min:2.2f} um")

        return z_min

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: Draw_XY_Options = "intensity",
        logarithm: float = 0.0,
        normalize: bool = False,
        title: str = "",
        filename: str = "",
        colorbar: bool | str | None = None,
        colormap_kind: str = "",
        reduce_matrix: str = "standard",
        percentage_intensity: float | None = None,
        has_colorbar: str | None = None,
        **kwargs,
    ):
        """Draws  XY field.

        Args:
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase', ' 'field', 'real_field', 'refractive_index'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
            filename (str): if not '' stores drawing in file,
            colorbar (bool, str or None): None: the default of the drawing (without colorbar, except kind
                'field', with a horizontal colorbar under each image); False: without colorbar; True: the usual
                orientation (vertical, horizontal for 'field'); 'vertical' or 'horizontal'.
            has_colorbar: deprecated name of colorbar (removed in 2.2).
            percentage_intensity (None or number): If None it takes from CONF_DRAWING['percentage_intensity'], else uses this value
            reduce_matrix (str): 'standard'
            **kwargs: options of the drawing, e.g. scale (str): aspect of the axes, 'scaled' (default), 'auto',
                'equal'... (B179)
        """

        if is_empty(reduce_matrix):
            pass
        else:
            self.reduce_matrix = reduce_matrix

        # the same option in all the drawings (B153): before, has_colorbar=True drew nothing
        usual = "horizontal" if kind == "field" else "vertical"
        if colorbar is None and has_colorbar is None:
            orientation = usual if kind == "field" else None
        else:
            orientation = colorbar_option(colorbar, usual, "Scalar_field_XY.draw", has_colorbar=has_colorbar)

        if kind == "intensity":
            id_fig, IDax, IDimage = self.__draw_intensity__(
                logarithm, normalize, title, colormap_kind, **kwargs
            )
        elif kind == "amplitude":
            id_fig, IDax, IDimage = self.__draw_amplitude__(
                logarithm, normalize, title, colormap_kind, **kwargs
            )
        elif kind == "phase":
            id_fig, IDax, IDimage = self.__draw_phase__(title, colormap_kind, percentage_intensity, **kwargs)
        elif kind == "field":
            id_fig = self.__draw_field__(
                logarithm, normalize, title, colormap_kind, percentage_intensity, orientation, **kwargs
            )
            IDax = None
            IDimage = None
        elif kind == "real_field":
            id_fig, IDax, IDimage = self.__draw_real_field__(logarithm, normalize, title, **kwargs)

        elif kind == "refractive_index":
            id_fig, IDax, IDimage = self.__draw_refractive_index__(title, **kwargs)
        else:
            raise ValueError(f"draw: kind must be 'intensity', 'amplitude', 'phase', 'field', 'real_field' or 'refractive_index', not {kind!r}")

        if orientation is not None and kind != "field":  # 'field' draws its own colorbars
            plt.colorbar(orientation=orientation, shrink=0.5)

        tight_layout()  # not in the figures with layout 'compressed' (B180)
        if filename != "":
            plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.05)

        return id_fig, IDax, IDimage

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def __draw_intensity__(
        self,
        logarithm: float = 0.0,
        normalize="maximum",
        title: str = "",
        colormap_kind: str = "",
        **kwargs,
    ):
        """Draws intensity  XY field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
        """

        amplitude, intensity, phase = field_parameters(self.u, has_amplitude_sign=True)
        if colormap_kind in ["", None, []]:
            colormap_kind = self.CONF_DRAWING["color_intensity"]
        intensity = normalize_draw(intensity, logarithm, normalize)
        id_fig, IDax, IDimage = draw2D(
            intensity,
            self.x,
            self.y,
            xlabel=r"$x  (\mu m)$",
            ylabel=r"$y  (\mu m)$",
            title=title,
            color=colormap_kind,
            reduce_matrix=self.reduce_matrix,
            **kwargs,
        )
        plt.tight_layout()

        # if self.type == 'Scalar_mask_XY':
        #     plt.clim(0, 1)

        return id_fig, IDax, IDimage

    def __draw_amplitude__(
        self,
        logarithm: float = 0.0,
        normalize="maximum",
        title="intensity",
        colormap_kind: str = "",
        **kwargs,
    ):
        """Draws amplitude  XY field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
        """

        amplitude, intensity, phase = field_parameters(self.u, has_amplitude_sign=True)
        amplitude = normalize_draw(amplitude, logarithm, normalize)
        max_amplitude = np.abs(amplitude).max()
        if colormap_kind in ["", None, []]:
            colormap_kind = self.CONF_DRAWING["color_amplitude"]
        id_fig, IDax, IDimage = draw2D(
            amplitude,
            self.x,
            self.y,
            xlabel=r"$x  (\mu m)$",
            ylabel=r"$y  (\mu m)$",
            title=title,
            color=colormap_kind,
            reduce_matrix=self.reduce_matrix,
            **kwargs,
        )
        plt.clim(-max_amplitude, max_amplitude)

        return id_fig, IDax, IDimage

    def __draw_phase__(
        self, title: str = r"phase/np.pi", colormap_kind: str = "", percentage_intensity: float | None = None, **kwargs
    ):
        """Draws phase of  XY field

        Args:
            title (str): title for the drawing
        """

        amplitude, intensity, phase = field_parameters(self.u, has_amplitude_sign=True)
        phase[phase == 1] = -1
        phase = phase / degrees

        if percentage_intensity is None:
            percentage_intensity = CONF_DRAWING["percentage_intensity"]

        phase[intensity < percentage_intensity * (intensity.max())] = np.nan  # no light: gray

        colormap_kind = phase_colormap(colormap_kind)

        id_fig, IDax, IDimage = draw2D(
            phase,
            self.x,
            self.y,
            xlabel=r"$x  (\mu m)$",
            ylabel=r"$y  (\mu m)$",
            title=title,
            color=colormap_kind,
            reduce_matrix=self.reduce_matrix,
            **kwargs,
        )  # seismic gist_heat
        plt.clim(vmin=-180, vmax=180)

        return id_fig, IDax, IDimage

    def __draw_field__(
        self,
        logarithm: float = 0.0,
        normalize: str = "maximum",
        title: str = "",
        colormap_kind: str = "",
        percentage_intensity: float = 0.0,
        orientation: str | None = "horizontal",
        scale: str = "scaled",
        **kwargs,
    ):
        """Draws field  XY field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize(str):  False, 'maximum', 'area', 'intensity'
            title(str): title for the drawing
            orientation (str | None): orientation of the colorbars ('horizontal', 'vertical'); None: without
            scale (str): aspect of the axes: 'scaled' (default), 'auto', 'equal'... (before, always 'scaled', B179)
        """

        amplitude, intensity, phase = field_parameters(self.u, has_amplitude_sign=True)
        intensity = reduce_matrix_size(self.reduce_matrix, self.x, self.y, intensity)
        phase = reduce_matrix_size(self.reduce_matrix, self.x, self.y, phase)

        if percentage_intensity is None:
            percentage_intensity = CONF_DRAWING["percentage_intensity"]

        phase[intensity < percentage_intensity * (intensity.max())] = np.nan  # no light: gray

        xsize, ysize = rcParams["figure.figsize"]

        # horizontal colorbars: layout 'compressed', the images and their colorbars together (B180)
        compressed = orientation == "horizontal"
        pad = 0.03 if compressed else 0.1
        plt.figure(layout="compressed" if compressed else None)
        plt.suptitle(title)
        extension = [self.x[0], self.x[-1], self.y[0], self.y[-1]]

        intensity = normalize_draw(intensity, logarithm, normalize)

        plt.subplot(1, 2, 1)

        h1 = plt.imshow(intensity, interpolation="bilinear", aspect="auto", origin="lower", extent=extension)
        plt.xlabel(r"$x  (\mu m)$")
        plt.ylabel(r"$y  (\mu m)$")
        if orientation is not None:
            plt.colorbar(orientation=orientation, shrink=0.66, pad=pad)

        set_scale(plt.gca(), scale)
        plt.axis(extension)
        plt.title("intensity")
        h1.set_cmap(self.CONF_DRAWING["color_intensity"] if colormap_kind in ("", None) else colormap_kind)
        # if self.type == 'Scalar_mask_XY':
        #     plt.clim(0, 1)

        plt.subplot(1, 2, 2)
        phase = phase / degrees

        # the phase is not drawn where there is no field
        h2 = plt.imshow(phase, interpolation="bilinear", aspect="auto", origin="lower", extent=extension)
        plt.xlabel(r"$x  (\mu m)$")
        plt.ylabel(r"$y  (\mu m)$")
        if orientation is not None:
            plt.colorbar(orientation=orientation, shrink=0.66, pad=pad)

        set_scale(plt.gca(), scale)
        plt.axis(extension)
        plt.title("phase")
        plt.clim(-180, 180)
        h2.set_cmap(phase_colormap(self.CONF_DRAWING["color_phase"]))
        if not compressed:
            plt.subplots_adjust(0.01, 0.01, 0.99, 0.95, 0.35, 0.35)
        return (h1, h2)

    def __draw_real_field__(
        self,
        logarithm: float = 0.0,
        normalize: str = "maximum",
        title: str = "",
        colormap_kind: str = "",
        percentage_intensity: float | None = None,
        **kwargs,
    ):
        """Draws np.real field  XY field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize(str):  False, 'maximum', 'area', 'intensity'
            title(str): title for the drawing
        """
        if percentage_intensity is None:
            percentage_intensity = CONF_DRAWING["percentage_intensity"]

        rf = np.real(self.u).copy()  # np.real gives a view: without copy the field is modified. B230
        intensity = np.abs(self.u) ** 2
        rf[intensity < percentage_intensity * (intensity.max())] = 0

        if colormap_kind in ["", None, []]:
            colormap_kind = self.CONF_DRAWING["color_real"]

        id_fig, IDax, IDimage = draw2D(
            rf,
            self.x,
            self.y,
            xlabel=r"$x  (\mu m)$",
            ylabel=r"$y  (\mu m)$",
            title=title,
            color=colormap_kind,
            reduce_matrix=self.reduce_matrix,
            **kwargs,
        )

        return id_fig, IDax, IDimage

    @check_none("x", "y", "n", raise_exception=bool_raise_exception)
    def __draw_refractive_index__(
        self, title: str = "", colormap_kind: str = "", **kwargs
    ):
        """Draws refractive index, normally coming from  XYZ field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
        """

        if colormap_kind in ["", None, []]:
            colormap_kind = self.CONF_DRAWING["color_n"]
        id_fig, IDax, IDimage = draw2D(
            np.abs(self.n),
            self.x,
            self.y,
            xlabel=r"$x  (\mu m)$",
            ylabel=r"$y  (\mu m)$",
            title=title,
            color=colormap_kind,
            reduce_matrix=self.reduce_matrix,
            **kwargs,
        )
        plt.tight_layout()

        # if self.type == 'Scalar_mask_XY':
        #     plt.clim(0, 1)

        return id_fig, IDax, IDimage

    def video(
        self,
        kind: str,
        zs: NDArrayFloat,
        logarithm: float = 0.0,
        normalize: bool = False,
        time_video: float = 10 * seconds,
        frames_reduction: int = 1,
        filename: str = "video.avi",
        dpi: int = 100,
    ):
        """Makes a video

        Args:
            kind(str): 'intensity', 'phase', 'amplitude'
            filename (str): .webm (plays also in VS Code), .mp4, .avi or .gif (see utils_drawing.video_writer)
        """

        fig = plt.figure()
        ax = fig.add_subplot(111, autoscale_on=False)
        ax.grid()
        plt.xlim(self.x[0], self.x[-1])
        plt.ylim(self.y[0], self.y[-1])

        def animate(i):
            t2 = self.RS(z=zs[i], new_field=True)

            image = reduce_matrix_size(self.reduce_matrix, self.x, self.y, t2.u)

            I_drawing = prepare_drawing(image, kind, logarithm, normalize)
            ax.imshow(I_drawing)
            ax.set_title(rf"$z = {zs[i]:2.0f} \mu m$")
            return i

        ani = animation.FuncAnimation(fig, animate, list(range(0, len(zs), frames_reduction)), interval=25, blit=False)

        fps = max(1, int(len(zs) / (time_video * frames_reduction)))

        ani.save(filename, writer=video_writer(filename, fps), dpi=dpi)


def RS_planes(U_fft, xext: NDArrayFloat, yext: NDArrayFloat, zs, wavelength: float, n: float, kind: str, bk):
    """Rayleigh-Sommerfeld propagation of one field to several planes z, computed together.

    Linear convolution with FFT (Shen and Wang 2006): the field and the kernel are padded with zeros to the
    size of U_fft, at least (2 ny - 1, 2 nx - 1), so that the convolution does not wrap around.
    Used by Scalar_field_XY.RS (one plane) and Scalar_field_XYZ.RS (several planes).

    Args:
        U_fft (array): FFT of the field padded with zeros (Scalar_field_XY.RS_fft_shape), in the device.
        xext (np.array): x - varsigma for all the pairs of points, 2 nx - 1 values (Shen 2006, Eq. 13).
        yext (np.array): y - eta for all the pairs of points, 2 ny - 1 values (Shen 2006, Eq. 14).
        zs (list or np.array): distances, all positive (kernelRS) or all negative or 0 (kernelRSinverse).
        wavelength (float): wavelength in vacuum.
        n (float): refractive index of the medium.
        kind (str): 'z', 'x', 'y' or '0': kernel (see kernelRS).
        bk (Backend): device of the computation (diffractio.backend.get_backend).

    Returns:
        array in the device, shape (len(zs), ny, nx): the field at each plane.
    """
    xp = bk.xp
    ny, nx = (len(yext) + 1) // 2, (len(xext) + 1) // 2
    dx, dy = xext[1] - xext[0], yext[1] - yext[0]
    shape = U_fft.shape

    # a row of x, a column of y and a stack of z: the kernel is built by broadcasting, without meshgrid
    # in single precision (backend.precision) the coordinates and the kernel are float32 and complex64;
    # z stays in float64 (one number per plane), for the phase k z
    X = bk.real(xext)[None, None, :]
    Y = bk.real(yext)[None, :, None]
    zs = np.asarray(zs, dtype=float)
    # at z = 0 the kernel 'z' is singular: it is a Dirac delta (B235)
    in_plane = np.flatnonzero(zs == 0) if kind == "z" else []
    if len(in_plane) > 0:
        zs = np.where(zs == 0, -wavelength, zs)  # any distance: this kernel is not used
    Z = bk.asarray(zs)[:, None, None]
    if zs[0] > 0:
        kernel = kernelRS(X, Y, wavelength, Z, n, kind=kind, xp=xp)
    else:
        kernel = kernelRSinverse(X, Y, wavelength, Z, n, kind=kind, xp=xp)

    if len(in_plane) > 0:
        kernel[in_plane] = bk.real(delta_kernel(yext)[:, None] * delta_kernel(xext))

    # padded with zeros, and the FFTs computed on the same array: fewer large arrays at the same time
    H = xp.zeros((len(zs), *shape), dtype=complex_dtype())
    H[:, : 2 * ny - 1, : 2 * nx - 1] = kernel
    del kernel
    H = bk.fft2(H, overwrite_x=True)
    H *= U_fft
    H = bk.ifft2(H, overwrite_x=True)
    return H[:, ny - 1 : 2 * ny - 1, nx - 1 : 2 * nx - 1] * float(dx * dy)


def kernelRS(X: NDArrayFloat, Y: NDArrayFloat, wavelength: float, z: float, n: float = 1.0, kind: str = "z", xp=np):
    """Kernel for RS propagation.

    Args:
        X(numpy.np.array): positions x (a matrix, or a row that broadcasts with Y)
        Y(numpy.np.array): positions y (a matrix, or a column that broadcasts with X)
        wavelength(float): wavelength of incident fields
        z(float): distance for propagation (a number, or an array that broadcasts with X and Y)
        n(float): refractive index of background
        kind(str): 'z', 'x', 'y', '0': for simplifying vector propagation
        xp (module): numpy, or cupy to compute it on the GPU (X and Y must be cupy arrays)

    Returns:
        complex np.array: kernel
    """
    return _kernel_RS(X, Y, wavelength, z, n, kind, xp, sign=1)


def kernelRSinverse(
    X: NDArrayFloat, Y: NDArrayFloat, wavelength: float, z: float, n: float = 1.0, kind: str = "z", xp=np
):
    """Kernel for inverse RS propagation

    Args:
        X(numpy.np.array): positions x (a matrix, or a row that broadcasts with Y)
        Y(numpy.np.array): positions y (a matrix, or a column that broadcasts with X)
        wavelength(float): wavelength of incident fields
        z(float): distance for propagation (a number, or an array that broadcasts with X and Y)
        n(float): refractive index of background
        kind(str): 'z', 'x', 'y', '0': for simplifying vector propagation
        xp (module): numpy, or cupy to compute it on the GPU (X and Y must be cupy arrays)

    Returns:
        complex np.array: kernel
    """
    return _kernel_RS(X, Y, wavelength, z, n, kind, xp, sign=-1)


def CZT_planes(u, x, y, wavelength: float, zs, xs, ys, bk, check: bool = False):
    """Internal: CZT of the field u(x, y) to the planes zs and the positions xs, ys (see Scalar_field_XY.CZT).
    If check is True, it warns when the error of CZT in the plane with the smallest ``|z|`` is larger than 5 %
    (CZT_error).

    Returns:
        np.array of shape (len(zs), len(ys), len(xs)).
    """
    xp = bk.xp
    k = 2 * np.pi / wavelength
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    num_z, num_x, num_y = len(zs), len(xs), len(ys)

    # a row of x and a column of y, for the input and output planes: kernels by broadcasting
    U = bk.asarray(u)
    X_in, Y_in = bk.asarray(x)[None, None, :], bk.asarray(y)[None, :, None]
    X_out, Y_out = bk.asarray(xs)[None, None, :], bk.asarray(ys)[None, :, None]
    u_zs = np.zeros((num_z, num_y, num_x), dtype=complex)

    def compute(group):
        """CZT to the planes zs[group] (all with the same sign of z)."""
        Z = bk.asarray(zs[group])[:, None, None]
        sign = 1 if zs[group[0]] > 0 else -1
        S = U * _kernel_RS(X_in, Y_in, wavelength, Z, 1, "z", xp, sign)
        if small_angles[group[0]]:  # R = z: equispaced directions
            S = chirp_z_sum(S, x, xs, k / Z, bk, axis=-1)  # sum in x'
            S = chirp_z_sum(S, y, ys, k / Z, bk, axis=-2)  # sum in y'
        else:
            S = xp.stack([_sum_directions(S[i], x, y, zs[iz], xs, ys, k, bk) for i, iz in enumerate(group)])
        C = sign * 1j * wavelength * xp.abs(Z) * xp.exp(-1j * k * Z)
        S *= C * dx * dy * _kernel_RS(X_out, Y_out, wavelength, Z, 1, "z", xp, sign)
        u_zs[group] = bk.to_numpy(S)

    # largest difference between the phases k (x x' + y y') / R and k (x x' + y y') / z
    x_max, y_max = np.abs(xs).max(), np.abs(ys).max()
    distance = np.maximum(np.abs(zs), 1e-15)
    difference = 1 / distance - 1 / np.sqrt(x_max**2 + y_max**2 + distance**2)
    small_angles = k * (np.abs(x).max() * x_max + np.abs(y).max() * y_max) * difference < 1e-4
    small_angles |= zs == 0  # no direction

    # each plane needs about 4 arrays of the size of the FFTs
    size_x = fast_len(len(x) + num_x - 1)
    size_y = fast_len(len(y) + num_y - 1)
    num_planes = bk.group_size(4 * 16 * max(len(y), num_y) * max(size_x, size_y), num_z)
    near = np.array([_is_near(k, z, x, y, xs, ys, bk) for z in zs])
    for i in np.flatnonzero(near):
        u_zs[i] = bk.to_numpy(_sum_RS(U, x, y, wavelength, zs[i], xs, ys, bk))
    for same_sign in (zs > 0, zs <= 0):
        for same_method in (small_angles, ~small_angles):
            bk.compute_in_groups(compute, np.flatnonzero(same_sign & same_method & ~near), num_planes)

    if check is True:
        i = np.argmin(np.abs(zs))
        error = CZT_error(u, x, y, wavelength, zs[i], xs, ys, u_zs[i], bk)
        if error > 0.05:
            warn_user(
                f"CZT: error of {error:.0%} at z = {zs[i]:.4g} um (compared with RS at a few points): "
                "z is too short for the approximation of CZT. Use RS or a larger z."
            )
    bk.free_memory()
    return u_zs


def _is_near(k: float, z: float, x, y, xs, ys, bk) -> bool:
    """Internal: True if the plane z is too near for the approximation of CZT (error of the phase > 0.1 rad) and the
    sum of RS can be computed (the output window is not too large for the memory and the time)."""
    if z == 0 or czt_phase_error(k, z, x, xs, y, ys) < 0.1:
        return False
    num = ExactAxis(x, xs, z, 2 * np.pi / k).size * ExactAxis(y, ys, z, 2 * np.pi / k).size
    num_max = min(2**26, 20 * max(len(x) * len(y), len(xs) * len(ys), 2**16))
    return num <= num_max and (not bk.is_gpu or 6 * 16 * num < 0.7 * bk.available_memory())


def _sum_RS(U, x, y, wavelength: float, z: float, xs, ys, bk):
    """Internal: sum of RS at the output positions (xs, ys), without approximations (see utils_math.ExactAxis)."""
    axis_x, axis_y = ExactAxis(x, xs, z, wavelength), ExactAxis(y, ys, z, wavelength)
    X, Y = bk.asarray(axis_x.lags)[None, :], bk.asarray(axis_y.lags)[:, None]
    G = _kernel_RS(X, Y, wavelength, z, 1, "z", bk.xp, 1 if z > 0 else -1)
    G = G * bk.asarray(axis_x.taper)[None, :] * bk.asarray(axis_y.taper)[:, None]
    u = bk.xp.zeros(G.shape, dtype=complex)
    u[: len(y) * axis_y.factor : axis_y.factor, : len(x) * axis_x.factor : axis_x.factor] = U
    S = bk.fft2(u, overwrite_x=True) * bk.fft2(G, overwrite_x=True)
    del u, G
    S = axis_x.positions(S, bk, axis=-1)
    return axis_y.positions(S, bk, axis=-2) * (x[1] - x[0]) * (y[1] - y[0])


def _sum_directions(v, x, y, z: float, xs, ys, k: float, bk):
    r"""Internal: sum of CZT for each output position (x_out, y_out) of the plane z,

        S = sum_x' sum_y' v(x', y') exp(-i k (x' sx + y' sy)),    sx = sign(z) x_out / R,    sy = sign(z) y_out / R

    with R = sqrt(x_out**2 + y_out**2 + z**2). The directions (sx, sy) are not equispaced, as chirp_z_sum needs. S is
    computed at equispaced directions and interpolated with 8 x 8 points, as in the non-uniform FFTs: the
    interpolation function is exp(beta (sqrt(1 - t**2) - 1)), and v is divided before by its Fourier transform.
    The relative error is about 1e-7.

    Args:
        v (array): values in the device, shape (len(y), len(x)).
        x, y (np.array): input positions.
        z (float): output plane.
        xs, ys (np.array): output positions.
        k (float): wavenumber in the medium.
        bk (Backend): device of the computation.

    Returns:
        array in the device, of shape (len(ys), len(xs)).

    Reference:
        - Barnett, A. H., Magland, J., af Klinteberg, L. (2019). "A parallel nonuniform fast Fourier transform library based on an exponential of semicircle kernel". SIAM J. Sci. Comput. 41(5), C479-C504.
    """
    xp = bk.xp
    width = 8  # points of the interpolation in each axis
    beta = 2.3 * width
    window = lambda t, xp: xp.exp(beta * (xp.sqrt(xp.maximum(1 - t**2, 0)) - 1))
    nodes, weights = np.polynomial.legendre.leggauss(64)  # integral for the Fourier transform of window

    X, Y = np.meshgrid(xs, ys)
    R = np.sign(z) * np.sqrt(X**2 + Y**2 + z**2)

    def equispaced(positions, s):
        """Equispaced directions that include all the s, and factor for v, in one axis."""
        center = (positions[0] + positions[-1]) / 2  # S changes more slowly if x' is measured from the centre
        step = np.pi / (k * (positions[-1] - positions[0]))  # half of the largest step (Nyquist)
        num = int(np.ceil((s.max() - s.min()) / step)) + width + 2
        directions = s.min() + step * (np.arange(num) - width // 2)
        phases = k * (positions - center)[:, None] * step * width / 2 * nodes[None, :]
        transform = width / 2 * (np.cos(phases) * window(nodes, np) * weights).sum(axis=1)
        return center, step, directions, 1 / transform

    x_center, step_x, directions_x, factor_x = equispaced(x, X / R)
    y_center, step_y, directions_y, factor_y = equispaced(y, Y / R)

    S = v * bk.asarray(factor_x)[None, :] * bk.asarray(factor_y)[:, None]
    S = chirp_z_sum(S, x - x_center, directions_x, k, bk, axis=-1)
    S = chirp_z_sum(S, y - y_center, directions_y, k, bk, axis=-2).ravel()
    num_x = len(directions_x)

    def interpolate(rows):
        """Values of S at the output positions of some rows."""
        sx, sy = bk.asarray(X[rows] / R[rows]), bk.asarray(Y[rows] / R[rows])
        position_x, position_y = (sx - directions_x[0]) / step_x, (sy - directions_y[0]) / step_y
        ix = xp.ceil(position_x - width / 2).astype(np.int64)  # first of the points
        iy = xp.ceil(position_y - width / 2).astype(np.int64)
        windows_x = [window((ix + i - position_x) * 2 / width, xp) for i in range(width)]
        result = xp.zeros(sx.shape, dtype=complex)
        for j in range(width):
            index = (iy + j) * num_x + ix
            line = sum(windows_x[i] * S[index + i] for i in range(width))
            result += window((iy + j - position_y) * 2 / width, xp) * line
        return result * xp.exp(-1j * k * (sx * x_center + sy * y_center))

    if bk.is_gpu:
        return interpolate(slice(None))
    num_blocks = min(len(ys), X.size // 16384 + 1)  # small blocks of rows, in several threads
    with ThreadPoolExecutor(num_threads_default) as executor:
        return np.concatenate(list(executor.map(interpolate, np.array_split(np.arange(len(ys)), num_blocks))))


def CZT_error(u, x, y, wavelength: float, z: float, xs, ys, u_czt, bk, num_points: int = 5) -> float:
    """Internal: error of the CZT u_czt (shape (len(ys), len(xs)), plane z) at a grid of num_points x num_points
    output points equispaced in the window. The reference is the direct sum of RS with the exact kernel.

    Returns:
        float: || u_czt - u_RS || / || u_RS || at the points (an estimation of the relative error in the window).
    """
    position = lambda m: np.unique(((np.arange(num_points) + 0.5) * m / num_points).astype(int))
    points = [(j, i) for j in position(len(ys)) for i in position(len(xs))]

    xp = bk.xp
    sign = 1 if z > 0 else -1
    U = bk.asarray(u)
    X_in, Y_in = bk.asarray(x)[None, :], bk.asarray(y)[:, None]
    u_rs = np.zeros(len(points), dtype=complex)
    for n, (j, i) in enumerate(points):
        kernel = _kernel_RS(xs[i] - X_in, ys[j] - Y_in, wavelength, z, 1, "z", xp, sign)
        u_rs[n] = complex(bk.to_numpy((kernel * U).sum())) * (x[1] - x[0]) * (y[1] - y[0])
    u_points = np.array([u_czt[j, i] for j, i in points])
    norm = np.linalg.norm(u_rs)
    return float(np.linalg.norm(u_points - u_rs) / norm) if norm > 0 else 0.0


def _kernel_RS(X, Y, wavelength: float, z, n: float, kind: str, xp, sign: int):
    """Internal: kernel of RS, direct (sign=1) or inverse (sign=-1):

        1 / (2 pi) * exp(sign i k R) * A / R**2 * (1 / R - sign i k),   R = sqrt(X**2 + Y**2 + z**2)

    with A = z, X, Y or R for kind = 'z', 'x', 'y' or '0'. In the inverse kernel A = ``|z|``, -X, -Y or R (the
    inverse of a derivative in X changes its sign), so that +z and then -z gives u.
    In the CPU the formula is evaluated with numexpr, with all the threads and without intermediate arrays
    (10 times faster than numpy for large fields).
    """
    if kind not in ("z", "x", "y", "0"):
        raise ValueError(f"kind must be 'z', 'x', 'y' or '0', not {kind!r}")
    k = 2 * np.pi * n / wavelength
    ik = sign * 1j * k
    c = 1 / (2 * np.pi)

    if X.dtype == np.float32:  # single precision (backend.precision)
        return _kernel_RS_single(X, Y, k, z, kind, xp, sign)

    if xp is np:
        import numexpr  # imported here: import diffractio stays fast

        if sign == 1:
            A = {"z": "z", "x": "X", "y": "Y", "0": "R"}[kind]
        else:
            A = {"z": "abs(z)", "x": "(-X)", "y": "(-Y)", "0": "R"}[kind]
        formula = f"c * exp(ik * R) * {A} / R**2 * (1 / R - ik)"
        R = numexpr.evaluate("sqrt(X**2 + Y**2 + z**2)", local_dict={"X": X, "Y": Y, "z": z})
        return numexpr.evaluate(formula, local_dict={"X": X, "Y": Y, "z": z, "R": R, "ik": ik, "c": c})

    # GPU: the same formula, step by step on the same array, so that the large intermediate arrays
    # do not all exist at the same time (memory of the card)
    R = xp.sqrt(X**2 + Y**2 + z**2)
    H = ik * R
    xp.exp(H, out=H)  # exp(ik R)
    H *= {"z": z if sign == 1 else abs(z), "x": X, "y": Y, "0": R}[kind]  # exp(ik R) A
    if sign == -1 and kind in ("x", "y"):
        H *= -1
    T = H * R
    T *= ik
    H -= T  # exp(ik R) A (1 - ik R)
    del T
    R **= 3
    H /= R  # exp(ik R) A (1 - ik R) / R**3 = exp(ik R) A / R**2 (1 / R - ik)
    H *= c
    return H


def _kernel_RS_single(X, Y, k: float, z, kind: str, xp, sign: int):
    """Internal: kernel of RS (see _kernel_RS) in single precision: float32 X and Y, complex64 result.

    k R reaches 1e5 rad, and float32 rounds such an argument of exp by ~0.01 rad. The large phase is computed
    in double precision, one number per plane: R = |z| + D with D = (X**2 + Y**2) / (R + |z|) (without
    cancellation), and exp(i k R) = exp(i k |z|) exp(i k D), where k D is small enough for float32.
    In the GPU, one fused kernel (no intermediate arrays); in the CPU, numexpr in double precision.
    """
    if xp is np:
        X64, Y64 = X.astype(np.float64), Y.astype(np.float64)
        return _kernel_RS(X64, Y64, 2 * np.pi / k, z, 1.0, kind, xp, sign).astype(np.complex64)
    z = xp.asarray(z, dtype=np.float64)
    phase_z = xp.exp(sign * 1j * k * xp.abs(z)).astype(np.complex64)  # exp(i k |z|), in double precision
    code = {"z": 0, "x": 1, "y": 2, "0": 3}[kind]
    return _rs_single_gpu_kernel(xp)(X, Y, z.astype(np.float32), phase_z, np.float32(k), np.float32(sign), code)


_RS_SINGLE_KERNEL = None


def _rs_single_gpu_kernel(cp):
    """Internal: CuPy ElementwiseKernel of _kernel_RS_single (compiled the first time)."""
    global _RS_SINGLE_KERNEL
    if _RS_SINGLE_KERNEL is None:
        _RS_SINGLE_KERNEL = cp.ElementwiseKernel(
            "float32 X, float32 Y, float32 z, complex64 phase_z, float32 k, float32 s, int32 code",
            "complex64 H",
            """
            float rho2 = X * X + Y * Y;
            float az = fabsf(z);
            float R = sqrtf(rho2 + az * az);
            float ph = s * k * (rho2 / (R + az));
            complex<float> e = complex<float>(cosf(ph), sinf(ph)) * phase_z;
            float A = code == 0 ? (s > 0 ? z : az) : (code == 1 ? s * X : (code == 2 ? s * Y : R));
            H = e * complex<float>(1.0f / R, -s * k) * (A / (R * R) * 0.15915494309189535f);
            """,
            "diffractio_kernel_RS_single",
        )
    return _RS_SINGLE_KERNEL


def kernelFresnel(X: NDArrayFloat, Y: NDArrayFloat, wavelength: float, z: float, n: float = 1.0):
    """
    Kernel for Fresnel propagation.

    Args:
        X(numpy.np.array): positions x
        Y(numpy.np.array): positions y
        wavelength(float): wavelength of incident fields
        z(float): distance for propagation
        n(float): refractive index of background

    Returns:
        complex np.array: kernel
    """

    k = 2 * np.pi * n / wavelength
    return np.exp(1.0j * k * (z + (X**2 + Y**2) / (2 * z))) / (1.0j * wavelength * z)


def PWD_kernel(u: NDArrayComplex, n: float, k0: float, k_perp2: NDArrayComplex, dz: float):
    """
    Step for scalar(TE) Plane wave decomposition(PWD) algorithm.

    Args:
        u(np.array): field
        n(np.array): refractive index
        k0(float): wavenumber
        k_perp(np.array): transversal k
        dz(float): increment in distances

    Returns:
        (numpy.np.array): Field at at distance dz from the incident field

    References:
        1. Schmidt, S. et al. Wave - optical modeling beyond the thin - element - approximation. Opt. Express 24, 30188 (2016).

    """

    absorption = 0.00

    Ek = fftshift(fft2(u))
    H = np.exp(1j * dz * csqrt(n**2 * k0**2 - k_perp2) - absorption)

    result = ifft2(ifftshift(H * Ek))
    return result


def WPM_schmidt_kernel(
    u: NDArrayComplex,
    n: NDArrayComplex,
    k0: float,
    k_perp2: NDArrayComplex,
    dz: float,
    num_threads: int | None = None,
    damping=1.0,
):
    """
    Kernel for fast propagation of WPM method (Schmidt et al. 2016).

    The cost grows with the number of different refractive indexes in each plane (one
    inverse FFT per index): discretize continuous refractive indexes before
    (see discretize_refractive_index).
    The forward FFT of u is the same for every refractive index, so it is computed once.
    Each refractive index only needs its inverse FFT, which is kept at the pixels with that index.
    With many refractive indexes and large fields, the indexes are shared among threads.

    Args:
        u (np.array): fields
        n (np.array): refractive index
        k0 (float): wavenumber
        k_perp2 (np.array): transversal k**2
        dz (float): increment in distances
        num_threads (int | None): threads for the refractive indexes. If None, chosen automatically:
            1 for few indexes (< 16) or small fields (< 128 x 128), else up to 8.
        damping (np.array or float): factor of the propagator, from WPM_damping (kappa). Defaults to 1.

    References:

        1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

        2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.
    """
    Ek = fftshift(fft2(u)) * damping
    values, inverse = np.unique(n, return_inverse=True)

    # pixels of each refractive index, grouped once
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    starts = np.searchsorted(inverse[order], np.arange(values.size + 1))

    u_final = np.zeros(u.size, dtype=complex)

    def propagate(indexes):
        for m in indexes:
            H = np.exp(1j * dz * csqrt(values[m] ** 2 * k0**2 - k_perp2))
            pixels = order[starts[m] : starts[m + 1]]
            u_final[pixels] = ifft2(ifftshift(H * Ek)).ravel()[pixels]

    if num_threads is None:
        many = values.size >= 16 and u.size >= 128 * 128
        num_threads = min(8, os.cpu_count() or 1, values.size) if many else 1

    if num_threads <= 1:
        propagate(range(values.size))
    else:
        # each thread writes different pixels of u_final
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            list(executor.map(propagate, np.array_split(np.arange(values.size), num_threads)))

    return u_final.reshape(u.shape)


def get_RS_minimum_z(
    range_x: float,
    range_y: float,
    num_x: int,
    num_y: int,
    wavelength: float,
    n: float = 1.0,
    quality: float = 1,
    verbose: bool = True,
):
    """Smallest distance z at which RS has the sampling quality given (see RS_quality).

    Args:
        range_x (float): size of the window in x, x[-1] - x[0]
        range_y (float): size of the window in y, y[-1] - y[0]
        num_x (int): number of points in x
        num_y (int): number of points in y
        wavelength (float): wavelength
        n (float): refractive index
        quality (float, optional): quality. Defaults to 1.
        verbose (bool, optional): prints info. Defaults to True.

    Returns:
        float: z_min (0 if any z)
    """
    dx = max(range_x / (num_x - 1), range_y / (num_y - 1))
    zmin = RS_minimum_z(np.hypot(range_x, range_y), wavelength / n, dx, quality)

    if verbose:
        print(f"z min = {zmin:2.2f}")

    return zmin


def quality_factor(
    range_x: float,
    range_y: float,
    num_x: int,
    num_y: int,
    z: float,
    wavelength: float,
    n: float = 1.0,
    verbose: bool = False,
):
    """Quality of the sampling of RS at distance z (RS_quality: > 1 good).

    Args:
        range_x (float): size of the window in x, x[-1] - x[0]
        range_y (float): size of the window in y, y[-1] - y[0]
        num_x (int): number of points in x
        num_y (int): number of points in y
        z (float): observation distance
        wavelength (float): wavelength
        n (float): refractive index
        verbose (bool, optional): prints info. Defaults to False.

    Returns:
        float: quality
    """
    dx = max(range_x / (num_x - 1), range_y / (num_y - 1))
    quality = RS_quality(np.hypot(range_x, range_y), z, wavelength / n, dx)

    if verbose:
        print(f"Quality factor = {quality:2.2f}")

    return quality


def _bilinear_interpolate(image, x_coords, y_coords, x, y, fill_value=np.nan):
    """
    Bilinear interpolation of image at points (x_coords, y_coords).
    image: 2D array with shape (ny, nx)
    x: 1D array (len nx) sorted increasing
    y: 1D array (len ny) sorted increasing
    returns: array of same length as x_coords with interpolated values
    """
    nx = x.size
    ny = y.size
    # the points at the borders, also with rounding errors, are inside. B224
    tol_x, tol_y = 1e-6 * (x[1] - x[0]), 1e-6 * (y[1] - y[0])
    x_coords = np.where((x_coords < x[0]) & (x_coords > x[0] - tol_x), x[0], x_coords)
    x_coords = np.where((x_coords > x[-1]) & (x_coords < x[-1] + tol_x), x[-1], x_coords)
    y_coords = np.where((y_coords < y[0]) & (y_coords > y[0] - tol_y), y[0], y_coords)
    y_coords = np.where((y_coords > y[-1]) & (y_coords < y[-1] + tol_y), y[-1], y_coords)

    xi = np.searchsorted(x, x_coords) - 1
    yi = np.searchsorted(y, y_coords) - 1
    xi[x_coords == x[0]] = 0
    yi[y_coords == y[0]] = 0

    vals = np.full_like(x_coords, fill_value, dtype=float)

    # valid mask for points inside the interpolation range (need i and i+1 valid)
    valid = (xi >= 0) & (xi < nx - 1) & (yi >= 0) & (yi < ny - 1)

    if not np.any(valid):
        return vals

    xi_valid = xi[valid]
    yi_valid = yi[valid]
    x0 = x[xi_valid]
    x1 = x[xi_valid + 1]
    y0 = y[yi_valid]
    y1 = y[yi_valid + 1]

    # weights
    wx = (x_coords[valid] - x0) / (x1 - x0)
    wy = (y_coords[valid] - y0) / (y1 - y0)

    # pixel values
    I00 = image[yi_valid, xi_valid]
    I10 = image[yi_valid, xi_valid + 1]
    I01 = image[yi_valid + 1, xi_valid]
    I11 = image[yi_valid + 1, xi_valid + 1]

    vals_valid = (1 - wx) * (1 - wy) * I00 + wx * (1 - wy) * I10 + (1 - wx) * wy * I01 + wx * wy * I11
    vals[valid] = vals_valid

    return vals
