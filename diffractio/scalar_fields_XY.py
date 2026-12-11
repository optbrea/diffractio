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
    * Propagation: ``fft``, ``ifft``, ``RS``, ``CZT``, ``WPM``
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
import time
from typing import Tuple
import os
from concurrent.futures import ThreadPoolExecutor
import sys

import matplotlib.animation as animation
import scipy.ndimage
from matplotlib import rcParams
from numpy import gradient
from numpy.lib.scimath import sqrt as csqrt
from scipy.fftpack import fft2, fftshift, ifft2, ifftshift
from scipy.interpolate import RectBivariateSpline
from scipy.signal import czt

from .__init__ import np, plt
from .__init__ import degrees, mm, seconds, um

from .backend import fast_len, get_backend
from .config import bool_raise_exception, CONF_DRAWING, Draw_XY_Options, Save_mask_Options, get_scalar_options
from .config import options_pupil

from .utils_typing import npt, Any, NDArray, NDArrayFloat, NDArrayComplex
from .utils_common import (
    get_date,
    load_data_common,
    save_data_common,
    add,
    check_none,
    oversampling,
    get_scalar,
    rmul,
    is_empty,
)
from .utils_drawing import draw2D, normalize_draw, prepare_drawing, reduce_matrix_size
from .utils_math import get_edges, get_k, nearest, nearest2, reduce_to_1, rotate_image, Bluestein_dft_xy, warn_WPM_cost
from .utils_math import WPM_POWER_TOLERANCE_SCALAR, WPM_damping, warn_WPM_power
from .utils_optics import beam_width_2D, degree_of_paraxiality, field_parameters, normalize_field
from .utils_optics import encircled_energy as _encircled_energy, radius_encircled_energy as _radius_encircled_energy
from .scalar_fields_X import RS_quality, Scalar_field_X
from .scalar_fields_XZ import Scalar_field_XZ
from .scalar_fields_Z import Scalar_field_Z
from .utils_common import get_instance_size_MB, import_optional

percentage_intensity_config = CONF_DRAWING["percentage_intensity"]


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
        print("{}\n - x:  {},   y:  {},   u:  {}".format(self.type, self.x.shape, self.y.shape, self.u.shape))
        print(
            " - xmin:       {:2.2f} um,  xmax:      {:2.2f} um,  Dx:   {:2.2f} um".format(
                self.x[0], self.x[-1], self.x[1] - self.x[0]
            )
        )
        print(
            " - ymin:       {:2.2f} um,  ymax:      {:2.2f} um,  Dy:   {:2.2f} um".format(
                self.y[0], self.y[-1], self.y[1] - self.y[0]
            )
        )
        print(" - Imin:       {:2.2f},     Imax:      {:2.2f}".format(Imin, Imax))
        print(" - phase_min:  {:2.2f} deg, phase_max: {:2.2f} deg".format(phase_min, phase_max))

        print(" - wavelength: {:2.2f} um".format(self.wavelength))
        print(" - date:       {}".format(self.date))
        if self.info != "":
            print(" - info:       {}".format(self.info))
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
        elif self.type == "Scalar_source_XY" or "Scalar_field_XY":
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

        TODO:  It can be improved for masks (not having less than 1)
        """
        u3 = Scalar_field_XY(self.x, self.y, self.wavelength)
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
        new_field = Scalar_field_XY(self.x, self.y, self.wavelength)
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
        elif self.type == "Scalar_source_XY" or "Scalar_field_XY":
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

        Xrot = (self.X - x0) * np.cos(angle) + (self.Y - y0) * np.sin(angle)
        Yrot = -(self.X - x0) * np.sin(angle) + (self.Y - y0) * np.cos(angle)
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
        # new_field = Scalar_field_XY(self.x, self.y, self.wavelength)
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
            u_new = Scalar_field_XY(self.x, self.y, self.wavelength)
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

        t = np.exp(-(((self.X - center_x) / width_x) ** power) - ((self.Y - center_y) / width_y) ** power)
        self.u = t

    @check_none("u", raise_exception=bool_raise_exception)
    def clear_field(self):
        """Removes the field: self.u=0."""

        self.u = np.zeros_like(self.u, dtype=complex)

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False):
        """Common save data function to be used in all the modules.
        The methods included are: npz, matlab

        Args:
            filename (str): filename
            add_name= (str): suffix to the name, if 'date' includes a date
            description (str): text to be stored in the dictionary to save.
            verbose (bool): If verbose prints filename.

        Returns:
            (str): filename. If False, file could not be saved.
        """

        try:
            final_filename = save_data_common(self, filename, add_name, description, verbose)
            return final_filename
        except:
            return False

    def load_data(self, filename: str, verbose: bool = False):
        """Load data from a file to a Scalar_field_X.
            The methods included are: npz, matlab

        Args:
            filename (str): filename
            verbose (bool): shows data process by screen
        """

        dict0 = load_data_common(self, filename)

        if verbose is True:
            print(dict0.keys())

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
        nombreTxt = name[0] + ".txt"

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
        ofile = open(nombreTxt, "w")
        ofile.write("filename %s\n" % filename)
        ofile.write("date: {}\n".format(datetime.date.today()))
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
        x_limits: tuple[float, float] = "",
        y_limits: tuple[float, float] = "",
        num_points: int = [],
        new_field: bool = False,
        interp_kind: tuple[int, int] = (3, 1),
    ):
        """it cut the field to the range (x0,x1). If one of this x0,x1 positions is out of the self.x range it do nothing. It is also valid for resampling the field, just write x0,x1 as the limits of self.x

        Args:
            x_limits (float,float): (x0,x1) starting and final points to cut. if '' - takes the current limit x[0] and x[-1]
            y_limits (float,float): (y0,y1) - starting and final points to cut. if '' - takes the current limit y[0] and y[-1]
            num_points (int): it resamples x, y and u. [], '',,None -> it leave the points as it is
            new_field (bool): it returns a new Scalar_field_XY
            interp_kind: numbers between 1 and 5
        """

        if x_limits == "":
            # used only for resampling
            x0 = self.x[0]
            x1 = self.x[-1]
        else:
            x0, x1 = x_limits

        if y_limits == "":
            # used only for resampling
            y0 = self.y[0]
            y1 = self.y[-1]
        else:
            y0, y1 = y_limits

        if x0 < self.x[0]:
            x0 = self.x[0]
        if x1 > self.x[-1]:
            x1 = self.x[-1]

        if y0 < self.y[0]:
            y0 = self.y[0]
        if y1 > self.y[-1]:
            y1 = self.y[-1]

        i_x0, _, _ = nearest(self.x, x0)
        i_x1, _, _ = nearest(self.x, x1)
        # new_num_points = i_x1 - i_x0
        i_y0, _, _ = nearest(self.y, y0)
        i_y1, _, _ = nearest(self.y, y1)

        kxu, kxn = interp_kind

        if not is_empty(num_points, zero=True):
            num_points_x, num_points_y = num_points
            x_new = np.linspace(x0, x1, num_points_x)
            y_new = np.linspace(y0, y1, num_points_y)
            X_new, Y_new = np.meshgrid(x_new, y_new)

            f_interp_abs = RectBivariateSpline(self.y, self.x, np.abs(self.u), kx=kxu, ky=kxu, s=0)
            f_interp_phase = RectBivariateSpline(self.y, self.x, np.angle(self.u), kx=kxu, ky=kxu, s=0)
            u_new_abs = f_interp_abs(y_new, x_new)
            u_new_phase = f_interp_phase(y_new, x_new)
            u_new = u_new_abs * np.exp(1j * u_new_phase)

        else:
            i_s = slice(i_x0, i_x1)
            j_s = slice(i_y0, i_y1)
            x_new = self.x[i_s]
            y_new = self.y[j_s]
            X_new, Y_new = np.meshgrid(x_new, y_new)
            u_new = self.u[j_s, i_s]  # rows are y, columns are x

        if new_field is False:
            self.x = x_new
            self.y = y_new
            self.u = u_new
            self.X = X_new
            self.Y = Y_new
        elif new_field is True:
            field = Scalar_field_XY(x=x_new, y=y_new, wavelength=self.wavelength)
            field.u = u_new
            return field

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
            plt.show()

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
                print("mask size: {:2.2f} mm, {:2.2f} mm".format(size_x / mm, size_y / mm))
            else:
                print("mask size: {:2.2f} um, {:2.2f} um".format(size_x / um, size_y / um))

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
        ipasa = (Xrot) ** 2 / (radiusx + 1e-15) ** 2 + (Yrot) ** 2 / (radiusy**2 + 1e-15) < 1
        pupil0[ipasa] = 1
        self.u = self.u * pupil0
        if kind == "inverse":
            self.u[~ipasa] = 1
        return self

    """
    def fft_proposal(self,
                     z=0,
                     shift=True,
                     remove0=True,
                     matrix: bool = False,
                     new_field: bool = False,
                     cut_square=True):
        Fast Fourier Transform (FFT) of the field.
        Args:
            z (float): distance to the observation plane or focal of lens
                       if z==0, no x,y scaled is produced
            shift (bool): if True, fftshift is performed
            remove0 (bool): if True, central point is removed
            matrix (bool):  if True only matrix is returned. if False, returns Scalar_field_X
            new_field (bool): if True returns Scalar_field_X, else it puts in self
            cut_square (bool): when the mask is not squared, the fft is computed using the squared XY version of the mask, removing the laterals.

        Returns:
            (np.array or Scalar_field_X or None): FFT of the input field
        
        k = 2 * np.pi / self.wavelength
        num_x = self.x.size
        num_y = self.y.size
        #print(num_x, num_y, np.bitwise_and(num_x != num_y, cut_square == True))
        u_field = self.u
        range_x = self.x[1] - self.x[0]
        range_y = self.y[1] - self.y[0]
        # if np.bitwise_and(num_x != num_y, cut_square == True):
        #     num_final = min(num_x, num_y)
        #     print(num_final)
        #     u_field = fftshift(u_field)
        #     u_field = u_field[0:num_final, 0:num_final]

        ttf1 = np.fft.fft2(u_field)
        # print(ttf1.shape)

        delta_x = self.x[1] - self.x[0]
        freq_nyquist_x = 1 / (2 * delta_x)
        kx = np.linspace(-freq_nyquist_x, freq_nyquist_x,
                         num_x) * self.wavelength

        delta_y = self.y[1] - self.y[0]
        freq_nyquist_y = 1 / (2 * delta_y)
        ky = np.linspace(-freq_nyquist_y, freq_nyquist_y,
                         num_y) * self.wavelength

        if remove0 is True:
            ttf1[0, 0] = 0

        if shift is True:
            ttf1 = np.fft.fftshift(ttf1)

        if matrix is True:
            return ttf1

        if z is None:
            x_new = kx  # exit in angles (radians)
            y_new = ky  # exit in angles (radians)
        elif z == 0:
            x_new = self.y * num_x / num_y
            y_new = self.x
        else:
            x_new = kx * z  # exit distances at a observation plane z
            y_new = ky * z  # exit distances at a observation plane z

        if new_field is True:
            field_output = Scalar_field_XY(x_new, y_new, self.wavelength)
            field_output.u = ttf1
            return field_output
        else:
            self.u = ttf1
            self.x = x_new
            self.y = y_new
            self.X, self.Y = np.meshgrid(self.x, self.y)
    """

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def fft(
        self,
        z: float = 0,
        shift: bool = True,
        remove0: bool = True,
        matrix: bool = False,
        new_field: bool = False,
        device: str | None = None,
    ):
        """Fast Fourier Transform (FFT) of the field.

        Args:
            z (float): distance to the observation plane or focal of lens
                       if z==0, no x,y scaled is produced
            shift (bool): if True, fftshift is performed
            remove0 (bool): if True, central point is removed
            matrix (bool):  if True only matrix is returned. if False, returns Scalar_field_X
            new_field (bool): if True returns Scalar_field_X, else it puts in self
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            (np.array or Scalar_field_X or None): FFT of the input field
        """

        k = 2 * np.pi / self.wavelength

        bk = get_backend(device)
        ttf1 = bk.fft2(bk.asarray(self.u))

        num_x = self.x.size
        delta_x = self.x[1] - self.x[0]
        freq_nyquist_x = 1 / (2 * delta_x)
        kx = np.linspace(-freq_nyquist_x, freq_nyquist_x, num_x) * self.wavelength

        num_y = self.y.size
        delta_y = self.y[1] - self.y[0]
        freq_nyquist_y = 1 / (2 * delta_y)
        ky = np.linspace(-freq_nyquist_y, freq_nyquist_y, num_y) * self.wavelength

        if remove0 is True:
            ttf1[0, 0] = 0

        if shift is True:
            ttf1 = bk.fftshift(ttf1)
        ttf1 = bk.to_numpy(ttf1)

        if matrix is True:
            return ttf1

        if z is None:
            x_new = kx  # exit in angles (radians)
            y_new = ky  # exit in angles (radians)
        elif z == 0:
            x_new = self.x
            y_new = self.y
        else:
            x_new = kx * z  # exit distances at a observation plane z
            y_new = ky * z  # exit distances at a observation plane z

        if new_field is True:
            field_output = Scalar_field_XY(x_new, y_new, self.wavelength)
            field_output.u = ttf1
            return field_output
        else:
            self.u = ttf1
            self.x = x_new
            self.y = y_new
            self.X, self.Y = np.meshgrid(self.x, self.y)

    # @check_none('x', 'y', 'u', raise_exception=bool_raise_exception)
    # def ifft_proposal(self, z: float = 0*mm, shift: bool = True, remove0: bool = True,
    #                   matrix: bool = False, new_field: bool = False):
    #     """Fast Fourier Transform (fft) of the field.

    #     Args:
    #         z (float): distance to the observation plane or focal of lens
    #         shift (bool): if True, fftshift is performed
    #         remove0 (bool): if True, central point is removed
    #         matrix (bool):  if True only matrix is returned. If False, returns Scalar_field_X
    #         new_field (bool): if True returns Scalar_field_X, else puts in self

    #     Returns:
    #         (np.array or Scalar_field_X or None): FFT of the input field
    #     """

    #     k = 2 * np.pi / self.wavelength
    #     num_x = self.x.size
    #     num_y = self.y.size
    #     u_field = self.u

    #     range_x = self.x[1] - self.x[0]
    #     range_y = self.y[1] - self.y[0]

    #     ttf1 = np.fft.ifft2(u_field)

    #     delta_x = self.x[1] - self.x[0]
    #     freq_nyquist_x = 1 / (2 * delta_x)
    #     kx = np.linspace(-freq_nyquist_x, freq_nyquist_x,
    #                      num_x) * self.wavelength

    #     delta_y = self.y[1] - self.y[0]
    #     freq_nyquist_y = 1 / (2 * delta_y)
    #     ky = np.linspace(-freq_nyquist_y, freq_nyquist_y,
    #                      num_y) * self.wavelength

    #     if remove0 is True:
    #         ttf1[0, 0] = 0

    #     if shift is True:
    #         ttf1 = np.fft.fftshift(ttf1)

    #     if matrix is True:
    #         return ttf1

    #     if z is None:
    #         x_new = kx  # exit in angles (radians)
    #         y_new = ky  # exit in angles (radians)
    #     elif z == 0:
    #         x_new = self.y
    #         y_new = self.x * num_x / num_y
    #     else:
    #         x_new = kx * z  # exit distances at a observation plane z
    #         y_new = ky * z  # exit distances at a observation plane z

    #     if new_field is True:
    #         field_output = Scalar_field_XY(x_new, y_new, self.wavelength)
    #         field_output.u = ttf1
    #         return field_output
    #     else:
    #         self.u = ttf1
    #         self.x = x_new
    #         self.y = y_new
    #         self.X, self.Y = np.meshgrid(self.x, self.y)

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def ifft(
        self,
        z: float = 0 * mm,
        shift: bool = True,
        remove0: bool = True,
        matrix: bool = False,
        new_field: bool = False,
        device: str | None = None,
    ):
        """Fast Fourier Transform (fft) of the field.

        Args:
            z (float): distance to the observation plane or focal of lens
            shift (bool): if True, fftshift is performed
            remove0 (bool): if True, central point is removed
            matrix (bool):  if True only matrix is returned. If False, returns Scalar_field_X
            new_field (bool): if True returns Scalar_field_X, else puts in self
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            (np.array or Scalar_field_X or None): FFT of the input field
        """

        k = 2 * np.pi / self.wavelength

        bk = get_backend(device)
        ttf1 = bk.ifft2(bk.asarray(self.u))
        ttf1 = ttf1

        if remove0 is True:
            ttf1[0, 0] = 0

        if shift is True:
            ttf1 = bk.fftshift(ttf1)
        ttf1 = bk.to_numpy(ttf1)

        if matrix is True:
            return ttf1

        # x scaling - Jose Antonio Gómez Pedrero
        num_x = self.x.size
        delta_x = self.x[1] - self.x[0]
        freq_nyquist_x = 1 / (2 * delta_x)
        kx = np.linspace(-freq_nyquist_x, freq_nyquist_x, num_x) * self.wavelength

        num_y = self.y.size
        delta_y = self.y[1] - self.y[0]
        freq_nyquist_y = 1 / (2 * delta_y)
        ky = np.linspace(-freq_nyquist_y, freq_nyquist_y, num_y) * self.wavelength

        if z is None:
            x_new = kx  # exit in angles (radians)
            y_new = ky  # exit in angles (radians)
        elif z == 0:
            x_new = self.x
            y_new = self.y
        else:
            x_new = kx * z  # exit distances at a observation plane z
            y_new = ky * z  # exit distances at a observation plane z

        if new_field is True:
            field_output = Scalar_field_XY(x_new, y_new, self.wavelength)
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

        if verbose is True:
            if self.quality > 1:
                print("Good result: factor {:2.2f}".format(self.quality), end="\r")
            else:
                print("- Needs denser sampling: factor {:2.2f}\n".format(self.quality))

        bk = get_backend(device)
        if U_fft is None:
            U_fft = bk.fft2(bk.asarray(self.u), s=self.RS_fft_shape())
        u_out = RS_planes(U_fft, xext, yext, [z], self.wavelength, n, kind, bk)[0]
        u_out = bk.to_numpy(u_out)

        if out_matrix is True:
            return u_out

        if new_field is True:
            field_output = Scalar_field_XY(xout, yout, self.wavelength)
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
        n: float = 1.0,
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
            n (float): refractive index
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

        References:
            F. Shen and A. Wang, "Fast-Fourier-transform based numerical integration method for the Rayleigh-Sommerfeld diffraction formula," Appl. Opt., vol. 45, no. 6, pp. 1102-1110, 2006.
        """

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
        U_fft = bk.fft2(bk.asarray(self.u), s=self.RS_fft_shape())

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
        del U_fft
        bk.free_memory()  # gives the memory back to the GPU (it is large)

        if matrix is True:
            return u_field

        if new_field is True:
            field_output = Scalar_field_XY(x=x0, y=y0, wavelength=self.wavelength)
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
    def WPM(
        self,
        fn,
        zs: NDArrayFloat,
        num_sampling: tuple[int, int, int] | None = None,
        ROI: tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat] | None = None,
        r_pos: float | None = None,
        z_pos: float | None = None,
        get_u_max: bool = True,
        has_edges: bool = True,
        pow_edge: int = 80,
        matrix: bool = False,
        verbose: bool = False,
        kappa: float = 0.0,
    ):
        """WPM method used for very dense sampling. It does not storages the intensity distribution at propagation, but only selected areas. The areas to be stored are:
            - global view with a desired sampling given by num_sampling.
            - intensity at the last plane.
            - Intensity at plane with maximum intensity (focus of a lens, for example)
            - Region of interest given by ROI.

        Args:
            fn (function): fn(x, y, z, wavelength) returns the refractive index with shape
                (len(y), len(x), len(z)), squeezed (as Scalar_mask_XYZ.n).
            zs (np.array): np.linspace with positions z where to evaluate the field.
            num_sampling (int, int, int) or None: (len_x, len_y, len_z) of the global view, a small
                XYZ field stored during the propagation. If None, it is not stored.
            ROI (np.array, np.array, np.array) or None: x, y and z positions of a region of interest
                stored with high density. If None, it is not stored.
            r_pos (float, float) or None: If not None, the field along z at (x, y) = r_pos is stored.
            z_pos (float or None): If not None, the field at the plane z_pos is stored.
            get_u_max (bool): If True, returns field at z position with maximum intensity.
            has_edges (bool or np.array): If True absorbing edges are used. An array of len(zs)
                gives, for each z, whether the edges are used.
            pow_edge (float): If has_edges, power of the supergaussian.
            matrix (bool): not used.
            verbose (bool): If True prints information.
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest
                refractive index, which removes a spurious mode of WPM in structures of high contrast narrower
                than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).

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

        from diffractio.scalar_fields_XYZ import Scalar_field_XYZ

        k0 = 2 * np.pi / self.wavelength
        x = self.x
        y = self.y
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        dz = zs[1] - zs[0]

        u_iter = Scalar_field_XY(self.x, self.y, self.wavelength)

        kx = get_k(x, flavour="+")
        ky = get_k(y, flavour="+")

        KX, KY = np.meshgrid(kx, ky)

        k_perp2 = KX**2 + KY**2
        k_perp = np.sqrt(k_perp2)

        if has_edges is False:
            has_filter = np.zeros_like(zs)
        elif isinstance(has_edges, int):
            has_filter = np.ones_like(zs)
        else:
            has_filter = has_edges

        width_edge_x = 0.95 * (self.x[-1] - self.x[0]) / 2
        width_edge_y = 0.95 * (self.y[-1] - self.y[0]) / 2  # B70
        x_center = (self.x[-1] + self.x[0]) / 2
        y_center = (self.y[-1] + self.y[0]) / 2

        filter_x = np.exp(-((np.abs(self.X - x_center) / width_edge_x) ** pow_edge))
        filter_y = np.exp(-((np.abs(self.Y - y_center) / width_edge_y) ** pow_edge))
        filter_function = filter_x * filter_y

        u_iter = self.duplicate()

        # STORING field at maximum intensity
        if get_u_max is True:
            u_max = self.duplicate()
            I_max = 0.0
            z_max = 0
        else:
            u_max = None
            z_max = None

        # Storing intensities at axis (x=0,0)
        intensities = np.zeros_like(zs)
        index_x_axis, _, _ = nearest(x, 0.0)
        index_y_axis, _, _ = nearest(y, 0.0)

        # Storing intensities at axis (x=x_pos)
        if r_pos is not None:
            from diffractio.scalar_fields_Z import Scalar_field_Z

            x_pos, y_pos = r_pos
            u_axis_x = Scalar_field_Z(zs, self.wavelength)
            index_x_axis, _, _ = nearest(x, x_pos)
            index_y_axis, _, _ = nearest(y, y_pos)
        else:
            u_axis_x = None

        # Storing fields at plane
        if z_pos is not None:
            u_axis_z = self.duplicate()
            index_zpos, _, _ = nearest(zs, z_pos)
        else:
            u_axis_z = None

        # STORING global view matrices
        if num_sampling is not None:
            len_x, len_y, len_z = num_sampling
            xout_gv = np.linspace(x[0], x[-1], len_x)
            yout_gv = np.linspace(y[0], y[-1], len_y)
            zout_gv = np.linspace(zs[0], zs[-1], len_z)
            u_out_gv = Scalar_field_XYZ(xout_gv, yout_gv, zout_gv, self.wavelength, info="from WPM_no_storage_2D")
            indexes_x_gv, _, _ = nearest2(x, xout_gv)
            indexes_y_gv, _, _ = nearest2(y, yout_gv)
            indexes_z_gv, _, _ = nearest2(zs, zout_gv)
            indexes_X_gv, indexes_Y_gv = np.meshgrid(indexes_x_gv, indexes_y_gv)

            u_out_gv.n = fn(xout_gv, yout_gv, zout_gv, self.wavelength)
        else:
            u_out_gv = None

        # STORING ROI
        if ROI is not None:
            xout_roi, yout_roi, zout_roi = ROI
            u_out_roi = Scalar_field_XYZ(xout_roi, yout_roi, zout_roi, self.wavelength, info="from WPM_no_storage_2D")
            indexes_x_roi, _, _ = nearest2(x, xout_roi)
            indexes_y_roi, _, _ = nearest2(y, yout_roi)
            indexes_z_roi, _, _ = nearest2(zs, zout_roi)

            indexes_X_roi, indexes_Y_roi = np.meshgrid(indexes_x_roi, indexes_y_roi)
            # indexes_x_roi = np.unique(indexes_x_roi)
            # indexes_y_roi = np.unique(indexes_y_roi)
            # indexes_z_roi = np.unique(indexes_z_roi)

            u_out_roi.n = fn(xout_roi, yout_roi, zout_roi, self.wavelength)
        else:
            u_out_roi = None

        t1 = time.time()
        num_steps = len(zs)
        power_0 = np.sum(np.abs(self.u) ** 2)
        power = power_0
        iz_out_gv = 0
        iz_out_roi = 0

        for j in range(1, num_steps):
            if has_filter[j] == 0:
                filter_edge = 1
            else:
                filter_edge = filter_function

            refractive_index = fn(x, y, np.array([zs[j - 1]]), self.wavelength)
            if j == 1:
                # estimated with the first plane
                warn_WPM_cost(np.full(num_steps - 1, np.unique(refractive_index).size), x.size * y.size)

            damping = WPM_damping(np.sqrt(k_perp2), refractive_index, k0, dz, kappa)
            u_iter.u = WPM_schmidt_kernel(u_iter.u, refractive_index, k0, k_perp2, dz, damping=damping) * filter_edge
            power = max(power, np.sum(np.abs(u_iter.u) ** 2))

            current_intensity = np.max(np.abs(u_iter.u) ** 2)
            intensities[j] = u_iter.intensity().transpose()[index_x_axis, index_y_axis]

            if r_pos is not None:
                u_axis_x.u[j] = u_iter.u[index_y_axis, index_x_axis]

            if z_pos is not None:
                if j == index_zpos:
                    u_axis_z.u = u_iter.u

            if num_sampling is not None:
                if j in indexes_z_gv:
                    u_out_gv.u[:, :, iz_out_gv] = u_iter.u[indexes_Y_gv, indexes_X_gv]
                    u_out_gv.n[:, :, iz_out_gv] = refractive_index[indexes_Y_gv, indexes_X_gv]
                    iz_out_gv = iz_out_gv + 1

            if ROI is not None:
                if j in indexes_z_roi:
                    u_out_roi.u[:, :, iz_out_roi] = u_iter.u[indexes_Y_roi, indexes_X_roi]

                    u_out_roi.n[:, :, iz_out_roi] = refractive_index[indexes_Y_roi, indexes_X_roi]

                    iz_out_roi = iz_out_roi + 1

            if get_u_max is True:
                current_intensity = np.max(np.abs(u_iter.u) ** 2)
                if current_intensity > I_max:
                    I_max = u_iter.intensity().max()
                    u_max.u = u_iter.u
                    z_max = zs[j]

            if verbose is True:
                print("{}/{}".format(j, num_steps), sep="\r", end="\r")

        t2 = time.time()

        if verbose is True:
            print("Time = {:2.2f} s, time/loop = {:2.4} ms".format(t2 - t1, (t2 - t1) / num_steps * 1000))
            get_instance_size_MB(self, verbose)

        warn_WPM_power(np.array([power]), power_0, WPM_POWER_TOLERANCE_SCALAR, "WPM")

        return u_iter, u_out_gv, u_out_roi, u_axis_x, u_axis_z, u_max, z_max

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def CZT(self, z: float, xout: NDArrayFloat | None = None, yout: NDArrayFloat | None = None, verbose: bool = False):
        """Chirped Z Transform algorithm for XY Scheme. z, xout, and yout parameters can be numbers or arrays.
        The output Scheme depends on this input parameters.

        The code for this algorithm is based on "Hu, Yanlei, et al. "Efficient full-path optical calculation of scalar and
        vector diffraction using the Bluestein method." Light: Science & Applications 9.1 (2020): 119."

        However, the convolution Kernel has been changed to Rayleigh-Sommerfeld.

        Args:
            z (float): diffraction distance
            xout (np.array): x np.array with positions of the output plane
            yout (np.array): y np.array with positions of the output plane
            verbose (bool): If True, it prints some information

        Returns:
            u_out: Scalar_field_** depending of the input scheme. When all the parameters are numbers, it returns the complex field at that point.


        References:
                [Light: Science and Applications, 9(1), (2020)]
        """

        if xout is None:
            xout = self.x

        if yout is None:
            yout = self.y

        k = 2 * np.pi / self.wavelength

        if isinstance(z, (float, int)):
            num_z = 1
            # print("z = 0 dim")
        else:
            num_z = len(z)
            # print("z = 1 dim")

        if isinstance(xout, (float, int)):
            num_x = 1
            # print("x = 0 dim")
            xstart = xout
            xend = xout
        else:
            num_x = len(xout)
            # print("x = 1 dim")

            xstart = xout[0]
            xend = xout[-1]

        if isinstance(yout, (float, int)):
            num_y = 1
            # print("y = 0 dim")
            ystart = yout
            yend = yout
        else:
            num_y = len(yout)
            # print("y = 1 dim")

            ystart = yout[0]
            yend = yout[-1]

        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]

        delta_out = np.zeros(2)
        if num_x > 1:
            delta_out[0] = (xend - xstart) / (num_x - 1)

        if num_y > 1:
            delta_out[1] = (yend - ystart) / (num_y - 1)

        Xout, Yout = np.meshgrid(xout, yout)

        if verbose:
            print("num x, num y, num z = {}, {}, {}".format(num_x, num_y, num_z))

        if num_z == 1:
            # calculating scalar diffraction below
            # F0 = np.exp(1j * k * z) / (1j * self.wavelength * z) * np.exp(
            #     1j * k/2 / z * (Xout**2 + Yout**2))
            # F = np.exp(1j * k/2 / z * (self.X**2 + self.Y**2))

            R1 = np.sqrt(Xout**2 + Yout**2 + z**2)
            R2 = np.sqrt(self.X**2 + self.Y**2 + z**2)

            if z > 0:
                F0 = 1 / (2 * np.pi) * np.exp(1.0j * k * R1) * z / R1**2 * (1 / R1 - 1.0j * k)
                F = 1 / (2 * np.pi) * np.exp(1.0j * k * R2) * z / R2**2 * (1 / R2 - 1.0j * k)
            else:
                F0 = 1 / (2 * np.pi) * np.exp(-1.0j * k * R1) * z / R1**2 * (1 / R1 + 1.0j * k)
                F = 1 / (2 * np.pi) * np.exp(-1.0j * k * R2) * z / R2**2 * (1 / R2 + 1.0j * k)

            k_factor = z * dx * dy * self.wavelength

            # using Bluestein method to calculate the complex amplitude of the outgoing light beam

            # one-dimensional FFT in one direction
            fsx = self.wavelength * z / dx  # dimension of the imaging plane
            fsy = self.wavelength * z / dy  # dimension of the imaging plane

            if num_x == 1 and num_y == 1:
                u0 = self.u * F
                fy1 = ystart + fsy / 2
                fy2 = yend + fsy / 2
                u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)
                # one-dimensional FFT in the other direction
                fx1 = xstart + fsx / 2
                fx2 = xend + fsx / 2
                u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)
                u0 = F0 * u0 * k_factor  # obtain the complex amplitude of the outgoing light beam

            elif num_x > 1 and num_y > 1:
                u0 = self.u * F

                fy1 = ystart + fsy / 2
                fy2 = yend + fsy / 2
                u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)

                fx1 = xstart + fsx / 2
                fx2 = xend + fsx / 2
                u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)
                u0 = F0 * u0 * k_factor  # obtain the complex amplitude of the outgoing light beam

            elif num_x > 1 and num_y == 1:
                u0 = self.u * F
                u0 = u0.transpose()

                # one-dimensional FFT in the other direction
                fx1 = xstart + fsx / 2
                fx2 = xend + fsx / 2
                u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)

                fy1 = ystart + fsy / 2
                fy2 = yend + fsy / 2
                u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)

                u0 = F0 * u0 * k_factor  # obtain the complex amplitude of the outgoing light beam

            elif num_x == 1 and num_y > 1:
                u0 = self.u * F
                fy1 = ystart + fsy / 2
                fy2 = yend + fsy / 2
                u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)

                fx1 = xstart + fsx / 2
                fx2 = xend + fsx / 2
                u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)

                # one-dimensional FFT in the other direction
                u0 = F0 * u0.transpose() * k_factor  # obtain the complex amplitude of the outgoing light beam

            u0 = u0.squeeze()

            if num_x == 1 and num_y == 1:
                # just 1 number
                return 1j * u0.mean()

            elif num_x > 1 and num_y == 1:
                u_out = Scalar_field_X(xout, self.wavelength)
                u_out.u = 1j * u0.transpose()[:, 0]
                return u_out

            elif num_x == 1 and num_y > 1:
                u_out = Scalar_field_X(yout, self.wavelength)
                u_out.u = 1j * u0[:, 0]

                return u_out

            elif num_x > 1 and num_y > 1:
                from diffractio.scalar_fields_XY import Scalar_field_XY

                u_out = Scalar_field_XY(xout, yout, self.wavelength)
                u_out.u = 1j * u0
                return u_out

        elif num_z > 1:
            u_zs = np.zeros((num_y, num_x, num_z), dtype=complex)
            u_zs = u_zs.squeeze()
            Xout, Yout = np.meshgrid(xout, yout)

            for i, z_now in enumerate(z):
                if verbose is True:
                    print("{}/{}".format(i, num_z), sep="\r", end="\r")

                R1 = np.sqrt(Xout**2 + Yout**2 + z_now**2)
                R2 = np.sqrt(self.X**2 + self.Y**2 + z_now**2)

                if z_now > 0:
                    F0 = 1 / (2 * np.pi) * np.exp(1.0j * k * R1) * z_now / R1**2 * (1 / R1 - 1.0j * k)
                    F = 1 / (2 * np.pi) * np.exp(1.0j * k * R2) * z_now / R2**2 * (1 / R2 - 1.0j * k)
                else:
                    F0 = 1 / (2 * np.pi) * np.exp(-1.0j * k * R1) * z_now / R1**2 * (1 / R1 + 1.0j * k)
                    F = 1 / (2 * np.pi) * np.exp(-1.0j * k * R2) * z_now / R2**2 * (1 / R2 + 1.0j * k)

                u0 = self.u * F

                # one-dimensional FFT in one direction
                fsx = self.wavelength * z_now / dx
                fsy = self.wavelength * z_now / dy

                # if num_x > 1 and num_y == 1:
                #     fx1 = xstart + fsx/2
                #     fx2 = xend + fsx/2
                #     u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)

                #     fy1 = ystart + fsy/2
                #     fy2 = yend + fsy/2
                #     u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)

                if num_x > 1 and num_y == 1:
                    fy1 = ystart + fsy / 2
                    fy2 = yend + fsy / 2
                    u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)
                    u0 = u0.transpose()

                    fx1 = xstart + fsx / 2
                    fx2 = xend + fsx / 2
                    u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)

                elif num_x == 1 and num_y > 1:
                    fy1 = ystart + fsy / 2
                    fy2 = yend + fsy / 2
                    u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)
                    fx1 = xstart + fsx / 2
                    fx2 = xend + fsx / 2
                    u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)
                    u0 = u0.transpose()

                elif num_x == 1 and num_y == 1:
                    fy1 = ystart + fsy / 2
                    fy2 = yend + fsy / 2
                    u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)

                    fx1 = xstart + fsx / 2
                    fx2 = xend + fsx / 2
                    u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)

                elif num_x > 1 and num_y > 1:
                    fy1 = ystart + fsy / 2
                    fy2 = yend + fsy / 2
                    u0 = Bluestein_dft_xy(u0, fy1, fy2, fsy, num_y)

                    fx1 = xstart + fsx / 2
                    fx2 = xend + fsx / 2
                    u0 = Bluestein_dft_xy(u0, fx1, fx2, fsx, num_x)

                u0 = F0 * u0
                k_factor = z_now * dx * dy * self.wavelength

                if num_x == 1 and num_y == 1:
                    u_zs[i] = u0.mean() * k_factor
                elif num_x > 1 and num_y == 1:
                    u_zs[:, i] = u0[0, :] * k_factor
                elif num_x == 1 and num_y > 1:
                    u_zs[:, i] = u0[:, 0] * k_factor  # cambiado
                elif num_x > 1 and num_y > 1:
                    u_zs[:, :, i] = u0 * k_factor

            if num_x == 1 and num_y == 1:
                u_out = Scalar_field_Z(z, self.wavelength)
                u_out.u = 1j * u_zs
                return u_out

            elif num_x > 1 and num_y == 1:
                u_out = Scalar_field_XZ(xout, z, self.wavelength)
                u_out.u = 1j * u_zs.transpose()
                return u_out

            elif num_x == 1 and num_y > 1:
                u_out = Scalar_field_XZ(yout, z, self.wavelength)
                u_out.u = 1j * u_zs.transpose()
                return u_out

            elif num_x > 1 and num_y > 1:
                from diffractio.scalar_fields_XYZ import Scalar_field_XYZ

                u_out = Scalar_field_XYZ(xout, yout, z, self.wavelength)
                u_out.u = 1j * u_zs
                return u_out

        return 1j * u_out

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
            plt.show()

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

        rango = image.max() - image.min()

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

        from scipy import ndimage

        mask = ~np.isnan(vals)
        nearest_indices = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)[0]
        vals = vals[nearest_indices]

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
            plt.ylabel("profile ({})".format(kind))
            plt.tight_layout()
            plt.xlim(s_line.min(), s_line.max())
            plt.ylim(image.min() - 0.01 * rango, image.max() + 0.01 * rango)
            plt.grid("on")
            plt.show()

        elif has_draw == 2:
            plt.figure()
            plt.plot(s_line, vals)
            plt.xlabel(r"s $(\mu m)$")
            plt.ylabel("profile ({})".format(kind))
            plt.xlim(s_line.min(), s_line.max())
            plt.ylim(image.min() - 0.01 * rango, image.max() + 0.01 * rango)
            plt.grid("on")
            plt.show()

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
            print(("x = {:2.3f} um, y = {:2.3f} um".format(pos_x, pos_y)))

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
            plt.show()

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
            length (float | None, optional): Length of the profile in cycles/mm. If None, uses full range. Defaults to None.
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

        if length is not None:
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

        if np.isnan(mtf_rad[0]):
            mtf_rad[0] = mtf_rad[1]

        mtf_rad = np.nan_to_num(mtf_rad)

        if has_draw is not None:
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
            length (float | None, optional): Length of the profile line (in cycles/mm). If None, uses full range. Defaults to None.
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
            ellipse = Ellipse(xy=(x_mean, y_mean), width=dy, height=dx, angle=-principal_axis / degrees)
            ellipse2 = Ellipse(xy=(x_mean, y_mean), width=dy / 2, height=dx / 2, angle=-principal_axis / degrees)

            ellipse3 = Ellipse(xy=(x_mean, y_mean), width=dy / 4, height=dx / 4, angle=-principal_axis / degrees)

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
            print(("x_mean = {:2.3f} um, y_mean = {:2.3f} um").format(x_mean, y_mean))
            print(
                ("x2_mean = {:2.3f} um^2, y2_mean = {:2.3f} um^2, xy_mean = {:2.3f} um^2").format(
                    x2_mean, y2_mean, xy_mean
                )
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
            print(("average intensity={} W/m").format(average_intensity))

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

        print(("send_image_screen: max={}. min={}".format(image.max(), image.min())))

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
            u_salida = Scalar_field_XY(self.x, self.y, self.wavelength)
            u_salida.u = amplitude
            return u_salida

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
            u_salida = Scalar_field_XY(self.x, self.y, self.wavelength)
            u_salida.u = phase
            return u_salida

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
            u_salida = Scalar_field_XY(self.x, self.y, self.wavelength)
            u_salida.u = only_amplitude
            return u_salida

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

        TODO: Check and pass to utils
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
            cn = Scalar_field_XY(self.x, self.y, self.wavelength)
            cn.u = u_binarized
            return cn

    @check_none("u", raise_exception=bool_raise_exception)
    def discretize(
        self,
        kind: str = "amplitude",
        num_levels: int = 2,
        factor: float = 1,
        phaseInicial: float = 0,
        new_field: bool = True,
        matrix: bool = False,
    ):
        """Discretize in a number of levels equal to num_levels.

        Args:
            kind (str): "amplitude" o "phase"
            num_levels (int): number of levels for the discretization
            factor (float): from the level, how area is binarized. if 1 everything is binarized,
            phaseInicial (float): *
            new_field (bool): if True returns new field
            matrix (bool): if True it returns a matrix

        Returns:
            Scalar_field_XY: if new_field is True returns Scalar_field_XY

        TODO: Check and pass to utils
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
                abajo = amplitude * 256 > center - dist / 2
                arriba = amplitude * 256 <= center + dist / 2
                Trues = abajo * arriba
                discretized_image[Trues] = center / 256

            u_binarized = discretized_image * phase

        if kind == "phase":
            ang = np.angle(self.get_phase(matrix=True, new_field=False)) + phaseInicial + np.pi
            ang = ang % (2 * np.pi)
            amplitude = self.get_amplitude(matrix=True, new_field=False)

            heights = np.linspace(0, 2 * np.pi, num_levels + 1)

            dist = factor * (heights[1] - heights[0])

            discretized_image = np.exp(1j * ang)

            for i in range(num_levels + 1):
                center = heights[i]
                abajo = ang > (center - dist / 2)
                arriba = ang <= (center + dist / 2)
                Trues = abajo * arriba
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
            cn = Scalar_field_XY(self.x, self.y, self.wavelength)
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
    def surface_detection(
        self, mode: int = 1, min_incr: float = 0.1, has_draw: bool = False
    ):  # -> tuple[ndarray[Any, dtype[float[Any]]] | Any, ndarray[A...:
        """detect edges of variation in refractive index.

        Args:
            mode (int): 1 or 2, algorithms for surface detection: 1-gradient, 2-diff
            min_incr (float): minimum incremental variation to detect
            has_draw (bool): If True draw.
        """
        y_new = self.y
        x_new = self.x
        n_new = self.n

        diff1 = gradient(np.abs(n_new), axis=0)
        diff2 = gradient(np.abs(n_new), axis=1)

        # if np.abs(diff1 > min_incr) or np.abs(diff2 > min_incr):
        t = np.abs(diff1) + np.abs(diff2)

        ix, iy = (t > min_incr).nonzero()

        self.borders = x_new[ix], y_new[iy]

        if has_draw:
            plt.figure()
            extension = [self.x[0], self.x[-1], self.y[0], self.y[-1]]
            plt.imshow(t.transpose(), extent=extension, aspect="auto", alpha=0.5, cmap="gray")

        return self.borders

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def get_RS_minimum_z(self, n: float = 1.0, quality: float = 1.0, verbose=True):
        """Determines the minimum available distance for RS algorithm. If higher or lower quality parameters is required you can add as a parameter

        Args:
            n (float): refractive index of the surrounding medium.
            quality (int, optional): quality. Defaults to 1.
            verbose (bool, optional): prints info. Defaults to True.

        Returns:
            z_min (float): z_min for quality_factor>quality
        """

        range_x = self.x[-1] - self.x[0]
        range_y = self.y[-1] - self.y[0]
        num_x = len(self.x)
        num_y = len(self.y)

        dx = range_x / num_x
        dy = range_y / num_y
        dr_real = np.sqrt(dx**2 + dy**2)
        rmax = np.sqrt(range_x**2 + range_y**2)

        factor = (
            ((quality * dr_real + rmax) ** 2 - (self.wavelength / n) ** 2 - rmax**2) / 2 * n / self.wavelength
        ) ** 2 - rmax**2

        if factor > 0:
            z_min = np.sqrt(factor)
            z_min = z_min / 2
        else:
            z_min = 0

        if verbose:
            if z_min > 1000:
                print("z min = {:2.2f} mm".format(z_min / mm))
            else:
                print("z min = {:2.2f} um".format(z_min))

        return z_min

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: Draw_XY_Options = "intensity",
        logarithm: float = 0.0,
        normalize: bool = False,
        title: str = "",
        filename: str = "",
        cut_value: float | None = None,
        has_colorbar: str = "",
        colormap_kind: str = "",
        reduce_matrix: str = "standard",
        percentage_intensity: float | None = None,
        **kwargs,
    ):
        """Draws  XY field.

        Args:
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase', ' 'field', 'real_field', 'refractive_index'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
            filename (str): if not '' stores drawing in file,
            cut_value (float): if provided, maximum value to show
            has_colorbar (bool): if True draws the colorbar
            percentage_intensity (None or number): If None it takes from CONF_DRAWING['percentage_intensity'], else uses this value
            reduce_matrix (str): 'standard'
        """

        if is_empty(reduce_matrix):
            pass
        else:
            self.reduce_matrix = reduce_matrix

        if kind == "intensity":
            id_fig, IDax, IDimage = self.__draw_intensity__(
                logarithm, normalize, title, cut_value, colormap_kind, **kwargs
            )
        elif kind == "amplitude":
            id_fig, IDax, IDimage = self.__draw_amplitude__(
                logarithm, normalize, title, cut_value, colormap_kind, **kwargs
            )
        elif kind == "phase":
            id_fig, IDax, IDimage = self.__draw_phase__(title, colormap_kind, percentage_intensity, **kwargs)
        elif kind == "field":
            id_fig = self.__draw_field__(
                logarithm, normalize, title, cut_value, colormap_kind, percentage_intensity, **kwargs
            )
            IDax = None
            IDimage = None
        elif kind == "real_field":
            id_fig, IDax, IDimage = self.__draw_real_field__(logarithm, normalize, title, cut_value, **kwargs)

        elif kind == "refractive_index":
            id_fig, IDax, IDimage = self.__draw_refractive_index__(title, cut_value, **kwargs)
        else:
            print("Accepted values:", Draw_XY_Options)

        if has_colorbar in ("horizontal", "vertical"):
            plt.colorbar(orientation=has_colorbar, shrink=0.5)

        plt.tight_layout()
        if filename != "":
            plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.05)

        return id_fig, IDax, IDimage

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def __draw_intensity__(
        self,
        logarithm: float = 0.0,
        normalize="maximum",
        title: str = "",
        cut_value: float | None = None,
        colormap_kind: str = "",
        **kwargs,
    ):
        """Draws intensity  XY field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
            cut_value (float): if provided, maximum value to show
        """

        amplitude, intensity, phase = field_parameters(self.u, has_amplitude_sign=True)
        if colormap_kind in ["", None, []]:
            colormap_kind = self.CONF_DRAWING["color_intensity"]
        intensity = normalize_draw(intensity, logarithm, normalize, cut_value)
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
        cut_value=1,
        colormap_kind: str = "",
        **kwargs,
    ):
        """Draws amplitude  XY field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
            cut_value (float): if provided, maximum value to show
        """

        amplitude, intensity, phase = field_parameters(self.u, has_amplitude_sign=True)
        amplitude = normalize_draw(amplitude, logarithm, normalize, cut_value)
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
            percentage_intensity = percentage_intensity_config

        phase[intensity < percentage_intensity * (intensity.max())] = 0

        if colormap_kind in ["", None, []]:
            colormap_kind = self.CONF_DRAWING["color_phase"]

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
        cut_value: float = 0.0,
        colormap_kind: str = "",
        percentage_intensity: float = 0.0,
        **kwargs,
    ):
        """Draws field  XY field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize(str):  False, 'maximum', 'area', 'intensity'
            title(str): title for the drawing
            cut_value(float): if provided, maximum value to show
        """

        amplitude, intensity, phase = field_parameters(self.u, has_amplitude_sign=True)
        intensity = reduce_matrix_size(self.reduce_matrix, self.x, self.y, intensity)
        phase = reduce_matrix_size(self.reduce_matrix, self.x, self.y, phase)

        if percentage_intensity is None:
            percentage_intensity = percentage_intensity_config

        phase[intensity < percentage_intensity * (intensity.max())] = 0

        xsize, ysize = rcParams["figure.figsize"]

        # plt.figure(figsize=(2 * xsize, 2 * ysize))
        plt.figure()
        plt.suptitle(title)
        extension = [self.x[0], self.x[-1], self.y[0], self.y[-1]]

        intensity = normalize_draw(intensity, logarithm, normalize, cut_value)

        plt.subplot(1, 2, 1)

        h1 = plt.imshow(intensity, interpolation="bilinear", aspect="auto", origin="lower", extent=extension)
        plt.xlabel(r"$x  (\mu m)$")
        plt.ylabel(r"$y  (\mu m)$")
        plt.colorbar(orientation="horizontal", shrink=0.66, pad=0.1)

        plt.axis("scaled")
        plt.axis(extension)
        plt.title("intensity")
        h1.set_cmap(self.CONF_DRAWING["color_intensity"])
        # if self.type == 'Scalar_mask_XY':
        #     plt.clim(0, 1)

        plt.subplot(1, 2, 2)
        phase = phase / degrees

        # elimino la fase en la visualicion cuando no hay campo
        h2 = plt.imshow(phase, interpolation="bilinear", aspect="auto", origin="lower", extent=extension)
        plt.xlabel(r"$x  (\mu m)$")
        plt.ylabel(r"$y  (\mu m)$")
        plt.colorbar(orientation="horizontal", shrink=0.66, pad=0.1)

        plt.axis("scaled")
        plt.axis(extension)
        plt.title("phase")
        plt.clim(-180, 180)
        h2.set_cmap(self.CONF_DRAWING["color_phase"])  #
        plt.subplots_adjust(0.01, 0.01, 0.99, 0.95, 0.35, 0.35)
        return (h1, h2)

    def __draw_real_field__(
        self,
        logarithm: float = 0.0,
        normalize: str = "maximum",
        cut_value: float | None = 1,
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
            cut_value(float): if provided, maximum value to show
        """
        if percentage_intensity is None:
            percentage_intensity = percentage_intensity_config

        rf = np.real(self.u)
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
        self, title: str = "", cut_value: float | None = None, colormap_kind: str = "", **kwargs
    ):
        """Draws refractive index, normally coming from  XYZ field.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
            cut_value (float): if provided, maximum value to show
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
            ax.set_title(r"$z = {:2.0f} \mu m$".format(zs[i]))
            return i

        ani = animation.FuncAnimation(fig, animate, list(range(0, len(zs), frames_reduction)), interval=25, blit=False)

        fps = int(len(zs) / (time_video * frames_reduction))

        ani.save(filename, fps=fps, dpi=dpi)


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
    X = bk.asarray(xext)[None, None, :]
    Y = bk.asarray(yext)[None, :, None]
    Z = bk.asarray(np.asarray(zs, dtype=float))[:, None, None]
    if zs[0] > 0:
        kernel = kernelRS(X, Y, wavelength, Z, n, kind=kind, xp=xp)
    else:
        kernel = kernelRSinverse(X, Y, wavelength, Z, n, kind=kind, xp=xp)

    # padded with zeros, and the FFTs computed on the same array: fewer large arrays at the same time
    H = xp.zeros((len(zs), *shape), dtype=complex)
    H[:, : 2 * ny - 1, : 2 * nx - 1] = kernel
    del kernel
    H = bk.fft2(H, overwrite_x=True)
    H *= U_fft
    H = bk.ifft2(H, overwrite_x=True)
    return H[:, ny - 1 : 2 * ny - 1, nx - 1 : 2 * nx - 1] * (dx * dy)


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


def _kernel_RS(X, Y, wavelength: float, z, n: float, kind: str, xp, sign: int):
    """Internal: kernel of RS, direct (sign=1) or inverse (sign=-1):

        1 / (2 pi) * exp(sign i k R) * A / R**2 * (1 / R - sign i k),   R = sqrt(X**2 + Y**2 + z**2)

    with A = z, X, Y or R for kind = 'z', 'x', 'y' or '0'.
    In the CPU the formula is evaluated with numexpr, with all the threads and without intermediate arrays
    (10 times faster than numpy for large fields).
    """
    if kind not in ("z", "x", "y", "0"):
        raise ValueError(f"kind must be 'z', 'x', 'y' or '0', not {kind!r}")
    k = 2 * np.pi * n / wavelength
    ik = sign * 1j * k
    c = 1 / (2 * np.pi)
    A = {"z": "z", "x": "X", "y": "Y", "0": "R"}[kind]
    formula = f"c * exp(ik * R) * {A} / R**2 * (1 / R - ik)"

    if xp is np:
        import numexpr  # imported here: import diffractio stays fast

        R = numexpr.evaluate("sqrt(X**2 + Y**2 + z**2)", local_dict={"X": X, "Y": Y, "z": z})
        return numexpr.evaluate(formula, local_dict={"X": X, "Y": Y, "z": z, "R": R, "ik": ik, "c": c})

    # GPU: the same formula, step by step on the same array, so that the large intermediate arrays
    # do not all exist at the same time (memory of the card)
    R = xp.sqrt(X**2 + Y**2 + z**2)
    H = ik * R
    xp.exp(H, out=H)  # exp(ik R)
    H *= {"z": z, "x": X, "y": Y, "0": R}[kind]  # exp(ik R) A
    T = H * R
    T *= ik
    H -= T  # exp(ik R) A (1 - ik R)
    del T
    R **= 3
    H /= R  # exp(ik R) A (1 - ik R) / R**3 = exp(ik R) A / R**2 (1 / R - ik)
    H *= c
    return H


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
    """_summary_

    Args:
        range_x (float): range_x
        range_y (float): range_y
        num_x (int): num_x
        num_y (int): num_y
        z (float): z
        wavelength (float): wavelength
        n (float): refractive index
        quality (int, optional): quality. Defaults to 1.
        verbose (bool, optional): prints info. Defaults to True.

    Returns:
        z_min (float): z_min for quality_factor>quality
    """

    dx = range_x / num_x
    dy = range_y / num_y
    dr_real = np.sqrt(dx**2 + dy**2)
    rmax = np.sqrt(range_x**2 + range_y**2)

    factor = (((quality * dr_real + rmax) ** 2 - (wavelength / n) ** 2 - rmax**2) / 2 * n / wavelength) ** 2 - rmax**2

    if factor > 0:
        zmin = np.sqrt(factor)
        zmin = zmin / 2
    else:
        zmin = 0

    if verbose:
        print("z min = {:2.2f}".format(zmin))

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
    """Determine the quality factor for RS algorithm

    Args:
        range_x (float): range_x
        range_y (float): range_y
        num_x (int): num_x
        num_y (int): num_y
        z (float): z
        wavelength (float): wavelength
        n (float): refractive index
        verbose (bool, optional): prints info. Defaults to True.


    Returns:
        _type_: _description_
    """

    dx = range_x / num_x
    dy = range_y / num_y
    dr_real = np.sqrt(dx**2 + dy**2)
    rmax = np.sqrt(range_x**2 + range_y**2)

    dr_ideal = np.sqrt((wavelength / n) ** 2 + rmax**2 + 2 * (wavelength / n) * np.sqrt(rmax**2 + z**2)) - rmax
    quality = dr_ideal / dr_real
    quality = quality * 2

    if verbose:
        print("Quality factor = {:2.2f}".format(quality))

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
    xi = np.searchsorted(x, x_coords) - 1
    yi = np.searchsorted(y, y_coords) - 1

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
