# !/usr/bin/env python3


# ----------------------------------------------------------------------
# Name:        scalar_fields_Z.py
# Purpose:     Class for unidimensional scalar fields in the z-axis
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------

"""
Scalar_field_Z: scalar field along the axis z, for example on the axis of a lens.

Created with ``Diffractio("scalar", "field", z=z, wavelength=wavelength)``.

Lengths are in micrometres (um = 1). u has the shape of z.

Main attributes:

    * z (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * u (numpy.array): complex field.
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``conjugate``, ``normalize``, ``cut_resample``,
      ``oversampling``, ``save_data``, ``load_data``
    * Parameters: ``intensity``, ``average_intensity``, ``FWHM1D``, ``DOF``
    * Drawing: ``draw``
"""

import copy
import multiprocessing

from numpy import angle, exp, pi, shape, zeros

from typing import get_args

from .__init__ import degrees, mm, np, plt
from .config import Draw_Z_Options, bool_raise_exception, get_scalar_options
from .utils_common import add, check_none, get_date, get_instance_size_MB, get_scalar, oversampling, rmul
from .utils_drawing import normalize_draw
from .utils_math import cut_resample_arrays
from .utils_optics import FWHM1D, field_parameters, normalize_field
from .utils_save import load_into, save_object
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt

num_max_processors = multiprocessing.cpu_count()


class Scalar_field_Z:
    """Class for unidimensional scalar fields in z axis.

    Args:
        z (numpy.array): linear array with equidistant positions.
        wavelength (float): wavelength of the incident field
        n_background (float): refractive index of background
        info (str): String with info about the simulation

    Attributes:
        self.z (numpy.array): Linear array with equidistant positions.
            The number of data is preferibly :math:`2^n`.
        self.wavelength (float): Wavelength of the incident field.
        self.u (numpy.array): Complex field. The size is equal to self.z.
        self.quality (float): Quality of RS algorithm.
        self.info (str): Description of data.
        self.type (str): Class of the field.
        self.date (str): Date when performed.
    """

    def __init__(
        self, z: NDArrayFloat | None = None, wavelength: float | None = None, n_background: float = 1.0, info: str = ""
    ):
        self.z = z
        self.wavelength = wavelength
        self.n_background = n_background
        if z is not None:
            self.u = zeros(shape(self.z), dtype=complex)
        else:
            self.u = None
        self.quality = 0
        self.info = info
        self.type = "Scalar_field_Z"
        self.date = get_date()

    @check_none("z", "u", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents main data of the attributes."""

        Imin = (np.abs(self.u) ** 2).min()
        Imax = (np.abs(self.u) ** 2).max()
        phase_min = (np.angle(self.u)).min() / degrees
        phase_max = (np.angle(self.u)).max() / degrees
        print(f"{self.type}\n - z:  {self.z.shape},   u:  {self.u.shape}")
        print(
            f" - zmin:       {self.z[0]:2.2f} um,  zmax:      {self.z[-1]:2.2f} um,  Dz:   {self.z[1] - self.z[0]:2.2f} um"
        )
        print(f" - Imin:       {Imin:2.2f},     Imax:      {Imax:2.2f}")
        print(f" - phase_min:  {phase_min:2.2f} deg, phase_max: {phase_max:2.2f} deg")

        print(f" - wavelength: {self.wavelength:2.2f} um")
        print(f" - date:       {self.date}")
        if self.info != "":
            print(f" - info:       {self.info}")
        return ""

    @check_none("z", "u", raise_exception=bool_raise_exception)
    def __add__(self, other):
        """Adds two Scalar_field_Z.

        Args:
            other (Scalar_field_Z): 2nd field to add

        Returns:
            Scalar_field_Z: `u3 = u1 + u2`
        """

        u = add(self, other, kind="source")

        return u

    @check_none("z", "u", raise_exception=bool_raise_exception)
    def __sub__(self, other):
        """Subtract two Scalar_field_x. For example two light sources or two masks.

        Args:
            other (Scalar_field_X): field to subtract

        Returns:
            Scalar_field_X: `u3 = u1 - u2`

        """

        u3 = Scalar_field_Z(self.z, self.wavelength)
        u3.u = self.u - other.u
        return u3

    @check_none("z", "u", raise_exception=bool_raise_exception)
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

        t = rmul(self, number, kind="amplitude")

        return t

    @check_none("z", "u", raise_exception=bool_raise_exception)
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

    def size(self, verbose: bool = False):
        """returns the size of the instance in MB.

        Args:
            verbose (bool, optional): prints size in Mb. Defaults to False.

        Returns:
            float: size in MB
        """

        return get_instance_size_MB(self, verbose)

    @check_none("z", "u", raise_exception=bool_raise_exception)
    def duplicate(self, clear: bool = False):
        """Duplicates the instance"""
        new_field = copy.deepcopy(self)
        if clear is True:
            new_field.clear_field()
        return new_field

    @check_none("u", raise_exception=bool_raise_exception)
    def conjugate(self, new_field: bool = True):
        """Conjugates the field"""

        if new_field is True:
            u_new = self.duplicate()
            u_new.u = np.conj(self.u)
            return u_new
        else:
            self.u = np.conj(self.u)

    @check_none("u", raise_exception=bool_raise_exception)
    def clear_field(self):
        """Removes the field so that self.u = 0."""
        self.u = np.zeros_like(self.u, dtype=complex)

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the Scalar_field_Z in a file .npz, .mat or .h5 (chosen by the extension).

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
        """Loads in this Scalar_field_Z a file written by save_data (.npz, .mat or .h5).

        To load a file without creating the object first: Diffractio.load(filename).

        Args:
            filename (str): name of the file.
            verbose (bool): if True, prints the class, the description and the attributes loaded.

        Returns:
            (dict): information of the file: "class", "description", "date" and "diffractio_version".
        """
        return load_into(self, filename, verbose)

    @check_none("z", "u", raise_exception=bool_raise_exception)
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

    @check_none("u", raise_exception=bool_raise_exception)
    def get(self, kind: get_scalar_options):
        """Get parameters from Scalar field.

        Args:
            kind (str): 'intensity', 'phase', 'field'

        Returns:
            matrices with required values
        """

        data = get_scalar(self, kind)
        return data

    @check_none("z", "u", raise_exception=bool_raise_exception)
    def cut_resample(
        self,
        z_limits: tuple[float, float] | None = None,
        num_points: int | None = None,
        new_field: bool = False,
        interp_kind: str = "linear",
    ):
        """Cuts the field to the range z_limits and, with num_points, resamples it.

        The limits are included. Limits outside the field are clipped to its borders. Without num_points, the points
        of the field inside the limits are kept, without interpolation. With num_points, the field is interpolated at
        num_points equidistant points from the first limit to the second: its real and imaginary parts (the jumps of
        the phase from -pi to pi do not matter; with fewer than about 4 points per wavelength, its modulus by
        itself, without false fringes: see utils_math.cut_resample_arrays).

        Args:
            z_limits (float, float): (z0, z1) limits. None or '': the whole field.
            num_points (int): new number of points. None, 0 or '': no resampling, only cut.
            new_field (bool): if True returns a new Scalar_field_Z; if False the field is changed.
            interp_kind (str): 'linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic' (see scipy interp1d).

        Returns:
            Scalar_field_Z if new_field is True, else None.
        """
        (z_new,), arrays = cut_resample_arrays([self.z], {"u": self.u}, [z_limits], num_points, interp_kind)

        if new_field is True:
            field = Scalar_field_Z(z=z_new, wavelength=self.wavelength, n_background=self.n_background)
            field.u = arrays["u"]
            return field

        self.z = z_new
        self.u = arrays["u"]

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

    @check_none("u", raise_exception=bool_raise_exception)
    def intensity(self):
        """Intensity.

        Returns:
            (numpy.array): Intensity
        """

        intensity = np.abs(self.u) ** 2
        return intensity

    @check_none("u", raise_exception=bool_raise_exception)
    def average_intensity(self, verbose: bool = False):
        """Returns the average intensity as: (np.abs(self.u)**2).sum() / num_data

        Args:
            verbose (bool): If True it prints the value of the average intensity.

        Returns:
            (float): average intensity.
        """
        average_intensity = (np.abs(self.u) ** 2).mean()
        if verbose is True:
            print("average intensity={} W/m").format(average_intensity)

        return average_intensity

    @check_none("z", "u", raise_exception=bool_raise_exception)
    def FWHM1D(self, percentage: float = 0.5, remove_background: bool = None, has_draw: bool = False):
        """
        FWHM1D

        Args:
            percentage (float): value between 0 and 1. 0.5 means that the width is computed at half maximum.
            remove_background (str): 'min', 'mean', None
            has_draw (bool): If true it draws

        Returns:
            width (float): width, in this z case: DOF

        """

        intensities = np.abs(self.u) ** 2

        width = FWHM1D(self.z, intensities, percentage, remove_background, has_draw)

        return np.squeeze(width)

    @check_none("z", "u", raise_exception=bool_raise_exception)
    def DOF(self, percentage: float = 0.5, remove_background: str | None = None, has_draw: bool = False):
        """Determines Depth-of_focus (DOF) in terms of the width at different distances

        Args:
            percentage (float): value between 0 and 1. 0.5 means that the width is computed at half maximum.
            remove_background (str): 'min', 'mean', None
            has_draw (bool): If true it draws

        Returns:
            width (float): width, in this z case: D

        References:

            B. E. A. Saleh and M. C. Teich, Fundamentals of photonics. john Wiley & sons, 2nd ed. 2007. Eqs (3.1-18) (3.1-22) page 79

        Returns:

            (float): Depth of focus
            (float): beam waist
            (float, float, float): positions (z_min, z_0, z_max) of the depth of focus
        """

        return self.FWHM1D(percentage, remove_background, has_draw)

    def draw(
        self,
        kind: Draw_Z_Options = "intensity",
        logarithm: float = 0.0,
        normalize: bool = False,
        cut_value: float | None = None,
        z_scale: str = "um",
        unwrap: bool = False,
        filename: str = "",
    ):
        """Draws z field. There are several data from the field that are extracted, depending of 'kind' parameter.

        Args:
            kind (str): type of drawing: 'amplitude', 'intensity', 'field', 'phase'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
            unwrap (bool): If True, unwraps the phase.
            filename (str): if not '' stores drawing in file,
        """

        if self.z is None:
            raise ValueError("draw: self.z is None")
        if kind not in get_args(Draw_Z_Options):
            raise ValueError(f"draw: kind {kind!r} does not exist. Use one of {get_args(Draw_Z_Options)}")
        if z_scale == "mm":
            z_drawing = self.z / mm
            zlabel = r"$z\,(mm)$"

        else:
            z_drawing = self.z
            zlabel = r"$z\,(\mu m)$"

        amplitude, intensity, phase = field_parameters(self.u)

        if unwrap:
            phase = np.unwrap(phase)

        plt.figure()

        if kind == "intensity":
            y = intensity
        elif kind == "phase":
            y = phase
        elif kind in ("amplitude", "field"):
            y = amplitude

        if kind in ("intensity", "amplitude", "field"):
            y = normalize_draw(y, logarithm, normalize, cut_value)

        if kind == "field":
            plt.subplot(211)
            plt.plot(z_drawing, y, "k", lw=2)
            plt.xlabel(zlabel)
            plt.ylabel(r"$A\,(arb.u.)$")
            plt.xlim(left=z_drawing[0], right=z_drawing[-1])
            plt.ylim(bottom=0)

            plt.subplot(212)
            plt.plot(z_drawing, phase, "k", lw=2)
            plt.xlabel(zlabel)
            plt.ylabel(r"$phase\,(radians)$")
            plt.xlim(left=z_drawing[0], right=z_drawing[-1])

        elif kind in ("amplitude", "intensity", "phase"):
            plt.plot(z_drawing, y, "k", lw=2)
            plt.xlabel(zlabel)
            plt.ylabel(kind)
            plt.xlim(left=z_drawing[0], right=z_drawing[-1])

        if filename != "":
            plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)

        if kind == "intensity":
            plt.ylim(bottom=0)

        elif kind == "phase":
            if unwrap == False:
                plt.ylim(-pi, pi)
