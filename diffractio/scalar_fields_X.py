# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_fields_X.py
# Purpose:     Class and functions for unidimensional scalar fields
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_field_X: scalar field along x.

Created with ``Diffractio("scalar", "field", x=x, wavelength=wavelength)``. It is the parent of
Scalar_source_X and Scalar_mask_X, which have all its methods.

Lengths are in micrometres (um = 1). u has the shape of x.

Main attributes:

    * x (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * u (numpy.array): complex field.
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``conjugate``, ``normalize``, ``cut_resample``,
      ``oversampling``, ``save_data``, ``load_data``
    * Masks: ``insert_mask``, ``insert_array_masks``, ``repeat_structure``, ``pupil``, ``filter``,
      ``inverse_amplitude``, ``inverse_phase``
    * Propagation: ``fft``, ``ifft``, ``RS``, ``PWD``, ``CZT``, ``CZT_points``, ``CZT_angular``, ``WPM``,
      ``to_far_field``
    * Parameters: ``intensity``, ``average_intensity``, ``encircled_energy``, ``radius_encircled_energy``,
      ``MTF``, ``degree_of_paraxiality``, ``get_RS_minimum_z``, ``get_edges``
    * Drawing: ``draw``

Functions of the module: ``kernelRS``, ``kernelRSinverse``, ``kernelFresnel``, ``PWD_kernel``,
``WPM_schmidt_kernel``, ``quality_factor``, ``polychromatic_multiprocessing``,
``extended_source_multiprocessing``, ``extended_polychromatic_source``.
"""
# flake8: noqa

import copy
import multiprocessing
import time
import warnings

from numpy import angle, concatenate, pi, shape, sqrt
from numpy.lib.scimath import sqrt as csqrt
from scipy.fft import fft, fftshift, ifft, ifftshift
from scipy.interpolate import interp1d, make_interp_spline

from typing import get_args

from .__init__ import degrees, mm, np, plt
from .backend import fast_len, get_backend
from .backend import hankel1 as hankel1_xp
from .config import Draw_X_Options, bool_raise_exception, get_scalar_options
from .utils_common import (
    add,
    check_none,
    get_date,
    get_instance_size_MB,
    get_scalar,
    oversampling,
    print_progress,
    rmul,
    warn_user,
)
from .utils_drawing import normalize_draw
from .utils_math import (
    PWD_quality,
    WPM_POWER_TOLERANCE_SCALAR,
    WPM_damping,
    absorbing_edges_option,
    ExactAxis,
    chirp_z_sum,
    czt_phase_error,
    cut_resample_arrays,
    extend_field,
    fft_filter,
    get_edges,
    get_k,
    index_on_plane,
    nearest,
    nearest2,
    outside_padding,
    padded_coordinates,
    planes_with_edges,
    reduce_to_1,
    uniform_step,
    warn_PWD_quality,
    warn_RS_quality,
    warn_WPM_cost,
    warn_WPM_power,
)
from .utils_multiprocessing import execute_multiprocessing
from .utils_optics import degree_of_paraxiality, field_parameters, normalize_field
from .utils_optics import encircled_energy as _encircled_energy
from .utils_optics import radius_encircled_energy as _radius_encircled_energy
from .utils_save import load_into, save_object
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt

num_max_processors = multiprocessing.cpu_count()



def fft_axis(x: NDArrayFloat, wavelength: float, focal: float | None = None, shift: bool = True) -> NDArrayFloat:
    """Coordinates of the FFT of a field sampled at x: frequencies fftfreq(N, dx) times wavelength (directions,
    sin(theta)) or times wavelength * focal (positions at the focal plane of a lens).

    Args:
        x (np.array): equispaced positions of the field.
        wavelength (float): wavelength.
        focal (float | None): None for directions, or focal length of a lens for positions.
        shift (bool): if True, centred order (fftshift), zero at the index N//2; if False, order of numpy.fft.

    Returns:
        np.array: coordinates of the FFT.
    """
    frequencies = np.fft.fftfreq(len(x), x[1] - x[0])
    if shift:
        frequencies = np.fft.fftshift(frequencies)
    scale = wavelength if focal is None else wavelength * focal
    return frequencies * scale


def fft_focal(focal: float | None, z: float | None) -> float | None:
    """Focal length of fft and ifft, with the deprecated name z (B181).

    Args:
        focal (float | None): focal length of the lens; None for directions.
        z (float | None): deprecated name of focal. z = 0 meant directions in Scalar_field_X and kept the
            coordinates in Scalar_field_XY; now it gives the directions.

    Returns:
        float | None: focal length, or None for directions.
    """
    if z is not None:
        if focal is not None:
            raise TypeError("fft and ifft: give focal, not focal and z.")
        warnings.warn(
            "The parameter z of fft and ifft is deprecated: use focal (focal length of the lens, None for directions).",
            DeprecationWarning,
            stacklevel=4,
        )
        return z if z else None
    if focal is not None and focal == 0:
        raise ValueError("fft and ifft: focal = 0 is not a lens. Use focal=None for directions, sin(theta).")
    return focal


class Scalar_field_X:
    """Class for unidimensional scalar fields.

    Args:
        x (numpy.array): linear array with equidistant positions.
            The number of data is preferibly :math:`2^n` .
        wavelength (float): wavelength of the incident field
        n_background (float): refractive index of background
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): Linear array with equidistant positions.
            The number of data is preferibly :math:`2^n`.
        self.wavelength (float): Wavelength of the incident field.
        self.u (numpy.array): Complex field. The size is equal to self.x.
        self.quality (float): Quality of RS algorithm.
        self.info (str): Description of data.
        self.type (str): Class of the field.
        self.date (str): Date when performed.
    """

    def __init__(self, x: NDArrayFloat | None = None, wavelength: float = 0, n_background: float = 1.0, info: str = ""):
        self.x = x
        self.wavelength = wavelength
        self.n_background = n_background
        if x is not None:
            self.u = np.zeros(shape(self.x), dtype=complex)
        else:
            self.u = None

        self.quality = 0
        self.info = info
        self.type = "Scalar_field_X"
        self.date = get_date()

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents main data of the attributes."""

        Imin = (np.abs(self.u) ** 2).min()
        Imax = (np.abs(self.u) ** 2).max()
        phase_min = (np.angle(self.u)).min() / degrees
        phase_max = (np.angle(self.u)).max() / degrees
        print(f"{self.type}\n - x:  {self.x.shape},   u:  {self.u.shape}")
        print(
            f" - xmin:       {self.x[0]:2.2f} um,  xmax:      {self.x[-1]:2.2f} um,  Dx:   {self.x[1] - self.x[0]:2.2f} um"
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
            - 'source': adds the fields as they are
            - 'mask': adds the fields as complex numbers and then normalizes so that the maximum amplitude is 1.
            - 'phases': adds the phases and then normalizes so that the maximum amplitude is 1.
            - 'np_overlap': adds the fields as they are. If the sum of the amplitudes is greater than 1, an error is produced
            - 'distances': adds the fields as they are. If the fields overlap, the field with the smallest distance is kept.

        Returns:
            Scalar_field_X:
        """

        if self.type == "Scalar_mask_X":
            t = add(self, other, kind="mask")
        else:  # Scalar_source_X and Scalar_field_X
            t = add(self, other, kind="source")

        return t

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def add(self, other, kind):
        """Adds two Scalar_field_x. For example two light sources or two masks.

        Args:
            other (Vector_field_X): 2nd field to add
            kind (str): instruction how to add the fields: ['source', 'mask', 'phases', 'no_overlap', 'distances'].
                - 'source': adds the fields as they are
                - 'mask': adds the fields as complex numbers and then normalizes so that the maximum amplitude is 1.
                - 'phases': adds the phases and then normalizes so that the maximum amplitude is 1.
                - 'np_overlap': adds the fields as they are. If the sum of the amplitudes is greater than 1, an error is produced
                - 'distances': adds the fields as they are. If the fields overlap, the field with the smallest distance is kept.

        Returns:
            Scalar_field_X: `u3 = u1 + u2`
        """

        t = add(self, other, kind)

        return t

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def __sub__(self, other):
        """Subtract two Scalar_field_x. For example two light sources or two masks.

        Args:
            other (Scalar_field_X): field to subtract

        Returns:
            Scalar_field_X: `u3 = u1 - u2`
        """

        u3 = Scalar_field_X(self.x, self.wavelength, self.n_background)
        u3.u = self.u - other.u
        return u3

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def __mul__(self, other):
        """Multiply two fields. For example  :math: `u_1(x)= u_0(x)*t(x)`

        Args:
            other (Scalar_field_X): field to multiply

        Returns:
            Scalar_field_X: :math: `u_1(x)= u_0(x)*t(x)`
        """

        new_field = Scalar_field_X(self.x, self.wavelength, self.n_background)
        new_field.u = self.u * other.u
        return new_field

    @check_none("x", "u", raise_exception=bool_raise_exception)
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

        if self.type == "Scalar_mask_X":
            t = rmul(self, number, kind="intensity")
        else:  # Scalar_source_X and Scalar_field_X
            t = rmul(self, number, kind="amplitude")

        return t

    @check_none("x", "u", raise_exception=bool_raise_exception)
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

    @check_none("u")
    def conjugate(self, new_field: bool = True):
        """Conjugates the field"""

        if new_field is True:
            u_new = self.duplicate()
            u_new.u = np.conj(self.u)
            return u_new
        else:
            self.u = np.conj(self.u)

    @check_none("x", "u")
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

    def duplicate(self, clear: bool = False):
        """Duplicates the instance

        Args:
            clear (bool): If True, clears the self.u argument, else it keeps the same than in self.

        Returns
            new_instance (scalar_field_X): duplicated instance.
        """

        new_field = copy.deepcopy(self)
        if clear is True:
            new_field.clear_field()
        return new_field

    def reduce_to_1(self):
        """All the values greater than 1 pass to 1. This is used for Scalar_masks when we add two masks."""

        self = reduce_to_1(self)

    @check_none("u", raise_exception=bool_raise_exception)
    def clear_field(self):
        """Removes the field so that self.u = 0."""
        self.u = np.zeros_like(self.u, dtype=complex)

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the Scalar_field_X in a file .npz, .mat or .h5 (chosen by the extension).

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
        """Loads in this Scalar_field_X a file written by save_data (.npz, .mat or .h5).

        To load a file without creating the object first: Diffractio.load(filename).

        Args:
            filename (str): name of the file.
            verbose (bool): if True, prints the class, the description and the attributes loaded.

        Returns:
            (dict): information of the file: "class", "description", "date" and "diffractio_version".
        """
        return load_into(self, filename, verbose)

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def cut_resample(
        self,
        x_limits: tuple[float, float] | None = None,
        num_points: int | None = None,
        new_field: bool = False,
        interp_kind: str = "linear",
    ):
        """Cuts the field to the range x_limits and, with num_points, resamples it.

        The limits are included. Limits outside the field are clipped to its borders. Without num_points, the points
        of the field inside the limits are kept, without interpolation. With num_points, the field is interpolated at
        num_points equidistant points from the first limit to the second: its real and imaginary parts (the jumps of
        the phase from -pi to pi do not matter; with fewer than about 4 points per wavelength, its modulus by
        itself, without false fringes: see utils_math.cut_resample_arrays).

        Args:
            x_limits (float, float): (x0, x1) limits. None or '': the whole field.
            num_points (int): new number of points. None, 0 or '': no resampling, only cut.
            new_field (bool): if True returns a new Scalar_field_X; if False the field is changed.
            interp_kind (str): 'linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic' (see scipy interp1d).

        Returns:
            Scalar_field_X if new_field is True, else None.
        """
        (x_new,), arrays = cut_resample_arrays([self.x], {"u": self.u}, [x_limits], num_points, interp_kind)

        if new_field is True:
            field = Scalar_field_X(x=x_new, wavelength=self.wavelength, n_background=self.n_background)
            field.u = arrays["u"]
            return field

        self.x = x_new
        self.u = arrays["u"]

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
            [self.u], self.x, None, self.wavelength, self.n_background, kind, vector=False, evanescent=evanescent
        )

    def encircled_energy(self, radii: NDArrayFloat | None = None, r0: float | str | None = None, power=None):
        """Fraction of the power of the beam inside a slit ``|x - x0|`` < radius of each radius.

        Args:
            radii (np.array or None): radii. None: 256 radii up to the size of the window.
            r0: center. None: centroid of the intensity; 'max': maximum of the intensity.
            power (float, field or None): power of the whole beam, for instance the field before focusing.
                None: the power inside the window, which overestimates the encircled energy when part of the
                light is outside the window.

        Returns:
            radii (np.array), encircled energy (np.array): fraction of the power, in [0, 1].
        """
        return _encircled_energy(self.intensity(), self.x, None, radii, r0, power, "circle")

    def radius_encircled_energy(self, fractions: float | NDArrayFloat = 0.5, r0: float | str | None = None, power=None):
        """Radius that encloses a fraction of the power of the beam (see encircled_energy).

        For a Gaussian beam the radius of 86.5 % (1 - exp(-2)) is its 1/e^2 radius w; the first dark ring of the
        Airy pattern encloses 83.8 %.

        Returns:
            float or np.array: radii for the fractions, nan if a fraction is not reached in the window.
        """
        return _radius_encircled_energy(self.intensity(), self.x, None, fractions, r0, power, "circle")

    def get(self, kind: get_scalar_options):
        """Get parameters from Scalar field.

        Args:
            kind (str): 'intensity', 'phase', 'field'

        Returns:
            matrices with required values
        """

        data = get_scalar(self, kind)
        return data

    def normalize(self, kind="amplitude", new_field: bool = False):
        """Normalizes the field so that intensity.max()=1.

        Args:
            kind (str): 'amplitude', or 'intensity'
            new_field (bool): If False the computation goes to self.u. If True a new instance is produced.

        Returns
            u (numpy.array): normalized optical field
        """
        return normalize_field(self, kind, new_field)

    @check_none("u", raise_exception=bool_raise_exception)
    def inverse_amplitude(self, new_field: bool = False):
        """Inverts the amplitude of the mask, phase is equal as initial

        Args:
            new_field (bool): If True it returns a Scalar_mask_X object, else, it modifies the existing object.


        Returns:
            Scalar_mask_X:  If new_field is True, it returns a Scalar_mask_X object.
        """
        from diffractio.scalar_masks_X import Scalar_mask_X

        amplitude = np.abs(self.u)
        phase = np.angle(self.u)

        new_amplitude = (1 - amplitude) * np.exp(1.0j * phase)

        if new_field is False:
            self.u = new_amplitude
        else:
            new = Scalar_mask_X(self.x, self.wavelength, self.n_background)
            new.u = new_amplitude
            return new

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def inverse_phase(self, new_field: bool = False):
        """Inverts the phase of the mask, amplitude is equal as initial

        Args:
            new_field (bool): If True it returns a Scalar_mask_X object, else, it modifies the existing object.


        Returns:
            Scalar_mask_X:  If new_field is True, it returns a Scalar_mask_X object.
        """

        amplitude = np.abs(self.u)
        phase = np.angle(self.u)

        new_amplitude = amplitude * np.exp(-1.0j * phase)

        if new_field is False:
            self.u = new_amplitude
        else:
            from .scalar_masks_X import Scalar_mask_X

            new = Scalar_mask_X(self.x, self.wavelength, self.n_background)
            new.u = new_amplitude
            return new

    @check_none("u", raise_exception=bool_raise_exception)
    def filter(self, size: float):
        """Filters the field with a slit of a certain size.

        Args:
            size (float): size of mask for filtering
        """

        from .scalar_masks_X import Scalar_mask_X  # Do not write up

        slit = Scalar_mask_X(self.x, self.wavelength, self.n_background)
        slit.slit(x0=(self.x[0] + self.x[-1]) / 2, size=size)  # at the center of the array
        self.u = fft_filter(self.u, slit.u)

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def insert_mask(self, t1, x0_mask1: float, clean: bool = True, kind_position: str = "left"):
        """Insert mask t1 in mask self. It is performed using interpolation.

        Args:
            t1 (Scalar_field_X): field X (shorter)
            x0_mask1 (float): location of starting point at t0 of init point of t1.
            clean (bool): if True remove previous fields, else substitute
            kind_position (str):  'left' 'center'
        """

        # reallocating the mask
        if kind_position == "left":
            t1.x = t1.x - t1.x[0] + x0_mask1
        elif kind_position == "center":
            t1.x = t1.x - (t1.x[0] + t1.x[-1]) / 2 + x0_mask1

        # interpolation is different for real and imag
        f_interp_real = interp1d(t1.x, np.real(t1.u), kind="nearest", bounds_error=False, fill_value=0)

        f_interp_imag = interp1d(t1.x, np.imag(t1.u), kind="nearest", bounds_error=False, fill_value=0)

        # interpolates all the range
        u_new_real = f_interp_real(self.x)
        u_new_imag = f_interp_imag(self.x)
        u_new = u_new_real + 1j * u_new_imag

        if clean is True:
            self.clear_field()
            self.u = u_new
        else:
            i_pos = (self.x > t1.x[0]) * (self.x < t1.x[-1])
            self.u[i_pos] = u_new[i_pos]

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def pupil(self, x0, radius):
        """Place a pupil in the field.


        Args:
            x0 (float): center of pupil.
            radius (float): radius of pupil.

        """
        xmin = x0 - radius
        xmax = x0 + radius

        pupil = np.zeros_like(self.x)
        ix = (self.x < xmax) & (self.x > xmin)
        pupil[ix] = 1

        self.u = self.u * pupil

    def insert_array_masks(self, t1, x_pos, clean=True, kind_position="left"):
        """Insert several identical masks t1 in self.u according to positions x_pos

        Args:
            t1 (Scalar_field_X): mask to insert.
            x_pos (numpy.array): array with locations.
            clean (bool): eliminate preview fields in self.
            kind_position (str): 'left', 'center': positions are at left or center.
        """

        self.insert_mask(t1, x_pos[0], clean=clean, kind_position=kind_position)

        for xi in x_pos[1:]:
            self.insert_mask(t1, xi, clean=False, kind_position=kind_position)

    def repeat_structure(self, num_repetitions, position="center", new_field=True):
        """Repeat the structure n times.

        Args:
            num_repetitions (int): Number of repetitions of the mask
            position (string or number): 'center', 'previous' or initial position. Initial x
            new_field (bool): If True, a new mask is produced, else, the mask is modified.

        """

        u0 = self.u
        x0 = self.x
        wavelength = self.wavelength

        u_new = np.tile(u0, num_repetitions)

        x_min = x0[0]
        x_max = x0[-1]

        x_new = np.linspace(num_repetitions * x_min, num_repetitions * x_max, num_repetitions * len(x0))

        if position == "center":
            center_x = (x_new[-1] + x_new[0]) / 2
            x_new = x_new - center_x
        elif position == "previous":
            x_new = x_new - x_new[0] + x0[0]

        elif isinstance(position, (int, float)):
            x_new = x_new - x_new[0] + position

        if new_field is True:
            t_new = Scalar_field_X(x=x_new, wavelength=wavelength, n_background=self.n_background)
            t_new.u = u_new
            return t_new
        else:
            self.u = u_new
            self.x = x_new

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def fft(
        self,
        focal: float | None = None,
        shift: bool = True,
        remove0: bool = False,
        matrix: bool = False,
        new_field: bool = False,
        verbose: bool = False,
        device: str | None = None,
        z: float | None = None,
    ):
        """Far field diffraction pattern using Fast Fourier Transform (FFT).

        Centred transform: the origin of x is the pixel N//2 (ifftshift before the FFT), so a field centred at
        x = 0 with even symmetry has a real transform, and ifft gives the field back. The coordinates of the
        output are fftshift(fftfreq(N, dx)) * wavelength (directions, sin(theta)) or * wavelength * focal
        (positions at the focal plane of a lens), see fft_axis.

        Args:
            focal (float | None): focal length of the lens (output in positions at its focal plane). If None, the
                output is in directions, sin(theta), and it is the discrete Fourier transform. With focal the
                output is the field at the focal plane (Fraunhofer, normalized, so it does not depend on the grid
                and the power is kept): u_f = 1 / sqrt(i wavelength f) sum u exp(-i k x x_f / f) dx, with the
                wavelength in the medium n_background.
            shift (bool): if True, fftshift is performed (zero frequency at the centre). If False, the values and
                the coordinates are in the order of numpy.fft (zero frequency at index 0, not sorted).
            remove0 (bool): if True, the zero frequency is removed
            matrix (bool):  if True only matrix is returned.  If False, returns Scalar_field_X
            new_field (bool): if True returns Scalar_field_X, else it puts in self
            verbose (bool): if True, prints info
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            z (float | None): deprecated, use focal.

        Returns:
            (array or Scalar_field_X or None): FFT of the input field
        """
        focal = fft_focal(focal, z)

        bk = get_backend(device)
        ttf1 = bk.fft(bk.ifftshift(bk.asarray(self.u)))

        if remove0 is True:
            ttf1[0] = 0

        if shift is True:
            ttf1 = bk.fftshift(ttf1)
        ttf1 = bk.to_numpy(ttf1)

        wavelength = self.wavelength / self.n_background  # wavelength in the medium
        if focal is not None:
            # field at the focal plane of a lens (Fraunhofer): u_f = 1 / sqrt(i wavelength f) sum u dx
            dx = self.x[1] - self.x[0]
            ttf1 = ttf1 * dx / np.sqrt(1j * wavelength * focal)

        if matrix is True:
            return ttf1

        x_new = fft_axis(self.x, wavelength, focal, shift)
        if verbose is True:
            print(f"focal={focal}")
            print(f"x0={x_new[0]},x1={x_new[-1]}")

        if new_field is True:
            field_output = Scalar_field_X(self.x, self.wavelength, self.n_background)
            field_output.u = ttf1
            field_output.x = x_new
            return field_output
        else:
            self.u = ttf1
            self.x = x_new

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def ifft(
        self,
        focal: float | None = None,
        shift: bool = True,
        remove0: bool = False,
        matrix: bool = False,
        new_field: bool = False,
        verbose: bool = False,
        device: str | None = None,
        z: float | None = None,
    ):
        """Inverse Fast Fourier Transform (ifft) of the field: the inverse of fft, with the same focal and shift,
        so fft and then ifft give the same field and the same coordinates.

        The output is centred (origin at the pixel N//2), with coordinates fftshift(fftfreq(N, dx)) * wavelength
        (* focal), see fft_axis.

        Args:
            focal (float | None): focal length of the lens, as in fft. If None, the input is in directions,
                sin(theta). With focal the output is divided by the factor of fft, so fft and then ifft give the
                same field.
            shift (bool): if True, the input is centred (as fft with shift=True); if False, in the order of numpy.fft.
            remove0 (bool): if True, the value at the origin of the output is removed
            matrix (bool):  if True only matrix is returned. If False, returns Scalar_field_X
            new_field (bool): if True returns Scalar_field_X, else it puts in self
            verbose (bool): if True, prints info
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            z (float | None): deprecated, use focal.

        Returns:
            (array or Scalar_field_X or None): inverse FFT of the input field
        """
        focal = fft_focal(focal, z)

        bk = get_backend(device)
        ttf1 = bk.asarray(self.u)
        if shift is True:
            ttf1 = bk.ifftshift(ttf1)
        ttf1 = bk.ifft(ttf1)

        if remove0 is True:
            ttf1[0] = 0

        ttf1 = bk.to_numpy(bk.fftshift(ttf1))

        wavelength = self.wavelength / self.n_background  # wavelength in the medium
        x_new = fft_axis(self.x, wavelength, focal, shift=True)
        if focal is not None:
            # inverse of fft: divided by the factor of fft, with the step at the lens
            dx = x_new[1] - x_new[0]
            ttf1 = ttf1 * np.sqrt(1j * wavelength * focal) / dx

        if matrix is True:
            return ttf1
        if verbose is True:
            print(f"x0={x_new[0]},x1={x_new[-1]}")

        if new_field is True:
            field_output = Scalar_field_X(self.x, self.wavelength, self.n_background)
            field_output.u = ttf1
            field_output.x = x_new
            return field_output
        else:
            self.u = ttf1
            self.x = x_new

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def _RS_(
        self,
        z: float,
        n: float,
        matrix: bool = False,
        new_field: bool = True,
        fast: bool = False,
        kind: str = "z",
        xout: float | None = None,
        verbose: bool = True,
        device: str | None = None,
        U_fft=None,
    ):
        r"""Rayleigh-Sommerfeld propagation to one output window of the same size as the input.

        The Rayleigh-Sommerfeld integral :math:`U(x,z)=\int U(\varsigma,0)\,h(x-\varsigma,z)\,d\varsigma`,
        with :math:`h(x,z)=\frac{ikz}{2r}H_1^{(1)}(kr)`, is computed as a Riemann sum by means of
        a linear convolution with FFT (Shen and Wang 2006, Eqs. 30-35). No Fresnel or paraxial
        approximation is made.

        The output window has the same number of points and the same step as self.x.
        It starts at `xout`.

        Args:
            z (float): distance to observation plane. If z<0 inverse propagation is executed.
            n (float): refractive index
            matrix (bool): if True returns a numpy.array with the result.
            new_field (bool): if False the computation goes to self.u. If True a new instance is produced
            fast (bool): Instead of using Hankel function for RS kernel uses its asymptotic expression
            kind (str): 'z', 'x' or '0': kernel (see kernelRS)
            xout (float): first position of the output window. If None, self.x[0].
            verbose (bool): if True it writes to shell
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            U_fft (array | None): FFT of the field padded to RS_fft_size, in the device. RS computes it
                once for all the windows. If None, it is computed here.

        Returns:
            (Scalar_field_X or numpy.array or None)

        Note:
            self.quality > 1 means that the sampling is fine enough (see RS_quality).

        References:
            F. Shen and A. Wang, "Fast-Fourier-transform based numerical integration method for the Rayleigh-Sommerfeld diffraction formula," Appl. Opt., vol. 45, no. 6, pp. 1102-1110, 2006.
        """

        if xout is None:
            xout = self.x[0]

        xout = self.x + xout - self.x[0]

        dx = self.x[1] - self.x[0]

        # x - varsigma for all pairs (Shen 2006, Eq. 35)
        xext = concatenate((xout[0] - self.x[:0:-1], xout - self.x[0]))

        self.quality = RS_quality(np.abs(xext).max(), z, self.wavelength / n, dx)

        if U_fft is None:  # called alone: RS checks all its windows together
            warn_RS_quality(self.quality, verbose)

        bk = get_backend(device)
        if U_fft is None:
            U_fft = bk.fft(bk.asarray(self.u), n=self.RS_fft_size())
        u_out = RS_planes(U_fft, xext, [z], self.wavelength, n, kind, fast, bk)[0]
        u_out = bk.to_numpy(u_out)

        if matrix is True:
            return u_out

        if new_field is True:
            field_output = Scalar_field_X(xout, self.wavelength, n)
            field_output.u = u_out
            field_output.quality = self.quality
            return field_output
        else:
            self.x = xout
            self.u = u_out

    def RS_fft_size(self) -> int:
        """Size of the FFTs of RS: at least 2 * len(x) - 1, rounded up to a fast size."""
        return fast_len(2 * len(self.x) - 1)

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def RS(
        self,
        z: float,
        amplification: int = 1,
        n: float | None = None,
        new_field: bool = True,
        matrix: bool = False,
        xout: None | float = None,
        fast: bool = False,
        kind: str = "z",
        verbose: bool = True,
        device: str | None = None,
    ):
        """Fast-Fourier-Transform method for numerical integration of diffraction Rayleigh-Sommerfeld formula.

        If the field has N points, the result also has N points with the same step.
        With `amplification` = j the output window has j*N points with the same step,
        computed as j windows of N points (Shen and Wang 2006, Sec. 4.D).

        Args:
            z (float): Distance to observation plane. if z<0 inverse propagation is executed
            amplification (int): number of windows in x direction
            n (float | None): refractive index of the medium. If None, self.n_background.
            new_field (bool): if False the computation goes to self.u, if True a new instance is produced
            matrix (bool): If True, the result of the function is a numpy.array
            xout (float): first (left) position of the output window. If None, the output window
                is centred on the input window.
            fast (bool): Instead of using Hankel function for RS kernel uses its asymptotic expression
            kind (str): 'z'. In some circunstamces the function is used for other integrals
            verbose (bool): if True it writes to shell
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            If matrix is True: numpy.array
            If new_field is True: Scalar_field_X
            Else: None

        Note:
            self.quality > 1 means that the sampling is fine enough (one value per window).
            If not (short distances), use PWD, or a finer sampling.

        References:
            F. Shen and A. Wang, "Fast-Fourier-transform based numerical integration method for the Rayleigh-Sommerfeld diffraction formula," Appl. Opt., vol. 45, no. 6, pp. 1102-1110, 2006.
        """

        if n is None:
            n = self.n_background
        num_pixels = len(self.x)
        dx = self.x[1] - self.x[0]
        num_total = amplification * num_pixels

        if xout is None:
            xout = (self.x[0] + self.x[-1]) / 2 - (num_total - 1) / 2 * dx

        x0 = xout + np.arange(num_total) * dx

        # the FFT of the field is the same for all the windows: computed once
        bk = get_backend(device)
        U_fft = bk.fft(bk.asarray(self.u), n=self.RS_fft_size())

        u_field = np.zeros_like(x0, dtype=complex)
        qualities = np.zeros(amplification)
        for i in range(amplification):
            xshape = slice(i * num_pixels, (i + 1) * num_pixels)
            u_field[xshape] = self._RS_(
                z=z,
                n=n,
                matrix=True,
                fast=fast,
                kind=kind,
                xout=x0[i * num_pixels],
                verbose=verbose,
                device=device,
                U_fft=U_fft,
            )
            qualities[i] = self.quality
        warn_RS_quality(qualities.min(), verbose)
        del U_fft
        bk.free_memory()

        if matrix is True:
            return u_field

        if new_field is True:
            field_output = Scalar_field_X(x=x0, wavelength=self.wavelength, n_background=n)
            field_output.u = u_field
            field_output.quality = qualities
            return field_output
        else:
            self.x = x0
            self.u = u_field
            self.quality = qualities

    @check_none("x")
    def CZT(
        self,
        z: float | NDArrayFloat,
        xout: float | NDArrayFloat | None,
        verbose: float = False,
        device: str | None = None,
        check: bool = False,
    ):
        r"""Chirped z-transform: Rayleigh-Sommerfeld propagation to an output window of any size and position.

        The code for this algorithm is based on "Hu, Yanlei, et al. "Efficient full-path optical calculation of scalar and
        vector diffraction using the Bluestein method." Light: Science & Applications 9.1 (2020): 119."

        However, the convolution Kernel has been changed to Rayleigh-Sommerfeld. The distance between the points
        is R(x - x') ~ R(x) + R(x') - z - x x' / R(x), so the RS kernel G is approximately

            G(x - x', z) ~ C(z) G(x, z) G(x', z) exp(-i k x x' / R(x)),    C(z) = -i sqrt(lambda ``|z|``) exp(-i k z + sign(z) 3 pi i / 4)

        (C(z) removes the phase kz and the amplitude of one of the two kernels). x / R(x) is the sine of the angle of
        the output point. The sum in x' is computed with the chirp z-transform (utils_math.chirp_z_sum).
        Good approximation far enough from the mask, at any angle. Near the mask (as in the focus of a lens with a
        high aperture), when the error of this phase is larger than 0.1 rad, the sum of RS is computed without
        approximations, also with FFTs. Then, as in RS, the step of x must be small enough for the field.

        Args:
            z (float or np.array): diffraction distance
            xout (float or np.array): x array with positions of the output plane (equispaced)
            verbose (bool): If True it prints the time.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            check (bool): If True, the result is compared with the direct sum of RS at a few output points (in the plane with the smallest ``|z|``) and a warning is given if the error is larger than 5 %: z too short for the approximation of CZT. It costs about as much as CZT, or more for large fields.

        Returns:
            One z, one x: np.array with one value.
            One z, several x: Scalar_field_X.
            Several z, one x: Scalar_field_Z.
            Several z, several x: Scalar_field_XZ.

        References:
            [Light: Science and Applications, 9(1), (2020)]
        """
        time1 = time.time()

        if xout is None:
            xout = self.x

        zs = np.atleast_1d(np.asarray(z, dtype=float))
        xs = np.atleast_1d(np.asarray(xout, dtype=float))

        # the light propagates in the medium n_background: the RS kernel in a medium n is the kernel in vacuum
        # with the wavelength in the medium, wavelength / n
        wavelength_medium = self.wavelength / self.n_background
        u_zs = CZT_planes(self.u, self.x, wavelength_medium, zs, xs, get_backend(device), check)

        if verbose is True:
            print(f"CZT: {len(zs)} planes z, {len(xs)} points x, time = {time.time() - time1:2.4f} s")

        if len(zs) == 1:
            if len(xs) == 1:
                return u_zs[0]
            u_out = Scalar_field_X(xs, self.wavelength, self.n_background)
            u_out.u = u_zs[0]
            return u_out

        if len(xs) == 1:
            from diffractio.scalar_fields_Z import Scalar_field_Z

            u_out = Scalar_field_Z(z=zs, wavelength=self.wavelength, n_background=self.n_background)
            u_out.u = u_zs[:, 0]  # one x position: u has shape (num_z,)
            return u_out

        from diffractio.scalar_fields_XZ import Scalar_field_XZ

        u_out = Scalar_field_XZ(xs, zs, self.wavelength, self.n_background)
        u_out.u = u_zs
        return u_out

    def CZT_points(
        self,
        z: NDArrayFloat,
        x: NDArrayFloat,
        verbose: float = False,
        has_draw: bool = False,
        device: str | None = None,
    ) -> NDArrayFloat:
        """Chirped z-transform for arrays of points (z[i], x[i]): the same as CZT(z[i], x[i]) for every point.

        As there is only one output position for each z, the sum in x' of CZT is computed directly (see CZT).

        Args:
            z (float or np.array): diffraction distance
            x (float or np.array): x array with positions of the output plane
            verbose (bool): If True it prints the time.
            has_draw (bool): If True it draws the far field pattern.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            u_out: Complex amplitude of the outgoing light beam

        References:
            [Light: Science and Applications, 9(1), (2020)]
        """
        time1 = time.time()

        if len(z) != len(x):
            raise ValueError(f"z and x arrays must have the same length. Got z: {len(z)}, x: {len(x)}")

        zs = np.asarray(z, dtype=float)
        xs = np.asarray(x, dtype=float)

        bk = get_backend(device)
        xp = bk.xp
        # the light propagates in the medium n_background (see CZT)
        wavelength = self.wavelength / self.n_background
        k = 2 * np.pi / wavelength
        dx = self.x[1] - self.x[0]

        U = bk.asarray(self.u)
        X_in = bk.asarray(self.x)[None, :]
        u_out = np.zeros(len(zs), dtype=complex)

        def compute(group):
            """CZT to the points group (all with the same sign of z): one row of the sum for each point."""
            Z = bk.asarray(zs[group])[:, None]
            X_out = bk.asarray(xs[group])[:, None]
            sign = 1 if zs[group[0]] > 0 else -1
            v = U * _kernel_RS(X_in, wavelength, Z, 1, "z", False, xp, sign)
            R_out = sign * xp.sqrt(X_out**2 + Z**2)
            S = (v * xp.exp(-1j * k * X_in * X_out / R_out)).sum(axis=-1)
            C = -sign * 1j * xp.sqrt(wavelength * xp.abs(Z)) * xp.exp(-1j * k * Z + sign * 0.75j * np.pi)
            u_point = C * dx * _kernel_RS(X_out, wavelength, Z, 1, "z", False, xp, sign)
            u_out[group] = bk.to_numpy(u_point[:, 0] * S)

        def compute_near(group):
            """Sum of RS, without approximations, for the points near the mask."""
            Z, X_out = bk.asarray(zs[group])[:, None], bk.asarray(xs[group])[:, None]
            G = _kernel_RS(X_out - X_in, wavelength, Z, 1, "z", False, xp, 1 if zs[group[0]] > 0 else -1)
            u_out[group] = bk.to_numpy((U * G).sum(axis=-1) * dx)

        num_points = bk.group_size(4 * 16 * len(self.x), len(zs))
        near = np.array([_is_near(k, z, self.x, x) for z, x in zip(zs, xs[:, None])])
        for same_sign in (zs > 0, zs <= 0):
            bk.compute_in_groups(compute, np.flatnonzero(same_sign & ~near), num_points)
            bk.compute_in_groups(compute_near, np.flatnonzero(same_sign & near), num_points)
        bk.free_memory()

        if verbose is True:
            print(f"CZT_points: {len(zs)} points, time = {time.time() - time1:2.4f} s")

        if has_draw:
            I_far = np.abs(u_out) ** 2
            I_far /= np.max(I_far)

            plt.figure()
            plt.semilogy(x / mm, I_far, "b")
            plt.grid("on")
            plt.xlabel(r" $x (mm)$")
            plt.ylabel(r"$I/I_{max}$")
            plt.title("Far field pattern")

        return u_out

    def CZT_angular(
        self,
        theta: NDArrayFloat | None,
        radius_obs: float,
        verbose: float = False,
        has_draw: bool | int = False,
        logarithm: bool = True,
    ):
        """Chirped z-transform for arrays of points R = f(theta)

        The code for this algorithm is based on "Hu, Yanlei, et al. "Efficient full-path optical calculation of scalar and
        vector diffraction using the Bluestein method." Light: Science & Applications 9.1 (2020)."


        Args:
            radius_obs (float): radius of the observation circle
            theta (float or np.array): theta array with observation angles
            verbose (bool): If True it prints information.
            has_draw (bool or int): If True it draws the intensity in polar and cartesian coordinates. If 1, only cartesian. If 2, only polar.
            logarithm (bool): If True, plots the intensity in logarithmic scale in the polar view.
        Returns:
            u_out: Complex amplitude of the outgoing light beam
        """

        x = radius_obs * np.sin(theta)
        z = radius_obs * np.cos(theta)

        u_theta = self.CZT_points(z, x, verbose=verbose)

        # Calculate intensity for drawing
        I_far = np.abs(u_theta) ** 2
        I_far /= I_far.max()

        if has_draw in (True, 1, "all"):
            plt.figure()
            plt.semilogy(theta / degrees, I_far, "b")
            plt.grid("on")
            plt.xlabel(r" $\theta (^\circ)$")
            plt.ylabel(r"$I/I_{max}$")
            plt.xlim(theta[0] / degrees, theta[-1] / degrees)
            plt.ylim(1e-6, 1)
            plt.tight_layout()

        if has_draw in (2, "all"):
            # Enhanced polar plot
            fig, ax = plt.subplots(subplot_kw=dict(projection="polar"))

            # Plot the data

            if logarithm:
                ax.plot(theta, np.log10(I_far), "b-", linewidth=1, label=r"$\log_{10}(I/I_{max})$")

                # Grid settings
                ax.grid(True, alpha=1)
                ax.set_rgrids(np.arange(-6, 1, 2), labels=[f"{10 * i} dB" for i in range(-6, 1, 2)], angle=45, fontsize=10)

                # Set limits
                ax.set_ylim(-6, 0)
                ax.set_xlim(-90 * degrees, 90 * degrees)
            else:
                ax.plot(theta, I_far, "b-", linewidth=1, label=r"$I/I_{max}$")

                # Grid settings
                ax.grid(True, alpha=1)

                # Set limits
                ax.set_xlim(-90 * degrees, 90 * degrees)

            # # Angular grid with degree labels
            # theta_deg_ticks = np.arange(theta[0]/degrees, theta[-1]/degrees+0.1, 15/degrees)
            # ax.set_thetagrids(theta_deg_ticks,
            #                 labels=[f'{int(t)}°' for t in theta_deg_ticks],
            #                 fontsize=10)

            # Title and labels
            # ax.set_title('Far field pattern - Polar View', fontsize=10)

            plt.tight_layout()

        return u_theta

    @check_none("x")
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
            Scalar_field_X, numpy.array (matrix=True) or None (new_field=False).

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
        field = Scalar_field_X(x=self.x, wavelength=self.wavelength, n_background=n)
        field.u = u_new
        field.quality = self.quality
        return field

    def _PWD_quality(self, z: float, n: float) -> float:
        """Internal: quality of PWD at a distance z. It is also used by Scalar_field_XZ.PWD."""
        dx = self.x[1] - self.x[0]
        return PWD_quality(z, [len(self.x) * dx], [dx], self.wavelength / np.real(n))

    def _PWD(self, z: float, n: float, device: str | None = None) -> NDArrayComplex:
        """Internal: field at a distance z with PWD, without warnings. It is also used by Scalar_field_XZ.PWD."""
        num_x, dx = len(self.x), self.x[1] - self.x[0]
        bk = get_backend(device)
        kx = bk.asarray(2 * np.pi * np.fft.fftfreq(2 * num_x, dx))
        H = PWD_transfer_function(2 * np.pi * n / self.wavelength, kx**2, z, [(kx, num_x * dx)], bk.xp)
        return bk.to_numpy(bk.ifft(bk.fft(bk.asarray(self.u), n=2 * num_x) * H)[:num_x])

    @check_none("x")
    def WPM(
        self,
        fn,
        zs: NDArrayFloat,
        num_sampling: tuple[int] | None = None,
        ROI: tuple[NDArray] | None = None,
        x_pos: float | None = None,
        z_pos: float | None = None,
        get_u_max: bool = False,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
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
            fn (function): fn(x, z, wavelength) returns the refractive index at the plane z: a number or an
                array with shape (len(x),), axes of length 1 allowed (as np.meshgrid(x, z)). Other shapes raise ValueError.
            zs (np.array): linspace with positions z where to evaluate the field.
            num_sampling (int, int) or None: If None, it does not storage intermediate data. Otherwise, it stores a small XZ matrix which size in num_sampling.
            ROI (np.array, np.array) or None: x and z arrays with positions and sampling to store. It is used when we need to store with a high density a small area of the total field.
            x_pos (float or None): If not None, a high density longitudinal array with the field at x_pos position is stored.
            z_pos (float or None): If not None, a high density transversal array with the field at z_pos is stored.
            get_u_max (bool): If True, returns field at z position with maximum intensity.
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index continues
                at the edges, the absorbing mask is in the added part, and the result is cut back to the
                window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.2).
            pow_edge (float): If absorbing_edges, power of the supergaussian.
            verbose (bool): If True prints information.
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest
                refractive index, which removes a spurious mode of WPM in structures of high contrast narrower
                than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
                The field stays in the device; only the stored parts are moved to the computer.

        Returns:
            u_iter (Scalar_field_X): final field
            u_out_gv (Scalar_field_XZ): global view
            u_out_roi (Scalar_field_XZ): field at ROI positions
            u_axis_x (Scalar_field_X): field at position z_pos
            u_axis_z (Scalar_field_Z): field at position x_pos
            u_max (Scalar_field_X): field at position with maximum intensity
            z_max (float): position with maximum intensity

        References:

            1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

            2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.

        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        # absorbing_edges='outside': the field is computed in a window extended in x (fn gives the refractive
        # index there), with the absorbing mask in the added part, and only the window is stored
        outside = isinstance(absorbing_edges, str) and absorbing_edges == "outside"
        pad = outside_padding(len(self.x)) if outside else 0
        x_work = padded_coordinates(self.x, pad)
        window = slice(pad, pad + len(self.x))
        if outside:
            absorbing_edges = True
        from diffractio.scalar_masks_XZ import Scalar_mask_XZ

        k0 = 2 * np.pi / self.wavelength
        dx = self.x[1] - self.x[0]
        dz = uniform_step(zs, "WPM")

        bk = get_backend(device)
        xp = bk.xp
        k_perp2 = bk.asarray(get_k(x_work, flavour="-") ** 2)  # order of the FFT
        k_perp = bk.xp.sqrt(k_perp2)
        cache = {}  # propagators of each refractive index, computed once

        has_filter = planes_with_edges(absorbing_edges, zs)

        width_edge = 0.95 * (x_work[-1] - x_work[0]) / 2
        x_center = (x_work[-1] + x_work[0]) / 2

        filter_function = np.exp(-((np.abs(x_work - x_center) / width_edge) ** pow_edge))

        u_iter = self.duplicate()

        # Each stored part is a list of output rows and the plane zs[j] of each row (nearest2 may repeat a
        # plane: then it is stored in all its rows). Plane 0 is the incident field. B69
        if get_u_max is True:
            u_max = self.duplicate()
            I_max = -1.0
            z_max = zs[0]
        else:
            u_max = None
            z_max = None

        # field along z at x = x_pos
        if x_pos is not None:
            from diffractio.scalar_fields_Z import Scalar_field_Z

            u_axis_x = Scalar_field_Z(zs, self.wavelength)
            index_x_axis, _, _ = nearest(x_work, x_pos)
        else:
            u_axis_x = None

        # field at the plane z = z_pos
        if z_pos is not None:
            u_axis_z = self.duplicate()
            index_zpos, _, _ = nearest(zs, z_pos)
        else:
            u_axis_z = None

        # global view and region of interest: (field, indexes along x, plane of each row)
        stored = []
        u_out_gv, u_out_roi = None, None
        if num_sampling is not None:
            len_x, len_z = num_sampling
            xout_gv = np.linspace(self.x[0], self.x[-1], len_x)
            zout_gv = np.linspace(zs[0], zs[-1], len_z)
            u_out_gv = Scalar_mask_XZ(xout_gv, zout_gv, self.wavelength, info="from WPM_no_storage_1D")
            stored.append((u_out_gv, nearest2(x_work, xout_gv)[0], nearest2(zs, zout_gv)[0]))
        if ROI is not None:
            xout_roi, zout_roi = ROI
            u_out_roi = Scalar_mask_XZ(xout_roi, zout_roi, self.wavelength, info="from WPM_no_storage_1D")
            stored.append((u_out_roi, nearest2(x_work, xout_roi)[0], nearest2(zs, zout_roi)[0]))
        for u_out, _, _ in stored:
            u_out.n = np.ones_like(u_out.u)

        t1 = time.time()
        num_steps = len(zs)
        power_0 = np.sum(np.abs(self.u) ** 2)
        power = power_0

        field = bk.asarray(extend_field(self.u, pad))
        filter_function = bk.asarray(filter_function)
        for j in range(num_steps):
            # refractive index at the plane zs[j]: it is stored with the field and used for the step to zs[j + 1]
            refractive_index = index_on_plane(
                fn(x_work, np.array([zs[j]]), self.wavelength), x_work.shape, "fn(x, z, wavelength)"
            )
            if j == 0:
                # estimated with the first plane
                warn_WPM_cost(np.full(num_steps - 1, np.unique(refractive_index).size), self.x.size)
            else:
                intensity = xp.abs(field) ** 2
                power = max(power, float(xp.sum(intensity)))

            # only the stored parts of the field are moved to the computer
            if x_pos is not None:
                u_axis_x.u[j] = complex(field[index_x_axis])

            if z_pos is not None and j == index_zpos:
                u_axis_z.u = bk.to_numpy(field[window])

            for u_out, indexes_x, indexes_z in stored:
                rows = np.flatnonzero(indexes_z == j)
                if rows.size > 0:
                    u_out.u[rows, :] = bk.to_numpy(field[bk.asarray(indexes_x)])
                    u_out.n[rows, :] = refractive_index[indexes_x]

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
            print(f"Time = {t2 - t1:2.2f} s, time/loop = {(t2 - t1) / len(zs) * 1000:2.4} ms")

        warn_WPM_power(np.array([power]), power_0, WPM_POWER_TOLERANCE_SCALAR, "WPM")

        u_iter.u = bk.to_numpy(field[window])
        bk.free_memory()
        return u_iter, u_out_gv, u_out_roi, u_axis_x, u_axis_z, u_max, z_max

    def to_far_field(
        self,
        angles: np.array,
        z_obs: float | None = None,
        has_draw: bool = True,
        has_logarithm=True,
        verbose: bool = True,
        **kwargs,
    ):
        r"""
        Compute the far field of a source or mask.


        Fraunhofer sum at the angles asked: at a distance z_obs, far enough (z_obs >> size^2 / wavelength),

            u(theta) = cos(theta) sqrt(1 / (wavelength z_obs)) sum_x' u(x') exp(-i k x' sin(theta)) dx',

        the asymptotic form of Rayleigh-Sommerfeld (without the phase k z_obs). The direction is exact also at
        large angles. With angles equispaced in sin(theta) the sum is computed with the chirp z-transform (fast);
        with other angles, directly (len(x) * len(angles) products).

        Args:
            angles (np.array): Angles to compute the far field.
            z_obs (float | None, optional): Distance where the far field is computed. If None, the distance is given by $\pi size^2 /\wavelength$. Defaults to None.
            has_draw (bool, optional): Draws the far field diffraction pattern, in angles. Defaults to False.
            has_logarithm (bool, optional): If True, the drawing is made in logarithm scale. Defaults to False.
            verbose (bool, optional): Prints information. Defaults to True.

        Returns:
            I_far (np.array): Intensity at the far field
        """

        # angles in the medium n_background
        wavelength = self.wavelength / self.n_background
        if z_obs is None:
            size_frame = self.x[-1] - self.x[0]
            z_obs = np.pi * size_frame**2 / wavelength

        k = 2 * np.pi / wavelength
        angles = np.asarray(angles, dtype=float)
        sines = np.sin(angles)
        dx = self.x[1] - self.x[0]
        steps = np.diff(sines)
        if len(sines) > 2 and np.allclose(steps, steps[0], rtol=1e-6, atol=0):
            # angles equispaced in sin(theta): the sum is computed with the chirp z-transform (3 FFTs)
            bk = get_backend()
            u_far = bk.to_numpy(chirp_z_sum(bk.asarray(self.u, dtype=complex), self.x, sines, k, bk)) * dx
        else:
            # any angles: direct sum, in blocks of angles (matrices of about 2e6 elements)
            u_far = np.zeros(angles.shape, dtype=complex)
            block = max(1, 2_000_000 // len(self.x))
            for i in range(0, len(angles), block):
                u_far[i : i + block] = np.exp(-1j * k * np.outer(sines[i : i + block], self.x)) @ self.u * dx
        u_far = u_far * np.cos(angles) / np.sqrt(wavelength * z_obs)
        I_far = np.abs(u_far) ** 2

        if has_logarithm:
            function = plt.semilogy
        else:
            function = plt.plot

        if has_draw:
            plt.figure(**kwargs)
            function(angles / degrees, I_far, "k")
            plt.ylim(0, I_far.max())
            plt.xlim(angles[0] / degrees, angles[-1] / degrees)
            plt.xlabel("angles (degrees)")
            plt.grid("on")

        if verbose:
            print(f"z_obs = {z_obs / mm:2.2f} mm")

        return I_far

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def MTF(self, frequencies: np.ndarray, incoherent: bool = True, has_draw: bool = False) -> np.ndarray:
        """Direct DFT evaluation at arbitrary frequencies. Exact but O(N*M).

        Args:
            frequencies (np.ndarray): frequencies where MTF is evaluated (in cycles/mm)
            incoherent (bool): If True, MTF is computed for incoherent light (using intensity). If False, coherent light (using field).
            has_draw (bool): If True, draws the MTF.

        Returns:
            mtf (np.ndarray): MTF values at the given frequencies

        """

        if incoherent:
            s = np.abs(self.u) ** 2
        else:
            s = self.u

        # exponent matrix: shape (n_freqs, N)
        ex = np.exp(-2j * np.pi * np.outer(frequencies / 1000, self.x))
        Svals = ex.dot(s)
        norm = np.abs(Svals).max() if np.abs(Svals).max() > 0 else 1.0
        otf = Svals / norm
        mtf = np.abs(otf)

        if has_draw:
            plt.figure()
            plt.plot(frequencies, mtf, "b", label="MTF")
            plt.ylabel("MTF")
            plt.xlabel("Frequency (cycles/mm)")
            plt.xlim(0, frequencies[-1])
            plt.ylim(-0.01, 1.01)
            plt.grid()
            plt.legend()

        return mtf

    @check_none("u", raise_exception=bool_raise_exception)
    def intensity(self):
        """Intensity.

        Returns:
            (numpy.array): Intensity
        """

        intensity = np.abs(self.u) ** 2
        return intensity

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

    @check_none("u", raise_exception=bool_raise_exception)
    def get_edges(
        self, kind_transition: str = "amplitude", min_step: int = 0, verbose: bool = False, filename: str = ""
    ):
        """Determine locations of edges for a binary mask.

        Args:
            kind_transition:'amplitude' 'phase'
                if we see the amplitude or phase of the field
            min_step: minimum step for consider a transition

        Returns:
            type_transition: array with +1, -1 with raising or falling edges
            pos_transition: positions x of transitions
            raising: positions of raising
            falling: positions of falling
        """

        pos_transitions, type_transitions, raising, falling = get_edges(
            self.x, self.u, kind_transition, min_step, verbose, filename
        )
        return pos_transitions, type_transitions, raising, falling

    @check_none("x", raise_exception=bool_raise_exception)
    def get_RS_minimum_z(self, n: float | None = None, quality: float = 1.0, verbose: bool = True):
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

        # the output window is the input window, as in RS: rho_max = x[-1] - x[0]
        z_min = RS_minimum_z(self.x[-1] - self.x[0], self.wavelength / n, self.x[1] - self.x[0], quality)

        if verbose:
            if z_min > 1000:
                print(f"z min = {z_min / mm:2.2f} mm")
            else:
                print(f"z min = {z_min:2.2f} um")

        return z_min

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: Draw_X_Options = "intensity",
        logarithm: float = 0.0,
        normalize: bool = False,
        filename: str = "",
        scale: str = "",
    ):
        """Draws X field. There are several data from the field that are extracted, depending of 'kind' parameter.

        Args:
            kind (str): type of drawing: 'amplitude', 'intensity', 'field', 'phase'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            filename (str): if not '' stores drawing in file,
            scale (str): '', 'scaled', 'equal', scales the XY drawing
        """

        if self.x is None:
            raise ValueError("draw: self.x is None")
        if kind not in get_args(Draw_X_Options):
            raise ValueError(f"draw: kind {kind!r} does not exist. Use one of {get_args(Draw_X_Options)}")

        amplitude, intensity, phase = field_parameters(self.u)
        phase[intensity < 0.001 * intensity.max()] = 0

        plt.figure()

        if kind == "intensity":
            y = intensity
        elif kind == "phase":
            y = phase
        elif kind in ("amplitude", "field"):
            y = amplitude

        if kind in ("intensity", "amplitude", "field"):
            y = normalize_draw(y, logarithm, normalize)

        if kind == "field":
            plt.subplot(211)
            plt.plot(self.x, y, "k")
            plt.xlabel(r"$x\,(\mu m)$")
            plt.ylabel(r"$A\,(arb.u.)$")
            plt.xlim(left=self.x[0], right=self.x[-1])
            plt.ylim(bottom=0)

            plt.subplot(212)
            plt.plot(self.x, phase, "k")
            plt.xlabel(r"$x\,(\mu m)$")
            plt.ylabel(r"$phase\,(radians)$")
            plt.xlim(left=self.x[0], right=self.x[-1])

        elif kind in ("amplitude", "intensity", "phase"):
            plt.plot(self.x, y, "k")
            plt.xlabel(r"$x\,(\mu m)$")
            plt.ylabel(kind)
            plt.xlim(left=self.x[0], right=self.x[-1])

        if scale != "":
            plt.axis(scale)

        if filename != "":
            plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)

        if kind == "intensity":
            plt.ylim(bottom=0)
        elif kind == "phase":
            plt.ylim(-pi, pi)


def RS_quality(rho_max: float, z: float, wavelength: float, dx: float) -> float:
    r"""Sampling quality of Rayleigh-Sommerfeld propagation (Shen and Wang 2006, Eq. 22).

    The shortest period of the RS kernel at distance :math:`\rho` from the axis is
    :math:`\Delta\rho=\sqrt{\lambda^2+\rho^2+2\lambda\sqrt{\rho^2+z^2}}-\rho`,
    and the sampling step must be smaller than :math:`\Delta\rho/2`.

    Args:
        rho_max (float): largest distance between an input and an output point
        z (float): propagation distance
        wavelength (float): wavelength in the medium (wavelength / n)
        dx (float): sampling step (the largest one in 2D)

    Returns:
        float: quality = Delta rho / (2 dx). Values > 1 mean that the sampling is fine enough. At z = 0 it is
            infinite, as the result is the incident field.
    """
    if z == 0:
        return np.inf
    d_rho = sqrt(wavelength**2 + rho_max**2 + 2 * wavelength * sqrt(rho_max**2 + z**2)) - rho_max
    return float(d_rho / (2 * dx))


def RS_minimum_z(rho_max: float, wavelength: float, dx: float, quality: float = 1.0) -> float:
    """Smallest distance z with RS_quality(rho_max, z, wavelength, dx) >= quality (its inverse).

    Args:
        rho_max (float): largest distance between an input and an output point
        wavelength (float): wavelength in the medium (wavelength / n)
        dx (float): sampling step (the largest one in 2D)
        quality (float): required quality. Defaults to 1.

    Returns:
        float: z_min, 0 if the quality is reached at any distance.
    """
    # Delta rho = 2 quality dx  ->  sqrt(rho_max^2 + z^2) = ((2 quality dx + rho_max)^2 - rho_max^2 - wavelength^2) / (2 wavelength)
    r = ((2 * quality * dx + rho_max) ** 2 - rho_max**2 - wavelength**2) / (2 * wavelength)
    if r <= rho_max:
        return 0.0
    return float(np.sqrt(r**2 - rho_max**2))


def delta_kernel(xext: NDArrayFloat) -> NDArrayFloat:
    """Kernel of RS at z = 0, a Dirac delta sampled at the distances xext: the result is the incident field at the
    same positions, its linear interpolation between them, and 0 outside the window."""
    dx = xext[1] - xext[0]
    return np.maximum(1 - np.abs(xext) / dx, 0) / dx


def RS_planes(U_fft, xext: NDArrayFloat, zs, wavelength: float, n: float, kind: str, fast: bool, bk):
    """Rayleigh-Sommerfeld propagation of one 1D field to several distances z, computed together.

    Linear convolution with FFT (Shen and Wang 2006, Eqs. 30-35): the field and the kernel are padded with zeros
    to the size of U_fft, at least 2 nx - 1, so that the convolution does not wrap around.
    Used by Scalar_field_X.RS (one plane) and Scalar_field_XZ.RS (several planes).

    Args:
        U_fft (array): FFT of the field padded with zeros (Scalar_field_X.RS_fft_size), in the device.
        xext (np.array): x - varsigma for all the pairs of points, 2 nx - 1 values (Shen 2006, Eq. 35).
        zs (list or np.array): distances, all positive (kernelRS) or all negative or 0 (kernelRSinverse).
        wavelength (float): wavelength in vacuum.
        n (float): refractive index of the medium.
        kind (str): 'z', 'x' or '0': kernel (see kernelRS).
        fast (bool): asymptotic expression of the Hankel function instead of the exact one.
        bk (Backend): device of the computation (diffractio.backend.get_backend).

    Returns:
        array in the device, shape (len(zs), nx): the field at each distance.
    """
    xp = bk.xp
    nx = (len(xext) + 1) // 2
    dx = xext[1] - xext[0]

    # a row of x and a column of z: the kernel of all the distances is built by broadcasting
    X = bk.asarray(xext)[None, :]
    zs = np.asarray(zs, dtype=float)
    # at z = 0 the kernel 'z' is singular: it is a Dirac delta (B235)
    in_plane = np.flatnonzero(zs == 0) if kind == "z" else []
    if len(in_plane) > 0:
        zs = np.where(zs == 0, -wavelength, zs)  # any distance: this kernel is not used
    Z = bk.asarray(zs)[:, None]
    if zs[0] > 0:
        kernel = kernelRS(X, wavelength, Z, n, kind=kind, fast=fast, xp=xp)
    else:
        kernel = kernelRSinverse(X, wavelength, Z, n, kind=kind, fast=fast, xp=xp)

    if len(in_plane) > 0:
        kernel[in_plane] = bk.asarray(delta_kernel(xext))

    # padded with zeros, and the FFTs computed on the same array: fewer large arrays at the same time
    H = xp.zeros((len(zs), U_fft.shape[-1]), dtype=complex)
    H[:, : 2 * nx - 1] = kernel
    del kernel
    H = bk.fft(H, overwrite_x=True)
    H *= U_fft
    H = bk.ifft(H, overwrite_x=True)
    return H[:, nx - 1 : 2 * nx - 1] * dx


def kernelRS(x: NDArrayFloat, wavelength: float, z: float, n: float = 1.0, kind: str = "z", fast: bool = False, xp=np):
    r"""Kernel for RS propagation. It uses the hankel transform.

    There is a 'fast' version based on :math:`hk_1 = \sqrt{2/(\pi \, k \, R)}  e^{i  (k \, R - 3  \pi / 4)}` which approximates the result.

    Args:
        x (numpy.array): positions x
        wavelength (float): wavelength of incident fields
        z (float): distance for propagation (a number, or an array that broadcasts with x)
        n (float): refractive index of background
        kind (str): 'z', 'x', '0': for simplifying vector propagation
        fast (bool): If True  The approximation is much faster. According to https://dlmf.nist.gov/10.2#E5
        xp (module): numpy, or cupy to compute it on the GPU (x must be a cupy array)

    Returns:
        (complex array): kernel

    References:
        - https://dlmf.nist.gov/10.2#E5
        - F. Shen and A. Wang, “Fast-Fourier-transform based numerical integration method for the Rayleigh-Sommerfeld diffraction formula,” Appl. Opt., vol. 45, no. 6, pp. 1102–1110, 2006.
    """
    return _kernel_RS(x, wavelength, z, n, kind, fast, xp, sign=1)


def kernelRSinverse(
    x: NDArrayFloat, wavelength: float, z: float, n: float = 1.0, kind: str = "z", fast: bool = False, xp=np
):
    """Kernel for inverse RS propagation. It uses the hankel transform.

    Args:
        x (numpy.array): positions x
        wavelength (float): wavelength of incident fields
        z (float): distance for propagation (a number, or an array that broadcasts with x)
        n (float): refractive index of background
        kind (str): 'z', 'x', '0': for simplifying vector propagation
        fast (bool): If True  The approximation is much faster. According to https://dlmf.nist.gov/10.2#E5
        xp (module): numpy, or cupy to compute it on the GPU (x must be a cupy array)

    Returns:
        (complex array): kernel
    """
    return _kernel_RS(x, wavelength, z, n, kind, fast, xp, sign=-1)


def CZT_planes(u, x, wavelength: float, zs, xs, bk, check: bool = False):
    """Internal: CZT of the field u(x) to the planes zs and the positions xs (see Scalar_field_X.CZT).
    If check is True, it warns when the error of CZT in the plane with the smallest ``|z|`` is larger than 5 %
    (CZT_error).

    Returns:
        np.array of shape (len(zs), len(xs)).
    """
    xp = bk.xp
    k = 2 * np.pi / wavelength
    dx = x[1] - x[0]

    U = bk.asarray(u)
    X_in = bk.asarray(x)[None, :]
    X_out = bk.asarray(xs)[None, :]
    u_zs = np.zeros((len(zs), len(xs)), dtype=complex)

    def compute(group):
        """CZT to the planes zs[group] (all with the same sign of z)."""
        Z = bk.asarray(zs[group])[:, None]
        sign = 1 if zs[group[0]] > 0 else -1
        S = _sum_directions(U * _kernel_RS(X_in, wavelength, Z, 1, "z", False, xp, sign), x, zs[group], xs, k, bk)
        C = -sign * 1j * xp.sqrt(wavelength * xp.abs(Z)) * xp.exp(-1j * k * Z + sign * 0.75j * np.pi)
        u_zs[group, :] = bk.to_numpy(C * dx * _kernel_RS(X_out, wavelength, Z, 1, "z", False, xp, sign) * S)

    # each plane needs about 4 arrays of the size of the FFTs
    num_planes = bk.group_size(4 * 16 * fast_len(len(x) + len(xs) - 1), len(zs))
    near = np.array([_is_near(k, z, x, xs) for z in zs])
    for i in np.flatnonzero(near):
        u_zs[i] = bk.to_numpy(_sum_RS(U, x, wavelength, zs[i], xs, bk))
    for same_sign in (zs > 0, zs <= 0):
        bk.compute_in_groups(compute, np.flatnonzero(same_sign & ~near), num_planes)

    if check is True:
        i = np.argmin(np.abs(zs))
        error = CZT_error(u, x, wavelength, zs[i], xs, u_zs[i], bk)
        if error > 0.05:
            warn_user(
                f"CZT: error of {error:.0%} at z = {zs[i]:.4g} um (compared with RS at a few points): "
                "z is too short for the approximation of CZT. Use RS or a larger z."
            )
    bk.free_memory()
    return u_zs


def _is_near(k: float, z: float, x, xs) -> bool:
    """Internal: True if the plane z is too near for the approximation of CZT (error of the phase > 0.1 rad) and the
    sum of RS can be computed (the output window is not too large)."""
    if z == 0 or czt_phase_error(k, z, x, xs) < 0.1:
        return False
    return ExactAxis(x, xs, z, 2 * np.pi / k).size < 2**22


def _sum_RS(U, x, wavelength: float, z: float, xs, bk):
    """Internal: sum of RS at the output positions xs, without approximations (see utils_math.ExactAxis)."""
    axis = ExactAxis(x, xs, z, wavelength)
    G = _kernel_RS(bk.asarray(axis.lags), wavelength, z, 1, "z", False, bk.xp, 1 if z > 0 else -1)
    G = G * bk.asarray(axis.taper)
    u = bk.xp.zeros(axis.size, dtype=complex)
    u[: len(x) * axis.factor : axis.factor] = U
    return axis.positions(bk.fft(u) * bk.fft(G), bk, axis=-1) * (x[1] - x[0])


def _sum_directions(v, x, zs, xs, k: float, bk):
    r"""Internal: sum of CZT for each plane z and each output position x_out,

        S = sum_x' v(x') exp(-i k x' s),    s = sign(z) x_out / R = sin(theta),    R = sqrt(x_out**2 + z**2)

    The positions s are not equispaced, as chirp_z_sum needs. As S is a smooth function of s, it is computed at
    equispaced values of s, close enough, and interpolated (splines of order 5, relative error about 1e-7 or less).

    Args:
        v (array): values in the device, shape (len(zs), len(x)).
        x, zs, xs (np.array): input positions, planes (all with the same sign) and output positions.
        k (float): wavenumber in the medium.
        bk (Backend): device of the computation.

    Returns:
        array in the device, of shape (len(zs), len(xs)).
    """
    sines = np.sign(zs)[:, None] * xs[None, :] / np.hypot(xs[None, :], zs[:, None])  # one row for each plane
    if len(xs) == 1:
        return (v * bk.xp.exp(-1j * k * bk.asarray(sines) * bk.asarray(x)[None, :])).sum(axis=-1, keepdims=True)

    # x' is measured from the centre of the input window: S changes more slowly with s, and fewer points are needed
    x_center = (x[0] + x[-1]) / 2
    x_half = (x[-1] - x[0]) / 2
    s_center = (sines.max(axis=1) + sines.min(axis=1)) / 2
    s_half = np.maximum((sines.max(axis=1) - sines.min(axis=1)) / 2, 1e-15)  # not 0 if all the xs are equal

    # phase of 0.2 rad between two points, at the border of the input window. t = (s - s_center) / s_half
    num = int(np.ceil(2 * k * x_half * s_half.max() / 0.2)) + 12
    t = np.linspace(-1, 1, num)

    offset = bk.asarray(np.exp(-1j * k * s_center[:, None] * (x - x_center)[None, :]))
    S = bk.to_numpy(chirp_z_sum(v * offset, x - x_center, t, bk.asarray(k * s_half[:, None]), bk))

    result = np.zeros(sines.shape, dtype=complex)
    for i in range(len(zs)):
        result[i] = make_interp_spline(t, S[i], k=5)((sines[i] - s_center[i]) / s_half[i])
    return bk.asarray(result * np.exp(-1j * k * sines * x_center))


def CZT_error(u, x, wavelength: float, z: float, xs, u_czt, bk, num_points: int = 32) -> float:
    """Internal: error of the CZT u_czt (positions xs, plane z) at num_points output points equispaced in the
    window. The reference is the direct sum of RS with the exact kernel.

    Returns:
        float: || u_czt - u_RS || / || u_RS || at the points (an estimation of the relative error in the window).
    """
    m = len(xs)
    indexes = np.unique(((np.arange(num_points) + 0.5) * m / num_points).astype(int))

    xp = bk.xp
    sign = 1 if z > 0 else -1
    X_points = bk.asarray(xs[indexes])[:, None]
    kernel = _kernel_RS(X_points - bk.asarray(x)[None, :], wavelength, z, 1, "z", True, xp, sign)  # fast: H1 asymptotic
    u_rs = bk.to_numpy((kernel * bk.asarray(u)[None, :]).sum(axis=1)) * (x[1] - x[0])
    norm = np.linalg.norm(u_rs)
    return float(np.linalg.norm(u_czt[indexes] - u_rs) / norm) if norm > 0 else 0.0


def _kernel_RS(x, wavelength: float, z, n: float, kind: str, fast: bool, xp, sign: int):
    """Internal: 1D kernel of RS, direct (sign=1) or inverse (sign=-1, complex conjugate):

        sign * i k / 2 * A / R * H1(k R),   R = sqrt(x**2 + z**2),   A = z, x or R for kind = 'z', 'x', '0'

    with H1 the Hankel function of the first kind and order 1 (J1 + i Y1, exact), or its asymptotic
    expression sqrt(2 / (pi k R)) exp(i (k R - 3 pi / 4)) if fast is True. In the inverse kernel H1 is conjugated,
    and A = ``|z|``, -x or R (the inverse of a derivative in x changes its sign), so that +z and then -z gives u.
    """
    if kind not in ("z", "x", "0"):
        raise ValueError(f"kind must be 'z', 'x' or '0', not {kind!r}")
    k = 2 * np.pi * n / wavelength
    R = xp.sqrt(x**2 + z**2)

    if fast is True:
        hk1 = xp.sqrt(2 / (np.pi * k * R)) * xp.exp(sign * 1.0j * (k * R - 3 * np.pi / 4))
    else:
        hk1 = hankel1_xp(k * R, xp)
        if sign == -1:
            hk1 = hk1.conj()

    if sign == 1:
        A = {"z": z, "x": x, "0": R}[kind]
    else:
        A = {"z": abs(z), "x": -x, "0": R}[kind]
    return (sign * 0.5j * k) * A / R * hk1


def kernelFresnel(x: NDArrayFloat, wavelength: float, z: float, n: float = 1.0):
    """
    Kernel for Fresnel propagation.

    Args:
        x(numpy.np.array): positions x
        wavelength(float): wavelength of incident fields
        z(float): distance for propagation
        n(float): refractive index of background

    Returns:
        complex np.array: kernel
    """

    k = 2 * np.pi * n / wavelength
    return np.exp(1.0j * k * (z + x**2 / (2 * z))) / (1.0j * wavelength * z)


def PWD_transfer_function(k, k_perp2, z: float, limits, xp=np):
    """Internal: phase of each plane wave after a distance z, exp(i kz z), with the band limited (Matsushima 2009).

    A plane wave moves sideways ``|z| k_x / k_z``. When it moves more than the width of the window, no point of the
    window can have received it: in the discrete transform it comes back through the other side. These plane waves are
    removed. The evanescent waves decay, also with z < 0.

    Args:
        k (complex): wavenumber in the medium, 2 pi n / wavelength.
        k_perp2 (array): kx**2 (+ ky**2), in the order of the FFT.
        z (float): distance.
        limits (list): for each axis, (k_axis, width of the window).
        xp (module): numpy or cupy.
    """
    kz = xp.sqrt(k**2 - k_perp2 + 0j)
    H = xp.exp(1j * kz.real * z - kz.imag * abs(z))
    for k_axis, width in limits:
        H = xp.where(abs(z) * xp.abs(k_axis) <= width * kz.real, H, 0)
    return H


def PWD_kernel(u: NDArrayComplex, n: NDArrayComplex, k0: float, k_perp2: NDArray[Any], dz: float):
    """
    Step for scalar (TE) Plane wave decomposition (PWD) algorithm.

    Args:
        u (np.array): fields
        n (np.array): refractive index
        k0 (float): wavenumber
        k_perp2 (np.array): transversal k**2
        dz (float): increment in distances

    Returns:
        numpy.array(): Field at at distance dz from the incident field

    References:
        1. Schmidt, S. et al. "Wave-optical modeling beyond the thin-element-approximation". 'Opt. Express' 24, 30188 (2016).
    """

    Ek = fftshift(fft(u))
    H = np.exp(1j * dz * csqrt(n**2 * k0**2 - k_perp2))

    return ifft(ifftshift(H * Ek))


WPM_CACHE_BYTES = 256 * 2**20  # memory for the propagators H kept by WPM_step (one per refractive index)


def WPM_step(field, n, k_perp2, k0: float, dz: float, damping, bk, cache: dict | None = None, cache_bytes=None):
    """Internal: one step dz of WPM (Schmidt et al. 2016) for the field of a plane, 1D or 2D, in the device of bk.

    One FFT of the field, and one inverse FFT for each refractive index of the plane, kept at the pixels with
    this index (as WPM_schmidt_kernel, in the order of the FFT, without shifts). A homogeneous plane (the most
    usual) needs only one comparison.

    Args:
        field (array): field at the plane, in the device.
        n (array): refractive index at the plane, in the device.
        k_perp2 (array): kx**2 (+ ky**2), in the order of the FFT (get_k with flavour '-').
        k0 (float): wavenumber.
        dz (float): step.
        damping (array or float): from WPM_damping (kappa).
        bk (Backend): device.
        cache (dict | None): propagators H of the previous steps, {refractive index: H}, for the same k_perp2, k0
            and dz: give the same dict in all the steps of a propagation. None: H is computed at every step.
        cache_bytes (int | None): memory of the cache; when it is full, H is computed for the new indexes.
            None: WPM_CACHE_BYTES.

    Returns:
        array: field at the next plane, in the device.
    """
    xp = bk.xp
    fft, ifft = (bk.fft2, bk.ifft2) if field.ndim == 2 else (bk.fft, bk.ifft)
    if cache_bytes is None:
        cache_bytes = WPM_CACHE_BYTES

    def propagator(n_m):
        if cache is not None and n_m in cache:
            return cache[n_m]
        H = xp.exp(1j * dz * xp.sqrt((n_m * k0) ** 2 - k_perp2 + 0j))
        if cache is not None and (len(cache) + 1) * H.nbytes <= cache_bytes:
            cache[n_m] = H
        return H

    Ek = fft(field) * damping
    n = n.reshape(-1)
    n_m = n[0]
    inside = n == n_m
    if bool(xp.all(inside)):
        return ifft(propagator(complex(n_m)) * Ek)

    # the indexes are taken one by one: the first pixel not done gives the next index (cheaper than xp.unique
    # for the few indexes of usual planes, and the masks are needed anyway). A pixel with n = nan is equal to no
    # index: it is 0, as before.
    result = xp.zeros(n.shape, dtype=Ek.dtype)
    done = xp.isnan(n)
    shape = Ek.shape
    if bool(xp.all(done)):
        return result.reshape(shape)
    if bool(done[0]):
        first = int(xp.argmin(done))
        n_m = n[first]
        inside = n == n_m
    while True:
        result = xp.where(inside, ifft(propagator(complex(n_m)) * Ek).reshape(-1), result)
        done |= inside
        first = int(xp.argmin(done))
        if done[first]:
            return result.reshape(shape)
        n_m = n[first]
        inside = n == n_m


def WPM_schmidt_kernel(u, n: NDArrayComplex, k0: float, k_perp2: NDArrayComplex, dz: float, damping=1.0):
    """
    Kernel for fast propagation of WPM method (Schmidt et al. 2016).

    The cost grows with the number of different refractive indexes in each plane (one
    inverse FFT per index): discretize continuous refractive indexes before
    (see discretize_refractive_index).
    The forward FFT of u is the same for every refractive index, so it is computed once.
    Each refractive index only needs its inverse FFT, which is kept at the pixels with that index.

    Args:
        u (np.array): fields
        n (np.array): refractive index
        k0 (float): wavenumber
        k_perp2 (np.array): transversal k**2
        dz (float): increment in distances
        damping (np.array or float): factor of the propagator, from WPM_damping (kappa). Defaults to 1.

    References:

        1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

        2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.
    """
    Ek = fftshift(fft(u)) * damping
    u_final = np.zeros_like(u, dtype=complex)
    for n_m in np.unique(n):
        H = np.exp(1j * dz * csqrt(n_m**2 * k0**2 - k_perp2))
        mask = n == n_m
        u_final[mask] = ifft(ifftshift(H * Ek))[mask]
    return u_final


def polychromatic_multiprocessing(
    function_process,
    wavelengths: NDArrayFloat,
    spectrum: NDArrayFloat,
    num_processors: int = num_max_processors,
    verbose: bool = False,
):
    """
    It performs an analysis of polychromatic light. It needs a function with only one input parameter: wavelength.
    It determines the intensity for each wavelength and the final results is the summation of the intensities.

    Args:
        function_process (function): function with accepts params as input Args:
        wavelengths (array): wavelengths in the spectrum
        spectrum (array): weights for the spectrum. if None: uniform spectrum, else array with the same dimension as wavelengths
        num_processors (int): number of processors for the computation
        verbose (bool): if True send information to shell

    Returns:
        intensity (array, complex): intensity = intensity + spectrum[i] * np.abs(u_s[i].u)**2
        u_s (Scalar_field_X): fields for each wavelength
        time_proc (float): time interval in the processing
    """

    if not isinstance(spectrum, np.ndarray):
        spectrum = np.ones_like(wavelengths)

    if type(wavelengths) in (list, np.ndarray):
        u_s, time_proc = execute_multiprocessing(function_process, wavelengths, num_processors, verbose)
        intensity = np.zeros_like(u_s[0].u, dtype=float)
        for i in range(len(wavelengths)):
            intensity = intensity + spectrum[i] * np.abs(u_s[i].u) ** 2
        intensity = intensity / spectrum.sum()
    else:
        time1 = time.time()
        u_s = function_process(wavelengths)
        time2 = time.time()
        intensity = np.abs(u_s.u) ** 2
        time_proc = time2 - time1

    return intensity, u_s, time_proc


def extended_source_multiprocessing(
    function_process, x0s: NDArrayFloat, num_processors: int = num_max_processors, verbose: bool = False
):
    """
    It performs an analysis of extendes source light. It needs a function with only an input parameter, that is x0s positions of sources. It determines the intensity for each wavelength and it is added.

    Args:
        function_process (function): function with accepts params as input Args:
        x0s (array): positions of sources
        num_processors (int): number of processors for the computation
        verbose (bool): if True send information to shell

    Returns:
        - intensity (array, complex): intensity = intensity + spectrum[i] * np.abs(u_s[i].u)**2
        - u_s (Scalar_field_X): fields for each wavelength
        - time_proc (float): time interval in the processing
    """

    if type(x0s) in (list, np.ndarray):
        u_s, time_proc = execute_multiprocessing(function_process, x0s, num_processors, verbose)
        intensity = np.zeros_like(u_s[0].u, dtype=float)
        for i in range(len(x0s)):
            intensity = intensity + np.abs(u_s[i].u) ** 2
        intensity = intensity / len(x0s)
    else:
        time1 = time.time()
        u_s = function_process(x0s)
        time2 = time.time()
        intensity = np.abs(u_s.u) ** 2
        time_proc = time2 - time1
        if verbose is True:
            print(f"num_proc: {1}, time={time_proc}")

    return intensity, u_s, time_proc


def extended_polychromatic_source(
    function_process,
    x0s: NDArrayFloat,
    wavelengths: NDArrayFloat,
    spectrum: NDArrayFloat,
    num_processors: int = num_max_processors,
    verbose: bool = False,
):
    """It performs an analysis of extendes source light. It needs a function with only an input parameter, that is x0s positions of sources. It determines the intensity for each wavelength and it is added.

    Args:
        function_process (function): function with accepts params as input Args:
        x0s (array): positions of sources
        wavelengths (array): wavelengths in the spectrum
        spectrum (array): weights for the spectrum. If None: uniform spectrum, else array with the same dimension as wavelengths
        num_processors (int): number of processors for the computation
        verbose (bool): if True send information to shell
     Returns:        - intensity (array, complex): intensity = intensity + spectrum[i] * np.abs(u_s[i].u)**2
        - u_s (Scalar_field_X): fields for each wavelength         - time_proc (float): time interval in the processing
    """

    dict_Parameters = []
    for i, wavelength in enumerate(wavelengths):
        for j, x0 in enumerate(x0s):
            dict_Parameters.append(dict(x0=x0, wavelength=wavelength, ij=(i, j)))

    u_s, time_proc = execute_multiprocessing(function_process, dict_Parameters, num_processors, verbose)
    intensity = np.zeros_like(u_s[0].u, dtype=float)
    for k in range(len(u_s)):
        # print( len(u_s), dict_Parameters[k]['ij'])
        i_wavelength = dict_Parameters[k]["ij"][0]
        intensity = intensity + spectrum[i_wavelength] * np.abs(u_s[k].u) ** 2
    intensity = intensity / (spectrum.sum() * len(x0s))

    return intensity, u_s, time_proc


def quality_factor(range_x: float, num_x: int, z: float, wavelength: float, n: float = 1.0, verbose: bool = False):
    """Quality of the sampling of RS at distance z (RS_quality: > 1 good).

    Args:
        range_x (float): size of the window, x[-1] - x[0]
        num_x (int): number of points
        z (float): observation distance
        wavelength (float): wavelength
        n (float): refractive index

    Returns:
        float: quality
    """
    quality = RS_quality(range_x, z, wavelength / n, range_x / (num_x - 1))

    if verbose:
        print(f"Quality factor = {quality:2.2f}")

    return quality


def get_RS_minimum_z(range_x: float, num_x: int, wavelength: float, n: float = 1.0, quality=1.0, verbose: bool = True):
    """Smallest distance z at which RS has the sampling quality given (see RS_quality).

    Args:
        range_x (float): size of the window, x[-1] - x[0]
        num_x (int): number of points
        wavelength (float): wavelength
        n (float): refractive index
        quality (float, optional): quality. Defaults to 1.
        verbose (bool, optional): prints info. Defaults to True.

    Returns:
        float: z_min (0 if any z)
    """
    zmin = RS_minimum_z(range_x, wavelength / n, range_x / (num_x - 1), quality)

    if verbose:
        print(f"z min = {zmin:2.2f}")

    return zmin
