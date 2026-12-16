# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        vector_fields_X.py
# Purpose:     Class for handling vector fields in X direction
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


# flake8: noqa

"""
Vector_field_X: electromagnetic field (E, H) along x.

Created with ``Diffractio("vector", "field", x=x, wavelength=wavelength)``.

Lengths are in micrometres (um = 1). Ex, Ey, Ez, Hx, Hy and Hz have the shape of x.

Main attributes:

    * x (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * Ex, Ey, Ez (numpy.array): components of the electric field.
    * Hx, Hy, Hz (numpy.array or None): components of the magnetic field, None while H has not been computed.
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``normalize``, ``apply_mask``, ``get``, ``size``,
      ``save_data``, ``load_data``
    * Propagation: ``VCZT``
    * Parameters: ``intensity``, ``encircled_energy``, ``radius_encircled_energy``, ``degree_of_paraxiality``
    * Drawing: ``draw``
"""

import copy
import time
from typing import get_args

from matplotlib import rcParams

from .__init__ import degrees, eps, mm, np, plt
from .utils_typing import npt, Any, NDArray, NDArrayFloat, NDArrayComplex
from .utils_optics import degree_of_paraxiality
from .utils_optics import encircled_energy as _encircled_energy, radius_encircled_energy as _radius_encircled_energy
from .config import bool_raise_exception, CONF_DRAWING, Draw_Vector_X_Options, get_vector_options
from .backend import get_backend
from .scalar_fields_X import Scalar_field_X, CZT_planes
from .utils_save import load_into, save_object
from .utils_common import get_date, check_none, get_vector, vector_to_scalar_fields
from .utils_common import get_instance_size_MB

from .utils_drawing import normalize_draw, normalize_draw_group

percentage_intensity = CONF_DRAWING["percentage_intensity"]


class Vector_field_X:
    """Class for vectorial fields.

    Args:
        x (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        wavelength (float): wavelength of the incident field.
        info (str): String with info about the simulation.

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        self.wavelength (float): wavelength of the incident field.
        self.Ex (numpy.array): Electric_x field.
        self.Ey (numpy.array): Electric_y field.
        self.Ez (numpy.array): Electric_z field.
    """

    def __init__(
        self, x: NDArrayFloat | None = None, wavelength: float | None = None, n_background: float = 1.0, info: str = ""
    ):
        self.x = x
        self.wavelength = wavelength
        self.n_background = n_background

        self.Ex = np.zeros_like(self.x, dtype=complex)
        self.Ey = np.zeros_like(self.x, dtype=complex)
        self.Ez = np.zeros_like(self.x, dtype=complex)

        # None while H has not been computed (the propagators VCZT, VRS and VFFT compute only E)
        self.Hx = None
        self.Hy = None
        self.Hz = None

        self.reduce_matrix = "standard"  # 'None, 'standard', (5,5)
        self.type = "Vector_field_X"
        self.info = info
        self.date = get_date()
        self.CONF_DRAWING = CONF_DRAWING

    def __str__(self):
        """Represents data from class."""

        intensity = self.intensity()
        Imin = intensity.min()
        Imax = intensity.max()

        print("{}\n - x:  {},     Ex:  {}".format(self.type, self.x.shape, self.Ex.shape))
        print(
            " - xmin:       {:2.2f} um,  xmax:      {:2.2f} um,  Dx:   {:2.2f} um".format(
                self.x[0], self.x[-1], self.x[1] - self.x[0]
            )
        )

        print(" - Imin:       {:2.2f},     Imax:      {:2.2f}".format(Imin, Imax))

        print(" - wavelength: {:2.2f} um".format(self.wavelength))
        print(" - date:       {}".format(self.date))
        if self.info != "":
            print(" - info:       {}".format(self.info))
        return ""

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __add__(self, other):
        """adds two Vector_field_X. For example two light sources or two masks

        Args:
            other (Vector_field_X): 2nd field to add
            kind (str): instruction how to add the fields:

        Returns:
            Vector_field_X: `E3 = E1 + E2`
        """

        EM = Vector_field_X(self.x, self.wavelength)

        EM.Ex = self.Ex + other.Ex
        EM.Ey = self.Ey + other.Ey
        EM.Ez = self.Ez + other.Ez

        return EM

    def size(self, verbose: bool = False):
        """returns the size of the instance in MB.

        Args:
            verbose (bool, optional): prints size in Mb. Defaults to False.

        Returns:
            float: size in MB
        """

        return get_instance_size_MB(self, verbose)

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the Vector_field_X in a file .npz, .mat or .h5 (chosen by the extension).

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
        """Loads in this Vector_field_X a file written by save_data (.npz, .mat or .h5).

        To load a file without creating the object first: Diffractio.load(filename).

        Args:
            filename (str): name of the file.
            verbose (bool): if True, prints the class, the description and the attributes loaded.

        Returns:
            (dict): information of the file: "class", "description", "date" and "diffractio_version".
        """
        return load_into(self, filename, verbose)

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def clear_field(self):
        """Removes the fields Ex, Ey, Ez"""
        self.Ex = np.zeros_like(self.Ex, dtype=complex)
        self.Ey = np.zeros_like(self.Ey, dtype=complex)
        self.Ez = np.zeros_like(self.Ez, dtype=complex)

    def duplicate(self, clear: bool = False):
        """Duplicates the instance"""
        new_field = copy.deepcopy(self)
        if clear is True:
            new_field.clear_field()
        return new_field

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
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
            [self.Ex, self.Ey],
            self.x,
            None,
            self.wavelength,
            self.n_background,
            kind,
            vector=True,
            evanescent=evanescent,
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

    def get(self, kind: get_vector_options, mode: str = "modulus", is_matrix: bool = True, **kwargs):
        """Takes the vector field and gives the magnitude requested.

        Args:
            kind (str): 'E', 'H', 'EH', 'fields', 'intensity', 'intensities', 'phases', 'poynting_vector',
                        'poynting_vector_averaged', 'poynting_total', 'energy_density', 'irradiance',
                        'stokes', 'params_ellipse'
            mode (str): 'modulus', 'real', 'imag', 'phase', 'dB'
            is_matrix (bool): If True returns matrices. If False, each matrix is returned as a
                scalar field of the same frame (for example Scalar_field_X), ready to draw.
            **kwargs: additional arguments for get_vector

        Returns:
            The matrices (or scalar fields) of the kind requested. For 'E': (Ex, Ey, Ez).
            For 'fields' and 'EH': ((Ex, Ey, Ez), (Hx, Hy, Hz)), with None instead of H if it has not been computed.
        """

        data = get_vector(self, kind, mode, **kwargs)
        if is_matrix:
            return data
        return vector_to_scalar_fields(self, data)

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def apply_mask(self, u, new_field: bool = False):
        """Multiply field by binary scalar mask: self.Ex = self.Ex * u.u

        Args:
            u (Scalar_mask_X): mask
        """
        if new_field == False:
            self.Ex = self.Ex * u.u
            self.Ey = self.Ey * u.u
            self.Ez = self.Ez * u.u
        else:
            E_new = self.duplicate()
            E_new.Ex = self.Ex * u.u
            E_new.Ey = self.Ey * u.u
            E_new.Ez = self.Ez * u.u
            return E_new

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def intensity(self):
        """Returns intensity.

        Returns:
            intensity (ndarray). Intensity
        """
        intensity = self.get("intensity")

        return intensity

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def normalize(self, kind: str = "amplitude"):
        """Normalizes the field, to the maximum intensity.

        Args:
            kind (str): 'amplitude' or 'intensity'.
        """

        if kind == "amplitude":
            maximum = np.sqrt(np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2 + np.abs(self.Ez) ** 2).max()
        elif kind == "intensity":
            maximum = (np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2 + np.abs(self.Ez) ** 2).max()

        self.Ex = self.Ex / maximum
        self.Ey = self.Ey / maximum
        self.Ez = self.Ez / maximum

    def VCZT(self, z, xout=None, verbose: bool = False, device: str | None = None, check: bool = False):
        """Vector Z Chirped Transform algorithm (VCZT): vector Rayleigh-Sommerfeld propagation (as VRS, Ye 2013)
        to an output window of any size and position, with the chirp z-transform (see Scalar_field_X.CZT).

            Ex = CZT[Ex0],   Ey = CZT[Ey0],   Ez = -RS_x[Ex0]

        RS_x is the convolution with the kernel dG/dx = dG/dz (x - x') / z, so RS_x[Ex0] = (x CZT[Ex0] - CZT[x' Ex0]) / z:
        Ez is computed with two more CZT. The propagated field is transverse (div E = 0).

        Args:
            z (float or np.array): diffraction distance
            xout (float or np.array): x array with positions of the output plane (equispaced)
            verbose (bool): If True it prints the time.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            check (bool): If True, the result is compared (Ex and Ey) with the direct sum of RS at a few output points (in the plane with the smallest |z|) and a warning is given if the error is larger than 5 %: z too short for the approximation of CZT. It costs about as much as CZT, or more for large fields.

        Returns:
            One z, one x: (Ex, Ey, Ez), complex numbers.
            One z, several x: Vector_field_X.
            Several z, one x: Vector_field_Z.
            Several z, several x: Vector_field_XZ.
            Only E is computed: H of the fields returned is None.

        References:
            - Hu, Yanlei, et al. "Efficient full-path optical calculation of scalar and vector diffraction using the
              Bluestein method." Light: Science & Applications 9.1 (2020): 119.
            - H. Ye et al., Laser Phys. Lett. 10, 065004 (2013). DOI: 10.1088/1612-2011/10/6/065004
        """
        time1 = time.time()

        if xout is None:
            xout = self.x

        zs = np.atleast_1d(np.asarray(z, dtype=float))
        xs = np.atleast_1d(np.asarray(xout, dtype=float))
        bk = get_backend(device)

        def czt(u, check_u=False):
            # shape (num_z, num_x); check_u: warning if z is too short for CZT (only for Ex and Ey)
            return CZT_planes(u, self.x, self.wavelength, zs, xs, bk, check_u)

        Ex = czt(self.Ex, check)
        Ey = czt(self.Ey, check)
        Ez = -(xs[None, :] * Ex - czt(self.x * self.Ex)) / zs[:, None]

        if verbose is True:
            print(f"VCZT: {len(zs)} planes z, {len(xs)} points x, time = {time.time() - time1:2.4f} s")

        if len(zs) == 1:
            if len(xs) == 1:
                return Ex[0, 0], Ey[0, 0], Ez[0, 0]
            E_out = Vector_field_X(xs, self.wavelength)
            E_out.Ex, E_out.Ey, E_out.Ez = Ex[0], Ey[0], Ez[0]
            return E_out

        if len(xs) == 1:
            from diffractio.vector_fields_Z import Vector_field_Z

            E_out = Vector_field_Z(zs, self.wavelength)
            E_out.Ex, E_out.Ey, E_out.Ez = Ex[:, 0], Ey[:, 0], Ez[:, 0]
            return E_out

        from diffractio.vector_fields_XZ import Vector_field_XZ

        E_out = Vector_field_XZ(xs, zs, self.wavelength)
        E_out.Ex, E_out.Ey, E_out.Ez = Ex, Ey, Ez
        return E_out

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: Draw_Vector_X_Options = "intensity",
        logarithm: float = 0,
        normalize: bool = False,
        cut_value: float | bool = None,
        filename: str = "",
        draw: bool = True,
        **kwargs,
    ):
        """Draws electromagnetic field.

        Args:
            kind (str):  'intensity', 'intensities', 'intensities_rz', 'phases', 'fields', 'stokes'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
            filename (str): if not '' stores drawing in file,

        Returns:
            idfig ():
        """

        if draw is True:
            if kind == "intensity":
                id_fig = self.__draw_intensity__(logarithm, normalize, cut_value, **kwargs)

            elif kind == "intensities":
                id_fig = self.__draw_intensities__(logarithm, normalize, cut_value, **kwargs)

            elif kind == "phases":
                id_fig = self.__draw_phases__(**kwargs)

            elif kind == "fields":
                id_fig = self.__draw_fields__(logarithm, normalize, cut_value, **kwargs)

            elif kind == "stokes":
                id_fig = self.__draw_stokes__(logarithm, normalize, cut_value, **kwargs)

            elif kind == "param_ellipses":
                id_fig = self.__draw_param_ellipse__(logarithm, normalize, cut_value, **kwargs)

            else:
                raise ValueError(f"draw: kind {kind!r} does not exist. Use one of {get_args(Draw_Vector_X_Options)}")

            if filename != "":
                plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)

            return id_fig

    @check_none("x", raise_exception=bool_raise_exception)
    def __draw_intensity__(self, logarithm: float, normalize: bool, cut_value: float):
        """Draws the intensity.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """

        intensity = self.get("intensity")
        intensity = normalize_draw(intensity, logarithm, normalize, cut_value)

        plt.figure()
        h1 = plt.subplot(1, 1, 1)
        plt.plot(self.x, intensity, "k", lw=2)
        plt.xlim(self.x[0], self.x[-1])
        plt.ylim(ymin=0)
        plt.xlabel(r"x ($\mu$m)", fontsize=16)
        plt.ylabel("I(x)", fontsize=16)

        return h1

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_intensities__(self, logarithm: float, normalize: bool, cut_value: float):
        """internal function: draws phase

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """

        tx, ty = rcParams["figure.figsize"]

        intensity1 = np.abs(self.Ex) ** 2

        intensity2 = np.abs(self.Ey) ** 2

        intensity3 = np.abs(self.Ez) ** 2
        intensity1, intensity2, intensity3 = normalize_draw_group(
            (intensity1, intensity2, intensity3), logarithm, normalize, cut_value
        )

        intensity_max = np.max((intensity1.max(), intensity2.max(), intensity3.max()))

        percentage_z = 0.01

        if intensity3.max() < percentage_z * intensity_max:
            plt.figure(figsize=(2 * tx, ty))

            h1 = plt.subplot(1, 2, 1)
            self.__draw1__(intensity1, ylabel="r$I_x$", title="")
            plt.ylim(0, intensity_max)

            h2 = plt.subplot(1, 2, 2)
            self.__draw1__(intensity2, ylabel="r$I_y$", title="")
            plt.ylim(0, intensity_max)

            plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            plt.tight_layout()

            return h1, h2, None
        else:
            plt.figure(figsize=(3 * tx, ty))

            h1 = plt.subplot(1, 3, 1)
            self.__draw1__(intensity1, ylabel="r$I_x$", title="")
            plt.ylim(0, intensity_max)

            h2 = plt.subplot(1, 3, 2)
            self.__draw1__(intensity2, ylabel="r$I_y$", title="")
            plt.ylim(0, intensity_max)

            h3 = plt.subplot(1, 3, 3)
            self.__draw1__(intensity3, ylabel="r$I_z", title="")
            plt.ylim(0, intensity_max)

            plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            plt.tight_layout()

            return h1, h2, h3

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_phases__(self):
        """internal function: draws phase

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """

        tx, ty = rcParams["figure.figsize"]

        logarithm = 0
        normalize = False
        cut_value = None

        intensity1 = np.abs(self.Ex) ** 2

        intensity2 = np.abs(self.Ey) ** 2

        intensity3 = np.abs(self.Ez) ** 2
        intensity1, intensity2, intensity3 = normalize_draw_group(
            (intensity1, intensity2, intensity3), logarithm, normalize, cut_value
        )

        intensity_max = np.max((intensity1.max(), intensity2.max(), intensity3.max()))

        percentage_z = 0.01

        if intensity3.max() < percentage_z * intensity_max:
            plt.figure(figsize=(2 * tx, ty))

            h1 = plt.subplot(1, 2, 1)
            phase = np.angle(self.Ex)
            intensity = np.abs(self.Ex) ** 2
            phase[intensity < percentage_intensity * (intensity.max())] = 0

            self.__draw1__(phase / degrees, ylabel=r"$\phi_x$", title="")
            plt.ylim(-180, 180)

            h2 = plt.subplot(1, 2, 2)
            phase = np.angle(self.Ey)
            intensity = np.abs(self.Ey) ** 2
            phase[intensity < percentage_intensity * (intensity.max())] = 0

            self.__draw1__(phase / degrees, ylabel=r"$\phi_y$", title="")
            plt.ylim(-180, 180)

            plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            plt.tight_layout()

            return h1, h2

        else:
            plt.figure(figsize=(3 * tx, ty))

            h1 = plt.subplot(1, 3, 1)
            phase = np.angle(self.Ex)
            intensity = np.abs(self.Ex) ** 2
            phase[intensity < percentage_intensity * (intensity.max())] = 0

            self.__draw1__(phase / degrees, ylabel=r"$\phi_x$", title="")
            plt.ylim(-180, 180)

            h2 = plt.subplot(1, 3, 2)
            phase = np.angle(self.Ey)
            intensity = np.abs(self.Ey) ** 2
            phase[intensity < percentage_intensity * (intensity.max())] = 0

            self.__draw1__(phase / degrees, ylabel=r"$\phi_y$", title="")
            plt.ylim(-180, 180)

            h3 = plt.subplot(1, 3, 3)
            phase = np.angle(self.Ez)
            intensity = np.abs(self.Ez) ** 2
            phase[intensity < percentage_intensity * (intensity.max())] = 0

            self.__draw1__(phase / degrees, ylabel=r"$\phi_z$", title="")
            plt.ylim(-180, 180)

            plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            plt.tight_layout()

            return h1, h2, h3

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_fields__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        color_intensity: str = CONF_DRAWING["color_intensity"],
        color_phase: str = CONF_DRAWING["color_phase"],
    ):
        """__internal__: draws amplitude and phase in 2x2 drawing

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            title (str): title of figure
            cut_value (float): If not None, cuts the maximum intensity to this value

        """

        intensity_x = np.abs(self.Ex) ** 2

        intensity_y = np.abs(self.Ey) ** 2
        intensity_x, intensity_y = normalize_draw_group((intensity_x, intensity_y), logarithm, normalize, cut_value)

        intensity_max = np.max((intensity_x.max(), intensity_y.max()))
        tx, ty = rcParams["figure.figsize"]

        plt.figure(figsize=(2 * tx, 2 * ty))

        h1 = plt.subplot(2, 2, 1)

        self.__draw1__(intensity_x, r"$I_x$")
        plt.clim(0, intensity_max)

        h2 = plt.subplot(2, 2, 2)
        self.__draw1__(intensity_y, r"$I_y$")
        plt.clim(0, intensity_max)

        h3 = plt.subplot(2, 2, 3)
        phase = np.angle(self.Ex)
        phase[intensity_x < percentage_intensity * (intensity_x.max())] = 0

        self.__draw1__(phase / degrees, color_phase, r"$\phi_x$")
        plt.clim(-180, 180)

        h4 = plt.subplot(2, 2, 4)
        phase = np.angle(self.Ey)
        phase[intensity_y < percentage_intensity * (intensity_y.max())] = 0

        self.__draw1__(phase / degrees, color_phase, r"$\phi_y$")
        plt.clim(-180, 180)
        h4 = plt.gca()
        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
        plt.tight_layout()
        return h1, h2, h3, h4

    def __draw_stokes__(self, logarithm: float | bool, normalize: bool, cut_value: float):
        """__internal__: computes and draws CI, CQ, CU, CV parameters

        Args:
            logarithm (float | bool): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): _description_
            cut_value (float): _description_

        Returns:
            _type_: _description_
        """

        tx, ty = rcParams["figure.figsize"]

        S0, S1, S2, S3 = self.get("stokes")
        S0, S1, S2, S3 = normalize_draw_group((S0, S1, S2, S3), logarithm, normalize, cut_value)

        intensity_max = S0.max()

        plt.figure(figsize=(2 * tx, 2 * ty))
        h1 = plt.subplot(2, 2, 1)
        self.__draw1__(S0, "r$S_0$")
        plt.ylim(0, intensity_max)

        h2 = plt.subplot(2, 2, 2)
        self.__draw1__(S1, r"$S_1$")
        plt.ylim(-intensity_max, intensity_max)

        h3 = plt.subplot(2, 2, 3)
        self.__draw1__(S2, r"$S_2$")
        plt.ylim(-intensity_max, intensity_max)

        h4 = plt.subplot(2, 2, 4)
        self.__draw1__(S3, r"$S_3$")
        plt.ylim(-intensity_max, intensity_max)

        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
        plt.tight_layout()
        return (h1, h2, h3, h4)

    def __draw_param_ellipse__(self, logarithm: float, normalize: bool, cut_value: float):
        """_internal__: computes and draws polariations ellipses

        Args:
            logarithm (bool | float): _description_
            normalize (bool): _description_
            cut_value (float): _description_

        Returns:
            _type_: _description_
        """
        A, B, theta, h = self.get("params_ellipse")

        tx, ty = rcParams["figure.figsize"]

        plt.figure(figsize=(2 * tx, 2 * ty))

        max_intensity = max(A.max(), B.max())

        h1 = plt.subplot(2, 2, 1)
        self.__draw1__(A, "$A$")
        plt.ylim(0, max_intensity)
        h2 = plt.subplot(2, 2, 2)
        self.__draw1__(B, "$B$")
        plt.ylim(0, max_intensity)

        h3 = plt.subplot(2, 2, 3)
        self.__draw1__(theta / degrees, r"$\phi$")
        plt.ylim(-180, 180)

        h4 = plt.subplot(2, 2, 4)
        self.__draw1__(h, r"$h$")
        plt.ylim(-180, 180)

        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
        plt.tight_layout()

        return (h1, h2, h3, h4)

    @check_none("x", raise_exception=bool_raise_exception)
    def __draw1__(self, data: NDArrayFloat, ylabel: str = "", title: str = ""):
        """Draws image.

        Args:
            data (numpy.array): array with drawing
            ylabel (str): ylabel
            title (str): title of drawing
        """

        plt.plot(self.x, data, "k", lw=2)
        plt.xlim(self.x[0], self.x[-1])
        plt.ylim(ymin=0)
        plt.xlabel(r"x ($\mu$m)")
        plt.ylabel(ylabel)
        plt.title(title)
