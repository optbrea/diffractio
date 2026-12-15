# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        vector_fields_XZ.py
# Purpose:     Class for handling vector fields in the XZ plane
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


# flake8: noqa

"""
Vector_field_XZ: electromagnetic field (E, H) in a plane XZ, with a refractive index n(x, z).

Created with ``Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)``.

Lengths are in micrometres (um = 1). Ex, ..., Hz, n, X and Z have shape (len(z), len(x)): Ex[k, i] is the
field at (x[i], z[k]).

Main attributes:

    * x, z (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * n (numpy.array): refractive index.
    * Ex, Ey, Ez (numpy.array): components of the electric field.
    * Hx, Hy, Hz (numpy.array): components of the magnetic field (after propagation).
    * Ex0, Ey0 (numpy.array): incident field, at the first z.
    * X, Z (numpy.array): positions of each point (numpy.meshgrid).
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``normalize``, ``cut_resample``, ``apply_mask``,
      ``refractive_index_from_scalarXZ``, ``get``, ``size``, ``save_data``, ``load_data``
    * Propagation: ``incident_field``, ``FP_WPM``, ``BWPM``, ``final_field``
    * Parameters: ``intensity``, ``check_energy``, ``encircled_energy``, ``radius_encircled_energy``,
      ``degree_of_paraxiality``, ``surface_detection``
    * Drawing: ``draw``

Functions of the module: ``FP_PWD_kernel_simple``, ``FP_WPM_schmidt_kernel``, ``BWPM_kernel_simple``,
``BWPM_schmidt_kernel``, ``schmidt_kernel``, ``wpm_planes`` (also used by Vector_field_XYZ), ``draw2D_xz``.
"""

from typing import get_args
import copy
import warnings
from matplotlib import cm, rcParams
import time
from scipy.constants import epsilon_0, mu_0
from scipy.constants import c as speed_of_light
from scipy.interpolate import RectBivariateSpline
import cmath


from .__init__ import degrees, eps, mm, np, plt
from .config import (
    Draw_refractive_index_Options,
    bool_raise_exception,
    CONF_DRAWING,
    get_vector_options,
    Draw_Vector_XZ_Options,
)
from .utils_typing import npt, Any, NDArray, NDArrayFloat, NDArrayComplex
from .utils_common import (
    get_date,
    load_data_common,
    save_data_common,
    check_none,
    get_vector,
    vector_to_scalar_fields,
    is_empty,
)
from .utils_common import get_instance_size_MB
from .utils_drawing import UNITS, add_colorbar, colorbar_label, draw2D, draw_edges, normalize_draw, normalize_draw_group, reduce_matrix_size
from .backend import get_backend
from .utils_math import absorbing_edges_option, extend_field, outside_padding, padded_coordinates, planes_with_edges, uniform_step
from .utils_math import get_k, nearest
from .utils_math import WPM_POWER_TOLERANCE_VECTOR, WPM_damping, warn_WPM_power
from .utils_optics import detect_surfaces, fresnel_equations_kx, normalize_field
from .utils_optics import encircled_energy as _encircled_energy, radius_encircled_energy as _radius_encircled_energy
from .scalar_fields_X import Scalar_field_X
from .scalar_fields_XZ import Scalar_field_XZ
from .scalar_masks_XZ import Scalar_mask_XZ
from .vector_fields_X import Vector_field_X

from .utils_common import get_vector_options

from py_pol.jones_vector import Jones_vector

from numpy.lib.scimath import sqrt as csqrt

percentage_intensity_config = CONF_DRAWING["percentage_intensity"]


class Vector_field_XZ:
    """Class for vectorial fields.

    Args:
        x (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        wavelength (float): wavelength of the incident field
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        self.wavelength (float): wavelength of the incident field.
        self.Ex (numpy.array): Electric_x field
        self.Ey (numpy.array): Electric_y field
        self.Ez (numpy.array): Electric_z field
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

        self.X, self.Z = np.meshgrid(x, z)

        self.Ex = np.zeros_like(self.X, dtype=complex)
        self.Ey = np.zeros_like(self.X, dtype=complex)
        self.Ez = np.zeros_like(self.X, dtype=complex)

        self.Hx = None
        self.Hy = None
        self.Hz = None

        self.n = n_background * np.ones_like(self.X, dtype=complex)
        self.borders = None

        self.Ex0 = np.zeros_like(self.x)
        self.Ey0 = np.zeros_like(self.x)

        self.reduce_matrix = "standard"  # 'None, 'standard', (5,5)
        self.type = "Vector_field_XZ"
        self.info = info
        self.date = get_date()
        self.CONF_DRAWING = CONF_DRAWING

    @check_none("x", "z", "Ex", "Ey", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents data from class."""

        intensity = self.intensity()
        Imin = intensity.min()
        Imax = intensity.max()

        print("{}\n - x:  {},   z:  {},   Ex:  {}".format(self.type, self.x.shape, self.z.shape, self.Ex.shape))

        print(
            " - xmin:       {:2.2f} um,  xmax:      {:2.2f} um,  Dx:   {:2.2f} um".format(
                self.x[0], self.x[-1], self.x[1] - self.x[0]
            )
        )
        print(
            " - zmin:       {:2.2f} um,  zmax:      {:2.2f} um,  Dz:   {:2.2f} um".format(
                self.z[0], self.z[-1], self.x[1] - self.z[0]
            )
        )
        print(" - Imin:       {:2.2f},     Imax:      {:2.2f}".format(Imin, Imax))

        print(" - nmin:       {:2.2f},     nmax:      {:2.2f}".format(self.n.min(), self.n.max()))

        print(" - wavelength: {:2.2f} um".format(self.wavelength))
        print(" - date:       {}".format(self.date))
        print(" - info:       {}".format(self.info))

        return ""

    @check_none("x", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __add__(self, other):
        """adds two Vector_field_X. For example two light sources or two masks

        Args:
            other (Vector_field_X): 2nd field to add
            kind (str): instruction how to add the fields:

        Returns:
            Vector_field_X: `E3 = E1 + E2`
        """

        EM = Vector_field_XZ(self.x, self.z, self.wavelength)

        EM.Ex = self.Ex + other.Ex
        EM.Ey = self.Ey + other.Ey
        EM.Ez = self.Ez + other.Ez

        return EM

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
        """Load data from a file to a Vector_field_X.
            The methods included are: npz, matlab

        Args:
            filename (str): filename
            verbose (bool): shows data process by screen
        """
        dict0 = load_data_common(self, filename)

        if dict0 is not None:
            if isinstance(dict0, dict):
                self.__dict__ = dict0
            else:
                raise Exception("no dictionary in load_data")

        if verbose is True:
            print(dict0.keys())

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

    def size(self, verbose: bool = False):
        """returns the size of the instance in MB.

        Args:
            verbose (bool, optional): prints size in Mb. Defaults to False.

        Returns:
            float: size in MB
        """

        return get_instance_size_MB(self, verbose)

    def normalize(self, kind="amplitude", new_field: bool = False):
        """Normalizes the field so that intensity.max()=1.

        Args:
            new_field (bool): If False the computation goes to self.u. If True a new instance is produced
            kind (str): 'amplitude', or 'intensity'

        Returns
            u (numpy.array): normalized optical field
        """

        return normalize_field(self, kind, new_field)

    @check_none("x", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def cut_resample(
        self,
        x_limits: tuple[float, float] | None = None,
        z_limits: tuple[float, float] | None = None,
        num_points: int | None = None,
        new_field: bool = False,
        interp_kind: tuple[int, int] = (3, 1),
    ):
        """Cuts the field to the range (x0,x1). (z0,z1). If one of this x0,x1 positions is out of the self.x range it do nothing. It is also valid for resampling the field, just write x0,x1 as the limits of self.x

        Args:
            x_limits (float,float): (x0,x1) starting and final points to cut. if '' - takes the current limit x[0] and x[-1]
            z_limits (float,float): (z0,z1) - starting and final points to cut. if '' - takes the current limit z[0] and z[-1]
            num_points (int): it resamples x, z and u. [], '',0,None -> it leave the points as it is
            new_field (bool): it returns a new Scalar_field_Xz
            interp_kind (int): numbers between 1 and 5
        """
        if x_limits is None:
            x0 = self.x[0]
            x1 = self.x[-1]
        else:
            x0, x1 = x_limits

        if z_limits is None:
            z0 = self.z[0]
            z1 = self.z[-1]
        else:
            z0, z1 = z_limits

        if x0 < self.x[0]:
            x0 = self.x[0]
        if x1 > self.x[-1]:
            x1 = self.x[-1]

        if z0 < self.z[0]:
            z0 = self.z[0]
        if z1 > self.z[-1]:
            z1 = self.z[-1]

        i_x0, _, _ = nearest(self.x, x0)
        i_x1, _, _ = nearest(self.x, x1)
        i_z0, _, _ = nearest(self.z, z0)
        i_z1, _, _ = nearest(self.z, z1)

        kxu, kxn = interp_kind

        if not is_empty(num_points, zero=True):
            num_points_x, num_points_z = num_points
            x_new = np.linspace(x0, x1, num_points_x)
            z_new = np.linspace(z0, z1, num_points_z)
            X_new, Z_new = np.meshgrid(x_new, z_new)

            print(" size z_new, x_new", z_new.shape, x_new.shape)

            f_interp_abs_Ex = RectBivariateSpline(self.z, self.x, np.abs(self.Ex), kx=kxu, ky=kxu, s=0)
            f_interp_phase_Ex = RectBivariateSpline(self.z, self.x, np.angle(self.Ex), kx=kxu, ky=kxu, s=0)

            f_interp_abs_Ey = RectBivariateSpline(self.z, self.x, np.abs(self.Ey), kx=kxu, ky=kxu, s=0)
            f_interp_phase_Ey = RectBivariateSpline(self.z, self.x, np.angle(self.Ey), kx=kxu, ky=kxu, s=0)

            f_interp_abs_Ez = RectBivariateSpline(self.z, self.x, np.abs(self.Ez), kx=kxu, ky=kxu, s=0)
            f_interp_phase_Ez = RectBivariateSpline(self.z, self.x, np.angle(self.Ez), kx=kxu, ky=kxu, s=0)

            f_interp_abs_Hx = RectBivariateSpline(self.z, self.x, np.abs(self.Hx), kx=kxu, ky=kxu, s=0)
            f_interp_phase_Hx = RectBivariateSpline(self.z, self.x, np.angle(self.Hx), kx=kxu, ky=kxu, s=0)

            f_interp_abs_Hy = RectBivariateSpline(self.z, self.x, np.abs(self.Hy), kx=kxu, ky=kxu, s=0)
            f_interp_phase_Hy = RectBivariateSpline(self.z, self.x, np.angle(self.Hy), kx=kxu, ky=kxu, s=0)

            f_interp_abs_Hz = RectBivariateSpline(self.z, self.x, np.abs(self.Hz), kx=kxu, ky=kxu, s=0)
            f_interp_phase_Hz = RectBivariateSpline(self.z, self.x, np.angle(self.Hz), kx=kxu, ky=kxu, s=0)

            f_interp_abs_n = RectBivariateSpline(self.z, self.x, np.abs(self.n), kx=kxu, ky=kxu, s=0)
            f_interp_phase_n = RectBivariateSpline(self.z, self.x, np.angle(self.n), kx=kxu, ky=kxu, s=0)

            Ex_new_abs = f_interp_abs_Ex(z_new, x_new)
            Ex_new_phase = f_interp_phase_Ex(z_new, x_new)
            Ex_new = Ex_new_abs * np.exp(1j * Ex_new_phase)

            Ey_new_abs = f_interp_abs_Ey(z_new, x_new)
            Ey_new_phase = f_interp_phase_Ey(z_new, x_new)
            Ey_new = Ey_new_abs * np.exp(1j * Ey_new_phase)

            Ez_new_abs = f_interp_abs_Ez(z_new, x_new)
            Ez_new_phase = f_interp_phase_Ez(z_new, x_new)
            Ez_new = Ez_new_abs * np.exp(1j * Ez_new_phase)

            Hx_new_abs = f_interp_abs_Hx(z_new, x_new)
            Hx_new_phase = f_interp_phase_Hx(z_new, x_new)
            Hx_new = Hx_new_abs * np.exp(1j * Hx_new_phase)

            Hy_new_abs = f_interp_abs_Hy(z_new, x_new)
            Hy_new_phase = f_interp_phase_Hy(z_new, x_new)
            Hy_new = Hy_new_abs * np.exp(1j * Hy_new_phase)

            Hz_new_abs = f_interp_abs_Hz(z_new, x_new)
            Hz_new_phase = f_interp_phase_Hz(z_new, x_new)
            Hz_new = Hz_new_abs * np.exp(1j * Hz_new_phase)

            n_new_abs = f_interp_abs_n(z_new, x_new)
            n_new_phase = f_interp_phase_n(z_new, x_new)
            n_new = n_new_abs * np.exp(1j * n_new_phase)

        else:
            iz_s = slice(i_z0, i_z1)
            jx_s = slice(i_x0, i_x1)
            x_new = self.x[jx_s]
            z_new = self.z[iz_s]
            X_new, Z_new = np.meshgrid(x_new, z_new)
            Ex_new = self.Ex[iz_s, jx_s]
            Ey_new = self.Ey[iz_s, jx_s]
            Ez_new = self.Ez[iz_s, jx_s]
            Hx_new = self.Hx[iz_s, jx_s]
            Hy_new = self.Hy[iz_s, jx_s]
            Hz_new = self.Hz[iz_s, jx_s]

            n_new = self.n[iz_s, jx_s]

        if new_field is False:
            self.x = x_new
            self.z = z_new
            self.Ex = Ex_new
            self.Ey = Ey_new
            self.Ez = Ez_new
            self.Hx = Hx_new
            self.Hy = Hy_new
            self.Hz = Hz_new
            self.X = X_new
            self.Z = Z_new
            self.n = n_new
        else:
            field = Vector_field_XZ(x=x_new, z=z_new, wavelength=self.wavelength)
            field.Ex = Ex_new
            field.Ey = Ey_new
            field.Ez = Ez_new
            field.Hx = Hx_new
            field.Hy = Hy_new
            field.Hz = Hz_new
            field.n = n_new
            return field

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def incident_field(
        self,
        E0: Vector_field_X | None = None,
        u0: Scalar_field_X | None = None,
        j0: Jones_vector | None = None,
        z0: float | None = None,
    ):
        """Includes the incident field in Vector_field_XZ.

        It can be performed using a Vector_field_X E0 or a Scalar_field_X u0 + Jones_vector j0.

        Args:
            E0 (Vector_field_X | None): Vector field of the incident field.
            u0 (Scalar_field_x | None): Scalar field of the incident field.
            j0 (py_pol.Jones_vector | None): Jones vector of the incident field.
            z0 (float | None): position of the incident field. if None, the field is at the beginning.
        """

        if np.logical_and.reduce((E0 is None, u0 is not None, j0 is not None)):
            E0 = Vector_field_X(self.x, self.wavelength, self.n_background)
            E0.Ex = u0.u * j0.M[0]
            E0.Ey = u0.u * j0.M[1]

        if is_empty(z0):
            self.Ex0 = E0.Ex
            self.Ey0 = E0.Ey

            self.Ex[0, :] = self.Ex[0, :] + E0.Ex
            self.Ey[0, :] = self.Ey[0, :] + E0.Ey
        else:
            iz, _, _ = nearest(self.z, z0)
            self.Ex[iz, :] = self.Ex[iz, :] + E0.Ex
            self.Ey[iz, :] = self.Ey[iz, :] + E0.Ey
            # FP_WPM and BWPM start from these sources (B71)
            if getattr(self, "E_sources", None) is None or self.E_sources[0].shape != self.Ex.shape:
                self.E_sources = (np.zeros_like(self.Ex), np.zeros_like(self.Ey))
            self.E_sources[0][iz, :] = self.E_sources[0][iz, :] + E0.Ex
            self.E_sources[1][iz, :] = self.E_sources[1][iz, :] + E0.Ey

    @check_none("x", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def final_field(self):
        """Returns the final field as a Vector_field_X."""

        EH_final = Vector_field_X(
            x=self.x,
            wavelength=self.wavelength,
            n_background=self.n_background,
            info="from final_field at z0= {} um".format(self.z[-1]),
        )
        EH_final.Ex = self.Ex[-1, :]
        EH_final.Ey = self.Ey[-1, :]
        EH_final.Ez = self.Ez[-1, :]
        if self.Hx is not None:
            EH_final.Hx = self.Hx[-1, :]
            EH_final.Hy = self.Hy[-1, :]
            EH_final.Hz = self.Hz[-1, :]
        return EH_final

    def refractive_index_from_scalarXZ(self, u_xz: Scalar_mask_XZ):
        """
        Refractive_index_from_scalarXZ. Gets the refractive index from a Scalar field and passes to a vector field.

        Obviously, the refractive index is isotropic.

        Args:
            self (Vector_field_XZ): Vector_field_XZ
            u_xz (Scalar_mask_XZ): Scalar_mask_XZ
        """
        self.n = u_xz.n

        edges = self.surface_detection(has_draw=False)

        self.borders = edges
        return edges

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def degree_of_paraxiality(self, kind: str = "flux") -> NDArrayFloat:
        """Degree of paraxiality at each plane z, from E and H.

        - kind='flux' (El Gawhary and Severini 2008): P(z) = int Sz / int (c/n) <u>, the mean cosine of the
          plane waves weighted with their energy. It is the quotient of the curves of check_energy.
        - kind='energy' (Wang and Li 2012): P(z) = (W_t - W_z) / W_t, with the energies of the transverse and
          longitudinal components of E and H.

        In a homogeneous medium it does not change with z (once the evanescent waves have decayed), and it is
        the same as degree_of_paraxiality of the field at the first plane. Both definitions suppose a homogeneous
        plane: where the plane crosses an object (e.g. the curved face of a lens) P(z) has no clear meaning.
        It is meant for fields that travel forward: with reflected light (BWPM) its negative Sz lowers P.

        Args:
            kind (str): 'flux' or 'energy'.

        Returns:
            np.array: degree of paraxiality at each z.
        """
        if kind not in ("flux", "energy"):
            raise ValueError(f"kind must be 'flux' or 'energy', not {kind!r}")

        if kind == "flux":
            Sz = self.get("poynting_vector_averaged")[2]
            U = self.get("energy_density")
            return Sz.sum(axis=1) / (speed_of_light / np.real(self.n) * U).sum(axis=1)

        epsilon = epsilon_0 * np.real(self.n**2)
        E_t2 = np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2
        H_t2 = np.abs(self.Hx) ** 2 + np.abs(self.Hy) ** 2
        W_t = epsilon * E_t2 + mu_0 * H_t2
        W_z = epsilon * np.abs(self.Ez) ** 2 + mu_0 * np.abs(self.Hz) ** 2
        W_t, W_z = W_t.sum(axis=1), W_z.sum(axis=1)
        return (W_t - W_z) / W_t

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

    def get(self, kind: get_vector_options, mode: str = "modulus", is_matrix: bool = True, **kwargs):
        """Takes the vector field and gives the magnitude requested.

        Args:
            kind (str): 'E', 'H', 'EH', 'fields', 'intensity', 'intensities', 'phases', 'poynting_vector',
                        'poynting_vector_averaged', 'poynting_total', 'energy_density', 'irradiance',
                        'stokes', 'params_ellipse'
            mode (str): 'modulus', 'real', 'imag', 'phase', 'dB'
            is_matrix (bool): If True returns matrices. If False, each matrix is returned as a
                scalar field of the same frame (for example Scalar_field_XZ), ready to draw.
            **kwargs: additional arguments for get_vector

        Returns:
            The matrices (or scalar fields) of the kind requested. For 'E': (Ex, Ey, Ez).
            For 'fields' and 'EH': ((Ex, Ey, Ez), (Hx, Hy, Hz)), with None instead of H if it has not been computed.
        """

        data = get_vector(self, kind, mode, **kwargs)
        if is_matrix:
            return data
        return vector_to_scalar_fields(self, data)

    @check_none("x", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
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

    def _propagate_outside(self, method: str, matrix: bool, **kwargs):
        """Internal: absorbing_edges='outside'. The window is extended in x (OUTSIDE_FACTOR), with the
        refractive index of its edges (an object that reaches the edge continues), the incident field continues
        (extend_field: a plane wave that fills the window is not cut by its edges), the sources are zero in the
        added part, the light is propagated with the absorbing mask, which falls in the added part, and the
        fields are cut to the window."""
        pad = outside_padding(len(self.x))
        window = slice(pad, pad + len(self.x))
        big = Vector_field_XZ(
            x=padded_coordinates(self.x, pad), z=self.z, wavelength=self.wavelength, n_background=self.n_background
        )
        big.n = np.pad(self.n, ((0, 0), (pad, pad)), mode="edge")
        big.Ex0 = extend_field(self.Ex0, pad)
        big.Ey0 = extend_field(self.Ey0, pad)
        sources = getattr(self, "E_sources", None)
        if sources is not None:
            big.E_sources = tuple(np.pad(source, ((0, 0), (pad, pad))) for source in sources)

        output = getattr(big, method)(absorbing_edges=True, matrix=False, **kwargs)
        for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            setattr(self, name, getattr(big, name)[:, window])
        if hasattr(big, "BWPM_iterations"):
            self.BWPM_iterations = big.BWPM_iterations

        if matrix is True:
            return (self.Ex, self.Ey, self.Ez), (self.Hx, self.Hy, self.Hz)
        if isinstance(output, Vector_field_XZ):  # BWPM: the field propagated backwards
            back = self.duplicate(clear=True)
            for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
                setattr(back, name, getattr(output, name)[:, window])
            return back
        return None

    def _restart_from_sources(self):
        """Internal: before FP_WPM and BWPM, Ex and Ey only have the sources placed with
        incident_field(E0, z0=z0). Otherwise a second propagation is added to the first one (B71).
        """
        sources = getattr(self, "E_sources", None)
        if sources is None:
            self.Ex = np.zeros_like(self.Ex)
            self.Ey = np.zeros_like(self.Ey)
        elif sources[0].shape != self.Ex.shape:
            raise ValueError("the sources of incident_field(E0, z0) do not fit E: call incident_field again")
        else:
            self.Ex = sources[0].copy()
            self.Ey = sources[1].copy()

    @check_none("x", "z", raise_exception=bool_raise_exception)
    def FP_WPM(
        self,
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
        WPM Method. 'schmidt methodTrue is very fast, only needs discrete number of refractive indexes'

        Args:
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index continues
                at the edges, the absorbing mask is in the added part, and the result is cut back to the
                window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.1).
            pow_edge (float): If absorbing_edges, power of the supergaussian
            matrix (bool): if True returns a matrix else
            verbose (bool): If True prints information
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest
                refractive index, which removes a spurious mode of WPM in structures of high contrast narrower
                than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).
            device (str): "cpu", "gpu" or "gpu:N" (None: the default device, see diffractio.backend).
            num_planes (int): planes moved together to the device (None: as many as fit in its memory).

        A warning is given if the flux of the Poynting vector grows along z, which happens in these structures.
        Plane waves that are evanescent in the medium of a pixel are not transmitted as propagating waves in
        the next plane (B103). With TM light and curved surfaces of high contrast (n = 1.5 in air) the power
        can still grow some tens of percent, by waves close to grazing incidence: use kappa ~ 0.05 then.

        References:
            - 1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.
            - 2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.
        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        if isinstance(absorbing_edges, str) and absorbing_edges == "outside":
            return self._propagate_outside(
                "FP_WPM", matrix, pow_edge=pow_edge, verbose=verbose, kappa=kappa, device=device, num_planes=num_planes
            )
        t1 = time.time_ns()
        self._restart_from_sources()
        self.Ex[0, :] = self.Ex0
        self.Ey[0, :] = self.Ey0
        has_sources = np.any(self.Ex[1:] != 0) or np.any(self.Ey[1:] != 0)

        has_filter, filter_function = self._edge_filters(absorbing_edges, pow_edge)
        E, H, _ = self._wpm_pass(
            self.Ex,
            self.Ey,
            self.n,
            has_filter,
            filter_function,
            reflect=False,
            kappa=kappa,
            device=device,
            num_planes=num_planes,
        )
        self.Ex, self.Ey, self.Ez = E
        self.Hx, self.Hy, self.Hz = H

        t2 = time.time_ns()
        if verbose is True:
            print("Time = {:2.2f} s, time/loop = {:2.4} ms".format((t2 - t1) / 1e9, (t2 - t1) / len(self.z) / 1e6))

        if not has_sources:  # sources inside add power
            _warn_WPM_flux((self.Ex, self.Ey), (self.Hx, self.Hy), self.n, 0, "FP_WPM")

        if matrix is True:
            return (self.Ex, self.Ey, self.Ez), (self.Hx, self.Hy, self.Hz)

    def _edge_filters(self, absorbing_edges, pow_edge: int):
        """Internal: for each plane z, 0 (no filter) or 1 (absorbing edges), and the supergaussian filter in x."""
        has_filter = planes_with_edges(absorbing_edges, self.z)

        width_edge = 0.95 * (self.x[-1] - self.x[0]) / 2
        x_center = (self.x[-1] + self.x[0]) / 2
        filter_function = np.exp(-((np.abs(self.x - x_center) / width_edge) ** pow_edge))
        return has_filter, filter_function

    def _wpm_pass(
        self,
        Ex,
        Ey,
        n,
        has_filter,
        filter_function,
        reflect: bool = True,
        propagate_first: bool = False,
        kappa: float = 0.0,
        device: str | None = None,
        num_planes: int | None = None,
    ):
        """Internal: one pass of FPWPM through the index n, from the sources Ex, Ey (arrays (z, x)), which are
        modified, in the device (see wpm_planes). Each plane z[j] has the field at the left of the interface
        between n[j] and n[j + 1] (the interval (z[j], z[j + 1]) has the index n[j + 1]).

        Returns:
            (Ex, Ey, Ez), (Hx, Hy, Hz), (Ex_reflected, Ey_reflected) or None.
        """
        bk = get_backend(device)
        k0 = 2 * np.pi / self.wavelength
        dz = uniform_step(self.z, "WPM")
        kx = bk.asarray(get_k(self.x, flavour="+"))
        wavelength = self.wavelength

        def transmit(Ex, Ey, n1, n2, dz, damping):
            return FP_WPM_schmidt_kernel(Ex, Ey, n1, n2, k0, kx, wavelength, dz, damping, bk)

        def reflect_back(Ex, Ey, n1, n2, propagate):
            return BWPM_schmidt_kernel(Ex, Ey, n1, n2, k0, kx, wavelength, dz, propagate, bk, only_E=True)

        def propagate(Ex, Ey, n, damping):
            return _propagate_in_layer(Ex, Ey, n, k0, kx, dz, damping, bk)

        def damping(n):
            return WPM_damping(kx, n, k0, dz, kappa, bk.xp)

        Ez, Hx, Hy, Hz = (np.zeros_like(Ex) for _ in range(4))
        reflected = (np.zeros_like(Ex), np.zeros_like(Ex)) if reflect else None
        kernels = (transmit, reflect_back, propagate, damping, dz)
        fields = (Ez, Hx, Hy, Hz)
        wpm_planes(Ex, Ey, n, has_filter, filter_function, kernels, bk, fields, reflected, propagate_first, num_planes)

        # at the initial point Ez and H are not computed.
        for field in (Ex, Ey, Ez, Hx, Hy, Hz):
            field[0, :] = field[1, :]

        return (Ex, Ey, Ez), (Hx, Hy, Hz), reflected

    @check_none("x", "z", raise_exception=bool_raise_exception)
    def BWPM(
        self,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        matrix: bool = False,
        num_iterations: int = 1,
        tolerance: float | None = None,
        solver: str = "series",
        verbose: bool = False,
        kappa: float = 0.0,
        device: str | None = None,
        num_planes: int | None = None,
        has_edges=None,
    ):
        """Bidirectional Wave Propagation Method (BWPM), with multiple reflections.

        A forward pass of FPWPM stores the waves reflected backwards at every interface. A backward pass (z
        inverted) propagates them and stores the waves reflected forwards, which are sources of the forward
        pass. The forward sources s satisfy s = s_inc + K s, where K is a forward and a backward pass, and the
        field is a forward pass from s plus the backward pass of its reflections.

        Args:
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. Defaults to True. With
                True the absorbing mask lies inside the window and the field near the edges is lost. 'outside':
                the window is extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index
                continues at the edges, the absorbing mask is in the added part, and the result is cut back to
                the window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.1).
            pow_edge (int, optional): Power of the supergaussian. Defaults to 80.
            matrix (bool, optional): If True returns ((Ex, Ey, Ez), (Hx, Hy, Hz)) of the whole field.
            num_iterations (int, optional): maximum number of forward and backward passes K. 1: one reflection at
                each interface, without the reflections of the reflected waves.
            tolerance (float, optional): the iterations stop when the relative change of s (series) or the
                relative residual (gmres) is smaller. Defaults to None: all the iterations (series) or 1e-6 (gmres).
            solver (str, optional): 'series': s = s_inc + K s_inc + K^2 s_inc + ... (Wende 2023). It
                converges when the reflection of one pass is small (a slab, a lens) but diverges when many
                reflections add in phase (a Bragg mirror). 'gmres': (I - K) s = s_inc solved with GMRES, which
                also converges in these cases with a similar number of passes.
            verbose (bool, optional): If True prints information. Defaults to False.
            kappa (float, optional): damping, in units of k0, of the plane waves close to the cut-off of the
                lowest refractive index, which removes a spurious mode of WPM in structures of high contrast
                narrower than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).
            device (str): "cpu", "gpu" or "gpu:N" (None: the default device, see diffractio.backend).
            num_planes (int): planes moved together to the device (None: as many as fit in its memory).

        A warning is given if the net flux of the Poynting vector is larger than the incident one, which
        happens in these structures.

        Returns:
            Vector_field_XZ: the field propagated backwards, unless matrix. The number of iterations is stored
            in self.BWPM_iterations.

        References:
            - M. Wende, J. Drozella, A. M. Herkommer, "Fast bidirectional vector wave propagation method
              showcased on targeted noise reduction in imaging fiber bundles using 3D-printed micro optics",
              Opt. Express 31, 28874 (2023), eqs. 6-11.
        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        if isinstance(absorbing_edges, str) and absorbing_edges == "outside":
            return self._propagate_outside(
                "BWPM",
                matrix,
                pow_edge=pow_edge,
                num_iterations=num_iterations,
                tolerance=tolerance,
                solver=solver,
                verbose=verbose,
                kappa=kappa,
                device=device,
                num_planes=num_planes,
            )
        if solver not in ("series", "gmres"):
            raise ValueError("solver must be 'series' or 'gmres'")

        t1 = time.time_ns()
        has_filter, filter_function = self._edge_filters(absorbing_edges, pow_edge)

        def forward(sources, reflect=True):
            """Forward pass: field and the waves reflected backwards at each interface."""
            Ex, Ey = sources[0].copy(), sources[1].copy()
            return self._wpm_pass(
                Ex, Ey, self.n, has_filter, filter_function, reflect, kappa=kappa, device=device, num_planes=num_planes
            )

        def backward(sources, reflect=True):
            """Backward pass, as a forward pass in the mirror z -> -z (the sources Ex, Ey do not change, B84).
            Returns the fields in the mirrored coordinates and the waves reflected forwards in the global ones."""
            Ex, Ey = np.flipud(sources[0]).copy(), np.flipud(sources[1]).copy()
            E, H, reflected = self._wpm_pass(
                Ex,
                Ey,
                np.flipud(self.n),
                np.flipud(has_filter),
                filter_function,
                reflect,
                propagate_first=True,
                kappa=kappa,
                device=device,
                num_planes=num_planes,
            )
            if reflected is not None:
                reflected = (np.flipud(reflected[0]), np.flipud(reflected[1]))
            return E, H, reflected

        def round_trip(forward_sources):
            """Waves reflected forwards after a forward and a backward pass."""
            _, _, backward_sources = forward(forward_sources)
            _, _, new_forward_sources = backward(backward_sources)
            return new_forward_sources

        # 1. Sources of the forward pass: the incident field and those of incident_field(E0, z0)
        self._restart_from_sources()
        self.Ex[0, :] = self.Ex0
        self.Ey[0, :] = self.Ey0
        incident_sources = (self.Ex.copy(), self.Ey.copy())
        has_sources = np.any(self.Ex[1:] != 0) or np.any(self.Ey[1:] != 0)

        # 2. Add the waves reflected forwards in the round trips: forward_sources = incident + round_trip(...)
        if solver == "series":
            forward_sources, iterations = _series_of_reflections(
                round_trip, incident_sources, num_iterations, tolerance
            )
        else:
            forward_sources, iterations = _gmres_of_reflections(
                round_trip, incident_sources, num_iterations, tolerance
            )

        # 3. Last round trip, keeping the fields
        E, H, backward_sources = forward(forward_sources)
        E_back, H_back, _ = backward(backward_sources, reflect=False)
        # back to the global coordinates: E is a polar vector (Ez changes its sign) and H is an axial vector
        # (Hx and Hy change their sign). B84
        E_back = [sign * np.flipud(f) for f, sign in zip(E_back, (1, 1, -1))]
        H_back = [sign * np.flipud(f) for f, sign in zip(H_back, (-1, -1, 1))]

        # 4. Total field
        self.Ex, self.Ey, self.Ez = (E[i] + E_back[i] for i in range(3))
        self.Hx, self.Hy, self.Hz = (H[i] + H_back[i] for i in range(3))
        self.BWPM_iterations = iterations

        if not has_sources:  # the net flux cannot be larger than the incident one
            k0 = 2 * np.pi / self.wavelength
            kx = get_k(self.x, flavour="+")
            dz = uniform_step(self.z, "WPM")
            E1, H1 = FP_WPM_schmidt_kernel(self.Ex0, self.Ey0, self.n[0], self.n[1], k0, kx, self.wavelength, dz)
            reference = _poynting_flux(E1, H1)
            fields = (self.Ex, self.Ey), (self.Hx, self.Hy)
            _warn_WPM_flux(*fields, self.n, 0, "BWPM", reference, check_energy=False)

        if verbose is True:
            print(f"Time = {(time.time_ns() - t1) / 1e9:2.2f} s, iterations = {iterations}")

        if matrix is True:
            return (self.Ex, self.Ey, self.Ez), (self.Hx, self.Hy, self.Hz)

        EH_xz_back = self.duplicate(clear=True)
        EH_xz_back.Ex, EH_xz_back.Ey, EH_xz_back.Ez = E_back
        EH_xz_back.Hx, EH_xz_back.Hy, EH_xz_back.Hz = H_back
        return EH_xz_back

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def intensity(self):
        """ "Returns intensity."""
        intensity = np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2 + np.abs(self.Ez) ** 2

        return intensity

    def check_energy(self, kind="all", has_draw: bool = True):
        """
        check_energy. Integrates the Sz field and checks the energy conservation.

        Curves, each one the mean over x at each plane z, normalized:
            Sz: z component of the time averaged Poynting vector <S> (to the first plane).
            Stot: modulus of <S> (to the first plane).
            Strans: modulus of the transversal components of <S> (to its maximum).
            U: <u> c / n, which is ``|<S>|`` for a plane wave (to the first plane).

        Args:
            kind (str): 'all', 'Sz', 'Stot', 'Strans', 'U'
            has_draw (bool, optional): If True, it draws the energy at each plane z. Defaults to True.

        Returns:
            (np.array, np.array, np.array, np.array): curves Sz, Stot, Strans and U at each plane z.
        """

        Sx, Sy, Sz = self.get("poynting_vector_averaged")
        U = self.get("energy_density")
        S_tot = np.sqrt(Sx**2 + Sy**2 + Sz**2)
        S_trans = np.sqrt(Sx**2 + Sy**2)

        energy_z1 = (Sz).mean(axis=1) / (Sz[0, :]).mean()
        energy_z2 = S_tot.mean(axis=1) / (S_tot[0, :]).mean()
        energy_z3 = S_trans.mean(axis=1) / (S_trans.mean(axis=1)).max()
        # <u> v with v = c / n: |<S>| for a plane wave
        U_v = U / np.real(self.n)
        energy_z4 = U_v.mean(axis=1) / U_v[0, :].mean()

        if has_draw:
            plt.figure()
            if kind == "all" or kind == "Sz":
                plt.plot(self.z, energy_z1, "r", label="S$_{z}$")
            if kind == "all" or kind == "Strans":
                plt.plot(self.z, energy_z3, "k", label="S$_{trans}$")
            if kind == "all" or kind == "Stot":
                plt.plot(self.z, energy_z2, "g", label="S$_{tot}$")
            if kind == "all" or kind == "U":
                plt.plot(self.z, energy_z4, "b", label=r"$\langle u \rangle c/n$")

            plt.xlim(self.z[0], self.z[-1])
            plt.grid("on")
            plt.xlabel(r"z ($\mu$m)")
            plt.ylabel(r"$Check$")
            plt.ylim(bottom=0)
            plt.legend()

        return energy_z1, energy_z2, energy_z3, energy_z4  # B82

    @check_none("x", "z", "n")
    def surface_detection(self, mode: int = 1, min_incr: float = 0.01, has_draw: bool = False):
        """Detects the points where the refractive index changes (surfaces of the optical elements).

        It uses utils_optics.detect_surfaces. The points are stored in self.borders.

        Args:
            mode (int): 1 - numpy.diff: a point at each step of |n|, along each axis, at the midpoint
                between the two pixels. 0 - numpy.gradient: pixels where |gradient of |n|| > min_incr.
            min_incr (float): minimum change of |n| between neighbour pixels.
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

    def draw(
        self,
        kind: Draw_Vector_XZ_Options = "intensity",
        logarithm: float = 0,
        normalize: bool = False,
        cut_value: float | None = None,
        draw_borders: bool = True,
        filename="",
        scale: str = "scaled",
        percentage_intensity: float | None = None,
        params_black: dict = None,
        params_white: dict = None,
        draw=True,
        **kwargs,
    ):
        """Draws electromagnetic field

        Args:
            kind (str):  'intensity', 'intensities', intensities_rz, 'phases', fields', 'stokes', 'EH', 'E2H2', 'poynting_vector', 'poynting_vector_averaged',  'poynting_total',  'energy_density', 'irradiance', 'ellipses', 'param_ellipses', 'refractive_index', 'all'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
            draw_borders (bool): If True, draws the borders of the structure
            filename (str): if not '' stores drawing in file
            scale (str): 'scaled', 'physical'
            percentage_intensity (None or number): If None it takes from CONF_DRAWING['percentage_intensity'], else uses this value
            draw (bool): If True, it draws the field. Defaults to True.
            **kwargs: options of each kind. For 'arrows': num_arrows (int or (int, int)) or sep_z, sep_x (pixels
                between arrows), size_arrow, proportional, color_arrows, cmap.


        """

        if kind == "arrows" and percentage_intensity is not None:
            kwargs["percentage_intensity"] = percentage_intensity  # the arrows have their own default
        if percentage_intensity is None:
            percentage_intensity = percentage_intensity_config

        if draw is True:
            if kind == "intensity":
                id_fig = self.__draw_intensity__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)
            elif kind == "intensities":
                id_fig = self.__draw_intensities__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "phases":
                id_fig = self.__draw_phases__(
                    logarithm, normalize, cut_value, draw_borders, scale, percentage_intensity, **kwargs
                )

            elif kind == "fields":
                id_fig = self.__draw_fields__(
                    logarithm, normalize, cut_value, draw_borders, scale, percentage_intensity, **kwargs
                )

            elif kind == "E":
                id_fig = self.__draw_E__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "EH":
                id_fig = self.__draw_EH__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "E2H2":
                id_fig = self.__draw_E2H2__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "poynting_vector":
                id_fig = self.__draw_poynting_vector__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "poynting_vector_averaged":
                id_fig = self.__draw_poynting_vector_averaged__(
                    logarithm, normalize, cut_value, draw_borders, scale, **kwargs
                )

            elif kind == "poynting_total":
                id_fig = self.__draw_poynting_total__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "energy_density":
                id_fig = self.__draw_energy_density__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "irradiance":
                id_fig = self.__draw_irradiance__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "stokes":
                id_fig = self.__draw_stokes__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "ellipses":
                id_fig = self.__draw_ellipses__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "param_ellipses":
                id_fig = self.__draw_param_ellipse__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "refractive_index":
                id_fig = self.__draw_refractive_index__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "directions":
                id_fig = self.__draw_directions__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "arrows":
                id_fig = self.__draw_arrows__(logarithm, normalize, cut_value, draw_borders, scale, **kwargs)

            elif kind == "all":
                self.__draw_all__(params_black=params_black, params_white=params_white)
                id_fig = None

            elif kind.isdigit():
                pass

            else:
                raise ValueError(f"draw: kind {kind!r} does not exist. Use one of {get_args(Draw_Vector_XZ_Options)}")

            if plt.gcf().get_layout_engine() is None:  # figures with constrained layout keep it
                plt.tight_layout()

            if filename != "":
                plt.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.1)

            return id_fig

    def __draw_all__(self, params_black: dict = None, params_white: dict = None):

        if params_black is None:
            params_black = dict(
                scale="scaled",
                draw_borders=True,
                percentage_intensity=0.01,
                cut_value=None,
                normalize=False,
                logarithm=False,
                color="k.",
                ms=0.75,
            )

        if params_white is None:
            params_white = dict(
                scale="scaled",
                draw_borders=True,
                percentage_intensity=0.01,
                cut_value=None,
                normalize=False,
                logarithm=False,
                color="w.",
                ms=0.75,
            )

        self.draw("refractive_index")
        plt.show()
        self.draw("intensities", **params_white)
        plt.show()
        self.draw("phases", **params_white)
        plt.show()
        self.draw("EH", **params_black)
        plt.show()
        self.draw("E2H2", **params_white)
        plt.show()
        self.draw("poynting_vector", **params_black)
        plt.show()
        self.draw("poynting_vector_averaged", **params_black)
        plt.show()
        self.draw("stokes", **params_black)
        plt.show()
        self.draw("intensity", **params_white)
        plt.show()
        self.draw("poynting_total", **params_white)
        plt.show()
        self.draw("energy_density", **params_white)
        plt.show()
        self.draw("irradiance", **params_white)
        plt.show()
        self.draw("ellipses", draw_arrow=False, **params_white)
        plt.show()
        self.draw("directions")
        plt.show()
        self.draw("arrows", size_arrow=1)
        plt.show()
        # self.draw('param_ellipses', **params_black); plt.show()

        self.check_energy("U")

    def __draw_intensity__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_intensity"],
        **kwargs,
    ):
        """Draws the intensity

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """

        intensity = self.get("intensity")
        intensity = reduce_matrix_size(self.reduce_matrix, self.x, self.z, intensity)
        intensity = normalize_draw(intensity, logarithm, normalize, cut_value)

        fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=1)

        id_fig, ax, IDimage = draw2D_xz(
            intensity,
            self.z,
            self.x,
            ax=axs,
            xlabel=r"z ($\mu$m)",
            ylabel=r"x ($\mu$m)",
            cmap=CONF_DRAWING["color_intensity"],
            title=r"$I$",
        )
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)

        IDimage.set_clim(vmin=0)
        add_colorbar(IDimage, axs, label=colorbar_label(r"$|E|^2$", UNITS["E2"], logarithm, normalize))

        return id_fig, ax, IDimage

    @check_none("x", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_intensities__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_intensity"],
        draw_z=True,
        **kwargs,
    ):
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

        z0 = self.z
        x0 = self.x

        if draw_z is False:
            fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=2, sharex=True, figsize=(1.5 * tx, 1 * ty))
            plt.subplot(1, 2, 1)
            id_fig, ax, IDimage = draw2D_xz(
                intensity1, z0, x0, axs[0], xlabel=r"z ($\mu$m)", ylabel=r"x ($\mu$m)", title=r"$I_x$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(0, intensity_max)

            plt.subplot(1, 2, 2)
            id_fig, ax, IDimage = draw2D_xz(
                intensity2, z0, x0, axs[1], xlabel=r"z ($\mu$m)", ylabel="", title=r"$I_y$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(0, intensity_max)

            add_colorbar(IDimage, axs, label=colorbar_label(r"$|E_i|^2$", UNITS["E2"], logarithm, normalize))

        else:
            fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=3, sharex=True, figsize=(2 * tx, 1 * ty))
            plt.subplot(1, 3, 1)
            id_fig, ax, IDimage = draw2D_xz(
                intensity1, z0, x0, axs[0], xlabel=r"z ($\mu$m)", ylabel=r"x ($\mu$m)", title=r"$I_x$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(0, intensity_max)

            plt.subplot(1, 3, 2)
            id_fig, ax, IDimage = draw2D_xz(
                intensity2, z0, x0, axs[1], xlabel=r"z ($\mu$m)", ylabel="", title=r"$I_y$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(0, intensity_max)

            plt.subplot(1, 3, 3)
            id_fig, ax, IDimage = draw2D_xz(
                intensity3, z0, x0, axs[2], xlabel=r"z ($\mu$m)", ylabel="", title=r"$I_z$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(0, intensity_max)

            add_colorbar(IDimage, axs, label=colorbar_label(r"$|E_i|^2$", UNITS["E2"], logarithm, normalize))

        return fig, axs

    @check_none("x", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_phases__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        percentage_intensity=None,
        cmap=CONF_DRAWING["color_phase"],
        draw_z=True,
        **kwargs,
    ):
        """internal function: draws phase

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """

        tx, ty = rcParams["figure.figsize"]

        phase_x = np.angle(self.Ex) / degrees
        phase_y = np.angle(self.Ey) / degrees
        phase_z = np.angle(self.Ez) / degrees

        intensity1 = np.abs(self.Ex) ** 2
        intensity2 = np.abs(self.Ey) ** 2  # it was Ex (B116)
        intensity3 = np.abs(self.Ez) ** 2

        intensity1, intensity2, intensity3 = normalize_draw_group(
            (intensity1, intensity2, intensity3), logarithm, normalize, cut_value
        )

        intensity_max = np.max((intensity1.max(), intensity2.max(), intensity3.max()))

        z0 = self.z
        x0 = self.x

        if percentage_intensity is None:
            percentage_intensity = percentage_intensity_config

        phase_x[intensity1 < percentage_intensity * (intensity1.max())] = 0
        phase_y[intensity2 < percentage_intensity * (intensity2.max())] = 0
        phase_z[intensity3 < percentage_intensity * (intensity3.max())] = 0

        if draw_z is False:
            fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=2, sharex=True, figsize=(1.5 * tx, 1 * ty))
            plt.subplot(1, 2, 1)
            id_fig, ax, IDimage = draw2D_xz(
                phase_x, z0, x0, axs[0], xlabel=r"z ($\mu$m)", ylabel=r"x ($\mu$m)", title=r"$\phi_x$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(-180, 180)

            plt.subplot(1, 2, 2)
            id_fig, ax, IDimage = draw2D_xz(
                phase_y, z0, x0, axs[1], xlabel=r"z ($\mu$m)", ylabel="", title=r"$\phi_y$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(-180, 180)

            add_colorbar(IDimage, axs, label=colorbar_label("phase", UNITS["angle"]))

        else:
            fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=3, sharex=True, figsize=(2 * tx, 1 * ty))
            plt.subplot(1, 3, 1)
            id_fig, ax, IDimage = draw2D_xz(
                phase_x, z0, x0, axs[0], xlabel=r"z ($\mu$m)", ylabel=r"x ($\mu$m)", title=r"$\phi_x$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(-180, 180)

            plt.subplot(1, 3, 2)
            id_fig, ax, IDimage = draw2D_xz(
                phase_y, z0, x0, axs[1], xlabel=r"z ($\mu$m)", ylabel="", title=r"$\phi_y$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(-180, 180)

            plt.subplot(1, 3, 3)
            id_fig, ax, IDimage = draw2D_xz(
                phase_z, z0, x0, axs[2], xlabel=r"z ($\mu$m)", ylabel="", title=r"$\phi_z$", cmap=cmap
            )
            plt.axis(scale)
            draw_edges(self, plt, draw_borders, **kwargs)
            IDimage.set_clim(-180, 180)

            add_colorbar(IDimage, axs, label=colorbar_label("phase", UNITS["angle"]))

        return fig, axs

    @check_none("x", "z", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz", raise_exception=bool_raise_exception)
    def __draw_fields__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        percentage_intensity: float | None = None,
        color_intensity=CONF_DRAWING["color_intensity"],
        color_phase=CONF_DRAWING["color_phase"],
        draw_z=True,
        **kwargs,
    ):
        """
        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            title (str): title of figure
            cut_value (float): If not None, cuts the maximum intensity to this value

        """

        if percentage_intensity is None:
            percentage_intensity = percentage_intensity_config

        intensity_x = np.abs(self.Ex) ** 2

        intensity_y = np.abs(self.Ey) ** 2
        intensity_x, intensity_y = normalize_draw_group((intensity_x, intensity_y), logarithm, normalize, cut_value)

        intensity_max = np.max((intensity_x.max(), intensity_y.max()))
        tx, ty = rcParams["figure.figsize"]

        plt.figure(figsize=(2 * tx, 2 * ty))

        h1 = plt.subplot(2, 2, 1)

        self.__draw1__(intensity_x, color_intensity, r"$I_x$", label=colorbar_label(r"$|E_x|^2$", UNITS["E2"], logarithm, normalize))
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        plt.clim(0, intensity_max)

        h2 = plt.subplot(2, 2, 2)
        self.__draw1__(intensity_y, color_intensity, "$I_y$", label=colorbar_label(r"$|E_y|^2$", UNITS["E2"], logarithm, normalize))
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        plt.clim(0, intensity_max)

        h3 = plt.subplot(2, 2, 3)
        phase = np.angle(self.Ex)
        phase[intensity_x < percentage_intensity * (intensity_x.max())] = 0

        self.__draw1__(phase / degrees, color_phase, r"$\phi_x$", label=colorbar_label("phase", UNITS["angle"]))
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        plt.clim(-180, 180)

        h4 = plt.subplot(2, 2, 4)
        phase = np.angle(self.Ey)
        phase[intensity_y < percentage_intensity * (intensity_y.max())] = 0

        self.__draw1__(phase / degrees, color_phase, r"$\phi_y$", label=colorbar_label("phase", UNITS["angle"]))
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        plt.clim(-180, 180)

        h4 = plt.gca()
        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
        plt.tight_layout()
        return h1, h2, h3, h4

    @check_none("x", "z", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz", raise_exception=bool_raise_exception)
    def __draw_E__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_amplitude_sign"],
        edge=None,
        draw_z=True,
        **kwargs,
    ):
        """__internal__: draws amplitude and phase in 2x2 drawing

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            title (str): title of figure
            cut_value (float): If not None, cuts the maximum intensity to this value

        """

        E_x = np.real(self.Ex)

        E_y = np.real(self.Ey)

        E_z = np.real(self.Ez)
        E_x, E_y, E_z = normalize_draw_group((E_x, E_y, E_z), logarithm, normalize, cut_value)

        tx, ty = rcParams["figure.figsize"]

        E_max = np.max(np.abs((E_x, E_y, E_z)))  # symmetric limits (B117)

        if draw_z is True:
            fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=3, sharex=True, sharey=True, figsize=(2 * tx, 1 * ty))

            id_fig, ax, IDimage = draw2D_xz(
                E_x, self.z, self.x, ax=axs[0], scale=scale, xlabel="", ylabel=r"x ($\mu$m)", cmap=cmap, title=r"E$_x$"
            )
            draw_edges(self, axs[0], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)
            id_fig, ax, IDimage = draw2D_xz(
                E_y, self.z, self.x, ax=axs[1], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_y$"
            )
            draw_edges(self, axs[1], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)
            id_fig, ax, IDimage = draw2D_xz(
                E_z, self.z, self.x, ax=axs[2], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_z$"
            )
            draw_edges(self, axs[2], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

        else:
            fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=2, sharex=True, sharey=True, figsize=(1.5 * tx, 1 * ty))

            id_fig, ax, IDimage = draw2D_xz(
                E_x, self.z, self.x, ax=axs[0], scale=scale, xlabel="", ylabel=r"x ($\mu$m)", cmap=cmap, title=r"E$_x$"
            )
            draw_edges(self, axs[0], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

            id_fig, ax, IDimage = draw2D_xz(
                E_y, self.z, self.x, ax=axs[1], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_y$"
            )
            draw_edges(self, axs[1], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

        add_colorbar(IDimage, axs, label=colorbar_label(r"Re($E_i$)", UNITS["E"], logarithm, normalize))
        return fig, axs

    @check_none("x", "z", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz", raise_exception=bool_raise_exception)
    def __draw_EH__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_amplitude_sign"],
        edge=None,
        draw_z=True,
        **kwargs,
    ):
        """__internal__: draws amplitude and phase in 2x2 drawing

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            title (str): title of figure
            cut_value (float): If not None, cuts the maximum intensity to this value

        """

        E_x = np.real(self.Ex)

        E_y = np.real(self.Ey)

        E_z = np.real(self.Ez)

        H_x = np.real(self.Hx)

        H_y = np.real(self.Hy)

        H_z = np.real(self.Hz)
        E_x, E_y, E_z = normalize_draw_group((E_x, E_y, E_z), logarithm, normalize, cut_value)
        H_x, H_y, H_z = normalize_draw_group((H_x, H_y, H_z), logarithm, normalize, cut_value)

        tx, ty = rcParams["figure.figsize"]

        # symmetric limits: the fields have sign (B85)
        E_max = np.max(np.abs((E_x, E_y, E_z)))
        H_max = np.max(np.abs((H_x, H_y, H_z)))

        if draw_z is True:
            fig, axs = plt.subplots(nrows=2, ncols=3, sharex=True, sharey=True, layout="constrained", figsize=(2 * tx, 2 * ty))

            id_fig, ax, IDimage = draw2D_xz(
                E_x,
                self.z,
                self.x,
                ax=axs[0, 0],
                scale=scale,
                xlabel="",
                ylabel=r"x ($\mu$m)",
                cmap=cmap,
                title=r"E$_x$",
            )
            draw_edges(self, axs[0, 0], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)
            id_fig, ax, IDimage = draw2D_xz(
                E_y, self.z, self.x, ax=axs[0, 1], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_y$"
            )
            draw_edges(self, axs[0, 1], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)
            id_fig, ax, IDimage = draw2D_xz(
                E_z, self.z, self.x, ax=axs[0, 2], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_z$"
            )
            draw_edges(self, axs[0, 2], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

            id_fig, ax, IDimage = draw2D_xz(
                H_x,
                self.z,
                self.x,
                ax=axs[1, 0],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel=r"x ($\mu$m)",
                cmap=cmap,
                title=r"H$_x$",
            )
            draw_edges(self, axs[1, 0], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)
            id_fig, ax, IDimage = draw2D_xz(
                H_y,
                self.z,
                self.x,
                ax=axs[1, 1],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel="",
                cmap=cmap,
                title=r"H$_y$",
            )
            draw_edges(self, axs[1, 1], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)
            id_fig, ax, IDimage = draw2D_xz(
                H_z,
                self.z,
                self.x,
                ax=axs[1, 2],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel="",
                cmap=cmap,
                title=r"H$_z$",
            )
            draw_edges(self, axs[1, 2], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)

        else:
            fig, axs = plt.subplots(nrows=2, ncols=2, sharex=True, sharey=True, layout="constrained", figsize=(1.5 * tx, 2 * ty))

            id_fig, ax, IDimage = draw2D_xz(
                E_x,
                self.z,
                self.x,
                ax=axs[0, 0],
                scale=scale,
                xlabel="",
                ylabel=r"x ($\mu$m)",
                cmap=cmap,
                title=r"E$_x$",
            )
            draw_edges(self, axs[0, 0], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

            id_fig, ax, IDimage = draw2D_xz(
                E_y, self.z, self.x, ax=axs[0, 1], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_y$"
            )
            draw_edges(self, axs[0, 1], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

            id_fig, ax, IDimage = draw2D_xz(
                H_x,
                self.z,
                self.x,
                ax=axs[1, 0],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel=r"x ($\mu$m)",
                cmap=cmap,
                title=r"H$_x$",
            )
            draw_edges(self, axs[1, 0], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)

            id_fig, ax, IDimage = draw2D_xz(
                H_y,
                self.z,
                self.x,
                ax=axs[1, 1],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel="",
                cmap=cmap,
                title=r"H$_y$",
            )
            draw_edges(self, axs[1, 1], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)

        # one colorbar for E and another for H, which have different scales (B85)
        add_colorbar(axs[0, 0].images[0], axs[0, :], label=colorbar_label(r"Re($E_i$)", UNITS["E"], logarithm, normalize))
        add_colorbar(axs[1, 0].images[0], axs[1, :], label=colorbar_label(r"Re($H_i$)", UNITS["H"], logarithm, normalize))

        return fig, axs

    @check_none("x", "z", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz", raise_exception=bool_raise_exception)
    def __draw_E2H2__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_intensity"],
        edge=None,
        draw_z=True,
        **kwargs,
    ):
        """__internal__: draws amplitude and phase in 2x2 drawing

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            title (str): title of figure
            cut_value (float): If not None, cuts the maximum intensity to this value

        """

        E_x = np.abs(self.Ex) ** 2

        E_y = np.abs(self.Ey) ** 2

        E_z = np.abs(self.Ez) ** 2

        H_x = np.abs(self.Hx) ** 2

        H_y = np.abs(self.Hy) ** 2

        H_z = np.abs(self.Hz) ** 2
        E_x, E_y, E_z = normalize_draw_group((E_x, E_y, E_z), logarithm, normalize, cut_value)
        H_x, H_y, H_z = normalize_draw_group((H_x, H_y, H_z), logarithm, normalize, cut_value)

        tx, ty = rcParams["figure.figsize"]

        E_max = np.max((E_x.max(), E_y.max(), E_z.max()))
        H_max = np.max((H_x.max(), H_y.max(), H_z.max()))

        if draw_z is True:
            fig, axs = plt.subplots(layout="constrained", nrows=2, ncols=3, sharex=True, sharey=True, figsize=(2 * tx, 2 * ty))

            id_fig, ax, IDimage = draw2D_xz(
                E_x,
                self.z,
                self.x,
                ax=axs[0, 0],
                scale=scale,
                xlabel="",
                ylabel=r"x ($\mu$m)",
                cmap=cmap,
                title=r"E$_x^2$",
            )
            draw_edges(self, axs[0, 0], draw_borders, **kwargs)
            IDimage.set_clim(0, E_max)
            id_fig, ax, IDimage = draw2D_xz(
                E_y, self.z, self.x, ax=axs[0, 1], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_y^2$"
            )
            draw_edges(self, axs[0, 1], draw_borders, **kwargs)
            IDimage.set_clim(0, E_max)
            id_fig, ax, IDimage = draw2D_xz(
                E_z, self.z, self.x, ax=axs[0, 2], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_z^2$"
            )
            draw_edges(self, axs[0, 2], draw_borders, **kwargs)
            IDimage.set_clim(0, E_max)

            id_fig, ax, IDimage = draw2D_xz(
                H_x,
                self.z,
                self.x,
                ax=axs[1, 0],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel=r"x ($\mu$m)",
                cmap=cmap,
                title=r"H$_x^2$",
            )
            draw_edges(self, axs[1, 0], draw_borders, **kwargs)
            IDimage.set_clim(0, H_max)
            id_fig, ax, IDimage = draw2D_xz(
                H_y,
                self.z,
                self.x,
                ax=axs[1, 1],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel="",
                cmap=cmap,
                title=r"H$_y^2$",
            )
            draw_edges(self, axs[1, 1], draw_borders, **kwargs)
            IDimage.set_clim(0, H_max)
            id_fig, ax, IDimage = draw2D_xz(
                H_z,
                self.z,
                self.x,
                ax=axs[1, 2],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel="",
                cmap=cmap,
                title=r"H$_z^2$",
            )
            draw_edges(self, axs[1, 2], draw_borders, **kwargs)
            IDimage.set_clim(0, H_max)

        else:
            fig, axs = plt.subplots(layout="constrained", nrows=2, ncols=2, sharex=True, sharey=True, figsize=(1.5 * tx, 2 * ty))

            id_fig, ax, IDimage = draw2D_xz(
                E_x,
                self.z,
                self.x,
                ax=axs[0, 0],
                scale=scale,
                xlabel="",
                ylabel=r"x ($\mu$m)",
                cmap=cmap,
                title=r"E$_x^2$",
            )
            draw_edges(self, axs[0, 0], draw_borders, **kwargs)
            IDimage.set_clim(0, E_max)

            id_fig, ax, IDimage = draw2D_xz(
                E_y, self.z, self.x, ax=axs[0, 1], scale=scale, xlabel="", ylabel="", cmap=cmap, title=r"E$_y^2$"
            )
            draw_edges(self, axs[0, 1], draw_borders, **kwargs)
            IDimage.set_clim(0, E_max)

            id_fig, ax, IDimage = draw2D_xz(
                H_x,
                self.z,
                self.x,
                ax=axs[1, 0],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel=r"x ($\mu$m)",
                cmap=cmap,
                title=r"H$_x^2$",
            )
            draw_edges(self, axs[1, 0], draw_borders, **kwargs)
            IDimage.set_clim(0, H_max)

            id_fig, ax, IDimage = draw2D_xz(
                H_y,
                self.z,
                self.x,
                ax=axs[1, 1],
                scale=scale,
                xlabel=r"z ($\mu$m)",
                ylabel="",
                cmap=cmap,
                title=r"H$_y^2$",
            )
            draw_edges(self, axs[1, 1], draw_borders, **kwargs)
            IDimage.set_clim(0, H_max)

        # one colorbar for E and another for H, which have different units (as EH, B85)
        add_colorbar(axs[0, 0].images[0], axs[0, :], label=colorbar_label(r"$|E_i|^2$", UNITS["E2"], logarithm, normalize))
        add_colorbar(axs[1, 0].images[0], axs[1, :], label=colorbar_label(r"$|H_i|^2$", UNITS["H2"], logarithm, normalize))

        return fig, axs

    def __draw_poynting_vector_averaged__(
        self,
        logarithm,
        normalize,
        cut_value,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_amplitude_sign"],
        edge=None,
        **kwargs,
    ):

        z0 = self.z
        x0 = self.x

        tx, ty = rcParams["figure.figsize"]

        Sx, Sy, Sz = self.get("poynting_vector_averaged", matrix=True)
        Sx, Sy, Sz = normalize_draw_group((Sx, Sy, Sz), logarithm, normalize, cut_value)

        S_max = np.max((Sx, Sy, Sz))
        S_min = np.min((Sx, Sy, Sz))
        S_lim = np.max((abs(S_max), np.abs(S_min)))

        fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=3, sharex=True, figsize=(2 * tx, 1 * ty))
        plt.subplot(1, 3, 1)
        plt.title(r"$S_x$")
        id_fig, ax, IDimage = draw2D_xz(
            Sx, z0, x0, axs[0], xlabel=r"z ($\mu$m)", ylabel=r"x ($\mu$m)", title=r"$S_x$", cmap=cmap
        )
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        IDimage.set_clim(-S_lim, S_lim)
        # axes[0].set_axis_off()

        plt.subplot(1, 3, 2)
        plt.title(r"$S_y$")
        id_fig, ax, IDimage = draw2D_xz(Sy, z0, x0, axs[1], xlabel=r"z ($\mu$m)", ylabel="", title=r"$S_y$", cmap=cmap)
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        IDimage.set_clim(-S_lim, S_lim)
        # axes[1].set_axis_off()

        plt.subplot(1, 3, 3)
        id_fig, ax, IDimage = draw2D_xz(Sz, z0, x0, axs[2], xlabel=r"z ($\mu$m)", ylabel="", title=r"$S_z$", cmap=cmap)
        plt.title(r"$S_z$")
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        IDimage.set_clim(-S_lim, S_lim)
        # axes[2].set_axis_off()

        add_colorbar(IDimage, axs, label=colorbar_label(r"$\langle S_i \rangle$", UNITS["S"], logarithm, normalize))
        return fig, axs

    def __draw_poynting_vector__(
        self,
        logarithm,
        normalize,
        cut_value,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_amplitude_sign"],
        edge=None,
        **kwargs,
    ):
        """Draws the poynting vector.

        Args:
            logarithm (_type_): _description_
            normalize (_type_): _description_
            cut_value (_type_): _description_
            draw_borders (bool, optional): _description_. Defaults to False.
            scale (str, optional): _description_. Defaults to 'scaled'.
            cmap (_type_, optional): _description_. Defaults to CONF_DRAWING["color_amplitude_sign"].
            edge (_type_, optional): _description_. Defaults to None.
        """

        z0 = self.z
        x0 = self.x

        tx, ty = rcParams["figure.figsize"]

        Sx, Sy, Sz = self.get("poynting_vector", matrix=True)
        Sx, Sy, Sz = normalize_draw_group((Sx, Sy, Sz), logarithm, normalize, cut_value)

        S_max = np.max((Sx, Sy, Sz))
        S_min = np.min((Sx, Sy, Sz))
        S_lim = np.max((abs(S_max), np.abs(S_min)))

        fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=3, sharex=True, figsize=(2 * tx, 1 * ty))
        plt.subplot(1, 3, 1)
        plt.title(r"$S_z$")
        id_fig, ax, IDimage = draw2D_xz(
            Sx, z0, x0, axs[0], xlabel=r"z ($\mu$m)", ylabel=r"x ($\mu$m)", title=r"$S_x$", cmap=cmap
        )
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        IDimage.set_clim(-S_lim, S_lim)
        # axes[0].set_axis_off()

        plt.subplot(1, 3, 2)
        plt.title(r"$S_y$")
        id_fig, ax, IDimage = draw2D_xz(Sy, z0, x0, axs[1], xlabel=r"z ($\mu$m)", ylabel="", title=r"$S_y$", cmap=cmap)
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        IDimage.set_clim(-S_lim, S_lim)
        # axes[1].set_axis_off()

        plt.subplot(1, 3, 3)
        id_fig, ax, IDimage = draw2D_xz(Sz, z0, x0, axs[2], xlabel=r"z ($\mu$m)", ylabel="", title=r"$S_z$", cmap=cmap)
        plt.title(r"$S_z$")
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        IDimage.set_clim(-S_lim, S_lim)
        # axes[2].set_axis_off()

        add_colorbar(IDimage, axs, label=colorbar_label(r"$S_i$ (t = 0)", UNITS["S"], logarithm, normalize))
        return fig, axs

    def __draw_poynting_total__(
        self,
        logarithm,
        normalize,
        cut_value,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_intensity"],
        edge=None,
        **kwargs,
    ):

        z0 = self.z
        x0 = self.x

        tx, ty = rcParams["figure.figsize"]

        S = self.get("poynting_total", matrix=True)
        S = normalize_draw(S, logarithm, normalize, cut_value)

        fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=1)

        id_fig, ax, IDimage = draw2D_xz(
            S,
            self.z,
            self.x,
            ax=axs,
            xlabel=r"z ($\mu$m)",
            ylabel=r"x ($\mu$m)",
            cmap=CONF_DRAWING["color_intensity"],
            title=r"$S_{total}$",
        )
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)

        IDimage.set_clim(vmin=0)
        add_colorbar(IDimage, axs, label=colorbar_label(r"$|\langle S \rangle|$", UNITS["S"], logarithm, normalize))
        return fig, axs

    def __draw_energy_density__(
        self,
        logarithm,
        normalize,
        cut_value,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_intensity"],
        edge=None,
        **kwargs,
    ):

        z0 = self.z
        x0 = self.x

        tx, ty = rcParams["figure.figsize"]

        S = self.get("energy_density", matrix=True)
        S = np.real(S)
        S = normalize_draw(S, logarithm, normalize, cut_value)

        fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=1)

        id_fig, ax, IDimage = draw2D_xz(
            S,
            self.z,
            self.x,
            ax=axs,
            xlabel=r"z ($\mu$m)",
            ylabel=r"x ($\mu$m)",
            cmap=CONF_DRAWING["color_intensity"],
            title=r"energy density",
        )
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)

        IDimage.set_clim(vmin=0)
        add_colorbar(IDimage, axs, label=colorbar_label(r"$\langle u \rangle$", UNITS["u"], logarithm, normalize))
        return fig, axs

    def __draw_irradiance__(
        self,
        logarithm,
        normalize,
        cut_value,
        draw_borders=False,
        scale="scaled",
        cmap=CONF_DRAWING["color_intensity"],
        edge=None,
        mode="modulus",
        **kwargs,
    ):

        z0 = self.z
        x0 = self.x

        tx, ty = rcParams["figure.figsize"]

        S = self.get("irradiance", mode=mode, matrix=True)
        S = np.real(S)
        S = normalize_draw(S, logarithm, normalize, cut_value)

        fig, axs = plt.subplots(layout="constrained", nrows=1, ncols=1)

        id_fig, ax, IDimage = draw2D_xz(
            S,
            self.z,
            self.x,
            ax=axs,
            xlabel=r"z ($\mu$m)",
            ylabel=r"x ($\mu$m)",
            cmap=CONF_DRAWING["color_intensity"],
            title=r"irradiance",
        )
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, **kwargs)

        IDimage.set_clim(vmin=0)
        add_colorbar(IDimage, axs, label=colorbar_label("irradiance", UNITS["S"], logarithm, normalize))
        return fig, axs

    def __draw_stokes__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        color_intensity=CONF_DRAWING["color_intensity"],
        color_stokes=CONF_DRAWING["color_stokes"],
        orientation="horizontal",
        **kwargs,
    ):
        """__internal__: computes and draws CI, CQ, CU, CV parameters

        The polarization state is obtained with Ex and Ey. If there is Ez field it is not considered.

        TODO: Include Ez field in the Stokes parameters.
        """

        tx, ty = rcParams["figure.figsize"]

        S0, S1, S2, S3 = self.get("stokes")

        S0, S1, S2, S3 = normalize_draw_group((S0, S1, S2, S3), logarithm, normalize, cut_value)

        intensity_max = S0.max()

        if orientation == "horizontal":
            plt.figure(figsize=(3 * tx, 1 * ty))
            h1 = plt.subplot(1, 4, 1)
        elif orientation == "vertical":
            plt.figure(figsize=(1 * tx, 3 * ty))
            h1 = plt.subplot(4, 1, 1)
        else:
            plt.figure(figsize=(1.5 * tx, 1.5 * ty))
            h1 = plt.subplot(2, 2, 1)

        self.__draw1__(S0, color_intensity, r"$S_0$", label=colorbar_label(r"$S_0$", UNITS["E2"], logarithm, normalize))
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, color="w.")
        plt.clim(0, intensity_max)

        if orientation == "horizontal":
            h2 = plt.subplot(1, 4, 2)
        elif orientation == "vertical":
            h2 = plt.subplot(4, 1, 2)
        else:
            h2 = plt.subplot(2, 2, 2)
        self.__draw1__(S1, color_stokes, r"$S_1$", label=colorbar_label(r"$S_1$", UNITS["E2"], logarithm, normalize))
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, color="k.")
        plt.clim(-intensity_max, intensity_max)

        if orientation == "horizontal":
            h3 = plt.subplot(1, 4, 3)
        elif orientation == "vertical":
            h3 = plt.subplot(4, 1, 3)
        else:
            h3 = plt.subplot(2, 2, 3)
        self.__draw1__(S2, color_stokes, r"$S_2$", label=colorbar_label(r"$S_2$", UNITS["E2"], logarithm, normalize))
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, color="k.")
        plt.clim(-intensity_max, intensity_max)

        if orientation == "horizontal":
            h4 = plt.subplot(1, 4, 4)
        elif orientation == "vertical":
            h4 = plt.subplot(4, 1, 4)
        else:
            h4 = plt.subplot(2, 2, 4)
        self.__draw1__(S3, color_stokes, r"$S_3$", label=colorbar_label(r"$S_3$", UNITS["E2"], logarithm, normalize))
        plt.axis(scale)
        draw_edges(self, plt, draw_borders, color="k.")
        plt.clim(-intensity_max, intensity_max)

        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
        plt.tight_layout()
        return (h1, h2, h3, h4)

    def __draw_param_ellipse__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders=False,
        scale="scaled",
        color_intensity=CONF_DRAWING["color_intensity"],
        color_phase=CONF_DRAWING["color_phase"],
        **kwargs,
    ):
        """__internal__: computes and draws polariations ellipses.
        Args:
            color_intensity (_type_, optional): _description_. Defaults to CONF_DRAWING["color_intensity"].
            color_phase (_type_, optional): _description_. Defaults to CONF_DRAWING["color_phase"].

        Returns:
            _type_: _description_
        """

        A, B, theta, h = self.get("params_ellipse")

        A = reduce_matrix_size(self.reduce_matrix, self.x, self.z, A)
        B = reduce_matrix_size(self.reduce_matrix, self.x, self.z, B)
        theta = reduce_matrix_size(self.reduce_matrix, self.x, self.z, theta)
        h = reduce_matrix_size(self.reduce_matrix, self.x, self.z, h)

        A, B = normalize_draw_group((A, B), logarithm, normalize, cut_value)

        tx, ty = rcParams["figure.figsize"]

        fig, axs = plt.subplots(layout="constrained", nrows=2, ncols=2, sharex=True, sharey=True, figsize=(1.5 * tx, 2 * ty))

        max_intensity = max(A.max(), B.max())

        cmap_intensity = CONF_DRAWING["color_intensity"]
        cmap_phase = CONF_DRAWING["color_phase"]

        kwargs2 = dict(kwargs)
        kwargs2["color"] = "w."

        id_fig, ax, IDimage = draw2D_xz(
            A,
            self.z,
            self.x,
            ax=axs[0, 0],
            scale=scale,
            xlabel="",
            ylabel=r"x ($\mu$m)",
            cmap=cmap_intensity,
            title=r"A",
        )
        draw_edges(self, axs[0, 0], draw_borders, **kwargs2)
        IDimage.set_clim(0, max_intensity)

        id_fig, ax, IDimage = draw2D_xz(
            B, self.z, self.x, ax=axs[0, 1], scale=scale, xlabel="", ylabel="", cmap=cmap_intensity, title=r"B"
        )
        draw_edges(self, axs[0, 1], draw_borders, **kwargs2)
        IDimage.set_clim(0, max_intensity)

        id_fig, ax, IDimage = draw2D_xz(
            theta / degrees,
            self.z,
            self.x,
            ax=axs[1, 0],
            scale=scale,
            xlabel=r"z ($\mu$m)",
            ylabel=r"x ($\mu$m)",
            cmap=cmap_phase,
            title=r"$\theta$",
        )
        draw_edges(self, axs[1, 0], draw_borders, **kwargs)
        IDimage.set_clim(-90, 90)  # azimuth of the ellipse

        id_fig, ax, IDimage = draw2D_xz(
            h, self.z, self.x, ax=axs[1, 1], scale=scale, xlabel=r"z ($\mu$m)", ylabel="", cmap=cmap_phase, title=r"h"
        )
        draw_edges(self, axs[1, 1], draw_borders, **kwargs)
        IDimage.set_clim(-1, 1)

        # one horizontal colorbar under each image (A and B with the same limits)
        labels = (
            colorbar_label("A", UNITS["E"], logarithm, normalize),
            colorbar_label("B", UNITS["E"], logarithm, normalize),
            colorbar_label(r"$\theta$", UNITS["angle"]),
            "h (handedness)",
        )
        for ax_i, label in zip(axs.flat, labels):
            ticks = (-1, 0, 1) if label.startswith("h") else None
            add_colorbar(ax_i.images[0], ax_i, label=label, ticks=ticks)
        return fig, axs

    def __draw_ellipses__(
        self,
        logarithm: float = 0.0,
        normalize: bool = False,
        cut_value="",
        draw_borders=False,
        scale="scaled",
        num_ellipses=(31, 31),
        amplification=0.75,
        color_line="w",
        line_width=0.75,
        draw_arrow=True,
        head_width=0.5,
        ax=False,
        color_intensity=CONF_DRAWING["color_intensity"],
        **kwargs,
    ):
        """

        Args:
            logarithm (float, optional): _description_. Defaults to 0..
            normalize (bool, optional): _description_. Defaults to False.
            cut_value (str, optional): _description_. Defaults to "".
            num_ellipses (tuple, optional): _description_. Defaults to (21, 21).
            amplification (float, optional): _description_. Defaults to 0.75.
            color_line (str, optional): _description_. Defaults to "w".
            line_width (int, optional): _description_. Defaults to 1.
            draw_arrow (bool, optional): _description_. Defaults to True.
            head_width (int, optional): _description_. Defaults to 2.
            ax (bool, optional): _description_. Defaults to False.
            color_intensity (_type_, optional): _description_. Defaults to CONF_DRAWING["color_intensity"].
        """

        percentage_intensity = CONF_DRAWING["percentage_intensity"]
        intensity_max = (np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2).max()

        # at most one ellipse per point, and the centres inside the arrays (B118)
        num_ellipses = (min(num_ellipses[0], len(self.x)), min(num_ellipses[1], len(self.z)))

        Dx = self.x[-1] - self.x[0]
        Dz = self.z[-1] - self.z[0]
        size_x = Dx / (num_ellipses[0])
        size_z = Dz / (num_ellipses[1])
        x_centers = size_x / 2 + size_x * np.array(range(0, num_ellipses[0]))
        z_centers = size_z / 2 + size_z * np.array(range(0, num_ellipses[1]))

        num_x, num_z = len(self.x), len(self.z)
        ix_centers = num_x / (num_ellipses[0])
        iz_centers = num_z / (num_ellipses[1])

        ix_centers = (np.round(ix_centers / 2 + ix_centers * np.array(range(0, num_ellipses[0])))).astype("int")
        iz_centers = (np.round(iz_centers / 2 + iz_centers * np.array(range(0, num_ellipses[1])))).astype("int")

        ix_centers = np.minimum(ix_centers, num_x - 1)
        iz_centers = np.minimum(iz_centers, num_z - 1)

        Ix_centers, Iz_centers = np.meshgrid(ix_centers.astype("int"), iz_centers.astype("int"))

        verbose = False
        if verbose is True:
            print(num_x, num_z, ix_centers, iz_centers)
            print(Dx, Dz, size_x, size_z)
            print(x_centers, z_centers)
            print(Ix_centers, Iz_centers)

        E0x = self.Ex[Iz_centers, Ix_centers]
        E0y = self.Ey[Iz_centers, Ix_centers]

        angles = np.linspace(0, 360 * degrees, 64)

        if ax is False:
            id_fig, ax, IDimage = self.__draw_intensity__(
                logarithm=logarithm, normalize=normalize, cut_value=cut_value, draw_borders=draw_borders, scale=scale
            )

        for i, xi in enumerate(ix_centers):
            for j, yj in enumerate(iz_centers):
                Ex = np.real(E0x[j, i] * np.exp(1j * angles))
                Ey = np.real(E0y[j, i] * np.exp(1j * angles))

                max_r = np.sqrt(np.abs(Ex) ** 2 + np.abs(Ey) ** 2).max()
                size_dim = min(size_x, size_z)

                if max_r > 0 and max_r**2 > percentage_intensity * intensity_max:
                    Ex = Ex / max_r * size_dim * amplification / 2 + self.x[int(xi)]
                    Ey = Ey / max_r * size_dim * amplification / 2 + self.z[int(yj)]

                    ax.plot(Ey, Ex, color_line, lw=line_width)
                    if draw_arrow:
                        ax.arrow(
                            Ey[0],
                            Ex[0],
                            Ey[0] - Ey[1],
                            Ex[0] - Ex[1],
                            width=0,
                            head_width=head_width,
                            fc=color_line,
                            ec=color_line,
                            length_includes_head=False,
                        )
        return id_fig, ax, IDimage

    def __draw_directions__(
        self,
        logarithm: bool = False,
        normalize: bool = False,
        cut_value: float = 0,
        draw_borders: bool = True,
        scale: str = "scaled",
        cmap=CONF_DRAWING["color_directions"],
        colorbar_kind="horizontal",
        percentage_intensity: float = 0.01,
        **kwargs,
    ):
        """Draws directions of the fields.
        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
            draw_borders (bool): If True draw edges of objects
            scale (str): '', 'scaled', 'equal', scales the XY drawing
            percentage_intensity (float): minimum intensity to draw directions, relative to maximum intensity
        """

        Sx, Sy, Sz = self.get("poynting_vector_averaged")

        direction = np.arctan2(Sx, Sz)

        irradiance = self.get("irradiance")

        drawing = direction / degrees
        drawing[irradiance < percentage_intensity * (irradiance.max())] = 0

        z0 = self.z
        x0 = self.x

        tx, ty = rcParams["figure.figsize"]

        S = self.get("irradiance", matrix=True)
        S = np.real(S)
        S = normalize_draw(S, logarithm, normalize, cut_value)

        id_fig, IDax, IDimage = draw2D(
            drawing.transpose(), x=self.z, y=self.x, color=CONF_DRAWING["color_directions"], scale=scale
        )
        plt.title("Direction of Poynting vector")
        plt.xlabel(r"z ($\mu$m)")  # B86
        plt.ylabel(r"x ($\mu$m)")
        plt.clim(-180, 180)
        add_colorbar(IDimage, IDax, label=colorbar_label("direction", UNITS["angle"]), ticks=np.arange(-180, 181, 90))
        draw_edges(self, plt, draw_borders, **kwargs)

        plt.tight_layout()
        return id_fig, IDax, IDimage

    def __draw_arrows__(
        self,
        logarithm: float = 0,
        normalize: bool = False,
        cut_value: float | None = None,
        draw_borders: bool = True,
        scale: str = "scaled",
        cmap=CONF_DRAWING["color_intensity"],
        color_arrows: str = "w",
        num_arrows: int | tuple[int, int] = (25, 25),
        sep_z: int | None = None,
        sep_x: int | None = None,
        percentage_intensity: float = 0.05,
        size_arrow: float = 0.8,
        proportional: bool = False,
        **kwargs,
    ):
        """Draws the time averaged Poynting vector <S> as arrows over the irradiance |<S>| (B87).

        By default all the arrows have the same length (direction of <S>) and the background gives |<S>|.
        With proportional=True their length is |<S>| relative to its maximum. In both cases they do not
        depend on the units of the fields.

        Args:
            logarithm (float): If > 0, the irradiance of the background in logarithmic scale with this number of decades
            normalize (bool): If True, max(irradiance)=1 in the background
            cut_value (float): If not None, cuts the maximum irradiance of the background to this value
            draw_borders (bool): If True draw edges of objects
            scale (str): '', 'scaled', 'equal', scales the XZ drawing
            cmap (str): colormap of the irradiance
            color_arrows (str): color of the arrows (color and ms are those of the borders)
            num_arrows (int or (int, int)): approximate number of arrows along z and x
            sep_z, sep_x (int): if given, one arrow every sep_z (sep_x) pixels along z (x), instead of num_arrows
            percentage_intensity (float): arrows are not drawn where |<S>| is below this fraction of its maximum
            size_arrow (float): length of the arrows (of the maximum |<S>| if proportional), in units of the
                separation between arrows
            proportional (bool): If True, the length of the arrows is proportional to |<S>|

        Returns:
            fig, ax, the Quiver of the arrows
        """
        Sx, _, Sz = self.get("poynting_vector_averaged")
        S = np.sqrt(Sx**2 + Sz**2)
        S_max = S.max()

        if np.isscalar(num_arrows):
            num_arrows = (num_arrows, num_arrows)
        step_z = sep_z if sep_z else max(1, int(np.ceil(len(self.z) / num_arrows[0])))
        step_x = sep_x if sep_x else max(1, int(np.ceil(len(self.x) / num_arrows[1])))
        sl = (slice(step_z // 2, None, step_z), slice(step_x // 2, None, step_x))

        norm = S[sl] if not proportional else S_max
        with np.errstate(invalid="ignore", divide="ignore"):
            U = np.where(S[sl] > 0, Sz[sl] / norm, 0)
            V = np.where(S[sl] > 0, Sx[sl] / norm, 0)
        hidden = S[sl] < percentage_intensity * S_max
        U = np.ma.masked_where(hidden, U)
        V = np.ma.masked_where(hidden, V)

        background = normalize_draw(S, logarithm, normalize, cut_value)
        fig, ax = plt.subplots()
        _, _, IDimage = draw2D_xz(
            background,
            self.z,
            self.x,
            ax=ax,
            xlabel=r"z ($\mu$m)",
            ylabel=r"x ($\mu$m)",
            cmap=cmap,
            title=r"$\langle \vec{S} \rangle$",
        )
        IDimage.set_clim(vmin=0)
        add_colorbar(IDimage, ax, label=colorbar_label(r"$|\langle S \rangle|$", UNITS["S"], logarithm, normalize))

        # length of the arrows in data units: the maximum one is size_arrow times their separation
        separation = min(step_z * (self.z[1] - self.z[0]), step_x * (self.x[1] - self.x[0]))
        Q = ax.quiver(
            self.Z[sl],
            self.X[sl],
            U,
            V,
            color=color_arrows,
            angles="xy",
            scale_units="xy",
            scale=1 / (size_arrow * separation),
            pivot="mid",
        )

        if scale not in ("", None, []):
            ax.axis(scale)
        draw_edges(self, ax, draw_borders, **kwargs)

        return fig, ax, Q

    def __draw_refractive_index__(
        self,
        logarithm: bool = False,
        normalize: bool = False,
        cut_value: float = 0,
        draw_borders: bool = True,
        scale: str = "scaled",
        colorbar_kind="horizontal",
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
            edge_matrix (numpy.array): positions of borders
        """

        colormap_kind = CONF_DRAWING["color_n"]
        edge_matrix = None
        min_incr = 0.01
        reduce_matrix = "standard"

        title: str = ""
        filename: str = ""

        kind = "all"

        plt.figure()
        extension = [self.z[0], self.z[-1], self.x[0], self.x[-1]]

        if kind == "all":
            n_draw = np.abs(self.n)
        elif kind == "real":
            n_draw = np.real(self.n)
            n_draw[np.abs(np.imag(self.n)) > 0] = self.n_background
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

        plt.xlabel(r"z ($\mu$m)")
        plt.ylabel(r"x ($\mu$m)")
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

        if colorbar_kind not in (False, "", None):
            add_colorbar(h1, plt.gca(), label="|n|")

        if scale != "":
            plt.axis(scale)

        if draw_borders is True:
            if self.borders is None or edge_matrix is None:
                self.surface_detection(1, min_incr, has_draw=False)
                border0 = self.borders[0]
                border1 = self.borders[1]
            if edge_matrix is not None:
                border0, border1 = edge_matrix
            plt.plot(border1, border0, "c.", ms=0.25)

        if filename != "":
            plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)

        return h1

    def __draw1__(self, image, colormap, title: str = "", has_max=False, label: str = ""):
        """Draws one image (z horizontal, x vertical) with a horizontal colorbar.

        Args:
            image (np.array): image (x, z)
            colormap (str): colormap; None: without colorbar
            title (str): title of the image
            has_max (bool): if True, writes the maximum and minimum values
            label (str): label of the colorbar (colorbar_label)

        Returns:
            matplotlib image
        """
        extension = [self.z[0], self.z[-1], self.x[0], self.x[-1]]

        h = plt.imshow(image.transpose(), interpolation="bilinear", aspect="auto", origin="lower", extent=extension)
        h.set_cmap(colormap)
        plt.axis(extension)

        plt.title(title, fontsize=16)

        if has_max is True:
            text_up = "{}".format(image.max())
            plt.text(
                self.x.max(),
                self.z.max(),
                text_up,
                fontsize=14,
                bbox=dict(edgecolor="white", facecolor="white", alpha=0.75),
            )

            text_down = "{}".format(image.min())
            plt.text(
                self.x.max(),
                self.z.min(),
                text_down,
                fontsize=14,
                bbox=dict(edgecolor="white", facecolor="white", alpha=0.75),
            )

        plt.xlabel(r"z ($\mu$m)")
        plt.ylabel(r"x ($\mu$m)")
        if colormap is not None:
            add_colorbar(h, plt.gca(), label=label)
            h.set_clim(0, image.max() if image.max() > 0 else 1)  # an image without light is dark (B119)

        return h


def FP_PWD_kernel_simple(Ex, Ey, n1, n2, k0, kx, wavelength, dz, damping=1.0, bk=None):
    """Step for Plane wave decomposition (PWD) algorithm.

    Args:
        Ex (np.array): field Ex
        Ey (np.array): field Ey
        n1 (np.array): refractive index at the first layer
        n2 (np.array): refractive index at the second layer
        k0 (float): wavenumber
        kx (np.array): transversal wavenumber
        wavelength (float): wavelength
        dz (float): increment in distances: z[1]-z[0]
        damping (np.array or float): factor of the propagator, from WPM_damping (kappa). Defaults to 1.
        bk (Backend): device of the arrays (None: CPU).

    Returns:
        E  list(Ex, Ey, Ez): Field E(z+dz) at at distance dz from the incident field.
        H  list(Ex, Ey, Ez): Field H(z+dz) at at distance dz from the incident field.

    """
    bk = bk or get_backend("cpu")
    xp = bk.xp
    Exk = xp.fft.fftshift(bk.fft(Ex))
    Eyk = xp.fft.fftshift(bk.fft(Ey))
    spectra = _FP_PWD_spectra(Exk, Eyk, n1, n2, k0, kx, wavelength, dz, damping, xp)
    Ex, Ey, Ez, Hx, Hy, Hz = (bk.ifft(xp.fft.ifftshift(a)) for a in spectra)
    return (Ex, Ey, Ez), (Hx, Hy, Hz)


def _FP_PWD_spectra(Exk, Eyk, n1, n2, k0, kx, wavelength, dz, damping, xp=np):
    """Plane waves (ex, ey, ez, hx, hy, hz) of FP_PWD_kernel_simple, from the plane waves Exk, Eyk of the
    incident field (fftshift order, as kx)."""
    kr = n1 * k0  # first layer
    ks = n2 * k0  # second layer

    ky = xp.zeros_like(kx)  # we are in XZ frame
    k_perp2 = kx**2 + ky**2

    kz_r = xp.sqrt(kr**2 - k_perp2)  # first layer
    kz_s = xp.sqrt(ks**2 - k_perp2)  # second layer

    # a grazing plane wave (kz = 0, k_perp = n k0, e.g. a window of a whole number of wavelengths) carries
    # no flux along z: it is removed, instead of 0/0 and x/0, which the FFT spreads to the whole plane. B91
    grazing = (kz_r == 0) | (kz_s == 0)
    kz_r = xp.where(grazing, 1, kz_r)
    kz_s = xp.where(grazing, 1, kz_s)

    # a plane wave evanescent in the first medium carries no flux: it is not transmitted as a propagating wave
    # in the second one, where |t_TM a| ~ 2 near the cut-off created power at each step. B103
    # Only in a dielectric, Re(n1) > Im(n1): in a metal Re(n1) ~ 0 and every propagating wave was removed
    # but k_perp ~ 0, so the pixels behind a metallic screen got the mean field of the whole plane. B112
    dielectric = xp.real(n1) > xp.imag(n1)
    removed = grazing | (dielectric & (k_perp2 > xp.real(n1) ** 2 * k0**2) & (k_perp2 < xp.real(n2) ** 2 * k0**2))

    kr = kr.astype(np.complex128)
    ks = ks.astype(np.complex128)

    P = xp.exp(1j * kz_s * dz) * damping
    # Gamma / (kr ks) of Wende 2022 (eqs. 5-7), with Gamma = kz_s kr**2 / kz_r
    a = kr * kz_s / (ks * kz_r)

    # Fresnel coefficients
    with np.errstate(invalid="ignore", divide="ignore"):  # 0/0 only for the grazing wave, removed (B91)
        t_TM, t_TE, _, _ = fresnel_equations_kx(kx, wavelength, n1, n2, [1, 1, 0, 0], has_draw=False, xp=xp)

    t_TM = t_TM.astype(np.complex128)
    t_TE = t_TE.astype(np.complex128)

    # Transmission matrix of Wende 2022 with ky = 0. Written without dividing by k_perp**2,
    # so it is exact also at kx = 0 (B65).
    T00 = P * t_TM * a
    T11 = P * t_TE
    T01 = xp.zeros_like(T00)
    T10 = xp.zeros_like(T00)

    ex0 = xp.where(removed, 0, T00 * Exk + T01 * Eyk)
    ey0 = xp.where(removed, 0, T10 * Exk + T11 * Eyk)
    ez0 = -(kx * ex0 + ky * ey0) / (kz_s)

    # H = k x E / (k0 Z0), with Ez = -(kx Ex + ky Ey) / kz_s (Fertig 2010, eq. 27). B64
    TM00 = -kx * ky
    TM01 = -(ky * ky + kz_s**2)
    TM10 = +(kx * kx + kz_s**2)
    TM11 = +kx * ky
    TM20 = -ky * kz_s
    TM21 = +kx * kz_s

    Z0 = np.sqrt(mu_0 / epsilon_0)  # ohms (impedance of free space)
    H_factor = n2 / (ks * kz_s * Z0)

    hx0 = (TM00 * ex0 + TM01 * ey0) * H_factor
    hy0 = (TM10 * ex0 + TM11 * ey0) * H_factor
    hz0 = (TM20 * ex0 + TM21 * ey0) * H_factor

    return ex0, ey0, ez0, hx0, hy0, hz0


def FP_WPM_schmidt_kernel(Ex, Ey, n1, n2, k0, kx, wavelength, dz, damping=1.0, bk=None):
    """
    Kernel for fast propagation of WPM method

    Args:
        Ex (np.array): field Ex
        Ey (np.array): field Ey
        n1 (np.array): refractive index at the first layer
        n2 (np.array): refractive index at the second layer
        k0 (float): wavenumber
        kx (np.array): transversal wavenumber
        wavelength (float): wavelength
        dz (float): increment in distances: z[1]-z[0]
        damping (np.array or float): factor of the propagator, from WPM_damping (kappa). Defaults to 1.
        bk (Backend): device of the arrays (None: CPU).

    Returns:
        E  list(Ex, Ey, Ez): Field E(z+dz) at at distance dz from the incident field.
        H  list(Hx, Hy, Hz): Field H(z+dz) at at distance dz from the incident field.

    References:

        1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

        2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.
    """
    bk = bk or get_backend("cpu")

    def spectra(Exk, Eyk, n_r, n_s):
        return _FP_PWD_spectra(Exk, Eyk, n_r, n_s, k0, kx, wavelength, dz, damping, bk.xp)

    Ex, Ey, Ez, Hx, Hy, Hz = schmidt_kernel(Ex, Ey, n1, n2, spectra, bk.fft, bk.ifft, bk)
    return (Ex, Ey, Ez), (Hx, Hy, Hz)


def schmidt_kernel(Ex, Ey, n1, n2, spectra, fft, ifft, bk, reflection: bool = False):
    """Internal: step of WPM between two planes of indexes n1 and n2 (Schmidt 2016). For each pair of indexes
    (n_r, n_s) of the planes, the plane waves are spectra(Exk, Eyk, n_r, n_s) and the field they give is kept
    where n1 == n_r and n2 == n_s.

    Args:
        Ex, Ey (array): incident field, in the device of bk.
        n1, n2 (array): refractive indexes of the planes.
        spectra (callable): (Exk, Eyk, n_r, n_s) -> plane waves of each output (fftshift order).
        fft, ifft (callable): FFT of the planes: bk.fft, bk.ifft (XZ) or bk.fft2, bk.ifft2 (XYZ).
        bk (Backend): device.
        reflection (bool): if True, the pairs n_r == n_s are skipped (they do not reflect).

    Returns:
        list of arrays: the outputs.
    """
    xp = bk.xp
    Exk = xp.fft.fftshift(fft(Ex))
    Eyk = xp.fft.fftshift(fft(Ey))
    outputs = None
    for n_r in bk.to_numpy(xp.unique(n1)):
        for n_s in bk.to_numpy(xp.unique(n2)):
            if reflection and n_r == n_s:
                continue
            mask = (n1 == n_r) & (n2 == n_s)
            if not mask.any():
                continue
            fields = [ifft(xp.fft.ifftshift(a)) for a in spectra(Exk, Eyk, n_r, n_s)]
            if outputs is None:
                outputs = [xp.zeros(Ex.shape, dtype=complex) for _ in fields]
            outputs = [xp.where(mask, field, output) for field, output in zip(fields, outputs)]
    if outputs is None:  # only when reflection and n1 == n2
        outputs = [xp.zeros(Ex.shape, dtype=complex) for _ in range(2)]
    return outputs


def wpm_planes(
    Ex,
    Ey,
    n,
    has_filter,
    filter_function,
    kernels,
    bk,
    fields=None,
    reflected=None,
    propagate_first: bool = False,
    num_planes: int | None = None,
):
    """Internal: one pass of FPWPM through the planes of n (Vector_field_XZ and Vector_field_XYZ), in the
    device of bk.

    The arrays have the planes z along the first axis (np.moveaxis(E, -1, 0) in XYZ) and are NumPy arrays,
    changed in place. Each plane z[j] has the field at the left of the interface between n[j] and n[j + 1].

    - Forward pass (propagate_first=False): the step from z[j - 1] crosses the interface and propagates in
      n[j]. The field reflected backwards is stored at z[j - 1] (Wende 2023, Table 1: P = 1).
    - Backward pass, with n and the sources flipped (propagate_first=True): the step propagates in n[j - 1]
      and then crosses the interface at z[j]. The field reflected forwards is stored at z[j - 1]: it travels
      dz to the interface and dz back (P = exp(2 i kz dz)).

    Blocks of num_planes planes (None: as many as fit in the memory) are moved together to the device; the
    field of the last plane stays there.

    Args:
        Ex, Ey (np.array): sources (Ex[0], Ey[0] the incident field); they get the transverse field.
        n (np.array): refractive index.
        has_filter (np.array): for each plane, 1 if the absorbing edges are applied.
        filter_function (np.array): absorbing edges of a plane.
        kernels (tuple): functions in the device, (Ex, Ey) planes and n1, n2 planes of indexes:
            transmit(Ex, Ey, n1, n2, dz, damping) -> (Ex, Ey, Ez), (Hx, Hy, Hz),
            reflect(Ex, Ey, n1, n2, propagate) -> (Ex, Ey),
            propagate(Ex, Ey, n, damping) -> (Ex, Ey),
            damping(n) -> factor of the propagator (WPM_damping), and dz.
        bk (Backend): device.
        fields (tuple): (Ez, Hx, Hy, Hz) arrays to fill, or None.
        reflected (tuple): (Ex, Ey) arrays to fill with the reflected waves, or None.
        propagate_first (bool): backward pass.
        num_planes (int): planes of each block.
    """
    transmit, reflect, propagate, damping, dz = kernels
    xp = bk.xp
    num_z = Ex.shape[0]
    fields = list(fields or [])
    reflected = list(reflected or [])
    filter_function = bk.asarray(filter_function)
    interfaces = np.any(n[1:] != n[:-1], axis=tuple(range(1, n.ndim)))  # between the planes j - 1 and j

    if num_planes is None:  # n and the sources in, the fields out, and the temporary arrays of a step
        num_planes = bk.group_size((3 + len(fields) + len(reflected)) * Ex[0].nbytes, num_z, 20 * Ex[0].nbytes)

    E = bk.asarray(Ex[0], dtype=complex), bk.asarray(Ey[0], dtype=complex)
    n1 = bk.asarray(n[0])
    for start in range(1, num_z, num_planes):
        stop = min(start + num_planes, num_z)
        n_block = bk.asarray(n[start:stop])
        sources = bk.asarray(Ex[start:stop], dtype=complex), bk.asarray(Ey[start:stop], dtype=complex)
        field_blocks = [xp.empty(sources[0].shape, dtype=complex) for _ in fields]
        reflected_blocks = [xp.zeros(sources[0].shape, dtype=complex) for _ in reflected]

        for i in range(stop - start):
            j = start + i
            n2 = n_block[i]
            filter_edge = filter_function if has_filter[j] else 1

            if propagate_first and interfaces[j - 1]:  # backward pass: propagate dz and then cross the interface
                E_arriving = propagate(*E, n1, damping(n1))
                E_step, H_step = transmit(*E_arriving, n1, n2, 0, 1.0)
            else:  # forward pass: cross the interface and then propagate dz
                E_arriving = E
                E_step, H_step = transmit(*E, n1, n2, dz, damping(n2))

            E = (
                sources[0][i] + E_step[0] * filter_edge * filter_edge,
                sources[1][i] + E_step[1] * filter_edge * filter_edge,
            )
            sources[0][i], sources[1][i] = E
            for block, value in zip(field_blocks, (E_step[2], *H_step)):
                block[i] = value * filter_edge * filter_edge

            if reflected and interfaces[j - 1]:
                E_back = reflect(*E_arriving, n1, n2, propagate_first)
                reflected_blocks[0][i] = E_back[0] * filter_edge
                reflected_blocks[1][i] = E_back[1] * filter_edge
            n1 = n2

        Ex[start:stop], Ey[start:stop] = bk.to_numpy(sources[0]), bk.to_numpy(sources[1])
        for array, block in zip(fields, field_blocks):
            array[start:stop] = bk.to_numpy(block)
        for array, block in zip(reflected, reflected_blocks):
            array[start - 1 : stop - 1] = bk.to_numpy(block)
    bk.free_memory()


def draw2D_xz(
    image,
    x,
    y,
    ax=None,
    xlabel=r"x ($\mu$m)",
    ylabel=r"y ($\mu$m)",
    title="",
    cmap="YlGnBu",  # YlGnBu  seismic
    interpolation="bilinear",  # 'bilinear', 'nearest'
    scale="scaled",
    reduce_matrix="standard",
    range_scale="um",
    verbose=False,
):
    """makes a drawing of XY

    Args:
        image (numpy.array): image to draw
        x (numpy.array): positions x
        y (numpy.array): positions y
        ax (): axis
        xlabel (str): label for x
        ylabel (str): label for y
        title (str): title
        color (str): color
        interpolation (str): 'bilinear', 'nearest'
        scale (str): kind of axis (None, 'equal', 'scaled', etc.)
        range_scale (str): 'um' o 'mm'
        verbose (bool): if True prints information

    Returns:
        id_fig: handle of figure
        IDax: handle of axis
        IDimage: handle of image
    """
    if is_empty(reduce_matrix):
        pass
    elif reduce_matrix == "standard":
        num_x = len(x)
        num_y = len(y)
        reduction_x = int(num_x / 500)
        reduction_y = int(num_x / 500)

        if reduction_x == 0:
            reduction_x = 1
        if reduction_y == 0:
            reduction_y = 1

        image = image[::reduction_x, ::reduction_y]
    else:
        image = image[:: reduce_matrix[0], :: reduce_matrix[1]]

    if verbose is True:
        print(("image size {}".format(image.shape)))

    if ax is None:
        id_fig = plt.figure()
        ax = id_fig.add_subplot(111)
    else:
        id_fig = None

    if range_scale == "um":
        extension = (x[0], x[-1], y[0], y[-1])
    else:
        extension = (x[0] / mm, x[-1] / mm, y[0] / mm, y[-1] / mm)
        xlabel = "x (mm)"
        ylabel = "y (mm)"

    IDimage = ax.imshow(image.transpose(), interpolation=interpolation, aspect="auto", origin="lower", extent=extension)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if scale != "":
        ax.axis(scale)

    IDimage.set_cmap(cmap)

    return id_fig, ax, IDimage


def _poynting_flux(E, H, axis=-1):
    """Flux of the Poynting vector along z at each plane: sum of Re(Ex Hy* - Ey Hx*), without constants."""
    return np.sum(np.real(E[0] * np.conj(H[1]) - E[1] * np.conj(H[0])), axis=axis)


def _warn_WPM_flux(E, H, n, z_axis: int, method: str, reference=None, check_energy: bool = True):
    """Warns if the power of a WPM propagation grows along z (B74).

    - Flux of the Poynting vector at the homogeneous planes (also their neighbours): it cannot be larger than
      the incident one. In the planes with several refractive indexes H is not accurate enough for this.
    - If check_energy, sum Re(n) |E_perp|^2 at every plane, with a large tolerance (x2): it detects the growth
      inside structures that reach the end of the window. Not for BWPM, since |E|^2 grows in a resonator.

    Args:
        E, H: (Ex, Ey, ...), (Hx, Hy, ...) arrays with z at z_axis.
        n (np.array): refractive index.
        z_axis (int): axis of z.
        method (str): name of the method, for the message.
        reference (float): incident flux. If None, the flux at the second plane.
    """
    planes = np.moveaxis(n, z_axis, -1).reshape(-1, n.shape[z_axis])
    homogeneous = np.all(planes == planes[:1], axis=0)
    same_next = np.all(planes[:, 1:] == planes[:, :-1], axis=0)
    homogeneous[1:] &= same_next
    homogeneous[:-1] &= same_next

    other_axes = tuple(axis for axis in range(n.ndim) if axis != z_axis)
    flux = _poynting_flux(E, H, axis=other_axes)
    if reference is None and homogeneous[0] and homogeneous[1]:
        reference = flux[1]
    growth = 0.0
    if reference is not None and homogeneous[0]:
        growth = warn_WPM_power(flux[homogeneous], reference, WPM_POWER_TOLERANCE_VECTOR, method)

    if check_energy and growth <= WPM_POWER_TOLERANCE_VECTOR:
        energy = np.sum(np.real(n) * (np.abs(E[0]) ** 2 + np.abs(E[1]) ** 2), axis=other_axes)
        warn_WPM_power(energy, energy[1], 1.0, method)


def _series_of_reflections(round_trip, incident, num_iterations: int, tolerance: float | None):
    """Sources of BWPM with the multiple reflections, adding round trips (Wende 2023):
    s = incident + round_trip(s), iterated from s = incident. It converges when a round trip reflects little.

    Args:
        round_trip (callable): (Ex, Ey) -> (Ex, Ey), the waves reflected forwards after a round trip.
        incident (tuple): (Ex, Ey) sources of the incident field.
        num_iterations (int): maximum number of round trips (1: s = incident).
        tolerance (float | None): stop when a round trip changes s less than tolerance (relative).

    Returns:
        (Ex, Ey) sources, number of iterations.
    """
    sources = incident
    previous_change = np.inf
    iterations = 1
    for iterations in range(2, num_iterations + 1):
        reflected = round_trip(sources)
        new = (incident[0] + reflected[0], incident[1] + reflected[1])
        change = np.sqrt(np.sum(np.abs(new[0] - sources[0]) ** 2 + np.abs(new[1] - sources[1]) ** 2))
        norm = np.sqrt(np.sum(np.abs(new[0]) ** 2 + np.abs(new[1]) ** 2))
        sources = new
        if change > previous_change:
            warnings.warn("BWPM: the series of reflections diverges, use solver='gmres'", stacklevel=3)
            break
        if tolerance is not None and change < tolerance * norm:
            break
        previous_change = change
    return sources, iterations


def _gmres_of_reflections(round_trip, incident, num_iterations: int, tolerance: float | None):
    """Sources of BWPM with the multiple reflections: (I - round_trip) s = incident, solved with GMRES. It
    converges also when the series diverges (many reflections in phase, a Bragg mirror).

    Args and returns: as _series_of_reflections. tolerance is the relative residual (1e-6 if None).
    """
    if num_iterations <= 1:
        return incident, 1

    from scipy.sparse.linalg import LinearOperator, gmres

    shape, size = incident[0].shape, incident[0].size

    def to_vector(fields):
        return np.concatenate((fields[0].ravel(), fields[1].ravel()))

    def to_fields(vector):
        return vector[:size].reshape(shape), vector[size:].reshape(shape)

    def I_minus_round_trip(vector):
        return vector - to_vector(round_trip(to_fields(vector)))

    counter = [0]

    def count(_):
        counter[0] += 1

    b = to_vector(incident)
    A = LinearOperator((2 * size, 2 * size), matvec=I_minus_round_trip, dtype=complex)
    restart = min(num_iterations, 30)
    solution, info = gmres(
        A,
        b,
        x0=b,
        rtol=1e-6 if tolerance is None else tolerance,
        restart=restart,
        maxiter=int(np.ceil(num_iterations / restart)),
        callback=count,
        callback_type="pr_norm",
    )
    if info > 0:
        warnings.warn(f"BWPM: gmres did not reach the tolerance in {num_iterations} iterations", stacklevel=3)
    return to_fields(solution), counter[0] + 1


def _propagate_in_layer(Ex, Ey, n, k0, kx, dz, damping=1.0, bk=None):
    """Propagates the transverse field a distance dz in the index n(x) of the plane (WPM, without interfaces)."""
    bk = bk or get_backend("cpu")
    xp = bk.xp
    Exk = xp.fft.fftshift(bk.fft(Ex)) * damping
    Eyk = xp.fft.fftshift(bk.fft(Ey)) * damping
    Ex_final = xp.zeros(Ex.shape, dtype=complex)
    Ey_final = xp.zeros(Ex.shape, dtype=complex)
    for n_r in bk.to_numpy(xp.unique(n)):
        kz = xp.sqrt(complex(n_r * k0) ** 2 - kx**2)
        propagator = xp.exp(1j * kz * dz)
        mask = n == n_r
        Ex_final = xp.where(mask, bk.ifft(xp.fft.ifftshift(Exk * propagator)), Ex_final)
        Ey_final = xp.where(mask, bk.ifft(xp.fft.ifftshift(Eyk * propagator)), Ey_final)
    return Ex_final, Ey_final


def BWPM_kernel_simple(Ex, Ey, n1, n2, k0, kx, wavelength, dz, propagate: bool = False, bk=None):
    """Step for Plane wave decomposition (PWD) algorithm.

    Args:
        Ex (np.array): field Ex
        Ey (np.array): field Ey
        n1 (np.array): refractive index at the first layer
        n2 (np.array): refractive index at the second layer
        k0 (float): wavenumber
        kx (np.array): transversal wavenumber
        wavelength (float): wavelength
        dz (float): increment in distances: z[1]-z[0]
        propagate (bool): if True, the reflected field is propagated by dz backwards in the first medium
        bk (Backend): device of the arrays (None: CPU).

    Returns:
        E  list(Ex, Ey, Ez): Field E(z+dz) at at distance dz from the incident field.
        H  list(Ex, Ey, Ez): Field H(z+dz) at at distance dz from the incident field.

    """
    bk = bk or get_backend("cpu")
    xp = bk.xp
    Exk = xp.fft.fftshift(bk.fft(Ex))
    Eyk = xp.fft.fftshift(bk.fft(Ey))
    spectra = _BWPM_spectra(Exk, Eyk, n1, n2, k0, kx, wavelength, dz, propagate, xp)
    Ex, Ey, Ez, Hx, Hy, Hz = (bk.ifft(xp.fft.ifftshift(a)) for a in spectra)
    return (Ex, Ey, Ez), (Hx, Hy, Hz)


def _BWPM_spectra(Exk, Eyk, n1, n2, k0, kx, wavelength, dz, propagate, xp=np, only_E: bool = False):
    """Plane waves (ex, ey, ez, hx, hy, hz) of BWPM_kernel_simple, from the plane waves Exk, Eyk of the
    incident field (fftshift order, as kx). If only_E, (ex, ey)."""
    kr = n1 * k0  # first layer
    ks = n2 * k0  # second layer

    kr = kr.astype(np.complex128)
    ks = ks.astype(np.complex128)

    ky = xp.zeros_like(kx)  # we are in XZ frame
    k_perp2 = kx**2 + ky**2

    kz_r = xp.sqrt(kr**2 - k_perp2)  # first layer
    kz_s = xp.sqrt(ks**2 - k_perp2)  # second layer

    # a grazing plane wave (kz = 0, k_perp = n k0, e.g. a window of a whole number of wavelengths) carries
    # no flux along z: it is removed, instead of 0/0 and x/0, which the FFT spreads to the whole plane. B91
    grazing = (kz_r == 0) | (kz_s == 0)
    kz_r = xp.where(grazing, 1, kz_r)
    kz_s = xp.where(grazing, 1, kz_s)

    # Wende et al. 2023 (eqs. 8-9) with Gamma_r = kz_r**2 + k_perp**2 = kr**2, written with the unit
    # vector along k_perp (no 0/0 at k_perp = 0). The reflected field is stored at the plane where it is
    # generated: P = 1 (Table 1, i = 2). B84
    with np.errstate(invalid="ignore", divide="ignore"):  # 0/0 only for the grazing wave, removed (B91)
        _, _, r_TM, r_TE = fresnel_equations_kx(kx, wavelength, n1, n2, [0, 0, 1, 1], has_draw=False, xp=xp)
    r_TM = xp.asarray(r_TM, dtype=np.complex128)
    r_TE = xp.asarray(r_TE, dtype=np.complex128)

    k_perp = xp.sqrt(k_perp2)
    is_zero = k_perp2 == 0
    k_perp_safe = xp.where(is_zero, 1, k_perp)
    ux = xp.where(is_zero, 1, kx / k_perp_safe)
    uy = xp.where(is_zero, 0, ky / k_perp_safe)

    R00 = -r_TM * ux**2 + r_TE * uy**2
    R01 = -(r_TM + r_TE) * ux * uy
    R10 = R01
    R11 = -r_TM * uy**2 + r_TE * ux**2

    ex0 = xp.where(grazing, 0, R00 * Exk + R01 * Eyk)
    ey0 = xp.where(grazing, 0, R10 * Exk + R11 * Eyk)
    if propagate:  # the reflected wave one step dz away from the interface, in the first medium
        ex0 = ex0 * xp.exp(1j * kz_r * dz)
        ey0 = ey0 * xp.exp(1j * kz_r * dz)
    if only_E:
        return ex0, ey0
    # the reflected wave goes backwards in the first medium: k = (kx, ky, -kz_r), k . E = 0
    ez0 = (kx * ex0 + ky * ey0) / kz_r

    # H = k x E / (k0 Z0)
    Z0 = np.sqrt(mu_0 / epsilon_0)  # ohms (impedance of free space)
    hx0 = (ky * ez0 + kz_r * ey0) / (k0 * Z0)
    hy0 = (-kz_r * ex0 - kx * ez0) / (k0 * Z0)
    hz0 = (kx * ey0 - ky * ex0) / (k0 * Z0)

    return ex0, ey0, ez0, hx0, hy0, hz0


def BWPM_schmidt_kernel(
    Ex, Ey, n1, n2, k0, kx, wavelength, dz, propagate: bool = False, bk=None, only_E: bool = False
):
    """
    Kernel for fast propagation of WPM method

    Args:
        Ex (np.array): field Ex
        Ey (np.array): field Ey
        n1 (np.array): refractive index at the first layer
        n2 (np.array): refractive index at the second layer
        k0 (float): wavenumber
        kx (np.array): transversal wavenumber
        wavelength (float): wavelength
        dz (float): increment in distances: z[1]-z[0]
        propagate (bool): if True, the reflected field is propagated by dz backwards in the first medium
        bk (Backend): device of the arrays (None: CPU).
        only_E (bool): if True, only (Ex, Ey) of the reflected field.

    Returns:
        E  list(Ex, Ey, Ez): Field E(z+dz) at at distance dz from the incident field.
        H  list(Hx, Hy, Hz): Field H(z+dz) at at distance dz from the incident field.

    References:

        1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

        2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.
    """
    bk = bk or get_backend("cpu")

    def spectra(Exk, Eyk, n_r, n_s):
        return _BWPM_spectra(Exk, Eyk, n_r, n_s, k0, kx, wavelength, dz, propagate, bk.xp, only_E)

    outputs = schmidt_kernel(Ex, Ey, n1, n2, spectra, bk.fft, bk.ifft, bk, reflection=True)
    if only_E:
        return outputs[0], outputs[1]
    if len(outputs) == 2:  # no reflection at all
        outputs = outputs + [bk.xp.zeros(Ex.shape, dtype=complex) for _ in range(4)]
    return tuple(outputs[:3]), tuple(outputs[3:])
