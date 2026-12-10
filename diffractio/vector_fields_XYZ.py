# !/usr/bin/env python3


# ----------------------------------------------------------------------
# Name:        vector_fields_XYZ.py
# Purpose:     Class and methods for handling 3D vector fields
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------

# flake8: noqa

"""
Vector_field_XYZ: electromagnetic field (E, H) in a volume XYZ, with a refractive index n(x, y, z).

Created with ``Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)``.

Lengths are in micrometres (um = 1). Ex, ..., Hz, n, X, Y and Z have shape (len(y), len(x), len(z)): Ex[j, i,
k] is the field at (x[i], y[j], z[k]).

Main attributes:

    * x, y, z (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * n (numpy.array): refractive index.
    * Ex, Ey, Ez (numpy.array): components of the electric field.
    * Hx, Hy, Hz (numpy.array): components of the magnetic field (after propagation).
    * Ex0, Ey0, Ez0 (numpy.array): incident field, at the first z.
    * X, Y, Z (numpy.array): positions of each point (numpy.meshgrid).
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``normalize``, ``refractive_index_from_scalarXYZ``,
      ``get``, ``size``, ``save_data``, ``load_data``
    * Propagation: ``incident_field``, ``FP_WPM``, ``BWPM``
    * Cuts: ``to_Vector_field_XY``, ``to_Vector_field_XZ``, ``to_Vector_field_YZ``, ``to_Vector_field_Z``
    * Parameters: ``intensity``, ``encircled_energy``, ``radius_encircled_energy``, ``degree_of_paraxiality``
    * Drawing: ``draw_XY``, ``draw_XZ``, ``draw_YZ``

Functions of the module: ``FP_WPM_schmidt_kernel``, ``FP_PWD_kernel_simple``, ``BWPM_kernel_simple``,
``BWPM_schmidt_kernel``.
"""

import copy
import time

from .__init__ import degrees, eps, mm, np, plt
from .config import (
    bool_raise_exception,
    CONF_DRAWING,
    Draw_Vector_XY_Options,
    Draw_Vector_XZ_Options,
    get_vector_options,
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

from .utils_drawing import normalize_draw, reduce_matrix_size
from .utils_math import get_k, nearest
from .utils_math import WPM_damping
from .utils_optics import normalize_field, fresnel_equations_kx
from .utils_optics import encircled_energy as _encircled_energy, radius_encircled_energy as _radius_encircled_energy

from .scalar_fields_X import Scalar_field_X
from .scalar_fields_XY import Scalar_field_XY
from .scalar_fields_XZ import Scalar_field_XZ
from .scalar_fields_XYZ import Scalar_field_XYZ
from .scalar_masks_XY import Scalar_mask_XY
from .scalar_masks_XYZ import Scalar_mask_XYZ
from .vector_fields_XY import Vector_field_XY
from .vector_fields_XZ import _gmres_of_reflections, _poynting_flux, _series_of_reflections, _warn_WPM_flux
from .vector_masks_XY import Vector_mask_XY

from py_pol.jones_vector import Jones_vector

from py_pol.jones_vector import Jones_vector

from numpy.lib.scimath import sqrt as csqrt
from scipy.constants import epsilon_0, mu_0
from scipy.constants import c as speed_of_light
from scipy.fftpack import fft, fftshift, ifft, ifftshift, fft2, ifft2

from py_pol.jones_vector import Jones_vector

from numpy.lib.scimath import sqrt as csqrt
from scipy.fftpack import fft, fftshift, ifft, ifftshift, fft2, ifft2


percentage_intensity = CONF_DRAWING["percentage_intensity"]


class Vector_field_XYZ:
    """Class for vectorial fields.

    Args:
        x (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        y (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        z (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        wavelength (float): wavelength of the incident field
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        self.y (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        self.z (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        self.wavelength (float): wavelength of the incident field.
        self.Ex (numpy.array): Electric_x field
        self.Ey (numpy.array): Electric_y field
        self.Ez (numpy.array): Electric_z field
    """

    def __init__(
        self,
        x: NDArrayFloat | None = None,
        y: NDArrayFloat | None = None,
        z: NDArrayFloat | None = None,
        wavelength: float | None = None,
        n_background: float = 1.0,
        info: str = "",
    ):
        self.x = x
        self.y = y
        self.z = z
        self.wavelength = wavelength
        self.X, self.Y, self.Z = np.meshgrid(self.x, self.y, self.z)

        self.Ex = np.zeros_like(self.X, dtype=complex)
        self.Ey = np.zeros_like(self.X, dtype=complex)
        self.Ez = np.zeros_like(self.X, dtype=complex)
        self.Hx = None
        self.Hy = None
        self.Hz = None

        self.n = n_background * np.ones_like(self.X, dtype=complex)

        self.Ex0 = None
        self.Ey0 = None
        self.Ez0 = None

        self.reduce_matrix = "standard"  # 'None, 'standard', (5,5)
        self.n_background = n_background
        self.type = "Vector_field_XYZ"
        self.info = info
        self.date = get_date()
        self.CONF_DRAWING = CONF_DRAWING

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents data from class."""

        intensity = self.intensity()
        Imin = intensity.min()
        Imax = intensity.max()

        print(
            "{}\n - x:  {},   y:  {},  z:  {},   Ex:  {}".format(
                self.type, self.x.shape, self.y.shape, self.z.shape, self.Ex.shape
            )
        )

        print(
            " - xmin:       {:2.2f} um,  xmax:      {:2.2f} um,  Dx:   {:2.2f} um".format(
                self.x[0], self.x[-1], self.x[1] - self.x[0]
            )
        )
        print(
            " - ymin:       {:2.2f} um,  ymay:      {:2.2f} um,  Dy:   {:2.2f} um".format(
                self.y[0], self.y[-1], self.y[1] - self.y[0]
            )
        )
        print(
            " - zmin:       {:2.2f} um,  zmaz:      {:2.2f} um,  Dz:   {:2.2f} um".format(
                self.z[0], self.z[-1], self.z[1] - self.z[0]
            )
        )
        print(" - Imin:       {:2.2f},     Imax:      {:2.2f}".format(Imin, Imax))

        print(" - wavelength: {:2.2f} um".format(self.wavelength))
        print(" - date:       {}".format(self.date))
        if self.info != "":
            print(" - info:       {}".format(self.info))
        return ""

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __add__(self, other):
        """adds two Vector_field_XY. For example two light sources or two masks

        Args:
            other (Vector_field_XY): 2nd field to add
            kind (str): instruction how to add the fields:

        Returns:
            Vector_field_XY: `E3 = E1 + E2`
        """

        EM = Vector_field_XYZ(self.x, self.y, self.z, self.wavelength)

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
        """Load data from a file to a Vector_field_XY.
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
        """simple - removes the field: self.E=0"""

        self.Ex = np.zeros_like(self.Ex, dtype=complex)
        self.Ey = np.zeros_like(self.Ex, dtype=complex)
        self.Ez = np.zeros_like(self.Ex, dtype=complex)

    def size(self, verbose: bool = False):
        """returns the size of the instance in MB.

        Args:
            verbose (bool, optional): prints size in Mb. Defaults to False.

        Returns:
            float: size in MB
        """

        return get_instance_size_MB(self, verbose)

    def duplicate(self, clear: bool = False):
        """Duplicates the instance"""
        new_field = copy.deepcopy(self)
        if clear is True:
            new_field.clear_field()
        return new_field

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
            return Sz.sum(axis=(0, 1)) / (speed_of_light / np.real(self.n) * U).sum(axis=(0, 1))

        epsilon = epsilon_0 * np.real(self.n**2)
        E_t2 = np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2
        H_t2 = np.abs(self.Hx) ** 2 + np.abs(self.Hy) ** 2
        W_t = epsilon * E_t2 + mu_0 * H_t2
        W_z = epsilon * np.abs(self.Ez) ** 2 + mu_0 * np.abs(self.Hz) ** 2
        W_t, W_z = W_t.sum(axis=(0, 1)), W_z.sum(axis=(0, 1))
        return (W_t - W_z) / W_t

    def encircled_energy(self, radii: NDArrayFloat | None = None, r0=None, power=None, shape: str = "circle"):
        """Encircled energy at each plane z (see the method of the fields of one plane).

        Args:
            radii (np.array or None): radii. None: 256 radii up to the size of the window.
            r0: center, the same for every plane. None: centroid of each plane; 'max': maximum of each plane.
            power (float, field or None): power of the whole beam (e.g. the incident field). None: the power
                inside the window at each plane.
            shape (str): 'circle' or 'square' (ensquared energy).

        Returns:
            radii (np.array), encircled energy (np.array of shape (len(z), len(radii))).
        """
        intensity = self.intensity()
        energies = []
        for j in range(len(self.z)):
            radii_j, energy = _encircled_energy(intensity[:, :, j], self.x, self.y, radii, r0, power, shape)
            energies.append(energy)
        return radii_j, np.array(energies)

    def radius_encircled_energy(
        self,
        fractions: float | NDArrayFloat = 0.5,
        r0=None,
        power=None,
        shape: str = "circle",
    ):
        """Radius that encloses a fraction of the power at each plane z (see encircled_energy).

        Returns:
            np.array: radii, of shape (len(z),) or (len(z), len(fractions)).
        """
        intensity = self.intensity()
        return np.array(
            [
                _radius_encircled_energy(intensity[:, :, j], self.x, self.y, fractions, r0, power, shape)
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
                scalar field of the same frame (for example Scalar_field_XYZ), ready to draw.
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
    def incident_field(
        self,
        E0: Vector_field_XY | None = None,
        u0: Scalar_field_XY | None = None,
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
            E0 = Vector_field_XY(self.x, self.y, self.wavelength, self.n_background)
            E0.Ex = u0.u * j0.M[0]
            E0.Ey = u0.u * j0.M[1]

        if is_empty(z0):
            self.Ex0 = E0.Ex
            self.Ey0 = E0.Ey

            self.Ex[:, :, 0] = self.Ex[:, :, 0] + E0.Ex
            self.Ey[:, :, 0] = self.Ey[:, :, 0] + E0.Ey
        else:
            self.Ex0 = None
            self.Ey0 = None
            iz, _, _ = nearest(self.z, z0)
            self.Ex[:, :, iz] = self.Ex[:, :, iz] + E0.Ex
            self.Ey[:, :, iz] = self.Ey[:, :, iz] + E0.Ey
            # FP_WPM and BWPM start from these sources (B71)
            if getattr(self, "E_sources", None) is None or self.E_sources[0].shape != self.Ex.shape:
                self.E_sources = (np.zeros_like(self.Ex), np.zeros_like(self.Ey))
            self.E_sources[0][:, :, iz] = self.E_sources[0][:, :, iz] + E0.Ex
            self.E_sources[1][:, :, iz] = self.E_sources[1][:, :, iz] + E0.Ey

    def refractive_index_from_scalarXYZ(self, u_xyz: Scalar_mask_XYZ):
        """
        refractive_index_from_scalarXZ. Gets the refractive index from a Scalar field and passes to a vector field.

        Obviously, the refractive index is isotropic.

        Args:
            self (Vector_field_XZ): Vector_field_XZ
            u_xz (Scalar_mask_XZ): Scalar_mask_XZ
        """
        self.n = u_xyz.n

        # edges = self.surface_detection( min_incr = 0.1, reduce_matrix = 'standard', has_draw = False)

        # self.borders = edges
        # return edges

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

    def FP_WPM(
        self,
        has_edges: bool = True,
        pow_edge: int = 80,
        matrix: bool = False,
        verbose: bool = False,
        kappa: float = 0.0,
    ):
        """
        WPM Method. 'schmidt methodTrue is very fast, only needs discrete number of refractive indexes'


        Args:
            has_edges (bool): If True absorbing edges are used.
            pow_edge (float): If has_edges, power of the supergaussian
            matrix (bool): if True returns a matrix else
            verbose (bool): If True prints information
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest
                refractive index, which removes a spurious mode of WPM in structures of high contrast narrower
                than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).

        A warning is given if the flux of the Poynting vector grows along z, which happens in these structures.

        References:

            1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

            2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.

        """

        k0 = 2 * np.pi / self.wavelength

        x = self.x
        y = self.y
        z = self.z

        dx = x[1] - x[0]
        dy = y[1] - y[0]
        dz = z[1] - z[0]

        self._restart_from_sources()
        self.Ex[:, :, 0] = self.Ex0
        self.Ey[:, :, 0] = self.Ey0
        has_sources = np.any(self.Ex[:, :, 1:] != 0) or np.any(self.Ey[:, :, 1:] != 0)

        self.Hx = np.zeros_like(self.Ex)
        self.Hy = np.zeros_like(self.Ex)
        self.Hz = np.zeros_like(self.Ex)

        kx = get_k(x, flavour="+")
        ky = get_k(y, flavour="+")

        KX, KY = np.meshgrid(kx, ky)
        K_perp2 = KX**2 + KY**2
        K_perp = np.sqrt(K_perp2)

        if has_edges is False:
            has_filter = np.zeros_like(self.z)
        elif has_edges is True:
            has_filter = np.ones_like(self.z)
        elif isinstance(has_edges, (int, float)):
            has_filter = np.zeros_like(self.z)
            iz, _, _ = nearest(self.z, has_edges)
            has_filter[iz:] = 1
        else:
            has_filter = has_edges

        width_edge_x = 0.95 * (self.x[-1] - self.x[0]) / 2
        width_edge_y = 0.95 * (self.y[-1] - self.y[0]) / 2  # B70
        x_center = (self.x[-1] + self.x[0]) / 2
        y_center = (self.y[-1] + self.y[0]) / 2

        filter_x = np.exp(-((np.abs(self.X[:, :, 0] - x_center) / width_edge_x) ** pow_edge))
        filter_y = np.exp(-((np.abs(self.Y[:, :, 0] - y_center) / width_edge_y) ** pow_edge))
        filter_function = filter_x * filter_y

        t1 = time.time_ns()

        num_steps = len(self.z)
        for j in range(1, num_steps):
            if has_filter[j] == 0:
                filter_edge = 1
            else:
                filter_edge = filter_function

            E_step, H_step = (
                FP_WPM_schmidt_kernel(
                    self.Ex[:, :, j - 1],
                    self.Ey[:, :, j - 1],
                    self.n[:, :, j - 1],
                    self.n[:, :, j],
                    k0,
                    kx,
                    ky,
                    self.wavelength,
                    dz,
                    WPM_damping(K_perp, self.n[:, :, j], k0, dz, kappa),
                )
                * filter_edge
            )

            self.Ex[:, :, j] = self.Ex[:, :, j] + E_step[0] * filter_edge
            self.Ey[:, :, j] = self.Ey[:, :, j] + E_step[1] * filter_edge
            self.Ez[:, :, j] = E_step[2] * filter_edge

            self.Hx[:, :, j] = H_step[0] * filter_edge
            self.Hy[:, :, j] = H_step[1] * filter_edge
            self.Hz[:, :, j] = H_step[2] * filter_edge

        # at the initial point the Ez field is not computed.
        self.Ez[:, :, 0] = self.Ez[:, :, 1]

        self.Hx[:, :, 0] = self.Hx[:, :, 1]
        self.Hy[:, :, 0] = self.Hy[:, :, 1]
        self.Hz[:, :, 0] = self.Hz[:, :, 1]

        t2 = time.time_ns()
        if verbose is True:
            print("Time = {:2.2f} s, time/loop = {:2.4} ms".format((t2 - t1) / 1e9, (t2 - t1) / len(self.z) / 1e6))

        if not has_sources:  # sources inside add power
            _warn_WPM_flux((self.Ex, self.Ey), (self.Hx, self.Hy), self.n, 2, "FP_WPM")

        if matrix is True:
            return (self.Ex, self.Ey, self.Ez), (self.Hx, self.Hy, self.Hz)

        return self

    def _edge_filters(self, has_edges, pow_edge: int):
        """Internal: for each plane z, 0 (no filter) or 1 (absorbing edges), and the supergaussian filter in x, y."""
        if has_edges is False:
            has_filter = np.zeros_like(self.z)
        elif has_edges is True:
            has_filter = np.ones_like(self.z)
        elif isinstance(has_edges, (int, float)):
            has_filter = np.zeros_like(self.z)
            iz, _, _ = nearest(self.z, has_edges)
            has_filter[iz:] = 1
        else:
            has_filter = np.asarray(has_edges)

        width_edge_x = 0.95 * (self.x[-1] - self.x[0]) / 2
        width_edge_y = 0.95 * (self.y[-1] - self.y[0]) / 2
        x_center = (self.x[-1] + self.x[0]) / 2
        y_center = (self.y[-1] + self.y[0]) / 2
        X, Y = np.meshgrid(self.x, self.y)
        filter_x = np.exp(-((np.abs(X - x_center) / width_edge_x) ** pow_edge))
        filter_y = np.exp(-((np.abs(Y - y_center) / width_edge_y) ** pow_edge))
        return has_filter, filter_x * filter_y

    def _wpm_pass(
        self,
        Ex,
        Ey,
        n,
        has_filter,
        filter_function,
        reflect: bool = True,
        propagate_first: bool = False,
        store_fields: bool = True,
        kappa: float = 0.0,
    ):
        """Internal: one pass of FPWPM through the index n, from the sources Ex, Ey (arrays (y, x, z)), which are
        modified. As in Vector_field_XZ._wpm_pass: each plane z[j] has the field at the left of its interface.

        - Forward pass (propagate_first=False): cross the interface and then propagate dz. The field reflected
          backwards is stored at z[j - 1] (Wende 2023, Table 1: P = 1).
        - Backward pass, with n and the sources flipped (propagate_first=True): propagate dz and then cross the
          interface. The field reflected forwards is stored at z[j - 1] (P = exp(2 i kz dz)).

        If store_fields is False, Ez and H are not kept (to save memory in the round trips).

        Returns:
            (Ex, Ey, Ez), (Hx, Hy, Hz), (Ex_reflected, Ey_reflected) or None. Ez and H are None if not stored.
        """
        k0 = 2 * np.pi / self.wavelength
        dz = self.z[1] - self.z[0]
        kx = get_k(self.x, flavour="+")
        ky = get_k(self.y, flavour="+")
        KX, KY = np.meshgrid(kx, ky)
        K_perp = np.sqrt(KX**2 + KY**2)

        if store_fields:
            Ez = np.zeros_like(Ex)
            Hx, Hy, Hz = np.zeros_like(Ex), np.zeros_like(Ex), np.zeros_like(Ex)
        else:
            Ez = Hx = Hy = Hz = None
        reflected = (np.zeros_like(Ex), np.zeros_like(Ex)) if reflect else None

        for j in range(1, len(self.z)):
            filter_edge = 1 if has_filter[j] == 0 else filter_function
            filter2 = 1 if has_filter[j] == 0 else filter_function**2  # applied twice, as in FP_WPM
            n1, n2 = n[:, :, j - 1], n[:, :, j]
            interface = np.any(n1 != n2)

            if propagate_first and interface:  # backward pass: propagate dz and then cross the interface
                damping = WPM_damping(K_perp, n1, k0, dz, kappa)
                E_arriving = _propagate_in_layer(Ex[:, :, j - 1], Ey[:, :, j - 1], n1, k0, kx, ky, dz, damping)
                E_step, H_step = FP_WPM_schmidt_kernel(*E_arriving, n1, n2, k0, kx, ky, self.wavelength, 0)
            else:  # forward pass: cross the interface and then propagate dz
                E_arriving = (Ex[:, :, j - 1], Ey[:, :, j - 1])
                damping = WPM_damping(K_perp, n2, k0, dz, kappa)
                E_step, H_step = FP_WPM_schmidt_kernel(*E_arriving, n1, n2, k0, kx, ky, self.wavelength, dz, damping)

            Ex[:, :, j] = Ex[:, :, j] + E_step[0] * filter2
            Ey[:, :, j] = Ey[:, :, j] + E_step[1] * filter2
            if store_fields:
                Ez[:, :, j] = E_step[2] * filter2
                Hx[:, :, j] = H_step[0] * filter2
                Hy[:, :, j] = H_step[1] * filter2
                Hz[:, :, j] = H_step[2] * filter2

            if reflect and interface:
                E_back = BWPM_schmidt_kernel(
                    *E_arriving, n1, n2, k0, kx, ky, self.wavelength, dz, propagate=propagate_first
                )
                reflected[0][:, :, j - 1] = E_back[0] * filter_edge
                reflected[1][:, :, j - 1] = E_back[1] * filter_edge

        if store_fields:  # at the initial point Ez and H are not computed.
            for field in (Ez, Hx, Hy, Hz):
                field[:, :, 0] = field[:, :, 1]

        return (Ex, Ey, Ez), (Hx, Hy, Hz), reflected

    @check_none("x", "y", "z", raise_exception=bool_raise_exception)
    def BWPM(
        self,
        has_edges: bool = True,
        pow_edge: int = 80,
        matrix: bool = False,
        num_iterations: int = 1,
        tolerance: float | None = None,
        solver: str = "series",
        verbose: bool = False,
        kappa: float = 0.0,
    ):
        """Bidirectional Wave Propagation Method (BWPM), with multiple reflections. As Vector_field_XZ.BWPM, with
        the 2x2 reflection matrix of Wende 2023 (eqs. 8-9), which couples Ex and Ey when ky is not 0.

        Memory: the round trips keep 4 complex arrays as large as the field (and gmres two more for each
        iteration, up to 30). The result keeps the forward and the backward fields.

        Args:
            has_edges (bool, optional): If True absorbing edges are used. Defaults to True.
            pow_edge (int, optional): Power of the supergaussian. Defaults to 80.
            matrix (bool, optional): If True returns ((Ex, Ey, Ez), (Hx, Hy, Hz)) of the whole field.
            num_iterations (int, optional): maximum number of round trips (forward and backward passes). 1: one
                reflection at each interface.
            tolerance (float, optional): the iterations stop before when a round trip changes nothing (relative).
            solver (str, optional): 'series' (Wende 2023) or 'gmres' (when many reflections add in phase).
            verbose (bool, optional): If True prints information. Defaults to False.
            kappa (float, optional): damping, in units of k0, of the plane waves close to the cut-off of the
                lowest refractive index, which removes a spurious mode of WPM in structures of high contrast
                narrower than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).

        A warning is given if the net flux of the Poynting vector is larger than the incident one, which
        happens in these structures.

        Returns:
            Vector_field_XYZ: the field propagated backwards, unless matrix. The number of iterations is stored
            in self.BWPM_iterations.

        References:
            - M. Wende, J. Drozella, A. M. Herkommer, "Fast bidirectional vector wave propagation method
              showcased on targeted noise reduction in imaging fiber bundles using 3D-printed micro optics",
              Opt. Express 31, 28874 (2023), eqs. 6-11.
        """
        if solver not in ("series", "gmres"):
            raise ValueError("solver must be 'series' or 'gmres'")

        t1 = time.time_ns()
        has_filter, filter_function = self._edge_filters(has_edges, pow_edge)

        def flip(field):
            return np.flip(field, axis=2)

        def forward(sources, reflect=True, store_fields=False):
            """Forward pass: field and the waves reflected backwards at each interface."""
            Ex, Ey = sources[0].copy(), sources[1].copy()
            return self._wpm_pass(Ex, Ey, self.n, has_filter, filter_function, reflect, False, store_fields, kappa)

        def backward(sources, reflect=True, store_fields=False):
            """Backward pass, as a forward pass in the mirror z -> -z (the sources Ex, Ey do not change).
            Returns the fields in the mirrored coordinates and the waves reflected forwards in the global ones."""
            Ex, Ey = flip(sources[0]).copy(), flip(sources[1]).copy()
            E, H, reflected = self._wpm_pass(
                Ex, Ey, flip(self.n), np.flip(has_filter), filter_function, reflect, True, store_fields, kappa
            )
            if reflected is not None:
                reflected = (flip(reflected[0]), flip(reflected[1]))
            return E, H, reflected

        def round_trip(forward_sources):
            """Waves reflected forwards after a forward and a backward pass."""
            _, _, backward_sources = forward(forward_sources)
            _, _, new_forward_sources = backward(backward_sources)
            return new_forward_sources

        # 1. Sources of the forward pass: the incident field and those of incident_field(E0, z0)
        self._restart_from_sources()
        self.Ex[:, :, 0] = self.Ex0
        self.Ey[:, :, 0] = self.Ey0
        incident_sources = (self.Ex, self.Ey)
        has_sources = np.any(self.Ex[:, :, 1:] != 0) or np.any(self.Ey[:, :, 1:] != 0)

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
        E, H, backward_sources = forward(forward_sources, store_fields=True)
        del forward_sources, incident_sources
        E_back, H_back, _ = backward(backward_sources, reflect=False, store_fields=True)
        del backward_sources
        # back to the global coordinates: E is a polar vector (Ez changes its sign) and H is an axial vector
        # (Hx and Hy change their sign)
        E_back = [sign * flip(f) for f, sign in zip(E_back, (1, 1, -1))]
        H_back = [sign * flip(f) for f, sign in zip(H_back, (-1, -1, 1))]

        # 4. Total field
        self.Ex, self.Ey, self.Ez = (E[i] + E_back[i] for i in range(3))
        self.Hx, self.Hy, self.Hz = (H[i] + H_back[i] for i in range(3))
        del E, H
        self.BWPM_iterations = iterations

        if not has_sources:  # the net flux cannot be larger than the incident one
            k0 = 2 * np.pi / self.wavelength
            kx, ky = get_k(self.x, flavour="+"), get_k(self.y, flavour="+")
            dz = self.z[1] - self.z[0]
            n0, n1 = self.n[:, :, 0], self.n[:, :, 1]
            E1, H1 = FP_WPM_schmidt_kernel(self.Ex0, self.Ey0, n0, n1, k0, kx, ky, self.wavelength, dz)
            reference = _poynting_flux(E1, H1, axis=(0, 1))
            fields = (self.Ex, self.Ey), (self.Hx, self.Hy)
            _warn_WPM_flux(*fields, self.n, 2, "BWPM", reference, check_energy=False)

        if verbose is True:
            print(f"Time = {(time.time_ns() - t1) / 1e9:2.2f} s, iterations = {iterations}")

        if matrix is True:
            return (self.Ex, self.Ey, self.Ez), (self.Hx, self.Hy, self.Hz)

        EH_back = self.duplicate(clear=True)
        EH_back.Ex, EH_back.Ey, EH_back.Ez = E_back
        EH_back.Hx, EH_back.Hy, EH_back.Hz = H_back
        return EH_back

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def intensity(self):
        """ "Returns intensity."""
        intensity = np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2 + np.abs(self.Ez) ** 2

        return intensity

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def normalize(self, kind="amplitude", new_field: bool = False):
        """Normalizes the field so that intensity.max()=1.

        Args:
            new_field (bool): If False the computation goes to self.u. If True a new instance is produced
            kind (str): 'amplitude', or 'intensity'

        Returns
            u (numpy.array): normalized optical field
        """
        return normalize_field(self, kind, new_field)

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def to_Vector_field_XY(self, iz0: int | None = None, z0: float | None = None):
        """pass results to Scalar_field_XY. Only one of the first two variables (iz0,z0) should be used

        Args:
            iz0 (int): position i of z data in array
            z0 (float): position z to extract
            class (bool): If True it returns a class
            matrix (bool): If True it returns a matrix
        """
        field_output = Vector_field_XY(x=self.x, y=self.y, wavelength=self.wavelength)
        if iz0 is None:
            iz, _, _ = nearest(self.z, z0)
        else:
            iz = iz0
        field_output.Ex = np.squeeze(self.Ex[:, :, iz])
        field_output.Ey = np.squeeze(self.Ey[:, :, iz])
        field_output.Ez = np.squeeze(self.Ez[:, :, iz])
        if self.Hx is not None:
            field_output.Hx = np.squeeze(self.Hx[:, :, iz])
            field_output.Hy = np.squeeze(self.Hy[:, :, iz])
            field_output.Hz = np.squeeze(self.Hz[:, :, iz])
        else:
            field_output.Hx = None
            field_output.Hy = None
            field_output.Hz = None
        field_output.n = np.squeeze(self.n[:, :, iz])

        return field_output

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def to_Vector_field_XZ(self, iy0: int | None = None, y0: float | None = None):
        """pass results to Vector_field_XZ. Only one of the first two variables (iy0,y0) should be used

        Args:
            iy0 (int): position i of y data in array
            y0 (float): position y to extract
            class (bool): If True it returns a class
            matrix (bool): If True it returns a matrix

        """
        from .vector_fields_XZ import Vector_field_XZ

        field_output = Vector_field_XZ(x=self.x, z=self.z, wavelength=self.wavelength)
        if iy0 is None:
            iy, _, _ = nearest(self.y, y0)
        else:
            iy = iy0
        field_output.Ex = np.squeeze(self.Ex[iy, :, :]).transpose()
        field_output.Ey = np.squeeze(self.Ey[iy, :, :]).transpose()
        field_output.Ez = np.squeeze(self.Ez[iy, :, :]).transpose()
        try:
            field_output.Hx = np.squeeze(self.Hx[iy, :, :]).transpose()
            field_output.Hy = np.squeeze(self.Hy[iy, :, :]).transpose()
            field_output.Hz = np.squeeze(self.Hz[iy, :, :]).transpose()
        except:
            pass

        try:
            field_output.n = np.squeeze(self.n[iy, :, :]).transpose()
        except:
            pass

        return field_output

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def to_Vector_field_YZ(self, ix0: int | None = None, x0: float | None = None):
        """pass results to Vector_field_XZ. Only one of the first two variables (iy0,y0) should be used

        Args:
            ix0 (int): position i of x data in array
            x0 (float): position x to extract
            class (bool): If True it returns a class
            matrix (bool): If True it returns a matrix

        """
        from .vector_fields_XZ import Vector_field_XZ

        field_output = Vector_field_XZ(x=self.y, z=self.z, wavelength=self.wavelength)
        if ix0 is None:
            ix, _, _ = nearest(self.x, x0)
        else:
            ix = ix0
        field_output.Ex = np.squeeze(self.Ex[:, ix, :]).transpose()
        field_output.Ey = np.squeeze(self.Ey[:, ix, :]).transpose()
        field_output.Ez = np.squeeze(self.Ez[:, ix, :]).transpose()
        try:
            field_output.Hx = np.squeeze(self.Hx[:, ix, :]).transpose()
            field_output.Hy = np.squeeze(self.Hy[:, ix, :]).transpose()
            field_output.Hz = np.squeeze(self.Hz[:, ix, :]).transpose()
        except:
            pass

        try:
            field_output.n = np.squeeze(self.n[:, ix, :]).transpose()
        except:
            pass

        return field_output

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def to_Vector_field_Z(
        self,
        kind: str = "amplitude",
        x0: int | None = None,
        y0: int | None = None,
        has_draw: bool = True,
        z_scale: str = "um",
    ):
        """pass results to u(z). Only one of the first two variables (iy0,y0) and (ix0,x0) should be used.

        Args:
            kind (str): 'amplitude', 'intensity', 'phase'
            x0 (float): position x to extract
            y0 (float): position y to extract
            has_draw (bool): draw the field
            z_scale (str): 'mm', 'um'

        Returns:
            z (numpy.array): array with z
            field (numpy.array): amplitude, intensity or phase of the field
        """
        ix, _, _ = nearest(self.x, x0)
        iy, _, _ = nearest(self.y, y0)

        Ex = np.squeeze(self.Ex[iy, ix, :])
        Ey = np.squeeze(self.Ey[iy, ix, :])
        Ez = np.squeeze(self.Ez[iy, ix, :])

        if kind == "amplitude":
            field_x = np.abs(Ex)
            field_y = np.abs(Ey)
            field_z = np.abs(Ez)
        elif kind == "intensity":
            field_x = np.abs(Ex) ** 2
            field_y = np.abs(Ey) ** 2
            field_z = np.abs(Ez) ** 2
        elif kind == "phase":
            field_x = np.angle(Ex)
            field_y = np.angle(Ey)
            field_z = np.angle(Ez)

        if has_draw is True:
            if z_scale == "mm":
                plt.plot(self.z / mm, field_x, "k", lw=2)
                plt.xlabel(r"$z\,(mm)$")
                plt.xlim(left=self.z[0] / mm, right=self.z[-1] / mm)

            elif z_scale == "um":
                plt.plot(self.z, field_x, "k", lw=2)
                plt.xlabel(r"$z\,(\mu m)$")
                plt.xlim(left=self.z[0], right=self.z[-1])

            plt.ylabel(kind)

        return (field_x, field_y, field_z)

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw_XY(
        self,
        z0: float,
        kind: Draw_Vector_XY_Options = "intensity",
        logarithm: float = 0,
        normalize: str = "maximum",
        title: str = "",
        filename: str = "",
        cut_value: float | None = None,
        has_colorbar: bool = "False",
        reduce_matrix="",
    ):
        """longitudinal profile XY at a given z value

        Args:
            z0 (float): value of z for interpolation
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase', ' 'field', 'real_field', 'contour'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
            filename (str): if not '' stores drawing in file,
            cut_value (float): if provided, maximum value to show
            has_colorbar (bool): if True draws the colorbar
            reduce_matrix ()
        """

        ufield = self.to_Vector_field_XY(z0=z0)
        ufield.draw(
            kind=kind,
            logarithm=logarithm,
            normalize=normalize,
            title=title,
            filename=filename,
            cut_value=cut_value,
            has_colorbar=has_colorbar,
            reduce_matrix=reduce_matrix,
        )

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw_XZ(
        self,
        kind: Draw_Vector_XZ_Options = "intensity",
        y0: float = 0 * mm,
        logarithm: float = 0,
        normalize: bool = False,
        draw_borders: bool = False,
        filename: str = "",
        **kwargs,
    ):
        """Longitudinal profile XZ at a given x0 value.

        Args:
            y0 (float): value of y for interpolation
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'intensity', 'area'
            draw_borders (bool): check
            filename (str): filename to save
        """

        plt.figure()
        ufield = self.to_Vector_field_XZ(y0=y0)
        h1 = ufield.draw(kind, logarithm, normalize, draw_borders, filename, **kwargs)

        return h1

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw_YZ(
        self,
        kind: Draw_Vector_XZ_Options = "intensity",
        x0: float = 0 * mm,
        logarithm: float = 0,
        normalize: bool = False,
        draw_borders: bool = False,
        filename: str = "",
        **kwargs,
    ):
        """Longitudinal profile XZ at a given x0 value.

        Args:
            x0 (float): value of x0 for interpolation
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'intensity', 'area'
            draw_borders (bool): check
            filename (str): filename to save
        """

        plt.figure()
        ufield = self.to_Vector_field_YZ(x0=x0)
        h1 = ufield.draw(kind, logarithm, normalize, draw_borders, filename, **kwargs)

        return h1


def _propagate_in_layer(Ex, Ey, n, k0, kx, ky, dz, damping=1.0):
    """Propagates the transverse field a distance dz in the index n(x, y) of the plane (WPM, without interfaces)."""
    Exk = fftshift(fft2(Ex)) * damping
    Eyk = fftshift(fft2(Ey)) * damping
    KX, KY = np.meshgrid(kx, ky)
    K_perp2 = KX**2 + KY**2
    Ex_final = np.zeros_like(Ex, dtype=complex)
    Ey_final = np.zeros_like(Ex, dtype=complex)
    for n_r in np.unique(n):
        propagator = np.exp(1j * np.sqrt(complex(n_r * k0) ** 2 - K_perp2) * dz)
        mask = n == n_r
        Ex_final = Ex_final + mask * ifft2(ifftshift(Exk * propagator))
        Ey_final = Ey_final + mask * ifft2(ifftshift(Eyk * propagator))
    return Ex_final, Ey_final


def BWPM_kernel_simple(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, propagate: bool = False):
    """Field reflected backwards at the interface between two homogeneous media n1 -> n2 (Wende 2023, eqs. 8-9).

    The 2x2 reflection matrix is -r_TM u u^T + r_TE v v^T, with u the unit vector along k_perp (TM) and v
    perpendicular to it (TE): it couples Ex and Ey when kx and ky are not 0.

    Args:
        Ex (np.array): field Ex arriving at the interface
        Ey (np.array): field Ey arriving at the interface
        n1 (float): refractive index of the first medium
        n2 (float): refractive index of the second medium
        k0 (float): wavenumber
        kx (np.array): transversal wavenumber
        ky (np.array): transversal wavenumber
        wavelength (float): wavelength
        dz (float): increment in distances: z[1]-z[0]
        propagate (bool): if True, the reflected field is propagated by dz backwards in the first medium

    Returns:
        (Ex, Ey): transverse reflected field (Ez and H are computed in the next pass).
    """
    Exk = fftshift(fft2(Ex))
    Eyk = fftshift(fft2(Ey))

    KX, KY = np.meshgrid(kx, ky)
    K_perp2 = KX**2 + KY**2
    K_perp = np.sqrt(K_perp2)

    kz_r = np.sqrt(complex(n1 * k0) ** 2 - K_perp2)
    kz_s = np.sqrt(complex(n2 * k0) ** 2 - K_perp2)
    grazing = (kz_r == 0) | (kz_s == 0)  # no flux along z: removed (B91)

    with np.errstate(invalid="ignore", divide="ignore"):
        _, _, r_TM, r_TE = fresnel_equations_kx(K_perp, wavelength, n1, n2, [0, 0, 1, 1], has_draw=False)
    r_TM = np.asarray(r_TM, dtype=np.complex128)
    r_TE = np.asarray(r_TE, dtype=np.complex128)

    # unit vector along k_perp; at k_perp = 0, r_TM = -r_TE and any direction gives the same matrix
    is_zero = K_perp2 == 0
    K_perp_safe = np.where(is_zero, 1, K_perp)
    ux = np.where(is_zero, 1, KX / K_perp_safe)
    uy = np.where(is_zero, 0, KY / K_perp_safe)

    R00 = -r_TM * ux**2 + r_TE * uy**2
    R01 = -(r_TM + r_TE) * ux * uy
    R11 = -r_TM * uy**2 + r_TE * ux**2

    ex0 = np.where(grazing, 0, R00 * Exk + R01 * Eyk)
    ey0 = np.where(grazing, 0, R01 * Exk + R11 * Eyk)
    if propagate:  # the reflected wave one step dz away from the interface, in the first medium
        ex0 = ex0 * np.exp(1j * kz_r * dz)
        ey0 = ey0 * np.exp(1j * kz_r * dz)

    return ifft2(ifftshift(ex0)), ifft2(ifftshift(ey0))


def BWPM_schmidt_kernel(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, propagate: bool = False):
    """Field reflected backwards at the plane, for indexes n1(x, y) -> n2(x, y) (Schmidt 2016: one kernel for
    each pair of indexes, applied where it is).

    Args: as BWPM_kernel_simple, with n1 and n2 arrays.

    Returns:
        (Ex, Ey): transverse reflected field.
    """
    Ex_final = np.zeros_like(Ex, dtype=complex)
    Ey_final = np.zeros_like(Ex, dtype=complex)
    for n_r in np.unique(n1):
        for n_s in np.unique(n2):
            if n_r == n_s:
                continue  # no reflection
            mask = np.logical_and(n1 == n_r, n2 == n_s)
            if not mask.any():
                continue
            ex, ey = BWPM_kernel_simple(Ex, Ey, n_r, n_s, k0, kx, ky, wavelength, dz, propagate)
            Ex_final = Ex_final + mask * ex
            Ey_final = Ey_final + mask * ey
    return Ex_final, Ey_final


def FP_WPM_schmidt_kernel(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, damping=1.0):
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

    Returns:
        E  list(Ex, Ey, Ez): Field E(z+dz) at at distance dz from the incident field.
        H  list(Hx, Hy, Hz): Field H(z+dz) at at distance dz from the incident field.

    References:

        1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

        2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.
    """
    Nr = np.unique(n1)
    Ns = np.unique(n2)

    Ex_final = np.zeros_like(Ex, dtype=complex)
    Ey_final = np.zeros_like(Ex, dtype=complex)
    Ez_final = np.zeros_like(Ex, dtype=complex)

    Hx_final = np.zeros_like(Ex, dtype=complex)
    Hy_final = np.zeros_like(Ex, dtype=complex)
    Hz_final = np.zeros_like(Ex, dtype=complex)

    for r, n_r in enumerate(Nr):
        for s, n_s in enumerate(Ns):
            Imz = np.array(np.logical_and(n1 == n_r, n2 == n_s))
            E, H = FP_PWD_kernel_simple(Ex, Ey, n_r, n_s, k0, kx, ky, wavelength, dz, damping)

            Ex_final = Ex_final + Imz * E[0]
            Ey_final = Ey_final + Imz * E[1]
            Ez_final = Ez_final + Imz * E[2]
            Hx_final = Hx_final + Imz * H[0]
            Hy_final = Hy_final + Imz * H[1]
            Hz_final = Hz_final + Imz * H[2]
    return (Ex_final, Ey_final, Ez_final), (Hx_final, Hy_final, Hz_final)


def FP_PWD_kernel_simple(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, damping=1.0):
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

    Returns:
        E  list(Ex, Ey, Ez): Field E(z+dz) at at distance dz from the incident field.
        H  list(Ex, Ey, Ez): Field H(z+dz) at at distance dz from the incident field.

    """

    # amplitude of waveplanes
    Exk = fftshift(fft2(Ex))
    Eyk = fftshift(fft2(Ey))

    kr = n1 * k0  # first layer
    ks = n2 * k0  # second layer

    KX, KY = np.meshgrid(kx, ky)
    Kperp2 = KX**2 + KY**2
    Kperp = np.sqrt(Kperp2)

    kz_r = np.sqrt(kr**2 - Kperp2)  # first layer
    kz_s = np.sqrt(ks**2 - Kperp2)  # second layer

    # a grazing plane wave (kz = 0, k_perp = n k0, e.g. a window of a whole number of wavelengths) carries
    # no flux along z: it is removed, instead of 0/0 and x/0, which the FFT spreads to the whole plane. B91
    grazing = (kz_r == 0) | (kz_s == 0)
    kz_r = np.where(grazing, 1, kz_r)
    kz_s = np.where(grazing, 1, kz_s)

    P = np.exp(1j * kz_s * dz) * damping
    # Gamma / (kr ks) of Wende 2022 (eqs. 5-7), with Gamma = kz_s kr**2 / kz_r
    a = kr * kz_s / (ks * kz_r)

    # Fresnel coefficients for the angle of each plane wave, given by k_perp (not kx). B66
    with np.errstate(invalid="ignore", divide="ignore"):  # 0/0 only for the grazing wave, removed (B91)
        t_TM, t_TE, _, _ = fresnel_equations_kx(Kperp, wavelength, n1, n2, [1, 1, 0, 0], has_draw=False)

    # Unit vector along k_perp. At k_perp = 0 any direction gives the same matrix, since there
    # t_TM a = t_TE (normal incidence): the mean component is propagated, not deleted. B65
    is_zero = Kperp2 == 0
    Kperp_safe = np.where(is_zero, 1, Kperp)
    ux = np.where(is_zero, 1, KX / Kperp_safe)
    uy = np.where(is_zero, 0, KY / Kperp_safe)

    # Transmission matrix of Wende 2022 (eqs. 5-7) in terms of the unit vector
    T00 = P * (t_TM * a * ux**2 + t_TE * uy**2)
    T01 = P * ux * uy * (t_TM * a - t_TE)
    T10 = T01
    T11 = P * (t_TM * a * uy**2 + t_TE * ux**2)

    ex0 = np.where(grazing, 0, T00 * Exk + T01 * Eyk)
    ey0 = np.where(grazing, 0, T10 * Exk + T11 * Eyk)
    ez0 = -(KX * ex0 + KY * ey0) / (kz_s)

    # thesis Fertig 2011 (3.40) pág 66 I do not feel confident yet
    # H = k x E / (k0 Z0), with Ez = -(kx Ex + ky Ey) / kz_s (Fertig 2010, eq. 27). B64
    TM00 = -KX * KY
    TM01 = -(KY * KY + kz_s**2)
    TM10 = +(KX * KX + kz_s**2)
    TM11 = +KX * KY
    TM20 = -KY * kz_s
    TM21 = +KX * kz_s

    Z0 = np.sqrt(mu_0 / epsilon_0)  # ohms (impedance of free space)
    H_factor = n2 / (ks * kz_s * Z0)

    hx0 = (TM00 * ex0 + TM01 * ey0) * H_factor
    hy0 = (TM10 * ex0 + TM11 * ey0) * H_factor
    hz0 = (TM20 * ex0 + TM21 * ey0) * H_factor

    Ex_final = ifft2(ifftshift(ex0))
    Ey_final = ifft2(ifftshift(ey0))
    Ez_final = ifft2(ifftshift(ez0))

    Hx_final = ifft2(ifftshift(hx0))
    Hy_final = ifft2(ifftshift(hy0))
    Hz_final = ifft2(ifftshift(hz0))

    return (Ex_final, Ey_final, Ez_final), (Hx_final, Hy_final, Hz_final)


def _compute1Elipse__(x0: float, y0: float, A: float, B: float, theta: float, amplification: float = 1):
    """computes polarization ellipse for drawing.

    Args:
        x0 (float): position x of ellipse
        y0 (float): position y of ellipse
        A (float): axis 1 of ellipse
        B (float): axis 2 of ellipse
        theta (float): angle of ellipse
        amplification (float): increase of size of ellipse
    """
    # esto es para verlo más grande
    A = A * amplification
    B = B * amplification

    fi = np.linspace(0, 2 * np.pi, 64)
    cf = np.cos(fi - theta)
    sf = np.sin(fi - theta)

    r = 1 / np.sqrt(np.abs(cf / (A + eps) ** 2 + sf**2 / (B + eps) ** 2))

    x = r * np.cos(fi) + x0
    y = r * np.sin(fi) + y0

    return x, y
