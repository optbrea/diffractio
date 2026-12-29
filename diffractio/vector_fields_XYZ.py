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

Lengths are in micrometres (um = 1). Ex, ..., Hz, n, X, Y and Z have shape (len(z), len(y), len(x)): Ex[k, j,
i] is the field at (x[i], y[j], z[k]). Ex[k] is the plane z[k], as the Ex of a Vector_field_XY, and Ex[:, j, :]
is the Ex of a Vector_field_XZ (axes (z, x)). Before version 2.0 the axes were (y, x, z): the files saved by those
versions are converted when they are loaded.

Main attributes:

    * x, y, z (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * n (numpy.array): refractive index.
    * Ex, Ey, Ez (numpy.array): components of the electric field.
    * Hx, Hy, Hz (numpy.array): components of the magnetic field (after propagation).
    * Ex0, Ey0, Ez0 (numpy.array): incident field, at the first z.
    * X, Y, Z (numpy.array): positions of each point, read-only views without memory (utils_math.grid_XYZ).
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``normalize``, ``refractive_index_from_scalarXYZ``,
      ``get``, ``size``, ``save_data``, ``load_data``
    * Propagation: ``incident_field``, ``FPWPM``, ``BWPM``, ``to_rays``
    * Cuts: ``to_Vector_field_XY``, ``to_Vector_field_XZ``, ``to_Vector_field_YZ``, ``to_Vector_field_Z``
    * Parameters: ``intensity``, ``encircled_energy``, ``radius_encircled_energy``, ``degree_of_paraxiality``
    * Drawing: ``draw_XY``, ``draw_XZ``, ``draw_YZ``

Functions of the module: ``FPWPM_schmidt_kernel``, ``FP_PWD_kernel_simple``, ``BWPM_kernel_simple``,
``BWPM_schmidt_kernel``.
"""

import copy
import time
import warnings
from typing import get_args

from py_pol.jones_vector import Jones_vector
from scipy.constants import c as speed_of_light
from scipy.constants import epsilon_0, mu_0

from .__init__ import degrees, mm, np, plt
from .backend import get_backend
from .config import (
    CONF_DRAWING,
    Draw_pyvista_Options,
    Draw_Vector_XY_Options,
    Draw_Vector_XYZ_Options,
    Draw_Vector_XZ_Options,
    Jupyter_backend_Options,
    bool_raise_exception,
    get_vector_options,
)
from .scalar_fields_X import Scalar_field_X
from .scalar_fields_XY import Scalar_field_XY
from .scalar_fields_XYZ import Scalar_field_XYZ, _duplicate_XYZ
from .scalar_fields_XZ import Scalar_field_XZ
from .scalar_masks_XY import Scalar_mask_XY
from .scalar_masks_XYZ import Scalar_mask_XYZ
from .utils_common import (
    check_none,
    get_date,
    get_instance_size_MB,
    get_vector,
    import_optional,
    is_empty,
    vector_to_scalar_fields,
)
from .utils_drawing import normalize_draw, reduce_matrix_size
from .utils_math import (
    WPM_damping,
    absorbing_edges_option,
    extend_field,
    grid_XYZ,
    get_k,
    is_grazing,
    nearest,
    outside_padding,
    padded_coordinates,
    planes_with_edges,
    uniform_step,
    warn_WPM_sampling,
)
from .utils_optics import encircled_energy as _encircled_energy
from .utils_optics import fresnel_equations_kx, normalize_field
from .utils_optics import radius_encircled_energy as _radius_encircled_energy
from .utils_rays import Rays, rays_from_plane
from .utils_save import load_into, save_object
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt
from .vector_fields_XY import Vector_field_XY
from .vector_fields_XZ import (
    _gmres_of_reflections,
    _poynting_flux,
    _series_of_reflections,
    _warn_WPM_flux,
    schmidt_kernel,
    wpm_planes,
)
from .vector_masks_XY import Vector_mask_XY


# kinds of Vector_field_XYZ.draw with several panels
PANEL_KINDS = ("intensities", "E", "H", "EH", "stokes", "poynting_vector", "poynting_vector_averaged", "current")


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
        self.X, self.Y, self.Z = grid_XYZ(self.x, self.y, self.z)

        self.Ex = np.zeros(self.X.shape, dtype=complex)
        self.Ey = np.zeros(self.X.shape, dtype=complex)
        self.Ez = np.zeros(self.X.shape, dtype=complex)
        self.Hx = None
        self.Hy = None
        self.Hz = None

        self.n = n_background * np.ones(self.X.shape, dtype=complex)

        # incident field at the first plane: zero until incident_field(E0) (B188)
        self.Ex0 = np.zeros(self.X.shape[1:], dtype=complex)
        self.Ey0 = np.zeros(self.X.shape[1:], dtype=complex)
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
            f"{self.type}\n - x:  {self.x.shape},   y:  {self.y.shape},  z:  {self.z.shape},   Ex:  {self.Ex.shape}"
        )

        print(
            f" - xmin:       {self.x[0]:2.2f} um,  xmax:      {self.x[-1]:2.2f} um,  Dx:   {self.x[1] - self.x[0]:2.2f} um"
        )
        print(
            f" - ymin:       {self.y[0]:2.2f} um,  ymay:      {self.y[-1]:2.2f} um,  Dy:   {self.y[1] - self.y[0]:2.2f} um"
        )
        print(
            f" - zmin:       {self.z[0]:2.2f} um,  zmaz:      {self.z[-1]:2.2f} um,  Dz:   {self.z[1] - self.z[0]:2.2f} um"
        )
        print(f" - Imin:       {Imin:2.2f},     Imax:      {Imax:2.2f}")

        print(f" - wavelength: {self.wavelength:2.2f} um")
        print(f" - date:       {self.date}")
        if self.info != "":
            print(f" - info:       {self.info}")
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

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the Vector_field_XYZ in a file .npz, .mat or .h5 (chosen by the extension).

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
        """Loads in this Vector_field_XYZ a file written by save_data (.npz, .mat or .h5).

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
        new_field = _duplicate_XYZ(self)
        if clear is True:
            new_field.clear_field()
        return new_field

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def degree_of_paraxiality(self, kind: str = "flux") -> NDArrayFloat:
        """Degree of paraxiality at each plane z, from E and H.

        - kind='flux' (El Gawhary and Severini 2008): P(z) = int Sz / int (c/n) <u>, the mean cosine of the
          plane waves weighted with their energy.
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
            return Sz.sum(axis=(1, 2)) / (speed_of_light / np.real(self.n) * U).sum(axis=(1, 2))

        epsilon = epsilon_0 * np.real(self.n**2)
        E_t2 = np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2
        H_t2 = np.abs(self.Hx) ** 2 + np.abs(self.Hy) ** 2
        W_t = epsilon * E_t2 + mu_0 * H_t2
        W_z = epsilon * np.abs(self.Ez) ** 2 + mu_0 * np.abs(self.Hz) ** 2
        W_t, W_z = W_t.sum(axis=(1, 2)), W_z.sum(axis=(1, 2))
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
            radii_j, energy = _encircled_energy(intensity[j], self.x, self.y, radii, r0, power, shape)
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
                _radius_encircled_energy(intensity[j], self.x, self.y, fractions, r0, power, shape)
                for j in range(len(self.z))
            ]
        )

    def get(self, kind: get_vector_options, mode: str = "modulus", is_matrix: bool = True, **kwargs):
        """Takes the vector field and gives the magnitude requested.

        Args:
            kind (str): 'E', 'H', 'EH', 'fields', 'intensity', 'intensities', 'phases', 'poynting_vector',
                        'poynting_vector_averaged', 'poynting_total', 'energy_density', 'irradiance',
                        'current' (Jx, Jy, Jz: current in the objects, A/m^2), 'current_total' (its modulus),
                        'absorption' (power absorbed in each point, W/m^3),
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

            self.Ex[0] = self.Ex[0] + E0.Ex
            self.Ey[0] = self.Ey[0] + E0.Ey
        else:  # a source at z0 does not remove the incident field at the first plane (B188), as in XZ
            iz, _, _ = nearest(self.z, z0)
            self.Ex[iz] = self.Ex[iz] + E0.Ex
            self.Ey[iz] = self.Ey[iz] + E0.Ey
            # FPWPM and BWPM start from these sources (B71)
            if getattr(self, "E_sources", None) is None or self.E_sources[0].shape != self.Ex.shape:
                self.E_sources = (np.zeros_like(self.Ex), np.zeros_like(self.Ey))
            self.E_sources[0][iz] = self.E_sources[0][iz] + E0.Ex
            self.E_sources[1][iz] = self.E_sources[1][iz] + E0.Ey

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

    def _propagate_outside(self, method: str, matrix: bool, **kwargs):
        """Internal: absorbing_edges='outside'. The window is extended in x and y (OUTSIDE_FACTOR), with the
        refractive index of its edges (an object that reaches the edge continues), the incident field continues
        (extend_field: a plane wave that fills the window is not cut by its edges), the sources are zero in the
        added part, the light is propagated with the absorbing mask, which falls in the added part, and the
        fields are cut to the window."""
        pad_x, pad_y = outside_padding(len(self.x)), outside_padding(len(self.y))
        window = (slice(None), slice(pad_y, pad_y + len(self.y)), slice(pad_x, pad_x + len(self.x)))
        widths = ((0, 0), (pad_y, pad_y), (pad_x, pad_x))  # arrays (z, y, x)

        big = Vector_field_XYZ(
            x=padded_coordinates(self.x, pad_x),
            y=padded_coordinates(self.y, pad_y),
            z=self.z,
            wavelength=self.wavelength,
            n_background=self.n_background,
        )
        big.n = np.pad(self.n, widths, mode="edge")
        big.Ex0 = None if self.Ex0 is None else extend_field(self.Ex0, (pad_y, pad_x))
        big.Ey0 = None if self.Ey0 is None else extend_field(self.Ey0, (pad_y, pad_x))
        sources = getattr(self, "E_sources", None)
        if sources is not None:
            big.E_sources = tuple(np.pad(source, widths) for source in sources)

        output = getattr(big, method)(absorbing_edges=True, matrix=False, **kwargs)
        for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            setattr(self, name, getattr(big, name)[window])
        if hasattr(big, "BWPM_iterations"):
            self.BWPM_iterations = big.BWPM_iterations

        if matrix is True:
            return (self.Ex, self.Ey, self.Ez), (self.Hx, self.Hy, self.Hz)
        if output is big:  # FPWPM returns the field itself
            return self
        if isinstance(output, Vector_field_XYZ):  # BWPM: the field propagated backwards
            back = self.duplicate(clear=True)
            for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
                setattr(back, name, getattr(output, name)[window])
            return back
        return output

    def _restart_from_sources(self):
        """Internal: before FPWPM and BWPM, Ex and Ey only have the sources placed with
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

    def _incident_planes(self):
        """Internal: incident field (Ex0, Ey0) at the first plane; zero if it is None (B188: None at a plane of a
        complex array is NaN, which filled the whole field)."""
        zero = np.zeros_like(self.Ex[0])
        return tuple(zero if e is None else e for e in (self.Ex0, self.Ey0))

    def FPWPM(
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
        Fast Polarized Wave Propagation Method (FPWPM): propagation along z of the electric and magnetic fields
        through the refractive index n, including polarization (Wende 2022).

        At each step dz, the field of a plane is decomposed into plane waves (FFT). For each pair of refractive
        indexes (n_r, n_s) found at the same pixel of this plane and the next one, the plane waves are transmitted
        from n_r to n_s with the Fresnel coefficients (TE and TM) and propagated a distance dz in n_s. The result
        is kept only at the pixels with that pair of indexes. Ez and H are obtained from Ex and Ey.

        The time grows with the number of different pairs of indexes: it is fast with a few homogeneous materials,
        and slow when the index varies continuously. The reflected light is not computed: use BWPM for it.


        Args:
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index continues
                at the edges, the absorbing mask is in the added part, and the result is cut back to the
                window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.2).
            pow_edge (float): If absorbing_edges, power of the supergaussian.
            matrix (bool): If True, also returns the fields, as (Ex, Ey, Ez), (Hx, Hy, Hz).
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

            1. M. Wende et al., “Fast algorithm for the simulation of 3D-printed microoptics based on the vector wave propagation method,” Opt. Express, vol. 30, no. 22, pp. 40161-40173, 2022. https://doi.org/10.1364/OE.469178

            2. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

            3. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.

        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        if isinstance(absorbing_edges, str) and absorbing_edges == "outside":
            return self._propagate_outside(
                "FPWPM", matrix, pow_edge=pow_edge, verbose=verbose, kappa=kappa, device=device, num_planes=num_planes
            )
        dz = uniform_step(self.z, "FPWPM")
        warn_WPM_sampling(self.n, self.wavelength, dz, axis_z=0, method="FPWPM", verbose=verbose)
        t1 = time.time_ns()
        self._restart_from_sources()
        self.Ex[0], self.Ey[0] = self._incident_planes()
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
            print(f"Time = {(t2 - t1) / 1e9:2.2f} s, time/loop = {(t2 - t1) / len(self.z) / 1e6:2.4} ms")

        if not has_sources:  # sources inside add power
            _warn_WPM_flux((self.Ex, self.Ey), (self.Hx, self.Hy), self.n, 0, "FPWPM")

        if matrix is True:
            return (self.Ex, self.Ey, self.Ez), (self.Hx, self.Hy, self.Hz)

        return self

    def FP_WPM(self, *args, **kwargs):
        """Deprecated: use FPWPM. It will be removed in version 2.2."""
        warnings.warn(
            "Vector_field_XYZ.FP_WPM is deprecated and will be removed in diffractio 2.2: use FPWPM",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.FPWPM(*args, **kwargs)

    def _edge_filters(self, absorbing_edges, pow_edge: int):
        """Internal: for each plane z, 0 (no filter) or 1 (absorbing edges), and the supergaussian filter in x, y."""
        has_filter = planes_with_edges(absorbing_edges, self.z)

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
        device: str | None = None,
        num_planes: int | None = None,
    ):
        """Internal: one pass of FPWPM through the index n, from the sources Ex, Ey (arrays (z, y, x)), which are
        modified, in the device. As Vector_field_XZ._wpm_pass (see wpm_planes): each plane z[j] has the field at
        the left of its interface.

        If store_fields is False, Ez and H are not kept (to save memory in the round trips).

        Returns:
            (Ex, Ey, Ez), (Hx, Hy, Hz), (Ex_reflected, Ey_reflected) or None. Ez and H are None if not stored.
        """
        bk = get_backend(device)
        k0 = 2 * np.pi / self.wavelength
        dz = uniform_step(self.z, "WPM")
        kx = bk.asarray(get_k(self.x, flavour="+"))
        ky = bk.asarray(get_k(self.y, flavour="+"))
        KX, KY = bk.xp.meshgrid(kx, ky)
        K_perp = bk.xp.sqrt(KX**2 + KY**2)
        wavelength = self.wavelength

        cache = {}  # coefficients of each pair of indexes, computed once

        def transmit(Ex, Ey, n1, n2, dz, damping):
            num_outputs = 6 if store_fields else 2
            return FPWPM_schmidt_kernel(
                Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, damping, bk, cache=cache, num_outputs=num_outputs
            )

        def reflect_back(Ex, Ey, n1, n2, propagate):
            return BWPM_schmidt_kernel(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, propagate, bk, cache=cache)

        def propagate(Ex, Ey, n, damping):
            return _propagate_in_layer(Ex, Ey, n, k0, kx, ky, dz, damping, bk)

        def damping(n):
            return WPM_damping(K_perp, n, k0, dz, kappa, bk.xp)

        if store_fields:
            Ez, Hx, Hy, Hz = (np.zeros_like(Ex) for _ in range(4))
            fields = [Ez, Hx, Hy, Hz]
        else:
            Ez = Hx = Hy = Hz = fields = None
        reflected = (np.zeros_like(Ex), np.zeros_like(Ex)) if reflect else None
        planes = [Ex, Ey, n]  # the planes z along the first axis, as wpm_planes needs
        kernels = (transmit, reflect_back, propagate, damping, dz)
        reflected_planes = list(reflected) if reflect else None
        wpm_planes(
            *planes, has_filter, filter_function, kernels, bk, fields, reflected_planes, propagate_first, num_planes
        )

        return (Ex, Ey, Ez), (Hx, Hy, Hz), reflected

    @check_none("x", "y", "z", raise_exception=bool_raise_exception)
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
        """Bidirectional Wave Propagation Method (BWPM), with multiple reflections. As Vector_field_XZ.BWPM, with
        the 2x2 reflection matrix of Wende 2023 (eqs. 8-9), which couples Ex and Ey when ky is not 0.

        Memory: the round trips keep 4 complex arrays as large as the field (and gmres two more for each
        iteration, up to 30). The result keeps the forward and the backward fields.

        Args:
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. Defaults to True. With
                True the absorbing mask lies inside the window and the field near the edges is lost. 'outside':
                the window is extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index
                continues at the edges, the absorbing mask is in the added part, and the result is cut back to
                the window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.2).
            pow_edge (int, optional): Power of the supergaussian. Defaults to 80.
            matrix (bool, optional): If True returns ((Ex, Ey, Ez), (Hx, Hy, Hz)) of the whole field.
            num_iterations (int, optional): maximum number of round trips (forward and backward passes).
                1 (default): one reflection at each interface, without the reflections of the reflected waves: the transmitted light
                is that of FPWPM and R + T is not 1 (0.88 at a resonance of a slab n = 1.65). With more
                iterations flat interfaces (slabs, multilayers) are exact, while for curved ones (lenses, cylinders,
                spheres) the reflections of the reflections have approximate directions and may move the field away
                from the exact solution (see the example Diffraction and scattering shadows).
            tolerance (float, optional): the iterations stop before when a round trip changes nothing (relative).
            solver (str, optional): 'series' (Wende 2023) or 'gmres' (when many reflections add in phase).
            verbose (bool, optional): If True prints information. Defaults to False.
            kappa (float, optional): damping, in units of k0, of the plane waves close to the cut-off of the
                lowest refractive index, which removes a spurious mode of WPM in structures of high contrast
                narrower than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).
            device (str): "cpu", "gpu" or "gpu:N" (None: the default device, see diffractio.backend).
            num_planes (int): planes moved together to the device (None: as many as fit in its memory).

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
        dz = uniform_step(self.z, "BWPM")
        warn_WPM_sampling(self.n, self.wavelength, dz, axis_z=0, method="BWPM", verbose=verbose)

        t1 = time.time_ns()
        has_filter, filter_function = self._edge_filters(absorbing_edges, pow_edge)

        def flip(field):
            return np.flip(field, axis=0)

        def forward(sources, reflect=True, store_fields=False):
            """Forward pass: field and the waves reflected backwards at each interface."""
            Ex, Ey = sources[0].copy(), sources[1].copy()
            return self._wpm_pass(
                Ex, Ey, self.n, has_filter, filter_function, reflect, False, store_fields, kappa, device, num_planes
            )

        def backward(sources, reflect=True, store_fields=False):
            """Backward pass, as a forward pass in the mirror z -> -z (the sources Ex, Ey do not change).
            Returns the fields in the mirrored coordinates and the waves reflected forwards in the global ones."""
            Ex, Ey = flip(sources[0]).copy(), flip(sources[1]).copy()
            E, H, reflected = self._wpm_pass(
                Ex,
                Ey,
                flip(self.n),
                np.flip(has_filter),
                filter_function,
                reflect,
                True,
                store_fields,
                kappa,
                device,
                num_planes,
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
        self.Ex[0], self.Ey[0] = self._incident_planes()
        incident_sources = (self.Ex, self.Ey)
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
            dz = uniform_step(self.z, "WPM")
            n0, n1 = self.n[0], self.n[1]
            E1, H1 = FPWPM_schmidt_kernel(*self._incident_planes(), n0, n1, k0, kx, ky, self.wavelength, dz)
            reference = _poynting_flux(E1, H1, axis=(0, 1))
            fields = (self.Ex, self.Ey), (self.Hx, self.Hy)
            _warn_WPM_flux(*fields, self.n, 0, "BWPM", reference, check_energy=False)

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
        field_output.Ex = self.Ex[iz].copy()
        field_output.Ey = self.Ey[iz].copy()
        field_output.Ez = self.Ez[iz].copy()
        if self.Hx is not None:
            field_output.Hx = self.Hx[iz].copy()
            field_output.Hy = self.Hy[iz].copy()
            field_output.Hz = self.Hz[iz].copy()
        else:
            field_output.Hx = None
            field_output.Hy = None
            field_output.Hz = None
        field_output.n = self.n[iz].copy()

        return field_output

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def to_rays(
        self,
        z0: float | None = None,
        num_rays: int | tuple[int, int] = 400,
        seeds: str = "power",
        window: float | None = None,
    ) -> Rays:
        """Rays at a plane z, to continue the propagation with geometrical methods (ray tracing, GTD, UTD...).

        The direction of each ray is that of the time averaged Poynting vector. There is only one ray at each point,
        so the light has to be locally a plane wave: beams, light after a lens, far from the focus... Where several
        waves cross (interference, a focus, the orders of a grating before they separate) the direction is only an
        average: Rays.spread is then large, and a warning is given above 15 degrees (it may not be reached at a focus
        of small aperture). H is needed: use FPWPM or BWPM before.

        Args:
            z0 (float | None): position of the plane. None: the last one. The medium after it is taken as homogeneous.
            num_rays (int or (int, int)): number of rays, or number in x and in y.
            seeds (str): 'power': the same power in each ray, so they are closer where there is more light;
                'uniform': equally spaced, where the flux is larger than 0.1 % of its maximum.
            window (float | None): size (standard deviation, um) of the region around each ray where the direction,
                its curvature and the spread are obtained, by a linear fit weighted with the energy. A larger window
                detects waves that cross with small angles, and removes the ripples of diffraction and of the
                staircase of the surfaces, with less resolution. None: two wavelengths. 0: the neighbouring pixels.

        Returns:
            Rays: position, direction, power, irradiance, jones (polarization and phase), curvature, spread, n. See
            utils_rays.Rays: propagate, save_data, draw...
        """
        if self.Hx is None or self.Ez is None:
            raise ValueError("to_rays needs the fields E and H: use FPWPM or BWPM before")
        iz = len(self.z) - 1 if z0 is None else nearest(self.z, z0)[0]
        E = self.Ex[iz], self.Ey[iz], self.Ez[iz]
        H = self.Hx[iz], self.Hy[iz], self.Hz[iz]
        return rays_from_plane(
            E, H, self.n[iz], self.x, self.y, self.z[iz], self.wavelength, num_rays, seeds, window
        )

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
        field_output.Ex = self.Ex[:, iy, :].copy()
        field_output.Ey = self.Ey[:, iy, :].copy()
        field_output.Ez = self.Ez[:, iy, :].copy()
        if self.Hx is not None:
            field_output.Hx = self.Hx[:, iy, :].copy()
            field_output.Hy = self.Hy[:, iy, :].copy()
            field_output.Hz = self.Hz[:, iy, :].copy()

        if self.n is not None:
            field_output.n = self.n[:, iy, :].copy()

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
        field_output.Ex = self.Ex[:, :, ix].copy()
        field_output.Ey = self.Ey[:, :, ix].copy()
        field_output.Ez = self.Ez[:, :, ix].copy()
        if self.Hx is not None:
            field_output.Hx = self.Hx[:, :, ix].copy()
            field_output.Hy = self.Hy[:, :, ix].copy()
            field_output.Hz = self.Hz[:, :, ix].copy()

        if self.n is not None:
            field_output.n = self.n[:, :, ix].copy()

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

        Ex = self.Ex[:, iy, ix]
        Ey = self.Ey[:, iy, ix]
        Ez = self.Ez[:, iy, ix]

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
                plt.xlabel(r"z ($\mu$m)")
                plt.xlim(left=self.z[0], right=self.z[-1])

            plt.ylabel(kind)

        return (field_x, field_y, field_z)

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw_XY(
        self,
        z0: float,
        kind: Draw_Vector_XY_Options = "intensity",
        logarithm: float = 0,
        normalize: bool = False,
        filename: str = "",
        **kwargs,
    ):
        """Transversal profile XY at a given z value.

        Args:
            z0 (float): value of z for interpolation
            kind (str): type of drawing, as in Vector_field_XY.draw: 'intensity', 'intensities', 'phases',
                'fields', 'EH', 'stokes', 'ellipses'...
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            filename (str): if not '' stores drawing in file
            **kwargs: options of Vector_field_XY.draw
        """

        ufield = self.to_Vector_field_XY(z0=z0)
        # by name: the order of the arguments of Vector_field_XY.draw is different (B124)
        return ufield.draw(
            kind=kind, logarithm=logarithm, normalize=normalize, filename=filename, **kwargs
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
        """Longitudinal profile XZ at a given y0 value.

        Args:
            kind (str): type of drawing, as in Vector_field_XZ.draw
            y0 (float): value of y for interpolation
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            draw_borders (bool): If True, draws the borders of the structure
            filename (str): if not '' stores drawing in file
            **kwargs: options of Vector_field_XZ.draw
        """

        ufield = self.to_Vector_field_XZ(y0=y0)
        # by name: the order of the arguments of Vector_field_XZ.draw is different (B123)
        h1 = ufield.draw(
            kind=kind, logarithm=logarithm, normalize=normalize, draw_borders=draw_borders, filename=filename, **kwargs
        )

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
        """Longitudinal profile YZ at a given x0 value.

        Args:
            kind (str): type of drawing, as in Vector_field_XZ.draw
            x0 (float): value of x for interpolation
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            draw_borders (bool): If True, draws the borders of the structure
            filename (str): if not '' stores drawing in file
            **kwargs: options of Vector_field_XZ.draw
        """

        ufield = self.to_Vector_field_YZ(x0=x0)
        # by name: the order of the arguments of Vector_field_XZ.draw is different (B123)
        h1 = ufield.draw(
            kind=kind, logarithm=logarithm, normalize=normalize, draw_borders=draw_borders, filename=filename, **kwargs
        )

        return h1

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: Draw_Vector_XYZ_Options = "intensity",
        drawing: Draw_pyvista_Options = "volume",
        has_grid: bool = False,
        filename: str = "",
        logarithm: float = 0.0,
        jupyter_backend: Jupyter_backend_Options | None = None,
        **kwargs,
    ):
        """3D drawing of a magnitude of the electromagnetic field with pyvista.

        The magnitude is drawn with the 3D drawings of Scalar_field_XYZ.draw (volume, slices, projections,
        sliders...), normalized to its maximum. The 2D profiles are draw_XY, draw_XZ and draw_YZ.

        Args:
            kind (str, optional): magnitude to draw:
                'intensity': ``|Ex|^2`` + ``|Ey|^2`` + ``|Ez|^2``,
                'intensity_x', 'intensity_y', 'intensity_z': ``|Ex|^2``, ``|Ey|^2``, ``|Ez|^2``,
                'intensities': ``|Ex|^2``, ``|Ey|^2`` and ``|Ez|^2`` in three panels, with their common maximum (a weak
                component is drawn weak) and the cameras linked; only drawing 'slices' or 'volume',
                'E': real part of Ex, Ey and Ez in three panels, with sign (colormap cmap_signed) and the cameras linked,
                divided by their common maximum; only drawing 'slices' or 'volume'. The field oscillates with the
                wavelength: x, y and z need several points per wavelength,
                'H': the same with Hx, Hy and Hz (needs H),
                'EH': as 'E', and Hx, Hy and Hz below (needs H). E and H are divided each one by its maximum,
                'stokes': Stokes parameters of the transverse field (Ex, Ey), S0, S1, S2 and S3, in four panels,
                divided by the maximum of S0 (S1, S2, S3 with sign, colormap cmap_signed, 'seismic'); only drawing
                'slices' or 'volume',
                'poynting_vector_averaged': Sx, Sy and Sz, components of the time average of the Poynting vector,
                1/2 Re(E x H*), in three panels, with sign (colormap cmap_signed), divided by their common maximum;
                only drawing 'slices' or 'volume' (needs H). Its arrows and streamlines are drawn with draw_poynting,
                'poynting_vector': the same with the instantaneous Poynting vector at t = 0, Re(E) x Re(H). It
                oscillates with half of the wavelength: x, y and z need several points in each oscillation,
                'poynting_total': modulus of the time average of the Poynting vector, the same as 'irradiance',
                'energy_density': time average of the energy density, 1/4 (eps0 Re(n^2) ``|E|^2`` + mu0 ``|H|^2``)
                (needs H),
                'irradiance': modulus of the time average of the Poynting vector, ``|1/2 Re(E x H*)|`` (needs H),
                'current': Jx, Jy and Jz, real part of the current in the objects, in three panels, with sign, divided
                by their common maximum; only drawing 'slices' or 'volume',
                'current_total': modulus of the current,
                'absorption': power absorbed by the materials in each point,
                'refractive_index': n.
                Defaults to 'intensity'.
            drawing (str, optional): 'volume', 'clip', 'slices', 'projections', 'slider', 'isovalue'.
                Defaults to 'volume'.
            has_grid (bool, optional): add grid. Defaults to False.
            filename (str, optional): saves images: html, png or svg. Defaults to ''.
            logarithm (float): decades of the logarithmic scale of the magnitude (see log_scale). Defaults to 0.
            jupyter_backend (str, optional): in a notebook, None: pyvista default; 'static': png; 'html':
                interactive, kept when the notebook is saved; 'trame': interactive, needs the kernel running;
                'window': separate vtk window. Defaults to None.
            **kwargs: options of Scalar_field_XYZ.draw (opacity, cmap, scale ('auto': the three axes with the same
                length, by default; 'scaled': real proportions; (sx, sy, sz)), slice_center, camera_position,
                sliders, draw_borders, colorbar (False: without colorbars)...). For the kinds with panels
                ('intensities', 'E', 'H', 'EH', 'stokes' and the Poynting vectors), layout: (rows, columns) of the
                panels, or a text as '2x2' or '4x1' with four panels, and '1x3' or '3x1' with three (default: all in a
                row, and (2, 3) in 'EH'), and sliders=True (drawing 'slices'): three sliders move the planes x, y and z in all the
                panels (jupyter_backend 'window' or 'trame').

        Returns:
            pyvista.Plotter

        Example:

        .. code-block:: python

            EM.FPWPM()
            EM.draw(kind="energy_density", drawing="projections", logarithm=2, draw_borders=True)
            EM.draw(kind="stokes", drawing="volume", logarithm=2, layout=(2, 2))
            EM.draw(kind="EH", drawing="slices", sliders=True, jupyter_backend="window")
        """
        import_optional("pyvista", "3d")
        from . import utils_drawing3D

        if kind in PANEL_KINDS:
            field = vector_to_scalar_fields(self, np.zeros(self.Ex.shape))  # coordinates and n of the panels
            if kind == "intensities":
                components = [np.abs(self.Ex) ** 2, np.abs(self.Ey) ** 2, np.abs(self.Ez) ** 2]
                titles, signed = ["Ix", "Iy", "Iz"], None
            elif kind in ("E", "H", "EH"):
                if "H" in kind and any(h is None for h in (self.Hx, self.Hy, self.Hz)):
                    raise ValueError(f"kind={kind!r} needs the magnetic field H, for example from FPWPM or BWPM")
                components, titles = [], []
                for name in kind:  # as in the XZ drawings: real part, and E and H with their own maximum
                    group = [np.real(getattr(self, name + axis)) for axis in "xyz"]
                    maximum = max(np.abs(component).max() for component in group) or 1.0
                    components += [component / maximum for component in group]
                    titles += [name + axis for axis in "xyz"]
                signed = [True] * len(components)
                if kind == "EH" and kwargs.get("layout") is None:
                    kwargs["layout"] = (2, 3)
            elif kind in ("poynting_vector", "poynting_vector_averaged"):
                components = list(self.get(kind))
                titles, signed = ["Sx", "Sy", "Sz"], [True] * 3
            elif kind == "current":
                components = [np.real(J_i) for J_i in self.get("current")]
                titles, signed = ["Jx", "Jy", "Jz"], [True] * 3
            else:
                components = list(self.get("stokes"))
                titles, signed = ["S0", "S1", "S2", "S3"], [False, True, True, True]
            return utils_drawing3D.draw_panels(
                field,
                components,
                titles,
                drawing,
                has_grid,
                filename,
                logarithm=logarithm,
                jupyter_backend=jupyter_backend,
                signed=signed,
                **kwargs,
            )

        field, scalar_kind = self._magnitude_as_scalar_field(kind)
        return utils_drawing3D.draw(
            field,
            scalar_kind,
            drawing,
            has_grid,
            filename,
            logarithm=logarithm,
            jupyter_backend=jupyter_backend,
            **kwargs,
        )

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw_poynting(
        self,
        drawing: str = "arrows",
        has_grid: bool = False,
        filename: str = "",
        logarithm: float = 0.0,
        jupyter_backend: Jupyter_backend_Options | None = None,
        **kwargs,
    ):
        """3D drawing with pyvista of the time averaged Poynting vector <S> = 1/2 Re(E x H*) (needs H), with arrows
        or streamlines colored by ``|<S>|`` / max, as the arrows of Vector_field_XZ.draw.

        Args:
            drawing (str, optional): 'arrows': one arrow every some pixels, where ``|<S>|`` is above
                percentage_intensity
                of its maximum in the plane z, of the same length (proportional=False) or proportional to ``|<S>|``;
                'streamlines': lines of the energy flow, tangent to <S>, from the plane z = seed_z (the first one).
                Defaults to 'arrows'.
            has_grid (bool, optional): add grid. Defaults to False.
            filename (str, optional): saves images: html, png or svg. Defaults to ''.
            logarithm (float): decades of the logarithmic scale of the color ``|<S>|``, and of the length of the arrows
                with proportional=True. Defaults to 0.
            jupyter_backend (str, optional): as in draw. Defaults to None.
            **kwargs: num_arrows (approximate number along x, y, z, (8, 8, 16)), size_arrow (0.8, in units of the
                separation), proportional (False); num_streamlines (100), seed_z (None), tube_radius (0.0015 of
                the diagonal); opacity (1 for arrows, 0.4 for streamlines), percentage_intensity (0.05), cmap ('plasma'), scale, camera_position, draw_borders,
                background_color, off_screen, show, window_size, title, colorbar. See utils_drawing3D.draw_vectors.

        Returns:
            pyvista.Plotter

        Example:

        .. code-block:: python

            EM.FPWPM()
            EM.draw_poynting(drawing="streamlines", num_streamlines=200, draw_borders=True)
        """
        if drawing not in ("arrows", "streamlines"):
            raise ValueError(f"draw_poynting: drawing must be 'arrows' or 'streamlines', not {drawing!r}")
        import_optional("pyvista", "3d")
        from . import utils_drawing3D

        vectors = self.get("poynting_vector_averaged")
        return utils_drawing3D.draw_vectors(
            self, vectors, drawing, has_grid, filename, logarithm=logarithm, jupyter_backend=jupyter_backend, **kwargs
        )

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw_ellipses(
        self,
        z0s: list | None = None,
        color: str = "intensity",
        has_grid: bool = False,
        filename: str = "",
        logarithm: float = 0.0,
        jupyter_backend: Jupyter_backend_Options | None = None,
        **kwargs,
    ):
        """3D drawing with pyvista of the polarization ellipses of E in some planes z, as the 2D drawing
        Vector_field_XY.draw('ellipses').

        At each point E(t) = Re(E exp(-i w t)) draws an ellipse, out of the plane XY when Ez is not 0 (transverse=True:
        only Ex, Ey). The ellipses are drawn one every some pixels where ``|E|^2`` is above percentage_intensity of its
        maximum in the plane, all of the same size, with a cone for the sense of rotation (none for linear
        polarization).

        Args:
            z0s (list | None, optional): positions z of the planes. None: 5 planes equally spaced. Defaults to None.
            color (str, optional): 'intensity': ``|E|^2`` / max (also in logarithmic scale); 'handedness': S3 /
                ``|E|^2``,
                between -1 and 1 (the sign of S3 of draw(kind='stokes'): < 0, (Ex, Ey) rotates counterclockwise seen
                from +z; 0: linear). Defaults to 'intensity'.
            has_grid (bool, optional): add grid. Defaults to False.
            filename (str, optional): saves images: html, png or svg. Defaults to ''.
            logarithm (float): decades of the logarithmic scale of the intensity. Defaults to 0.
            jupyter_backend (str, optional): as in draw. Defaults to None.
            **kwargs: num_ellipses (approximate number along x and y, (21, 21)), size_ellipse (0.8, largest semi-axis in
                units of half the separation), percentage_intensity (0.05), num_points (48), transverse (False),
                x_limits, y_limits (region of the ellipses and of the drawing, to see a small focus),
                line_width (None: 2 for 9 ellipses per side, down to 1.5 for 21 or more),
                size_cone (0.5 of the semi-axis; 0: no cones), cmap, scale, camera_position, draw_borders,
                background_color, off_screen, show, window_size, title, colorbar. See utils_drawing3D.draw_ellipses.

        Returns:
            pyvista.Plotter

        Example:

        .. code-block:: python

            EM.FPWPM()
            EM.draw_ellipses(z0s=[0, z_focus], color="handedness", num_ellipses=(11, 11))
        """
        if color not in ("intensity", "handedness"):
            raise ValueError(f"draw_ellipses: color must be 'intensity' or 'handedness', not {color!r}")
        import_optional("pyvista", "3d")
        from . import utils_drawing3D

        return utils_drawing3D.draw_ellipses(
            self,
            (self.Ex, self.Ey, self.Ez),
            z0s,
            color,
            has_grid,
            filename,
            logarithm=logarithm,
            jupyter_backend=jupyter_backend,
            **kwargs,
        )

    def _magnitude_as_scalar_field(self, kind: Draw_Vector_XYZ_Options):
        """Scalar field XYZ to draw a magnitude of the vector field with the 3D drawings of Scalar_field_XYZ.

        The scalar field has ``|u|^2`` = magnitude, so that the 3D drawings of the intensity of Scalar_field_XYZ
        (normalization, logarithm, colormap) are used as they are. It also has n, for draw_borders.

        Args:
            kind (str): 'intensity', 'intensity_x', 'intensity_y', 'intensity_z', 'poynting_total',
                'energy_density', 'irradiance', 'current_total', 'absorption' or 'refractive_index' (see draw).

        Returns:
            (Scalar_field_XYZ, str): the scalar field and the kind of its 3D drawing ('intensity' or 'refractive_index').
        """
        if kind not in get_args(Draw_Vector_XYZ_Options):
            raise ValueError(f"draw: kind {kind!r} does not exist. Use one of {get_args(Draw_Vector_XYZ_Options)}")
        if kind in PANEL_KINDS:
            raise ValueError(
                f"kind {kind!r} (panels) is only drawn with draw; "
                "use 'intensity', 'intensity_x', 'intensity_y' or 'intensity_z'"
            )

        if kind == "refractive_index":
            magnitude = np.zeros(self.Ex.shape)
        elif kind == "intensity_x":
            magnitude = np.abs(self.Ex) ** 2
        elif kind == "intensity_y":
            magnitude = np.abs(self.Ey) ** 2
        elif kind == "intensity_z":
            magnitude = np.abs(self.Ez) ** 2
        else:  # 'intensity', 'poynting_total', 'energy_density', 'irradiance' (modulus), 'current_total', 'absorption'
            magnitude = self.get(kind)

        field = vector_to_scalar_fields(self, np.sqrt(np.real(magnitude)))
        scalar_kind = "refractive_index" if kind == "refractive_index" else "intensity"
        return field, scalar_kind

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def save_html(
        self,
        filename: str,
        kind: Draw_Vector_XYZ_Options = "intensity",
        drawing: str = "slices",
        logarithm: float = 0.0,
        **kwargs,
    ) -> str:
        """Saves the 3D drawing of a magnitude in a html file, interactive (rotate, move and zoom with the
        mouse), that is opened with any browser, without python.

        Args:
            filename (str): name of the file, with its directory (created if it does not exist).
            kind (str): magnitude, as in draw: 'intensity', 'intensity_x', 'intensity_y', 'intensity_z',
                'poynting_total', 'energy_density', 'irradiance' or 'refractive_index'; or in panels, only with
                drawing 'slices': 'intensities', 'E', 'EH', 'stokes', 'poynting_vector' or
                'poynting_vector_averaged'. Defaults to 'intensity'.
            drawing (str): 'slices' or 'projections'. Volumes are not exported to html and the
                sliders need python. Defaults to 'slices'.
            logarithm (float): decades of the logarithmic scale of the magnitude (see log_scale). Defaults to 0.
            **kwargs: options of draw (cmap, scale, slice_center, camera_position, draw_borders...).

        Returns:
            str: absolute path of the html file.
        """
        import_optional("pyvista", "3d")
        from . import utils_drawing3D

        if kind in PANEL_KINDS:
            if drawing != "slices":
                raise ValueError(f"save_html: kind {kind!r} is saved only with drawing='slices', not {drawing!r}")
            path = utils_drawing3D.html_path(filename)
            kwargs.update(off_screen=True, show=False, sliders=False)  # the sliders need python
            self.draw(kind, drawing, filename=path, logarithm=logarithm, **kwargs).close()
            return path

        field, scalar_kind = self._magnitude_as_scalar_field(kind)
        return utils_drawing3D.save_html(
            field, filename, kind=scalar_kind, drawing=drawing, logarithm=logarithm, **kwargs
        )

    @check_none("x", "y", "z", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def video_slices(
        self,
        filename: str,
        kind: Draw_Vector_XYZ_Options = "intensity",
        drawing: str = "slices",
        normal: str = "z",
        num_frames: int = 50,
        back_and_forth: bool = True,
        fps: int = 12,
        window_size: tuple[int, int] = (600, 600),
        logarithm: float = 0.0,
        **kwargs,
    ) -> str:
        """Saves a gif (or webm, mp4) with the planes of 'slices' or 'projections' of a magnitude moving
        through the field.

        The plane normal to the axis normal goes from one side of the field to the other (and back,
        if back_and_forth); the other two planes stay at slice_center. The camera does not move.

        Args:
            filename (str): name of the file, .gif, .webm or .mp4 (these two need the program ffmpeg).
            kind (str): magnitude, as in draw: 'intensity', 'intensity_x', 'intensity_y', 'intensity_z',
                'energy_density', 'irradiance' or 'refractive_index'. Defaults to 'intensity'.
            drawing (str): 'slices' or 'projections'.
            normal (str): 'x', 'y' or 'z': axis along which the plane moves.
            num_frames (int): positions of the plane (2 * num_frames - 2 frames with back_and_forth).
            back_and_forth (bool): if True, the plane goes and comes back, and the video loops without jumps.
            fps (int): frames per second.
            window_size (tuple[int, int]): size of the frames in pixels (width, height).
            logarithm (float): decades of the logarithmic scale of the magnitude (see log_scale).
            **kwargs: options of draw (slice_center, draw_borders, scale, cmap, camera_position, ...).

        Returns:
            str: absolute path of the file.

        Example:

        .. code-block:: python

            EM.video_slices("energy.gif", kind="energy_density", drawing="projections", logarithm=2)
        """
        import_optional("pyvista", "3d")
        from . import utils_drawing3D

        field, scalar_kind = self._magnitude_as_scalar_field(kind)
        return utils_drawing3D.video_slices(
            field,
            filename,
            scalar_kind,
            drawing,
            normal,
            num_frames,
            back_and_forth,
            fps,
            window_size,
            logarithm,
            **kwargs,
        )


def _propagate_in_layer(Ex, Ey, n, k0, kx, ky, dz, damping=1.0, bk=None):
    """Propagates the transverse field a distance dz in the index n(x, y) of the plane (WPM, without interfaces)."""
    bk = bk or get_backend("cpu")
    xp = bk.xp
    Exk = xp.fft.fftshift(bk.fft2(Ex)) * damping
    Eyk = xp.fft.fftshift(bk.fft2(Ey)) * damping
    KX, KY = xp.meshgrid(kx, ky)
    K_perp2 = KX**2 + KY**2
    Ex_final = xp.zeros(Ex.shape, dtype=complex)
    Ey_final = xp.zeros(Ex.shape, dtype=complex)
    for n_r in bk.to_numpy(xp.unique(n)):
        propagator = xp.exp(1j * xp.sqrt(complex(n_r * k0) ** 2 - K_perp2) * dz)
        mask = n == n_r
        Ex_final = xp.where(mask, bk.ifft2(xp.fft.ifftshift(Exk * propagator)), Ex_final)
        Ey_final = xp.where(mask, bk.ifft2(xp.fft.ifftshift(Eyk * propagator)), Ey_final)
    return Ex_final, Ey_final


def BWPM_kernel_simple(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, propagate: bool = False, bk=None):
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
        bk (Backend): device of the arrays (None: CPU).

    Returns:
        (Ex, Ey): transverse reflected field (Ez and H are computed in the next pass).
    """
    bk = bk or get_backend("cpu")
    xp = bk.xp
    Exk = xp.fft.fftshift(bk.fft2(Ex))
    Eyk = xp.fft.fftshift(bk.fft2(Ey))
    KX, KY = xp.meshgrid(kx, ky)
    ex0, ey0 = _BWPM_spectra(Exk, Eyk, n1, n2, k0, KX, KY, wavelength, dz, propagate, xp)
    return bk.ifft2(xp.fft.ifftshift(ex0)), bk.ifft2(xp.fft.ifftshift(ey0))


def _BWPM_spectra(Exk, Eyk, n1, n2, k0, KX, KY, wavelength, dz, propagate, xp=np):
    """Plane waves (ex, ey) of BWPM_kernel_simple, from the plane waves Exk, Eyk of the incident field
    (fftshift order, as KX and KY)."""
    K_perp2 = KX**2 + KY**2
    K_perp = xp.sqrt(K_perp2)

    kz_r = xp.sqrt(complex(n1 * k0) ** 2 - K_perp2)
    kz_s = xp.sqrt(complex(n2 * k0) ** 2 - K_perp2)
    grazing = is_grazing(kz_r, n1 * k0) | is_grazing(kz_s, n2 * k0)  # no flux along z: removed (B91)

    with np.errstate(invalid="ignore", divide="ignore"):
        _, _, r_TM, r_TE = fresnel_equations_kx(K_perp, wavelength, n1, n2, [0, 0, 1, 1], has_draw=False, xp=xp)
    r_TM = xp.asarray(r_TM, dtype=np.complex128)
    r_TE = xp.asarray(r_TE, dtype=np.complex128)

    # unit vector along k_perp; at k_perp = 0, r_TM = -r_TE and any direction gives the same matrix
    is_zero = K_perp2 == 0
    K_perp_safe = xp.where(is_zero, 1, K_perp)
    ux = xp.where(is_zero, 1, KX / K_perp_safe)
    uy = xp.where(is_zero, 0, KY / K_perp_safe)

    R00 = -r_TM * ux**2 + r_TE * uy**2
    R01 = -(r_TM + r_TE) * ux * uy
    R11 = -r_TM * uy**2 + r_TE * ux**2

    ex0 = xp.where(grazing, 0, R00 * Exk + R01 * Eyk)
    ey0 = xp.where(grazing, 0, R01 * Exk + R11 * Eyk)
    if propagate:  # the reflected wave one step dz away from the interface, in the first medium
        ex0 = ex0 * xp.exp(1j * kz_r * dz)
        ey0 = ey0 * xp.exp(1j * kz_r * dz)
    return ex0, ey0


def BWPM_schmidt_kernel(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, propagate: bool = False, bk=None, cache=None):
    """Field reflected backwards at the plane, for indexes n1(x, y) -> n2(x, y) (Schmidt 2016: one kernel for
    each pair of indexes, applied where it is).

    Args: as BWPM_kernel_simple, with n1 and n2 arrays, and cache (dict | None): coefficients of each pair of
    indexes, kept for the next steps (see schmidt_kernel).

    Returns:
        (Ex, Ey): transverse reflected field.
    """
    bk = bk or get_backend("cpu")

    def spectra(Exk, Eyk, n_r, n_s):  # only for the pairs not in the cache
        KX, KY = bk.xp.meshgrid(kx, ky)
        return _BWPM_spectra(Exk, Eyk, n_r, n_s, k0, KX, KY, wavelength, dz, propagate, bk.xp)

    key = ("BWPM", dz, propagate)
    Ex_final, Ey_final = schmidt_kernel(
        Ex, Ey, n1, n2, spectra, bk.fft2, bk.ifft2, bk, reflection=True, cache=cache, cache_key=key
    )
    return Ex_final, Ey_final


def FPWPM_schmidt_kernel(
    Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, damping=1.0, bk=None, cache=None, num_outputs: int = 6
):
    """
    One step dz of FPWPM: transmission between two planes (Fresnel) and propagation, for each pair of indexes.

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
        cache (dict | None): coefficients of each pair of indexes, kept for the next steps (see schmidt_kernel).
        num_outputs (int): fields computed, of Ex, Ey, Ez, Hx, Hy, Hz: 6, 3 (H is empty) or 2 (only Ex and Ey, which
            are enough for the next step and 3 times faster).

    Returns:
        E  list(Ex, Ey, Ez): Field E(z+dz) at at distance dz from the incident field.
        H  list(Hx, Hy, Hz): Field H(z+dz) at at distance dz from the incident field.

    References:

        1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

        2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.
    """
    bk = bk or get_backend("cpu")

    def spectra(Exk, Eyk, n_r, n_s):  # only for the pairs not in the cache; damping is the factor of schmidt_kernel
        KX, KY = bk.xp.meshgrid(kx, ky)
        return _FP_PWD_spectra(Exk, Eyk, n_r, n_s, k0, KX, KY, wavelength, dz, 1.0, bk.xp)

    outputs = schmidt_kernel(
        Ex,
        Ey,
        n1,
        n2,
        spectra,
        bk.fft2,
        bk.ifft2,
        bk,
        cache=cache,
        cache_key=("FP", dz),
        factor=damping,
        num_outputs=num_outputs,
    )
    return tuple(outputs[:3]), tuple(outputs[3:])


def FP_PWD_kernel_simple(Ex, Ey, n1, n2, k0, kx, ky, wavelength, dz, damping=1.0, bk=None):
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
    Exk = xp.fft.fftshift(bk.fft2(Ex))
    Eyk = xp.fft.fftshift(bk.fft2(Ey))
    KX, KY = xp.meshgrid(kx, ky)
    spectra = _FP_PWD_spectra(Exk, Eyk, n1, n2, k0, KX, KY, wavelength, dz, damping, xp)
    Ex, Ey, Ez, Hx, Hy, Hz = (bk.ifft2(xp.fft.ifftshift(a)) for a in spectra)
    return (Ex, Ey, Ez), (Hx, Hy, Hz)


def _FP_PWD_spectra(Exk, Eyk, n1, n2, k0, KX, KY, wavelength, dz, damping, xp=np):
    """Plane waves (ex, ey, ez, hx, hy, hz) of FP_PWD_kernel_simple, from the plane waves Exk, Eyk of the
    incident field (fftshift order, as KX and KY)."""
    kr = n1 * k0  # first layer
    ks = n2 * k0  # second layer

    Kperp2 = KX**2 + KY**2
    Kperp = xp.sqrt(Kperp2)

    kz_r = xp.sqrt(kr**2 - Kperp2)  # first layer
    kz_s = xp.sqrt(ks**2 - Kperp2)  # second layer

    # a grazing plane wave (kz = 0, k_perp = n k0, e.g. a window of a whole number of wavelengths) carries
    # no flux along z: it is removed, instead of 0/0 and x/0, which the FFT spreads to the whole plane. B91
    grazing = is_grazing(kz_r, kr) | is_grazing(kz_s, ks)
    kz_r = xp.where(grazing, 1, kz_r)
    kz_s = xp.where(grazing, 1, kz_s)

    # a plane wave evanescent in the first medium carries no flux: it is not transmitted as a propagating wave
    # in the second one, where |t_TM a| ~ 2 near the cut-off created power at each step. B103
    # Only in a dielectric, Re(n1) > Im(n1): in a metal Re(n1) ~ 0 and every propagating wave was removed
    # but k_perp ~ 0, so the pixels behind a metallic screen got the mean field of the whole plane. B112
    dielectric = xp.real(n1) > xp.imag(n1)
    removed = grazing | (dielectric & (Kperp2 > xp.real(n1) ** 2 * k0**2) & (Kperp2 < xp.real(n2) ** 2 * k0**2))

    P = xp.exp(1j * kz_s * dz) * damping
    # Gamma / (kr ks) of Wende 2022 (eqs. 5-7), with Gamma = kz_s kr**2 / kz_r
    a = kr * kz_s / (ks * kz_r)

    # Fresnel coefficients for the angle of each plane wave, given by k_perp (not kx). B66
    with np.errstate(invalid="ignore", divide="ignore"):  # 0/0 only for the grazing wave, removed (B91)
        t_TM, t_TE, _, _ = fresnel_equations_kx(Kperp, wavelength, n1, n2, [1, 1, 0, 0], has_draw=False, xp=xp)

    # Unit vector along k_perp. At k_perp = 0 any direction gives the same matrix, since there
    # t_TM a = t_TE (normal incidence): the mean component is propagated, not deleted. B65
    is_zero = Kperp2 == 0
    Kperp_safe = xp.where(is_zero, 1, Kperp)
    ux = xp.where(is_zero, 1, KX / Kperp_safe)
    uy = xp.where(is_zero, 0, KY / Kperp_safe)

    # Transmission matrix of Wende 2022 (eqs. 5-7) in terms of the unit vector
    T00 = P * (t_TM * a * ux**2 + t_TE * uy**2)
    T01 = P * ux * uy * (t_TM * a - t_TE)
    T10 = T01
    T11 = P * (t_TM * a * uy**2 + t_TE * ux**2)

    ex0 = xp.where(removed, 0, T00 * Exk + T01 * Eyk)
    ey0 = xp.where(removed, 0, T10 * Exk + T11 * Eyk)
    ez0 = -(KX * ex0 + KY * ey0) / (kz_s)

    # thesis Fertig 2011 (3.40) p. 66 I do not feel confident yet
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

    return ex0, ey0, ez0, hx0, hy0, hz0

