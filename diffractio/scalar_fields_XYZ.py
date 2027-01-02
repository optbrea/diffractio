# !/usr/bin/env python3


# ----------------------------------------------------------------------
# Name:        scalar_fields_XYZ.py
# Purpose:     Defines the Scalar_field_XYZ class and related functions
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_field_XYZ: scalar field in a volume XYZ, with a refractive index n(x, y, z); z is the propagation axis.

Created with ``Diffractio("scalar", "field", x=x, y=y, z=z, wavelength=wavelength)``. It is the parent of
Scalar_mask_XYZ, which has all its methods.

Lengths are in micrometres (um = 1). u, n, X, Y and Z have shape (len(z), len(y), len(x)): u[k, j, i] is the
field at (x[i], y[j], z[k]). u[k] is the plane z[k], as the u of a Scalar_field_XY, and u[:, j, :] is the u of a
Scalar_field_XZ (axes (z, x)). Before version 2.0 the axes were (y, x, z): the files saved by those versions are
converted when they are loaded.

Main attributes:

    * x, y, z (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * n (numpy.array): refractive index.
    * u0 (Scalar_field_XY): incident field, at the first z.
    * u (numpy.array): complex field.
    * X, Y, Z (numpy.array): positions of each point, read-only views without memory (utils_math.grid_XYZ).
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``clear_refractive_index``, ``normalize``,
      ``cut_resample``, ``oversampling``, ``xy_2_xyz``, ``save_data``, ``load_data``
    * Propagation: ``incident_field``, ``RS``, ``BPM``, ``PWD``, ``WPM``,
      ``final_field``
    * Cuts: ``to_Scalar_field_XY``, ``to_Scalar_field_XZ``, ``to_Scalar_field_YZ``, ``to_Scalar_field_Z``
    * Parameters: ``intensity``, ``average_intensity``, ``check_intensity``, ``encircled_energy``,
      ``radius_encircled_energy``, ``beam_widths``, ``search_focus``, ``surface_detection``
    * Drawing: ``draw_XY``, ``draw_XZ``, ``draw_YZ``, ``video``
    * 3D drawing with pyvista: ``draw``, ``save_html``, ``video_slices``, ``video_isovalue``
"""

# flake8: noqa

import copy
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

from numpy import cos, sin

from .__init__ import degrees, mm, np, num_max_processors, plt
from .backend import get_backend
from .config import (
    CONF_DRAWING,
    Draw_pyvista_Options,
    Draw_XY_Options,
    Draw_XYZ_Options,
    Draw_XZ_Options,
    Jupyter_backend_Options,
    bool_raise_exception,
    get_scalar_options,
    video_isovalue_Options,
)
from .scalar_fields_X import RS_quality, WPM_step
from .scalar_fields_XY import PWD_kernel, RS_planes, Scalar_field_XY
from .scalar_fields_XZ import Scalar_field_XZ, step_by_step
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
    sub,
)
from .utils_drawing import colorbar_option, normalize_draw, phase_colormap, planes_of_video, video_writer
from .utils_math import (
    WPM_POWER_TOLERANCE_SCALAR,
    WPM_damping,
    absorbing_edges_option,
    cut_resample_arrays,
    evaluate,
    grid_XYZ,
    extend_field,
    get_k,
    nearest,
    num_refractive_indexes,
    outside_padding,
    padded_coordinates,
    planes_with_edges,
    reduce_to_1,
    uniform_step,
    warn_PWD_quality,
    warn_RS_quality,
    warn_BPM_reference,
    warn_WPM_cost,
    warn_WPM_power,
    warn_WPM_sampling,
)
from .utils_optics import FWHM2D, beam_width_2D, detect_surfaces, field_parameters, normalize_field
from .utils_optics import encircled_energy as _encircled_energy
from .utils_optics import radius_encircled_energy as _radius_encircled_energy
from .utils_save import load_into, save_object
from .utils_typing import NDArrayFloat


class Scalar_field_XYZ:
    """Class for 3D scalar fields.

    Args:
        u0 (Scalar_field_XY): Initial scalar field. wavelength, and x, y arrays are obtained from this field.
        z (numpy.array): linear array with equidistant positions.
        n_background (float): refractive index of background
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n` .
        self.y (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n` .
        self.z (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n` .
        self.u (numpy.array): equal size than X. complex field
        self.wavelength (float): wavelength of the incident field.
        self.u0 (Scalar_field_XY): Initial XY field
        self.n_background (float): background refractive index.
        self.n (numpy.array): refractive index. Same dimensions than self.u.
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
        self.n_background = n_background
        self.fast = True
        self.quality = 0
        self.borders = None
        self.CONF_DRAWING = CONF_DRAWING

        if x is not None and z is not None:
            self.X, self.Y, self.Z = grid_XYZ(x, y, z)
            self.u0 = Scalar_field_XY(x, y, wavelength)
            self.u = np.zeros(self.X.shape, dtype=complex)
            self.n = n_background * np.ones(self.X.shape, dtype=complex)
        else:
            self.X = None
            self.Y = None
            self.Z = None
            self.u0 = None
            self.u = None
            self.n = None
        self.info = info
        self.reduce_matrix = "standard"  # 'None, 'standard', (5,5)
        self.type = "Scalar_field_XYZ"
        self.date = get_date()

    def xy_2_xyz(self, u0_XY, z: NDArrayFloat):
        """Similar to Init. send a Scalarfield_XY and passes to XYZ.

        Args:
            u0_XY (Scalar_field_XY): init field
            z (numpy.array): array with z positions
        """
        u0 = u0_XY[0]
        self.x = u0.x
        self.y = u0.y
        self.z = z

        self.wavelength = u0.wavelength
        self.u0 = u0
        self.amplification = 1
        self.X, self.Y, self.Z = grid_XYZ(self.x, self.y, self.z)

        self.u = np.zeros(self.X.shape, dtype=complex)
        self.n = np.ones(self.X.shape, dtype=float)

        for i in range(len(self.z)):
            self.u[i] = u0_XY[i].u

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents main data."""

        Imin = (np.abs(self.u) ** 2).min()
        Imax = (np.abs(self.u) ** 2).max()
        phase_min = (np.angle(self.u)).min() / degrees
        phase_max = (np.angle(self.u)).max() / degrees
        n_min = np.abs(self.n).min()
        n_max = np.abs(self.n).max()
        kappa_min = np.imag(self.n).min()
        kappa_max = np.imag(self.n).max()
        print(
            f"{self.type}\n - x:  {self.x.shape},   y:  {self.y.shape},  z:  {self.z.shape},   u:  {self.u.shape}"
        )
        print(
            f" - xmin:       {self.x[0]:2.2f} um,  xmax:      {self.x[-1]:2.2f} um,  Dx:   {self.x[1] - self.x[0]:2.2f} um"
        )
        print(
            f" - ymin:       {self.y[0]:2.2f} um,  ymax:      {self.y[-1]:2.2f} um,  Dy:   {self.y[1] - self.y[0]:2.2f} um"
        )
        print(
            f" - zmin:       {self.z[0]:2.2f} um,  zmax:      {self.z[-1]:2.2f} um,  Dz:   {self.z[1] - self.z[0]:2.2f} um"
        )
        print(f" - n_min:       {n_min:2.2f},     n_max:      {n_max:2.2f}")
        print(f" - kappa_min:       {kappa_min:2.2f},     kappa_max:      {kappa_max:2.2f}")
        print(f" - Imin:       {Imin:2.2f},     Imax:      {Imax:2.2f}")
        print(f" - phase_min:  {phase_min:2.2f} deg, phase_max: {phase_max:2.2f} deg")
        print(f" - wavelength: {self.wavelength:2.2f} um")
        print(f" - date:       {self.date}")
        if self.info != "":
            print(f" - info:       {self.info}")
        return ""

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def __add__(self, other):
        """Adds two Scalar_field_x. For example two light sources or two masks.

        Args:
            other (Scalar_field_X): 2nd field to add
            kind (str): instruction how to add the fields: ['source', 'mask', 'phases', 'distances', 'no_overlap].

        Returns:
            Scalar_field_X: `u3 = u1 + u2`
        """

        if self.type == "Scalar_mask_XYZ":
            t = add(self, other, kind="refractive_index")
        else:  # Scalar_source_XYZ and Scalar_field_XYZ
            t = add(self, other, kind="source")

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

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def __sub__(self, other):
        """Subtract two Scalar_field_XYZ For example two light sources or two masks.

        Args:
            other (Scalar_field_XYZ): field to subtract

        Returns:
            Scalar_field_X: `u3 = u1 - u2`
        """

        if self.type == "Scalar_mask_XYZ":
            t = sub(self, other, kind="refractive_index")
        else:  # Scalar_source_XYZ and Scalar_field_XYZ
            t = sub(self, other, kind="source")

        return t

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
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

        if self.type == "Scalar_mask_XYZ":
            t = rmul(self, number, kind="intensity")
        elif self.type == "Scalar_field_XYZ":
            t = rmul(self, number, kind="amplitude")

        return t

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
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

    @check_none("X", "Y", "Z", "u", raise_exception=bool_raise_exception)
    def __XYZ_rotate_point__(self, angles: tuple[float, float, float], point: tuple[float, float, float]):
        """Coordinates of the object rotated with Euler angles around a point.

        Euler angles of Goldstein (z-x-z), active rotation of the object: phi around z, then theta around
        the new x, then psi around the new z, the same as
        scipy.spatial.transform.Rotation.from_euler('ZXZ', [phi, theta, psi]) (note the order of the tuple).
        The axis z of the object goes to (sin(theta) sin(phi), -sin(theta) cos(phi), cos(theta)).
        Rotations around z only (theta = 0) turn the object by psi + phi around z.

        Args:
            angles (float, float, float): Euler angles (psi, phi, theta) in radians
            point (float, float, float): centre of the rotation

        Returns:
            tuple[ NDarray, NDarray, NDarray]: Xrot, Yrot, Zrot

        References:
            H. Goldstein, Classical Mechanics, Sec. 4.4 (Euler angles, z-x-z convention).
        """

        psi, phi, theta = angles
        x0, y0, z0 = point

        cp = cos(psi)
        sp = sin(psi)
        cf = cos(phi)
        sf = sin(phi)
        cs = cos(theta)
        ss = sin(theta)

        rows = (
            (cp * cf - sp * cs * sf, cp * sf + sp * cs * cf, sp * ss),
            (-sp * cf - cp * cs * sf, -sp * sf + cp * cs * cf, cp * ss),
            (ss * sf, -ss * cf, cs),
        )
        # absolute coordinates: the masks compare them with their position r0
        return _rotated_coordinates(self.X, self.Y, self.Z, rows, point)

    @check_none("X", "Y", "Z", "u", raise_exception=bool_raise_exception)
    def __XYZ_rotate_axis__(self, angle: float, point: tuple[float, float, float], axis: tuple[float, float, float]):
        """Coordinates of the object rotated angle around an axis (right-hand rule, active rotation): the same
        as scipy.spatial.transform.Rotation.from_rotvec(angle * axis / ``|axis|``).

        Args:
            angle (float): angle of rotation in radians
            point (float, float, float): point of the axis
            axis (float, float, float): direction of the axis

        Returns:
            tuple[ NDarray, NDarray, NDarray]: Xrot, Yrot, Zrot
        """
        # normalized axis
        u, v, w = axis / np.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
        x0, y0, z0 = point

        # the object is rotated angle around the axis (right-hand rule): its coordinates are the
        # positions rotated -angle
        ct = cos(angle)
        st = -sin(angle)

        rows = (
            (u**2 + (v**2 + w**2) * ct, u * v * (1 - ct) - w * st, u * w * (1 - ct) + v * st),
            (u * v * (1 - ct) + w * st, v**2 + (u**2 + w**2) * ct, v * w * (1 - ct) - u * st),
            (u * w * (1 - ct) - v * st, v * w * (1 - ct) + u * st, w**2 + (u**2 + v**2) * ct),
        )
        # absolute coordinates: the masks compare them with their position r0
        return _rotated_coordinates(self.X, self.Y, self.Z, rows, point)

    @check_none("X", "Y", "Z", "u", raise_exception=bool_raise_exception)
    def __XYZ_rotate__(self, rotation: dict):
        """Rotates the field around an axis or a point.

        Args:
            rotation (dict): kind: 'axis' or 'point'
                             if 'axis': angle (float, right-hand rule) and axis (tuple[float,float,float])
                             if 'point': angle (psi, phi, theta) (Euler z-x-z, __XYZ_rotate_point__) and point (x, y, z)

        Returns:
            tuple[ NDarray, NDarray, NDarray]: Xrot, Yrot, Zrot
        """

        point = rotation.get("point")
        if point is None:
            point = (0.0, 0.0, 0.0)
        if rotation["kind"] == "axis":
            axis = np.asarray(rotation["axis"], dtype=float)
            angle = rotation["angle"]
        elif rotation["kind"] == "point":
            angles = rotation["angle"]
        else:
            raise ValueError(f"rotation kind must be 'axis' or 'point', not {rotation['kind']!r}")

        if rotation["kind"] == "axis" and angle != 0:
            Xrot, Yrot, Zrot = self.__XYZ_rotate_axis__(angle, point, axis)
        elif rotation["kind"] == "point":
            Xrot, Yrot, Zrot = self.__XYZ_rotate_point__(angles, point)
        else:
            Xrot = self.X
            Yrot = self.Y
            Zrot = self.Z

        return Xrot, Yrot, Zrot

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
        """Conjugates the field.

        Args:
            new_field (bool, optional): Generates a new field. Defaults to True.

        Returns:
            _type_: _description_
        """

        if new_field is True:
            u_new = self.duplicate()
            u_new.u = np.conj(self.u)
            return u_new
        else:
            self.u = np.conj(self.u)

    def normalize(self, kind="amplitude", new_field: bool = False):
        """Normalizes the field so that intensity.max()=1.

        Args:
            kind (str): 'amplitude', or 'intensity'
            new_field (bool): If False the computation goes to self.u. If True a new instance is produced

        Returns
            u (numpy.array): normalized optical field
        """
        return normalize_field(self, kind, new_field)

    def duplicate(self, clear: bool = False):
        """Duplicates the instance

        Args:
            clear (bool, optional): If True, clears the field. Defaults to False.

        Returns:
            Scalar_field_XYZ: duplicated field
        """
        new_field = _duplicate_XYZ(self)
        if clear is True:
            new_field.clear_field()
        return new_field

    def reduce_to_1(self):
        """All the values greater than 1 pass to 1. This is used for Scalar_masks when we add two masks."""

        self = reduce_to_1(self)

    @check_none("u", raise_exception=bool_raise_exception)
    def clear_field(self):
        """clear field."""

        self.u = np.zeros(np.shape(self.u), dtype=complex)

    @check_none("X", raise_exception=bool_raise_exception)
    def clear_refractive_index(self):
        """clear refractive index n(x,z)=n_background."""

        self.n = self.n_background * np.ones(self.X.shape, dtype=complex)

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the Scalar_field_XYZ in a file .npz, .mat or .h5 (chosen by the extension).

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
        """Loads in this Scalar_field_XYZ a file written by save_data (.npz, .mat or .h5).

        To load a file without creating the object first: Diffractio.load(filename).

        Args:
            filename (str): name of the file.
            verbose (bool): if True, prints the class, the description and the attributes loaded.

        Returns:
            (dict): information of the file: "class", "description", "date" and "diffractio_version".
        """
        return load_into(self, filename, verbose)

    @check_none("u", raise_exception=bool_raise_exception)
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

    def get(self, kind: get_scalar_options):
        """Get parameters from Scalar field.

        Args:
            kind (str): 'intensity', 'phase', 'field'

        Returns:
            matrices with required values
        """

        data = get_scalar(self, kind)
        return data

    @check_none("u", raise_exception=bool_raise_exception)
    def intensity(self):
        """Returns intensity."""

        intensity = np.abs(self.u) ** 2
        return intensity

    @check_none("x", "y", "z", "u")
    def check_intensity(self, has_draw: bool = True, normalized: bool = True):
        """
        Checks that intensity distribution is not lost by edges. It can be executed after a RS or BPM propagation.

        Args:
            has_draw (bool): Draws the intensity
            normalized (bool): Draws it normalized

        Returns:
            (np.array): array with intensity I(z)
        """

        intensity_prof = np.sum(np.abs(self.u) ** 2, axis=(1, 2))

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

    @check_none("x", "y", "z", "u")
    def search_focus(self, verbose=True):
        """Search for location of maximum.

        Args:
            verbose (bool): If True prints the focus position.

        Returns:
            (x, y  z): positions of focus
        """
        intensity = np.abs(self.u) ** 2

        iz, iy, ix = np.unravel_index(intensity.argmax(), intensity.shape)  # u: (z, y, x)

        if verbose is True:
            print(f"x = {self.x[ix]:2.3f} um, y = {self.y[iy]:2.3f} um, z = {self.z[iz]:2.3f} um")

        return self.x[ix], self.y[iy], self.z[iz]

    @check_none("x", "y", "z", "u")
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

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def cut_resample(
        self,
        x_limits: tuple[float, float] | None = None,
        y_limits: tuple[float, float] | None = None,
        z_limits: tuple[float, float] | None = None,
        num_points: int | tuple[int, int, int] | None = None,
        new_field: bool = False,
        interp_kind=(3, 1),
    ):
        """Cuts the field to the region x_limits, y_limits, z_limits and, with num_points, resamples it.

        The limits are included. Limits outside the field are clipped to its borders.

        Without num_points, the points of the field inside the limits are kept, without interpolation. With
        num_points, the field is interpolated linearly (its real and imaginary parts, so the jumps of the phase from
        -pi to pi do not matter; with fewer than about 4 points per wavelength, its modulus by itself, without false
        fringes: see utils_math.cut_resample_arrays) at num_points equidistant points from the first limit to the
        second, and the refractive index takes the value of the nearest point (a mask keeps its refractive indexes,
        without false values at the borders of the objects).

        Args:
            x_limits (float, float): (x0, x1) limits in x. None or '': the whole field.
            y_limits (float, float): (y0, y1) limits in y. None or '': the whole field.
            z_limits (float, float): (z0, z1) limits in z. None or '': the whole field.
            num_points (int or (int, int, int)): numbers of points in x, y and z, or one number for the three.
                None, 0 or '': no resampling, only cut.
            new_field (bool): if True returns a new Scalar_field_XYZ; if False the field is changed.
            interp_kind: not used, kept for compatibility (the interpolation is linear).

        Returns:
            Scalar_field_XYZ if new_field is True, else None.
        """

        if np.ndim(num_points) == 1 and len(num_points) == 3:
            num_points = (num_points[2], num_points[1], num_points[0])  # in the order of the arrays (z, y, x)
        (z_new, y_new, x_new), arrays = cut_resample_arrays(
            [self.z, self.y, self.x], {"u": self.u, "n": self.n}, [z_limits, y_limits, x_limits], num_points, "linear"
        )
        u_new, n_new = arrays["u"], arrays["n"]

        X_new, Y_new, Z_new = grid_XYZ(x_new, y_new, z_new)

        if new_field is True:
            field_n = Scalar_field_XYZ(
                x=x_new, y=y_new, z=z_new, wavelength=self.wavelength, n_background=self.n_background
            )
            field_n.u = u_new
            field_n.n = n_new
            return field_n

        self.x, self.y, self.z = x_new, y_new, z_new
        self.X, self.Y, self.Z = X_new, Y_new, Z_new
        self.u = u_new
        self.n = n_new

    def incident_field(self, u0, z0: float | None = None):
        """Incident field for the experiment, as in Scalar_field_XZ.

        Args:
            u0 (Scalar_field_XY): incident field (source, mask or XY field)
            z0 (float): if None, '', []: u0 is the field at the first plane (self.u0), used by
                RS, WPM, BPM and PWD. Otherwise u0 is a source placed at z0: it is added to u at
                that plane and WPM and BPM propagate it from there.
        """

        if is_empty(z0):
            self.u0 = u0
        else:
            iz, _, _ = nearest(self.z, z0)
            self.u[iz] = self.u[iz] + u0.u
            # WPM and BPM start from these sources (B71)
            if getattr(self, "u_sources", None) is None or self.u_sources.shape != self.u.shape:
                self.u_sources = np.zeros_like(self.u)
            self.u_sources[iz] = self.u_sources[iz] + u0.u

    def _propagate_outside(self, method: str, **kwargs):
        """Internal: absorbing_edges='outside'. The window is extended in x and y (OUTSIDE_FACTOR), with the
        refractive index of its edges (an object that reaches the edge continues), the incident field continues
        (extend_field: a plane wave that fills the window is not cut by its edges), the sources are zero in the
        added part, the light is propagated with the absorbing mask, which falls in the added part, and the
        field is cut to the window."""
        pad_x, pad_y = outside_padding(len(self.x)), outside_padding(len(self.y))
        window = (slice(None), slice(pad_y, pad_y + len(self.y)), slice(pad_x, pad_x + len(self.x)))
        x_big, y_big = padded_coordinates(self.x, pad_x), padded_coordinates(self.y, pad_y)
        widths = ((0, 0), (pad_y, pad_y), (pad_x, pad_x))  # arrays (z, y, x)

        big = Scalar_field_XYZ(x=x_big, y=y_big, z=self.z, wavelength=self.wavelength, n_background=self.n_background)
        big.n = np.pad(self.n, widths, mode="edge")
        big.u0 = Scalar_field_XY(x_big, y_big, self.wavelength)
        big.u0.u = extend_field(self.u0.u, (pad_y, pad_x))
        sources = getattr(self, "u_sources", None)
        if sources is not None:
            big.u_sources = np.pad(sources, widths)

        output = getattr(big, method)(absorbing_edges=True, **kwargs)
        self.u = big.u[window]
        return output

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

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def final_field(self):
        """Returns the final field as a Scalar_field_XYZ."""

        u_final = Scalar_field_XY(
            x=self.x,
            y=self.y,
            wavelength=self.wavelength,
            n_background=1,
            info=f"from final_field at z0= {self.z[-1]} um",
        )
        u_final.u = self.u[-1]
        return u_final

    @check_none("z", "u", raise_exception=bool_raise_exception)
    def _RS_single_z(self, i: int):
        """Internal: RS propagation to self.z[i]. Used by RS with several threads.

        Args:
            i (int): index of the z position.
        """
        self.u[i] = self.u0.RS(
            amplification=(1, 1),
            z=self.z[i],
            n=self.n_background,
            new_field=False,
            matrix=True,
            kind="z",
            verbose=False,
        )
        return self.u[i]

    def RS(self, verbose: bool = False, num_processors=1, num_planes: int | None = None, device: str | None = None):
        """Rayleigh Sommerfeld propagation algorithm

        The FFT of the incident field self.u0 is computed once, and the planes z are computed in groups
        of num_planes (the kernel of all the planes of a group and their FFTs together).

        Args:
            verbose (bool): shows the quality of algorithm (>1 good)
            num_processors (int): number of threads used to compute the z positions in parallel, in the CPU.
                If 1 (and always in the GPU), the planes are computed in groups of num_planes.
            num_planes (int | None): number of planes z computed together. None: as many as fit in the
                free memory of the GPU, or in 1 GB in the CPU. If the GPU runs out of memory, the
                computation is repeated with groups of half the size.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
           time in the processing
        """

        time1 = time.time()
        bk = get_backend(device)
        if num_processors == 1 or bk.is_gpu:
            self._RS_groups_of_planes(bk, num_planes, verbose)
        else:
            # Threads, not processes: they share memory, so the 3D field is not
            # copied for each z. Each thread writes its own plane self.u[i].
            with ThreadPoolExecutor(max_workers=num_processors) as executor:
                list(executor.map(self._RS_single_z, range(len(self.z))))

        time2 = time.time()
        if verbose:
            print(f"time in RS= {time2 - time1}. num proc= {num_processors}")
        return time2 - time1

    def _RS_groups_of_planes(self, bk, num_planes: int | None, verbose: bool):
        """Internal: RS from self.u0 to all the planes self.z, in groups of num_planes (see RS)."""
        u0 = self.u0
        shape = u0.RS_fft_shape()
        U_fft = bk.fft2(bk.asarray(u0.u), s=shape)

        # x - varsigma and y - eta for all pairs (Shen 2006, Eqs. 13-14): output window = input window
        xext = np.concatenate((self.x[0] - u0.x[:0:-1], self.x - u0.x[0]))
        yext = np.concatenate((self.y[0] - u0.y[:0:-1], self.y - u0.y[0]))

        rho_max = np.sqrt(np.abs(xext).max() ** 2 + np.abs(yext).max() ** 2)
        dx = max(self.x[1] - self.x[0], self.y[1] - self.y[0])
        wavelength = self.wavelength / self.n_background
        qualities = [RS_quality(rho_max, z, wavelength, dx) for z in self.z]
        self.quality = min(qualities)
        if verbose is True:
            print(f"RS quality (>1 good): from {min(qualities):2.2f} to {max(qualities):2.2f}")
        warn_RS_quality(self.quality)

        def compute(group):
            """RS to the planes self.z[group] (all with the same sign of z)."""
            planes = RS_planes(U_fft, xext, yext, self.z[group], self.wavelength, self.n_background, "z", bk)
            self.u[group] = bk.to_numpy(planes)

        if num_planes is None:
            # each plane needs about 4 arrays of the padded size (kernel, distances and intermediate results)
            num_planes = bk.group_size(4 * U_fft.nbytes, len(self.z), reserved=U_fft.nbytes)

        # the positive z use kernelRS and the negative ones kernelRSinverse: separate groups
        for indexes in (np.flatnonzero(self.z > 0), np.flatnonzero(self.z <= 0)):
            bk.compute_in_groups(compute, indexes, num_planes)
        U_fft = None  # frees the memory of the FFT
        bk.free_memory()

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def BPM(
        self,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        verbose: bool = False,
        device: str | None = None,
        num_planes: int | None = None,
        has_edges=None,
    ):
        """3D Beam propagation method (BPM).

        Paraxial split-step method, with n_background as reference index for the diffraction step. In a medium
        (a fiber, a graded index), n_background has to be close to its mean refractive index: a warning is given
        if it is not. For elements in air, n_background = 1.
        u[0] is the incident field u0. Fields already in u (incident_field with z0) are added at
        their planes and propagated, as in WPM. See scalar_fields_XZ.step_by_step.

        Args:
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index continues
                at the edges, the absorbing mask is in the added part, and the result is cut back to the
                window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.2).
            pow_edge (float): If absorbing_edges, power of the supergaussian
            verbose (bool): shows data process by screen
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            num_planes (int | None): planes moved together to the device (n and the field); None: as many as fit
                in the memory. The result does not depend on it.

        References:
            Algorithm in "Engineering optics with matlab" pag 119
        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        if isinstance(absorbing_edges, str) and absorbing_edges == "outside":
            return self._propagate_outside("BPM", pow_edge=pow_edge, verbose=verbose, device=device, num_planes=num_planes)

        warn_BPM_reference(self.n, self.n_background)

        k0 = 2 * np.pi / self.wavelength
        dz = uniform_step(self.z, "BPM")

        # kx, ky in the order of the FFT (no shifts), for even and odd numbers of points
        kx = get_k(self.x, flavour="-")
        ky = get_k(self.y, flavour="-")

        bk = get_backend(device)
        # paraxial transfer function of the medium of reference (n_background) for one step dz
        k_reference = k0 * np.real(self.n_background)
        transfer = bk.asarray(np.exp(-1j * dz * (kx[None, :] ** 2 + ky[:, None] ** 2) / (2 * k_reference)))

        def step(field, n):
            return bk.ifft2(bk.fft2(field) * transfer) * bk.xp.exp(1j * k0 * dz * n)

        has_filter = planes_with_edges(absorbing_edges, self.z)

        width_edge_x = 0.95 * (self.x[-1] - self.x[0]) / 2
        width_edge_y = 0.95 * (self.y[-1] - self.y[0]) / 2  # B70
        x_center = (self.x[-1] + self.x[0]) / 2
        y_center = (self.y[-1] + self.y[0]) / 2

        filter_x = np.exp(-((np.abs(self.x[None, :] - x_center) / width_edge_x) ** pow_edge))
        filter_y = np.exp(-((np.abs(self.y[:, None] - y_center) / width_edge_y) ** pow_edge))
        filter_function = filter_x * filter_y

        self._restart_from_sources()
        self.u[0] = self.u0.u
        # u and n have the planes z along the first axis, as step_by_step needs
        step_by_step(self.u, self.n, step, filter_function, has_filter, bk, num_planes, verbose, "BPM")

    @check_none("x", "y", "z", raise_exception=bool_raise_exception)
    def PWD(
        self,
        n: float | None = None,
        matrix: bool = False,
        verbose: bool = False,
        band_limited: bool = True,
        device: str | None = None,
    ):
        """Plane wave decomposition (PWD): propagation in a homogeneous medium of refractive index n.

        Each plane is computed in one step from the first one, as Scalar_field_XY.PWD: the window is extended with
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
            k_perp2 = get_k(self.x, flavour="+")[None, :] ** 2 + get_k(self.y, flavour="+")[:, None] ** 2
            for i in range(num_steps - 1):
                self.u[i + 1] = PWD_kernel(self.u[i], n, k0, k_perp2, dz)
                if verbose:
                    print_progress(i + 1, num_steps - 1)

        if matrix is True:
            return self.u

    @check_none("x", "y", "z", raise_exception=bool_raise_exception)
    def WPM(
        self,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        verbose: bool = False,
        kappa: float = 0.0,
        device: str | None = None,
        num_planes: int | None = None,
        has_edges=None,
    ):
        """
        WPM Methods.
        'schmidt method is very fast, only needs discrete number of refractive indexes'


        Args:
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), the refractive index continues
                at the edges, the absorbing mask is in the added part, and the result is cut back to the
                window: the whole window is valid, at a higher cost.
            has_edges: deprecated name of absorbing_edges (removed in 2.2).
            pow_edge (float): If absorbing_edges, power of the supergaussian
            verbose (bool): If True prints information
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest
                refractive index, which removes a spurious mode of WPM in structures of high contrast narrower
                than a few wavelengths (see WPM_damping). Defaults to 0 (no damping).
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            num_planes (int | None): planes moved together to the device (n and the field); None: as many as fit
                in the memory. The result does not depend on it.

        A warning is given if the power sum ``|u|^2`` grows along z, which happens in these structures.

        References:

            1. M. W. Fertig and K.-H. Brenner, “Vector wave propagation method,” J. Opt. Soc. Am. A, vol. 27, no. 4, p. 709, 2010.

            2. S. Schmidt et al., “Wave-optical modeling beyond the thin-element-approximation,” Opt. Express, vol. 24, no. 26, p. 30188, 2016.

        """
        absorbing_edges = absorbing_edges_option(absorbing_edges, has_edges)
        if isinstance(absorbing_edges, str) and absorbing_edges == "outside":
            return self._propagate_outside(
                "WPM", pow_edge=pow_edge, verbose=verbose, kappa=kappa, device=device, num_planes=num_planes
            )

        k0 = 2 * np.pi / self.wavelength
        dz = uniform_step(self.z, "WPM")
        warn_WPM_sampling(self.n, self.wavelength, dz, axis_z=0, method="WPM", verbose=verbose)

        self._restart_from_sources()
        self.u[0] = self.u0.u
        has_sources = np.any(self.u[1:] != 0)
        has_filter = planes_with_edges(absorbing_edges, self.z)

        width_edge_x = 0.95 * (self.x[-1] - self.x[0]) / 2
        width_edge_y = 0.95 * (self.y[-1] - self.y[0]) / 2  # B70
        x_center = (self.x[-1] + self.x[0]) / 2
        y_center = (self.y[-1] + self.y[0]) / 2

        px = (np.abs(self.x[None, :] - x_center) / width_edge_x) ** pow_edge
        py = (np.abs(self.y[:, None] - y_center) / width_edge_y) ** pow_edge
        filter_function = np.exp(-px - py)

        warn_WPM_cost(num_refractive_indexes(self.n[:-1], axis=0), self.x.size * self.y.size)

        t1 = time.time()

        bk = get_backend(device)
        # kx**2 + ky**2 in the order of the FFT
        k_perp2 = bk.asarray(get_k(self.x, flavour="-")[None, :] ** 2 + get_k(self.y, flavour="-")[:, None] ** 2)

        k_perp = bk.xp.sqrt(k_perp2)
        cache = {}  # propagators of each refractive index, computed once

        def step(field, n):
            damping = WPM_damping(k_perp, n, k0, dz, kappa, bk.xp)
            return WPM_step(field, n, k_perp2, k0, dz, damping, bk, cache=cache)

        # u and n have the planes z along the first axis, as step_by_step needs
        step_by_step(self.u, self.n, step, filter_function, has_filter, bk, num_planes, verbose, "WPM")

        t2 = time.time()

        if verbose is True:
            print(f"Time = {t2 - t1:2.2f} s, time/loop = {(t2 - t1) / len(self.z) * 1000:2.4} ms")

        if not has_sources:  # sources inside add power
            power = np.sum(np.abs(self.u) ** 2, axis=(1, 2))
            warn_WPM_power(power, power[0], WPM_POWER_TOLERANCE_SCALAR, "WPM")

        return (t2 - t1) / len(self.z) * 1000

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def to_Scalar_field_XY(
        self, iz0: int | None = None, z0: float | None = None, is_class: bool = True, matrix: bool = False
    ):
        """pass results to Scalar_field_XY. Only one of the first two variables (iz0,z0) should be used

        Args:
            iz0 (int): position i of z data in array
            z0 (float): position z to extract
            is_class (bool): If True it returns a class
            matrix (bool): If True it returns a matrix

        """
        if is_class is True:
            field_output = Scalar_field_XY(x=self.x, y=self.y, wavelength=self.wavelength)
            if iz0 is None:
                iz, tmp1, tmp2 = nearest(self.z, z0)
            else:
                iz = iz0

            field_output.u = self.u[iz].copy()
            field_output.n = self.n[iz].copy()

            return field_output

        if matrix is True:
            if iz0 is None:
                iz, tmp1, tmp2 = nearest(self.z, z0)
            else:
                iz = iz0
            return self.u[iz].copy()

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def to_Scalar_field_XZ(
        self, iy0: int | None = None, y0: float | None = None, is_class: bool = True, matrix: bool = False
    ):
        """pass results to Scalar_field_XZ. Only one of the first two variables (iy0,y0) should be used

        Args:
            iy0 (int): position i of y data in array
            y0 (float): position y to extract
            class (bool): If True it returns a class
            matrix (bool): If True it returns a matrix

        """
        if is_class is True:
            field_output = Scalar_field_XZ(x=self.x, z=self.z, wavelength=self.wavelength, n_background=self.n_background)
            if iy0 is None:
                iy, _, _ = nearest(self.y, y0)
            else:
                iy = iy0
            field_output.u = self.u[:, iy, :].copy()
            field_output.n = self.n[:, iy, :].copy()

            return field_output

        if matrix is True:
            if iy0 is None:
                iy, tmp1, tmp2 = nearest(self.y, y0)
            else:
                iy = iy0
            return self.u[:, iy, :].copy()  # (z, x), as Scalar_field_XZ.u

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def to_Scalar_field_YZ(
        self, ix0: int | None = None, x0: float | None = None, is_class: bool = True, matrix: bool = False
    ):
        """pass results to Scalar_field_XZ. Only one of the first two variables (iy0,y0) should be used

        Args:
            ix0 (int): position i of x data in array
            x0 (float): position x to extract
            class (bool): If True it returns a class
            matrix (bool): If True it returns a matrix

        """
        if is_class is True:
            field_output = Scalar_field_XZ(x=self.y, z=self.z, wavelength=self.wavelength, n_background=self.n_background)
            if ix0 is None:
                ix, _, _ = nearest(self.x, x0)
            else:
                ix = ix0
            field_output.u = self.u[:, :, ix].copy()
            field_output.n = self.n[:, :, ix].copy()

            return field_output

        if matrix is True:
            if ix0 is None:
                ix, _, _ = nearest(self.x, x0)
            else:
                ix = ix0
            return self.u[:, :, ix].copy()  # (z, y)

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def to_Scalar_field_Z(
        self,
        kind: str = "amplitude",
        x0: float | None = None,
        y0: float | None = None,
        has_draw: bool = True,
        z_scale="mm",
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

        u = self.u[:, iy, ix]

        if kind == "amplitude":
            y = np.abs(u)
        elif kind == "intensity":
            y = np.abs(u) ** 2
        elif kind == "phase":
            y = np.angle(u)

        if has_draw is True:
            if z_scale == "mm":
                plt.plot(self.z / mm, y, "k", lw=2)
                plt.xlabel(r"$z\,(mm)$")
                plt.xlim(left=self.z[0] / mm, right=self.z[-1] / mm)

            elif z_scale == "um":
                plt.plot(self.z, y, "k", lw=2)
                plt.xlabel(r"$z\,(\mu m)$")
                plt.xlim(left=self.z[0], right=self.z[-1])

            plt.ylabel(kind)

        return self.z, y

    @check_none("u", raise_exception=bool_raise_exception)
    def average_intensity(self, has_draw: bool = False):
        """Returns average intensity as: (np.abs(self.u)**2).mean()

        Args:
            verbose(bool): If True prints data.

        Returns:
            intensity_mean (np.array): z array with average intensity at each plane z.

        """
        intensity_mean = (np.abs(self.u) ** 2).mean(axis=0)
        if has_draw is True:
            plt.figure()
            plt.imshow(intensity_mean)

        return intensity_mean

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def beam_widths(
        self,
        kind: str = "FWHM2D",
        has_draw: tuple[bool, bool] = [True, False],
        percentage: float = 0.5,
        remove_background: bool = None,
        verbose: bool = False,
    ):
        """Determines the widths of the beam

        Args:
            kind (str): kind of algorithm: 'sigma4', 'FWHM2D'
            has_draw (bool, bool): First for complete analysis, second for all FWHM2D computations
            percentage (float): height of the peak, relative to the maximum, where FWHM2D measures the width
            remove_background (str | None): 'min', 'mean' or None, background removed before FWHM2D
            verbose (bool): prints info
        Returns:
            beam_width_x (np.array)
            beam_width_y (np.array)
            principal_axis_z (np.array)
        """

        # u_zi = Scalar_field_XY(self.x, self.y, self.wavelength)
        beam_width_x = np.zeros_like(self.z)
        beam_width_y = np.zeros_like(self.z)
        principal_axis_z = np.zeros_like(self.z)
        beam_width = np.zeros_like(self.z)

        for i, zi in enumerate(self.z):
            u_prop_mat = self.u[i]

            if kind == "sigma4":
                dx, dy, principal_axis, moments = beam_width_2D(self.x, self.y, np.abs(u_prop_mat) ** 2)

            elif kind == "FWHM2D":
                intensity = np.abs(u_prop_mat) ** 2
                # intensity = correlate2d(
                #     intensity, np.ones((3, 3)) / 9, mode='same')
                dx, dy = FWHM2D(
                    self.x,
                    self.y,
                    intensity,
                    percentage=percentage,
                    remove_background=remove_background,
                    has_draw=has_draw[1],
                )
                principal_axis = 0.0

            beam_width_x[i] = dx
            beam_width_y[i] = dy
            principal_axis_z[i] = principal_axis

            if verbose is True:
                print(f"{i:2.0f} ")

        beam_width = np.sqrt(beam_width_x**2 + beam_width_y**2)
        if has_draw[0] is True:
            plt.figure()
            plt.plot(self.z, beam_width, "r", label="axis")
            plt.xlabel(r"z ($\mu$m)")
            plt.ylabel(r"widths ($\mu$m)")
            plt.legend()

        return beam_width_x, beam_width_y, principal_axis_z

    @check_none("x", "y", "z", "n", raise_exception=bool_raise_exception)
    def surface_detection(self, mode: int = 1, min_incr: float = 0.01, has_draw: bool = False):
        """Detects the points where the refractive index changes (surfaces of the optical elements).

        It uses utils_optics.detect_surfaces. The points are stored in self.borders.

        Args:
            mode (int): 1 - numpy.diff: a point at each step of ``|n|``, along each axis, at the midpoint
                between the two pixels. 0 - numpy.gradient: pixels where ``|gradient of |n||`` > min_incr.
            min_incr (float): minimum change of ``|n|`` between neighbour pixels.
            has_draw (bool): If True, it draws the points projected on the plane XZ.

        Returns:
            (np.array): (x, y, z) of the points.
        """
        z_points, y_points, x_points = detect_surfaces(self.n, (self.z, self.y, self.x), mode, min_incr)  # n: (z, y, x)
        self.borders = np.array((x_points, y_points, z_points))

        if has_draw:
            plt.figure()
            plt.plot(z_points, x_points, "k.", ms=1)
            plt.xlabel(r"z ($\mu$m)")
            plt.ylabel(r"x ($\mu$m)")

        return self.borders

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def draw_XY(
        self,
        z0: float = 5 * mm,
        kind: Draw_XY_Options = "intensity",
        logarithm: float = 0,
        normalize: str = "maximum",
        title: str = "",
        filename: str = "",
        colorbar: bool | str | None = False,
        reduce_matrix="",
        has_colorbar: str | None = None,
        **kwargs,
    ):
        """longitudinal profile XY at a given z value

        Args:
            z0 (float): value of z for interpolation
            kind (str): type of drawing: 'amplitude', 'intensity', 'phase', ' 'field', 'real_field', 'contour'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'area', 'intensity'
            title (str): title for the drawing
            filename (str): if not '' stores drawing in file,
            colorbar (bool, str or None): False or None: without colorbar; True or 'vertical': vertical colorbar;
                'horizontal'. Defaults to False.
            reduce_matrix ()
            has_colorbar: deprecated name of colorbar (removed in 2.2).
            **kwargs: options of Scalar_field_XY.draw (colormap_kind, percentage_intensity...)
        """
        orientation = colorbar_option(colorbar, "vertical", "Scalar_field_XYZ.draw_XY", has_colorbar=has_colorbar)

        ufield = self.to_Scalar_field_XY(iz0=None, z0=z0, is_class=True, matrix=False)
        ufield.draw(
            kind=kind,
            logarithm=logarithm,
            normalize=normalize,
            title=title,
            filename=filename,
            colorbar=orientation or False,
            reduce_matrix=reduce_matrix,
            **kwargs,
        )

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def draw_XZ(
        self,
        kind: Draw_XZ_Options = "intensity",
        y0: float = 0 * mm,
        logarithm: float = 0,
        normalize: str = "",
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
            **kwargs: options of Scalar_field_XZ.draw (colorbar, colormap_kind, scale...)
        """

        ufield = self.to_Scalar_field_XZ(y0=y0)
        h1 = ufield.draw(kind, logarithm, normalize, draw_borders, filename, **kwargs)

        return h1

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def draw_YZ(
        self,
        kind: Draw_XZ_Options = "intensity",
        x0: float = 0 * mm,
        logarithm: float = 0,
        normalize: str = "",
        draw_borders: bool = False,
        filename: str = "",
        **kwargs,
    ):
        """Longitudinal profile YZ at a given x0 value.

        Args:
            kind (str): type of drawing, as in Scalar_field_XZ.draw: 'intensity', 'amplitude', 'phase', 'real',
                'refractive_index'
            x0 (float): value of x for interpolation
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (str):  False, 'maximum', 'intensity', 'area'
            draw_borders (bool): If True, draws the borders of the objects
            filename (str): if not '' stores drawing in file
            **kwargs: options of Scalar_field_XZ.draw (colorbar, colormap_kind, scale...)

        Returns:
            matplotlib.image.AxesImage
        """
        # the same drawing as draw_XZ, with y in the vertical axis. Before it had its own code, which ignored
        # draw_borders and filename and did not draw the refractive index. B152
        ufield = self.to_Scalar_field_YZ(x0=x0)
        h1 = ufield.draw(
            kind=kind, logarithm=logarithm, normalize=normalize, draw_borders=draw_borders, filename="", **kwargs
        )
        if h1 is None:  # bad kind
            return None

        h1.axes.set_ylabel(r"y ($\mu m$)")
        if filename != "":
            h1.figure.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.1)

        return h1

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: Draw_XYZ_Options = "intensity",
        drawing: Draw_pyvista_Options = "volume",
        has_grid: bool = False,
        filename: str = "",
        jupyter_backend: Jupyter_backend_Options | None = None,
        **kwargs,
    ):
        """3D drawing of the field with pyvista: intensity, amplitude, phase or refractive index.

        The 2D profiles are draw_XY, draw_XZ and draw_YZ.

        Args:
            kind (str, optional): "intensity", "amplitude", "phase" or "refractive_index". The
                phase only in the drawings of planes ('slices', 'projections', 'slider'), and only
                where the intensity is above percentage_intensity (kwargs) of its maximum. Defaults to 'intensity'.
            drawing (str, optional): 'volume', 'clip', 'slices', 'projections', 'slider', 'isovalue'. Defaults to 'volume'.
            has_grid (bool, optional): add grid. Defaults to False.
            filename (str, optional): saves images: html, png or svg. Defaults to ''.
            jupyter_backend (str, optional): in a notebook, None: pyvista default (see
                pv.set_jupyter_backend); 'static': png; 'html': interactive, kept when the
                notebook is saved; 'trame': interactive, needs the kernel running; 'window':
                separate vtk window, as in a .py, and the cell waits until it is closed; 'none':
                not shown. Defaults to None.
            **kwargs: options of utils_drawing3D.draw (opacity, cmap, scale, slice_center,
                camera_position, sliders, draw_borders, colorbar (False: without colorbars)...).

        Returns:
            pyvista.Plotter
        """
        import_optional("pyvista", "3d")
        from .utils_drawing3D import draw

        pl = draw(self, kind, drawing, has_grid, filename, jupyter_backend=jupyter_backend, **kwargs)
        return pl

    def draw_XYZ(self, *args, **kwargs):
        """Deprecated: use draw. It will be removed in version 2.2."""
        warnings.warn(
            "Scalar_field_XYZ.draw_XYZ is deprecated and will be removed in diffractio 2.2: use draw",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.draw(*args, **kwargs)

    def save_html(
        self,
        filename: str,
        kind: Draw_XYZ_Options = "intensity",
        drawing: str = "slices",
        logarithm: float = 0.0,
        **kwargs,
    ) -> str:
        """Saves the 3D drawing in a html file, interactive (rotate, move and zoom with the
        mouse), that is opened with any browser, without python.

        Args:
            filename (str): name of the file, with its directory (created if it does not exist).
            kind (str): "intensity", "amplitude", "phase" or "refractive_index". Defaults to 'intensity'.
            drawing (str): 'slices' or 'projections'. Volumes are not exported to html and the
                sliders need python. Defaults to 'slices'.
            logarithm (float): decades of the logarithmic scale of the intensity (see log_scale). Defaults to 0.
            **kwargs: options of draw (cmap, scale, slice_center, camera_position...).

        Returns:
            str: absolute path of the html file.
        """
        import_optional("pyvista", "3d")
        from .utils_drawing3D import save_html

        return save_html(self, filename, kind=kind, drawing=drawing, logarithm=logarithm, **kwargs)

    def video_isovalue(self, filename: str, kind: video_isovalue_Options = "refractive_index", **kwargs):
        """_summary_

        Args:
            filename (str): filename. Defaults to ''.
            kind (str, optional): "intensity" or "refractive_index". Defaults to 'refractive_index'.
        """
        import_optional("pyvista", "3d")
        from .utils_drawing3D import video_isovalue

        video_isovalue(self, filename, kind, **kwargs)

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def video_slices(
        self,
        filename: str,
        kind: Draw_XYZ_Options = "intensity",
        drawing: str = "slices",
        normal: str = "z",
        num_frames: int = 50,
        back_and_forth: bool = True,
        fps: int = 12,
        window_size: tuple[int, int] = (600, 600),
        logarithm: float = 0.0,
        **kwargs,
    ) -> str:
        """Saves a gif (or webm, mp4) with the planes of 'slices' or 'projections' moving through the field.

        The plane normal to the axis normal goes from one side of the field to the other (and back,
        if back_and_forth); the other two planes stay at slice_center. The camera does not move.

        Args:
            filename (str): name of the file, .gif, .webm or .mp4 (these two need the program ffmpeg).
            kind (str): "intensity", "amplitude", "phase" or "refractive_index".
            drawing (str): 'slices' or 'projections'.
            normal (str): 'x', 'y' or 'z': axis along which the plane moves.
            num_frames (int): positions of the plane (2 * num_frames - 2 frames with back_and_forth).
            back_and_forth (bool): if True, the plane goes and comes back, and the video loops without jumps.
            fps (int): frames per second.
            window_size (tuple[int, int]): size of the frames in pixels (width, height).
            logarithm (float): decades of the logarithmic scale of the intensity (see utils_drawing.log_scale).
            **kwargs: options of draw (slice_center, draw_borders, scale, cmap, camera_position, ...).

        Returns:
            str: absolute path of the file.

        Example:

        .. code-block:: python

            u.video_slices("focus.gif", drawing="slices", normal="z", logarithm=3, draw_borders=True)
        """
        import_optional("pyvista", "3d")
        from .utils_drawing3D import video_slices

        return video_slices(
            self, filename, kind, drawing, normal, num_frames, back_and_forth, fps, window_size, logarithm, **kwargs
        )

    @check_none("x", "y", "z", "u", raise_exception=bool_raise_exception)
    def video(
        self,
        filename: str = "",
        kind: str = "intensity",
        fps: int = 15,
        frame: bool = True,
        axis: str = "auto",
        verbose: bool = False,
        directory_name: str = "new_video",
        dpi: int = 100,
        logarithm: float = 0.0,
        normalize: bool | str = False,
    ):
        """Makes a video in the range given by self.z. Each frame is as the image of Scalar_field_XY.draw in its plane.

        Args:
            filename (str): .webm (plays in browsers, readthedocs and VS Code), .mp4 (not in VS Code), .avi, .gif
                or .png (one image per plane, in directory_name); see utils_drawing.video_writer
            kind (str): type of drawing: 'intensity', 'amplitude', 'phase' or 'real'.
            fps (int): frames per second
            frame (bool): figure with or without axis.
            verbose (bool): If True prints
            directory_name (str): directory for the frames when filename is .png
            dpi (int): resolution of the frames (100: 640x480 pixels)
            logarithm (float): if > 0, logarithmic scale with this number of decades (see utils_drawing.log_scale). It
                is not used in 'phase'.
            normalize (bool or str): False: all the planes have the same scale, so their intensities are compared.
                True or 'maximum': each plane is divided by its maximum, as in its image, so the weak planes are also seen. 'mean': each
                plane is divided by its mean. It is not used in 'phase'.
        """

        plane, limits = planes_of_video(self.u, kind, logarithm, normalize)
        cmap1 = self.CONF_DRAWING[f"color_{kind}"]
        if kind == "phase":
            cmap1 = phase_colormap(cmap1)

        file, extension = os.path.splitext(filename)
        if extension != ".png":  # .png: one image per plane z
            writer = video_writer(filename, fps)
        xmin, xmax, ymin, ymax = self.x[0], self.x[-1], self.y[0], self.y[-1]

        if frame is True:
            plt.ion()
            fig, axes = plt.subplots(nrows=1)
            ax = plt.gca()
            plt.axis(axis)
        else:
            fig = plt.figure()
            ax = fig.add_axes([0, 0, 1, 1])

        n_frames = len(self.z)
        intensity = plane(0)

        image = ax.imshow(
            intensity, interpolation="bilinear", aspect="equal", origin="lower", extent=[xmin, xmax, ymin, ymax]
        )
        image.set_cmap(cmap1)  # seismic coolwarm gist_heat
        image.set_clim(*limits)
        fig.canvas.draw()

        if extension == ".png":
            current_directory = os.getcwd()
            try:
                os.makedirs(directory_name)
                print(f"new directory: {directory_name}")
            except OSError:
                print("this directory is not new: overwrite.")

            os.chdir(directory_name)

            for i_prog in range(n_frames):
                intensity = plane(i_prog)
                image.set_array(intensity)
                text = f"z = {self.z[i_prog] / mm:2.3f} mm"
                plt.xlabel(r"x (microns)")
                plt.ylabel(r"y (microns)")
                plt.title(text)
                plt.draw()
                plt.savefig(f"{file}_{i_prog:04.0f}.png")
                if verbose:
                    print(
                        f"{i_prog} de {n_frames}: z={self.z[i_prog] / mm}, max= {intensity.max():2.2f} min={intensity.min():2.2f}",
                        end="\r",
                    )

            os.chdir(current_directory)

        else:
            with writer.saving(fig, filename, dpi):
                for i_prog in range(n_frames):
                    intensity = plane(i_prog)
                    image.set_array(intensity)
                    text = f"z = {self.z[i_prog] / mm:2.3f} mm"
                    plt.xlabel(r"x (microns)")
                    plt.ylabel(r"y (microns)")
                    plt.title(text)
                    plt.draw()
                    writer.grab_frame(facecolor="k")
                    if verbose:
                        print(
                            f"{i_prog} de {n_frames}: z={self.z[i_prog] / mm}, max= {intensity.max():2.2f} min={intensity.min():2.2f}",
                            end="\r",
                        )

        plt.close()


def _duplicate_XYZ(field):
    """Internal: deep copy of a XYZ field, mask or vector field. X, Y, Z are not copied (they would become full arrays
    in memory): they are made again as views of the new x, y, z (utils_math.grid_XYZ)."""
    grids = [getattr(field, name, None) for name in ("X", "Y", "Z")]
    memo = {id(grid): None for grid in grids if grid is not None}
    new_field = copy.deepcopy(field, memo)
    if all(grid is not None for grid in grids):
        new_field.X, new_field.Y, new_field.Z = grid_XYZ(new_field.x, new_field.y, new_field.z)
    return new_field


def _rotated_coordinates(X, Y, Z, rows, point):
    """Internal: coordinates (X - x0) a + (Y - y0) b + (Z - z0) c + x0 (and y, z) for the rows (a, b, c) of a rotation
    matrix around point (with numexpr for large grids, see utils_math.evaluate)."""
    x0, y0, z0 = point
    variables = dict(X=X, Y=Y, Z=Z, x0=x0, y0=y0, z0=z0)
    expression = "(X - x0) * a + (Y - y0) * b + (Z - z0) * c + offset"
    return tuple(
        evaluate(expression, {**variables, "a": a, "b": b, "c": c, "offset": offset})
        for (a, b, c), offset in zip(rows, point)
    )
