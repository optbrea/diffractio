# !/usr/bin/env python3


# ----------------------------------------------------------------------
# Name:        vector_fields_XY.py
# Purpose:     Class for handling vector fields in the XY plane
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


# flake8: noqa

"""
Vector_field_XY: electric field (Ex, Ey, Ez) in a plane XY.

Created with ``Diffractio("vector", "field", x=x, y=y, wavelength=wavelength)``. It is the parent of
Vector_source_XY and Vector_mask_XY.

Lengths are in micrometres (um = 1). Ex, Ey, Ez, X and Y have shape (len(y), len(x)): Ex[j, i] is the field at
(x[i], y[j]).

Main attributes:

    * x, y (numpy.array): equidistant positions.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * Ex, Ey, Ez (numpy.array): components of the electric field.
    * X, Y (numpy.array): positions of each point (numpy.meshgrid).
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear``, ``normalize``, ``cut_resample``, ``pupil``, ``apply_mask``,
      ``refractive_index_from_scalarXY``, ``get``, ``size``, ``save_data``, ``load_data``, ``to_py_pol``
    * Propagation: ``VFFT``, ``IVFFT``, ``VRS``, ``VCZT``
    * Parameters: ``intensity``, ``encircled_energy``, ``radius_encircled_energy``, ``degree_of_paraxiality``,
      ``surface_detection``
    * Drawing: ``draw``

Functions of the module: ``draw2D_XY``.
"""

import copy
import time
import warnings
from typing import NamedTuple, get_args

from matplotlib import rcParams
from py_pol.jones_matrix import Jones_matrix
from py_pol.jones_vector import Jones_vector
from scipy.fftpack import fft2, fftshift, ifft2

from .__init__ import degrees, mm, np, plt, um
from .backend import get_backend
from .config import CONF_DRAWING, Draw_Vector_XY_Options, bool_raise_exception, get_vector_options
from .scalar_fields_X import fft_axis
from .scalar_fields_XY import CZT_planes, Scalar_field_XY
from .scalar_masks_XY import Scalar_mask_XY
from .utils_common import (
    check_none,
    get_date,
    get_instance_size_MB,
    get_vector,
    is_empty,
    print_progress,
    vector_to_scalar_fields,
)
from .utils_drawing import (
    UNITS,
    add_colorbar,
    colorbar_label,
    colorbar_option,
    colorbar_setting,
    draw_edges,
    normalize_draw,
    normalize_draw_group,
    panels_layout,
    phase_colormap,
    reduce_matrix_size,
    subplots_adjust,
    tight_layout,
)
from .utils_math import (
    WPM_POWER_TOLERANCE_VECTOR,
    WPM_damping,
    absorbing_edges_option,
    cut_resample_arrays,
    extend_field,
    get_k,
    index_on_plane,
    nearest,
    nearest2,
    outside_padding,
    padded_coordinates,
    planes_with_edges,
    spline_degree,
    uniform_step,
    warn_WPM_power,
    warn_WPM_sampling,
)
from .utils_optics import degree_of_paraxiality, detect_surfaces
from .utils_optics import encircled_energy as _encircled_energy
from .utils_optics import radius_encircled_energy as _radius_encircled_energy
from .utils_rays import Rays, rays_from_plane
from .utils_save import load_into, save_object
from .utils_typing import Any, NDArrayFloat


def _aplanatic_lens(X, Y, pupil, radius: float, focal: float, xp=np):
    """Rotation and amplitude of the field in an aplanatic lens, for VFFT and IVFFT (B194).

    The light at the height r of the lens goes to the focus with sin(theta) = r / focal, as in the positions of the
    focal plane, wavelength * focal * frequency. The light with r >= focal does not reach the focus.

    Args:
        X, Y (np.array or cp.array): positions at the lens.
        pupil (np.array or cp.array): transmittance of the pupil.
        radius (float): radius of the lens.
        focal (float): focal length.
        xp (module): numpy or cupy, the module of the arrays.

    Returns:
        cos_theta, sin_theta, cos_phi, sin_phi: angles of the ray that leaves each point of the lens.
        amplitude: sqrt(cos(theta)), the apodization factor, times 1 / cos(theta), of the solid angle
            dx dy / (focal**2 cos(theta)) of the Debye integral. It is 0 outside the lens.
    """
    if radius > focal:
        warnings.warn(
            f"NA = radius / focal = {radius / focal:.3g} is larger than 1: only the light at a distance to the axis "
            "lower than focal reaches the focus.",
            stacklevel=4,
        )
    sin_theta = xp.sqrt(X**2 + Y**2) / focal
    inside = sin_theta < 1
    sin_theta = xp.where(inside, sin_theta, 0)
    cos_theta = xp.sqrt(1 - sin_theta**2)
    phi = xp.arctan2(Y, X)
    amplitude = xp.where(inside, xp.real(pupil) / xp.sqrt(cos_theta), 0)
    return cos_theta, sin_theta, xp.cos(phi), xp.sin(phi), amplitude


class FPWPM_output(NamedTuple):
    """Fields stored by Vector_field_XY.FPWPM. The parts that were not asked for are None."""

    last: Any  # Vector_field_XY: last plane
    global_view: Any  # Vector_field_XYZ, num_sampling
    roi: Any  # Vector_field_XYZ, ROI
    axis: Any  # Vector_field_Z: E along z at r_pos
    plane: Any  # Vector_field_XY at z_pos
    maximum: Any  # Vector_field_XY at the plane with the maximum intensity
    z_max: float | None


class Vector_field_XY:
    """Class for vectorial fields.

    Args:
        x (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        y (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        wavelength (float): wavelength of the incident field.
        info (str): String with info about the simulation.

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        self.y (numpy.array): linear array with equidistant positions. The number of data is preferibly 2**n.
        self.wavelength (float): wavelength of the incident field.
        self.Ex (numpy.array): Electric_x field.
        self.Ey (numpy.array): Electric_y field.
    """

    def __init__(
        self,
        x: NDArrayFloat | None = None,
        y: NDArrayFloat | None = None,
        wavelength: float | None = None,
        n_background: float = 1.0,
        info: str = "",
    ):
        self.x = x
        self.y = y
        self.wavelength = wavelength
        self.X, self.Y = np.meshgrid(x, y)
        self.n_background = n_background

        self.Ex = np.zeros_like(self.X, dtype=complex)
        self.Ey = np.zeros_like(self.X, dtype=complex)
        self.Ez = np.zeros_like(self.X, dtype=complex)

        # None while H has not been computed (the propagators VCZT, VRS and VFFT compute only E)
        self.Hx = None
        self.Hy = None
        self.Hz = None

        self.n = None
        self.borders = None

        self.reduce_matrix = "standard"  # 'None, 'standard', (5,5)
        self.type = "Vector_field_XY"
        self.info = info
        self.date = get_date()
        self.CONF_DRAWING = CONF_DRAWING

    def __str__(self):
        """Represents data from class."""

        intensity = self.intensity()
        Imin = intensity.min()
        Imax = intensity.max()

        print(f"{self.type}\n - x:  {self.x.shape},   y:  {self.y.shape},   Ex:  {self.Ex.shape}")
        print(
            f" - xmin:       {self.x[0]:2.2f} um,  xmax:      {self.x[-1]:2.2f} um,  Dx:   {self.x[1] - self.x[0]:2.2f} um"
        )
        print(
            f" - ymin:       {self.y[0]:2.2f} um,  ymay:      {self.y[-1]:2.2f} um,  Dy:   {self.y[1] - self.y[0]:2.2f} um"
        )
        print(f" - Imin:       {Imin:2.2f},     Imax:      {Imax:2.2f}")

        print(f" - wavelength: {self.wavelength:2.2f} um")
        print(f" - date:       {self.date}")
        print(f" - info:       {self.info}")

        return ""

    @check_none("x", "y", "Ex", "Ey", raise_exception=bool_raise_exception)
    def __add__(self, other, kind: str = "standard"):
        """adds two Vector_field_XY. For example two light sources or two masks

        Args:
            other (Vector_field_XY): 2nd field to add
            kind (str): instruction how to add the fields:

        Returns:
            Vector_field_XY: `E3 = E1 + E2`
        """

        EM = Vector_field_XY(self.x, self.y, self.wavelength, self.n_background)

        EM.Ex = self.Ex + other.Ex
        EM.Ey = self.Ey + other.Ey

        return EM

    @check_none("x", "y", "X", "Y", raise_exception=bool_raise_exception)
    def __rotate__(self, angle, position=None):
        """Rotation of X,Y with respect to position

        Args:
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

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the Vector_field_XY in a file .npz, .mat or .h5 (chosen by the extension).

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
        """Loads in this Vector_field_XY a file written by save_data (.npz, .mat or .h5).

        To load a file without creating the object first: Diffractio.load(filename).

        Args:
            filename (str): name of the file.
            verbose (bool): if True, prints the class, the description and the attributes loaded.

        Returns:
            (dict): information of the file: "class", "description", "date" and "diffractio_version".
        """
        return load_into(self, filename, verbose)

    @check_none("x", "y", "Ex", "Ey", raise_exception=bool_raise_exception)
    def clear(self):
        """simple - removes the field:"""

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

    def to_py_pol(self):
        """Pass diffractio vector field or mask to py_pol package for software analysis.
        Returns:
            py_pol.jones_matrix or py_pol.jones_vector

        """

        if self.type == "Vector_mask_XY":
            m0 = Jones_matrix(name="from Diffractio")
            m0.from_components((self.M00, self.M01, self.M10, self.M11))
            m0.shape = self.M00.shape
            return m0

        elif self.type in ("Vector_field_XY", "Vector_source_XY"):
            j0 = Jones_vector(name="from Diffractio")
            j0.from_components(Ex=self.Ex, Ey=self.Ey)
            return j0

    def duplicate(self, clear: bool = False):
        """Duplicates the instance,

        Args:
            clear (bool, optional): Clear the data. Defaults to False.

        Returns:
            Vector_field_XY: New instance
        """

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
            self.y,
            self.wavelength,
            self.n_background,
            kind,
            vector=True,
            evanescent=evanescent,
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

    def get(self, kind: get_vector_options, mode: str = "modulus", is_matrix: bool = True, **kwargs):
        """Takes the vector field and gives the magnitude requested.

        Args:
            kind (str): 'E', 'H', 'EH', 'fields', 'intensity', 'intensities', 'phases', 'poynting_vector',
                        'poynting_vector_averaged', 'poynting_total', 'energy_density', 'irradiance',
                        'stokes', 'params_ellipse'
            mode (str): 'modulus', 'real', 'imag', 'phase', 'dB'
            is_matrix (bool): If True returns matrices. If False, each matrix is returned as a
                scalar field of the same frame (for example Scalar_field_XY), ready to draw.
            **kwargs: additional arguments for get_vector

        Returns:
            The matrices (or scalar fields) of the kind requested. For 'E': (Ex, Ey, Ez).
            For 'fields' and 'EH': ((Ex, Ey, Ez), (Hx, Hy, Hz)), with None instead of H if it has not been computed.
        """

        data = get_vector(self, kind, mode, **kwargs)
        if is_matrix:
            return data
        return vector_to_scalar_fields(self, data)

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def pupil(
        self,
        r0: tuple[float, float] | None = None,
        radius: tuple[float, float] | None = None,
        angle: float = 0 * degrees,
    ):
        """place a pupil in the field. If r0 or radius are None, they are computed using the x,y parameters.

        Args:
            r0 (float, float): center of circle/ellipse
            radius (float, float) or (float): radius of circle/ellipse
            angle (float): angle of rotation in radians

        Example:

            pupil(r0=(0*um, 0*um), radius=(250*um, 125*um), angle=0*degrees)
        """

        if r0 in (0, None, "", []):
            x0 = (self.x[-1] + self.x[0]) / 2
            y0 = (self.y[-1] + self.y[0]) / 2
            r0 = (x0, y0)

        if radius is None:
            radiusx = (self.x[-1] - self.x[0]) / 2
            radiusy = (self.y[-1] - self.y[0]) / 2
            radius = (radiusx, radiusy)

        if isinstance(radius, (float, int, complex)):
            radiusx, radiusy = (radius, radius)
        else:
            radiusx, radiusy = radius
        radius = (radiusx, radiusy)

        x0, y0 = r0

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        pupil0 = np.zeros(np.shape(self.X))
        inside = (Xrot) ** 2 / (radiusx + 1e-15) ** 2 + (Yrot) ** 2 / (radiusy**2 + 1e-15) < 1
        pupil0[inside] = 1
        self.Ex = self.Ex * pupil0
        self.Ey = self.Ey * pupil0
        self.Ez = self.Ez * pupil0

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def apply_mask(self, u, new_field: bool = False):
        """Multiply field by binary scalar mask: self.Ex = self.Ex * u.u

        Args:
           u (Scalar_mask_XY): mask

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

    def refractive_index_from_scalarXY(self, u_xy: Scalar_mask_XY):
        """
        refractive_index_from_scalarXY. Gets the refractive index from a Scalar field and passes to a vector field.

        Obviously, the refractive index is isotropic.

        Args:
            self (Vector_field_XY): Vector_field_XY
            u_xy (Scalar_mask_XY): Scalar_mask_XY
        """
        self.n = u_xy.n

        edges = self.surface_detection(has_draw=False)

        self.borders = edges
        return edges

    @check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def intensity(self):
        """ "Returns intensity."""
        intensity = np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2 + np.abs(self.Ez) ** 2

        return intensity

    # @check_none('x', 'y', raise_exception=bool_raise_exception)
    # def RS(self,
    #        z=10*mm,
    #        n: float = 1.,
    #        new_field: bool = True,
    #        amplification=(1, 1),
    #        verbose: bool = False):
    #     """Fast-Fourier-Transform  method for numerical integration of diffraction Rayleigh-Sommerfeld formula. `Thin Element Approximation` is considered for determining the field just after the mask: :math:`\mathbf{E}_{0}(\zeta,\eta)=t(\zeta,\eta)\mathbf{E}_{inc}(\zeta,\eta)` Is we have a field of size N*M, the result of propagation is also a field N*M. Nevertheless, there is a parameter `amplification` which allows us to determine the field in greater observation planes (jN)x(jM).

    #     Args:
    #         z (float): distance to observation plane.
    #             if z<0 inverse propagation is executed
    #         n (float): refractive index
    #         new_field (bool): if False the computation goes to self.u
    #                         if True a new instance is produced
    #         amplification (int, int): number of frames in x and y direction
    #         verbose (bool): if True it writes to shell. Not implemented yet

    #     Returns:
    #         if New_field is True: Scalar_field_X, else None

    #     Note:
    #         One advantage of this approach is that it returns a quality parameter: if self.quality>1, propagation is right.

    #     References:
    #         From Applied Optics vol 45 num 6 pp. 1102-1110 (2006)
    #     """

    #     e0x, e0y, _ = self.get()

    #     # these are the components at the requested position
    #     Ex = e0x.RS(z=z,
    #                 n=n,
    #                 new_field=True,
    #                 kind='z',
    #                 amplification=amplification)
    #     Ey = e0y.RS(z=z,
    #                 n=n,
    #                 new_field=True,
    #                 kind='z',
    #                 amplification=amplification,
    #                 verbose=verbose)

    #     if new_field is True:
    #         EM = Vector_field_XY(Ex.x, Ex.y, self.wavelength)
    #         EM.Ex = Ex.u
    #         EM.Ey = Ey.u
    #         EM.Ez = np.zeros_like(EM.X)
    #         EM.x = Ex.x
    #         EM.y = Ex.y
    #         return EM

    #     else:
    #         self.Ex = Ex.u
    #         self.Ey = Ey.u
    #         self.Ez = np.zeros_like(EM.X)
    #         self.x = Ex.x
    #         self.y = Ex.y

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=False)
    def VFFT(
        self,
        radius: float,
        focal: float,
        n: float = 1.0,
        new_field: bool = False,
        shift: bool = True,
        remove0: bool = False,
        matrix: bool = False,
        has_draw: bool = False,
        device: str | None = None,
    ):
        """Vector Fast Fourier Transform (FFT) of the field.

        Ei = (Eix, Eiy, Eiz) is the local electric field vector.
        Centred transform (origin at the pixel (Ny//2, Nx//2)), and the positions at the focal plane are
        wavelength * focal * fftshift(fftfreq(N, d)), as in Scalar_field_XY.fft(focal=focal).

        The lens is aplanatic: sin(theta) = r / focal, and its numerical aperture is NA = radius / focal (in vacuum).
        The result is the integral of Richards and Wolf. If radius > focal a warning is given, and only the light
        with r < focal is used.

        Args:
            radius (float): radius of lens
            focal (float): focal
            n (float): refractive index
            matrix (bool):  if True only matrix is returned. if False, returns Scalar_field_X.
            new_field (bool): if True returns Vector_field_XY, else it puts in self.
            shift (bool):  if True, fftshift is performed.
            remove0 (bool): if True, the zero frequency of Ex and Ey is removed.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            (np.array or vector_fields_XY or None): FFT of the input field.
            Only E is computed: H of the fields returned is None.

        Reference:
            Jahn, Kornél, and Nándor Bokor. 2010. “Intensity Control of the Focal Spot by Vectorial Beam Shaping.” Optics Communications 283 (24): 4859–65. https://doi.org/10.1016/j.optcom.2010.07.030.

        TODO: Some inconsistency in the radius of the circle lower than the size of the field.
        """
        from .vector_sources_XY import Vector_source_XY

        bk = get_backend(device)
        xp = bk.xp

        circle_mask = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        circle_mask.circle(r0=(0 * um, 0 * um), radius=radius)

        # angles of the ray that leaves each point of the lens, and amplitude (0 outside the lens)
        cos_theta, sin_theta, cos_phi, sin_phi, amplitude = _aplanatic_lens(
            bk.asarray(self.X), bk.asarray(self.Y), bk.asarray(circle_mask.u), radius, focal, xp
        )

        # the lens rotates the electric field: E0 = M Ei
        M00 = cos_phi**2 * cos_theta + sin_phi**2
        M01 = sin_phi * cos_phi * cos_theta - sin_phi * cos_phi
        M02 = -sin_theta * cos_phi

        M10 = sin_phi * cos_phi * cos_theta - sin_phi * cos_phi
        M11 = sin_phi**2 * cos_theta + cos_phi**2
        M12 = -sin_theta * sin_phi

        M20 = sin_theta * cos_phi
        M21 = sin_theta * sin_phi
        M22 = cos_theta

        Eix = bk.asarray(self.Ex)
        Eiy = bk.asarray(self.Ey)
        Eiz = bk.asarray(self.Ez)

        E0x = M00 * Eix + M01 * Eiy + M02 * Eiz
        E0y = M10 * Eix + M11 * Eiy + M12 * Eiz
        E0z = M20 * Eix + M21 * Eiy + M22 * Eiz
        del M00, M01, M02, M10, M11, M12, M20, M21, M22, Eix, Eiy, Eiz

        # field at the focal plane: FFT of each component, one after the other
        # Debye integral in the coordinates of the lens: E_f = -i / (wavelength f) sum E_0 exp(-i k x x_f / f) dx dy
        dx = self.x[1] - self.x[0]
        dy = self.y[1] - self.y[0]
        factor = -1j * dx * dy / (self.wavelength * focal)
        Es = []
        for i, E0 in enumerate((E0x, E0y, E0z)):
            Ep = bk.fft2(bk.ifftshift(amplitude * E0))  # centred transform, as Scalar_field_XY.fft
            if remove0 and i < 2:  # the central point of Ez is not removed
                Ep[0, 0] = 0
            if shift:
                Ep = bk.fftshift(Ep)
            Es.append(bk.to_numpy(factor * Ep))
        Esx, Esy, Esz = Es

        if matrix is True:
            return np.stack((Esx, Esy, Esz), axis=2)

        # positions at the focal plane: wavelength * focal * frequency
        kx = fft_axis(self.x, self.wavelength, focal, shift)
        ky = fft_axis(self.y, self.wavelength, focal, shift)

        if new_field is True:
            field_output = Vector_source_XY(self.x, self.y, self.wavelength, self.n_background)
            field_output.x = kx
            field_output.y = ky

            field_output.X, field_output.Y = np.meshgrid(field_output.x, field_output.y)
            field_output.Ex = Esx
            field_output.Ey = Esy
            field_output.Ez = Esz

            return field_output

        else:
            self.Ex = Esx
            self.Ey = Esy
            self.Ez = Esz
            self.x = kx
            self.y = ky
            self.X, self.Y = np.meshgrid(self.x, self.y)

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=False)
    def IVFFT(
        self,
        radius: float,
        focal: float,
        n: float = 1.0,
        new_field: bool = False,
        matrix: bool = False,
        has_draw: bool = False,
        device: str | None = None,
    ):
        """Inverse Vector Fast Fourier Transform: the field at the lens from the field at its focal plane. It is the
        inverse of VFFT (with the same radius and focal, and remove0=False), so VFFT and then IVFFT give the field
        at the lens inside the pupil (0 outside) and its coordinates.

        Steps, the inverse of those of VFFT: centred inverse FFT of each component (divided by the factor of VFFT),
        division by the amplitude of the lens (apodization factor and solid angle) inside the pupil, and rotation of the
        electric field back (transpose of the matrix M of VFFT). The positions at the lens are
        wavelength * focal * fftshift(fftfreq(N, d)), with d the step at the focal plane. The field itself is not
        changed when new_field is True.

        Args:
            radius (float): radius of lens
            focal (float): focal
            n (float): refractive index
            matrix (bool):  if True only matrix is returned. if False, returns Vector_field_XY.
            new_field (bool): if True returns Vector_field_XY, else it puts in self.
            has_draw (bool): if True draw the field.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            (np.array or vector_fields_XY or None): field at the lens.

        Reference:
            Jahn, Kornél, and Nándor Bokor. 2010. “Intensity Control of the Focal Spot by Vectorial Beam Shaping.” Optics Communications 283 (24): 4859–65. https://doi.org/10.1016/j.optcom.2010.07.030.
        """

        from diffractio.vector_sources_XY import Vector_source_XY

        bk = get_backend(device)
        xp = bk.xp

        # positions at the lens
        x_lens = fft_axis(self.x, self.wavelength, focal)
        y_lens = fft_axis(self.y, self.wavelength, focal)
        X, Y = np.meshgrid(x_lens, y_lens)

        # angles and amplitude of the lens, as in VFFT
        circle_mask = Scalar_mask_XY(x_lens, y_lens, self.wavelength, self.n_background)
        circle_mask.circle(r0=(0 * um, 0 * um), radius=radius)
        cos_theta, sin_theta, cos_phi, sin_phi, amplitude = _aplanatic_lens(
            bk.asarray(X), bk.asarray(Y), bk.asarray(circle_mask.u), radius, focal, xp
        )
        del X, Y
        inside = amplitude > 0
        amplitude = xp.where(inside, amplitude, 1)

        # field just after the lens: centred inverse FFT of each component, divided by the amplitude
        # factor of VFFT, with the steps at the lens
        factor = -1j * (x_lens[1] - x_lens[0]) * (y_lens[1] - y_lens[0]) / (self.wavelength * focal)
        E0 = []
        for E in (self.Ex, self.Ey, self.Ez):
            Ep = bk.fftshift(bk.ifft2(bk.ifftshift(bk.asarray(E)))) / factor
            E0.append(xp.where(inside, Ep / amplitude, 0))
        E0x, E0y, E0z = E0
        del E0, amplitude

        # the lens rotates the electric field back: Ei = M^T E0, with M of VFFT
        M00 = cos_phi**2 * cos_theta + sin_phi**2
        M01 = sin_phi * cos_phi * cos_theta - sin_phi * cos_phi
        M02 = -sin_theta * cos_phi
        M10 = sin_phi * cos_phi * cos_theta - sin_phi * cos_phi
        M11 = sin_phi**2 * cos_theta + cos_phi**2
        M12 = -sin_theta * sin_phi
        M20 = sin_theta * cos_phi
        M21 = sin_theta * sin_phi
        M22 = cos_theta

        Esx = bk.to_numpy(M00 * E0x + M10 * E0y + M20 * E0z)
        Esy = bk.to_numpy(M01 * E0x + M11 * E0y + M21 * E0z)
        Esz = bk.to_numpy(M02 * E0x + M12 * E0y + M22 * E0z)

        if matrix is True:
            return np.stack((Esx, Esy, Esz), axis=2)

        if new_field is True:
            field_output = Vector_source_XY(x_lens, y_lens, self.wavelength, self.n_background)
            field_output.Ex = Esx
            field_output.Ey = Esy
            field_output.Ez = Esz
            return field_output
        else:
            self.Ex = Esx
            self.Ey = Esy
            self.Ez = Esz
            self.x = x_lens
            self.y = y_lens
            self.X, self.Y = np.meshgrid(self.x, self.y)

    @check_none("x", "y", raise_exception=False)
    def VRS(
        self,
        z: float,
        n: float | None = None,
        new_field: bool = True,
        verbose: bool = False,
        amplification: tuple[int, int] = (1, 1),
        device: str | None = None,
    ):
        """Fast-Fourier-Transform  method for numerical integration of diffraction Vector Rayleigh-Sommerfeld formula.

        Ye et al. 2013, with G = exp(ikR)/R and R the distance from each input point to each output point:

            Ex = RS of Ex0 with the kernel dG/dz (kind='z'), and the same for Ey,
            Ez = -(RS of Ex0 with the kernel dG/dx (kind='x') + RS of Ey0 with dG/dy (kind='y')).

        The kernels dG/dx and dG/dy are proportional to (x - x')/R and (y - y')/R: the direction from
        each input point to each output point. The propagated field is transverse (div E = 0).

        Args:
            z (float): distance to observation plane.
                if z<0 inverse propagation is executed
            n (float | None): refractive index of the medium. If None, self.n_background.
            new_field (bool): if False the computation goes to self. If True a new instance is produced
                (and self is not changed).
            verbose (bool): if True it writes the quality of the sampling to shell.
            amplification (int, int): number of output windows in x and y (see Scalar_field_XY.RS).
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            if new_field is True: Vector_field_XY, else None
            Only E is computed: H of the fields returned is None.

        References:

            H. Ye, C.-W. Qiu, K. Huang, J. Teng, B. Luk’yanchuk, y S. P. Yeo, «Creation of a longitudinally polarized subwavelength hotspot with an ultra-thin planar lens: vectorial Rayleigh–Sommerfeld method», Laser Phys. Lett., vol. 10, n.º 6, p. 065004, jun. 2013.
            DOI: 10.1088/1612-2011/10/6/065004
            http://stacks.iop.org/1612-202X/10/i=6/a=065004?key=crossref.890761f053b56d7a9eeb8fc6da4d9b4e
        """

        if n is None:
            n = self.n_background
        e0x = Scalar_field_XY(self.x, self.y, self.wavelength, n)
        e0x.u = self.Ex
        e0y = Scalar_field_XY(self.x, self.y, self.wavelength, n)
        e0y.u = self.Ey

        options = dict(z=z, n=n, new_field=True, verbose=verbose, amplification=amplification, device=device)
        Ex = e0x.RS(kind="z", **options)
        Ey = e0y.RS(kind="z", **options)
        Ez_x = e0x.RS(kind="x", **options)
        Ez_y = e0y.RS(kind="y", **options)
        Ez = -(Ez_x.u + Ez_y.u)

        if new_field is True:
            EM = Vector_field_XY(Ex.x, Ex.y, self.wavelength, n)
            EM.Ex = Ex.u
            EM.Ey = Ey.u
            EM.Ez = Ez
            return EM

        self.x = Ex.x
        self.y = Ex.y
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self.Ex = Ex.u
        self.Ey = Ey.u
        self.Ez = Ez

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def VCZT(self, z, xout=None, yout=None, verbose: bool = False, device: str | None = None, check: bool = False):
        """Vector Z Chirped Transform algorithm (VCZT): vector Rayleigh-Sommerfeld propagation (as VRS, Ye 2013)
        to an output window of any size and position, with the chirp z-transform (see Scalar_field_XY.CZT).

            Ex = CZT[Ex0],   Ey = CZT[Ey0],   Ez = -(RS_x[Ex0] + RS_y[Ey0])

        RS_x and RS_y are the convolutions with the kernels dG/dx = dG/dz (x - x') / z and dG/dy = dG/dz (y - y') / z, so
        RS_x[Ex0] = (x CZT[Ex0] - CZT[x' Ex0]) / z, and the same for y: Ez is computed with two more CZT.
        The propagated field is transverse (div E = 0).

        Args:
            z (float or np.array): diffraction distance
            xout (float or np.array): x array with positions of the output plane (equispaced)
            yout (float or np.array): y array with positions of the output plane (equispaced)
            verbose (bool): If True it prints the time.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            check (bool): If True, the result is compared (Ex and Ey) with the direct sum of RS at a few output points (in the plane with the smallest ``|z|``) and a warning is given if the error is larger than 5 %: z too short for the approximation of CZT. It costs about as much as CZT, or more for large fields.

        Returns:
            One z: (Ex, Ey, Ez) complex numbers at one point, Vector_field_X for a line in x or in y,
            Vector_field_XY for a plane.
            Several z: Vector_field_Z at one point, Vector_field_XZ for a line in x or in y,
            Vector_field_XYZ for a plane.
            Only E is computed: H of the fields returned is None.

        References:
            - Hu, Yanlei, et al. "Efficient full-path optical calculation of scalar and vector diffraction using the
              Bluestein method." Light: Science & Applications 9.1 (2020): 119.
            - H. Ye et al., Laser Phys. Lett. 10, 065004 (2013). DOI: 10.1088/1612-2011/10/6/065004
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
        bk = get_backend(device)

        def czt(u, check_u=False):
            # shape (num_z, num_y, num_x); check_u: warning if z is too short for CZT (only for Ex and Ey)
            # the light propagates in the medium n_background (see Scalar_field_XY.CZT)
            return CZT_planes(u, self.x, self.y, self.wavelength / self.n_background, zs, xs, ys, bk, check_u)

        X_out, Y_out, Z = xs[None, None, :], ys[None, :, None], zs[:, None, None]
        Ex = czt(self.Ex, check)
        Ey = czt(self.Ey, check)
        Ez = -(X_out * Ex - czt(self.X * self.Ex) + Y_out * Ey - czt(self.Y * self.Ey)) / Z

        if verbose:
            print(f"VCZT: num x, num y, num z = {num_x}, {num_y}, {num_z}, time = {time.time() - time1:2.4f} s")

        if num_z == 1:
            if num_x == 1 and num_y == 1:
                return Ex[0, 0, 0], Ey[0, 0, 0], Ez[0, 0, 0]
            if num_y == 1:
                from diffractio.vector_fields_X import Vector_field_X

                E_out = Vector_field_X(xs, self.wavelength, self.n_background)
                E_out.Ex, E_out.Ey, E_out.Ez = Ex[0, 0, :], Ey[0, 0, :], Ez[0, 0, :]
                return E_out
            if num_x == 1:
                from diffractio.vector_fields_X import Vector_field_X

                E_out = Vector_field_X(ys, self.wavelength, self.n_background)
                E_out.Ex, E_out.Ey, E_out.Ez = Ex[0, :, 0], Ey[0, :, 0], Ez[0, :, 0]
                return E_out
            E_out = Vector_field_XY(xs, ys, self.wavelength, self.n_background)
            E_out.Ex, E_out.Ey, E_out.Ez = Ex[0], Ey[0], Ez[0]
            return E_out

        if num_x == 1 and num_y == 1:
            from diffractio.vector_fields_Z import Vector_field_Z

            E_out = Vector_field_Z(zs, self.wavelength, self.n_background)
            E_out.Ex, E_out.Ey, E_out.Ez = Ex[:, 0, 0], Ey[:, 0, 0], Ez[:, 0, 0]
            return E_out
        if num_y == 1 or num_x == 1:
            from diffractio.vector_fields_XZ import Vector_field_XZ

            line = (slice(None), 0, slice(None)) if num_y == 1 else (slice(None), slice(None), 0)
            E_out = Vector_field_XZ(xs if num_y == 1 else ys, zs, self.wavelength, self.n_background)
            E_out.Ex, E_out.Ey, E_out.Ez = Ex[line], Ey[line], Ez[line]
            return E_out

        from diffractio.vector_fields_XYZ import Vector_field_XYZ

        E_out = Vector_field_XYZ(xs, ys, zs, self.wavelength, self.n_background)
        # shape (num_z, num_y, num_x)
        E_out.Ex, E_out.Ey, E_out.Ez = Ex, Ey, Ez
        return E_out

    @check_none("x", "y", "Ex", "Ey", raise_exception=bool_raise_exception)
    def FPWPM(
        self,
        fn,
        zs: NDArrayFloat,
        num_sampling: tuple[int, int, int] | None = None,
        ROI: tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat] | None = None,
        r_pos: tuple[float, float] | None = None,
        z_pos: float | None = None,
        get_maximum: bool = True,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        verbose: bool = False,
        kappa: float = 0.0,
        device: str | None = None,
    ) -> FPWPM_output:
        """Fast Polarized Wave Propagation Method (FPWPM) without storing the volume, for windows and samplings that do
        not fit in the memory, as Scalar_field_XY.WPM. It gives the same field as Vector_field_XYZ.FPWPM (see there the
        method), but only the last plane and the parts asked for are kept.

        Ez and H are computed only at the planes where they are stored: with get_maximum=False and r_pos=None each
        step is up to 3 times faster.

        Args:
            fn (function): fn(x, y, z, wavelength) returns the refractive index at the plane z (an array of one
                element): a number or an array with shape (len(y), len(x)), axes of length 1 allowed (as
                np.meshgrid(x, y, z) or utils_math.grid_XYZ(x, y, z)). Arrays of CuPy are also valid with the GPU, and
                avoid copies. The index at zs[j] is that of the interval between zs[j - 1] and zs[j].
            zs (np.array): equispaced positions z. The field is at zs[0].
            num_sampling (int, int, int) or None: (len_x, len_y, len_z) of the global view, a small Vector_field_XYZ.
            ROI (np.array, np.array, np.array) or None: positions x, y and z of a region of interest, stored in a
                Vector_field_XYZ (the nearest points of the simulation).
            r_pos (float, float) or None: position (x, y) where E is stored along z. H is not computed.
            z_pos (float or None): position of a plane that is stored.
            get_maximum (bool): If True, the plane with the maximum intensity, ``|Ex|^2 + |Ey|^2 + |Ez|^2``, is stored.
            absorbing_edges (bool, float, np.array or str): True (absorbing edges at all the planes), False (none),
                the position z from which they are used, or 0 or 1 for each plane z. With True the absorbing
                mask lies inside the window and the field near the edges is lost. 'outside': the window is
                extended (by utils_math.OUTSIDE_FACTOR, 1.5 by default), with the refractive index given there by fn,
                and the result is cut back to the window: the whole window is valid, at a higher cost.
            pow_edge (float): If absorbing_edges, power of the supergaussian.
            verbose (bool): If True prints information.
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest refractive
                index (see WPM_damping). With TM light and curved surfaces of high contrast use kappa ~ 0.05.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend). The field
                stays in the device; only the stored parts are moved to the computer.

        Returns:
            FPWPM_output, a tuple with names: last (Vector_field_XY), global_view (Vector_field_XYZ), roi
            (Vector_field_XYZ), axis (Vector_field_Z), plane (Vector_field_XY), maximum (Vector_field_XY) and z_max
            (float). None: not asked for. The fields have E, H (except axis) and the refractive index n.

        Example:
            output = E0.FPWPM(fn, zs, z_pos=100 * um, get_maximum=False, device="gpu")
            output.last.draw("EH")

        References:
            M. Wende et al., Opt. Express 30(22), 40161-40173 (2022). https://doi.org/10.1364/OE.469178
        """
        from .vector_fields_XYZ import FPWPM_schmidt_kernel, Vector_field_XYZ
        from .vector_fields_XZ import _poynting_flux

        absorbing_edges = absorbing_edges_option(absorbing_edges, None)
        outside = isinstance(absorbing_edges, str) and absorbing_edges == "outside"
        pad_x = outside_padding(len(self.x)) if outside else 0
        pad_y = outside_padding(len(self.y)) if outside else 0
        x = padded_coordinates(self.x, pad_x)
        y = padded_coordinates(self.y, pad_y)
        shape = len(y), len(x)
        window = (slice(pad_y, pad_y + len(self.y)), slice(pad_x, pad_x + len(self.x)))
        zs = np.asarray(zs, dtype=float)
        dz = uniform_step(zs, "FPWPM")
        num_z = len(zs)
        k0 = 2 * np.pi / self.wavelength

        bk = get_backend(device)
        xp = bk.xp
        kx, ky = bk.asarray(get_k(x, flavour="+")), bk.asarray(get_k(y, flavour="+"))
        k_perp = xp.sqrt(kx[None, :] ** 2 + ky[:, None] ** 2) if kappa else None
        has_filter = planes_with_edges(True if outside else absorbing_edges, zs)
        edge_x, edge_y = (
            np.exp(-((np.abs(axis - (axis[-1] + axis[0]) / 2) / (0.95 * (axis[-1] - axis[0]) / 2)) ** pow_edge))
            for axis in (x, y)
        )
        filter_function = bk.asarray((edge_y[:, None] * edge_x[None, :]) ** 2)  # squared, as in Vector_field_XYZ
        cache = {}  # coefficients of each pair of indexes, computed once

        def step(E, n1, n2, num_outputs, has_edges):
            damping = WPM_damping(k_perp, n2, k0, dz, kappa, xp)
            E, H = FPWPM_schmidt_kernel(
                *E, n1, n2, k0, kx, ky, self.wavelength, dz, damping, bk, cache=cache, num_outputs=num_outputs
            )
            return tuple(e * filter_function if has_edges else e for e in (*E, *H))

        def index_at(z):
            return index_on_plane(fn(x, y, np.array([z]), self.wavelength), shape, "fn(x, y, z, wavelength)")

        names = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")

        def to_plane(field, n):
            output = Vector_field_XY(self.x, self.y, self.wavelength, self.n_background)
            for name, component in zip(names, field):
                setattr(output, name, bk.to_numpy(component[window]))
            output.n = bk.to_numpy(n[window]).astype(complex)
            return output

        # parts stored in volumes: (field, indexes along y and x, plane of each z). B69
        def volume(x_out, y_out, z_out):
            output = Vector_field_XYZ(
                np.asarray(x_out), np.asarray(y_out), np.asarray(z_out), self.wavelength, self.n_background
            )
            for name in names:
                setattr(output, name, np.zeros(output.Ex.shape, dtype=complex))
            output.n = np.ones(output.Ex.shape, dtype=complex)
            rows = bk.asarray(nearest2(y, y_out)[0])[:, None]
            columns = bk.asarray(nearest2(x, x_out)[0])[None, :]
            volumes.append((output, (rows, columns), nearest2(zs, z_out)[0]))
            return output

        volumes = []
        global_view = roi = axis = plane = maximum = z_max = None
        if num_sampling is not None:
            ends = (self.x, self.y, zs)
            global_view = volume(*(np.linspace(a[0], a[-1], num) for a, num in zip(ends, num_sampling)))
        if ROI is not None:
            roi = volume(*ROI)
        if r_pos is not None:
            from .vector_fields_Z import Vector_field_Z

            axis = Vector_field_Z(zs, self.wavelength, self.n_background)
            pixel = nearest(y, r_pos[1])[0], nearest(x, r_pos[0])[0]
        j_plane = nearest(zs, z_pos)[0] if z_pos is not None else -1
        complete = np.zeros(num_z, dtype=bool)  # planes where H is needed
        complete[[0, -1]] = True
        if z_pos is not None:
            complete[j_plane] = True
        for *_, planes in volumes:
            complete[planes] = True

        t1 = time.time()
        E = tuple(bk.asarray(extend_field(e, (pad_y, pad_x))) for e in (self.Ex, self.Ey))
        n2 = bk.asarray(index_at(zs[0]))
        lines = np.zeros((num_z, len(x) + 1 + len(y)))  # index along two lines, to check the step dz
        I_max, before_maximum = -1.0, None
        fluxes, homogeneous, energies = [], [], []

        for j in range(num_z):
            if j == 0:  # Ez and H of the incident field, in the medium n[0]
                field = FPWPM_schmidt_kernel(*E, n2, n2, k0, kx, ky, self.wavelength, 0, 1.0, bk)
                field = *E, field[0][2], *field[1]
            else:
                n1, n2 = n2, bk.asarray(index_at(zs[j]))
                num_outputs = 6 if complete[j] else 3 if (get_maximum or axis is not None) else 2
                E_before = E
                field = step(E, n1, n2, num_outputs, has_filter[j])
                E = field[:2]

            lines[j, : len(x)] = bk.to_numpy(n2[shape[0] // 2].real)
            lines[j, len(x) + 1 :] = bk.to_numpy(n2[:, shape[1] // 2].real)
            transverse = xp.abs(E[0]) ** 2 + xp.abs(E[1]) ** 2
            energies.append(float(xp.sum(n2.real * transverse)))
            if j in (0, num_z - 1):
                fluxes.append(float(_poynting_flux(field[:2], field[3:5], axis=(0, 1))))
                homogeneous.append(bool(xp.all(n2 == n2[0, 0])) and (j == 0 or bool(xp.all(n1 == n2))))

            if axis is not None:
                axis.Ex[j], axis.Ey[j], axis.Ez[j] = (complex(e[pixel]) for e in field[:3])
            if j == j_plane:
                plane = to_plane(field, n2)
            for output, pixels, planes in volumes:
                for i in np.flatnonzero(planes == j):
                    for name, component in zip(names, field):
                        getattr(output, name)[i] = bk.to_numpy(component[pixels])
                    output.n[i] = bk.to_numpy(n2[pixels])
            if get_maximum:
                intensity = float(xp.max((transverse + xp.abs(field[2]) ** 2)[window]))
                if intensity > I_max:
                    I_max, z_max = intensity, float(zs[j])
                    if len(field) == 6:
                        maximum, before_maximum = to_plane(field, n2), None
                    else:  # H is computed at the end, repeating the step only at this plane
                        before_maximum = E_before, n1, n2, 6, has_filter[j]
            if j == num_z - 1:
                last = to_plane(field, n2)
            if verbose and j > 0:
                print_progress(j, num_z - 1)

        if before_maximum is not None:
            maximum = to_plane(step(*before_maximum), before_maximum[2])
        cache.clear()
        bk.free_memory()

        if verbose:
            t2 = time.time()
            print(f"Time = {t2 - t1:2.2f} s, time/loop = {(t2 - t1) / num_z * 1000:2.4} ms")
        warn_WPM_sampling(lines, self.wavelength, dz, axis_z=0, method="FPWPM", verbose=verbose)
        growth = 0.0
        if all(homogeneous):
            growth = warn_WPM_power(np.array(fluxes[1:]), fluxes[0], WPM_POWER_TOLERANCE_VECTOR, "FPWPM")
        if growth <= WPM_POWER_TOLERANCE_VECTOR:
            warn_WPM_power(np.array(energies), energies[0], 1.0, "FPWPM")
        return FPWPM_output(last, global_view, roi, axis, plane, maximum, z_max)

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def to_rays(
        self,
        z0: float = 0.0,
        num_rays: int | tuple[int, int] = 400,
        seeds: str = "power",
        window: float | None = None,
    ) -> Rays:
        """Rays at this plane, as Vector_field_XYZ.to_rays, e.g. from the planes given by FPWPM. H is needed.

        Args:
            z0 (float): position z of the plane.
            num_rays, seeds, window: see Vector_field_XYZ.to_rays.

        Returns:
            Rays
        """
        if self.Hx is None:
            raise ValueError("to_rays needs the fields E and H: use FPWPM before")
        E, H = (self.Ex, self.Ey, self.Ez), (self.Hx, self.Hy, self.Hz)
        n = np.full(self.Ex.shape, self.n_background) if self.n is None else self.n
        return rays_from_plane(E, H, n, self.x, self.y, z0, self.wavelength, num_rays, seeds, window)

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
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

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def cut_resample(
        self,
        x_limits: tuple[float, float] | None = None,
        y_limits: tuple[float, float] | None = None,
        num_points: int | tuple[int, int] | None = None,
        new_field: bool = False,
        interp_kind: tuple[int, int] = (3, 1),
    ):
        """Cuts the field (E, H and n) to the region x_limits, y_limits and, with num_points, resamples it.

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
            new_field (bool): if True returns a new Vector_field_XY; if False the field is changed.
            interp_kind (int, int): degree of the spline of the field: 1 (linear), 3 (cubic) or 5 (quintic). The
                second number is not used.

        Returns:
            Vector_field_XY if new_field is True, else None.
        """
        if np.ndim(num_points) == 1 and len(num_points) == 2:
            num_points = (num_points[1], num_points[0])  # in the order of the arrays (y, x)
        (y_new, x_new), arrays = cut_resample_arrays(
            [self.y, self.x],
            {"Ex": self.Ex, "Ey": self.Ey, "Ez": self.Ez, "Hx": self.Hx, "Hy": self.Hy, "Hz": self.Hz, "n": self.n},
            [y_limits, x_limits],
            num_points,
            spline_degree(interp_kind),
        )

        if new_field is True:
            field = Vector_field_XY(x=x_new, y=y_new, wavelength=self.wavelength, n_background=self.n_background)
            for name, values in arrays.items():  # H and n stay None if they have not been computed
                setattr(field, name, values)
            return field

        self.x, self.y = x_new, y_new
        self.X, self.Y = np.meshgrid(x_new, y_new)
        for name, values in arrays.items():  # H and n stay None if they have not been computed
            setattr(self, name, values)
        self.borders = None  # the borders of the old region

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

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: Draw_Vector_XY_Options = "intensity",
        logarithm: float = 0,
        normalize: bool = False,
        cut_value: float | None = None,
        draw_borders: bool = True,
        num_ellipses: tuple[int, int] = (21, 21),
        amplification: float = 0.5,
        filename: str = "",
        draw: bool = True,
        colorbar: bool | str | None = True,
        scale: str = "scaled",
        **kwargs,
    ):
        """Draws electromagnetic field

        Args:
            kind (str):  'intensity', 'intensities', intensities_rz, 'phases', fields', 'stokes', 'param_ellipse', 'ellipses'
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
            num_ellipses (int, int): number of ellipses along x and y in 'ellipses'. Defaults to (21, 21)
            amplification (float): amplification of ellipses
            filename (str): if not '' stores drawing in file,
            colorbar (bool, str or None): False or None: without colorbars; True: the usual orientation (vertical,
                at the right, for 'intensity' and 'ellipses'; horizontal, below the images, for the others,
                B180); 'vertical' or 'horizontal'. B153
            scale (str): aspect of the axes: 'scaled' (default, the same scale in x and y), 'auto' (fills the
                figure), 'equal'... B179
            **kwargs: options of each kind. For 'stokes', layout: rows and columns of the panels, as (2, 2) or '2x2'
                (default: in a row).
        """
        # one image (intensity, ellipses): vertical colorbar at its right; several images: horizontal (B180)
        usual = "vertical" if kind in ("intensity", "ellipses") else "horizontal"
        orientation = colorbar_option(
            colorbar, usual, "Vector_field_XY.draw", colorbar_kind=kwargs.pop("colorbar_kind", None)
        )
        if self.n is not None:
            self.surface_detection()

        draw_borders = 0
        if draw is True:
            with colorbar_setting(orientation):
                if kind == "intensity":
                    id_fig = self.__draw_intensity__(logarithm, normalize, cut_value, scale=scale, **kwargs)
                elif kind == "intensities":
                    id_fig = self.__draw_intensities__(logarithm, normalize, cut_value, scale=scale, **kwargs)

                elif kind == "intensities_rz":
                    id_fig = self.__draw_intensities_rz__(logarithm, normalize, cut_value, scale=scale, **kwargs)

                elif kind == "phases":
                    id_fig = self.__draw_phases__(scale=scale, **kwargs)

                elif kind == "EH":
                    id_fig = self.__draw_EH__(logarithm, normalize, cut_value, scale=scale, **kwargs)

                elif kind == "E2H2":
                    id_fig = self.__draw_E2H2__(logarithm, normalize, cut_value, scale=scale, **kwargs)

                elif kind == "fields":
                    id_fig = self.__draw_fields__(logarithm, normalize, cut_value, scale=scale, **kwargs)

                elif kind == "stokes":
                    id_fig = self.__draw_stokes__(logarithm, normalize, cut_value, scale=scale, **kwargs)

                elif kind in ("param_ellipses", "param_ellipse"):
                    id_fig = self.__draw_param_ellipse__(scale=scale, **kwargs)

                elif kind == "ellipses":
                    id_fig = self.__draw_ellipses__(logarithm, normalize, cut_value, num_ellipses, amplification, scale=scale, **kwargs)

                else:
                    raise ValueError(f"draw: kind {kind!r} does not exist. Use one of {get_args(Draw_Vector_XY_Options)}")

                if filename != "":
                    plt.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)

                return id_fig

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_intensity__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders: bool = False,
        color_intensity: str | None = None,
        scale: str = "scaled",
        **kwargs,
    ):
        """Draws the intensity

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """
        if color_intensity is None:
            color_intensity = CONF_DRAWING["color_intensity"]

        intensity = self.get("intensity")

        intensity = reduce_matrix_size(self.reduce_matrix, self.x, self.y, intensity)

        intensity = normalize_draw(intensity, logarithm, normalize, cut_value)

        plt.figure()
        h1 = plt.subplot(1, 1, 1)
        self.__draw1__(intensity, color_intensity, "", label=colorbar_label(r"$|E|^2$", UNITS["E2"], logarithm, normalize), scale=scale)
        draw_edges(self, plt, draw_borders, **kwargs)
        subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
        tight_layout()
        return h1

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_phases__(
        self, color_phase: str | None = None, draw_borders: bool = False, scale: str = "scaled", **kwargs
    ):
        """internal function: draws intensity X,Y.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """
        if color_phase is None:
            color_phase = CONF_DRAWING["color_phase"]
        percentage_intensity = CONF_DRAWING["percentage_intensity"]
        percentage_Ez = CONF_DRAWING["percentage_Ez"]

        Ex_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ex)
        Ey_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ey)
        Ez_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ez)
        tx, ty = rcParams["figure.figsize"]

        intensity1 = np.abs(Ex_r) ** 2
        intensity2 = np.abs(Ey_r) ** 2
        intensity3 = np.abs(Ez_r) ** 2

        intensity_max = np.max((intensity1.max(), intensity2.max(), intensity3.max()))

        if intensity3.max() < percentage_Ez * intensity_max:
            plt.figure(figsize=(2 * tx, ty))

            h1 = plt.subplot(1, 2, 1)

            phase = np.angle(Ex_r)
            intensity = np.abs(Ex_r) ** 2

            phase[intensity < percentage_intensity * (intensity.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_x$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)

            h2 = plt.subplot(1, 2, 2)

            phase = np.angle(Ey_r)
            intensity = np.abs(Ey_r) ** 2

            phase[intensity < percentage_intensity * (intensity.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_y$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)

            subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            tight_layout()
            plt.ylabel("")
            plt.gca().set_yticks([])
            rcParams["figure.figsize"] = tx, ty

            return h1, h2
        else:
            plt.figure(figsize=(3 * tx, ty))

            h1 = plt.subplot(1, 3, 1)

            phase = np.angle(Ex_r)
            intensity = np.abs(Ex_r) ** 2

            phase[intensity < percentage_intensity * (intensity.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_x$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)

            h2 = plt.subplot(1, 3, 2)

            phase = np.angle(Ey_r)
            intensity = np.abs(Ey_r) ** 2

            phase[intensity < percentage_intensity * (intensity.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_y$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)
            plt.ylabel("")
            plt.gca().set_yticks([])

            h3 = plt.subplot(1, 3, 3)

            phase = np.angle(Ez_r)
            intensity = np.abs(Ez_r) ** 2

            phase[intensity < percentage_intensity * (intensity.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_z$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)
            plt.ylabel("")
            plt.gca().set_yticks([])
            subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            tight_layout()
            rcParams["figure.figsize"] = tx, ty

            return h1, h2, h3

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=False)
    def __draw_intensities__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders: bool = False,
        color_intensity: str | None = None,
        scale: str = "scaled",
        **kwargs,
    ):
        """internal function: draws phase X,Y, Z.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """
        if color_intensity is None:
            color_intensity = CONF_DRAWING["color_intensity"]
        percentage_Ez = CONF_DRAWING["percentage_Ez"]

        Ex_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ex)
        Ey_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ey)
        Ez_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ez)
        tx, ty = rcParams["figure.figsize"]

        intensity1 = np.abs(Ex_r) ** 2

        intensity2 = np.abs(Ey_r) ** 2

        intensity3 = np.abs(Ez_r) ** 2
        intensity1, intensity2, intensity3 = normalize_draw_group(
            (intensity1, intensity2, intensity3), logarithm, normalize, cut_value
        )

        intensity_max = np.max((intensity1.max(), intensity2.max(), intensity3.max()))

        if intensity3.max() < percentage_Ez * intensity_max:
            plt.figure(figsize=(tx, ty))

            h1 = plt.subplot(1, 2, 1)

            self.__draw1__(intensity1, color_intensity, r"$I_x$", label=colorbar_label(r"$|E_x|^2$", UNITS["E2"], logarithm, normalize), scale=scale)
            plt.clim(0, intensity_max)

            h2 = plt.subplot(1, 2, 2)

            self.__draw1__(intensity2, color_intensity, r"$I_y$", label=colorbar_label(r"$|E_y|^2$", UNITS["E2"], logarithm, normalize), scale=scale)
            plt.clim(0, intensity_max)

            plt.ylabel("")
            plt.gca().set_yticks([])

            subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            tight_layout()
            return h1, h2, None
        else:
            plt.figure(figsize=(1.5 * tx, 1 * ty))

            h1 = plt.subplot(1, 3, 1)

            self.__draw1__(intensity1, color_intensity, r"$I_x$", label=colorbar_label(r"$|E_x|^2$", UNITS["E2"], logarithm, normalize), scale=scale)
            # plt.clim(0, intensity_max)

            h2 = plt.subplot(1, 3, 2)

            self.__draw1__(intensity2, color_intensity, r"$I_y$", label=colorbar_label(r"$|E_y|^2$", UNITS["E2"], logarithm, normalize), scale=scale)
            # plt.clim(0, intensity_max)

            plt.ylabel("")
            plt.gca().set_yticks([])

            h3 = plt.subplot(1, 3, 3)

            self.__draw1__(intensity3, color_intensity, r"$I_z$", label=colorbar_label(r"$|E_z|^2$", UNITS["E2"], logarithm, normalize), scale=scale)
            # plt.clim(0, intensity_max)

            plt.ylabel("")
            plt.gca().set_yticks([])

            subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            tight_layout()
            return h1, h2, h3

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_intensities_rz__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders: bool = False,
        color_intensity: str | None = None,
        scale: str = "scaled",
        **kwargs,
    ):
        """internal function: draws intensity X,Y.

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            cut_value (float): If not None, cuts the maximum intensity to this value
        """
        if color_intensity is None:
            color_intensity = CONF_DRAWING["color_intensity"]

        Ex_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ex)
        Ey_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ey)
        Ez_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ez)
        tx, ty = rcParams["figure.figsize"]

        intensity_r = np.abs(Ex_r) ** 2 + np.abs(Ey_r) ** 2

        intensity_z = np.abs(Ez_r) ** 2
        intensity_r, intensity_z = normalize_draw_group((intensity_r, intensity_z), logarithm, normalize, cut_value)

        intensity_max = np.max((intensity_r, intensity_z))

        plt.figure(figsize=(tx, ty))

        h1 = plt.subplot(1, 2, 1)

        self.__draw1__(intensity_r, color_intensity, "$I_r$", label=colorbar_label(r"$|E_x|^2 + |E_y|^2$", UNITS["E2"], logarithm, normalize), scale=scale)
        plt.clim(0, intensity_max)

        h2 = plt.subplot(1, 2, 2)

        self.__draw1__(intensity_z, color_intensity, r"$I_z$", label=colorbar_label(r"$|E_z|^2$", UNITS["E2"], logarithm, normalize), scale=scale)
        plt.clim(0, intensity_max)  # the same scale as I_r: a weak Ez is drawn weak (B119)
        plt.ylabel("")
        plt.gca().set_yticks([])

        subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
        tight_layout()
        return h1, h2

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_fields__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders: bool = False,
        color_intensity: str | None = None,
        color_phase: str | None = None,
        scale: str = "scaled",
        **kwargs,
    ):
        """__internal__: draws amplitude and phase in 2x2 drawing

        Args:
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale)
            normalize (bool): If True, max(intensity)=1
            title (str): title of figure
            cut_value (float): If not None, cuts the maximum intensity to this value

        """
        if color_intensity is None:
            color_intensity = CONF_DRAWING["color_intensity"]
        if color_phase is None:
            color_phase = CONF_DRAWING["color_phase"]
        percentage_intensity = CONF_DRAWING["percentage_intensity"]
        percentage_Ez = CONF_DRAWING["percentage_Ez"]
        Ex_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ex)
        Ey_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ey)
        Ez_r = reduce_matrix_size(self.reduce_matrix, self.x, self.y, self.Ez)

        amplitude1 = np.sqrt(np.abs(Ex_r) ** 2)

        amplitude2 = np.sqrt(np.abs(Ey_r) ** 2)

        amplitude3 = np.sqrt(np.abs(Ez_r) ** 2)
        amplitude1, amplitude2, amplitude3 = normalize_draw_group(
            (amplitude1, amplitude2, amplitude3), logarithm, normalize, cut_value
        )

        amplitude_max = np.max((amplitude1.max(), amplitude2.max(), amplitude3.max()))

        tx, ty = rcParams["figure.figsize"]

        if amplitude3.max() < percentage_Ez * amplitude_max:
            plt.figure(figsize=(1.1 * tx, 1.5 * ty))

            h1 = plt.subplot(2, 2, 1)

            self.__draw1__(amplitude1, color_intensity, "$A_x$", label=colorbar_label(r"$|E_x|$", UNITS["E"], logarithm, normalize), scale=scale)
            plt.clim(0, amplitude_max)
            plt.xlabel("")
            plt.gca().set_xticks([])
            h2 = plt.subplot(2, 2, 2)
            self.__draw1__(amplitude2, color_intensity, "$A_y$", label=colorbar_label(r"$|E_y|$", UNITS["E"], logarithm, normalize), scale=scale)
            plt.clim(0, amplitude_max)
            plt.xlabel("")
            plt.gca().set_xticks([])
            plt.ylabel("")
            plt.gca().set_yticks([])
            h3 = plt.subplot(2, 2, 3)
            phase = np.angle(self.Ex)
            phase[amplitude1 < percentage_intensity * (amplitude1.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_x$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)

            h4 = plt.subplot(2, 2, 4)
            phase = np.angle(self.Ey)
            phase[amplitude2 < percentage_intensity * (amplitude2.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_y$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)
            plt.ylabel("")
            plt.gca().set_yticks([])
            h4 = plt.gca()

            subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.05, hspace=0)
            tight_layout()
            return h1, h2, h3, h4
        else:
            plt.figure(figsize=(1.5 * tx, 1.75 * ty))

            h1 = plt.subplot(2, 3, 1)

            self.__draw1__(amplitude1, color_intensity, "$A_x$", label=colorbar_label(r"$|E_x|$", UNITS["E"], logarithm, normalize), scale=scale)
            plt.clim(0, amplitude_max)
            plt.xlabel("")
            plt.gca().set_xticks([])
            h2 = plt.subplot(2, 3, 2)
            self.__draw1__(amplitude2, color_intensity, "$A_y$", label=colorbar_label(r"$|E_y|$", UNITS["E"], logarithm, normalize), scale=scale)
            plt.clim(0, amplitude_max)
            plt.xlabel("")
            plt.gca().set_xticks([])
            plt.ylabel("")
            plt.gca().set_yticks([])

            h3 = plt.subplot(2, 3, 3)
            self.__draw1__(amplitude3, color_intensity, "$A_z$", label=colorbar_label(r"$|E_z|$", UNITS["E"], logarithm, normalize), scale=scale)
            plt.clim(0, amplitude_max)
            plt.xlabel("")
            plt.gca().set_xticks([])
            plt.ylabel("")
            plt.gca().set_yticks([])

            h4 = plt.subplot(2, 3, 4)
            phase = np.angle(self.Ex)
            phase[amplitude1 < percentage_intensity * (amplitude1.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_x$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)

            h5 = plt.subplot(2, 3, 5)
            phase = np.angle(self.Ey)
            phase[amplitude2 < percentage_intensity * (amplitude2.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']

            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_y$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)
            plt.ylabel("")
            plt.gca().set_yticks([])

            h6 = plt.subplot(2, 3, 6)
            phase = np.angle(self.Ez)
            phase[amplitude3 < percentage_intensity * (amplitude3.max())] = np.nan  # no light: CONF_DRAWING['color_no_light']
            self.__draw1__(phase / degrees, phase_colormap(color_phase), r"$\phi_z$", label=colorbar_label("phase", UNITS["angle"]), scale=scale)
            plt.clim(-180, 180)
            plt.ylabel("")
            plt.gca().set_yticks([])

            subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0.025, hspace=0)
            tight_layout()
            return h1, h2, h3, h4, h5, h6

    @check_none("x", "y", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz", raise_exception=bool_raise_exception)
    def __draw_EH__(
        self,
        logarithm,
        normalize,
        cut_value,
        draw_borders: bool = False,
        scale="scaled",
        cmap=None,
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
        if cmap is None:
            cmap = CONF_DRAWING["color_amplitude_sign"]

        E_x = self.Ex.transpose()

        E_y = self.Ey.transpose()

        E_z = self.Ez.transpose()

        H_x = self.Hx.transpose()

        H_y = self.Hy.transpose()

        H_z = self.Hz.transpose()
        E_x, E_y, E_z = normalize_draw_group((E_x, E_y, E_z), logarithm, normalize, cut_value)
        H_x, H_y, H_z = normalize_draw_group((H_x, H_y, H_z), logarithm, normalize, cut_value)

        tx, ty = rcParams["figure.figsize"]

        E_max = np.max(np.abs((E_x, E_y, E_z)))  # symmetric limits (B117)
        H_max = np.max(np.abs((H_x, H_y, H_z)))

        if draw_z is True:
            fig, axs = plt.subplots(layout="constrained", nrows=2, ncols=3, sharex=True, sharey=True, figsize=(1.5 * tx, 1.5 * ty))

            id_fig, ax, IDimage = draw2D_XY(
                E_x, self.x, self.y, ax=axs[0, 0], xlabel="", ylabel=r"y ($\mu$m)", color=cmap, scale=scale, title=r"E$_x$"
            )
            draw_edges(self, axs[0, 0], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

            id_fig, ax, IDimage = draw2D_XY(
                E_y, self.x, self.y, ax=axs[0, 1], xlabel="", ylabel="", color=cmap, scale=scale, title=r"E$_y$"
            )
            draw_edges(self, axs[0, 1], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

            id_fig, ax, IDimage = draw2D_XY(
                E_z, self.x, self.y, ax=axs[0, 2], xlabel="", ylabel="", color=cmap, scale=scale, title=r"E$_z$"
            )
            draw_edges(self, axs[0, 2], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)
            # ax.colorbar()

            id_fig, ax, IDimage = draw2D_XY(
                H_x,
                self.x,
                self.y,
                ax=axs[1, 0],
                xlabel=r"x ($\mu$m)",
                ylabel=r"y ($\mu$m)",
                color=cmap, scale=scale,
                title=r"H$_x$",
            )
            draw_edges(self, axs[1, 0], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)

            id_fig, ax, IDimage = draw2D_XY(
                H_y, self.x, self.y, ax=axs[1, 1], xlabel=r"x ($\mu$m)", ylabel="", color=cmap, scale=scale, title=r"H$_y$"
            )
            draw_edges(self, axs[1, 1], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)

            id_fig, ax, IDimage = draw2D_XY(
                H_z, self.x, self.y, ax=axs[1, 2], xlabel=r"x ($\mu$m)", ylabel="", color=cmap, scale=scale, title=r"H$_z$"
            )
            # ax.colorbar()
            draw_edges(self, axs[1, 2], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)

        else:
            fig, axs = plt.subplots(layout="constrained", nrows=2, ncols=2, sharex=True, sharey=True, figsize=(1 * tx, 1.5 * ty))

            id_fig, ax, IDimage = draw2D_XY(
                E_x, self.x, self.y, ax=axs[0, 0], xlabel="", ylabel=r"y ($\mu$m)", color=cmap, scale=scale, title=r"E$_x$"
            )
            draw_edges(self, axs[0, 0], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)
            id_fig, ax, IDimage = draw2D_XY(
                E_y,
                self.x,
                self.y,
                ax=axs[0, 1],
                xlabel=r"x ($\mu$m)",
                ylabel=r"y ($\mu$m)",
                color=cmap, scale=scale,
                title=r"E$_y$",
            )
            draw_edges(self, axs[0, 1], draw_borders, **kwargs)
            IDimage.set_clim(-E_max, E_max)

            id_fig, ax, IDimage = draw2D_XY(
                H_x, self.x, self.y, ax=axs[1, 0], xlabel="", ylabel="", color=cmap, scale=scale, title=r"H$_x$"
            )
            draw_edges(self, axs[1, 0], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)
            id_fig, ax, IDimage = draw2D_XY(
                H_y, self.x, self.y, ax=axs[1, 1], xlabel=r"x ($\mu$m)", ylabel="", color=cmap, scale=scale, title=r"H$_y$"
            )
            draw_edges(self, axs[1, 1], draw_borders, **kwargs)
            IDimage.set_clim(-H_max, H_max)

        # one colorbar for E and another for H, which have different units (as in XZ, B85)
        add_colorbar(axs[0, 0].images[0], axs[0, :], label=colorbar_label(r"Re($E_i$)", UNITS["E"], logarithm, normalize))
        add_colorbar(axs[1, 0].images[0], axs[1, :], label=colorbar_label(r"Re($H_i$)", UNITS["H"], logarithm, normalize))

        return self

    @check_none("x", "y", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz", raise_exception=bool_raise_exception)
    def __draw_E2H2__(
        self,
        logarithm,
        normalize,
        cut_value,
        draw_borders: bool = False,
        scale="scaled",
        cmap=None,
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
        if cmap is None:
            cmap = CONF_DRAWING["color_intensity"]

        E2_x = np.abs(self.Ex.transpose()) ** 2

        E2_y = np.abs(self.Ey.transpose()) ** 2

        E2_z = np.abs(self.Ez.transpose()) ** 2

        H2_x = np.abs(self.Hx.transpose()) ** 2

        H2_y = np.abs(self.Hy.transpose()) ** 2

        H2_z = np.abs(self.Hz.transpose()) ** 2
        E2_x, E2_y, E2_z = normalize_draw_group((E2_x, E2_y, E2_z), logarithm, normalize, cut_value)
        H2_x, H2_y, H2_z = normalize_draw_group((H2_x, H2_y, H2_z), logarithm, normalize, cut_value)

        tx, ty = rcParams["figure.figsize"]

        E2_max = np.max((E2_x.max(), E2_y.max(), E2_z.max()))
        H2_max = np.max((H2_x.max(), H2_y.max(), H2_z.max()))

        if draw_z is True:
            fig, axs = plt.subplots(layout="constrained", nrows=2, ncols=3, sharex=True, sharey=True, figsize=(1.5 * tx, 1.5 * ty))

            id_fig, ax, IDimage = draw2D_XY(
                E2_x, self.x, self.y, ax=axs[0, 0], xlabel="", ylabel=r"y ($\mu$m)", color=cmap, scale=scale, title=r"E$^2_x$"
            )
            # draw_edges(self, axs[0, 0], draw_borders, color='k.')
            IDimage.set_clim(0, E2_max)

            id_fig, ax, IDimage = draw2D_XY(
                E2_y, self.x, self.y, ax=axs[0, 1], xlabel="", ylabel="", color=cmap, scale=scale, title=r"E$^2_y$"
            )
            # draw_edges(self, axs[1, 0], draw_borders, color='k.')
            IDimage.set_clim(0, E2_max)

            id_fig, ax, IDimage = draw2D_XY(
                E2_z, self.x, self.y, ax=axs[0, 2], xlabel="", ylabel="", color=cmap, scale=scale, title=r"E$^2_z$"
            )
            # draw_edges(self, axs[2, 0], draw_borders, color='k.')
            IDimage.set_clim(0, E2_max)
            # ax.colorbar()

            id_fig, ax, IDimage = draw2D_XY(
                H2_x,
                self.x,
                self.y,
                ax=axs[1, 0],
                xlabel=r"x ($\mu$m)",
                ylabel=r"y ($\mu$m)",
                color=cmap, scale=scale,
                title=r"H$^2_x$",
            )
            # draw_edges(self, axs[0, 1], draw_borders, color='k.')
            IDimage.set_clim(0, H2_max)

            id_fig, ax, IDimage = draw2D_XY(
                H2_y, self.x, self.y, ax=axs[1, 1], xlabel=r"x ($\mu$m)", ylabel="", color=cmap, scale=scale, title=r"H$^2_y$"
            )
            # draw_edges(self, axs[1, 1], draw_borders, color='k.')
            IDimage.set_clim(0, H2_max)

            id_fig, ax, IDimage = draw2D_XY(
                H2_z, self.x, self.y, ax=axs[1, 2], xlabel=r"x ($\mu$m)", ylabel="", color=cmap, scale=scale, title=r"H$^2_z$"
            )
            # ax.colorbar()
            # draw_edges(self, axs[2, 1], draw_borders, color='k.')
            IDimage.set_clim(0, H2_max)

        else:
            fig, axs = plt.subplots(layout="constrained", nrows=2, ncols=2, sharex=True, sharey=True, figsize=(1 * tx, 1.5 * ty))

            id_fig, ax, IDimage = draw2D_XY(
                E2_x, self.x, self.y, ax=axs[0, 0], xlabel="", ylabel=r"y ($\mu$m)", color=cmap, scale=scale, title=r"E$_x$"
            )
            # draw_edges(self, plt,  draw_borders, color='k.')
            IDimage.set_clim(0, E2_max)
            id_fig, ax, IDimage = draw2D_XY(
                E2_y,
                self.x,
                self.y,
                ax=axs[0, 1],
                xlabel=r"x ($\mu$m)",
                ylabel=r"y ($\mu$m)",
                color=cmap, scale=scale,
                title=r"E$_y$",
            )
            # draw_edges(self, plt,  draw_borders, color='k.')
            IDimage.set_clim(0, E2_max)

            id_fig, ax, IDimage = draw2D_XY(
                H2_x, self.x, self.y, ax=axs[1, 0], xlabel="", ylabel="", color=cmap, scale=scale, title=r"H$_x$"
            )
            # draw_edges(self, plt,  draw_borders, color='k.')
            IDimage.set_clim(0, H2_max)
            id_fig, ax, IDimage = draw2D_XY(
                H2_y, self.x, self.y, ax=axs[1, 1], xlabel=r"x ($\mu$m)", ylabel="", color=cmap, scale=scale, title=r"H$_y$"
            )
            # draw_edges(self, plt,  draw_borders, color='k.')
            IDimage.set_clim(0, H2_max)

        # one colorbar for E and another for H, which have different units (as in XZ, B85)
        add_colorbar(axs[0, 0].images[0], axs[0, :], label=colorbar_label(r"$|E_i|^2$", UNITS["E2"], logarithm, normalize))
        add_colorbar(axs[1, 0].images[0], axs[1, :], label=colorbar_label(r"$|H_i|^2$", UNITS["H2"], logarithm, normalize))

        return self

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_stokes__(
        self,
        logarithm: float,
        normalize: bool,
        cut_value: float,
        draw_borders: bool = False,
        color_intensity: str | None = None,
        color_stokes: str | None = None,
        scale: str = "scaled",
        layout: tuple[int, int] | str | None = None,
    ):
        """__internal__: computes and draws CI, CQ, CU, CV parameters. layout: rows and columns of the panels, as
        (2, 2) or '2x2'. None: in a row."""
        if color_intensity is None:
            color_intensity = CONF_DRAWING["color_intensity"]
        if color_stokes is None:
            color_stokes = CONF_DRAWING["color_stokes"]

        tx, ty = rcParams["figure.figsize"]

        S0, S1, S2, S3 = self.get("stokes")
        S0, S1, S2, S3 = normalize_draw_group((S0, S1, S2, S3), logarithm, normalize, cut_value)

        intensity_max = S0.max()

        rows, columns = panels_layout(layout, 4)
        width = 0.4375 if rows == 1 else 0.7  # of each panel: larger when they are not in a row
        plt.figure(figsize=(width * columns * tx, 0.95 * rows * ty))
        axes = []
        for i, S in enumerate((S0, S1, S2, S3)):
            axes.append(plt.subplot(rows, columns, i + 1))
            color, minimum = (color_intensity, 0) if i == 0 else (color_stokes, -intensity_max)
            name = f"$S_{i}$"
            self.__draw1__(S, color, name, label=colorbar_label(name, UNITS["E2"], logarithm, normalize), scale=scale)
            plt.clim(minimum, intensity_max)
            if i % columns > 0:
                plt.ylabel("")
                plt.gca().set_yticks([])

        tight_layout()
        return tuple(axes)

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_param_ellipse__(
        self,
        color_intensity: str | None = None,
        color_phase: str | None = None,
        draw_borders: bool = False,
        scale: str = "scaled",
    ):
        """__internal__: draws the parameters of the polarization ellipses: semi-axes A and B, azimuth theta
        (-90..90 degrees) and handedness h."""
        if color_intensity is None:
            color_intensity = CONF_DRAWING["color_intensity"]
        if color_phase is None:
            color_phase = CONF_DRAWING["color_phase"]
        A, B, theta, h = self.get("params_ellipse")

        A = reduce_matrix_size(self.reduce_matrix, self.x, self.y, A)
        B = reduce_matrix_size(self.reduce_matrix, self.x, self.y, B)
        theta = reduce_matrix_size(self.reduce_matrix, self.x, self.y, theta)
        h = reduce_matrix_size(self.reduce_matrix, self.x, self.y, h)

        tx, ty = rcParams["figure.figsize"]

        plt.figure(figsize=(1.1 * tx, 1.75 * ty))

        max_intensity = max(A.max(), B.max())

        h1 = plt.subplot(2, 2, 1)
        self.__draw1__(A, color_intensity, "$A$", label=colorbar_label("A", UNITS["E"]), scale=scale)
        plt.clim(0, max_intensity)
        h2 = plt.subplot(2, 2, 2)
        self.__draw1__(B, color_intensity, "$B$", label=colorbar_label("B", UNITS["E"]), scale=scale)
        plt.clim(0, max_intensity)

        h3 = plt.subplot(2, 2, 3)
        self.__draw1__(theta / degrees, color_phase, r"$\theta$", label=colorbar_label(r"$\theta$", UNITS["angle"]), scale=scale)
        plt.clim(-90, 90)
        h4 = plt.subplot(2, 2, 4)
        self.__draw1__(h, "gist_heat", "$h$", label="h (handedness)", scale=scale)
        tight_layout()
        return (h1, h2, h3, h4)

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw_ellipses__(
        self,
        logarithm: float = 0.0,
        normalize: bool = False,
        cut_value: float = "",
        num_ellipses: tuple[int, int] = (21, 21),
        amplification: float = 0.75,
        draw_borders: bool = False,
        color_line: str = "w",
        line_width: float = 0.5,
        draw_arrow: bool = True,
        head_width: float | None = None,
        ax: bool = False,
        color_intensity: str | None = None,
        scale: str = "scaled",
    ):
        """
        __draw_ellipses: Draw ellipses

        Args:
            logarithm (float, optional): _description_. Defaults to 0..
            normalize (bool, optional): _description_. Defaults to False.
            cut_value (float, optional): _description_. Defaults to ''.
            num_ellipses (tuple[int, int], optional): number of ellipses for parameters_ellipse. Defaults to (21, 21).
            amplification (float, optional): _description_. Defaults to 0.75.
            color_line (str, optional): _description_. Defaults to 'w'.
            line_width (float, optional): _description_. Defaults to 0.5.
            draw_arrow (bool, optional): _description_. Defaults to True.
            head_width (float | None, optional): width of the arrowheads (um). Defaults to None: 0.4 times the ellipses.
            ax (bool, optional): _description_. Defaults to False.
            color_intensity (str, optional): _description_. Defaults to CONF_DRAWING['color_intensity'].

            TODO: change color_line to two colors, one for right and another for left

        """
        if color_intensity is None:
            color_intensity = CONF_DRAWING["color_intensity"]

        percentage_intensity = CONF_DRAWING["percentage_intensity"]
        intensity_max = (np.abs(self.Ex) ** 2 + np.abs(self.Ey) ** 2).max()

        # at most one ellipse per point, and the centres inside the arrays (B118)
        num_ellipses = (min(num_ellipses[0], len(self.x)), min(num_ellipses[1], len(self.y)))

        Dx = self.x[-1] - self.x[0]
        Dy = self.y[-1] - self.y[0]

        size_x = Dx / (num_ellipses[0])
        size_y = Dy / (num_ellipses[1])
        x_centers = size_x / 2 + size_x * np.array(range(num_ellipses[0]))
        y_centers = size_y / 2 + size_y * np.array(range(num_ellipses[1]))

        num_x, num_y = len(self.x), len(self.y)
        ix_centers = num_x / (num_ellipses[0])
        iy_centers = num_y / (num_ellipses[1])

        ix_centers = (np.round(ix_centers / 2 + ix_centers * np.array(range(num_ellipses[0])))).astype("int")
        iy_centers = (np.round(iy_centers / 2 + iy_centers * np.array(range(num_ellipses[1])))).astype("int")

        ix_centers = np.minimum(ix_centers, num_x - 1)
        iy_centers = np.minimum(iy_centers, num_y - 1)

        Ix_centers, Iy_centers = np.meshgrid(ix_centers.astype("int"), iy_centers.astype("int"))

        verbose = False
        if verbose is True:
            print(num_x, num_y, ix_centers, iy_centers)
            print(Dx, Dy, size_x, size_y)
            print(x_centers, y_centers)
            print(Ix_centers, Iy_centers)

        E0x = self.Ex[Iy_centers, Ix_centers]
        E0y = self.Ey[Iy_centers, Ix_centers]

        angles = np.linspace(0, 360 * degrees, 64)

        if head_width is None:  # proportional to the ellipses, visible in any window (B195)
            head_width = 0.4 * amplification * min(size_x, size_y)

        if ax is False:
            # background: the intensity, drawn directly (not with self.draw, which would reset the option
            # colorbar of the drawing to its default, B178)
            self.__draw_intensity__(logarithm, normalize, cut_value, color_intensity=color_intensity, scale=scale)
            ax = plt.gca()

        for i, xi in enumerate(ix_centers):
            for j, yj in enumerate(iy_centers):
                Ex = np.real(E0x[j, i] * np.exp(1j * angles))
                Ey = np.real(E0y[j, i] * np.exp(1j * angles))

                max_r = np.sqrt(np.abs(Ex) ** 2 + np.abs(Ey) ** 2).max()
                size_dim = min(size_x, size_y)

                if max_r > 0 and max_r**2 > percentage_intensity * intensity_max:
                    Ex = Ex / max_r * size_dim * amplification / 2 + self.x[int(xi)]
                    Ey = Ey / max_r * size_dim * amplification / 2 + self.y[int(yj)]

                    ax.plot(Ex, Ey, color_line, lw=line_width)
                    if draw_arrow:
                        ax.arrow(
                            Ex[0],
                            Ey[0],
                            Ex[0] - Ex[1],
                            Ey[0] - Ey[1],
                            width=0,
                            head_width=head_width,
                            fc=color_line,
                            ec=color_line,
                            length_includes_head=False,
                        )
                # else:
                #     print(max_r, intensity_max,
                #           percentage_intensity * intensity_max)

    @check_none("x", "y", "Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
    def __draw1__(
        self,
        image: NDArrayFloat,
        colormap: str,
        title: str = "",
        has_max: bool = False,
        colorbar: bool = True,
        only_image: bool = False,
        label: str = "",
        scale: str = "scaled",
    ):
        """Draws image.

        Args:
            image (numpy.array): array with drawing
            colormap (str): colormap
            title (str): title of drawing
            has_max (bool): if True, writes the maximum and minimum values
            colorbar (bool): if True, draws a colorbar
            only_image (bool): if True, without axes, title and colorbar
            label (str): label of the colorbar (colorbar_label)
            scale (str): aspect of the axes: 'scaled' (default), 'auto', 'equal'... (B179)
        """
        extension = [self.x[0], self.x[-1], self.y[0], self.y[-1]]

        h = plt.imshow(image, interpolation="bilinear", aspect="auto", origin="lower", extent=extension)
        h.set_cmap(colormap)
        plt.axis(scale)
        plt.axis(extension)

        if only_image is True:
            plt.axis("off")
            return h

        plt.title(title, fontsize=16)

        if has_max is True:
            text_up = f"{image.max()}"
            plt.text(
                self.x.max(),
                self.y.max(),
                text_up,
                fontsize=14,
                bbox=dict(edgecolor="white", facecolor="white", alpha=0.75),
            )

            text_down = f"{image.min()}"
            plt.text(
                self.x.max(),
                self.y.min(),
                text_down,
                fontsize=14,
                bbox=dict(edgecolor="white", facecolor="white", alpha=0.75),
            )

        if colorbar is True:
            add_colorbar(h, plt.gca(), label=label)

        plt.xlabel(r"x ($\mu$m)")
        plt.ylabel(r"y ($\mu$m)")
        h.set_clim(0, image.max() if image.max() > 0 else 1)  # an image without light is dark (B119)
        subplots_adjust(0.01, 0.01, 0.99, 0.95, 0.05, 0.05)

        return h


def draw2D_XY(
    image,
    x,
    y,
    ax=None,
    xlabel=r"x ($\mu$m)",
    ylabel=r"y ($\mu$m)",
    title="",
    color="YlGnBu",  # YlGnBu  seismic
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
        reduction_y = int(num_y / 500)

        if reduction_x == 0:
            reduction_x = 1
        if reduction_y == 0:
            reduction_y = 1

        image = image[::reduction_x, ::reduction_y]
    else:
        image = image[:: reduce_matrix[0], :: reduce_matrix[1]]

    if verbose is True:
        print(f"image size {image.shape}")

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

    IDimage.set_cmap(color)

    return id_fig, ax, IDimage
