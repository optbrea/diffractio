# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_masks_X.py
# Purpose:     Define the Scalar_mask_X class for unidimensional scalar masks
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_mask_X: masks along x, with the transmittance in u.

Created with ``Diffractio("scalar", "mask", x=x, wavelength=wavelength)``. Its parent is Scalar_field_X: it
has all its methods (propagation, parameters, drawing).

Lengths are in micrometres (um = 1). u has the shape of x.

Main methods:

    * General: ``mask_from_function``, ``mask_from_array``, ``filter``, ``two_levels``, ``gray_scale``
    * Apertures: ``slit``, ``double_slit``, ``super_gauss``, ``dots``, ``binary_code``,
      ``binary_code_positions``
    * Prisms and lenses: ``prism``, ``biprism_fresnel``, ``biprism_fresnel_nh``, ``lens``, ``lens_spherical``,
      ``aspheric``, ``fresnel_lens``
    * Gratings: ``sine_grating``, ``ronchi_grating``, ``binary_grating``, ``blazed_grating``,
      ``fourier_grating``, ``chirped_grating``, ``chirped_grating_p``, ``chirped_grating_q``
    * Random: ``roughness``, ``dust``, ``dust_different_sizes``
"""

from scipy.interpolate import interp1d

from .__init__ import degrees, np, plt, um
from .scalar_fields_X import Scalar_field_X
from .utils_common import check_none, is_empty, warn_user
from .utils_math import cut_function, fft_convolution1d, gray_levels, nearest, nearest2, surface_from_function
from .utils_optics import roughness_1D
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt


class Scalar_mask_X(Scalar_field_X):
    """Class for unidimensional scalar masks.

    Args:
        x (numpy.array): linear array with equidistant positions.
            The number of data is preferibly :math:`2^n` .
        wavelength (float): wavelength of the incident field
        n_background (float): refractive index of background
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions.
            The number of data is preferibly :math:`2^n` .
        self.wavelength (float): wavelength of the incident field.
        self.u (numpy.array): equal size than x. complex field
        self.quality (float): quality of RS algorithm
        self.info (str): description of data
        self.type (str): Class of the field
        self.date (str): date when performed
    """

    def __init__(
        self, x: NDArrayFloat | None = None, wavelength: float | None = None, n_background: float = 1.0, info: str = ""
    ):
        """equal than Scalar_field_X"""
        super().__init__(x, wavelength, n_background, info)
        self.type = "Scalar_mask_X"

    @check_none("u")
    def filter(self, mask, new_field: bool = True, binarize: bool = False, normalize: bool = False):
        """Widens a field using a mask.

        Args:
            mask (diffractio.Scalar_mask_X): filter
            new_field (bool): If True, develop new Field
            binarize (bool, float): If False nothing, else binarize in level
            normalize (bool): If True divides the mask by sum:
        """

        f1 = np.abs(mask.u)

        if normalize is True:
            f1 = f1 / f1.sum()

        covolved_image = fft_convolution1d(f1, np.abs(self.u))
        if binarize is not False:
            covolved_image[covolved_image > binarize] = 1
            covolved_image[covolved_image <= binarize] = 0

        if new_field is True:
            new = Scalar_field_X(self.x, self.wavelength, self.n_background)
            new.u = covolved_image
            return new
        else:
            self.u = covolved_image

    def mask_from_function(
        self,
        index: float = 1.5,
        f1: float = 0,
        f2: float = 0,
        v_globals: dict | None = None,
        x0: float = 0 * um,
        radius: float = 0 * um,
    ):
        r"""Phase mask defined between two surfaces :math:`f_1` and :math:`f_2`: :math:`h(x,y)=f_2(x,y)-f_1(x,y)`, :math:`t(x)=mask(x)e^{i\,k\,(n-n_{background})(f_{2}-f_{1})}`

        Args:
            index (float): refractive index of the mask
            f1 (str, float or array): first surface: expression with self, np and degrees, number or array
            f2 (str, float or array): second surface
            v_globals (dict): variable definitions
            x0 (float): center of mask
            radius (float): half width of the aperture, centered at x0 (0: no aperture)
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        k = 2 * np.pi / self.wavelength

        if radius > 0:
            amplitude = Scalar_mask_X(self.x, self.wavelength, self.n_background)
            amplitude.slit(x0, 2 * radius)  # radius is the half width (B165)
            t = amplitude.u
        else:
            t = 1
        v_locals = {"self": self, "np": np, "degrees": degrees}

        # surfaces as expressions, numbers or arrays, with the shape of x (B161)
        F2 = surface_from_function(f2, v_locals, v_globals, self.x.shape)
        F1 = surface_from_function(f1, v_locals, v_globals, self.x.shape)
        self.u = t * np.exp(1.0j * k * (index - self.n_background) * (F2 - F1))
        self.u[t == 0] = 0

    def mask_from_array(
        self,
        index: float = 1.5,
        array1: NDArrayFloat | None = None,
        array2: NDArrayFloat | None = None,
        interp_kind: str = "quadratic",
        radius: float = 0 * um,
        x0: float = 0 * um,
    ):
        r"""Phase mask defined between two surfaces defined by arrays: array1 and array2, :math:`t(x)=mask(x)e^{i\,k\,(n-n_{background})(array2(x,z)-array1(x,z))}`

        Args:
            index (float): refractive index of the mask
            array1 (numpy.array): array of data (x,z) for the first surface
            array2 (numpy.array): array of data (x,z) for the second surface
            interp_kind (str):  'linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic'
            x0 (float): center of mask
            radius (float): half width of the aperture, centered at x0 (0: no aperture)
        """

        k = 2 * np.pi / self.wavelength

        if radius > 0:
            amplitude = Scalar_mask_X(self.x, self.wavelength, self.n_background)
            amplitude.slit(x0, 2 * radius)  # radius is the half width (B165)
            t = amplitude.u
        else:
            t = 1

        f1_interp = interp1d(array1[:, 0], array1[:, 1], kind=interp_kind, bounds_error=False, fill_value=0)
        f2_interp = interp1d(
            array2[:, 0], array2[:, 1], kind=interp_kind, bounds_error=False, fill_value=0
        )  # interpolates all the range

        F1 = f1_interp(self.x)
        F2 = f2_interp(self.x)

        self.u = t * np.exp(1.0j * k * (index - self.n_background) * (F2 - F1))
        self.u[t == 0] = 0

    def dots(self, x0: float | NDArrayFloat):
        """Generates 1 or several point masks at positions x0

        Args:
            x0 float or np.array: x point or points where mask is 1.
        """
        u = np.zeros_like(self.x)

        if type(x0) in (int, float):
            i_x0, _, _ = nearest(self.x, x0)
            u[i_x0] = 1
        else:
            i_x0s, _, _ = nearest2(self.x, x0)
            for i_x0 in i_x0s:
                u[i_x0] = 1

        self.u = u

    def slit(self, x0: float, size: float):
        """Slit: 1 inside, 0 outside

        Args:
            x0 (float): center of slit
            size (float): size of slit
        """
        xmin = x0 - size / 2
        xmax = x0 + size / 2

        u = np.zeros_like(self.x)
        ix = (self.x < xmax) & (self.x > xmin)
        u[ix] = 1
        self.u = u

    def super_gauss(self, x0: float, size: float, power: float = 2.0):
        """super gaussian mask.

        Args:
            x0 (float): x position of center
            w0 (float): mask width
            power (float): power of the super-Gaussian profile
        """

        amplitude = np.exp(-(np.abs(self.x - x0) ** power) / ((size / 2) ** power))

        self.u = amplitude

    def double_slit(self, x0: float, size: float, separation: float):
        """double slit: 1 inside, 0 outside

        Args:
            x0 (float): center of slit
            size (float): size of slit
            separation (float): separation between slit centers
        """

        slit1 = Scalar_mask_X(self.x, self.wavelength, self.n_background)
        slit2 = Scalar_mask_X(self.x, self.wavelength, self.n_background)

        # the two slits
        slit1.slit(x0=x0 - separation / 2, size=size)
        slit2.slit(x0=x0 + separation / 2, size=size)
        self.u = slit1.u + slit2.u

    def two_levels(self, level1: float = 0.0, level2: float = 1.0, x_edge: float = 0.0):
        """Divides the image in two levels.

        Args:
            level1 (float): value of level1
            level2 (float): value of level2
            x_edge (float): position of separation of levels
        """
        self.u = level1 * np.ones(self.x.shape)
        self.u[self.x > x_edge] = level2

    def gray_scale(self, num_levels: int, level_min: float = 0, level_max: float = 1, kind: str = "amplitude"):
        """Strips of the same width along x with equispaced levels of transmittance.

        Args:
            num_levels (int): number of levels (strips), at most the number of points.
            level_min (float): first level.
            level_max (float): last level.
            kind (str): 'amplitude': the levels are ``|t|``; 'intensity': the levels are ``|t|^2``.
        """
        self.u = gray_levels(len(self.x), num_levels, level_min, level_max, kind)

    def prism(self, x0: float, n: float, angle: float):
        """Prism.

        Args:
            x0 (float): vertex of prism
            n (float): refractive_index
            angle (float): angle of prism

        """

        k = 2 * np.pi / self.wavelength

        h = (self.x - x0) * np.tan(angle)
        self.u = np.exp(1j * k * (n - self.n_background) * h)

        h = h - h.min()
        return h

    def biprism_fresnel(self, angle: float, x0: float, radius: float = 0):
        """Fresnel biprism.

        Args:
            angle (float): angle of the fresnel biprism
            x0 (float): central position of fresnel biprism
            radius (float): radius of the fresnel biprism, if mask is True
        """

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        # distance from generatriz to cone axis
        xp = self.x > x0
        xn = self.x <= x0

        # height
        h = np.zeros_like(self.x)
        h[xp] = -np.sin(angle) * (self.x[xp] - x0)
        h[xn] = np.sin(angle) * (self.x[xn] - x0)

        u = np.exp(1.0j * (k * h + np.pi))

        t = np.ones_like(self.x)

        if radius == 0:
            t = 1
        else:
            outside = np.abs(self.x - x0) > radius
            t[outside] = 0.0
            remove_phase_out = np.angle(u)
            remove_phase_out[outside] = 0
            u = np.abs(u) * np.exp(1j * remove_phase_out)

        self.u = u * t

    def biprism_fresnel_nh(self, x0: float, width: float, height: float, n: float):
        """Fresnel biprism, uses height and refractive index.

        Args:
            x0 (float): vertex of biprism
            width (float): size of biprism
            height (float): height of biprism
            n (float): refractive_index
        """

        k = 2 * np.pi / self.wavelength

        xp = self.x > 0
        xn = self.x <= 0

        # height
        h = np.zeros_like(self.x)
        h[xp] = -2 * height / width * (self.x[xp] - x0) + 2 * height
        h[xn] = 2 * height / width * (self.x[xn] - x0) + 2 * height

        # No existencia de heights negativas
        iremove = h < 0
        h[iremove] = 0

        # transmission region
        u = np.zeros_like(self.x)
        inside = np.abs(self.x - x0) < width
        u[inside] = 1

        self.u = u * np.exp(1.0j * k * (n - self.n_background) * h)
        return h

    def lens(self, x0: float, focal: float, radius: float = 0, kind: str = "paraxial"):
        """Thin lens: paraxial or without aberrations (hyperbolic).

        Args:
            x0 (float): center of lens
            focal (float): focal length of lens, measured in the medium n_background
            radius (float): half width of the aperture. If 0, no aperture.
            kind (str): 'paraxial' (default), phase -k r**2 / (2 f), exact only near the axis (with exact
                propagation and a large numerical aperture it has spherical aberration), or 'hyperbolic', phase
                -k (sqrt(r**2 + f**2) - f): a lens without aberrations, that sends a plane wave to the focus for any
                aperture. They are the same for small apertures.
        """
        if kind not in ("paraxial", "hyperbolic"):
            raise ValueError(f"kind must be 'paraxial' or 'hyperbolic', not {kind!r}")

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        # amplitude and phase
        if radius == 0:
            t = 1

        else:
            t = np.zeros_like(self.x)
            ix = (self.x < x0 + radius) & (self.x > x0 - radius)
            t[ix] = 1

        if kind == "paraxial":
            h = (self.x - x0) ** 2 / (2 * focal)
        else:
            # optical path from each point to the focus, minus the one from the center (f < 0: diverging)
            h = np.sign(focal) * (np.sqrt((self.x - x0) ** 2 + focal**2) - np.abs(focal))
        self.u = t * np.exp(-1.0j * (k * h + np.pi))

        h = h - h.min()
        h = h / h.max()
        return h

    def lens_spherical(self, x0: float, radius: float, focal: float, refractive_index: float = 1.5):
        """Spherical lens, without paraxial approximation. The focal distance and the refractive index are used for the definition.
        When the refractive index decreases, the radius of curvature decreases and less paraxial.

        Args:
            x0 (float): center of lens
            radius (float): radius of lens mask (0: no aperture)
            focal (float): focal length of lens, measured in the medium n_background (negative for a diverging lens)
            refractive_index (float): refractive index of the lens

        """

        k = 2 * np.pi / self.wavelength

        # plano-convex lens in the medium n_background: power (n - n_background) / R and focal length,
        # measured in the medium, n_background / power
        R = (refractive_index - self.n_background) * focal / self.n_background

        if radius == 0:
            t = 1
        else:
            t = np.zeros_like(self.x, dtype=int)
            ix = (self.x < x0 + radius) & (self.x > x0 - radius)
            t[ix] = 1

        # centered at x0 (B163); f < 0 (R < 0): the surface curves the other way (B159)
        r2 = (self.x - x0) ** 2
        h = np.sign(R) * (np.sqrt(R**2 - r2) - np.abs(R))

        h[(R**2 - r2) < 0] = 0
        self.u = t * np.exp(1j * k * (refractive_index - self.n_background) * h)
        self.u[t == 0] = 0

        return h

    def aspheric(self, x0: float, c: float, k: float, a: list, n0: float, n1: float, radius: float):
        r"""Asferic surface. $z = \frac{c r^2}{1+\sqrt{1-(1+k) c^2 r^2 }}+\sum{a_i r^{2i}}$

        Args:
            x0 (float): position of center
            c (float): base curvature at vertex, inverse of radius
            k (float): conic constant
            a (tuple): order aspheric coefficients: A4, A6, A8, ...
            n0 (float): refractive index of first medium
            n1 (float): refractive index of second medium
            radius (float): radius of aspheric surface

            Conic Constant    Surface Type
            k = 0             spherical
            k = -1            Paraboloid
            k < -1            Hyperboloid
            -1 < k < 0        Ellipsoid
            k > 0             Oblate eliposid

        References:
            https://www.edmundoptics.com/knowledge-center/application-notes/optics/all-about-aspheric-lenses/
        """

        s2 = (self.x - x0) ** 2
        t1 = c * s2 / (1 + np.sqrt(1 - (1 + k) * c**2 * s2))

        t2 = 0
        if a is not None:
            for i, ai in enumerate(a):
                t2 = t2 + ai * s2 ** (2 + i)

        t = t1 + t2

        if radius > 0:
            m1 = np.zeros_like(self.x, dtype=int)
            ix = (self.x < x0 + radius) & (self.x > x0 - radius)
            m1[ix] = 1
        else:
            m1 = 1

        self.u = m1 * np.exp(1j * 2 * np.pi * (n1 - n0) * t / self.wavelength)
        self.u[m1 == 0] = 0
        return t

    def fresnel_lens(
        self,
        x0: float,
        focal: float,
        kind: str = "phase",
        binary: bool = False,
        phase: float = np.pi,
        radius: float = 0 * um,
    ):
        """Fresnel lens. Amplitude phase, continuous or binary.

        Args:
            x0 (float): center of lens
            focal (float): focal length of lens, measured in the medium n_background
            kind (str): 'amplitude' or phase
            binary (bool): binary or profile
            phase (float): if kind=='phase' -> maximum phase
            mask (bool): if True, mask with size radius
            radius (float): radius of lens mask

        Returns:
            h (np.array): heights [0,1] of lens.
        """
        # wave vector
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        # amplitude and phase
        if radius > 0:
            t1 = np.zeros_like(self.x)
            ix = (self.x < x0 + radius) & (self.x > x0 - radius)
            t1[ix] = 1
        else:
            t1 = 1

        h = k * (self.x - x0) ** 2 / (2 * focal)
        h = -h % (2 * np.pi)

        if kind == "amplitude":
            u_fresnel = np.cos(h)
            if binary is True:
                u_fresnel[u_fresnel > 0] = 1
                u_fresnel[u_fresnel <= 0] = 0
                h = u_fresnel
            else:
                u_fresnel = h / (2 * np.pi)

        elif kind == "phase":
            u_fresnel = np.exp(1j * (h + np.pi))
            if binary is True:
                u_fresnel[h > np.pi] = np.exp(1j * phase)
                u_fresnel[h <= np.pi] = 1
                h = np.angle(u_fresnel) * phase / np.pi

        h = h - h.min()

        self.u = u_fresnel * t1
        h = t1 * h
        return h

    def roughness(self, t: float, s: float):
        """Rough surface, phase

        According to movile average (Ogilvy p.224).
        very good in time for long arrays

        Args:
            t (float): correlation length
            s (float): std of roughness

        Returns:
            numpy.array: topography maps in microns
        """

        h_corr = roughness_1D(self.x, t, s)
        # reflection in the medium: optical path 2 n_background h
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        u = np.exp(-1.0j * k * 2 * h_corr)
        u = u[0 : len(self.x)]
        h_corr = h_corr[0 : len(self.x)]
        self.u = u
        return h_corr

    def dust_different_sizes(self, percentage: float, size: float, std: float = 0.0):
        """Mask with dust particles of different sizes.

        Args:
            percentage (float): percentage of area affected by noise
            size (float): mean size of dust
            std (float): std for size of dust

        Returns:
            numpy.array: positions - positions of dust
            numpy.array: sizes - size of dust
            float: percentage_real - real percentage of dust
        """

        total_length = self.x[-1] - self.x[0]
        num_particles = int(percentage * total_length / size)
        if percentage > 0.5:
            num_particles = int(num_particles * (1 + np.sqrt(percentage)))
        sizes = size + std * np.random.randn(num_particles)
        sizes[sizes < 0] = size
        positions = self.x[0] + total_length * np.random.rand(num_particles)

        dust = Scalar_mask_X(self.x, self.wavelength, self.n_background, "dust")
        dust.u = np.ones_like(self.x)

        tmp = Scalar_mask_X(self.x, self.wavelength, self.n_background, "dust")

        for i in range(num_particles):
            tmp.slit(x0=positions[i], size=sizes[i])
            dust.u = dust.u * (1 - tmp.u)

        # dust.u[dust.u > value] = value
        # dust.u = 1 - dust.u
        # dust.u[dust.u < 1] = value
        self.u = dust.u
        # can be used to increase dust_particles, when there is overlapping
        percentage_real = 1 - self.u.sum() / len(self.x)

        return positions, sizes, percentage_real

    def dust(self, percentage: float, size: float = 0):
        """Mask with dust particles of equal sizes.

        Args:
            percentage (float): percentage of area affected by noise
            size (float): size of dust
            value (float): value included when there is noise

        Returns:
            numpy.array: positions - positions of dust
            numpy.array: sizes - size of dust
            float: percentage_real - real percentage of dust
        """

        total_length = self.x[-1] - self.x[0]
        dx = self.x[1] - self.x[0]
        i_center = int(len(self.x) / 2)
        num_particles = int(percentage * total_length / size)
        if percentage > 0.5:
            num_particles = int(num_particles * (1 + np.sqrt(percentage)))
        # the particles may overlap, so the covered fraction is a bit smaller
        positions = self.x[0] + total_length * np.random.rand(num_particles)

        dust = np.zeros_like(self.x)
        i_positions, _, _ = nearest2(self.x, positions)
        dust[i_positions] = 1

        window = np.zeros_like(self.x)
        num_pixels_2 = int(size / (2 * dx))
        window[i_center - num_pixels_2 : i_center + num_pixels_2] = 1

        dust = fft_convolution1d(dust, window)
        dust[dust > 1] = 1

        self.u = 1 - dust

        percentage_real = 1 - self.u.sum() / len(self.x)

        return positions, percentage_real

    def fourier_grating(
        self, x0: float, period: float, fourier: np.ndarray = None, orders: list = None, values: list = None
    ):
        """
        Generates a 1D diffraction grating profile using Fourier coefficients.
        Fourier coefficients are defined as a list of tuples, where each tuple contains the order and the corresponding value.
        Args:
            x0     : Center of the grating.
            period : Grating period.
            fourier: Array of Fourier coefficients [order: value].
            orders : List of Fourier coefficients orders.
            values : List os Fourier coefficientes values.

        Returns:
            self : grating complex field.
        """

        if fourier is None:
            fourier = np.transpose(np.array([orders, values]))

        t = np.zeros_like(self.x, dtype=complex)

        for n, a in fourier:
            t += a * np.exp(
                1j * 2 * np.pi * n * (self.x - x0) / period
            )  # Calculates the transmittance only in the defined region.

        self.u = t

    def sine_grating(self, x0: float, period: float, amp_min: float = 0, amp_max: float = 1):
        """Sinusoidal grating

        Args:
            x0 (float): shift of grating
            period (float): period of the grating
            amp_min (float): minimum amplitude
            amp_max (float): maximum amplitude
        """
        # sinusoidal profile
        self.u = amp_min + (amp_max - amp_min) * (1 + np.cos(2 * np.pi * (self.x - x0) / period)) / 2

        return self.u

    def ronchi_grating(self, x0: float, period: float, fill_factor: float = 0.5):
        """Amplitude binary grating, fill-factor can be defined. It is obtained as a sine_grating that after is binarized. Fill factor is determined as  y0=cos(pi*fill_factor)

        Args:
            x0 (float): shift of the grating
            period (float): period of the grating
            fill_factor (float): (0,1) - fill factor of grating
        """

        t = Scalar_mask_X(self.x, self.wavelength, self.n_background)
        y0 = np.cos(np.pi * fill_factor)
        t.sine_grating(period=period, amp_min=-1, amp_max=1, x0=x0)
        t.u[t.u > y0] = 1
        t.u[t.u <= y0] = 0
        self.u = t.u
        return t.u

    def binary_grating(self, x0: float, period: float, fill_factor: float, a_min: float, a_max: float, phase: float):
        """binary grating amplitude and/or phase

        Args:
            x0 (float): shift of the grating
            period (float): period of the grating
            fill_factor (float): (0,1) - fill factor of grating
            a_min (float): minimum amplitude
            a_max (float): maximum amplitude
            phase (float): phase shift (radians)
        """

        t = Scalar_mask_X(self.x, self.wavelength, self.n_background)
        t.ronchi_grating(period=period, x0=x0, fill_factor=fill_factor)
        self.u = a_min + (a_max - a_min) * t.u
        self.u = self.u * np.exp(1j * phase * t.u)
        return t.u

    def blazed_grating(self, x0: float, period: float, phase_max: float):
        """Phase, blazed grating. The phase shift is determined by height and refractive index.

        Args:
            x0 (float): shift of the grating
            period (float): period of the grating
            phase_max (float): maximum_phase_differences

        Returns:
            phase (np.array): phase for each position
        """

        k = 2 * np.pi / self.wavelength

        # Slope computation
        num_periods = (self.x[-1] - self.x[0]) / period

        # Height computation
        phase = (self.x - x0) * phase_max * num_periods / (self.x[-1] - self.x[0])

        # normalization between 0 and 2pi
        phase = np.remainder(phase, phase_max)
        self.u = np.exp(1j * phase)
        return phase

    def chirped_grating_p(
        self,
        kind: str,
        p0: float,
        p1: float,
        amp_min: float,
        amp_max: float,
        phase_max: float,
        delta_x: float = 0,
        x0: float = None,
        length: float = 0,
        x_center: float = 0,
    ):
        """Chirped grating with linear p(x) variation.

        Args:
            kind (str): 'amplitude', 'phase', 'amplitude_binary', 'phase_binary'
            p0 (float): initial period of the grating
            p1 (float): final period of the grating
            amp_min (float): minimum  transmittance
            amp_max (float): maximum transmittance
            phase_max (float): maximum modulation for phase gratings
            delta_x (float): x shifting for movement of grating
            x0 (float):  -
            length (float): length of the grating.  0: length is equal to size of x l=(x[-1]-x[0]),  <l: it can be shorter than l
            x_center (float): x-position of center of grating

        Returns:
            numpy.array: px
        """

        mask = Scalar_mask_X(self.x, self.wavelength, self.n_background)

        if length == 0 or length == self.x[-1] - self.x[0]:
            size = self.x[-1] - self.x[0]
            mask.u = np.ones_like(self.x)
            x0 = self.x[0] - delta_x
        elif length < self.x[-1] - self.x[0]:
            size = length
            x0 = self.x[0] - delta_x
            x1 = np.linspace(0, length, len(self.x))
            red1 = Scalar_mask_X(x1, self.wavelength, self.n_background)
            conds = {
                "kind": kind,
                "p0": p0,
                "p1": p1,
                "amp_min": amp_min,
                "amp_max": amp_max,
                "delta_x": delta_x,
                "phase_max": phase_max,
                "length": 0,
                "x_center": 0,
            }
            px = red1.chirped_grating_p(**conds)
            px = np.zeros_like(px, dtype=float)  # sale mal en este formato
            self.insert_mask(red1, x_center, kind_position="center")
            return px

        else:
            size = self.x[-1] - self.x[0]
            mask.u = np.ones_like(self.x)
            warn_user(f"chirped grating: length = {length} is larger than the window ({size}); the grating fills the window")
            x0 = self.x[0] - delta_x

        pa = (p1 - p0) / size

        px = 2.0 * np.pi * np.log(p0 + pa * (self.x - x0)) / pa
        t = amp_min + (amp_max - amp_min) * (1 + np.cos(px)) / 2

        if kind in ("amplitude_binary", "phase_binary"):
            levels = [0, 1]
            bin_level = 0.5
            t_binary = np.zeros_like(t, dtype="float")
            t_binary[t <= bin_level] = levels[0]
            t_binary[t > bin_level] = levels[1]
            t = t_binary

        if kind == "amplitude":
            self.u = t
        elif kind == "phase":
            self.u = np.exp(1.0j * phase_max * t)
        elif kind == "amplitude_binary":
            self.u = t_binary
        elif kind == "phase_binary":
            self.u = np.exp(1.0j * phase_max * t_binary)
        else:
            raise ValueError(f"chirped grating: kind must be 'amplitude', 'phase', 'amplitude_binary' or 'phase_binary', not {kind!r}")

        amplitude = self.u * mask.u
        phase = np.angle(self.u) * (1 - mask.u)
        self.u = amplitude * np.exp(1j * phase)
        px = (p0 + pa * (self.x - x0)) * mask.u

        return px, t

    def chirped_grating_q(
        self,
        kind: str,
        p0: float,
        p1: float,
        amp_min: float,
        amp_max: float,
        phase_max: float,
        delta_x: float = 0,
        length: float = 0,
        x_center: float = 0,
    ):
        """Chirped grating with linear q(x) variation. The transmitance is: t = np.cos(np.pi*q*(x-x0) + np.pi*q0*(x-x0))

        Args:
            kind (str): 'amplitude', 'phase', 'amplitude_binary', 'phase_binary'
            p0 (float): initial period of the grating
            p1 (float): final period of the grating
            amp_min (float): minimum  transmittance
            amp_max (float): maximum transmittance
            phase_max (float): maximum modulation for phase gratings
            delta_x (float): x shifting for movement of grating
            length (float): length of the grating,  0: length is equal to size of x l=(x[-1]-x[0]). <l: it can be shorter than l
            x_center (float): x-position of center of grating

        Returns:
            numpy.array: qx
        """

        mask = Scalar_mask_X(self.x, self.wavelength, self.n_background)

        if length == 0 or length == self.x[-1] - self.x[0]:
            size = self.x[-1] - self.x[0]
            mask.u = np.ones_like(self.x)
            x0 = self.x[0] - delta_x
        elif length < self.x[-1] - self.x[0]:
            size = length
            x0 = self.x[0] - delta_x
            x1 = np.linspace(0, length, len(self.x))
            red1 = Scalar_mask_X(x1, self.wavelength, self.n_background)
            conds = {
                "kind": kind,
                "p0": p0,
                "p1": p1,
                "amp_min": amp_min,
                "amp_max": amp_max,
                "delta_x": delta_x,
                "phase_max": phase_max,
                "length": 0,
                "x_center": 0,
            }
            qx = red1.chirped_grating_q(**conds)
            qx = np.zeros_like(qx, dtype=float)  # sale mal en este formato
            self.insert_mask(red1, x_center, kind_position="center")
            return qx
        else:
            size = self.x[-1] - self.x[0]
            mask.u = np.ones_like(self.x)
            warn_user(f"chirped grating: length = {length} is larger than the window ({size}); the grating fills the window")
            x0 = self.x[0] - delta_x

        q0 = 2 * np.pi / p0
        q1 = 2 * np.pi / p1

        qa = (q1 - q0) / size
        qx = q0 + 0.5 * qa * (self.x - x0)

        t = amp_min + (amp_max - amp_min) * (1 + np.cos(qx * (self.x - x0))) / 2

        if kind in ("amplitude_binary", "phase_binary"):
            levels = [0, 1]
            bin_level = 0.5
            t_binary = np.zeros_like(t, dtype="float")
            t_binary[t <= bin_level] = levels[0]
            t_binary[t > bin_level] = levels[1]
            t = t_binary

        if kind == "amplitude":
            self.u = t
        elif kind == "phase":
            self.u = np.exp(1.0j * phase_max * t)
        elif kind == "amplitude_binary":
            self.u = t_binary
        elif kind == "phase_binary":
            self.u = np.exp(1.0j * phase_max * t_binary)
        else:
            raise ValueError(f"chirped grating: kind must be 'amplitude', 'phase', 'amplitude_binary' or 'phase_binary', not {kind!r}")

        amplitude = self.u * mask.u
        phase = np.angle(self.u) * (1 - mask.u)
        self.u = amplitude * np.exp(1j * phase)
        qx = (q0 + qa * (self.x - x0)) * mask.u

        return qx, t

    def chirped_grating(
        self,
        kind: str,
        p_x: float,
        x0: float,
        amp_min: float,
        amp_max: float,
        phase_max: float,
        delta_x: float,
        length: float = 0,
    ):
        """General chirped grating with variation given by function p(x).

        Args:
            kind (str): 'amplitude', 'phase', 'amplitude_binary', 'phase_binary'
            p_x (str): function with variation of periods
            amp_min (float): minimum  transmittance
            amp_max (float): maximum transmittance
            phase_max (float): maximum modulation for phase gratings
            delta_x (float): x shifting for movement of grating
            length (float): length of the grating. 0: length is equal to size of x l=(x[-1]-x[0]).  <l: it can be shorter than l

        Returns:
            numpy.array: p(x)
        """

        if is_empty(length, zero=True):
            length = self.x[-1] - self.x[0]

        period = eval(p_x)
        q_x = 2 * np.pi / period
        t = amp_min + (amp_max - amp_min) * (1 + np.cos(q_x * (self.x - delta_x))) / 2

        if kind in ("amplitude_binary", "phase_binary"):
            levels = [0, 1]
            bin_level = 0.5
            t_binary = np.zeros_like(t, dtype="float")
            t_binary[t <= bin_level] = levels[0]
            t_binary[t > bin_level] = levels[1]
            t = t_binary

        if kind == "amplitude":
            self.u = t
        elif kind == "phase":
            self.u = np.exp(1.0j * phase_max * t)
        elif kind == "amplitude_binary":
            self.u = t_binary
        elif kind == "phase_binary":
            self.u = np.exp(1.0j * phase_max * t_binary)
        self.u = cut_function(self.x, self.u, length, "")

        return t

    def binary_code_positions(self, x_transitions: NDArrayFloat, start: str = "down", has_draw: bool = True):
        """
        Generates a binary code, using the positions given in x_transitions

        Args:
            x_transitions (numpy.array): positions where transitions are placed
            start (str): How the binary code starts:'down' (starts in 0) or 'up' (starts in 1)
            has_draw (bool): If True, draws the code

        """

        x_transitions = np.sort(x_transitions)
        x_transitions = np.hstack((self.x[0], x_transitions, self.x[-1]))
        x_transitions = np.unique(x_transitions)

        t = np.ones_like(self.x)

        i_transitions, _, _ = nearest2(self.x, x_transitions)

        i_transitions = i_transitions.astype(int)

        for i in range(0, len(i_transitions) - 1, 2):
            i0 = i_transitions[i]
            i1 = i_transitions[i + 1]
            t[i0:i1] = 0

        if start == "up":
            t = 1 - t

        self.u = t

        if has_draw:
            plt.figure(figsize=(18, 5))
            plt.plot(self.x, t)
            plt.plot(x_transitions, np.ones_like(x_transitions), "ko")
            plt.xlim(self.x[0], self.x[-1])

        return t

    def binary_code(
        self,
        x0: float = 0 * um,
        kind: str = "standard",
        code: tuple[int] = [1, 1, 0, 0, 1, 0, 1],
        bit_width: float = 20 * um,
    ):
        """Binary code in form of 1's and 0's.

        Args:
            kind (str): there are several types of codes
                'standard' - normal
                'abs_fag' -  used in some abs encoders
            code (numpy.array): array with values of code
            bit_width (float): size of each data of code
            x0 (float): Initial position
        """

        if kind == "abs_fag":
            i0_ones = np.ones_like(code)
            i0_zeros = np.zeros_like(code)
            code = np.vstack((i0_zeros, i0_ones, code, i0_ones)).reshape((-1,), order="F")
            bit_width = bit_width / 2

        t = Scalar_mask_X(self.x, self.wavelength, self.n_background)
        t2 = Scalar_mask_X(self.x, self.wavelength, self.n_background)
        t.u = np.zeros(self.x.shape)

        for i0j, j in zip(code, list(range(len(code)))):
            t2.slit(x0 + (j + 0.5) * bit_width, bit_width)
            t.u = t.u + i0j * t2.u

        self.u[-1] = self.u[-2]
        self.u = t.u

        return t.u
