# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_sources_X.py
# Purpose:     Define the Scalar_source_X class for unidimensional scalar sources
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_source_X: light sources along x.

Created with ``Diffractio("scalar", "source", x=x, wavelength=wavelength)``. Its parent is Scalar_field_X: it
has all its methods. Polychromatic and extended sources are in the functions of scalar_fields_X.

Lengths are in micrometres (um = 1). u has the shape of x.

Main methods:

    * Beams: ``plane_wave``, ``gauss_beam``, ``super_gauss_beam``, ``spherical_wave``
    * Several beams: ``plane_waves_dict``, ``plane_waves_several_inclined``, ``gauss_beams_several_parallel``,
      ``gauss_beams_several_inclined``, ``wavelets``
    * Partial coherence: ``partial_coherence``
"""
# flake8: noqa

from .__init__ import degrees, np, plt, um
from .config import bool_raise_exception
from .scalar_fields_X import Scalar_field_X
from .utils_common import check_none
from .utils_optics import roughness_1D, roughness_from_coherence
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt


def gauss_beam_parameters(wavelength: float, w0: float, z0: float) -> tuple[float, float, float]:
    """Width, curvature and Gouy phase of a Gaussian beam whose waist w0 is at z = z0, at the plane z = 0.

    Standard definitions with the convention exp(+i k z): z_R = k w0^2 / 2, the plane is at -z0 from the waist,
    w = w0 sqrt(1 + (z0 / z_R)^2), 1/R = -z0 / (z0^2 + z_R^2) and psi = arctan(z0 / z_R).

    Args:
        wavelength (float): wavelength
        w0 (float): beam waist (radius at 1/e^2 of the intensity)
        z0 (float): position of the waist

    Returns:
        (w, inv_R, psi): width, 1/R (0 at the waist) and Gouy phase at z = 0.
    """
    k = 2 * np.pi / wavelength
    z_rayleigh = k * w0**2 / 2
    w = w0 * np.sqrt(1 + (z0 / z_rayleigh) ** 2)
    inv_R = -z0 / (z0**2 + z_rayleigh**2)
    psi = np.arctan2(z0, z_rayleigh)
    return w, inv_R, psi


class Scalar_source_X(Scalar_field_X):
    """Class for unidimensional scalar sources.

    Args:
        x (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n` .
        wavelength (float): wavelength of the incident field
        n_background (float): refractive index of background
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n` .
        self.wavelength (float): wavelength of the incident field.
        self.u (numpy.array): equal size than x. complex field
        self.quality (float): quality of RS algorithm
        self.info (str): description of data
        self.type (str): Class of the field
        self.date (str): date when performed
    """

    def __init__(self, x: NDArrayFloat | None = None, wavelength: float = 0, n_background: float = 1.0, info: str = ""):
        super().__init__(x, wavelength, n_background, info)
        self.type = "Scalar_source_X"

    @check_none("x", raise_exception=bool_raise_exception)
    def plane_wave(self, A: float = 1.0, theta: float = 0.0, z0: float = 0.0):
        """Plane wave.

        Args:
            A (float): maximum amplitude
            theta (float): angle in radians
            z0 (float): constant value for phase shift
        """
        # wave vector
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        self.u = A * np.exp(1.0j * k * (self.x * np.sin(theta) + z0 * np.cos(theta)))

    @check_none("x", raise_exception=bool_raise_exception)
    def gauss_beam(self, x0: float, w0: float, z0: float, A: float = 1, theta: float = 0.0):
        """Gaussian beam with its waist w0 at z = z0 (z0 > 0: converging beam at z = 0).

        u = A sqrt(w0 / w) exp(-(x - x0)^2 / w^2) exp(i [-k z0 + k (x - x0)^2 / (2 R) + psi / 2]), with the
        width w, the radius of curvature R and the Gouy phase psi of gauss_beam_parameters. In one dimension the
        amplitude is sqrt(w0 / w) and the Gouy phase psi / 2, so the power does not depend on z0.

        Args:
            x0 (float): x position of center
            w0 (float): beam waist (radius at 1/e^2 of the intensity)
            z0 (float): position of the waist
            A (float): maximum amplitude at the waist
            theta (float): angle in radians
        """
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        w, inv_R, psi = gauss_beam_parameters(self.wavelength / self.n_background, w0, z0)

        amplitude = A * np.sqrt(w0 / w) * np.exp(-((self.x - x0) ** 2) / (w**2))
        phase1 = np.exp(1j * k * ((self.x - x0) * np.sin(theta)))  # rotation
        phase2 = np.exp(1j * (-k * z0 + psi / 2 + k * (self.x - x0) ** 2 * inv_R / 2))

        self.u = amplitude * phase1 * phase2

    @check_none("x", raise_exception=bool_raise_exception)
    def super_gauss_beam(self, x0: float, w0: float, z0: float, power: float = 2.0, A: float = 1, theta: float = 0.0):
        """Super-Gaussian beam, exp(-(``|x - x0|`` / w)^power), with the width, curvature and phases of gauss_beam.

        Args:
            x0 (float): x position of center
            w0 (float): minimum beam width
            z0 (float): position of beam width
            power (float): power of the super-Gaussian profile
            A (float): maximum amplitude
            theta (float): angle in radians
        """
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        w, inv_R, psi = gauss_beam_parameters(self.wavelength / self.n_background, w0, z0)

        amplitude = A * np.sqrt(w0 / w) * np.exp(-(np.abs(self.x - x0) ** power) / (np.abs(w) ** power))
        phase1 = np.exp(1j * k * ((self.x - x0) * np.sin(theta)))  # rotation
        phase2 = np.exp(1j * (-k * z0 + psi / 2 + k * (self.x - x0) ** 2 * inv_R / 2))

        self.u = amplitude * phase1 * phase2

        return self

    @check_none("x", raise_exception=bool_raise_exception)
    def spherical_wave(self, A: float, x0: float, z0: float, normalize: bool = False):
        """Wave of a point source at (x0, z0): A exp(-i sign(z0) k R) / sqrt(R), with R = sqrt((x - x0)^2 + z0^2).

        In one dimension a point source is a line source (infinite in y): the wave is cylindrical,
        proportional to H0(k R) ~ exp(i k R) / sqrt(R), as RS of a source of one pixel. It is each axis of the
        astigmatic Scalar_source_XY.spherical_wave.

        Args:
            A (float): amplitude of the source (the amplitude at x = x0 is A / sqrt(``|z0|``))
            x0 (float): x position of source
            z0 (float): z position of source
            normalize (bool): If True, maximum of the amplitude is 1
        """
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        Rz = np.sqrt((self.x - x0) ** 2 + z0**2)

        # cylindrical wave: the amplitude falls as 1/sqrt(R) (1/R in three dimensions)
        self.u = A * np.exp(-1.0j * np.sign(z0) * k * Rz) / np.sqrt(Rz)

        if normalize is True:
            self.u = self.u / (np.abs(self.u).max() + 1.012034e-12)

    @check_none("x", raise_exception=bool_raise_exception)
    def wavelets(self, kind: str, x0s: NDArray, z0s: NDArray, As: NDArray, phases: NDArray = 0, w0: float = 0.0):
        """Generates a beam profile z(x) with wavelets: spherical waves or gaussian beams. Each wavelet is defined by its position (x0, z0), amplitude A, and phase.
        The resulting field is the sum of all wavelets, each contributing a spherical or gaussian wave at its respective position.
        The phase is useful for generating beams with partially coherence, where each wavelet can have a different phase.
        If the phase is constant, then the resulting field is a coherent superposition of wavelets.

        Args:
            kind (str): 'spherical' or 'gaussian'
            x0s (NDArray): array of x0 positions
            y0s (NDArray): array of y0 positions
            z0s (NDArray): array of z0 positions
            As (NDArray): array of amplitudes at the positions x0s
            phases (NDArray, optional): array of phases at the positions x0s. Defaults to 0.
            w0 (float, optional): beam waist for Gaussian profile. Defaults to 0. If w0=0, then the beam waist is equal to the wavlength.

        Raises:
            ValueError: If kind is not 'spherical' or 'gaussian'.
            ValueError: If x0s, y0s, z0s, and As do not have the same length.

        Returns:
            Scalar_source_X: Amplitude distribution at the origin for the given light profile.
        """
        if kind not in ["spherical", "gaussian"]:
            raise ValueError("kind must be 'spherical' or 'gaussian'")

        if isinstance(x0s, (list, tuple)):
            x0s = np.array(x0s)
        if isinstance(z0s, (list, tuple)):
            z0s = np.array(z0s)
        if isinstance(As, (list, tuple)):
            As = np.array(As)
        if isinstance(phases, (list, tuple)):
            phases = np.array(phases)

        if isinstance(phases, (int, float)):
            phases = phases * np.ones_like(x0s)

        if isinstance(As, (int, float)):
            As = As * np.ones_like(x0s)

        if isinstance(z0s, (int, float)):
            z0s = z0s * np.ones_like(x0s)

        if isinstance(x0s, (int, float)):
            x0s = x0s * np.ones_like(z0s)

        if len(x0s) != len(z0s) or len(x0s) != len(As) or len(x0s) != len(phases):
            raise ValueError("x0s, z0s, As, and phases must have the same length")

        if w0 == 0:
            w0 = self.wavelength

        # Initialize the field
        self.u = np.zeros_like(self.x, dtype=np.complex128)

        u0 = self.duplicate(clear=True)

        for i, x0, z0, A in zip(range(len(x0s)), x0s, z0s, As):
            if kind == "spherical":
                u0.spherical_wave(A=A, x0=x0, z0=z0)
            elif kind == "gaussian":
                u0.gauss_beam(A=A, x0=x0, z0=z0, w0=w0)

            # Add the contribution of this source to the total field
            self.u = self.u + u0.u * np.exp(1j * phases[i])

    @check_none("x", "u", raise_exception=bool_raise_exception)
    def partial_coherence(
        self,
        lc: float | None = None,
        s: float | None = None,
        has_draw: bool = True,
        verbose: bool = True,
        degree_of_coherence: float | None = None,
        distance: float | None = None,
    ) -> None:
        """partial_coherence.

        Apply partial coherence to the optical field. It generates a random phase to the field based on Gaussian distribution with a given correlation length and standard deviation.

        This method modifies the `u` attribute of the instance by multiplying it with a roughness field generated by`roughness_2D`.

        There are two ways to give it: with the roughness (lc, s), or with the degree of coherence between two points at
        a distance, for example degree_of_coherence=0.5, distance=20 * um. Each call is one realization: the degree of
        coherence is that of the average of the intensities of many of them.

        Args:
            lc (float, float) | float: correlation length of the roughness in microns
            s (float): standard deviation of the roughness in microns. With degree_of_coherence it is optional:
                wavelength / (2 n) by default.
            has_draw (bool, optional): Whether to draw the result. Defaults to True.
            verbose (bool, optional): Prints statistics about the roughness. Defaults to True.
            degree_of_coherence (float, optional): modulus of the degree of coherence, between 0 and 1, of two points
                separated by distance. Instead of lc.
            distance (float, optional): distance in microns of degree_of_coherence.

        References:
            J.A. Ogilvy "Theory of wave scattering from random rough surfaces" Adam Hilger (1991) p.224.
        """

        if (degree_of_coherence is None) != (distance is None):
            raise ValueError("partial_coherence: degree_of_coherence and distance have to be given together.")
        if degree_of_coherence is not None:
            if lc is not None:
                raise ValueError("partial_coherence: give lc or degree_of_coherence, not both.")
            lc, s = roughness_from_coherence(degree_of_coherence, distance, self.wavelength, self.n_background, s)
        elif lc is None or s is None:
            raise ValueError("partial_coherence: give lc and s, or degree_of_coherence and distance.")

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        t_rough = roughness_1D(x=self.x, t=lc, s=s)

        self.u *= np.exp(1j * k * t_rough)  # Apply roughness to the source.

        if has_draw:
            plt.figure()
            plt.plot(self.x, t_rough / (2 * np.pi))
            plt.xlabel("x (um)")
            plt.ylabel(r"Roughness (radians/2$\pi$)")

            plt.figure()
            plt.hist((t_rough / (2 * np.pi)).flatten(), bins=100)

        if verbose:
            print(rf"Mean roughness    : {np.mean(t_rough / (2 * np.pi)):.3f} loops")
            print(rf"Standard deviation: {np.std(t_rough / (2 * np.pi)):.3f} loops")

    @check_none("x", raise_exception=bool_raise_exception)
    def plane_waves_dict(self, params: dict):
        """Several plane waves with parameters defined in dictionary

        Args:
            params: list with a dictionary:
                A (float): maximum amplitude
                theta (float): angle in radians
                z0 (float): constant value for phase shift
        """
        # wave vector
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        self.u = np.zeros_like(self.x, dtype=complex)
        for p in params:
            self.u = self.u + p["A"] * np.exp(1.0j * k * (self.x * np.sin(p["theta"]) + p["z0"] * np.cos(p["theta"])))

    @check_none("x", raise_exception=bool_raise_exception)
    def plane_waves_several_inclined(self, A: float, num_beams: int, max_angle: float):
        """Several parallel plane waves.

        Args:
            A (float): maximum amplitude
            num_beams (int): number of ints
            max_angle (float): maximum angle for beams
        """

        t = np.zeros_like(self.x, dtype=complex)
        angle = max_angle / num_beams
        for i in range(num_beams):
            theta = -max_angle / 2 + angle * (i + 0.5)
            self.plane_wave(theta=theta, z0=0)
            t = t + self.u
        self.u = t

    @check_none("x", raise_exception=bool_raise_exception)
    def gauss_beams_several_parallel(
        self, A: float, num_beams: int, w0: float, z0: float, x_central: float, x_range: float, theta: float = 0.0
    ):
        """Several parallel gauss beams

        Args:
            A (float): maximum amplitude
            num_beams (int): number of gaussian beams (equidistintan)
            w0 (float): beam width of the bemas
            z0 (float): constant value for phase shift
            x_central (float): central position of rays
            x_range (float): range of rays
            theta (float): angle of the parallel beams
        """

        t = np.zeros_like(self.x, dtype=complex)
        distance = x_range / num_beams
        for i in range(num_beams):
            xi = x_central - x_range / 2 + distance * (i + 0.5)
            self.gauss_beam(x0=xi, w0=w0, z0=z0, A=A, theta=theta)
            t = t + self.u
        self.u = t

    @check_none("x", raise_exception=bool_raise_exception)
    def gauss_beams_several_inclined(self, A: float, num_beams: int, w0: float, x0: float, z0: float, max_angle: float):
        """Several inclined gauss beams

        Args:
            A (float): maximum amplitude
            num_beams (int): number of gaussian beams (equidistintan)
            w0 (float): beam width of the bemas
            x0 (fl(float): maximum amplitude
            num_beams (int): number of ints
            maoat): initial position of gauss beam at x
            z0 (float): constant value for phase shift
            max_angle (float): maximum angle for beams
        """

        t = np.zeros_like(self.x, dtype=complex)
        angle = max_angle / num_beams
        for i in range(num_beams):
            thetai = -max_angle / 2 + angle * (i + 0.5)
            self.gauss_beam(x0=x0, w0=w0, z0=z0, A=A, theta=thetai)
            t = t + self.u
        self.u = t
