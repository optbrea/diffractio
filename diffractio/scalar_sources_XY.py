# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_sources_XY.py
# Purpose:     Define the Scalar_source_XY class for generating scalar sources
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_source_XY: light sources in a plane XY.

Created with ``Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)``. Its parent is
Scalar_field_XY: it has all its methods.

Lengths are in micrometres (um = 1). u has shape (len(y), len(x)): u[j, i] is the field at (x[i], y[j]).

Main methods:

    * Beams: ``plane_wave``, ``gauss_beam``, ``super_gauss_beam``, ``spherical_wave``
    * Beams with structure: ``vortex_beam``, ``laguerre_beam``, ``hermite_gauss_beam``, ``zernike_beam``,
      ``bessel_beam``
    * Several beams: ``plane_waves_dict``, ``plane_waves_several_inclined``, ``gauss_beams_several_parallel``,
      ``gauss_beams_several_inclined``, ``wavelets``
    * Partial coherence: ``partial_coherence``
"""
# flake8: noqa

import os
from math import factorial

from scipy.special import eval_hermite, j0, j1, jv

from .__init__ import np, plt
from .config import bool_raise_exception
from .scalar_fields_XY import Scalar_field_XY
from .scalar_sources_X import gauss_beam_parameters
from .utils_common import check_none
from .utils_math import fZernike, laguerre_polynomial_nk
from .utils_optics import roughness_2D, roughness_from_coherence
from .utils_typing import NDArray, NDArrayFloat


class Scalar_source_XY(Scalar_field_XY):
    """Class for XY scalar sources.

    Args:
        x (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n` .
        y (numpy.array): linear array with equidistant positions for y values
        wavelength (float): wavelength of the incident field
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n` .
        self.y (numpy.array): linear array with equidistant positions for y values
        self.wavelength (float): wavelength of the incident field.
        self.u (numpy.array): (x,z) complex field
        self.info (str): String with info about the simulation
    """

    def __init__(
        self,
        x: NDArrayFloat | None = None,
        y: NDArrayFloat | None = None,
        wavelength: float | None = None,
        n_background: float = 1.0,
        info: str = "",
    ):
        super().__init__(x, y, wavelength, n_background, info)
        self.type = "Scalar_source_XY"

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def plane_wave(self, A: float = 1, theta: float = 0.0, phi: float = 0.0, z0: float = 0.0):
        """Plane wave. self.u = A * np.exp(1.j * k *
                         (self.X * np.sin(theta) * np.cos(phi) +
                          self.Y * np.sin(theta) * np.sin(phi) + z0 * np.cos(theta)))

        According to https://en.wikipedia.org/wiki/Spherical_coordinate_system: physics (ISO 80000-2:2019 convention)

        Args:
            A (float): maximum amplitude
            theta (float): angle in radians
            phi (float): angle in radians
            z0 (float): constant value for phase shift
        """
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        self.u = A * np.exp(
            1.0j
            * k
            * (self.X * np.sin(theta) * np.cos(phi) + self.Y * np.sin(theta) * np.sin(phi) + z0 * np.cos(theta))
        )

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def gauss_beam(
        self,
        r0: tuple[float, float],
        w0: tuple[float, float] | float,
        z0: tuple[float, float] | float,
        alpha: float = 0.0,
        beta: float = 0.0,
        A: float = 1,
        theta: float = 0.0,
        phi: float = 0.0,
    ):
        """Gaussian beam with its waist w0 at z = z0 (z0 > 0: converging beam at z = 0).

            u = A sqrt(w0x / wx) sqrt(w0y / wy) exp(-x'^2 / wx^2 - y'^2 / wy^2)
            exp(i [-k (z0x + z0y) / 2 + k x''^2 / (2 R_x) + k y''^2 / (2 R_y) + (psi_x + psi_y) / 2]),

        with x', y' the coordinates from r0 rotated alpha, x'', y'' the coordinates from r0 rotated beta, and the
        widths, radii of curvature and Gouy phases of scalar_sources_X.gauss_beam_parameters. With w0x = w0y and
        z0x = z0y it is the standard Gaussian beam, A (w0 / w) exp(-r^2 / w^2) exp(i [-k z0 + k r^2 / (2 R) + psi]).
        The power does not depend on z0.

        Args:
            r0 (float, float): (x,y) position of center
            w0 (float, float): (w0x, w0y) beam waist (radius at 1/e^2 of the intensity)
            z0 (float, float): (z0x, z0y) position of the waist for each axis (could be different: astigmatic beam)
            alpha (float): rotation angle of the axis of the elliptical gaussian amplitude
            beta (float): rotation angle of the axis of the main directions of the wavefront (it can be different from alpha)
            A (float): maximum amplitude at the waist
            theta (float): angle in radians (angle of k with respect to z))
            phi (float): angle in radians (azimuth of k)
        """
        self.super_gauss_beam(r0, w0, z0, power=2.0, alpha=alpha, beta=beta, A=A, theta=theta, phi=phi)

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def super_gauss_beam(
        self,
        r0: tuple[float, float],
        w0: tuple[float, float] | float,
        z0: tuple[float, float] | float,
        power: tuple[float, float] | float = 2.0,
        alpha: float = 0.0,
        beta: float = 0.0,
        A: float = 1,
        theta: float = 0.0,
        phi: float = 0.0,
    ):
        """Super-Gaussian beam, exp(-``|x'/wx|^power_x`` - ``|y'/wy|^power_y``), with the widths, curvatures and phases
        of gauss_beam (power = 2 is gauss_beam).

        Args:
            r0 (float, float): (x,y) position of center
            w0 (float, float): (w0x, w0y) minimum beam width
            z0 (float, float): (z0x, z0y) position of beam width for each axis (could be different)
            power (float, float): (power_x, power_y) powers of the super-Gaussian profile
            alpha (float): rotation angle of the axis of the elliptical gaussian amplitude
            beta (float): rotation angle of the axis of the main directions of the wavefront (it can be different from alpha)
            A (float): maximum amplitude
            theta (float): angle in radians (angle of k with respect to z))
            phi (float): angle in radians (azimuth of k)
        """

        if isinstance(w0, (float, int, complex, np.number)):
            w0 = (w0, w0)

        if isinstance(z0, (float, int, complex, np.number)):
            z0 = (z0, z0)

        if isinstance(power, (float, int, complex, np.number)):
            power = (power, power)

        w0x, w0y = w0
        x0, y0 = r0
        z0x, z0y = z0
        powx, powy = power
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        wx, inv_R_x, psi_x = gauss_beam_parameters(self.wavelength / self.n_background, w0x, z0x)
        wy, inv_R_y, psi_y = gauss_beam_parameters(self.wavelength / self.n_background, w0y, z0y)

        X = self.X - x0
        Y = self.Y - y0
        X_alpha = X * np.cos(alpha) + Y * np.sin(alpha)
        Y_alpha = -X * np.sin(alpha) + Y * np.cos(alpha)
        X_beta = X * np.cos(beta) + Y * np.sin(beta)
        Y_beta = -X * np.sin(beta) + Y * np.cos(beta)

        amplitude = (
            A
            * np.sqrt(w0x / wx)
            * np.sqrt(w0y / wy)
            * np.exp(-(np.abs(X_alpha) ** powx) / (wx**powx))
            * np.exp(-(np.abs(Y_alpha) ** powy) / (wy**powy))
        )
        phase1 = np.exp(1.0j * k * (self.X * np.sin(theta) * np.cos(phi) + self.Y * np.sin(theta) * np.sin(phi)))
        phase2 = np.exp(
            1j
            * (-k * (z0x + z0y) / 2 + (psi_x + psi_y) / 2 + k * X_beta**2 * inv_R_x / 2 + k * Y_beta**2 * inv_R_y / 2)
        )

        self.u = amplitude * phase1 * phase2

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def spherical_wave(
        self,
        r0: tuple[float, float],
        z0: tuple[float, float] | float,
        A: float = 1,
        radius: float = 0.0,
        normalize: bool = False,
    ):
        """Spherical wave from a point source at (x0, y0, z0): A exp(-i sign(z0) k R) / R,
        with R = sqrt((x - x0)^2 + (y - y0)^2 + z0^2), as in Scalar_source_X.spherical_wave.

        With z0 = (z0x, z0y) and z0x != z0y the wave is astigmatic: curvature 1/z0x along x and 1/z0y
        along y, A exp(-i k [sign(z0x) (R_x - ``|z0x|``) + sign(z0y) (R_y - ``|z0y|``)
        + (z0x + z0y) / 2]) / sqrt(R_x R_y), with R_x = sqrt((x - x0)^2 + z0x^2),
        R_y = sqrt((y - y0)^2 + z0y^2). It is the paraxial point source when z0x = z0y. z0x = 0 (or z0y = 0)
        means no curvature along x (or y).

        Args:
            r0 (float, float): (x,y) position of source
            z0 (float) or (float, float): z0 or (z0x, z0y) position of source. With two different values,
                the source is astigmatic
            A (float): maximum amplitude
            radius (float): radius for mask
            normalize (bool): If True, maximum of the amplitude is 1
        """

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        x0, y0 = r0
        if isinstance(z0, (int, float, np.number)):
            z0 = (z0, z0)
        z0x, z0y = z0

        R2 = (self.X - x0) ** 2 + (self.Y - y0) ** 2

        if radius > 0:
            amplitude = R2 <= radius**2
        else:
            amplitude = 1

        if z0x == z0y and z0x != 0:
            R = np.sqrt(R2 + z0x**2)
            self.u = amplitude * A * np.exp(-1.0j * np.sign(z0x) * k * R) / R
        else:
            phase = k * (z0x + z0y) / 2
            R_xy = 1.0
            for X, z0_i in ((self.X - x0, z0x), (self.Y - y0, z0y)):
                if z0_i != 0:
                    R_i = np.sqrt(X**2 + z0_i**2)
                    phase = phase + np.sign(z0_i) * k * (R_i - abs(z0_i))
                    R_xy = R_xy * R_i
            self.u = amplitude * A * np.exp(-1.0j * phase) / np.sqrt(R_xy)

        if normalize is True:
            self.u = self.u / (np.abs(self.u).max() + 1.012034e-12)

    def wavelets(
        self, kind: str, x0s: NDArray, y0s: NDArray, z0s: NDArray, As: NDArray, phases: NDArray = 0.0, w0: float = 0.0
    ):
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

        """

        if kind not in ["spherical", "gaussian"]:
            raise ValueError("kind must be 'spherical' or 'gaussian'")

        if isinstance(x0s, (list, tuple)):
            x0s = np.array(x0s)
        if isinstance(y0s, (list, tuple)):
            y0s = np.array(y0s)
        if isinstance(z0s, (list, tuple)):
            z0s = np.array(z0s)
        if isinstance(As, (list, tuple)):
            As = np.array(As)
        if isinstance(phases, (list, tuple)):
            phases = np.array(phases)

        if isinstance(As, (int, float)):
            As = As * np.ones_like(x0s)
        if isinstance(z0s, (int, float)):
            z0s = z0s * np.ones_like(x0s)
        if isinstance(x0s, (int, float)):
            x0s = x0s * np.ones_like(z0s)
        if isinstance(y0s, (int, float)):
            y0s = y0s * np.ones_like(z0s)

        if isinstance(phases, (int, float)):
            phases = phases * np.ones_like(x0s)

        if w0 == 0.0:
            w0 = self.wavelength

        if len(phases) != len(x0s) or len(As) != len(x0s) or len(z0s) != len(x0s) or len(y0s) != len(x0s):
            raise ValueError("x0s, y0s, z0s, As, and phases must have the same length")

        # Initialize the field
        self.u = np.zeros_like(self.X, dtype=np.complex128)

        u0 = self.duplicate(clear=True)

        for i, x0, y0, z0, A in zip(range(len(x0s)), x0s, y0s, z0s, As):
            if kind == "spherical":
                u0.spherical_wave(A=A, r0=(x0, y0), z0=z0)
            elif kind == "gaussian":
                u0.gauss_beam(A=A, r0=(x0, y0), z0=z0, w0=w0)

            self.u = self.u + u0.u * np.exp(1j * phases[i])

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def partial_coherence(
        self,
        lc: tuple[float, float] | float | None = None,
        s: float | None = None,
        has_draw: bool = True,
        verbose: bool = True,
        degree_of_coherence: float | None = None,
        distance: tuple[float, float] | float | None = None,
    ) -> None:
        """partial_coherence. Apply partial coherence to the optical field. It generates a random phase to the field based on
        a Gaussian distribution with a given correlation length and standard deviation.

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
            distance ((float, float) | float, optional): distance in microns of degree_of_coherence (along x and y).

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

        t_rough = roughness_2D(x=self.x, y=self.y, t=lc, s=s)

        self.u *= np.exp(1j * k * t_rough)  # Apply roughness to the source.

        if has_draw:
            extension = [self.x[0], self.x[-1], self.y[0], self.y[-1]]
            plt.figure()
            plt.imshow(t_rough / (2 * np.pi), extent=extension, aspect="auto", origin="lower", cmap="seismic")
            plt.xlabel("x (um)")
            plt.ylabel("t (um)")
            plt.title("Roughness profile")
            plt.colorbar(label=r"Roughness (radians/2$\pi$)")
            plt.axis("scaled")

            plt.figure()
            plt.hist((t_rough / (2 * np.pi)).flatten(), bins=100)

        if verbose:
            print(rf"Mean roughness    : {np.mean(t_rough / (2 * np.pi)):.3f} loops")
            print(rf"Standard deviation: {np.std(t_rough / (2 * np.pi)):.3f} loops")

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def vortex_beam(self, A: float, r0: tuple[float, float], w0: tuple[float, float] | float, m: int):
        """Vortex beam.

        Args:
            A (float): Amplitude
            r0 (float, float): (x,y) position of source
            w0 (float): width of the vortex beam
            m (int): order of the vortex beam

        Example:
            vortex_beam(r0=(0*um, 0*um), w0=100*um, m=1)
        """

        if isinstance(w0, (float, int, complex)):
            w0x, w0y = w0, w0
        else:
            w0x, w0y = w0

        x0, y0 = r0
        amplitude = ((self.X - x0) + 1.0j * np.sign(m) * (self.Y - y0)) ** np.abs(m) * np.exp(
            -((self.X - x0) ** 2 / w0x**2 + (self.Y - y0) ** 2 / w0y**2)
        )

        self.u = A * amplitude / np.abs(amplitude).max()

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def hermite_gauss_beam(
        self,
        r0: tuple[float, float],
        A: float,
        w0: tuple[float, float] | float,
        n: int,
        m: int,
        z: float,
        z0: tuple[float, float] | float,
    ):
        """Hermite Gauss beam.

        Args:
            A (float): amplitude of the Hermite Gauss beam.
            r0 (float, float): (x,y) position of the beam center.
            w0 (float, float): Gaussian waist.
            n (int): order in x.
            m (int): order in y.
            z (float): Propagation distance.
            z0 (float, float): Beam waist position at each dimension

        Example:
             hermite_gauss_beam(A: float = 1, r0=(0*um, 0*um), w0=(100*um, 50*um), n=2, m=3, z=0)
        """
        # Prepare space
        X = self.X - r0[0]
        Y = self.Y - r0[1]

        r2 = np.sqrt(2)

        if isinstance(w0, (float, int, complex)):
            w0x, w0y = w0, w0
        else:
            w0x, w0y = w0

        if isinstance(z0, (float, int, complex)):
            z0x, z0y = z0, z0
        else:
            z0x, z0y = z0

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        # Calculate propagation
        zx = z - z0x
        zRx = k * w0x**2 / 2
        wx = w0x * np.sqrt(1 + zx**2 / zRx**2)
        if zx == 0:
            Rx = np.inf
        else:
            Rx = zx + zRx**2 / zx

        zy = z - z0y
        zRy = k * w0y**2 / 2
        wy = w0y * np.sqrt(1 + zy**2 / zRy**2)
        if zy == 0:
            Ry = np.inf
        else:
            Ry = zy + zRy**2 / zy

        # Calculate amplitude
        A = A * np.sqrt(2 ** (1 - n - m) / (np.pi * factorial(n) * factorial(m))) * np.sqrt(w0x * w0y / (wx * wy))
        Ex = eval_hermite(n, r2 * X / wx) * np.exp(-(X**2) / wx**2)
        Ey = eval_hermite(m, r2 * Y / wy) * np.exp(-(Y**2) / wy**2)

        # Calculate phase
        Ef = (
            np.exp(1j * k * (X**2 / (2 * Rx) + Y**2 / (2 * Ry)))  # it was k x^2 / R (B185)
            * np.exp(-1j * (0.5 + n) * np.arctan(zx / zRx))
            * np.exp(-1j * (0.5 + m) * np.arctan(zy / zRy))
            * np.exp(1j * k * (zx + zy) / 2)
        )

        self.u = A * Ex * Ey * Ef

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def laguerre_beam(
        self, r0: tuple[float, float], A: float, w0: tuple[float, float] | float, n: int, l: int, z: float, z0: float
    ):
        """Laguerre beam.

        Args:
            A (float): amplitude of the Hermite Gauss beam.
            r0 (float, float): (x,y) position of the beam center.
            w0 (float): Gaussian waist.
            n (int): radial order.
            l (int): angular order.
            z (float): Propagation distance.
            z0 (float): Beam waist position.

        Example:
            laguerre_beam(A: float = 1, r0=(0*um, 0*um),  w0=1*um,  p=0, l=0,  z=0)
        """
        # Prepare space
        X = self.X - r0[0]
        Y = self.Y - r0[1]
        Ro2 = X**2 + Y**2
        Ro = np.sqrt(Ro2)
        Th = np.arctan2(Y, X)

        # Parameters
        r2 = np.sqrt(2)
        z = z - z0
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        # Calculate propagation
        zR = k * w0**2 / 2
        w = w0 * np.sqrt(1 + z**2 / zR**2)
        if z == 0:
            R = np.inf
        else:
            R = z + zR**2 / z

        # Calculate amplitude
        A = A * w0 / w
        Er = laguerre_polynomial_nk(2 * Ro2 / w**2, n, abs(l)) * np.exp(-Ro2 / w**2) * (r2 * Ro / w) ** abs(l)

        # Calculate phase
        # curvature k r^2 / (2 R) and Gouy phase (2 n + |l| + 1) arctan(z / zR) (B185)
        Ef = np.exp(1j * (k * Ro2 / (2 * R) + l * Th)) * np.exp(-1j * (2 * n + abs(l) + 1) * np.arctan(z / zR))

        self.u = A * Er * Ef

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def zernike_beam(
        self, A: float, r0: tuple[float, float], radius: float, n: tuple[int], m: tuple[int], c_nm: tuple[float]
    ):
        """Zernike beam.

        Args:
            A (float): amplitude of the Zernike beam beam
            r0 (float, float): (x,y) position of source
            radius (float): width of the beam
            n (tuple): list of integers with orders
            m (tuple): list of integers with orders
            c_nm (tuple): list of coefficients, in radians

        Example:
             zernike_beam(A= 1, r0=(0*um, 0*um), radius=5*mm, n=[1, 3, 3, 5, 5, 5], m=[1, 1, 3, 1, 3, 5], c_nm=[.25, 1, 1, 1, 1, 1])
        """

        # normalizing to radius 1
        x0, y0 = r0
        R = np.sqrt((self.X - x0) ** 2 + (self.Y - y0) ** 2) / radius

        # phase as sum of Zernike functions
        phase = np.zeros(self.X.shape, dtype=float)
        for s in range(len(n)):
            phase = phase + c_nm[s] * fZernike(self.X - x0, self.Y - y0, n[s], m[s], radius)

        self.u = A * np.exp(1.0j * np.real(phase))

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def bessel_beam(
        self,
        A: float,
        r0: tuple[float, float],
        alpha: float,
        n: int,
        theta: float = 0.0,
        phi: float = 0.0,
        z0: float = 0,
    ):
        """Bessel beam produced by an axicon. Bessel-beams are generated unp.sing 2D axicons.

        Args:
            A (float): amplitude of the Bessel beam
            r0 (float, float): (x,y) position of source
            alpha (float): angle of the beam generator
            n (int): order of the beam
            theta (float): angle in radians
            phi (float): angle in radians
            z0 (float): constant value for phase shift

        References:
            J. Durnin, J. Miceli, and J. H. Eberly, Phys. Rev. Lett. 58, 1499 (1987).
            F. Courvoisier, et al. "Surface nanoprocessing with nondiffracting femtosecond Bessel beams" Optics Letters Vol. 34, No. 20 3163 (2009)
        """

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        x0, y0 = r0
        R = np.sqrt((self.X - x0) ** 2 + (self.Y - y0) ** 2)
        beta = k * np.cos(alpha)

        if n == 0:
            jbessel = j0(k * np.sin(alpha) * R)
        elif n == 1:
            jbessel = j1(k * np.sin(alpha) * R)
        else:
            jbessel = jv(n, k * np.sin(alpha) * R)

        self.u = (
            A
            * jbessel
            * np.exp(1j * beta * z0)  # z0 only shifts the phase: beta = k cos(alpha), propagation constant
            * np.exp(1.0j * k * (self.X * np.sin(theta) * np.cos(phi) + self.Y * np.sin(theta) * np.sin(phi)))
        )

    @check_none("X", "Y", "u", raise_exception=bool_raise_exception)
    def plane_waves_dict(self, params: dict):
        """Several plane waves with parameters defined in dictionary

        Args:
            params: list with a dictionary:
                A (float): maximum amplitude
                theta (float): angle in radians
                phi (float): angle in radians
                z0 (float): constant value for phase shift
        """
        # wave vector
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        self.u = np.zeros_like(self.u, dtype=complex)
        for p in params:
            self.u = self.u + p["A"] * np.exp(
                1.0j
                * k
                * (
                    self.X * np.sin(p["theta"]) * np.cos(p["phi"])
                    + self.Y * np.sin(p["theta"]) * np.sin(p["phi"])
                    + p["z0"] * np.cos(p["theta"])
                )
            )

    @check_none("X", "Y", "u", raise_exception=bool_raise_exception)
    def plane_waves_several_inclined(
        self, A: float, num_beams: tuple[int, int], max_angle: tuple[float, float], z0: float = 0
    ):
        """Several parallel plane waves.

        Args:
                A (float): maximum amplitude
                num_beams (int, int): number of beams in the x and y directions
                max_angle (float, float): maximum angle of the beams
                z0 (float): position of the beams
        """

        num_beams_x, num_beams_y = num_beams
        max_angle_x, max_angle_y = max_angle

        t = np.zeros_like(self.u, dtype=complex)
        anglex = max_angle_x / num_beams_x
        angley = max_angle_y / num_beams_y

        for i in range(num_beams_x):
            for j in range(num_beams_y):
                theta = np.pi / 2 - max_angle_x / 2 + anglex * (i + 0.5)
                phi = np.pi / 2 - max_angle_y / 2 + angley * (j + 0.5)
                self.plane_wave(A, theta, phi, z0)
                t = t + self.u

        self.u = t

    @check_none("X", "Y", "u", raise_exception=bool_raise_exception)
    def gauss_beams_several_parallel(
        self,
        r0: tuple[float, float],
        A: float,
        num_beams: tuple[int, int],
        w0: tuple[float, float] | float,
        z0: tuple[float, float] | float,
        r_range: tuple[float, float],
        theta: float = 0.0,
        phi: float = 0.0,
    ):
        """Several parallel gauss beams

        Args:
            A (float): maximum amplitude
            num_beams (int, int): number of gaussian beams (equidistintan) in x and y direction.
            w0 (float): beam width of the bemas
            z0 (float): constant value for phase shift
            r0 (float, float): central position of rays (x_c, y_c)
            r_range (float, float): range of rays x, y
            theta (float): angle
            phi (float): angle
        """

        x_range, y_range = r_range
        x_central, y_central = r0
        num_beams_x, num_beams_y = num_beams

        dist_x = x_range / num_beams_x
        dist_y = y_range / num_beams_y

        t = np.zeros_like(self.u, dtype=complex)
        for i in range(num_beams_x):
            xi = x_central - x_range / 2 + dist_x * (i + 0.5)
            for j in range(num_beams_y):
                yi = y_central - y_range / 2 + dist_y * (j + 0.5)
                self.gauss_beam(r0=(xi, yi), w0=w0, z0=z0, A=A, theta=theta, phi=phi)
                t = t + self.u

        self.u = t

    @check_none("u", raise_exception=bool_raise_exception)
    def gauss_beams_several_inclined(
        self,
        A: float,
        num_beams,
        w0: tuple[float, float] | float,
        r0: tuple[float, float],
        z0: tuple[float, float] | float,
        max_angle: tuple[float, float],
    ):
        """Several inclined gauss beams

        Args:
            A (float): maximum amplitude
            num_beams (int, int): number of gaussian beams (equidistintan) in x and y direction.
            w0 (float): beam width
            r0 (float, float): central position of rays (x_c, y_c)
            z0 (float): constant value for phase shift
            max_angle (float, float): maximum angles
        """

        num_beams_x, num_beams_y = num_beams
        max_angle_x, max_angle_y = max_angle
        angle_x = max_angle_x / num_beams_x
        angle_y = max_angle_y / num_beams_y

        t = np.zeros_like(self.u, dtype=complex)
        for i in range(num_beams_x):
            thetai = np.pi / 2 - max_angle_x / 2 + angle_x * (i + 0.5)
            for j in range(num_beams_y):
                phii = np.pi / 2 - max_angle_y / 2 + angle_y * (j + 0.5)
                self.gauss_beam(r0=r0, w0=w0, z0=z0, A=A, theta=thetai, phi=phii)
                t = t + self.u
