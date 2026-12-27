# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        rigorous.py
# Purpose:     Rigorous solutions of the Maxwell equations for simple objects
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------

"""
Rigorous solutions of the Maxwell equations for simple objects, lit by a plane wave. They are the reference to know
if the approximate methods (WPM, FPWPM, BWPM, thin element) are valid for a given problem.

Functions of the module:

    * ``multilayer``: transmittances and reflectances of a stack of flat layers.
    * ``cylinder``: field E, H of an infinite cylinder along y, as a Vector_field_XZ.
    * ``sphere``: field E, H of a sphere (Mie solution), as a Vector_field_XZ (plane y = 0) or a Vector_field_XYZ.
    * ``rcwa_1d``: efficiency of the diffraction orders of a grating with grooves along y.
    * ``cylinder_efficiencies``, ``sphere_efficiencies``: extinction, scattering and absorption.
    * ``layers_from_profile``: layers for rcwa_1d of a grating with any profile (blazed, sinusoidal).

Conventions, as in the rest of diffractio: lengths in micrometers, angles in radians, time dependence
exp(-i w t), so an absorbing medium has the index n + i kappa with kappa > 0. TM has the magnetic field along y
(components Ex, Ez) and TE the electric field along y (component Ey). The results go in the order TM, TE.

When to use them: they are made to check other methods and to know where these are valid, not to replace them.
Each function only solves its object, with a plane wave: there are no lenses, finite beams or several objects.

    * multilayer and rcwa_1d with small periods are fast, and they can also be used to design coatings and gratings.
    * The time of cylinder and sphere is proportional to the number of points, and grows a little faster than
      radius / wavelength. A sphere in a volume (parameter y) needs about 5 s and 600 MB for 1e6 points.
    * The time of rcwa_1d grows with num_orders**3 and its memory with num_orders**2, and num_orders grows with
      period / wavelength: with periods of hundreds of wavelengths, use WPM, which is valid there.

References (each function says which one it follows):

    * [Born] M. Born and E. Wolf, Principles of Optics, 7th ed. (Cambridge University Press, 1999).
      doi:10.1017/CBO9781139644181
    * [Bohren] C. F. Bohren and D. R. Huffman, Absorption and Scattering of Light by Small Particles (Wiley, 1983).
      doi:10.1002/9783527618156
    * [Mie] G. Mie, "Beitraege zur Optik trueber Medien, speziell kolloidaler Metalloesungen", Ann. Phys. 330,
      377-445 (1908). doi:10.1002/andp.19083300302
    * [Parratt] L. G. Parratt, "Surface studies of solids by total reflection of X-rays", Phys. Rev. 95, 359 (1954).
      doi:10.1103/PhysRev.95.359
    * [Moharam 1981] M. G. Moharam and T. K. Gaylord, "Rigorous coupled-wave analysis of planar-grating
      diffraction", J. Opt. Soc. Am. 71, 811 (1981). doi:10.1364/JOSA.71.000811
    * [Moharam 1995] M. G. Moharam et al., "Stable implementation of the rigorous coupled-wave analysis for
      surface-relief gratings: enhanced transmittance matrix approach", J. Opt. Soc. Am. A 12, 1077 (1995).
      doi:10.1364/JOSAA.12.001077
    * [Li] L. Li, "Use of Fourier series in the analysis of discontinuous periodic structures", J. Opt. Soc. Am. A
      13, 1870 (1996). doi:10.1364/JOSAA.13.001870
"""

from collections.abc import Sequence

from scipy.constants import epsilon_0, mu_0
from scipy.linalg import toeplitz
from scipy.sparse import csr_matrix
from scipy.special import hankel1, jve

from .__init__ import np
from .utils_typing import NDArrayFloat
from .vector_fields_XYZ import Vector_field_XYZ
from .vector_fields_XZ import Vector_field_XZ

Z0 = np.sqrt(mu_0 / epsilon_0)  # impedance of free space
NEGLIGIBLE = 1e-20  # the series end when the incident wave of that order is smaller, at the surface


def _check_polarization(polarization: str) -> None:
    if polarization not in ("TM", "TE"):
        raise ValueError(f"polarization must be 'TM' or 'TE', not {polarization!r}")


def _radial_interpolation(radii: NDArrayFloat, k: float):
    """Positions where the radial functions of a series are computed, and function that interpolates them.

    The special functions are slow and there are as many radii as points. These functions are smooth, so they are
    computed with 100 points per wavelength and interpolated with polynomials of 6 points (relative error of 1e-9).

    Args:
        radii (np.array): distance of each point to the center.
        k (float): modulus of the wavenumber in the medium, plus 10 / radius: the orders decay from the surface
            in a fraction of the radius.

    Returns:
        nodes (np.array), interpolate (function): from an array (len(nodes), m) to (len(radii), m).
    """
    start, end = radii.min(), radii.max()
    num = int(np.ceil((end - start) * k * 100 / (2 * np.pi))) + 6
    if radii.size <= num:
        return radii, lambda values: values

    nodes, step = np.linspace(start, end, num, retstep=True)
    first = np.clip(((radii - start) / step).astype(int) - 2, 0, num - 6)
    t = (radii - start) / step - first
    weights = np.ones((radii.size, 6))
    for i in range(6):
        for j in range(6):
            if i != j:
                weights[:, i] *= (t - j) / (i - j)
    columns = first[:, None] + np.arange(6)
    rows = np.arange(0, 6 * radii.size + 1, 6)
    matrix = csr_matrix((weights.ravel(), columns.ravel(), rows), shape=(radii.size, num))
    return nodes, lambda values: matrix @ values


# Multilayers -------------------------------------------------------------------------------------


def multilayer(
    n: Sequence,
    thicknesses: Sequence[float],
    wavelength: float | NDArrayFloat,
    theta: float | NDArrayFloat = 0.0,
    amplitudes: bool = False,
):
    """Transmittances and reflectances of a stack of flat layers, with all the multiple reflections.

    The coefficients are added from the last interface to the first one. Only decaying exponentials appear, so
    thick metallic layers do not overflow, as they do with the product of 2x2 matrices.

    Reference: the recursion of [Parratt], with the Fresnel coefficients of both polarizations. It is equivalent to the
    characteristic matrices of [Born], sec. 1.6.

    Args:
        n (sequence): refractive indexes: incident medium, layers and last medium. Each one can be an array, for
            example the index at each wavelength.
        thicknesses (sequence): thicknesses of the layers, len(n) - 2 values.
        wavelength (float or np.array): wavelength in vacuum.
        theta (float or np.array): angle of incidence. Arrays of wavelength and theta are broadcast.
        amplitudes (bool): if True, it returns the complex coefficients of the electric field, as fresnel_equations.

    Returns:
        T_TM, T_TE, R_TM, R_TE, as transmitances_reflectances (t_TM, t_TE, r_TM, r_TE if amplitudes). The
        absorption is 1 - R - T.

    Example:
        A quarter-wave layer of MgF2 on glass:

        T_TM, T_TE, R_TM, R_TE = multilayer([1, 1.38, 1.5], [0.55 / (4 * 1.38)], wavelength=0.55)
    """
    if len(n) < 2 or len(thicknesses) != len(n) - 2:
        raise ValueError(f"{len(n)} refractive indexes need {max(len(n) - 2, 0)} thicknesses, not {len(thicknesses)}")

    n = [np.asarray(n_j, dtype=complex) for n_j in n]
    k0 = 2 * np.pi / np.asarray(wavelength, dtype=float)
    kx = n[0] * np.sin(theta)  # in units of k0, the same in all the layers

    def kz_of(n_j):
        alpha = n_j**2 - kx**2
        kz = np.sqrt(alpha)
        return np.where((alpha.real < 0) & (kz.imag < 0), -kz, kz)  # evanescent waves decay

    kz = [kz_of(n_j) for n_j in n]
    phases = [np.exp(1j * k0 * kz_j * d) for kz_j, d in zip(kz[1:-1], thicknesses)]

    results = {}
    for polarization in ("TM", "TE"):
        # tangential field: Hy in TM and Ey in TE
        q = [kz_j / n_j**2 for kz_j, n_j in zip(kz, n)] if polarization == "TM" else kz
        r = (q[-2] - q[-1]) / (q[-2] + q[-1])
        t = 2 * q[-2] / (q[-2] + q[-1])
        for j in range(len(n) - 3, -1, -1):
            r_j = (q[j] - q[j + 1]) / (q[j] + q[j + 1])
            t_j = 2 * q[j] / (q[j] + q[j + 1])
            bounces = 1 + r_j * r * phases[j] ** 2
            r, t = (r_j + r * phases[j] ** 2) / bounces, t_j * t * phases[j] / bounces
        if amplitudes:
            t = t * n[0] / n[-1] if polarization == "TM" else t  # from Hy to E
            results[polarization] = t, r
        else:
            results[polarization] = np.abs(t) ** 2 * q[-1].real / q[0].real, np.abs(r) ** 2

    (t_TM, r_TM), (t_TE, r_TE) = results["TM"], results["TE"]
    # with k0: a single interface does not depend on the wavelength, but it has its shape
    shape = np.broadcast_shapes(np.shape(k0), np.shape(t_TM), np.shape(r_TM))
    return tuple(np.broadcast_to(value, shape).copy()[()] for value in (t_TM, t_TE, r_TM, r_TE))


# Cylinder ----------------------------------------------------------------------------------------


def _cylinder_coefficients(size: float, m: complex, polarization: str):
    """Coefficients of the scattered (a) and internal (c) waves of a cylinder, for each order n = 0, 1, ...

    The internal wave is c J_n(m k r) exp(-|Im(m size)|): without overflow in metals.

    Reference: [Bohren], sec. 8.4 (b_nI in TE, a_nII in TM), here with n = 0, 1, ... and exp(-i w t).

    Args:
        size (float): 2 pi n_background radius / wavelength.
        m (complex): refractive index relative to that of the background.
        polarization (str): 'TM' or 'TE'.
    """
    p = 1 if polarization == "TE" else m**2  # u and (1/p) du/dr are continuous, with u = Ey or Hy
    a, c = [], []
    n = 0
    while True:
        J, J_next = jve(n, size), jve(n + 1, size)
        if n > max(size, 2) and abs(J) < NEGLIGIBLE:
            return np.array(a), np.array(c)
        H, H_next = hankel1(n, size), hankel1(n + 1, size)
        J_in, J_in_next = jve(n, m * size), jve(n + 1, m * size)
        dJ, dH, dJ_in = n * J / size - J_next, n * H / size - H_next, n * J_in / (m * size) - J_in_next
        denominator = m * dJ_in * H - p * J_in * dH
        a.append((m * dJ_in * J - p * J_in * dJ) / denominator)
        c.append(-2j * p / (np.pi * size * denominator))  # with the Wronskian of J and H
        n += 1


def cylinder_efficiencies(
    radius: float, refractive_index: complex, wavelength: float, n_background: float = 1.0, polarization: str = "TM"
) -> tuple[float, float, float]:
    """Efficiencies of a cylinder at normal incidence: power divided by that falling on its diameter.

    Reference: [Bohren], sec. 8.4.

    Args:
        radius (float): radius of the cylinder.
        refractive_index (complex): refractive index of the cylinder.
        wavelength (float): wavelength in vacuum.
        n_background (float): refractive index of the medium around, real.
        polarization (str): 'TM' (H along the axis) or 'TE' (E along the axis).

    Returns:
        Q_ext, Q_sca, Q_abs: extinction, scattering and absorption (Q_ext = Q_sca + Q_abs).
    """
    _check_polarization(polarization)
    size = 2 * np.pi * n_background * radius / wavelength
    a, _ = _cylinder_coefficients(size, complex(refractive_index) / n_background, polarization)
    weight = np.where(np.arange(a.size) == 0, 1, 2)
    Q_ext = 2 / size * np.sum(weight * a.real)
    Q_sca = 2 / size * np.sum(weight * np.abs(a) ** 2)
    return float(Q_ext), float(Q_sca), float(Q_ext - Q_sca)


def cylinder(
    x: NDArrayFloat,
    z: NDArrayFloat,
    radius: float,
    refractive_index: complex,
    wavelength: float,
    n_background: float = 1.0,
    polarization: str = "TM",
    r0: tuple[float, float] = (0.0, 0.0),
) -> Vector_field_XZ:
    """Exact field of an infinite cylinder along y, lit by the plane wave exp(i k z) of amplitude 1.

    Series of Bessel functions. The incident wave is added exactly: its series converges slowly far away.

    Reference: [Bohren], sec. 8.4.

    Args:
        x (np.array): positions x.
        z (np.array): positions z.
        radius (float): radius of the cylinder.
        refractive_index (complex): refractive index of the cylinder (n + i kappa in metals).
        wavelength (float): wavelength in vacuum.
        n_background (float): refractive index of the medium around, real.
        polarization (str): 'TM' (Ex, Ez, Hy: H along the axis) or 'TE' (Ey, Hx, Hz: E along the axis).
        r0 (float, float): position (x0, z0) of the axis.

    Returns:
        Vector_field_XZ: E, H and refractive index, to draw it or to compare it with FPWPM and BWPM.
    """
    _check_polarization(polarization)
    field = Vector_field_XZ(x, z, wavelength, n_background)
    k0 = 2 * np.pi / wavelength
    k = k0 * n_background
    m = complex(refractive_index) / n_background
    size = k * radius
    X, Z = field.X - r0[0], field.Z - r0[1]
    r = np.maximum(np.hypot(X, Z), 1e-9 * radius)
    phi = np.arctan2(X, Z)  # from the axis z
    inside = r < radius

    # u: Ey in TE, Z0 Hy in TM. Derivatives du/dr and (1/r) du/dphi
    u, du_r, du_phi = (np.zeros(X.shape, dtype=complex) for _ in range(3))
    a, c = _cylinder_coefficients(size, m, polarization)
    for region, k_region, coefficients in ((~inside, k, -a), (inside, k * m, c)):
        if not region.any():
            continue
        radii_all = r[region]
        radii, interpolate = _radial_interpolation(radii_all, abs(k_region) + 10 / radius)
        rho = k_region * radii
        if region is inside:
            scale = np.exp(np.abs(rho.imag) - abs((m * size).imag))

            def radial(n, rho=rho, scale=scale):
                return jve(n, rho) * scale
        else:

            def radial(n, rho=rho):
                return hankel1(n, rho)

        sums = np.zeros((3, radii_all.size), dtype=complex)
        rotation, angular = np.exp(1j * phi[region]), np.ones(radii_all.size, dtype=complex)
        f_next = radial(0)
        for n, coefficient in enumerate(coefficients):
            f, f_next = f_next, radial(n + 1)
            weight = coefficient * 1j**n * (1 if n == 0 else 2)  # the orders n and -n add up
            terms = weight * np.column_stack((f, k_region * (n * f / rho - f_next), -n * f / radii))
            terms = interpolate(terms)
            sums[0] += terms[:, 0] * angular.real  # cos(n phi)
            sums[1] += terms[:, 1] * angular.real
            sums[2] += terms[:, 2] * angular.imag  # sin(n phi)
            angular *= rotation
        u[region], du_r[region], du_phi[region] = sums

    du_dz = np.cos(phi) * du_r - np.sin(phi) * du_phi
    du_dx = np.sin(phi) * du_r + np.cos(phi) * du_phi
    incident = np.where(inside, 0, np.exp(1j * k * Z))
    u += incident
    du_dz += 1j * k * incident

    phase = np.exp(1j * k * r0[1])  # the phase of the incident wave is 0 at z = 0
    zeros = np.zeros_like(u)
    field.n = np.where(inside, complex(refractive_index), n_background)
    if polarization == "TE":  # H = curl E / (i k0 Z0)
        field.Ex, field.Ey, field.Ez = zeros, phase * u, zeros.copy()
        field.Hx, field.Hy, field.Hz = 1j * phase * du_dz / (k0 * Z0), zeros.copy(), -1j * phase * du_dx / (k0 * Z0)
    else:  # E = i curl(Z0 H) / (k0 n**2); amplitude 1 of E is n_background of Z0 H
        factor = 1j * phase * n_background / (k0 * field.n**2)
        field.Ex, field.Ey, field.Ez = -factor * du_dz, zeros, factor * du_dx
        field.Hx, field.Hy, field.Hz = zeros.copy(), phase * n_background * u / Z0, zeros.copy()
    return field


# Sphere ------------------------------------------------------------------------------------------


def _spherical(function, n: int, rho):
    """Spherical function sqrt(pi / (2 rho)) F_{n + 1/2}(rho)."""
    return np.sqrt(np.pi / (2 * rho)) * function(n + 0.5, rho)


def _mie_coefficients(size: float, m: complex):
    """Mie coefficients a, b (scattered wave) and c, d (internal wave) for the orders n = 1, 2, ...

    The internal functions are j_n(m k r) exp(-|Im(m size)|): without overflow in metals.

    Reference: [Bohren], Eqs. (4.53) for a and b, and (4.52) for c and d.

    Args:
        size (float): 2 pi n_background radius / wavelength.
        m (complex): refractive index relative to that of the background.
    """
    a, b, c, d = [], [], [], []
    mx = m * size
    n = 1
    while True:
        psi = size * _spherical(jve, n, size)
        if n > max(size, 2) and abs(psi) < NEGLIGIBLE:
            return tuple(np.array(values) for values in (a, b, c, d))
        # Riccati-Bessel functions and their derivatives: [rho f_n]' = rho f_{n-1} - n f_n
        d_psi = size * _spherical(jve, n - 1, size) - n * psi / size
        xi = size * _spherical(hankel1, n, size)
        d_xi = size * _spherical(hankel1, n - 1, size) - n * xi / size
        psi_in = mx * _spherical(jve, n, mx)
        d_psi_in = mx * _spherical(jve, n - 1, mx) - n * psi_in / mx
        denominator_a = m * psi_in * d_xi - xi * d_psi_in
        denominator_b = psi_in * d_xi - m * xi * d_psi_in
        a.append((m * psi_in * d_psi - psi * d_psi_in) / denominator_a)
        b.append((psi_in * d_psi - m * psi * d_psi_in) / denominator_b)
        c.append(1j * m / denominator_b)  # with the Wronskian psi xi' - psi' xi = i
        d.append(1j * m / denominator_a)
        n += 1


def sphere_efficiencies(
    radius: float, refractive_index: complex, wavelength: float, n_background: float = 1.0
) -> tuple[float, float, float]:
    """Mie efficiencies of a sphere: power divided by that falling on its section, pi radius**2.

    Reference: [Bohren], Eqs. (4.61) and (4.62).

    Args:
        radius (float): radius of the sphere.
        refractive_index (complex): refractive index of the sphere.
        wavelength (float): wavelength in vacuum.
        n_background (float): refractive index of the medium around, real.

    Returns:
        Q_ext, Q_sca, Q_abs: extinction, scattering and absorption (Q_ext = Q_sca + Q_abs).
    """
    size = 2 * np.pi * n_background * radius / wavelength
    a, b, _, _ = _mie_coefficients(size, complex(refractive_index) / n_background)
    weight = 2 * np.arange(1, a.size + 1) + 1
    Q_ext = 2 / size**2 * np.sum(weight * (a + b).real)
    Q_sca = 2 / size**2 * np.sum(weight * (np.abs(a) ** 2 + np.abs(b) ** 2))
    return float(Q_ext), float(Q_sca), float(Q_ext - Q_sca)


def _mie_field(X, Y, Z, radius: float, m: complex, k: float):
    """E and Z0 H / n_background at the points X, Y, Z, for the incident wave Ex = exp(i k z).

    Reference: [Bohren], sec. 4.2 and 4.3: series of the vector harmonics M and N, with the recurrence (4.47) of the
    angular functions pi and tau.

    Returns:
        E, H (arrays with shape (3, *X.shape)) and the mask of the points inside the sphere.
    """
    size = k * radius
    r = np.maximum(np.sqrt(X**2 + Y**2 + Z**2), 1e-9 * radius)
    inside = r < radius
    transverse = np.hypot(X, Y)
    cos_t, sin_t = np.clip(Z / r, -1, 1), transverse / r
    phi = np.arctan2(Y, X)
    cos_p, sin_p = np.cos(phi), np.sin(phi)

    # components r, theta, phi without their factors cos(phi) or sin(phi)
    E, H = np.zeros((3, *X.shape), dtype=complex), np.zeros((3, *X.shape), dtype=complex)
    a, b, c, d = _mie_coefficients(size, m)
    for region, k_region in ((~inside, k), (inside, k * m)):
        if not region.any():
            continue
        radii, interpolate = _radial_interpolation(r[region], abs(k_region) + 10 / radius)
        rho = k_region * radii
        if region is inside:
            scale = np.exp(np.abs(rho.imag) - abs((m * size).imag))
            # E = c M - i d N,  H = -m (d M + i c N)
            coefficients = c, -1j * d, -m * d, -1j * m * c

            def radial(n, rho=rho, scale=scale):
                return _spherical(jve, n, rho) * scale
        else:
            # E = i a N - b M,  H = i b N + a M
            coefficients = -b, 1j * a, a, 1j * b

            def radial(n, rho=rho):
                return _spherical(hankel1, n, rho)

        cos, sin = cos_t[region], sin_t[region]
        pi_previous, pi_n = np.zeros_like(cos), np.ones_like(cos)
        E_region, H_region = np.zeros((3, cos.size), dtype=complex), np.zeros((3, cos.size), dtype=complex)
        f = radial(0)
        for n in range(1, a.size + 1):
            if n > 1:
                pi_previous, pi_n = pi_n, ((2 * n - 1) * cos * pi_n - n * pi_previous) / (n - 1)
            tau_n = n * cos * pi_n - (n + 1) * pi_previous
            f_previous, f = f, radial(n)
            # f, radial part of N and [rho f]' / rho
            wave, wave_r, wave_t = interpolate(np.column_stack((f, n * (n + 1) * f / rho, f_previous - n * f / rho))).T
            wave_r = wave_r * sin * pi_n
            E_M, E_N, H_M, H_N = (1j**n * (2 * n + 1) / (n * (n + 1)) * value[n - 1] for value in coefficients)
            E_region[0] += E_N * wave_r
            E_region[1] += E_M * pi_n * wave + E_N * tau_n * wave_t
            E_region[2] -= E_M * tau_n * wave + E_N * pi_n * wave_t
            H_region[0] += H_N * wave_r
            H_region[1] += -H_M * pi_n * wave + H_N * tau_n * wave_t
            H_region[2] += -H_M * tau_n * wave + H_N * pi_n * wave_t
        E[:, region], H[:, region] = E_region, H_region

    def cartesian(F, factor_rt, factor_p):
        F_r, F_t, F_p = F[0] * factor_rt, F[1] * factor_rt, F[2] * factor_p
        radial_part = F_r * sin_t + F_t * cos_t
        return np.array(
            [radial_part * cos_p - F_p * sin_p, radial_part * sin_p + F_p * cos_p, F_r * cos_t - F_t * sin_t]
        )

    E, H = cartesian(E, cos_p, sin_p), cartesian(H, sin_p, cos_p)
    incident = np.where(inside, 0, np.exp(1j * k * Z))
    E[0] += incident
    H[1] += incident
    return E, H, inside


def sphere(
    x: NDArrayFloat,
    z: NDArrayFloat,
    radius: float,
    refractive_index: complex,
    wavelength: float,
    y: NDArrayFloat | None = None,
    n_background: float = 1.0,
    polarization: str = "TM",
    r0: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Vector_field_XZ | Vector_field_XYZ:
    """Exact field of a sphere, lit by the plane wave exp(i k z) of amplitude 1: the Mie solution.

    Series of vector spherical harmonics. The incident wave is added exactly: its series converges slowly far away.

    Reference: [Mie], with the notation of [Bohren], ch. 4.

    Args:
        x (np.array): positions x.
        z (np.array): positions z.
        radius (float): radius of the sphere.
        refractive_index (complex): refractive index of the sphere (n + i kappa in metals).
        wavelength (float): wavelength in vacuum.
        y (np.array or None): positions y. If None, the field in the plane y = 0.
        n_background (float): refractive index of the medium around, real.
        polarization (str): incident electric field along x ('TM') or along y ('TE').
        r0 (float, float, float): position (x0, y0, z0) of the center.

    Returns:
        Vector_field_XZ, or Vector_field_XYZ if y is given: E, H and refractive index.
    """
    _check_polarization(polarization)
    k = 2 * np.pi * n_background / wavelength
    if y is None:
        field = Vector_field_XZ(x, z, wavelength, n_background)
        X, Y, Z = field.X, np.zeros_like(field.X), field.Z
    else:
        field = Vector_field_XYZ(x, y, z, wavelength, n_background)
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    X, Y, Z = X - r0[0], Y - r0[1], Z - r0[2]
    m = complex(refractive_index) / n_background

    if polarization == "TM":
        E, H, inside = _mie_field(X, Y, Z, radius, m, k)
    else:  # the solution for Ex, rotated 90 degrees around z: (x, y) -> (-y, x)
        E, H, inside = _mie_field(Y, -X, Z, radius, m, k)
        E, H = (np.array([-F[1], F[0], F[2]]) for F in (E, H))

    phase = np.exp(1j * k * r0[2])  # the phase of the incident wave is 0 at z = 0
    field.Ex, field.Ey, field.Ez = phase * E
    field.Hx, field.Hy, field.Hz = phase * n_background / Z0 * H
    field.n = np.where(inside, complex(refractive_index), n_background)
    return field


# Gratings ----------------------------------------------------------------------------------------


def _regions(layer, period: float, n1: float) -> list[tuple[float, float, complex]]:
    """Regions (x1, x2, index) of a layer that fill the period: the empty parts have the index n1."""
    if np.ndim(layer) == 0:
        return [(0.0, period, complex(layer))]
    regions, position = [], None
    layer = sorted(layer, key=lambda region: region[0])
    for x1, x2, index in layer:
        if x2 <= x1:
            raise ValueError(f"The region ({x1}, {x2}) must have x1 < x2")
        if position is not None:
            if x1 < position - 1e-9 * period:
                raise ValueError(f"The regions of a layer overlap at x = {x1}")
            regions.append((position, x1, complex(n1)))
        regions.append((x1, x2, complex(index)))
        position = x2
    if not regions:
        return [(0.0, period, complex(n1))]
    end = layer[0][0] + period
    if position > end + 1e-9 * period:
        raise ValueError(f"The regions of a layer are wider than the period, {period}")
    regions.append((position, end, complex(n1)))
    return regions


def _fourier_matrix(values, regions, period: float, num_orders: int):
    """Toeplitz matrix f_{m-n} with the Fourier coefficients of a function constant in each region."""
    p = np.arange(-2 * num_orders, 2 * num_orders + 1)
    f = np.zeros(p.size, dtype=complex)
    for value, (x1, x2, _) in zip(values, regions):
        # integral of exp(-2 pi i p x / period) in the region
        width = (x2 - x1) / period
        f += value * width * np.sinc(p * width) * np.exp(-1j * np.pi * p * (x1 + x2) / period)
    return toeplitz(f[2 * num_orders :], f[2 * num_orders :: -1])


def layers_from_profile(
    x: NDArrayFloat, height: NDArrayFloat, refractive_index: complex, num_layers: int = 20
) -> list[tuple[float, list]]:
    """Layers for rcwa_1d of a surface relief height(x) on the last medium: a staircase of num_layers steps.

    Args:
        x (np.array): positions, from the beginning to the end of a period, both included.
        height (np.array): height of the relief at each x, measured from its lowest point towards the light.
        refractive_index (complex): refractive index of the relief, usually that of the last medium.
        num_layers (int): number of layers.

    Returns:
        list: layers (thickness, regions), the first one is that of the incident side.

    Example:
        Blazed grating of period 10 um and height 1 um:

        layers = layers_from_profile([0, 10], [0, 1], refractive_index=1.5)
    """
    x, height = np.asarray(x, dtype=float), np.asarray(height, dtype=float)
    thickness = (height.max() - height.min()) / num_layers
    layers = []
    for j in reversed(range(num_layers)):
        level = height - height.min() - (j + 0.5) * thickness
        above = level > 0
        crossings = np.flatnonzero(above[1:] != above[:-1])
        positions = x[crossings] - level[crossings] * (x[crossings + 1] - x[crossings]) / (
            level[crossings + 1] - level[crossings]
        )
        limits = np.r_[x[:1][above[:1]], positions, x[-1:][above[-1:]]]
        layers.append((thickness, [(x1, x2, refractive_index) for x1, x2 in zip(limits[::2], limits[1::2]) if x2 > x1]))
    return layers


def rcwa_1d(
    layers: Sequence,
    period: float,
    wavelength: float,
    n1: float = 1.0,
    n2: complex = 1.0,
    theta: float = 0.0,
    num_orders: int = 20,
    outputs: tuple[bool, bool, bool, bool] = (True, True, True, True),
):
    """Efficiency of the diffraction orders of a grating with grooves along y: rigorous coupled-wave analysis.

    The grating is a stack of layers with a refractive index constant by pieces. In each layer the field is a sum
    of 2 num_orders + 1 plane waves.

    References: the method is that of [Moharam 1981], with the recursion of [Moharam 1995], stable with thick layers,
    and the Fourier factorization of [Li], which makes TM converge.

    Convergence: compare the result with that of a larger num_orders. Dielectrics need a few orders more than
    the propagating ones, period * n / wavelength; metals in TM may need more than 50.

    Args:
        layers (sequence): (thickness, regions) of each layer, from the incident side. regions is a list of
            (x1, x2, refractive_index); the rest of the period has the index n1. In a uniform layer regions can be
            its refractive index.
        period (float): period of the grating.
        wavelength (float): wavelength in vacuum.
        n1 (float): refractive index of the incident medium, real.
        n2 (complex): refractive index of the last medium.
        theta (float): angle of incidence.
        num_orders (int): the orders from -num_orders to num_orders are computed.
        outputs (bool, bool, bool, bool): selects the outputs, as in transmitances_reflectances.

    Returns:
        orders, T_TM, T_TE, R_TM, R_TE: order numbers and efficiency of each order, power divided by the
        incident one (None if it is not selected). The efficiency of evanescent orders is 0. The order m has
        n sin(theta_m) = n1 sin(theta) + m wavelength / period.

    Example:
        Glass grating of period 1 um, with ridges of 0.5 um and height 0.6 um:

        orders, T_TM, T_TE, R_TM, R_TE = rcwa_1d([(0.6, [(0, 0.5, 1.5)])], period=1, wavelength=0.6328, n2=1.5)
    """
    if np.iscomplexobj(n1) and np.imag(n1) != 0:
        raise ValueError("n1 must be real: in an absorbing medium the incident power is not defined")
    n1, n2 = float(np.real(n1)), complex(n2)
    k0 = 2 * np.pi / wavelength
    orders = np.arange(-num_orders, num_orders + 1)
    kx = n1 * np.sin(theta) + orders * wavelength / period  # in units of k0
    kz_1, kz_2 = np.sqrt(n1**2 - kx**2 + 0j), np.sqrt(n2**2 - kx**2 + 0j)
    identity = np.eye(orders.size, dtype=complex)
    layers = [(thickness, _regions(layer, period, n1)) for thickness, layer in layers]

    results = {}
    for polarization, needed in (("TM", outputs[0] or outputs[2]), ("TE", outputs[1] or outputs[3])):
        if not needed:
            results[polarization] = None, None
            continue
        TE = polarization == "TE"
        q1, q2 = (kz_1, kz_2) if TE else (kz_1 / n1**2, kz_2 / n2**2)
        # tangential fields F, G at the first side of each layer, for the amplitudes of the last medium
        F, G, transfer = identity, np.diag(q2), identity
        for thickness, regions in reversed(layers):
            permittivity = np.array([index**2 for _, _, index in regions])
            epsilon = _fourier_matrix(permittivity, regions, period, num_orders)
            if TE:
                matrix = epsilon - np.diag(kx**2)
            else:
                inverse = _fourier_matrix(1 / permittivity, regions, period, num_orders)
                matrix = np.linalg.solve(inverse, identity - kx[:, None] * np.linalg.inv(epsilon) * kx[None, :])
            gamma_squared, W = np.linalg.eig(matrix)
            gamma = np.sqrt(gamma_squared.astype(complex))
            gamma = np.where(gamma.imag < -1e-12, -gamma, gamma)  # the modes decay
            gamma = np.where(np.abs(gamma) < 1e-9, 1e-9, gamma)  # a grazing mode: V would be singular
            V = W * gamma if TE else inverse @ (W * gamma)
            X = np.exp(1j * k0 * gamma * thickness)
            a, b = np.linalg.solve(W, F), np.linalg.solve(V, G)
            forward_inverse = np.linalg.inv((a + b) / 2)
            backward = X[:, None] * ((a - b) / 2 @ forward_inverse) * X[None, :]
            F, G = W @ (identity + backward), V @ (identity - backward)
            transfer = transfer @ (forward_inverse * X[None, :])
        incident = np.zeros(orders.size, dtype=complex)
        incident[num_orders] = 1
        amplitudes = np.linalg.solve(q1[:, None] * F + G, 2 * q1[num_orders] * incident)
        r, t = F @ amplitudes - incident, transfer @ amplitudes
        flux = q1[num_orders].real
        results[polarization] = np.abs(t) ** 2 * q2.real / flux, np.abs(r) ** 2 * q1.real / flux

    (T_TM, R_TM), (T_TE, R_TE) = results["TM"], results["TE"]
    values = [value if output else None for value, output in zip((T_TM, T_TE, R_TM, R_TE), outputs)]
    return orders, *values
