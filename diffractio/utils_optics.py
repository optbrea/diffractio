# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        utils_optics.py
# Purpose:     Utility functions for optics operations
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------

# flake8: noqa

"""General purpose optics functions"""

from scipy.interpolate import Akima1DInterpolator
from scipy.ndimage import map_coordinates
from scipy.signal import argrelextrema

from .__init__ import degrees, np, plt, um
from .utils_common import import_optional, warn_user
from .utils_math import fft_convolution1d, fft_convolution2d, is_grazing, nearest
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat


def roughness_1D(x: NDArrayFloat, t: float, s: float, kind: str = "normal"):
    """Rough surface, 1D.

    Args:
        x (numpy.array): array with x positions
        t (float): correlation lens
        s (float): std of roughness
        kind (str): 'normal', 'uniform'

    Returns:
        (numpy.array) Topography of roughnness in microns.

    References:
        JA Oglivy "Theory of wave scattering from random surfaces" Adam Hilger p.224.

    """

    width = x[-1] - x[0]
    dx = x[1] - x[0]

    # Surface parameters

    L_width = width / (2 * dx)
    M = round(4 * t / (np.sqrt(2) * dx))

    N_width = int(np.floor(L_width + M))

    desp_width = np.arange(-M, M + 1)

    desp_width = desp_width * dx
    weights = np.exp(-2 * (desp_width**2 / t**2))

    weights = np.abs(weights / np.sqrt((weights**2).sum()))

    if kind == "normal":
        # margin of M points at each side, so that the convolution is complete in the window
        h_no_corr = s * np.random.randn(2 * N_width + 2)
        h_corr = fft_convolution1d(h_no_corr, weights)
        h_corr = h_corr[M : M + len(x)]
    elif kind == "uniform":
        h_corr = s * (np.random.rand(len(x)) - 0.5)

    return h_corr


def roughness_2D(x: NDArrayFloat, y: tuple[float, float], t: float, s: float):
    """Rough surface, 2D

    Args:
        x (numpy.array): x positions
        y (numpy.array): y positions
        t (float, float): (tx, ty), correlation length of roughness
        s (float): std of heights

    Returns:
        (numpy.array) Topography of roughnness in microns.

    Example:
        roughness(t=(50*um, 25*um), s=1*um)

    References:
        JA Oglivy "Theory of wave scattering from random surfaces" Adam Hilger p.224.
    """

    if isinstance(t, (float, int, complex)):
        t = (t, t)

    tx, ty = t

    width = x[-1] - x[0]
    length = y[-1] - y[0]
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    L_width = width / (2 * dx)
    L_length = length / (2 * dy)
    Mx = round(4 * tx / (np.sqrt(2) * dx))
    My = round(4 * ty / (np.sqrt(2) * dy))

    N_width = int(np.floor(L_width + Mx))
    N_length = int(np.floor(L_length + My))

    desp_width, desp_length = np.meshgrid(np.arange(-Mx, Mx + 1), np.arange(-My, My + 1))
    desp_width = desp_width * dx
    desp_length = desp_length * dy

    weights = np.exp(-2 * (desp_width**2 / tx**2 + desp_length**2 / ty**2))
    weights = np.abs(weights / np.sqrt((weights**2).sum()))

    # arrays (y, x), as the fields: weights has the shift in x in the columns.
    # The noise has a margin of (My, Mx) points at each side, so that the convolution is complete in the window.
    h_no_corr = s * np.random.randn(2 * N_length + 2, 2 * N_width + 2)
    h_corr = fft_convolution2d(h_no_corr, weights)
    h_corr = h_corr[My : My + len(y), Mx : Mx + len(x)]

    return h_corr


def roughness_from_coherence(degree: float, distance: float, wavelength: float, n: float = 1.0, s: float | None = None):
    """Correlation length and std of the rough surface that gives a degree of coherence at a distance.

    A random phase of std sigma = 2 pi n s / wavelength, with the correlation exp(-d**2 / lc**2) of roughness_1D and
    roughness_2D, has the degree of coherence ``|gamma(d)| = exp(-sigma**2 (1 - exp(-d**2 / lc**2)))``.

    Args:
        degree (float): modulus of the degree of coherence, between 0 and 1 (without them).
        distance (float or (float, float)): distance between the two points with this degree of coherence. With two
            values, along x and y.
        wavelength (float): wavelength in vacuum.
        n (float): refractive index of the medium.
        s (float | None): std of the roughness. None: wavelength / (2 n), sigma = pi, so that far points are
            incoherent (``|gamma| = exp(-pi**2) = 5e-5``). With a smaller s, exp(-sigma**2) is the lowest degree.

    Returns:
        lc (float or (float, float)): correlation length of the roughness.
        s (float): std of the roughness.

    References:
        J.W. Goodman "Statistical Optics" Wiley (random phase screens).
    """
    if not 0 < degree < 1:
        raise ValueError(f"degree of coherence = {degree}: it must be between 0 and 1, without them.")
    if np.any(np.asarray(distance) <= 0):
        raise ValueError(f"distance = {distance}: it must be positive.")
    if s is None:
        s = wavelength / (2 * n)
    variance = (2 * np.pi * n * s / wavelength) ** 2
    correlation = 1 + np.log(degree) / variance
    if correlation <= 0:
        raise ValueError(
            f"degree of coherence = {degree} cannot be reached with s = {s:.3g} um: the lowest one is "
            f"{np.exp(-variance):.3g}. Use a larger s."
        )
    factor = 1 / np.sqrt(-np.log(correlation))
    if np.ndim(distance) == 0:
        return float(distance * factor), s
    return tuple(float(d * factor) for d in distance), s


def beam_width_1D(u: NDArrayComplex, x: NDArrayFloat, remove_background: bool = False):
    """One dimensional beam width, according to D4σ or second moment width.

    Args:
        u (np.array): field (not intensity).
        x (np.array): x

    Returns:
        (float): width
        (float): x_mean

    References:
        https://en.wikipedia.org/wiki/Beam_diameter
    """

    intensity = np.abs(u) ** 2

    if remove_background is True:
        intensity = intensity - intensity.min()

    P = (intensity).sum()
    x_mean = (intensity * x).sum() / P
    x2_mean = (intensity * (x - x_mean) ** 2).sum() / P
    width_x = 4 * np.sqrt(x2_mean)
    return width_x, x_mean


def beam_width_2D(
    x: NDArrayFloat,
    y: NDArrayFloat,
    intensity: NDArrayFloat,
    remove_background: bool = False,
    has_draw: bool = False,
    verbose: bool = False,
):
    """2D beam width, ISO11146 width

    Args:
        x (np.array): 1d x
        y (np.array): 1d y
        intensity (np.array):  intensity
        remove_background (bool): if True removes background
        has_draw (bool): if True draws the ellipse
        verbose (bool): if True prints data

    Returns:
        (float): dx width x
        (float): dy width y
        (float): principal_axis, angle
        (str): (x_mean, y_mean, x2_mean, y2_mean, xy_mean), Moments

    References:

        * https://en.wikipedia.org/wiki/Beam_diameter

        * http://www.auniontech.com/ueditor/file/20170921/1505982360689799.pdf


    """
    X, Y = np.meshgrid(x, y)
    if remove_background is True:
        intensity = intensity - intensity.min()

    P = intensity.sum()
    x_mean = (intensity * X).sum() / P
    y_mean = (intensity * Y).sum() / P
    x2_mean = (intensity * (X - x_mean) ** 2).sum() / P
    y2_mean = (intensity * (Y - y_mean) ** 2).sum() / P
    xy_mean = (intensity * (X - x_mean) * (Y - y_mean)).sum() / P
    # gamma = (x2_mean - y2_mean) / np.abs(x2_mean - y2_mean + 1e-16)
    gamma = np.sign(x2_mean - y2_mean + 0.0000000001)
    rt = np.sqrt((x2_mean - y2_mean) ** 2 + 4 * xy_mean**2)
    dx = 2 * np.sqrt(2) * np.sqrt(x2_mean + y2_mean + gamma * rt)
    dy = 2 * np.sqrt(2) * np.sqrt(x2_mean + y2_mean - gamma * rt)

    # print(gamma)
    # print(rt)
    # print(x2_mean, y2_mean, rt, dx, dy)

    principal_axis = 0.5 * np.arctan2(2 * xy_mean, x2_mean - y2_mean)

    if verbose is True:
        print(f"dx: {dx / um:4.2f} um")
        print(f"dy: {dy / um:4.2f} um")
        print(f"principal_axis: {principal_axis / degrees:4.2f} degrees")
        print(f"x_mean: {x_mean / um:4.2f} um, y_mean: {y_mean / um:4.2f} um")
        print(
            f"x2_mean: {x2_mean / um**2:4.2f} um^2, y2_mean: {y2_mean / um**2:4.2f} um^2, xy_mean: {xy_mean / um**2:4.2f} um^2"
        )

    if has_draw is True:
        from matplotlib.patches import Ellipse

        from .scalar_fields_XY import Scalar_field_XY

        u0 = Scalar_field_XY(x, y, 1)
        u0.u = np.sqrt(intensity)
        u0.draw()
        # principal_axis is the direction of the largest width. B225
        ellipse = Ellipse(
            xy=(x_mean, y_mean), width=max(dx, dy), height=min(dx, dy), angle=principal_axis / degrees
        )

        ax = plt.gca()
        ax.add_artist(ellipse)
        ellipse.set_clip_box(ax.bbox)
        ellipse.set_alpha(0.75)
        ellipse.set_facecolor("none")
        ellipse.set_edgecolor([1, 1, 1])
        ellipse.set_linewidth(3)

    return dx, dy, principal_axis, (x_mean, y_mean, x2_mean, y2_mean, xy_mean)


def refractive_index(filename: str, wavelength: float, raw: bool = False, has_draw: bool = False):
    """gets refractive index from https://refractiveindex.info .

    * Files has to be converted to xlsx format.
    * n and k checks has to be activated.

    Args:
        filename (str): xlsx file
        wavelength (float): wavelength in microns, example, 0.6328.
        raw (bool): if True returns all the data in file.
        has_draw (bool): draw the data from the file

    Returns:
        if raw is False (float, float): n, k  from each wavelength
        if raw is True  (np.array, np.array): n,k for wavelengths in file


    """
    pd = import_optional("pandas", "excel")
    data = pd.read_excel(filename)

    wavelengths = data["Wavelength, µm"].values.astype(float)
    n = data["n"].values.astype(float)
    kappa = data["k"].values.astype(float)

    if has_draw is True:
        fig, ax1 = plt.subplots()
        ax1.set_xlabel("wavelengths (nm)")
        ax1.plot(wavelengths, n, "r", label="n")
        ax1.set_ylabel("n", color="r")
        ax1.tick_params(axis="y", labelcolor="r")
        ax2 = ax1.twinx()
        ax2.plot(wavelengths, kappa, "b", label=r"$\kappa$")
        ax2.set_ylabel(r"$\kappa$", color="b")
        ax2.tick_params(axis="y", labelcolor="b")
        fig.tight_layout()
        fig.legend()

    if raw is True:
        return wavelengths, n, kappa

    else:
        z_n = np.polyfit(wavelengths, n, 6)
        z_kappa = np.polyfit(wavelengths, kappa, 6)

        f_n = np.poly1d(z_n)
        f_kappa = np.poly1d(z_kappa)

        return f_n(wavelength), f_kappa(wavelength)


def FWHM1D(
    x: NDArrayFloat,
    intensity: NDArrayFloat,
    percentage: float = 0.5,
    remove_background: str | None = None,
    has_draw: bool = False,
):
    """Full width at half maximum (or at other height): distance between the points at each side of the maximum where
    the intensity crosses percentage * maximum. If it does not cross it, the limit of x is taken.

    Args:
        x (NDArrayFloat): x array
        intensity (NDArrayFloat): intensity array
        percentage (float, optional): height of peak to measure. Defaults to 0.5.
        remove_background (str | None, optional): 'min', 'mean', None. Defaults to None.
        has_draw (bool, optional): It draws. Defaults to False.

    Returns:
        float: value of FWHM
    """

    if remove_background == "mean":
        I_background = intensity.mean()
    elif remove_background == "min":
        I_background = intensity.min()
    else:
        I_background = 0

    intensity = intensity - I_background

    if type(remove_background) is float:
        intensity[intensity < remove_background * intensity.max()] = 0

    amp_max = intensity.max()
    amp_med = amp_max * percentage
    i_max = int(np.argmax(intensity))

    # at each side, the crossing of the level nearest to the maximum, with linear interpolation
    def crossing(i_out, i_in):
        fraction = (amp_med - intensity[i_out]) / (intensity[i_in] - intensity[i_out])
        return x[i_out] + fraction * (x[i_in] - x[i_out])

    below_left = np.flatnonzero(intensity[:i_max] < amp_med)
    below_right = np.flatnonzero(intensity[i_max:] < amp_med)
    i_left = int(below_left[-1]) if below_left.size else 0
    i_right = i_max + int(below_right[0]) if below_right.size else len(x) - 1
    x_left = crossing(i_left, i_left + 1) if below_left.size else x[0]  # the peak is cut by the window
    x_right = crossing(i_right, i_right - 1) if below_right.size else x[-1]

    FWHM_x = x_right - x_left

    amp_max = amp_max + I_background
    amp_med = amp_med + I_background

    intensity = intensity + I_background

    if has_draw is True:
        if remove_background is True:
            intensity = intensity + intensity.min()
        plt.figure()

        plt.plot(x, intensity, "k", lw=2)
        plt.plot([x[0], x[-1]], [amp_max, amp_max], "r--")
        plt.plot([x[0], x[-1]], [amp_med, amp_med], "r--")

        plt.plot(x[i_max], intensity[i_max], "ro", ms=8)
        plt.plot(x[i_right], intensity[i_right], "ro", ms=8)
        plt.plot(x[i_left], intensity[i_left], "ro", ms=8)
        plt.ylim(ymin=0)
        plt.xlim(x[0], x[-1])

    return np.squeeze(FWHM_x)


def FWHM2D(
    x: NDArrayFloat,
    y: NDArrayFloat,
    intensity: NDArrayFloat,
    percentage: float = 0.5,
    remove_background: bool = False,
    has_draw: bool = False,
    xlim: tuple[float] | None = None,
):
    """FWHM in the directions x and y, through the maximum of the intensity.


    Args:
        x (NDArrayFloat): x array
        y (NDArrayFloat): y array
        intensity (NDArrayFloat): intensity, with shape (len(y), len(x))
        percentage (float, optional): height of peak to measure. Defaults to 0.5.
        remove_background (bool, optional): 'min', 'mean', None. Defaults to False.
        has_draw (bool, optional): if True it draws. Defaults to False.
        xlim (tuple[float] | None, optional): xlim in drawing. Defaults to None.

    Returns:
        FWHM_x (float): width in x direction
        FWHM_y (float): width in y direction

    See also FWHM2D_ellipse, for elliptical beams that are not along x and y.
    """

    iy_max, ix_max = np.unravel_index(np.argmax(intensity), intensity.shape)  # the arrays are (y, x)
    Ix = intensity[iy_max, :]
    Iy = intensity[:, ix_max]

    # print(x.shape, Iy.shape)
    FWHM_x = FWHM1D(x, Ix, percentage, remove_background, has_draw=has_draw)
    if has_draw is True:
        if xlim is not None:
            plt.xlim(xlim)

    # print(y.shape, Iy.shape)
    FWHM_y = FWHM1D(y, Iy, percentage, remove_background, has_draw=has_draw)
    if has_draw is True:
        if xlim is not None:
            plt.xlim(xlim)

    return FWHM_x, FWHM_y


def FWHM2D_ellipse(
    x: NDArrayFloat,
    y: NDArrayFloat,
    intensity: NDArrayFloat,
    percentage: float = 0.5,
    remove_background: str | None = None,
    num_angles: int = 36,
    has_draw: bool = False,
):
    """FWHM of an elliptical beam in any direction: profiles through the maximum of the intensity at several angles,
    whose widths are fitted to an ellipse.

    Args:
        x (NDArrayFloat): x array
        y (NDArrayFloat): y array
        intensity (NDArrayFloat): intensity, with shape (len(y), len(x))
        percentage (float, optional): height of peak to measure. Defaults to 0.5.
        remove_background (str | None, optional): 'min', 'mean', None, background of the whole image. Defaults to None.
        num_angles (int, optional): number of profiles, between 0 and 180 degrees. Defaults to 36.
        has_draw (bool, optional): if True, draws the intensity, the points measured and the ellipse. Defaults to False.

    Returns:
        FWHM_major (float): width along the major axis of the ellipse
        FWHM_minor (float): width along the minor axis
        angle (float): angle of the major axis with the axis x, in radians, in (-pi/2, pi/2]
    """
    if num_angles < 3:
        raise ValueError(f"num_angles = {num_angles}: at least 3 are needed to fit an ellipse.")
    intensity = np.asarray(intensity, dtype=float)
    if remove_background == "min":
        intensity = intensity - intensity.min()
    elif remove_background == "mean":
        intensity = intensity - intensity.mean()

    dx, dy = x[1] - x[0], y[1] - y[0]
    iy_max, ix_max = np.unravel_index(np.argmax(intensity), intensity.shape)  # the arrays are (y, x)
    level = percentage * intensity[iy_max, ix_max]
    step = min(dx, dy) / 2

    angles = np.pi * np.arange(num_angles) / num_angles
    widths = np.zeros(num_angles)
    is_cut = False
    for i, angle in enumerate(angles):
        cos, sin = np.cos(angle), np.sin(angle)
        limits = []  # distances from the maximum to the borders of the window, at both sides
        for sign in (-1, 1):
            along_x = ((x[-1] if sign * cos > 0 else x[0]) - x[ix_max]) / (sign * cos) if abs(cos) > 1e-9 else np.inf
            along_y = ((y[-1] if sign * sin > 0 else y[0]) - y[iy_max]) / (sign * sin) if abs(sin) > 1e-9 else np.inf
            limits.append(min(along_x, along_y))
        r = step * np.arange(-int(limits[0] / step + 1e-6), int(limits[1] / step + 1e-6) + 1)
        profile = map_coordinates(intensity, (iy_max + r * sin / dy, ix_max + r * cos / dx), order=1, mode="nearest")
        if len(r) < 2:
            raise ValueError("FWHM2D_ellipse: the maximum is at a corner of the window.")
        widths[i] = FWHM1D(r, profile, percentage)
        i_center = int(np.argmin(np.abs(r)))
        is_cut = is_cut or not ((profile[:i_center] < level).any() and (profile[i_center:] < level).any())
    if is_cut:
        warn_user("FWHM2D_ellipse: the beam is cut by the window, so the widths may be wrong.")

    # (2 / width)**2 = A cos**2 + 2 B cos sin + C sin**2, with the same relative weight for all the widths
    half = widths / 2
    matrix = np.stack((np.cos(angles) ** 2, 2 * np.cos(angles) * np.sin(angles), np.sin(angles) ** 2), axis=1)
    A, B, C = np.linalg.lstsq(matrix * half[:, None] ** 2, np.ones(num_angles), rcond=None)[0]
    values, vectors = np.linalg.eigh([[A, B], [B, C]])  # from lower to higher: the first one is the major axis
    if values[0] <= 0:
        raise ValueError("FWHM2D_ellipse: the widths of the profiles do not fit to an ellipse.")
    FWHM_major, FWHM_minor = 2 / np.sqrt(values)
    angle_major = np.arctan2(vectors[1, 0], vectors[0, 0])
    if angle_major <= -np.pi / 2 + 1e-12:
        angle_major += np.pi
    elif angle_major > np.pi / 2 + 1e-12:
        angle_major -= np.pi

    if has_draw:
        plt.figure()
        plt.imshow(intensity, extent=[x[0], x[-1], y[0], y[-1]], origin="lower", aspect="auto", cmap="gist_heat")
        plt.axis("scaled")
        for sign in (-1, 1):
            plt.plot(x[ix_max] + sign * half * np.cos(angles), y[iy_max] + sign * half * np.sin(angles), "w.", ms=4)
        t = np.linspace(0, 2 * np.pi, 181)
        major, minor = FWHM_major / 2 * np.cos(t), FWHM_minor / 2 * np.sin(t)
        cos, sin = np.cos(angle_major), np.sin(angle_major)
        plt.plot(x[ix_max] + major * cos - minor * sin, y[iy_max] + major * sin + minor * cos, "c", lw=1)
        plt.xlabel(r"x ($\mu$m)")
        plt.ylabel(r"y ($\mu$m)")
        plt.title(f"{FWHM_major:.3g} x {FWHM_minor:.3g} um, {angle_major / degrees:.1f} degrees")

    return float(FWHM_major), float(FWHM_minor), float(angle_major)


def DOF(
    z: NDArrayFloat,
    widths: NDArrayFloat,
    w_factor: float = np.sqrt(2),
    w_fixed: float = 0,
    has_draw: bool = False,
    verbose: bool = False,
):
    """Determines Depth-of_focus (DOF) in terms of the width at different distances

    Args:

        z (np.array): z positions
        widths (np.array): width at positions z
        w_factor (float): range to determine z where   w = w_factor * w0, being w0 the beam waist
        w_fixed (float): If it is not 0, then it is used as w_min
        has_draw (bool): if True draws the depth of focus
        verbose (bool): if True, prints data

    References:

        B. E. A. Saleh and M. C. Teich, Fundamentals of photonics. john Wiley & sons, 2nd ed. 2007. Eqs (3.1-18) (3.1-22) page 79

    Returns:

        (float): Depth of focus
        (float): beam waist
        (float, float, float): positions (z_min, z_0, z_max) of the depth of focus
    """

    if w_fixed == 0:
        beam_waist = widths.min()
        i_w0 = np.where(widths == beam_waist)
        i_w0 = int(i_w0[0][0])

    else:
        beam_waist = w_fixed
        i_w0, _, _ = nearest(widths, beam_waist)

    left = widths[0:i_w0]
    right = widths[i_w0::]

    i_left, _, _ = nearest(left, w_factor * beam_waist)

    i_right, _, _ = nearest(right, w_factor * beam_waist)

    z_rayleigh = z[i_right + i_w0] - z[i_left]

    if verbose:
        print(i_w0, widths[i_w0])
        print(z_rayleigh)

        print(widths[i_right + i_w0], z[i_right + i_w0])
        print(widths[i_left], z[i_left])

    if has_draw:
        plt.figure()

        plt.plot(z, widths, "k", lw=2)
        plt.plot(z, -widths, "k", lw=2)
        plt.plot(z, np.zeros_like(z), "k-.", lw=2)

        plt.plot([z[i_left], z[i_left]], [-widths[i_left], widths[i_left]], "r--")
        plt.plot([z[i_right + i_w0], z[i_right + i_w0]], [-widths[i_right + i_w0], widths[i_right + i_w0]], "r--")
        plt.annotate(
            text="",
            xy=(z[i_left], -widths[i_right + i_w0]),
            xytext=(z[i_right + i_w0], -widths[i_right + i_w0]),
            arrowprops=dict(arrowstyle="<->"),
        )
        plt.text(z[i_w0], -widths.mean(), r"$z_{R}$", fontsize=18)
        plt.xlim(z[0], z[-1])
        plt.ylim(-widths.max(), widths.max())

    return z_rayleigh, beam_waist, np.array([z[i_left], z[i_w0], z[i_right + i_w0]])


def get_MTF_frequency(freqs, MTF, level: float = 0.5, has_draw: bool = True, verbose: bool = True) -> float:
    """Get frequency at which MTF crosses specified level (e.g., 0.5 for cutoff).
    Uses linear interpolation between points.
    Returns the first frequency, or None if level not crossed."""

    freqs, MTF = np.asarray(freqs), np.asarray(MTF)
    crossings = np.flatnonzero((MTF[:-1] >= level) & (MTF[1:] < level))
    if crossings.size > 0:
        i = crossings[0]
        freq_MTF = freqs[i] + (MTF[i] - level) / (MTF[i] - MTF[i + 1]) * (freqs[i + 1] - freqs[i])  # in cycles/mm
    else:
        freq_MTF = None

    if verbose and freq_MTF is None:
        print(f"the MTF does not cross the level {level}")
    elif verbose:
        print(rf"frequency at MTF = {level}: {freq_MTF:2.4f} cycles/mm")

    if has_draw:
        plt.figure()
        plt.plot(freqs, MTF, "b", label="MTF")
        plt.axhline(level, color="r", linestyle="--", label=f"Level {level}")
        if freq_MTF is not None:
            plt.axvline(freq_MTF, color="k", linestyle="--", label=f"Freq at level: {freq_MTF:.2f} cycles/mm")
        plt.xlabel("Frequency (cycles/mm)")
        plt.ylabel("MTF")
        plt.xlim(0, freqs[-1])
        plt.ylim(-0.01, 1.01)
        plt.grid()
        plt.legend()
    return freq_MTF


def MTF_ideal(
    wavelength: float,
    diameter: float,
    focal: float,
    frequencies: NDArrayFloat | None = None,
    kind: str = "1D",
    verbose: bool = False,
    has_draw: bool = False,
):
    """Determines the ideal MTF of a lens.

    References:
        https://www.edmundoptics.com/resources/application-notes/optics/introduction-to-modulation-transfer-function/

        https://www.optikos.com/wp-content/uploads/2015/10/How-to-Measure-MTF-and-other-Properties-of-Lenses.pdf

    Args:
        frequencies (numpy.array): array with frequencies in *lines/mm*
        wavelength (float): wavelength of incoming light beam
        diameter (float): diameter of lens
        focal (float): focal distance of lens
        kind (float): '1D', '2D'
        verbose (bool): if True displays limit frequency of the lens

    Returns:
        (numpy.array) MTF: Normalized MTF of ideal lens
        (float) freq_cut: maximum frequency of the lens
    """

    F_number = focal / diameter
    freq_cut = 1000.0 / (wavelength * F_number)  # lines/mm, as the wavelength is in um

    if frequencies is None:
        frequencies = np.linspace(0, 1.25 * freq_cut, 1000)

    fx_norm = np.abs(frequencies / freq_cut)

    if kind == "1D":
        MTF = 1 - np.abs(fx_norm)
        MTF[fx_norm > 1] = 0

    elif kind == "2D":
        fx2 = np.arccos(np.minimum(fx_norm, 1))
        MTF = np.abs(2 / np.pi * (fx2 - np.cos(fx2) * np.sin(fx2)))
        MTF[fx_norm > 1] = 0

        # # Another definition: https://www.optikos.com/wp-content/uploads/2015/10/How-to-Measure-MTF-and-other-Properties-of-Lenses.pdf
        # MTF = np.real(2/np.pi*(np.arccos(fx_norm)-fx_norm*np.sqrt(1-fx_norm**2)))

        # isH1 = MTF > 1
        # MTF[isH1] = 2 - MTF[isH1]
    else:
        raise ValueError(f"MTF_ideal: kind must be '1D' or '2D', not {kind!r}")

    if verbose is True:
        print(f"frequency cut = {freq_cut:4.2f} lines/mm")

    if has_draw is True:
        plt.figure()
        plt.plot(frequencies, MTF, "k")
        plt.xlabel(r"$f_x (mm^{-1})$", fontsize=18)
        plt.ylabel("MTF", fontsize=18)
        plt.xlim(left=frequencies[0], right=frequencies[-1])
        plt.ylim(bottom=-0.01, top=1.01)
        plt.title(f"$frec_c$ = {freq_cut:2.1f} (lines/mm)", fontsize=18)
        plt.grid()

    return MTF, freq_cut


def MTF_parameters(MTF: NDArrayFloat, MTF_ideal: NDArrayFloat, lines_mm: float = 50, verbose: bool = False):
    """MTF Args: strehl_ratio, mtf_50_ratio, freq_50_real, freq_50_ideal

    References:
        https://www.edmundoptics.com/resources/application-notes/optics/introduction-to-modulation-transfer-function/strehl_ratio

    frequencies of mtf are given since both MTF can have different steps

    Args:
        MTF (N,2 numpy.array): (freq, MTF) of system in lines/mm
        MTF_ideal (M,2 numpy.array): (freq, MTF) of ideal system in lines/mm
        lines_mm (float): (0-1) Height of MTF for ratios

    Returns:
        (float): strehl_ratio
        (float): MTF_ratio at freq_obs height
        (float): frequency at freq_obs of MTF
        (float): frequency at freq_obs of MTF_ideal
    """

    fx_real, mtf_real = MTF
    fx_ideal, mtf_ideal = MTF_ideal

    i_0_real, _, _ = nearest(fx_real, 0)
    i_0_ideal, _, _ = nearest(fx_ideal, 0)

    dx_real = fx_real[1] - fx_real[0]
    dx_ideal = fx_ideal[1] - fx_ideal[0]

    mtf_real = mtf_real[i_0_real::]
    mtf_ideal = mtf_ideal[i_0_ideal::]

    fx_real = fx_real[i_0_real::]
    fx_ideal = fx_ideal[i_0_ideal::]

    # STREHL RATIO
    strehl_ratio = (mtf_real.sum() * dx_real) / (mtf_ideal.sum() * dx_ideal)

    # MTF at 50 (u other) lines/mm
    imenor_ideal, _, _ = nearest(fx_ideal, lines_mm)
    imenor_real, _, _ = nearest(fx_real, lines_mm)

    freq_50_ideal = np.abs(mtf_ideal[imenor_ideal])
    freq_50_real = np.abs(mtf_real[imenor_real])

    mtf_50_ratio = freq_50_real / freq_50_ideal

    if verbose is True:
        print(" MTF Args:")
        print(f"- Strehl_ratio      = {strehl_ratio:2.2f}")
        print(f"- MTF_ratio @ {lines_mm:2.2f}  = {mtf_50_ratio:2.2f}")
        print(f"- freq @ {lines_mm:2.2f}  real (lines/mm) = {freq_50_real:2.2f}")
        print(f"- freq @ {lines_mm:2.2f}  ideal (lines/mm) = {freq_50_ideal:2.2f}")

    return strehl_ratio, mtf_50_ratio, freq_50_real, freq_50_ideal


def gauss_spectrum(wavelengths: NDArrayFloat, w_central: float, Dw: float, normalize: bool = True):
    """
    Returns weights for a gaussian spectrum

    Args:
        wavelengths (NDArrayFloat): array with wavelengths
        w_central (float): central wavelength
        Dw (float): width of the spectrum
        normalize (bool, optional): if True sum of weights is 1. Defaults to True.

    Returns:
        weights (float): gaussian spectrum
    """

    weights = np.exp(-((wavelengths - w_central) ** 2) / (2 * Dw**2))

    if normalize is True:
        weights = weights / weights.sum()

    return weights


def uniform_spectrum(wavelengths: NDArrayFloat, normalize: bool = True):
    """returns weights for a gaussian spectrum

    Args:
        wavelengths: array with wavelengths
        w_central: central wavelength
        Dw: width of the spectrum
        normalize: if True sum of weights is 1
    """

    weights = np.ones_like(wavelengths, dtype=float)

    if normalize is True:
        weights = weights / weights.sum()

    return weights


def normalize_field(self, kind="amplitude", new_field: bool = False):
    """Normalize the field: the maximum of the intensity, and of the amplitude, is 1.

    In vector fields E and H are divided by the same number, so the relation between them is kept.

    Args:
        kind (str): 'amplitude', or 'intensity': the result is the same.
        new_field (bool): If True returns a new field, else the field is changed

    Returns:
        normalized field, if new_field is True.
    """

    if kind not in ("amplitude", "intensity"):
        raise ValueError(f"normalize: kind must be 'amplitude' or 'intensity', not {kind!r}")

    names = ("u",) if self.type[0:6] == "Scalar" else ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    maximum = np.sqrt(sum(np.abs(getattr(self, name)) ** 2 for name in names[:3]).max())

    field = self.duplicate() if new_field else self
    for name in names:
        if getattr(field, name, None) is not None:
            setattr(field, name, getattr(field, name) / maximum)
    if new_field:
        return field


def field_parameters(u: NDArrayComplex, has_amplitude_sign: bool = False):
    """Determines main parameters of field: amplitude intensity phase. All this parameters have the same dimension as u.

    Args:
        u (numpy.array): optical field (comes usually form field.u)
        has_amplitude_sign (bool): If True - amplitude = np.sign(u) * np.abs(u), Else: amplitude =  np.abs(u)

    Returns:
        amplitude (numpy.array): np.abs(u)
        intensity (numpy.array): np.abs(u)**2
        phase (numpy.array): np.angle(u)

    """

    intensity = np.abs(u) ** 2
    phase = np.angle(u)

    if has_amplitude_sign is True:
        amplitude = np.sign(np.real(u)) * np.abs(u)
    else:
        amplitude = np.abs(u)

    # amplitude = np.abs(u)
    # amplitude = u * np.exp(-1j * phase)
    amplitude = np.real(amplitude)

    return amplitude, intensity, phase


def convert_phase2heigths(phase: NDArrayFloat, wavelength: float, n: float, n_background: float):
    """Phase is converted to a depth. It is useful to convert Scalar_mask_X to Scalar_mask_XZ

    phase(x,z)= k (n-n_0) h(x,z).

    Args:
        phase (np.array): Phases
        wavelength (float): wavelength
        n (float or complex): refractive index of material
        n_background (float): refractive index of background

    Returns:
        (np.array): depths related to phases
    """
    k = 2 * np.pi / wavelength
    n = np.real(n)

    return phase / (k * (n - n_background))


def fresnel_equations_kx(
    kx: NDArrayComplex,
    wavelength: float,
    n1: float,
    n2: float,
    outputs: tuple[bool, bool, bool, bool] = [True, True, True, True],
    has_draw: bool = True,
    kind: str = "amplitude_phase",
    xp=np,
):
    """Fresnel_equations where input are kx part of wavevector.

    Args:
        kx (np.array): kx
        wavelength (float): wavelength
        n1 (float): refractive index of first materia
        n2 (float): refractive index of second materia
        outputs (bool,bool,bool,bool): Selects the outputs to compute
        has_draw (bool, optional): if True, it draw. Defaults to False.
        kind (str): It draw 'amplitude_phase' or 'real_imag'
        xp (module): numpy or cupy, the module of kx.

    Returns:
        _type_: t_TM, t_TE, r_TM, r_TE  (TM is parallel and TE is perpendicular)
    """

    outputs = np.array(outputs)

    k0 = 2 * np.pi / wavelength

    kx = kx.astype(complex)

    kz_1 = xp.sqrt((n1 * k0) ** 2 - kx**2)

    alpha = (n2 * k0) ** 2 - kx**2
    alpha = alpha.astype(complex)
    # alpha >= 0 as NumPy compares complex numbers: first the real part, then the imaginary one
    normal = (alpha.real > 0) | ((alpha.real == 0) & (alpha.imag >= 0))
    kz_2 = xp.where(normal, xp.sqrt(alpha), 1.0j * xp.sqrt(-alpha))

    t_TM, t_TE, r_TM, r_TE = None, None, None, None

    if outputs[0]:
        t_TM = 2 * n1 * n2 * kz_1 / (n2**2 * kz_1 + n1**2 * kz_2)  # parallel
    if outputs[1]:
        t_TE = 2 * kz_1 / (kz_1 + kz_2)  # perpendicular
    if outputs[2]:
        r_TM = (n2**2 * kz_1 - n1**2 * kz_2) / (n2**2 * kz_1 + n1**2 * kz_2)  # parallel
    if outputs[3]:
        r_TE = (kz_1 - kz_2) / (kz_1 + kz_2)  # perpendicular

    if has_draw and outputs.sum() > 0:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))

        if kind == "amplitude_phase":
            if outputs[0]:
                axs[0].plot(kx, np.abs(t_TM), "r", label=r"$t_{\parallel, TM}$")
            if outputs[1]:
                axs[0].plot(kx, np.abs(t_TE), "b", label=r"$t_{\perp, TE}$")
            if outputs[2]:
                axs[0].plot(kx, np.abs(r_TM), "r-.", label=r"$r_{\parallel, TM}$")
            if outputs[3]:
                axs[0].plot(kx, np.abs(r_TE), "b-.", label=r"$r_{\perp, TE}$")

            axs[0].legend()
            axs[0].grid()

            axs[1].set_xlim(kx[0], kx[-1])
            axs[0].set_xlabel(r"$k_x$")
            axs[0].set_title("amplitude")

            if outputs[0]:
                axs[1].plot(kx, np.angle(t_TM) / degrees, "r", label=r"$t_{\parallel, TM}$")
            if outputs[1]:
                axs[1].plot(kx, np.angle(t_TE) / degrees, "b", label=r"$t_{\perp, TE}$")
            if outputs[2]:
                axs[1].plot(kx, np.angle(r_TM) / degrees, "r-.", label=r"$r_{\parallel, TM}$")
            if outputs[3]:
                axs[1].plot(kx, np.angle(r_TE) / degrees, "b-.", label=r"$r_{\perp, TE}$")

            axs[1].legend()
            axs[1].grid()
            axs[1].set_xlim(kx[0], kx[-1])
            axs[0].set_xlabel(r"$k_x$")
            axs[1].set_title(r"phase $\, (^{\circ})$")
            axs[1].set_ylim(-190, 190)
            axs[1].set_yticks([-180, -90, 0, 90, 180])

        elif kind == "real_imag":
            if outputs[0]:
                axs[0].plot(kx, np.real(t_TM), "r", label=r"$t_{\parallel, TM}$")
            if outputs[1]:
                axs[0].plot(kx, np.real(t_TE), "b", label=r"$t_{\perp, TE}$")
            if outputs[2]:
                axs[0].plot(kx, np.real(r_TM), "r-.", label=r"$r_{\parallel, TM}$")
            if outputs[3]:
                axs[0].plot(kx, np.real(r_TE), "b-.", label=r"$r_{\perp, TE}$")

            axs[0].legend()
            axs[0].grid()

            axs[0].set_xlim(kx[0], kx[-1])
            axs[0].set_xlabel(r"$k_x$")
            axs[0].set_title("real")

            if outputs[0]:
                axs[1].plot(kx, np.imag(t_TM), "r", label=r"$t_{\parallel, TM}$")
            if outputs[1]:
                axs[1].plot(kx, np.imag(t_TE), "b", label=r"$t_{\perp, TE}$")
            if outputs[2]:
                axs[1].plot(kx, np.imag(r_TM), "r-.", label=r"$r_{\parallel, TM}$")
            if outputs[3]:
                axs[1].plot(kx, np.imag(r_TE), "b-.", label=r"$r_{\perp, TE}$")

            axs[1].legend()
            axs[1].grid()
            axs[1].set_xlim(kx[0], kx[-1])
            axs[1].set_xlabel(r"$k_x$")
            axs[1].set_title(r"imag")

    if t_TM is not None:
        t_TM = t_TM.astype(np.complex128)
    if t_TE is not None:
        t_TE = t_TE.astype(np.complex128)
    if r_TE is not None:
        r_TE = r_TE.astype(np.complex128)
    if r_TM is not None:
        r_TM = r_TM.astype(np.complex128)

    return t_TM, t_TE, r_TM, r_TE  # parallel, perpendicular


def transmitances_reflectances_kx(
    kx: NDArrayComplex,
    wavelength: float,
    n1: float,
    n2: float,
    outputs: tuple[bool, bool, bool, bool] = [True, True, True, True],
    has_draw: bool = True,
):
    """Transmitances and reflectances, where input are kx part of wavevector.

    With absorbing n1, T + R is not 1 (the incident and reflected waves interfere) and T can be greater than 1.

    Args:
        kx (np.array): kx
        wavelength (float): wavelength
        n1 (float): refractive index of first materia
        n2 (float): refractive index of second materia
        outputs (bool,bool,bool,bool): Selects the outputs to compute
        has_draw (bool, optional): if True, it draw. Defaults to False.
        outputs (bool,bool,bool,bool): Selects the outputs to compute

    Returns:
        _type_: T_TM, T_TE, R_TM, R_TE  (TM is parallel and TE is perpendicular)
    """

    outputs = np.array(outputs)

    k0 = 2 * np.pi / wavelength

    kz_1 = np.sqrt((n1 * k0) ** 2 - kx**2)

    alpha = (n2 * k0) ** 2 - kx**2
    normal = alpha >= 0
    total_reflection = alpha < 0

    kz_2 = np.zeros_like(kx, dtype=complex)
    kz_2[normal] = np.sqrt(alpha[normal])
    kz_2[total_reflection] = 1.0j * np.sqrt(-alpha[total_reflection])

    t_TM, t_TE, r_TM, r_TE = fresnel_equations_kx(kx, wavelength, n1, n2, outputs, has_draw=False)

    T_TM, T_TE, R_TM, R_TE = None, None, None, None

    if outputs[0]:
        # flux of Hy = n E, with Re(kz / n^2): also valid when n2 is complex (metals)
        T_TM = np.real(kz_2 / n2**2) / np.real(kz_1 / n1**2) * np.abs(n2 / n1 * t_TM) ** 2
    if outputs[1]:
        # flux of E, with Re(kz): also valid when n1 is complex (B237)
        T_TE = np.real(kz_2) / np.real(kz_1) * np.abs(t_TE) ** 2
    if outputs[2]:
        R_TM = np.abs(r_TM) ** 2
    if outputs[3]:
        R_TE = np.abs(r_TE) ** 2

    if has_draw:
        plt.figure()
        if outputs[0]:
            plt.plot(kx, T_TM, "r", label=r"$T_{\parallel, TM}$")
        if outputs[1]:
            plt.plot(kx, T_TE, "b", label=r"$T_{\perp, TE}$")
        if outputs[2]:
            plt.plot(kx, R_TM, "r-.", label=r"$R_{\parallel, TM}$")
        if outputs[3]:
            plt.plot(kx, R_TE, "b-.", label=r"$R_{\perp, TE}$")

        plt.xlabel(r"$k_x$")
        plt.legend()
        plt.grid()

        # plt.xlim(theta[0]/degrees, theta[-1]/degrees)

    return T_TM, T_TE, R_TM, R_TE  # parallel, perpendicular


def fresnel_equations(
    theta: NDArrayFloat,
    wavelength: float,
    n1: float,
    n2: float,
    outputs: tuple[bool, bool, bool, bool] = [True, True, True, True],
    has_draw: bool = True,
    kind="amplitude_phase",
):
    """Fresnel equations and reflectances, where input are angles of incidence.

    Args:
        theta (np.array): kx
        wavelength (float): wavelength
        n1 (float): refractive index of first material
        n2 (float): refractive index of second material
        outputs (bool,bool,bool,bool): Selects the outputs to compute
        kind (str): It draw 'amplitude_phase' or 'real_imag'
        has_draw (bool, optional): if True, it draw. Defaults to False.
        kind (str): It draw 'amplitude_phase' or 'real_imag'

    Returns:
        _type_: T_TM, T_TE, R_TM, R_TE  (TM is parallel and TE is perpendicular)
    """

    outputs = np.array(outputs)

    k0 = 2 * np.pi / wavelength
    kx = n1 * k0 * np.sin(theta)

    t_TM, t_TE, r_TM, r_TE = fresnel_equations_kx(kx, wavelength, n1, n2, outputs, has_draw=False)

    if has_draw and outputs.sum() > 0:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        if kind == "amplitude_phase":
            if outputs[0]:
                axs[0].plot(theta / degrees, np.abs(t_TM), "r", label=r"$t_{\parallel, TM}$")
            if outputs[1]:
                axs[0].plot(theta / degrees, np.abs(t_TE), "b", label=r"$t_{\perp, TE}$")
            if outputs[2]:
                axs[0].plot(theta / degrees, np.abs(r_TM), "r-.", label=r"$r_{\parallel, TM}$")
            if outputs[3]:
                axs[0].plot(theta / degrees, np.abs(r_TE), "b-.", label=r"$r_{\perp, TE}$")

            axs[0].legend()
            axs[0].grid()

            axs[0].set_xlim(theta[0] / degrees, theta[-1] / degrees)
            axs[0].set_xlabel(r"$\theta \, (^{\circ})$")
            axs[0].set_title("amplitude")

            if outputs[0]:
                axs[1].plot(theta / degrees, np.angle(t_TM) / degrees, "r", label=r"$t_{\parallel, TM}$")
            if outputs[1]:
                axs[1].plot(theta / degrees, np.angle(t_TE) / degrees, "b", label=r"$t_{\perp, TE}$")
            if outputs[2]:
                axs[1].plot(theta / degrees, np.angle(r_TM) / degrees, "r-.", label=r"$r_{\parallel, TM}$")
            if outputs[3]:
                axs[1].plot(theta / degrees, np.angle(r_TE) / degrees, "b-.", label=r"$r_{\perp, TE}$")

            axs[1].legend()
            axs[1].grid()
            axs[1].set_xlim(theta[0] / degrees, theta[-1] / degrees)
            axs[1].set_xlabel(r"$\theta \, (^{\circ})$")
            axs[1].set_title(r"phase $\, (^{\circ})$")
            axs[1].set_ylim(-190, 190)
            axs[1].set_yticks([-180, -90, 0, 90, 180])

        elif kind == "real_imag":
            if outputs[0]:
                axs[0].plot(theta / degrees, np.real(t_TM), "r", label=r"$t_{\parallel, TM}$")
            if outputs[1]:
                axs[0].plot(theta / degrees, np.real(t_TE), "b", label=r"$t_{\perp, TE}$")
            if outputs[2]:
                axs[0].plot(theta / degrees, np.real(r_TM), "r-.", label=r"$r_{\parallel, TM}$")
            if outputs[3]:
                axs[0].plot(theta / degrees, np.real(r_TE), "b-.", label=r"$r_{\perp, TE}$")

            axs[0].legend()
            axs[0].grid()
            axs[0].set_xlabel(r"$\theta \, (^{\circ})$")
            axs[0].set_xlim(theta[0] / degrees, theta[-1] / degrees)
            axs[0].set_title("real")

            if outputs[0]:
                axs[1].plot(theta / degrees, np.imag(t_TM), "r", label=r"$t_{\parallel, TM}$")
            if outputs[1]:
                axs[1].plot(theta / degrees, np.imag(t_TE), "b", label=r"$t_{\perp, TE}$")
            if outputs[2]:
                axs[1].plot(theta / degrees, np.imag(r_TM), "r-.", label=r"$r_{\parallel, TM}$")
            if outputs[3]:
                axs[1].plot(theta / degrees, np.imag(r_TE), "b-.", label=r"$r_{\perp, TE}$")

            axs[1].legend()
            axs[1].grid()
            axs[1].set_xlim(theta[0] / degrees, theta[-1] / degrees)
            axs[1].set_xlabel(r"$\theta \, (^{\circ})$")
            axs[1].set_title(r"imag")

    return t_TM, t_TE, r_TM, r_TE  # parallel, perpendicular


def transmitances_reflectances(
    theta: NDArrayFloat,
    wavelength: float,
    n1: float,
    n2: float,
    outputs: tuple[bool] = [True, True, True, True],
    has_draw: bool = False,
):
    """Transmitances and reflectances, where input are angles of incidence.

    With absorbing n1, T + R is not 1 (the incident and reflected waves interfere) and T can be greater than 1.

    Args:
        theta (np.array): angles
        wavelength (float): wavelength
        n1 (float): refractive index of first materia
        n2 (float): refractive index of second materia
        outputs(bool,bool,bool,bool): Selects the outputs to compute
        has_draw (bool, optional): if True, it draw. Defaults to False.

    Returns:
        _type_: T_TM, T_TE, R_TM, R_TE  (TM is parallel and TE is perpendicular)
    """
    outputs = np.array(outputs)

    k0 = 2 * np.pi / wavelength
    kx = k0 * n1 * np.sin(theta)

    T_TM, T_TE, R_TM, R_TE = transmitances_reflectances_kx(kx, wavelength, n1, n2, outputs, has_draw=False)

    if has_draw:
        plt.figure()
        if outputs[0]:
            plt.plot(theta / degrees, T_TM, "r", label=r"$T_{\parallel, TM}$")
        if outputs[1]:
            plt.plot(theta / degrees, T_TE, "b", label=r"$T_{\perp, TE}$")
        if outputs[2]:
            plt.plot(theta / degrees, R_TM, "r-.", label=r"$R_{\parallel, TM}$")
        if outputs[3]:
            plt.plot(theta / degrees, R_TE, "b-.", label=r"$R_{\perp, TE}$")

        plt.xlim(theta[0] / degrees, theta[-1] / degrees)
        plt.xlabel(r"$\theta \, (^{\circ})$")
        plt.legend()
        plt.grid()

    return T_TM, T_TE, R_TM, R_TE  # parallel, perpendicular


def determine_extrema(
    I_far: np.array,
    angles_x: np.array,
    is_angles: bool = False,
    change_order_0: bool = True,
    has_draw: bool = True,
    has_logarithm: bool = True,
    verbose: bool = True,
    **kwargs,
):
    """
     Determine the extrema of a 1D far field diffraction pattern.

     It can be in positions x or angles.

    Args:
        I_far (np.array): Intensity distribution of the far field
        angles_x (np.array): angles of the far field.
        is_angles (bool): if True, the far field is in angles, if False, the far field is in x.
        change_order_0 (bool): if True, the central maxima is included in the minima
        has_draw (bool): It draws the far field with the maxima and minima.
        has_logarithm (bool): It draws the far field with logarithm or not.
        verbose (bool): if True, it prints the maxima and minima.


    Returns:
        (i_minima, i_maxima): List with indexes of minima and maxima
        (angles[i_minima], angles[i_maxima]): List with angles of minima and maxima
        (I_far[i_minima], I_far[i_maxima]): List with intensities of minima and maxima
    """

    i_minima = argrelextrema(I_far, np.less)
    i_minima = np.array(i_minima).flatten()

    i_maxima = argrelextrema(I_far, np.greater)
    i_maxima = np.array(i_maxima).flatten()
    i_central_max = np.argmax(I_far)

    if change_order_0:
        i_minima = np.append(i_minima, i_central_max)
        i_minima = np.sort(i_minima)

    if verbose:
        if is_angles:
            print(f"Central maxima: {I_far[i_central_max]:2.2f}, angle: {angles_x[i_central_max] / degrees} degrees")
            print("Angles minima:")
            print(angles_x[i_minima] / degrees)
            print("Angles maxima:")
            print(angles_x[i_maxima] / degrees)
        else:
            print(f"Central maxima: {I_far[i_central_max]:2.2f}, position: {angles_x[i_central_max]} ")
            print("Positions minima:")
            print(angles_x[i_minima] / um)
            print("Positions maxima:")
            print(angles_x[i_maxima] / um)

    if has_draw:
        if has_logarithm:
            function = plt.semilogy
        else:
            function = plt.plot

        plt.figure(**kwargs)

        if is_angles:
            function(angles_x / degrees, I_far, "k")
            function(angles_x[i_maxima] / degrees, I_far[i_maxima], "ro")
            function(angles_x[i_minima] / degrees, I_far[i_minima], "bo")

            plt.ylim(I_far.min(), I_far.max())
            plt.xlim(angles_x[0] / degrees, angles_x[-1] / degrees)
            plt.xlabel(r"angles $\,(^{\circ})$")
            plt.grid("on")
        else:
            function(angles_x, I_far, "k")
            function(angles_x[i_maxima], I_far[i_maxima], "ro")
            function(angles_x[i_minima], I_far[i_minima], "bo")

            plt.ylim(I_far.min(), I_far.max())
            plt.xlim(angles_x[0] / um, angles_x[-1] / um)
            plt.xlabel(r"x($\mu$m)")
            plt.grid("on")

    return (i_minima, i_maxima), (angles_x[i_minima], angles_x[i_maxima]), (I_far[i_minima], I_far[i_maxima])


def _upper_envelope(x: NDArrayFloat, y: NDArrayFloat, nodes: NDArray, num_iterations: int = 30):
    """Smooth curve that touches y near the nodes (indexes of its maxima) and is never below y.

    The curve through the maxima cuts y at the side of each of them. The nodes are moved to the points where y is
    furthest above the curve, until it is tangent to y. It is nan outside the first and the last nodes.
    """
    nodes = np.unique(nodes)
    tolerance = 1e-6 * np.ptp(y)
    for _ in range(num_iterations):
        envelope = Akima1DInterpolator(x[nodes], y[nodes])(x)
        above = np.nan_to_num(y - envelope, nan=0.0)
        borders = np.flatnonzero(np.diff(np.concatenate(([0], above > tolerance, [0]))))
        if len(borders) == 0:
            break
        moved = nodes.copy()
        for start, end in zip(borders[::2], borders[1::2]):  # each region where y is above
            i_far = start + int(np.argmax(above[start:end]))
            nearest_node = int(np.argmin(np.abs(nodes - i_far)))
            if 0 < nearest_node < len(nodes) - 1:  # the first and the last ones are the limits of the envelope
                moved[nearest_node] = i_far
        moved = np.unique(moved)
        if np.array_equal(moved, nodes):
            break
        nodes = moved
    return np.maximum(envelope, y)  # rest of the difference, between two points. nan is kept


def envelopes(angles: np.array, I_far: np.array, has_draw: bool = True, has_logarithm: bool = True):
    """Generates envelopes, and also contrast from these envelopes.

    The upper envelope is never below the intensity, and the lower one is never above it. They are nan outside the
    first and the last maxima (or minima).

    Args:
        angles (np.array): angles for the observaton
        I_far (np.array): Intensity at far field
        has_draw (bool, optional): If True, makes some drawingT. Defaults to True.
        has_logarithm (bool, optional): If True, drawings are in logarithm scale. Defaults to True.

    Returns:
        I_max_interpolated (np.array)
        I_min_interpolated (np.array))
        Contrast (np.array)
    """

    i_extrema, angles_extrema, I_extrema = determine_extrema(
        I_far=I_far, angles_x=angles, change_order_0=False, has_draw=False, has_logarithm=has_logarithm, verbose=False
    )

    angles_minima = angles_extrema[0]
    angles_maxima = angles_extrema[1]

    I_minima = I_extrema[0]
    I_maxima = I_extrema[1]

    I_max_interpolated = _upper_envelope(angles, I_far, i_extrema[1])
    I_min_interpolated = -_upper_envelope(angles, -I_far, i_extrema[0])
    if I_far.min() >= 0:
        I_min_interpolated = np.maximum(I_min_interpolated, 0)  # an intensity is not negative

    if has_logarithm:
        function = plt.semilogy
    else:
        function = plt.plot

    Contrast = (I_max_interpolated - I_min_interpolated) / (I_max_interpolated + I_min_interpolated)

    if has_draw:
        plt.figure(figsize=(20, 5))
        plt.plot(angles / degrees, Contrast, "k")
        plt.ylim(0, 1.05)
        plt.xlim(angles[0] / degrees, angles[-1] / degrees)
        plt.xlabel(r"$\theta$ (degrees)")
        plt.ylabel("contrast")

        plt.figure(figsize=(20, 5))
        function(angles / degrees, I_far, "k")
        function(angles_maxima / degrees, I_maxima, "ro")
        function(angles / degrees, I_max_interpolated, "r")

        function(angles_minima / degrees, I_minima, "bo")
        function(angles / degrees, I_min_interpolated, "b")

        plt.xlim(angles[0] / degrees, angles[-1] / degrees)
        plt.xlabel(r"$\theta$ (degrees)")
        plt.ylabel("envelopes")

    return I_max_interpolated, I_min_interpolated, Contrast


def degree_of_paraxiality(
    fields: list[NDArrayComplex],
    x: NDArrayFloat,
    y: NDArrayFloat | None,
    wavelength: float,
    n: complex = 1.0,
    kind: str = "flux",
    vector: bool = False,
    evanescent: bool = True,
) -> float:
    """Degree of paraxiality of a field from its plane wave spectrum in a homogeneous medium.

    - kind='flux' (El Gawhary and Severini 2008, eq. 5): P = sum ``|A|^2`` cos(theta) / sum ``|A|^2``, the axial
      energy flow relative to that of the same waves along z. The evanescent waves add to the denominator.
    - kind='energy' (Wang and Li 2012): P = (W_t - W_z) / W_t = 2 <cos^2> / (1 + <cos^2>), with the energies of
      the transverse and longitudinal components of E and H, over the propagating waves.

    Both are 1 for a plane wave along z and decrease when the spectrum widens.

    Args:
        fields (list): [u] for a scalar field or [Ex, Ey] for a vector field (1D or 2D arrays).
        x (np.array): x coordinates (uniform).
        y (np.array or None): y coordinates, None for 1D fields.
        wavelength (float): wavelength in vacuum.
        n (complex): refractive index of the medium (its real part is used).
        kind (str): 'flux' or 'energy'.
        vector (bool): if True, Ez = -(kx Ex + ky Ey) / kz is added to the weights (``|A_E|^2``).
        evanescent (bool): for kind='flux', if False the evanescent waves are left out (as in a plane far
            enough from the source).

    Returns:
        float: degree of paraxiality, between 0 and 1.

    References:
        O. El Gawhary and S. Severini, "Degree of paraxiality for monochromatic light beams," Opt. Lett. 33,
        1360 (2008).

        T.-T. Wang and C.-F. Li, "A new definition of the degree of paraxiality for vector light beams,"
        Phys. Lett. A 376, 1714 (2012).
    """
    if kind not in ("flux", "energy"):
        raise ValueError(f"kind must be 'flux' or 'energy', not {kind!r}")

    k = 2 * np.pi * np.real(n) / wavelength
    kx = 2 * np.pi * np.fft.fftfreq(len(x), x[1] - x[0])
    if y is None:
        spectra = [np.fft.fft(f) for f in fields]
        KX, KY = kx, np.zeros_like(kx)
    else:
        ky = 2 * np.pi * np.fft.fftfreq(len(y), y[1] - y[0])
        spectra = [np.fft.fft2(f) for f in fields]
        KX, KY = np.meshgrid(kx, ky)

    kz = np.sqrt((k**2 - KX**2 - KY**2).astype(complex))
    propagating = (np.real(kz) > 0) & (np.imag(kz) == 0)
    grazing = is_grazing(kz, k)  # no flux along z and an infinite Ez for a given transverse field (B91)
    weights = sum(np.abs(A) ** 2 for A in spectra)
    if vector:
        Az = -(KX * spectra[0] + KY * spectra[1]) / np.where(grazing, 1, kz)
        weights = weights + np.abs(Az) ** 2
    weights = np.where(grazing, 0, weights)

    cos = np.where(propagating, np.real(kz) / k, 0)
    if kind == "flux":
        total = weights.sum() if evanescent else weights[propagating].sum()
        return float((weights * cos).sum() / total)

    cos2 = (weights * cos**2)[propagating].sum() / weights[propagating].sum()
    return float(2 * cos2 / (1 + cos2))


def _total_power(field) -> float:
    """Total power (integral of the intensity) of a field with x (and y) coordinates."""
    intensity = field.intensity()
    area = field.x[1] - field.x[0]
    if intensity.ndim == 2:
        area = area * (field.y[1] - field.y[0])
    return float(intensity.sum() * area)


def _cumulative_energy(
    intensity: NDArrayFloat,
    x: NDArrayFloat,
    y: NDArrayFloat | None = None,
    r0: float | tuple[float, float] | str | None = None,
    power: float | Any | None = None,
    shape: str = "circle",
):
    """Fraction of the power inside each distance to the center (trapezoidal rule).

    The points at the same distance count half before and half after it, and the curve is linear between
    distances: the error is of second order in the size of the pixel, not of first.
    """
    if shape not in ("circle", "square"):
        raise ValueError(f"shape must be 'circle' or 'square', not {shape!r}")

    intensity = np.asarray(intensity, dtype=float)
    area = x[1] - x[0]
    if y is None:
        X = x
        if r0 is None:
            r0 = (x * intensity).sum() / intensity.sum()
        elif isinstance(r0, str) and r0 == "max":
            r0 = x[np.argmax(intensity)]
        distances = np.abs(X - r0)
    else:
        area = area * (y[1] - y[0])
        X, Y = np.meshgrid(x, y)
        if r0 is None:
            r0 = ((X * intensity).sum() / intensity.sum(), (Y * intensity).sum() / intensity.sum())
        elif isinstance(r0, str) and r0 == "max":
            i_max = np.unravel_index(np.argmax(intensity), intensity.shape)
            r0 = (X[i_max], Y[i_max])
        if shape == "circle":
            distances = np.sqrt((X - r0[0]) ** 2 + (Y - r0[1]) ** 2)
        else:
            distances = np.maximum(np.abs(X - r0[0]), np.abs(Y - r0[1]))

    order = np.argsort(distances, axis=None)
    sorted_distances = distances.ravel()[order]
    cumulative = np.cumsum(intensity.ravel()[order]) * area

    unique_distances, first = np.unique(sorted_distances, return_index=True)
    last = np.r_[first[1:], len(sorted_distances)] - 1
    before = np.r_[0.0, cumulative][first]
    middle = (before + cumulative[last]) / 2

    if power is None:
        power = cumulative[-1]
    elif hasattr(power, "intensity"):
        power = _total_power(power)
    if unique_distances[0] > 0:
        unique_distances, middle = np.r_[0.0, unique_distances], np.r_[0.0, middle]
    else:
        middle[0] = 0.0  # nothing inside a circle of radius 0
    return unique_distances, middle / power, cumulative[-1] / power


def encircled_energy(
    intensity: NDArrayFloat,
    x: NDArrayFloat,
    y: NDArrayFloat | None = None,
    radii: NDArrayFloat | None = None,
    r0: float | tuple[float, float] | str | None = None,
    power: float | Any | None = None,
    shape: str = "circle",
):
    """Fraction of the power of a beam inside a circle (2D), a square (2D) or a slit (1D) of each radius.

    Args:
        intensity (np.array): intensity, 1D (x) or 2D (y, x).
        x (np.array): x coordinates (uniform).
        y (np.array or None): y coordinates, None for 1D.
        radii (np.array or None): radii (half widths for the slit and the square). None: 256 radii up to the
            size of the window.
        r0 (float, (float, float), 'max' or None): center. None: centroid of the intensity; 'max': maximum.
        power (float, field or None): power of the whole beam, for instance a field before focusing (its total
            power is used). None: the power inside the window, which overestimates the encircled energy when
            part of the light is outside the window.
        shape (str): 'circle' or 'square' (ensquared energy), for 2D.

    Returns:
        radii (np.array), encircled energy (np.array): fraction of the power in [0, 1].

    The circle is made of pixels: radii of a few pixels have errors of some %, so the beam should be sampled
    with ten pixels or more in the radii of interest.
    """
    distances, fraction, _ = _cumulative_energy(intensity, x, y, r0, power, shape)
    if radii is None:
        size = x[-1] - x[0] if y is None else max(x[-1] - x[0], y[-1] - y[0])
        radii = np.linspace(0, size, 256)
    radii = np.atleast_1d(np.asarray(radii, dtype=float))
    return radii, np.interp(radii, distances, fraction)


def radius_encircled_energy(
    intensity: NDArrayFloat,
    x: NDArrayFloat,
    y: NDArrayFloat | None = None,
    fractions: float | NDArrayFloat = 0.5,
    r0: float | tuple[float, float] | str | None = None,
    power: float | Any | None = None,
    shape: str = "circle",
):
    """Radius (half width for the slit and the square) that encloses a fraction of the power of the beam.

    For a Gaussian beam the radius of 86.5 % (1 - exp(-2)) is the 1/e^2 radius w (D86 width of ISO 11146).
    For the Airy pattern the first dark ring encloses 83.8 %.

    Args:
        intensity, x, y, r0, power, shape: as in encircled_energy.
        fractions (float or np.array): fractions of the power, in [0, 1].

    Returns:
        float or np.array: radii, interpolated between the points of the grid. nan for fractions that are not
            reached inside the window.
    """
    distances, fraction, reached = _cumulative_energy(intensity, x, y, r0, power, shape)
    increasing = np.diff(fraction, prepend=-np.inf) > 0
    radii = np.interp(fractions, fraction[increasing], distances[increasing])
    radii = np.where(np.asarray(fractions) > min(fraction[-1], reached), np.nan, radii)
    return float(radii) if np.ndim(radii) == 0 else radii


def thin_mask_index(
    t: NDArrayComplex, wavelength: float, n_background: float, thickness: float, kappa_opaque: float = 1e4
) -> tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat]:
    """Refractive index of a layer of given thickness whose transmittance is that of a thin mask t.

    exp(i 2 pi (n - n_background) thickness / wavelength) = t, but for a constant phase:
    Re(n) = n_background + wavelength phase / (2 pi thickness), with phase = angle(t) - min(angle(t)) in
    [0, 2 pi], so that Re(n) >= n_background (B156), and exp(-2 pi kappa thickness / wavelength) = ``|t|``,
    with kappa >= 0 (a passive mask).

    Args:
        t (numpy.array): transmittance of the mask (X or XY).
        wavelength (float): wavelength.
        n_background (float): refractive index of the background.
        thickness (float): thickness of the layer.
        kappa_opaque (float): kappa where ``|t|`` = 0.

    Returns:
        n_real (numpy.array): real part of the refractive index.
        kappa (numpy.array): imaginary part of the refractive index.
        phase (numpy.array): phase of the layer, in [0, 2 pi].
    """
    # a passive mask: |t| > 1 (e.g. 1 + 2e-16 by rounding in a lens) would be a gain, kappa < 0, and the
    # waves evanescent in the layer would grow in WPM (B137)
    amplitude = np.minimum(np.abs(t), 1.0)
    # amplitude 1 with rounding errors (1 - 1e-16 in a lens) is 1: kappa = 0, not a tiny absorption (B184)
    amplitude[amplitude > 1 - 1e-12] = 1.0
    transparent = amplitude > 0

    # the phase starts at 0 where the light passes: with np.angle, in (-pi, pi], n < n_background (B156)
    phase = np.zeros(amplitude.shape)
    if transparent.any():
        phase[transparent] = np.angle(t[transparent])
        phase[transparent] -= phase[transparent].min()

    n_real = n_background + wavelength * phase / (2 * np.pi * thickness)

    # exp(-2 pi kappa thickness / wavelength) = amplitude; large kappa (opaque) where the amplitude is 0
    kappa = np.full(amplitude.shape, float(kappa_opaque))
    kappa[transparent] = -wavelength * np.log(amplitude[transparent]) / (2 * np.pi * thickness)

    delta_n = n_real.max() - n_background
    if delta_n > 1:
        warn_user(
            f"thin mask: a layer of thickness {thickness:.4g} needs Re(n) - n_background up to {delta_n:.3g} for "
            f"the phase of the mask, which no material has (in WPM it works as an ideal thin mask). For a "
            f"physical layer use h >= {wavelength * phase.max() / (2 * np.pi):.3g} (the wavelength for 2 pi)."
        )

    return n_real, kappa, phase


def detect_surfaces(n: NDArray, axes: tuple, mode: int = 1, min_incr: float = 0.01):
    """Points where the refractive index changes: surfaces of the optical elements (2D or 3D).

    The methods surface_detection of Scalar_field_XZ, Scalar_field_XY, Scalar_field_XYZ,
    Vector_field_XZ and Vector_field_XY use this function.

    Args:
        n (np.array): refractive index, 2D or 3D.
        axes (tuple of np.array): coordinates of each axis of n, in the order of the array:
            (z, x) in XZ, (y, x) in XY, (y, x, z) in XYZ.
        mode (int): 1 - numpy.diff: along each axis, a point at each step of ``|n|`` larger than
                min_incr, placed at the midpoint between the two pixels (one point per step, in
                any direction, without a shift of half a pixel).
            0 - numpy.gradient: the pixels where the sum of ``|gradient of |n||`` along the axes is larger
                than min_incr (central differences: two pixels at each step, with half the step).
        min_incr (float): minimum change of ``|n|`` between neighbour pixels.

    Returns:
        (tuple of np.array): coordinates of the points, one array for each axis, in the order of axes.
    """
    n_abs = np.abs(n)
    num_axes = n_abs.ndim

    if mode == 0:
        change = sum(np.abs(np.gradient(n_abs, axis=axis)) for axis in range(num_axes))
        indexes = (change > min_incr).nonzero()
        return tuple(axes[axis][indexes[axis]] for axis in range(num_axes))

    if mode != 1:
        raise ValueError(f"mode must be 0 or 1, not {mode}")

    points = [[] for _ in range(num_axes)]
    for axis in range(num_axes):
        # step between pixel i and pixel i + 1 along this axis
        step = np.abs(np.diff(n_abs, axis=axis))
        indexes = (step > min_incr).nonzero()
        for other in range(num_axes):
            coordinates = axes[other]
            if other == axis:
                # midpoint between the two pixels, where the surface is
                position = (coordinates[indexes[other]] + coordinates[indexes[other] + 1]) / 2
            else:
                position = coordinates[indexes[other]]
            points[other].append(position)

    return tuple(np.concatenate(p) for p in points)
