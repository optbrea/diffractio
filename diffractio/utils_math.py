#!/usr/bin/env python3
# ----------------------------------------------------------------------
# Name:        utils_math.py
# Purpose:     Utility functions for mathematical operations
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""Common functions to classes"""

# flake8: noqa

import os
import sys
import warnings
from copy import deepcopy
from math import factorial

import numpy as np
from scipy import ndimage
from scipy.ndimage import rank_filter
from scipy.signal import fftconvolve

from .__init__ import mm
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt


def nextpow2(x: float):
    """Exponent of next higher power of 2. It returns the exponents for the smallest powers of two that satisfy $2^p≥A$ for each element in A.
    By convention, nextpow2(0) returns zero.

    Args:
        x (float): value

    Returns:
        integer: Exponent of next higher power of 2
    """
    y = np.ceil(np.log2(x))
    if type(x) is np.ndarray:
        y[y == -np.inf] = 0
        return y
    else:
        if y == -np.inf:
            y = 0
        return int(y)


def grid_XYZ(x: NDArrayFloat, y: NDArrayFloat, z: NDArrayFloat) -> tuple[NDArray, NDArray, NDArray]:
    """Coordinates X, Y, Z of each point of a XYZ frame.

    The arrays of the XYZ frames (u, n, Ex...) have the axes (z, y, x): u[i] is the plane z[i], as a XY field, and
    u[:, j, :] is a XZ field (z, x). X, Y and Z are read-only views of x, y and z with that shape
    (np.broadcast_to), so they take no memory. A new array with that shape must be made with np.zeros(X.shape),
    not np.zeros_like(X), which would copy the strides of the view.

    Args:
        x, y, z (np.array): positions along each axis.

    Returns:
        X, Y, Z (np.array): views with shape (len(z), len(y), len(x)).
    """
    x, y, z = (np.asarray(v) for v in (x, y, z))
    shape = (z.size, y.size, x.size)
    X = np.broadcast_to(x.reshape(1, 1, -1), shape)
    Y = np.broadcast_to(y.reshape(1, -1, 1), shape)
    Z = np.broadcast_to(z.reshape(-1, 1, 1), shape)
    return X, Y, Z


def chirp_z_sum(v, x_in: NDArrayFloat, x_out: NDArrayFloat, alpha, bk, axis: int = -1):
    r"""Sum along `axis`, for every output position X_l:

        S_l = sum_n v_n exp(-i alpha x_n X_l)

    computed with the chirp z-transform (Bluestein 1968): with n l = (n^2 + l^2 - (l - n)^2) / 2 the sum is a
    convolution, computed with 3 FFTs of a fast size >= len(x_in) + len(x_out) - 1, instead of
    len(x_in) * len(x_out) products. Used by the CZT propagation (alpha = k / z).

    Args:
        v (array): values in the device (numpy or cupy array).
        x_in (np.array): positions of v along axis, equispaced.
        x_out (np.array): output positions, equispaced (only the first, the last and the number are used).
            It may have only one position.
        alpha (float or array): a number, or an array in the device with the same number of dimensions as v
            and size 1 along axis (for example one value k / z for each plane z).
        bk (Backend): device of the computation (diffractio.backend.get_backend).
        axis (int): axis of the sum.

    Returns:
        array in the device, as v but with len(x_out) values along axis.

    Reference:
        - Hu, Y., Wang, Z., Wang, X., Ji, S., Zhang, C., Li, J., Zhu, W., Wu, D.,  Chu, J. (2020). "Efficient full-path optical calculation of scalar and vector diffraction using the Bluestein method". Light: Science and Applications, 9(1). https://doi.org/10.1038/s41377-020-00362-z
    """
    from .backend import fast_len

    xp = bk.xp
    v = xp.moveaxis(v, axis, -1)
    if getattr(alpha, "ndim", 0) == v.ndim:
        alpha = xp.moveaxis(alpha, axis, -1)

    num_in, num_out = v.shape[-1], len(x_out)
    x0, dx = x_in[0], x_in[1] - x_in[0]
    X0 = x_out[0]
    n = bk.asarray(np.arange(num_in, dtype=float))

    if num_out == 1:  # one output position: the sum itself
        S = (v * xp.exp(-1j * alpha * (x0 + n * dx) * X0)).sum(axis=-1, keepdims=True)
        return xp.moveaxis(S, -1, axis)

    DX = (x_out[-1] - x_out[0]) / (num_out - 1)
    l = bk.asarray(np.arange(num_out, dtype=float))
    w = alpha * dx * DX

    # exp(-i alpha x_n X_l) = exp(-i alpha x0 X_l) exp(-i alpha dx X0 n) exp(-i w n l),
    # and exp(-i w n l) = exp(-i w n^2 / 2) exp(-i w l^2 / 2) exp(i w (l - n)^2 / 2)
    size = fast_len(num_in + num_out - 1)
    y = xp.zeros(v.shape[:-1] + (size,), dtype=complex)
    y[..., :num_in] = v * xp.exp(-1j * alpha * dx * X0 * n - 0.5j * w * n**2)

    # chirp exp(i w j^2 / 2) for j = l - n, from -(num_in - 1) to num_out - 1 (negative j at the end: circular)
    j = np.arange(size, dtype=float)
    j[num_out:] -= size
    chirp = xp.exp(0.5j * w * bk.asarray(j) ** 2)

    y = bk.fft(y, overwrite_x=True)
    y *= bk.fft(chirp, overwrite_x=True)
    y = bk.ifft(y, overwrite_x=True)

    S = y[..., :num_out] * xp.exp(-1j * alpha * x0 * (X0 + l * DX) - 0.5j * w * l**2)
    return xp.moveaxis(S, -1, axis)


def czt_phase_error(k: float, z, x_in, x_out, y_in=0.0, y_out=0.0) -> float:
    """Largest error, in radians, of the phase k R of the CZT propagation, whose distance is approximately

        R ~ R(x, y) + R(x', y') - ``|z|`` - (x x' + y y') / R(x, y)

    at 9 positions of each axis of the input window (x', y') and of the output window (x, y).

    Args:
        k (float): wavenumber in the medium.
        z (float): distance.
        x_in, y_in (float or np.array): input positions (only the first and the last are used).
        x_out, y_out (float or np.array): output positions (only the first and the last are used).
    """
    ends = lambda a: np.unique(np.linspace(np.ravel(a)[0], np.ravel(a)[-1], 9))
    X1, Y1, X, Y = np.meshgrid(ends(x_in), ends(y_in), ends(x_out), ends(y_out), sparse=True)
    R_out, R_in = np.sqrt(X**2 + Y**2 + z**2), np.sqrt(X1**2 + Y1**2 + z**2)
    R = np.sqrt((X - X1) ** 2 + (Y - Y1) ** 2 + z**2)
    return k * np.abs(R - (R_out + R_in - np.abs(z) - (X * X1 + Y * Y1) / R_out)).max()


class ExactAxis:
    """One axis of a convolution sum_n u(x_n) g(X - x_n), without approximations, at any equispaced positions X.

    g is sampled at `lags`, with the step of the input or a fraction of it (``factor``) if g needs more points. It is
    computed in the Fourier space: ``spectrum(u) * fft(g(lags) * taper)`` is the spectrum of the result, and
    ``positions`` evaluates it at the output positions with the chirp z-transform. Used by CZT near the mask.

    Args:
        x_in (np.array): input positions, equispaced.
        x_out (np.array): output positions, equispaced.
        z (float): distance.
        wavelength (float): wavelength in the medium.
    """

    def __init__(self, x_in: NDArrayFloat, x_out: NDArrayFloat, z: float, wavelength: float):
        from .backend import fast_len

        num_taper = 48  # points added at each side, where g goes smoothly to 0
        x_min, x_max = min(x_out[0], x_out[-1]), max(x_out[0], x_out[-1])
        dx = x_in[1] - x_in[0]
        lag_max = max(abs(x_min - x_in[-1]), abs(x_max - x_in[0]))
        sine = lag_max / np.hypot(lag_max, z)  # of the largest angle: the largest frequency of g is sine / wavelength
        self.factor = int(np.ceil(2.5 * sine * dx / wavelength))  # 2 is the Nyquist limit
        self.step = dx / self.factor
        num_lags = int(np.ceil((x_max - x_min + x_in[-1] - x_in[0]) / self.step)) + 1
        self.size = fast_len(num_lags + 2 * num_taper)
        self.lags = x_min - x_in[-1] + self.step * (np.arange(self.size) - num_taper)
        distance = np.maximum(num_taper - np.arange(self.size), np.arange(self.size) - (num_taper + num_lags - 1))
        self.taper = np.cos(np.pi / 2 * np.clip(distance / num_taper, 0, 1)) ** 2
        self.x_out = x_out - x_in[0] - self.lags[0]

    def positions(self, spectrum, bk, axis: int):
        """Values at the output positions from the spectrum (as given by the FFT) along axis."""
        frequencies = np.arange(self.size) - self.size // 2
        alpha = -2 * np.pi / (self.size * self.step)
        return chirp_z_sum(bk.fftshift(spectrum, axes=axis), frequencies, self.x_out, alpha, bk, axis=axis) / self.size


def find_local_extrema(kind: str, y: NDArrayFloat, x: NDArrayFloat, pixels_interpolation: float = 0.0):
    """Determine the local minima or maxima of y inside the interval: the first and the last points, which have only
    one neighbour, are not taken.

    Args:
        kind (str): 'maxima', 'minima'
        y (numpy.ndarray): variable with local minima.
        x (numpy.ndarray): x position
        pixels_interpolation (int): points at each side used to fit a parabola. 0: without interpolation.
    Returns:
        (numpy.ndarray): positions x of the extrema
        (numpy.ndarray): values y of the extrema
        (numpy.ndarray): indexes of the extrema (integers, without interpolation)

    Todo:
        Add a filter to remove noise.
    """

    if kind == "minima":
        y_erode = rank_filter(y, -0, size=3)
        Trues = y_erode == y
    elif kind == "maxima":
        y_dilate = rank_filter(y, -1, size=3)
        Trues = y_dilate == y
    else:
        raise ValueError(f"find_local_extrema: kind must be 'maxima' or 'minima', not {kind!r}")

    flat = rank_filter(y, 0, size=3) == rank_filter(y, -1, size=3)  # constant zones are not extrema
    i_pos_integer = np.flatnonzero(Trues & ~flat)
    i_pos_integer = i_pos_integer[(i_pos_integer > 0) & (i_pos_integer < len(y) - 1)]
    x_minima = x[i_pos_integer]
    y_minima = y[i_pos_integer]

    if pixels_interpolation == 0:
        x_minima_frac = x_minima
        y_minima_frac = y_minima
    else:
        x_minima_frac = np.zeros_like(x_minima, dtype=float)
        y_minima_frac = np.zeros_like(x_minima, dtype=float)
        for i_j, j in enumerate(i_pos_integer):
            js = np.arange(max(0, j - int(pixels_interpolation)), min(len(y), j + int(pixels_interpolation) + 1))
            p_j = np.polyfit(x[js], y[js], 2)
            y_minima_interp = np.poly1d(p_j)
            x_minima_frac[i_j] = -p_j[1] / (2 * p_j[0])
            y_minima_frac[i_j] = y_minima_interp(x_minima_frac[i_j])

    return x_minima_frac, y_minima_frac, i_pos_integer


def reduce_to_1(class_diffractio):
    """The amplitudes greater than 1 pass to 1, and the phase is kept. This is used for Scalar_masks when we add two
    masks.

    Args:
        class (class): Scalar_field_X, XY ,....

    """
    u = class_diffractio.u
    class_diffractio.u = u / np.maximum(np.abs(u), 1)

    return class_diffractio


def distance(p1: NDArray | float, p2: NDArray | float, verbose: bool = False):
    """Distance between to floats or numpy arrays.

    Args:
        p1 (NDArray | float): Point 1
        p2 (NDArray | float): Point 2
        verbose (bool, optional): prints distance. Defaults to False.

    Returns:
        float: distance between the two points
    """

    if isinstance(p2, (int, float)):
        d = np.abs(p2 - p1)
    else:
        difference = np.abs(np.asarray(p2) - np.asarray(p1))
        d = np.sqrt(np.sum(difference**2, axis=1 if difference.ndim > 1 else 0))

    if verbose:
        print(f"distance between p1 and p2: {d}")

    return d


def nearest(vector: NDArray, number: float | int, verbose: bool = False):
    """Finds the element of vector nearest to number.

    Two cases:
        - number is a scalar (or a one-element array and vector is 1D): vector is an array of
          values with any shape and the distance is abs(vector - number).
        - number is a point with D coordinates and vector has shape (M, D): vector is a list of
          M points and the distance is euclidean.

    Args:
        vector (NDArray): array of values, or array of points with shape (M, D).
        number (float | int | NDArray): value, or point with D coordinates.
        verbose (bool, optional): prints the result. Defaults to False.

    Returns:
        index: index of the nearest element (a tuple for arrays of values with more than one dimension)
        value: nearest element (a point if vector is a list of points)
        dist_min: distance between number and the nearest element
    """

    vector = np.asarray(vector)
    number = np.asarray(number)

    if number.ndim == 0 or (number.size == 1 and vector.ndim == 1):
        ds = np.abs(vector - number.item())
    else:
        ds = distance(vector, number)

    if ds.ndim == 1:
        index = ds.argmin()
    else:
        index = np.unravel_index(np.argmin(ds), ds.shape)
    value = vector[index]
    dist_min = ds[index]

    if verbose:
        print(f"index: {index}, value: {value}, dist_min: {dist_min}")

    return index, value, dist_min


def spline_degree(interp_kind) -> int:
    """Degree of the spline of the field for interp_kind = (degree of the field, degree for n) of cut_resample in the
    2D frames. Only the first number is used: n takes the value of the nearest point."""
    degree = interp_kind[0] if isinstance(interp_kind, (tuple, list)) else interp_kind
    if degree not in (1, 2, 3, 4, 5):
        raise ValueError(f"cut_resample: the degree of the spline must be between 1 and 5, not {degree!r}")
    return degree


def cut_resample_arrays(
    axes: list,
    arrays: dict,
    limits: list,
    num_points=None,
    interpolation: str = "linear",
    nearest_names: tuple = ("n",),
):
    """Cuts arrays defined on a grid to a region and, with num_points, resamples them. It is the common part of
    cut_resample of the fields X, Z, XY, XZ, XYZ and of the vector fields.

    Without num_points, the points of the grid inside the limits are kept (the limits included), without
    interpolation. With num_points, the arrays are interpolated at num_points equidistant points from the first limit
    to the second: the real and imaginary parts separately (the jumps of the phase from -pi to pi do not matter),
    except where the field has fewer than about 4 points per wavelength (undersampling_weight), where the modulus is
    interpolated by itself, so that the intensity is smooth, without false fringes. The arrays in nearest_names (the
    refractive index) take the value of the nearest point, so a mask keeps its refractive indexes, without false
    values at the borders of the objects.

    Args:
        axes (list): coordinates of each axis, in the order of the axes of the arrays: [x] for X, [z] for Z,
            [y, x] for XY, [z, x] for XZ, [y, x, z] for XYZ.
        arrays (dict): name -> array with the shape of the grid. An array None is returned as None.
        limits (list): (start, end) for each axis, in the same order. None or '': the whole axis. Limits outside
            the coordinates are clipped to them.
        num_points (int | list | None): new number of points of each axis, in the same order, or one number for all.
            None, 0, '' or []: no resampling, only cut.
        interpolation (str | int): 1D grids: kind of scipy interp1d ('linear', 'quadratic', 'cubic', ...). 2D grids:
            degree of the spline of scipy RectBivariateSpline (1 to 5), which passes through the points of the grid.
            3D grids: method of scipy RegularGridInterpolator ('linear').
        nearest_names (tuple): names of the arrays that take the value of the nearest point.

    Returns:
        (list, dict): new coordinates of each axis, and new arrays.
    """
    # limits of each axis, clipped to the coordinates
    starts, ends = [], []
    for values, chosen in zip(axes, limits):
        if chosen is None or (isinstance(chosen, str) and chosen == ""):
            starts.append(values[0])
            ends.append(values[-1])
        else:
            starts.append(max(chosen[0], values[0]))
            ends.append(min(chosen[1], values[-1]))

    only_cut = num_points is None or (isinstance(num_points, (str, list, tuple)) and len(num_points) == 0)
    only_cut = only_cut or (np.isscalar(num_points) and num_points == 0)

    if only_cut:
        # the points of the grid inside the limits, the last one included
        slices = []
        for values, start, end in zip(axes, starts, ends):
            i_start, _, _ = nearest(values, start)
            i_end, _, _ = nearest(values, end)
            slices.append(slice(i_start, i_end + 1))
        new_axes = [values[cut] for values, cut in zip(axes, slices)]
        new_arrays = {name: None if a is None else np.asarray(a)[tuple(slices)] for name, a in arrays.items()}
        return new_axes, new_arrays

    if np.isscalar(num_points):
        num_points = [num_points] * len(axes)
    new_axes = [np.linspace(start, end, int(n)) for start, end, n in zip(starts, ends, num_points)]

    if len(axes) == 1:
        from scipy.interpolate import interp1d

        def interpolate(values, method):
            return interp1d(axes[0], values, kind=method)(new_axes[0])

    else:
        from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator

        points = np.stack(np.meshgrid(*new_axes, indexing="ij"), axis=-1)

        def interpolate(values, method):
            if len(axes) == 2 and method != "nearest":
                spline = RectBivariateSpline(axes[0], axes[1], values, kx=method, ky=method, s=0)
                return spline(new_axes[0], new_axes[1])
            return RegularGridInterpolator(tuple(axes), values, method=method)(points)

    new_arrays = {}
    for name, a in arrays.items():
        if a is None:
            new_arrays[name] = None
        elif name in nearest_names:
            new_arrays[name] = interpolate(np.asarray(a), "nearest")
        elif not np.iscomplexobj(a):
            new_arrays[name] = interpolate(np.asarray(a), interpolation)
        else:
            a = np.asarray(a)
            field = interpolate(np.real(a), interpolation) + 1j * interpolate(np.imag(a), interpolation)
            # where the phase changes by more than pi/2 between two points (few points per wavelength), the
            # interpolation of the real and imaginary parts passes near 0 between them: false fringes of intensity
            # with the period of the old grid (B154). There the modulus is interpolated by itself (smooth, not wrong),
            # with the phase of the interpolated field. Where the field is well sampled (also at its zeros, where it
            # changes sign) the interpolation is the same as before.
            weight = np.clip(interpolate(undersampling_weight(a), 1 if len(axes) == 2 else "linear"), 0, 1)
            if weight.any():
                modulus = np.maximum(interpolate(np.abs(a), interpolation), 0)  # a spline can go below 0
                field = np.exp(1j * np.angle(field)) * ((1 - weight) * np.abs(field) + weight * modulus)
            new_arrays[name] = field
    return new_axes, new_arrays


def undersampling_weight(u: NDArray, window: int = 5) -> NDArray:
    """Weight of undersampling of a complex field at each point: 0 where the phase changes by less than pi/4 between
    neighbouring points, 1 where it changes by more than pi/2 (fewer than 4 points per wavelength), linear between
    them. The local step of the phase is the angle of u[i + 1] conj(u[i]) averaged over window points along each
    axis, so it is weighted by the amplitude: the change of sign of a well sampled field at a zero does not count.
    Used by cut_resample_arrays (B154).

    Args:
        u (NDArray): complex field (any number of axes).
        window (int): number of points of the average.

    Returns:
        NDArray: weights between 0 and 1, with the shape of u.
    """
    from scipy.ndimage import uniform_filter1d

    steps = np.zeros(u.shape)
    for axis in range(u.ndim):
        if u.shape[axis] < 2:
            continue
        upper = np.take(u, np.arange(1, u.shape[axis]), axis=axis)
        lower = np.take(u, np.arange(0, u.shape[axis] - 1), axis=axis)
        product = upper * np.conj(lower)
        product = uniform_filter1d(product.real, window, axis=axis) + 1j * uniform_filter1d(
            product.imag, window, axis=axis
        )
        step = np.abs(np.angle(product))
        step = np.concatenate((step, np.take(step, [-1], axis=axis)), axis=axis)  # one value per point
        steps = np.maximum(steps, step)
    return np.clip((steps - np.pi / 4) / (np.pi / 4), 0, 1)


def nearest2(vector: NDArray, numbers: NDArray, verbose: bool = False):
    """Finds, for each element of numbers, the nearest element of vector.

    Two cases, according to the shape of vector:
        - vector is 1D (an axis, a list of refractive indexes...): each element of numbers is a
          value, whatever the shape of numbers (taken in the order of numbers.ravel()).
          The distance is abs(vector - number).
        - vector has shape (M, D) (M points with D coordinates): each row of numbers is a point
          with D coordinates. The distance is euclidean.

    Args:
        vector (NDArray): 1D array of values, or array of points with shape (M, D).
        numbers (NDArray): values (any shape), or points with shape (K, D).
        verbose (bool, optional): prints the results. Defaults to False.

    Returns:
        i_mins: indexes of the nearest elements of vector (1D array)
        values: nearest elements of vector (values, or points with shape (K, D))
        distances: distances between numbers and the nearest elements
    """

    vector = np.asarray(vector)

    if vector.ndim == 1:
        numbers = np.atleast_1d(np.asarray(numbers)).ravel()
        points = False
    else:
        vector = vector.reshape(vector.shape[0], -1)
        numbers = np.asarray(numbers).reshape(-1, vector.shape[1])
        points = True

    # by blocks, so that the array of distances is never too large
    block = max(1, int(2**22 // max(1, vector.size)))
    i_mins = np.empty(len(numbers), dtype=int)
    for start in range(0, len(numbers), block):
        chunk = numbers[start : start + block]
        if points:
            ds = np.sqrt((np.abs(chunk[:, None, :] - vector[None, :, :]) ** 2).sum(axis=2))
        else:
            ds = np.abs(chunk[:, None] - vector[None, :])
        i_mins[start : start + block] = ds.argmin(axis=1)

    values = vector[i_mins]
    if points:
        distances = np.sqrt((np.abs(values - numbers) ** 2).sum(axis=1))
    else:
        distances = np.abs(values - numbers)

    if verbose:
        print(f"i_mins: {i_mins}")
        print(f"values: \n {values}")
        print(f"distances: {distances}")

    return i_mins, values, distances


def find_extrema(
    array2D: NDArrayFloat, x: NDArrayFloat, y: NDArrayFloat, kind: float | str = "max", verbose: bool = False
):
    """In a 2D-np.array, formed by vectors x, and y, the maxima or minima are found

    Args:
        array2D (np.array 2D): 2D np.array with variable
        x (np.array 1D): 1D np.array with x axis
        y (np.array 1D): 1D np.array with y axis
        kind (str): 'min' or 'max': detects minima or maxima
        verbose (bool): If True prints data.

    Returns:
        indexes (int,int): indexes of the position
        xy_ext (float, float): position of maximum
        extrema (float): value of maximum
    """

    if kind == "max":
        result = np.where(array2D == np.max(array2D))
    elif kind == "min":
        result = np.where(array2D == np.min(array2D))

    listOfCordinates = list(zip(result[1], result[0]))

    num_extrema = len(listOfCordinates)

    indexes = np.zeros((num_extrema, 2), dtype=int)
    xy_ext = np.zeros((num_extrema, 2))
    extrema = np.zeros(num_extrema)

    for i, cord in enumerate(listOfCordinates):
        indexes[i, :] = cord[0], cord[1]
        xy_ext[i, 0] = x[cord[0]]
        xy_ext[i, 1] = y[cord[1]]
        extrema[i] = array2D[cord[1], cord[0]]

    if verbose is True:
        for cord in listOfCordinates:
            print(cord, x[cord[0]], y[cord[1]], array2D[cord[1], cord[0]])

    return indexes, xy_ext, extrema


def get_amplitude(u: NDArrayComplex, sign: bool = False):
    """Gets the amplitude of the field.

    Args:
        u (numpy.np.array): Field.
        sign (bool): If True, the amplitude has the sign of the real part of u, else it is always positive

    Returns:
        (numpy.np.array): numpy.np.array
    """

    amplitude = np.abs(u)

    if sign is True:
        amplitude = np.where(np.real(u) < 0, -amplitude, amplitude)

    return amplitude


def get_phase(u: NDArrayComplex):
    """Gets the phase of the field.

    Args:
        u (numpy.np.array): Field.

    Returns:
        (numpy.np.array): numpy.np.array
    """

    phase = np.exp(1j * np.angle(u))

    return phase


def amplitude2phase(u: NDArrayComplex):
    r"""Passes the amplitude of a complex field to phase. Previous phase is removed. :math:`u = A e^{i \phi} \rightarrow e^{i 2 \pi |A|}`

    Args:
        u (numpy.np.array, dtype=complex): complex field

    Returns:
        (numpy.np.array): only-phase complex vector.
    """

    amplitude = np.abs(u)
    u_phase = np.exp(1.0j * 2 * np.pi * amplitude)

    return u_phase


def phase2amplitude(u: NDArrayComplex):
    """Passes the phase of a complex field to amplitude: the result is the phase, in radians (-pi, pi].

    It is not the inverse of amplitude2phase, which uses 2 pi ``|A|``.

    Args:
        u (numpy.np.array, dtype=complex): complex field

    Returns:
        (numpy.np.array): real array with the phase of u (radians).
    """

    phase = np.angle(u)
    u_amplitude = phase

    return u_amplitude


def normalize(v: NDArray, order: int = 2):
    """Normalize vectors with different L norm (standard is 2).

    Args:
        v (numpy.np.array): vector to normalize
        order (int): order for norm

    Returns:
        (numpy.np.array): normalized vector.
    """

    norm = np.linalg.norm(v, ord=order)

    if norm == 0:
        raise ValueError("normalize: norm = 0.")

    return v / norm


def binarize(vector: NDArrayFloat, min_value: float = 0.0, max_value: float = 1.0):
    """Binarizes vector between two levels, min and max. The central value is (min_value+max_value)/2

    Args:
        vector: (numpy.np.array) np.array with values to binarize
        min_value (float): minimum value for binarization
        max_value (float): maximum value for binarization

    Returns:
        (numpy.np.array): binarized vector.
    """

    central_value = (min_value + max_value) / 2

    vector2 = deepcopy(vector)
    vector2[vector2 <= central_value] = min_value
    vector2[vector2 > central_value] = max_value

    return vector2


def discretize(
    u: NDArrayComplex,
    kind: str = "amplitude",
    num_levels: int = 2,
    factor: float = 1.0,
    phase0: float = 0.0,
    new_field: bool = True,
    matrix: bool = False,
):
    """Discretize in a number of levels equal to num_levels.

    Args:
        u (np.array, dtype = complex): field
        kind (str): "amplitude" o "phase"
        num_levels (int): number of levels for the discretization
        factor (float): from the level, how area is binarized. if 1 everything is binarized,
        phase0 (float): *
        new_field (bool): not used
        matrix (bool): not used

    Returns:
        np.array: discretized field
    """

    if kind not in ("amplitude", "phase"):
        raise ValueError(f"discretize: kind must be 'amplitude' or 'phase', not {kind!r}")

    if kind == "amplitude":
        heights = np.linspace(0, 1, num_levels)
        posX = 256 / num_levels

        amplitude = get_amplitude(u)
        phase = get_phase(u)
        discretized_image = amplitude

        dist = factor * posX

        for i in range(num_levels):
            center = posX / 2 + i * posX
            down = amplitude * 256 > center - dist / 2
            up = amplitude * 256 <= center + dist / 2
            Trues = down * up
            discretized_image[Trues] = center / 256

        discretized_field = discretized_image * phase

    if kind == "phase":
        ang = np.angle(get_phase(u)) + phase0 + np.pi
        ang = ang % (2 * np.pi)
        amplitude = get_amplitude(u)

        heights = np.linspace(0, 2 * np.pi, num_levels + 1)

        dist = factor * (heights[1] - heights[0])

        discretized_image = np.exp(1j * (ang))

        for i in range(num_levels + 1):
            center = heights[i]
            down = (ang) > (center - dist / 2)
            up = (ang) <= (center + dist / 2)
            Trues = down * up
            discretized_image[Trues] = np.exp(1j * center)  # - np.pi

        Trues = (ang) > (center + dist / 2)
        discretized_image[Trues] = np.exp(1j * heights[0])  # - np.pi

        # so that there are num_levels levels, not num_levels + 1 (-pi and pi are the same phase)
        phase = np.angle(discretized_image) / np.pi
        phase[phase == 1] = -1
        phase = phase - phase.min()  # the phase starts at 0
        discretized_image = np.exp(1j * np.pi * phase)

        discretized_field = amplitude * discretized_image

    return discretized_field


def delta_kronecker(a: float, b: float):
    """Delta kronecker

    Args:
        a (float): number
        b (float): number

    Returns:
        1 if a==b and 0 if a<>b
    """

    if a == b:
        return 1
    else:
        return 0


def vector_product(A: NDArrayFloat, B: NDArrayFloat):
    """Returns the vector product between two vectors.

    Args:
        A (numpy.np.array): 3x1 vector np.array.
        B (numpy.np.array): 3x1 vector np.array.

    Returns:
        (numpy.np.array): 3x1 vector product np.array
    """

    Cx = A[1] * B[2] - A[2] * B[1]
    Cy = A[2] * B[0] - A[0] * B[2]
    Cz = A[0] * B[1] - A[1] * B[0]

    return np.array((Cx, Cy, Cz))


def dot_product(A: NDArrayFloat, B: NDArrayFloat):
    """Returns the dot product between two vectors.

    Args:
        A (numpy.np.array): 3x1 vector np.array.
        B (numpy.np.array): 3x1 vector np.array.

    Returns:
        (float, complex or np.array): A[0] B[0] + A[1] B[1] + A[2] B[2], without complex conjugation.
            If the components are fields, the result is a field.
    """

    return A[0] * B[0] + A[1] * B[1] + A[2] * B[2]


def divergence(E: NDArrayFloat, r: NDArrayFloat):
    """Divergence of a vector field in a XYZ frame: dEx/dx + dEy/dy + dEz/dz.

    Args:
        E (tuple or np.array): (Ex, Ey, Ez), arrays with shape (len(z), len(y), len(x)), as in Vector_field_XYZ
        r (tuple): (x, y, z), positions along each axis, equispaced.

    Returns:
        (np.array): divergence at each point, with the shape of Ex.
    """

    return sum(np.gradient(E[i], r[i][1] - r[i][0], axis=2 - i) for i in range(3))


def curl(E: NDArrayFloat, r: NDArrayFloat):
    """Curl of a vector field in a XYZ frame.

    Args:
        E (tuple or np.array): (Ex, Ey, Ez), arrays with shape (len(z), len(y), len(x)), as in Vector_field_XYZ
        r (tuple): (x, y, z), positions along each axis, equispaced.

    Returns:
        (np.array, np.array, np.array): components x, y and z of the curl at each point.
    """

    def d(component, axis):  # derivative of a component along x, y or z (0, 1, 2)
        return np.gradient(E[component], r[axis][1] - r[axis][0], axis=2 - axis)

    return d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)


def get_edges(
    x: NDArrayFloat,
    f: NDArrayFloat,
    kind_transition: str = "amplitude",
    min_step: float = 0.0,
    verbose: bool = False,
    filename: str = "",
):
    """We have a binary mask and we obtain locations of edges. Valid for litography engraving of gratings

    Args:
        x (NDArrayFloat): position x
        f (NDArrayFloat): Field. If real function, use 'amplitude' in kind_transition.
        kind_transition (str):'amplitude' 'phase' of the field where to get the transitions.
        min_step (float): minimum step for consider a transition
        verbose (bool): If True prints information about the process.
        filename (str): If not '', saves the data on files. filename is the file name.

    Returns:
        pos_transition (numpy.np.array): positions x of transitions
        type_transition (numpy.np.array): np.array with +1, -1 with raising or falling edges
        raising (numpy.np.array): positions of raising
        falling (numpy.np.array): positions of falling
    """

    incr_x = x[1] - x[0]
    if kind_transition == "amplitude":
        t = np.abs(f)
    elif kind_transition == "phase":
        t = np.angle(f)
    differences = np.diff(t)
    t = np.concatenate((differences, np.array([0.0])))

    raising = x[t > min_step] + 0.5 * incr_x
    falling = x[t < -min_step] + 0.5 * incr_x

    ones_raising = np.ones_like(raising)
    ones_falling = -np.ones_like(falling)

    pos_transitions = np.concatenate((raising, falling))
    type_transitions = np.concatenate((ones_raising, ones_falling))

    i_pos = np.argsort(pos_transitions)
    pos_transitions = pos_transitions[i_pos]
    type_transitions = type_transitions[i_pos]

    if verbose is True:
        print("position of transitions:")
        print("_______________________")
        print(np.array([pos_transitions, type_transitions]).T)
        print("\n\n")
        print("raising         falling:")
        print("_______________________")
        print(raising)
        print(falling)

    if filename != "":
        np.savetxt(f"{filename}_pos_transitions.txt", pos_transitions, fmt="%10.6f")
        np.savetxt(f"{filename}_type_transitions.txt", type_transitions, fmt="%10.6f")
        np.savetxt(f"{filename}_raising.txt", raising, fmt="%10.6f")
        np.savetxt(f"{filename}_falling.txt", falling, fmt="%10.6f")

    return pos_transitions, type_transitions, raising, falling


def cut_function(x: NDArrayFloat, y: NDArrayFloat, length: float, x_center: float | None = None):
    """Function with the values inside (x_center - length/2, x_center + length/2), both included, and 0 outside.

    Args:
        x (np.array): x of function
        y (np.array): y of function
        length (float): range of data to keep
        x_center (float or None, optional): position of center of Range. If None, the center of x.

    Returns:
        (np.array): new array. y is not changed.
    """

    if x_center is None or (isinstance(x_center, (str, list)) and len(x_center) == 0):
        x_center = (x[0] + x[-1]) / 2

    i_min, _, _ = nearest(x, x_center - length / 2)
    i_max, _, _ = nearest(x, x_center + length / 2)

    y_cut = np.zeros_like(y)
    y_cut[i_min : i_max + 1] = y[i_min : i_max + 1]

    return y_cut


def fft_convolution2d(x: NDArrayFloat, y: NDArrayFloat):
    """2D convolution, using FFT

    Args:
        x (numpy.np.array): np.array 1 to convolve
        y (numpy.np.array): np.array 2 to convolve

    Returns:
        convolved function
    """
    return fftconvolve(x, y, mode="same")


def fft_convolution1d(x: NDArrayFloat, y: NDArrayFloat):
    """1D convolution, using FFT

    Args:
        x (numpy.np.array): np.array 1 to convolve
        y (numpy.np.array): np.array 2 to convolve

    Returns:
        convolved function
    """

    return fftconvolve(x, y, mode="same")


def fft_filter(x: NDArrayFloat, y: NDArrayFloat, normalize: bool = True):
    """Weighted average of x with the weights y (1D convolution, using FFT).

    Args:
        x (numpy.np.array): function to filter
        y (numpy.np.array): weights, centered in the array. They are divided by their sum.
        normalize (bool): if True, near the edges the average is only over the points inside the array, so a constant
            function does not change. If False, x is 0 outside.

    Returns:
        filtered function
    """

    y = y / y.sum()
    filtered = fftconvolve(x, y, mode="same")
    if normalize:
        filtered = filtered / fftconvolve(np.ones(len(x)), y, mode="same")

    return filtered


def fft_correlation1d(x: NDArrayFloat, y: NDArrayFloat):
    """1D correlation, using FFT (fftconvolve). y is not conjugated: for complex arrays use np.conj(y).

    Args:
        x (numpy.np.array): first array
        y (numpy.np.array): second array

    Returns:
        numpy.np.array: correlation function
    """
    return fftconvolve(x, y[::-1], mode="same")


def fft_correlation2d(x: NDArrayFloat, y: NDArrayFloat):
    """2D correlation, using FFT (fftconvolve). y is not conjugated: for complex arrays use np.conj(y).

    Args:
        x (numpy.np.array): first array
        y (numpy.np.array): second array

    Returns:
        numpy.np.array: 2d correlation function
    """

    return fftconvolve(x, y[::-1, ::-1], mode="same")


def rotate_image(x: NDArrayFloat, z: NDArrayFloat, img: NDArrayFloat, angle: float, pivot_point: tuple[float, float]):
    """Rotates an image around a point, in the coordinates x and z (their steps may be different).

    Args:
        x (np.array): x of image (columns), equispaced
        z (np.array): z of image (rows), equispaced
        img (np.array): real image to rotate, with shape (len(z), len(x))
        angle (float): angle to rotate, in degrees. Positive: from +x to -z
        pivot_point (float, float): (z,x) position for rotation. It does not need to be a point of the image

    Returns:
        rotated image: 0 at the points that come from outside the image
    """

    z0, x0 = pivot_point
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    X, Z = np.meshgrid(x - x0, z - z0)
    # row and column of the point of the image that is seen at each point
    rows = (z0 + X * s + Z * c - z[0]) / (z[1] - z[0])
    columns = (x0 + X * c - Z * s - x[0]) / (x[1] - x[0])

    return ndimage.map_coordinates(np.asarray(img, dtype=float), (rows, columns), order=3, mode="grid-constant")


def cart2pol(x: NDArrayFloat, y: NDArrayFloat):
    """cartesian to polar coordinate transformation.

    Args:
        x (np.array): x coordinate
        y (np.array): y coordinate

    Returns:
        numpy.np.array: rho
        numpy.np.array: phi
    """
    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)

    return rho, phi


def pol2cart(rho: NDArrayFloat, phi: NDArrayFloat):
    """Polar to cartesian coordinate transformation

    Args:
        rho (np.array): radial coordinate
        phi (np.array): angular coordinate (radians)

    Returns:
        numpy.np.array: x
        numpy.np.array: y
    """

    x = rho * np.cos(phi)
    y = rho * np.sin(phi)

    return (x, y)


def fZernike(X: NDArrayFloat, Y: NDArrayFloat, n: int, m: int, radius: float):
    """Zernike function for aberration computation.

    Args:
        X (np.array): X
        Y (np.array): Y
        n (int): _description_
        m (int): _description_
        radius (_type_, optional): _description_. Defaults to 5*mm.

    Returns:
        zernike polynomial: _description_

    Note:
        k>=l

        if k is even then l is even.
        if k is  odd then l is  odd.

        The first polynomial is the real part and the second the imaginary part.

        * n m aberration
        * 0 0 piston
        * 1 -1 vertical tilt
        * 1 1 1 horizontal tilt
        * 2 -2 oblique astigmatism
        * 2 0 defocus myopia if c>0 or defocus hypermetropia if c<0
        * 2 2 2 abnormal astigmatism if c>0 or normal astigmatism if c<0
        * 3 -3 oblique trefoil
        * 3 -1 as vertical coma, c>0 upper steepening, c<0 lower steepening
        * 3 1 as horizontal
        * 3 3 3 horizontal trefoil
        * 4 -4 oblique four-leaf clover
        * 4 -2 oblique secondary astigmatism
        * 4 0 spherical c>0 periphery more myopic than centre, c<0 periphery more hyperopic than centre
        * 4 2 secondary astigmatism for or against the ruler
        * 4 4 4 horizontal four-leaf clover


    Reference:

        R. Navarro, J. Arines, R. Rivera "Direct and inverse discrete Zernike transform" Opt. Express 17(26) 24269

    """

    R = np.sqrt(X**2 + Y**2) / (radius)
    THETA = np.arctan2(Y, X)

    N = np.sqrt((n + 1) * (2 - delta_kronecker(m, 0)))

    Z = np.zeros(R.shape, dtype=float)
    s_max = int((n - np.abs(m)) / 2 + 1)
    for s in np.arange(0, s_max):
        Z = Z + (-1) ** s * R ** (n - 2 * s) * factorial(np.abs(n - s)) / (
            factorial(np.abs(s))
            * factorial(np.abs(round(0.5 * (n + np.abs(m)) - s)))
            * factorial(np.abs(round(0.5 * (n - np.abs(m)) - s)))
        )

    if m >= 0:
        fz1 = N * Z * np.cos(m * THETA)
    else:
        fz1 = N * Z * np.sin(np.abs(m) * THETA)

    fz1[R >= 1] = 0

    return fz1


def laguerre_polynomial_nk(x: NDArrayFloat, n: int, k: int):
    """Auxiliary laguerre polynomial of orders n and k.
    Calculates the utilsized Laguerre polynomial L{n, alpha}
    This function computes the utilsized Laguerre polynomial L{n,alpha}.
    If no alpha is supplied, alpha is set to zero and this function
    calculates the "normal" Laguerre polynomial.

    Calculation is done recursively using matrix operations for very fast execution time.

    Args:
        - x (np.array): position
        - n (int): nonnegative integer as degree level
        - alpha (float): >= -1 real number (input is optional)

    The output is formatted as a polynomial vector of degree (n+1)
    corresponding to MatLab norms (that is the highest coefficient
    is the first element).

    Example:
        - polyval(LaguerreGen(n, alpha), x) evaluates L{n, alpha}(x)
        - roots(LaguerreGen(n, alpha)) calculates roots of L{n, alpha}

    Author: Matthias.Trampisch@rub.de
    Date: 16.08.2007
    Version 1.2

    References:
        Szeg: "Orthogonal Polynomials" 1958, formula (5.1.10)

    """

    f = factorial
    summation = np.zeros_like(x, dtype=float)
    for m in range(n + 1):
        summation = summation + (-1) ** m * f(n + k) / (f(n - m) * f(k + m) * f(m)) * x**m
    return summation


def is_grazing(kz, k):
    """Plane waves with kz = 0 (k_perp = k), which carry no flux along z and give x / 0 in Ez and H (B91).

    They are in the FFT when the window is a whole number of wavelengths. By rounding, kz may be about 1e-7 k
    and not exactly 0 (B205), so a tolerance is used.

    Args:
        kz (array): component z of the wave vectors.
        k (float or complex): modulus of the wave vectors, n k0.

    Returns:
        array of bool, in the device of kz.
    """
    return abs(kz) <= 1e-5 * abs(k)


def get_k(x: NDArrayFloat, flavour: str = "+") -> NDArrayFloat:
    """Wave vector axis (kx) of the FFT of a field sampled at x.

    Args:
        x (np.array): equally spaced positions.
        flavour (str): order of the axis:
            '+' (default): centred axis, from negative to positive frequencies, with k = 0 at index
            len(x) // 2. Same order as fftshift(fft(u)): use it with ifftshift before the inverse FFT.
            '-': order of the FFT, with k = 0 at index 0. Same order as fft(u), without shifts.

    Returns:
        kx (np.array): 2 pi fftfreq(len(x), dx), centred if flavour is '+'.

    Fixed by Bob-Swinkels; rewritten with numpy fftfreq (same values).
    """

    if flavour not in ("+", "-"):
        raise ValueError(f"flavour must be '+' or '-', not {flavour!r}")

    kx = 2 * np.pi * np.fft.fftfreq(x.size, x[1] - x[0])
    if flavour == "+":
        kx = np.fft.fftshift(kx)
    return kx


# WPM cost: time of one inverse FFT per refractive index and pixel, with one thread of a normal computer
WPM_SECONDS_PER_INDEX_PIXEL = 50e-9
WPM_WARNING_SECONDS = 30.0
WPM_WARNING_INDEXES = 16


NUMEXPR_MIN_SIZE = 2**16  # smaller arrays are computed with NumPy: numexpr is slower for them

# names of the functions of numexpr, for the expressions evaluated with NumPy
_NUMPY_FUNCTIONS = {
    name: getattr(np, name)
    for name in (
        "sqrt",
        "exp",
        "log",
        "log10",
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "arctan2",
        "sinh",
        "cosh",
        "tanh",
        "real",
        "imag",
        "conj",
        "abs",
        "where",
    )
}


def evaluate(expression: str, variables: dict, global_variables: dict | None = None):
    """Value of an expression with arrays, computed with numexpr if they are large NumPy arrays (all the threads,
    no intermediate arrays: 3 to 10 times faster for arrays of millions of points), and with NumPy otherwise
    (small arrays, CuPy arrays, or expressions that numexpr cannot compute, such as calls of np.* or of functions).

    Args:
        expression (str): expression with the syntax of numexpr (sqrt, exp, real, conj, where...), which is also
            valid Python with those names taken from NumPy; it may use np.* or functions, but then it is
            computed with NumPy.
        variables (dict): names of the expression.
        global_variables (dict | None): other names (as functions or modules), for the evaluation with NumPy.

    Returns:
        array or number: value of the expression.
    """
    names = {**(global_variables or {}), **variables}
    arrays = [
        value
        for value in names.values()
        if hasattr(value, "shape") and hasattr(value, "dtype") and not isinstance(value, np.generic)
    ]
    if arrays and all(isinstance(a, np.ndarray) for a in arrays) and max(a.size for a in arrays) >= NUMEXPR_MIN_SIZE:
        import numexpr  # imported here: import diffractio stays fast

        try:
            return numexpr.evaluate(expression, local_dict=names)
        except (KeyError, NameError, SyntaxError, TypeError, ValueError, NotImplementedError, AttributeError):
            pass  # not an expression of numexpr: computed with NumPy
    return eval(expression, {**_NUMPY_FUNCTIONS, **(global_variables or {})}, dict(variables))


def surface_from_function(f, variables: dict, global_variables: dict | None, shape: tuple) -> NDArray:
    """Heights of a surface given as an expression, a number or an array, with the shape of the field (B161).

    Args:
        f (str, number or array): expression evaluated with eval (for example 'np.sqrt(R**2 - self.x**2)'),
            or the values of the surface.
        variables (dict): names of the expression (self, np...).
        global_variables (dict | None): other names defined by the user.
        shape (tuple): shape of the field.

    Returns:
        array: the surface, broadcast to shape (a constant surface gives an array of that constant).
    """
    value = eval(f, dict(global_variables or {}), dict(variables)) if isinstance(f, str) else f
    return np.broadcast_to(np.asarray(value), shape)


def exp_i(phase):
    """exp(1j * phase), with numexpr for large NumPy arrays (see evaluate): the complex exponential is the slowest
    part of most phase masks.

    Args:
        phase (array or number): phase (real or complex).

    Returns:
        array or number: exp(1j * phase).
    """
    if isinstance(phase, np.ndarray) and phase.size >= NUMEXPR_MIN_SIZE:
        return evaluate("exp(1j * phase)", dict(phase=phase))
    xp = np if isinstance(phase, (np.ndarray, int, float, complex, np.number)) else _array_module(phase)
    return xp.exp(1j * phase)


def _array_module(array):
    """numpy or cupy, the module of the array."""
    module = type(array).__module__.split(".")[0]
    if module == "cupy":
        import cupy

        return cupy
    return np


FEW_INDEXES = 8  # num_refractive_indexes: values removed one by one before np.unique


def num_refractive_indexes(n: NDArrayComplex, axis: int = -1) -> NDArray:
    """Number of different refractive indexes in each plane of n perpendicular to axis.

    Args:
        n (np.array): refractive index.
        axis (int): axis of propagation (z).

    Returns:
        np.array: number of different values of n at each position along axis.
    """
    n = np.asarray(n)
    planes = np.moveaxis(n, axis, 0)
    counts = np.ones(planes.shape[0], dtype=int)
    # a plane has usually few indexes: the values equal to the first one are removed, then those equal to the
    # next one... (a few linear passes, much faster than sorting complex numbers); after FEW_INDEXES values,
    # the rest is counted with np.unique
    for j in range(planes.shape[0]):
        rest = planes[j].ravel()
        count = 0
        while rest.size and count < FEW_INDEXES:
            rest = rest[rest != rest[0]]
            count += 1
        counts[j] = count + (np.unique(rest).size if rest.size else 0)
    return counts


def index_on_plane(value, shape: tuple[int, ...], name: str = "fn") -> NDArray:
    """Refractive index returned by a function fn at one plane z, with the shape of the plane.

    fn may return a number (homogeneous plane) or an array with the shape of the plane, with or without axes of
    length 1 (as given by np.meshgrid(x, z) or np.meshgrid(x, y, z)). Any other shape raises ValueError: reshaping it
    would give an unclear error or, with the same number of points (e.g. transposed), a wrong index without warning.
    """
    if not type(value).__module__.startswith("cupy"):  # an array of the GPU stays there
        value = np.asarray(value)
    if value.ndim == 0:
        return np.full(shape, value)
    if tuple(n for n in value.shape if n != 1) == tuple(n for n in shape if n != 1):
        return value.reshape(shape)
    raise ValueError(
        f"{name} returned a refractive index with shape {value.shape}: it must be a number or have shape {tuple(shape)}"
    )


def warn_WPM_cost(num_indexes: NDArray | list[int], num_pixels: int) -> float:
    """Estimates the time of WPM_schmidt_kernel and warns if it is long due to many refractive indexes.

    The kernel computes one inverse FFT per different refractive index in each plane. A warning is
    given when the estimated time is longer than WPM_WARNING_SECONDS and some plane has more than
    WPM_WARNING_INDEXES refractive indexes (then discretizing the refractive index helps).

    Args:
        num_indexes (np.array): number of different refractive indexes in each plane.
        num_pixels (int): pixels of each plane.

    Returns:
        float: estimated time (s) with one thread.
    """
    num_indexes = np.atleast_1d(num_indexes)
    seconds = float(num_indexes.sum() * num_pixels * WPM_SECONDS_PER_INDEX_PIXEL)

    if seconds > WPM_WARNING_SECONDS and num_indexes.max() > WPM_WARNING_INDEXES:
        if seconds < 120:
            text_time = f"{seconds:.0f} s"
        elif seconds < 7200:
            text_time = f"{seconds / 60:.0f} min"
        else:
            text_time = f"{seconds / 3600:.1f} h"
        warnings.warn(
            f"WPM: up to {num_indexes.max()} different refractive indexes in a plane, estimated time "
            f"~{text_time}. The cost grows with the number of indexes: discretize the refractive "
            "index (discretize_refractive_index).",
            stacklevel=_stacklevel_outside_diffractio(),
        )
    return seconds


# WPM in structures of high contrast narrower than a few wavelengths (B74)
WPM_POWER_TOLERANCE_SCALAR = 0.10  # growth of sum |u|^2 that gives a warning
WPM_POWER_TOLERANCE_VECTOR = 0.05  # growth of the Poynting flux that gives a warning
WPM_KAPPA_BAND = 0.15  # relative half width of the band damped by kappa, around the cut-off n_min k0


def WPM_damping(k_perp: NDArray, n: NDArray, k0: float, dz: float, kappa: float, xp=np) -> NDArray | float:
    """Damping exp(-kappa k0 dz) of the plane waves close to the cut-off of the lowest refractive index of
    the plane, ``|k_perp|`` = n_min k0 (Schmidt et al. 2016, sec. 2.2: kz -> kz + i kappa).

    In structures of high contrast narrower than a few wavelengths (a glass rod or waveguide in air), WPM
    has a spurious mode at the boundaries, with ``|k_perp|`` close to the cut-off of the cladding, which grows
    along z. kappa removes it, but it also damps the light that really travels with these k_perp (in air,
    close to grazing incidence; in glass, about 35-50 degrees for n = 1.5).

    Args:
        k_perp (np.array): transversal wavenumber ``|k_perp|``, in the order used by the kernel.
        n (np.array): refractive index of the plane.
        k0 (float): wavenumber in vacuum.
        dz (float): step.
        kappa (float): damping in units of k0 (per unit length). 0: no damping.
        xp (module): numpy or cupy, the module of k_perp and n.

    Returns:
        np.array or 1: factor that multiplies the propagator.
    """
    if not kappa:
        return 1.0
    k_cut = xp.min(xp.real(n)) * k0
    band = xp.abs(xp.abs(k_perp) - k_cut) < WPM_KAPPA_BAND * k_cut
    return xp.where(band, np.exp(-kappa * k0 * dz), 1.0)


def warn_WPM_power(power: NDArray, reference: float, tolerance: float, method: str) -> float:
    """Warns if the power of a WPM propagation grows: WPM is not valid there (B74).

    In a passive medium the power cannot grow along z. With WPM it grows in structures of high contrast
    narrower than a few wavelengths (a glass rod or waveguide in air), due to a spurious mode at their
    boundaries.

    Args:
        power (np.array): power at each plane (sum ``|u|^2`` for scalar fields, Poynting flux for vector fields).
        reference (float): incident power.
        tolerance (float): relative growth allowed.
        method (str): name of the method, for the message.

    Returns:
        float: relative growth max(power) / reference - 1.
    """
    if not reference > 0 or np.size(power) == 0:
        return 0.0
    growth = float(np.max(np.abs(power)) / reference - 1)
    if growth > tolerance:
        warnings.warn(
            f"{method}: the power grows {100 * growth:.0f}% along z, which is not physical. WPM is not valid "
            "in structures of high contrast narrower than a few wavelengths (e.g. a glass rod or waveguide in "
            "air), where a spurious mode grows at their boundaries. Use a lower contrast or a wider structure, "
            "or damp this mode with kappa (e.g. kappa=0.2), which also removes part of the light at high angles.",
            stacklevel=_stacklevel_outside_diffractio(),
        )
    return growth


WPM_SAMPLING_DZ_FRACTION = 10  # warning if dz > wavelength / (WPM_SAMPLING_DZ_FRACTION * delta_n)


def _neighbours(mask: NDArray) -> NDArray:
    """Points with a lateral neighbour in mask (all the axes but the first one), without wrapping the edges."""
    grown = np.zeros_like(mask)
    for axis in range(1, mask.ndim):
        size = mask.shape[axis]
        before = [slice(None)] * mask.ndim
        after = [slice(None)] * mask.ndim
        before[axis], after[axis] = slice(0, size - 1), slice(1, size)
        grown[tuple(before)] |= mask[tuple(after)]
        grown[tuple(after)] |= mask[tuple(before)]
    return grown


def warn_WPM_sampling(
    n: NDArray, wavelength: float, dz: float, axis_z: int, method: str, verbose: bool = False
) -> dict:
    """Warns when the step dz is too large for WPM (Brenner and Singer 1993, Eq. 11).

    WPM takes the refractive index constant in each step dz: an inclined or curved surface becomes a staircase
    of steps dz, and the phase of each step is wrong when dz is not small compared with wavelength / delta_n.
    In a staircase the edge of the jump moves laterally from one plane to the next: a point that jumps between
    the planes j and j+1 has a lateral neighbour that jumps between j+1 and j+2. delta_n is the largest jump of
    the real part of the refractive index at these points. Surfaces perpendicular to z (slabs, walls along z,
    thin masks of one plane) and structures that do not change along z have no staircase. With verbose, the
    sampling is printed also when dz is fine.

    Args:
        n (np.array): refractive index.
        wavelength (float): wavelength in vacuum.
        dz (float): step in z.
        axis_z (int): axis of n along z.
        method (str): name of the method, for the message.
        verbose (bool): if True, prints dz, delta_n and the recommended dz.

    Returns:
        dict: delta_n and the recommended dz, wavelength / (WPM_SAMPLING_DZ_FRACTION delta_n) (inf without
        inclined or curved surfaces).
    """
    n_real = np.moveaxis(np.real(np.asarray(n)), axis_z, 0)
    jumps = np.abs(np.diff(n_real, axis=0))  # (transitions between planes, lateral axes)
    changed = jumps > 1e-9
    new_next = changed[1:] & ~changed[:-1]  # jump in the next transition and not in this one
    new_previous = changed[:-1] & ~changed[1:]
    staircase = np.zeros_like(changed)
    staircase[:-1] |= changed[:-1] & _neighbours(new_next)
    staircase[1:] |= changed[1:] & _neighbours(new_previous)
    delta_n = float(np.where(staircase, jumps, 0).max()) if staircase.size else 0.0

    dz_max = wavelength / (WPM_SAMPLING_DZ_FRACTION * delta_n) if delta_n > 0 else np.inf
    if dz > 1.01 * dz_max:  # 1 %: a dz from np.linspace is not exact
        warnings.warn(
            f"{method}: dz = {dz:.3g} um is too large for the inclined or curved surfaces (jump of the refractive "
            f"index {delta_n:.3g}): WPM needs dz << wavelength / delta_n and the result may be wrong. "
            f"Use dz <= {dz_max:.3g} um (wavelength / ({WPM_SAMPLING_DZ_FRACTION} delta_n)).",
            stacklevel=_stacklevel_outside_diffractio(),
        )
    if verbose:
        if delta_n > 0:
            print(
                f"{method}: dz = {dz:.3g} um, delta_n = {delta_n:.3g} at inclined or curved surfaces, "
                f"recommended dz <= {dz_max:.3g} um"
            )
        else:
            print(f"{method}: dz = {dz:.3g} um, no inclined or curved surfaces")
    return {"delta_n": delta_n, "dz_max": dz_max}


def gray_levels(num_points: int, num_levels: int, level_min: float, level_max: float, kind: str) -> NDArray:
    """Profile of num_levels strips of the same width (they differ at most in one point), with levels equispaced
    between level_min and level_max, for the gray_scale masks.

    Args:
        num_points (int): number of points of the profile.
        num_levels (int): number of strips (1 <= num_levels <= num_points).
        level_min (float): first level.
        level_max (float): last level.
        kind (str): 'amplitude' (equispaced levels of ``|t|``) or 'intensity' (equispaced levels of ``|t|^2``).

    Returns:
        np.array: complex profile.
    """
    if kind not in ("amplitude", "intensity"):
        raise ValueError(f"kind must be 'amplitude' or 'intensity', not {kind!r}")
    if not 1 <= num_levels <= num_points:
        raise ValueError(f"num_levels must be between 1 and the number of points ({num_points}), not {num_levels}")

    levels = np.linspace(level_min, level_max, num_levels)
    if kind == "intensity":
        levels = np.sqrt(levels)
    # integer borders of the strips: equal widths when num_points is a multiple of num_levels
    borders = np.round(np.linspace(0, num_points, num_levels + 1)).astype(int)
    profile = np.zeros(num_points, dtype=complex)
    for i in range(num_levels):
        profile[borders[i] : borders[i + 1]] = levels[i]
    return profile


def absorbing_edges_option(absorbing_edges, has_edges=None):
    """absorbing_edges of BPM, WPM, FPWPM and BWPM; has_edges is its old name, deprecated (removed in 2.2).

    Args:
        absorbing_edges (bool, float or array): value given with the new name.
        has_edges (bool, float, array or None): value given with the old name; None if it was not used.

    Returns:
        the value to use.
    """
    if has_edges is None:
        return absorbing_edges
    warnings.warn(
        "has_edges is deprecated and will be removed in diffractio 2.2: use absorbing_edges",
        DeprecationWarning,
        stacklevel=3,
    )
    return has_edges


# absorbing_edges='outside': the window is extended by this factor ((factor - 1) / 2 at each side), and the
# absorbing mask falls in the added part, out of the window of the user. It may be changed before a propagation,
# diffractio.utils_math.OUTSIDE_FACTOR = 2: the cost grows as the factor (x the factor squared in XYZ). With 1.5
# the errors are < 1e-8 in usual windows (512 points, 50 um, up to ~30 degrees), but the mask (only ~1 um at the
# end of the added part) leaks in small windows (~1e-4 with 64 points and 20 um); there 2 gives < 1e-8.
OUTSIDE_FACTOR = 1.5


def outside_padding(num_points: int, factor: float | None = None) -> int:
    """Points added at each side of the window with absorbing_edges='outside'.

    Args:
        num_points (int): points of the window along one direction.
        factor (float | None): size of the extended window / size of the window. None: OUTSIDE_FACTOR, read
            at each call, so that it can be changed at run time.
    """
    if factor is None:
        factor = OUTSIDE_FACTOR
    if factor < 1:
        raise ValueError(f"OUTSIDE_FACTOR must be >= 1, not {factor}")
    return int(round((factor - 1) * num_points / 2))


def padded_coordinates(x: NDArray, pad: int) -> NDArray:
    """Coordinates x extended with pad points at each side, with the same step."""
    dx = x[1] - x[0]
    return np.concatenate((x[0] - dx * np.arange(pad, 0, -1), x, x[-1] + dx * np.arange(1, pad + 1)))


def _extend_last_axis(u: NDArray, pad: int) -> NDArray:
    """extend_field along the last axis."""
    if pad == 0:
        return u
    steps = np.arange(1, pad + 1)

    def side(edge, inner):
        # phase step between the two last points (1 where the field is zero)
        ratio = edge * np.conj(inner)
        modulus = np.abs(ratio)
        step = np.where(modulus > 0, ratio / np.where(modulus > 0, modulus, 1), 1)
        return edge[..., None] * step[..., None] ** steps

    left = side(u[..., 0], u[..., 1])[..., ::-1]
    right = side(u[..., -1], u[..., -2])
    return np.concatenate((left, u, right), axis=-1)


def extend_field(u: NDArray, pad) -> NDArray:
    """Continuation of a field out of its window, for absorbing_edges='outside': each added point has the amplitude
    of the edge and the phase continues with the slope of the two last points (a tilted plane wave is continued
    exactly; a field that is zero at the edge stays zero).

    Args:
        u (NDArray): field, (x) or (y, x).
        pad (int or tuple): points added at each side, int for (x) and (pad_y, pad_x) for (y, x).

    Returns:
        NDArray: extended field.
    """
    u = np.asarray(u, dtype=complex)
    if np.ndim(pad) == 0:
        return _extend_last_axis(u, int(pad))
    pad_y, pad_x = pad
    u = _extend_last_axis(u, int(pad_x))
    return _extend_last_axis(u.swapaxes(-1, -2), int(pad_y)).swapaxes(-1, -2)


def planes_with_edges(absorbing_edges, z: NDArray) -> NDArray:
    """For each plane z, 1 if the absorbing edges are applied there and 0 if not. The same in all the methods. B72

    Args:
        absorbing_edges (bool, float or array): True (all the planes), False (none), a number (the planes from this
            position z on) or an array with one value per plane.
        z (np.array): positions of the planes.

    Returns:
        np.array: 0 or 1 for each plane.
    """
    if isinstance(absorbing_edges, str):
        raise ValueError(
            f"absorbing_edges must be True, False, 'outside', a position z or an array, not {absorbing_edges!r}"
        )
    if absorbing_edges is False or absorbing_edges is None:
        return np.zeros(len(z))
    if absorbing_edges is True:
        return np.ones(len(z))
    if np.ndim(absorbing_edges) == 0:
        planes = np.zeros(len(z))
        iz, _, _ = nearest(np.asarray(z), absorbing_edges)
        planes[iz:] = 1
        return planes
    planes = np.asarray(absorbing_edges)
    if planes.size != len(z):
        raise ValueError(f"absorbing_edges has {planes.size} values, and there are {len(z)} planes z.")
    return planes


def uniform_step(z: NDArray, method: str) -> float:
    """Step dz of equispaced positions z. The methods that advance plane by plane (BPM, WPM, PWD) use one dz for
    all the planes: with other positions the result was wrong without any warning. B75

    Args:
        z (np.array): positions of the planes.
        method (str): name of the method, for the message.

    Returns:
        float: z[1] - z[0].
    """
    z = np.asarray(z)
    if z.size < 2:
        raise ValueError(f"{method}: at least two positions z are needed.")
    steps = np.diff(z)
    if not np.allclose(steps, steps[0], rtol=1e-6, atol=0):
        raise ValueError(
            f"{method}: the positions z must be equispaced (steps from {steps.min():.4g} to {steps.max():.4g}), "
            "since all the planes are computed with the same step dz. Use np.linspace."
        )
    return float(steps[0])


PWD_MIN_WAVES = 80  # plane waves kept by the band limit of PWD: with fewer, the error can be larger than 2 %


def PWD_quality(z: float, widths: list, steps: list, wavelength: float) -> float:
    """Quality of PWD with the band limited: larger than 1 is good, as in RS_quality.

    At a distance z the band limit keeps about ``4 L**2 / (wavelength z)`` plane waves, where L is the width of the
    window. The quality is this number divided by PWD_MIN_WAVES. Measured with slits and gaussian beams: with 100
    plane waves the error is lower than 2 %, and with 30 it can be 15 %.

    Args:
        z (float): distance.
        widths (list): width of the window in each axis.
        steps (list): sampling step of each axis.
        wavelength (float): wavelength in the medium.

    Returns:
        float: the lowest quality of the axes. Infinite if the limit does not remove any plane wave, as at z = 0.
    """
    quality = np.inf
    for width, step in zip(widths, steps):
        if abs(z) * wavelength > 2 * step * width:  # if not, all the plane waves of the sampling remain
            quality = min(quality, 4 * width**2 / (PWD_MIN_WAVES * wavelength * abs(z)))
    return float(quality)


def warn_PWD_quality(quality: float) -> None:
    """Warns if the distance of a PWD with the band limited is too long for the window (quality < 1, see PWD_quality)."""
    if quality < 1:
        warnings.warn(
            f"PWD: the distance is too long for this window (quality {quality:.2f} < 1) and the result may be wrong. "
            "Use RS or CZT, which are accurate at long distances, or a wider window.",
            stacklevel=_stacklevel_outside_diffractio(),
        )


def warn_RS_quality(quality: float, verbose: bool = False) -> None:
    """Warns if the sampling of a Rayleigh-Sommerfeld propagation is too coarse (quality < 1, see RS_quality). B62

    The warning is given also with verbose=False, since the result is wrong. With verbose=True and
    quality >= 1 it prints the quality.

    Args:
        quality (float): the lowest quality of the propagation (RS_quality).
        verbose (bool): if True, prints the quality when it is good.
    """
    if quality < 1 - 1e-6:  # at get_RS_minimum_z the quality is 1 but for the rounding
        warnings.warn(
            f"RS: the sampling is too coarse (quality {quality:.2f} < 1) and the result may be wrong. Use a "
            "smaller step dx, a smaller window or a larger distance z (see get_RS_minimum_z).",
            stacklevel=_stacklevel_outside_diffractio(),
        )
    elif verbose:
        print(f"Good result: factor {quality:2.2f}")


def warn_BPM_reference(n: NDArray, n_background: float, tolerance: float = 0.1) -> float:
    """Warns if most of the medium is far from the reference index of BPM (n_background).

    BPM is paraxial and uses only one refractive index in the diffraction step. With n_background = 1 in a medium
    of index 1.5, the light diffracts 1.5 times more than it should (B232).

    Args:
        n (np.array): refractive index, with the planes z along the first axis.
        n_background (float): reference index.
        tolerance (float): relative difference allowed.

    Returns:
        float: fraction of the planes that have more than half of their points far from the reference.
    """
    index = np.real(n).reshape(len(n), -1)
    reference = float(np.real(n_background))
    points_far = np.abs(index - reference) > tolerance * reference
    far = np.mean(points_far.mean(axis=1) > 0.5)
    if far > 0.5:
        warnings.warn(
            f"BPM: the diffraction is computed in a medium of index n_background = {reference:.3g}, but the refractive "
            f"index is between {index.min():.3g} and {index.max():.3g}: the angles and the focal distances will be "
            "wrong. Use n_background close to the mean refractive index, or WPM.",
            stacklevel=_stacklevel_outside_diffractio(),
        )
    return float(far)


def _stacklevel_outside_diffractio() -> int:
    """stacklevel for warnings.warn, called from this function's caller, that points to the first
    line outside the diffractio package (the user's code), whatever the decorators in between."""
    package = os.path.dirname(os.path.abspath(__file__))
    frame = sys._getframe(1)
    level = 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame = frame.f_back
        level += 1
    return level


def filter_edge_1D(x: NDArrayFloat, size: float = 1.1, exponent: float = 32):
    """Super-Gaussian function, 1 at the center and decreasing towards the borders. For propagation algorithms.

    Args:
        x (np.array): position
        size (float): related to relative position of x
        exponent (integer): related to shape of edges
    Returns:
        np.array: function for filtering
    """

    # num_x = len(x)
    x_center = (x[-1] + x[0]) / 2
    Dx = size * (x[-1] - x[0])
    return np.exp(-(np.abs(2 * (x - x_center) / Dx) ** np.abs(exponent)))


def filter_edge_2D(x: NDArrayFloat, y: NDArrayFloat, size: float = 1.1, exponent: float = 32):
    """Super-Gaussian function, 1 at the center and decreasing towards the borders. For propagation algorithms.

    Args:
        x (np.array): x position
        y (np.array): y position
        size (float): related to relative position of x and y
        exponent (integer): related to shape of edges
    Returns:
        np.array: function for filtering
    """

    x_center = (x[-1] + x[0]) / 2
    y_center = (y[-1] + y[0]) / 2
    Dx = size * (x[-1] - x[0])
    Dy = size * (y[-1] - y[0])

    X, Y = np.meshgrid(x, y)

    exp1 = np.exp(-(np.abs(2 * (X - x_center) / Dx) ** np.abs(exponent)))
    exp2 = np.exp(-(np.abs(2 * (Y - y_center) / Dy) ** np.abs(exponent)))

    return exp1 * exp2


def make_edge(self, edge_size, filter, new_field=False):
    """
    make_edge. We have a XY or XZ mask, and we want to make a mask with the edges of the original mask.
    The edges are defined by the convolution of the original mask with a filter. The filter is a mask (square, circle, or used defined)


    Args:
        edge_size (float): size of the edge
        filter (str or Scalar_mask_XY): filter to be used. It can be 'square', 'circle' or a user defined mask.
            - square: square filter
            - circle: circular filter
            - user defined: a mask defined by the user
        new_field (bool, optional): If True generates a new mask. Defaults to False.

    Returns:
        None or Scalar_mask_XY: Returns a new mask if new_field is True. Otherwise, it modifies the current mask.
    """

    mask_in = self.duplicate()
    mask_in.widen(radius=edge_size, new_field=False, mask=filter, binarize=True)
    mask = self - mask_in

    if new_field:
        return mask
    else:
        self.u = mask.u


def aspheric_sag(r: NDArrayFloat, c: float, Q: float = 0, a: tuple[float, ...] = ()) -> NDArrayFloat:
    """Sag of an aspheric surface, the standard equation:

        z(r) = c r^2 / (1 + sqrt(1 - (1 + Q) c^2 r^2)) + a2 r^4 + a3 r^6 + a4 r^8 + ...

    Args:
        r (NDArrayFloat): distance to the axis of the surface (x in XZ, sqrt(x^2 + y^2) in XYZ)
        c (float): curvature at the vertex, 1/R (0 for a plane)
        Q (float): conic constant (0 sphere, -1 paraboloid, < -1 hyperboloid, between -1 and 0 prolate ellipsoid,
            > 0 oblate ellipsoid)
        a (tuple[float, ...]): aspheric coefficients (a2, a3, a4, ...) of r^4, r^6, r^8, ...: any number of them

    Returns:
        NDArrayFloat: sag z(r). nan where the conic does not exist (1 - (1 + Q) c^2 r^2 < 0)

    Reference:
        ISO 10110-12 (Optics and photonics. Preparation of drawings for optical elements and systems. Part 12:
        Aspheric surfaces) and https://en.wikipedia.org/wiki/Aspheric_lens
    """
    r = np.asarray(r, dtype=float)
    with np.errstate(invalid="ignore"):
        sag = c * r**2 / (1 + np.sqrt(1 - (1 + Q) * c**2 * r**2))
    for i, a_i in enumerate(a):
        sag = sag + a_i * r ** (4 + 2 * i)
    return sag


def thick_lens(
    radii: tuple[float | None, float | None],
    thickness: float,
    refractive_index: complex | float,
    n0: float = 1.0,
    z0: float = 0.0,
) -> dict:
    """Cardinal points of a thick lens (paraxial) with spherical surfaces, in a medium of index n0:

        P1 = (n - n0) / R1,  P2 = (n0 - n) / R2,  P = P1 + P2 - d P1 P2 / n,  f = n0 / P

    The principal planes are at h1 = n0 d P2 / (n P) from the first vertex and h2 = -n0 d P1 / (n P) from the second.

    Args:
        radii (float | None, float | None): radii of curvature R1, R2 of the two surfaces, positive when the centre
            is after the vertex (None, 0 or inf for a plane).
        thickness (float): distance d between the vertices.
        refractive_index (complex | float): refractive index n of the lens (the real part is used).
        n0 (float): refractive index of the medium around the lens. Defaults to 1.
        z0 (float): position of the first vertex. Defaults to 0.

    Returns:
        dict: f (effective focal length), FFL and BFL (front and back focal lengths, distances from the vertices to
        the foci), z_V1, z_V2 (vertices), z_H1, z_H2 (principal planes) and z_F1, z_F2 (foci). Without power f, FFL,
        BFL and the foci are inf and the principal planes are at the vertices.

    Reference:
        https://en.wikipedia.org/wiki/Lens#Lensmaker's_equation and
        https://en.wikipedia.org/wiki/Cardinal_point_(optics)
    """
    n = np.real(refractive_index)
    n0 = np.real(n0)
    d = thickness

    def surface_power(R, n_before, n_after):
        if R is None or R == 0 or np.isinf(R):
            return 0.0
        return (n_after - n_before) / R

    P1 = surface_power(radii[0], n0, n)
    P2 = surface_power(radii[1], n, n0)
    power = P1 + P2 - d * P1 * P2 / n

    z_V1, z_V2 = z0, z0 + d
    if power == 0:
        return dict(
            f=np.inf, FFL=np.inf, BFL=np.inf, z_V1=z_V1, z_V2=z_V2, z_H1=z_V1, z_H2=z_V2, z_F1=-np.inf, z_F2=np.inf
        )

    f = n0 / power
    z_H1 = z_V1 + n0 * d * P2 / (n * power)
    z_H2 = z_V2 - n0 * d * P1 / (n * power)
    z_F1, z_F2 = z_H1 - f, z_H2 + f
    return dict(f=f, FFL=z_V1 - z_F1, BFL=z_F2 - z_V2, z_V1=z_V1, z_V2=z_V2, z_H1=z_H1, z_H2=z_H2, z_F1=z_F1, z_F2=z_F2)


def thick_lens_focal(
    c: tuple[float, float], thickness: float, refractive_index: complex | float | str, n0: float = 1.0
) -> float:
    """Focal length of a thick lens (paraxial), from the curvatures of its two surfaces. See thick_lens.

    Args:
        c (float, float): curvatures 1/R of the two surfaces (0 for a plane).
        thickness (float): distance d between the vertices.
        refractive_index (complex | float | str): refractive index n of the lens (the real part is used). A str is
            a gradient index n(x, z): the paraxial focal length is not defined and nan is returned.
        n0 (float): refractive index of the medium around the lens. Defaults to 1.

    Returns:
        float: focal length f (inf if the lens has no power).

    Reference:
        https://en.wikipedia.org/wiki/Focal_length
    """
    if isinstance(refractive_index, str):
        return np.nan
    radii = tuple(None if ci == 0 else 1 / ci for ci in c)
    return thick_lens(radii, thickness, refractive_index, n0=n0)["f"]
