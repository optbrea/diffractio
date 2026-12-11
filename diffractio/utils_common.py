# !/usr/bin/env python3


# ----------------------------------------------------------------------
# Name:        utils_common.py
# Purpose:     Common utility functions for various operations
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2017
# Licence:     GPLv3
# ----------------------------------------------------------------------

"""Common functions to classes"""
# flake8: noqa

import copy
import importlib
import datetime
import multiprocessing
import os
import sys
import warnings
from typing import get_args
import numpy as np
import psutil
from scipy.constants import epsilon_0, mu_0
from scipy.io import loadmat, savemat
from scipy.ndimage import center_of_mass

from .config import bool_raise_exception, Options_add, Options_sub, Options_rmul, get_scalar_options, get_vector_options


def warn_user(message: str, category=UserWarning):
    """warnings.warn pointing to the first line outside diffractio (the code of the user), as
    skip_file_prefixes does in Python >= 3.12.
    """
    folder = os.path.dirname(os.path.abspath(__file__))
    level, frame = 2, sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(folder):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


def import_optional(module: str, extra: str):
    """Imports an optional package when a function needs it, not when diffractio is imported.

    Args:
        module (str): name of the module, e.g. 'pyvista'.
        extra (str): optional group of diffractio that installs it, e.g. '3d'.

    Returns:
        module: the imported module.

    Raises:
        ImportError: with the pip command that installs it.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"{module} is needed by this function: pip install 'diffractio[{extra}]'") from error


def is_empty(value, zero: bool = False) -> bool:
    """True if value is None, "" or an empty list or tuple (and 0 if zero=True).

    It replaces ``value in (None, "", [])``, which fails when value is a numpy number or array
    (numpy >= 2 raises ValueError when comparing them with []).

    Args:
        value: value to check.
        zero (bool): if True, 0 is also considered empty.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    if zero and np.ndim(value) == 0 and value == 0:
        return True
    return False


def check_none(*variables, raise_exception=bool_raise_exception):
    def decorator(func):
        def wrapper(self, *args, **kwargs):
            for variable in variables:
                if getattr(self, variable) is None:
                    if raise_exception:
                        raise ValueError(f"{variable} is None")
                    else:
                        print(f"{variable} is None")
                    return  # Return immediately, do not execute the method
            return func(self, *args, **kwargs)

        return wrapper

    return decorator


def vector_to_scalar_fields(cls, data):
    """Converts the matrices returned by get_vector into scalar fields of the same frame.

    Each matrix with the shape of Ex becomes a Scalar_field_X, _Z, _XY, _XZ or _XYZ
    (a copy, with the same axes, wavelength and n_background). Tuples keep their structure;
    None and values with other shapes are returned as they are.

    Args:
        cls: vector field (Vector_field_X, _Z, _XY, _XZ, _XYZ, or their masks and sources).
        data: result of get_vector.

    Returns:
        The same structure as data, with scalar fields instead of matrices.
    """
    if isinstance(data, (tuple, list)):
        return tuple(vector_to_scalar_fields(cls, item) for item in data)

    if not (isinstance(data, np.ndarray) and data.shape == np.shape(cls.Ex)):
        return data

    from .diffractio import Diffractio

    frame = type(cls).__name__.split("_")[-1]
    axes = {axis: getattr(cls, axis) for axis in frame.lower()}
    field = Diffractio(
        "scalar", "field", **axes, wavelength=cls.wavelength, n_background=getattr(cls, "n_background", 1.0)
    )
    field.u = np.array(data, dtype=complex)

    # refractive index and borders, so that draw(draw_borders=True) works in XZ and XYZ
    for name in ("n", "borders"):
        value = getattr(cls, name, None)
        if value is not None and hasattr(field, name):
            setattr(field, name, copy.deepcopy(value))
    return field


@check_none("Ex", "Ey", "Ez", raise_exception=bool_raise_exception)
def get_vector(cls, kind: get_vector_options, mode="modulus", **kwargs):
    """Takes the vector field and divide in Scalar_field_X.

    Args:
        kind (str): 'fields', 'intensity', 'intensities', 'phases', 'poynting_vector', 'poynting_vector_averaged',
        'poynting_total', 'energy_density', 'irradiance', 'stokes', 'params_ellipse', 'directions'

    Returns:
        The matrices of the kind requested. 'E' and 'H': (Ex, Ey, Ez) and (Hx, Hy, Hz).
        'fields' and 'EH': ((Ex, Ey, Ez), (Hx, Hy, Hz)), with None instead of H if H has not been computed.
    """

    has_H = all(getattr(cls, name, None) is not None for name in ("Hx", "Hy", "Hz"))

    if kind == "E":
        return cls.Ex, cls.Ey, cls.Ez

    if kind == "H":
        if not has_H:
            raise ValueError("The magnetic field H has not been computed for this field.")
        return cls.Hx, cls.Hy, cls.Hz

    if kind == "EH" or kind == "fields":
        H = (cls.Hx, cls.Hy, cls.Hz) if has_H else None
        return (cls.Ex, cls.Ey, cls.Ez), H

    elif kind == "intensity":
        intensity = np.abs(cls.Ex) ** 2 + np.abs(cls.Ey) ** 2 + np.abs(cls.Ez) ** 2
        return intensity

    elif kind == "intensities":
        intensity_x = np.abs(cls.Ex) ** 2
        intensity_y = np.abs(cls.Ey) ** 2
        intensity_z = np.abs(cls.Ez) ** 2
        return intensity_x, intensity_y, intensity_z

    elif kind == "phases":
        phase_x = np.angle(cls.Ex)
        phase_y = np.angle(cls.Ey)
        phase_z = np.angle(cls.Ez)
        return phase_x, phase_y, phase_z

    elif kind == "poynting_vector":
        # instantaneous Poynting vector at t = 0: Re(E) x Re(H) (B78)
        Ex, Ey, Ez = np.real(cls.Ex), np.real(cls.Ey), np.real(cls.Ez)
        Hx, Hy, Hz = np.real(cls.Hx), np.real(cls.Hy), np.real(cls.Hz)
        Sx = Ey * Hz - Ez * Hy
        Sy = Ez * Hx - Ex * Hz
        Sz = Ex * Hy - Ey * Hx
        return Sx, Sy, Sz

    elif kind == "poynting_vector_averaged":
        # time average of the Poynting vector: <S> = 1/2 Re(E x H*) (B77)
        Sx = 0.5 * np.real(cls.Ey * cls.Hz.conjugate() - cls.Ez * cls.Hy.conjugate()).squeeze()
        Sy = 0.5 * np.real(cls.Ez * cls.Hx.conjugate() - cls.Ex * cls.Hz.conjugate()).squeeze()
        Sz = 0.5 * np.real(cls.Ex * cls.Hy.conjugate() - cls.Ey * cls.Hx.conjugate()).squeeze()
        return Sx, Sy, Sz

    elif kind == "poynting_total":
        Sx, Sy, Sz = cls.get("poynting_vector_averaged")

        S_total = np.sqrt(np.abs(Sx) ** 2 + np.abs(Sy) ** 2 + np.abs(Sz) ** 2)
        return S_total

    elif kind == "energy_density":
        # time average of the energy density (SI): <u> = 1/4 (eps0 Re(n^2) |E|^2 + mu0 |H|^2) (B76, B81)
        E2 = np.abs(cls.Ex) ** 2 + np.abs(cls.Ey) ** 2 + np.abs(cls.Ez) ** 2
        H2 = np.abs(cls.Hx) ** 2 + np.abs(cls.Hy) ** 2 + np.abs(cls.Hz) ** 2
        epsilon = epsilon_0 * np.real(cls.n**2)
        return 0.25 * (epsilon * E2 + mu_0 * H2)

    elif kind == "irradiance":
        Sx, Sy, Sz = cls.get("poynting_vector_averaged")

        if isinstance(mode, str) and mode == "modulus":
            irradiance = np.sqrt(Sx**2 + Sy**2 + Sz**2)

        elif isinstance(mode, str) and mode == "Sz":
            irradiance = Sz

        elif isinstance(mode, (list, tuple, np.ndarray)):
            mode = np.array(mode)
            mode = mode / np.linalg.norm(mode)
            irradiance = mode[0] * Sx + mode[1] * Sy + mode[2] * Sz
        else:
            raise ValueError(f"irradiance: mode must be 'modulus', 'Sz' or a direction (3 values), not {mode!r}")
        return irradiance

    elif kind == "stokes":
        # S0, S1, S2, S3
        S0 = np.abs(cls.Ex) ** 2 + np.abs(cls.Ey) ** 2
        S1 = np.abs(cls.Ex) ** 2 - np.abs(cls.Ey) ** 2
        S2 = 2 * np.real(cls.Ex * np.conjugate(cls.Ey))
        S3 = 2 * np.imag(cls.Ex * np.conjugate(cls.Ey))
        return S0, S1, S2, S3

    elif kind == "params_ellipse":
        # A, B, theta, h
        S0, S1, S2, S3 = cls.get("stokes")
        Ip = np.sqrt(S1**2 + S2**2 + S3**2)
        L = S1 + 1.0j * S2

        A = np.real(np.sqrt(0.5 * (Ip + np.abs(L))))
        B = np.real(np.sqrt(0.5 * (Ip - np.abs(L))))
        theta = 0.5 * np.angle(L)
        h = np.sign(S3)
        return A, B, theta, h

    elif kind == "directions":
        Sx, Sy, Sz = cls.get("poynting_vector_averaged")
        direction = np.arctan2(Sx, Sz)
        return direction

    else:
        raise ValueError(f"get: kind {kind!r} does not exist. Use one of {get_args(get_vector_options)}")


def get_scalar(cls, kind: get_scalar_options):
    """Get parameters from Scalar field

    Args:
        kind (str): 'intensity', 'phase', 'field'

    Returns:
        matrices with required values
    """

    if kind == "intensity":
        intensity = np.abs(cls.u) ** 2
        return intensity

    elif kind == "phase":
        phase = np.angle(cls.u)
        return phase

    if kind == "field":
        intensity = np.abs(cls.u) ** 2
        phase = np.angle(cls.u)
        return intensity, phase


# axis of each coordinate in the arrays u (and n) of each scalar frame
_OVERSAMPLING_AXES = {
    "X": {"x": 0},
    "Z": {"z": 0},
    "XY": {"x": 1, "y": 0},
    "XZ": {"x": 1, "z": 0},
    "XYZ": {"x": 1, "y": 0, "z": 2},
}


def oversampling(cls, factor_rate: int | tuple = 2):
    """Divides every pixel into smaller subpixels with the same value (in place).

    Each pixel of size dx is divided into `factor` subpixels of size dx/factor,
    centred inside the original pixel. Then the pixel structure (for example of
    an SLM) is kept exactly, and the centre of the region does not move. The
    arrays u (and n, when it exists) are repeated along each axis.

    Args:
        cls: scalar field, mask or source (X, Z, XY, XZ or XYZ frame).
        factor_rate (int | tuple): integer factor for all the axes, or one
            integer per axis, in the order of the frame name: (fx,), (fx, fy),
            (fx, fz) or (fx, fy, fz). Defaults to 2.

    Returns:
        cls, modified.

    Raises:
        ValueError: if a factor is not a positive integer, or the tuple does
            not have one factor per axis.
    """
    frame = cls.type.split("_")[-1]
    axes = _OVERSAMPLING_AXES[frame]
    names = list(axes)

    if not isinstance(factor_rate, (tuple, list)):
        factor_rate = (factor_rate,) * len(names)
    if len(factor_rate) != len(names):
        raise ValueError(
            f"factor_rate needs {len(names)} values for frame {frame}, one per axis {tuple(names)}: {factor_rate}"
        )
    for factor in factor_rate:
        if isinstance(factor, (bool, np.bool_)) or not isinstance(factor, (int, np.integer)) or factor < 1:
            raise ValueError(f"factor_rate must be positive integers: {factor_rate}")

    for name, factor in zip(names, factor_rate):
        values = getattr(cls, name)
        step = values[1] - values[0] if len(values) > 1 else 0.0
        offsets = (np.arange(factor) - (factor - 1) / 2) * step / factor
        setattr(cls, name, (values[:, None] + offsets[None, :]).ravel())

        for array_name in ("u", "n"):
            array = getattr(cls, array_name, None)
            if isinstance(array, np.ndarray) and array.ndim == len(names):
                setattr(cls, array_name, array.repeat(factor, axis=axes[name]))

    if frame == "XY" and getattr(cls, "X", None) is not None:
        cls.X, cls.Y = np.meshgrid(cls.x, cls.y)
    elif frame == "XZ" and getattr(cls, "X", None) is not None:
        cls.X, cls.Z = np.meshgrid(cls.x, cls.z)
    elif frame == "XYZ" and getattr(cls, "X", None) is not None:
        cls.X, cls.Y, cls.Z = np.meshgrid(cls.x, cls.y, cls.z)

    return cls


def add(self, other, kind: Options_add = "source"):
    """adds two fields. For example two light sources or two masks. The fields are added as complex numbers and then normalized so that the maximum amplitude is 1.

    Args:
        other (Other field): 2nd field to add
        kind (str): instruction how to add the fields: ['source', 'mask', 'refractive_index', 'phases', 'no_overlap', 'distances'].
            - 'source': adds the fields as they are
            - 'mask': adds the fields as complex numbers and then normalizes so that the maximum amplitude is 1.
            - 'phases': adds the phases and then normalizes so that the maximum amplitude is 1.
            - 'np_overlap': adds the fields as they are. If the sum of the amplitudes is greater than 1, an error is produced
            - 'distances': adds the fields as they are. If the fields overlap, the field with the smallest distance is kept.

    Returns:
        sum of the two fields.
    """

    from diffractio.scalar_sources_X import Scalar_source_X
    from diffractio.scalar_sources_XY import Scalar_source_XY
    from diffractio.scalar_masks_X import Scalar_mask_X
    from diffractio.scalar_masks_XY import Scalar_mask_XY
    from diffractio.scalar_fields_XZ import Scalar_field_XZ
    from diffractio.scalar_fields_XY import Scalar_field_XY
    from diffractio.scalar_masks_XZ import Scalar_mask_XZ
    from diffractio.scalar_fields_Z import Scalar_field_Z
    from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
    from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ

    if isinstance(self, Scalar_mask_XY):
        t = Scalar_mask_XY(self.x, self.y, self.wavelength)
    elif isinstance(self, Scalar_source_XY):
        t = Scalar_source_XY(self.x, self.y, self.wavelength)
    elif isinstance(self, Scalar_mask_X):
        t = Scalar_mask_X(self.x, self.wavelength)
    elif isinstance(self, Scalar_source_X):
        t = Scalar_source_X(self.x, self.wavelength)
    elif isinstance(self, Scalar_mask_XZ):
        t = Scalar_mask_XZ(self.x, self.z, self.wavelength)
    elif isinstance(self, Scalar_field_XZ):
        t = Scalar_field_XZ(self.x, self.z, self.wavelength)
    elif isinstance(self, Scalar_field_Z):
        t = Scalar_field_Z(self.z, self.wavelength)
    elif isinstance(self, Scalar_field_XYZ):
        t = Scalar_field_XYZ(self.x, self.y, self.z, self.wavelength)
    elif isinstance(self, Scalar_mask_XYZ):
        t = Scalar_mask_XYZ(self.x, self.y, self.z, self.wavelength)
    elif isinstance(self, Scalar_field_XY):
        t = Scalar_field_XY(self.x, self.y, self.wavelength)

    if kind == "source":
        if isinstance(other, tuple):
            t.u = self.u
            for o in other:
                t.u += o.u
        else:
            t.u = self.u + other.u

    elif kind == "mask":
        t1 = np.abs(self.u)
        f1 = np.angle(self.u)
        if isinstance(other, tuple):
            t.u = self.u.astype(np.complex128)
            for o in other:
                t2 = np.abs(o.u)
                f2 = np.angle(o.u)
                t.u += o.u
                i_change = t1 + t2 > 1
                t.u[i_change] = np.exp(1j * f1[i_change]) + np.exp(1j * f2[i_change])
                t.u[i_change] = t.u[i_change] / np.abs(t.u[i_change])
        else:
            t2 = np.abs(other.u)
            f2 = np.angle(other.u)

            t.u = (self.u + other.u).astype(np.complex128)
            i_change = t1 + t2 > 1
            t.u[i_change] = np.exp(1j * f1[i_change]) + np.exp(1j * f2[i_change])
            t.u[i_change] = t.u[i_change] / np.abs(t.u[i_change])

    elif kind == "phases":
        t1 = np.abs(self.u)
        f1 = np.angle(self.u)

        if isinstance(other, tuple):
            t.u = self.u
            for o in other:
                t2 = np.abs(o.u)
                f2 = np.angle(o.u)
                t.u += o.u
                t.u = t1 * np.exp(1j * (f1 + f2))
        else:
            t2 = np.abs(other.u)
            f2 = np.angle(other.u)

            ts = t1 + t2
            ts[ts > 0] = 1.0
            t.u = ts * np.exp(1j * (f1 + f2))

    elif kind == "no_overlap":
        if isinstance(other, tuple):
            t.u = self.u
            for i, o in enumerate(other):
                i_pos1 = np.abs(t.u) > 0
                i_pos2 = np.abs(o.u) > 0
                print((i_pos1 * i_pos2).sum())
                if (i_pos1 & i_pos2).any():
                    raise ValueError("The field {i} overlap with a previous one")
                t.u += o.u
        else:
            t1 = np.abs(self.u)
            t2 = np.abs(other.u)
            i_pos1 = t1 > 0
            i_pos2 = t2 > 0
            if (i_pos1 & i_pos2).any():
                raise ValueError("The two fields overlap")

    elif kind == "refractive_index":
        if isinstance(other, tuple):
            t.n = self.n
            for o in other:
                t.n += o.n - o.n_background
        else:
            t.n = self.n + other.n - other.n_background

    elif kind == "distances":
        # todo: with simultaneous control of distances, not with for loop.
        if isinstance(other, tuple):
            pass

            """t.u = self.u

            for o in other:
                t.u = t.u + o.u
                com3 = center_of_mass(np.abs(t.u)>0)
                com4 = center_of_mass(np.abs(o.u)>0)
                
                t_max =  np.abs(t.u)>0
                o_max =  np.abs(o.u)>0
                overlap = t_max * o_max
                
                x3_center = t.x[int(com3[0])]
                x4_center = o.x[int(com4[0])]
                
                dist_t = np.abs(t.x-x3_center) * (np.abs(t.u)>0)
                dist_o = np.abs(o.x-x4_center) * (np.abs(o.u)>0)

                t.u = t.u+o.u
                i_menor = dist_t<dist_o
                i_mayor = dist_t>=dist_o

                t.u[i_menor*overlap] = t.u[i_menor*overlap]
                t.u[i_mayor*overlap] = o.u[i_mayor*overlap]"""
        else:  # only for 1D
            print("not valid for 2D")
            t.u = self.u + other.u
            com3 = center_of_mass(np.abs(self.u) > 0)
            com4 = center_of_mass(np.abs(other.u) > 0)

            self_max = np.abs(self.u) > 0
            other_max = np.abs(other.u) > 0
            overlap = self_max * other_max

            x3_center = self.x[int(com3[0])]
            x4_center = other.x[int(com4[0])]

            dist_self = np.abs(self.x - x3_center) * (np.abs(self.u) > 0)
            dist_other = np.abs(other.x - x4_center) * (np.abs(other.u) > 0)

            t.u = self.u + other.u
            i_menor = dist_self < dist_other
            i_mayor = dist_self >= dist_other

            t.u[i_menor * overlap] = self.u[i_menor * overlap]
            t.u[i_mayor * overlap] = other.u[i_mayor * overlap]

    return t


def sub(self, other, kind: Options_sub = "source"):
    """subtracts two fields. For example two light sources or two masks. The fields are added as complex numbers and then normalized so that the maximum amplitude is 1.

    Args:
        other (Other field): 2nd field to add
        kind (str): instruction how to add the fields: ['source', 'mask', 'phases', 'no_overlap', 'refractive_index'].
            - 'source': adds the fields as they are
            - 'mask': adds the fields as complex numbers and then normalizes so that the maximum amplitude is 1.
            - 'phases': adds the phases and then normalizes so that the maximum amplitude is 1.
            - 'np_overlap': adds the fields as they are. If the sum of the amplitudes is greater than 1, an error is produced

    Returns:
        Subtraction of the two fields.
    """

    from diffractio.scalar_sources_X import Scalar_source_X
    from diffractio.scalar_sources_XY import Scalar_source_XY
    from diffractio.scalar_masks_X import Scalar_mask_X
    from diffractio.scalar_masks_XY import Scalar_mask_XY
    from diffractio.scalar_fields_XZ import Scalar_field_XZ
    from diffractio.scalar_masks_XZ import Scalar_mask_XZ
    from diffractio.scalar_fields_Z import Scalar_field_Z
    from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
    from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ

    if isinstance(self, Scalar_mask_XY):
        t = Scalar_mask_XY(self.x, self.y, self.wavelength)
    elif isinstance(self, Scalar_source_XY):
        t = Scalar_source_XY(self.x, self.y, self.wavelength)
    elif isinstance(self, Scalar_mask_X):
        t = Scalar_mask_X(self.x, self.wavelength)
    elif isinstance(self, Scalar_source_X):
        t = Scalar_source_X(self.x, self.wavelength)
    elif isinstance(self, Scalar_field_XZ):
        t = Scalar_field_XZ(self.x, self.z, self.wavelength)
    elif isinstance(self, Scalar_field_Z):
        t = Scalar_field_Z(self.z, self.wavelength)
    elif isinstance(self, Scalar_mask_XY):
        t = Scalar_mask_XY(self.x, self.y, self.wavelength)
    elif isinstance(self, Scalar_mask_XZ):
        t = Scalar_mask_XZ(self.x, self.z, self.wavelength)
    elif isinstance(self, Scalar_field_XYZ):
        t = Scalar_field_XYZ(self.x, self.y, self.z, self.wavelength)
    elif isinstance(self, Scalar_mask_XYZ):
        t = Scalar_mask_XYZ(self.x, self.y, self.z, self.wavelength)

    if kind == "source":
        if isinstance(other, tuple):
            t.u = self.u
            for o in other:
                t.u -= o.u
        else:
            t.u = self.u - other.u

    elif kind == "mask":
        t1 = np.abs(self.u)
        f1 = np.angle(self.u)
        if isinstance(other, tuple):
            t.u = self.u
            for o in other:
                t2 = np.abs(o.u)
                f2 = np.angle(o.u)
                t.u = t.u - o.u
                i_change = t1 - t2 < 0
                t.u[i_change] = (np.exp(1j * f1[i_change]) - np.exp(1j * f2[i_change])).astype(np.complex128)
                t.u[i_change] = t.u[i_change] / np.abs(t.u[i_change])
        else:
            t2 = np.abs(other.n)
            f2 = np.angle(other.n)

            t.n = self.n - other.n
            i_change = t1 - t2 < 0
            t.n[i_change] = np.exp(1j * f1[i_change]) - np.exp(1j * f2[i_change])
            t.n[i_change] = t.n[i_change] / np.abs(t.n[i_change])

    elif kind == "phases":
        t1 = np.abs(self.u)
        f1 = np.angle(self.u)

        if isinstance(other, tuple):
            t.u = self.u
            for o in other:
                t2 = np.abs(o.u)
                f2 = np.angle(o.u)
                t.u -= o.u
                t.u = t1 * np.exp(1j * (f1 - f2))
        else:
            t2 = np.abs(other.u)
            f2 = np.angle(other.u)

            ts = t1 - t2
            ts[ts < 0] = 0.0
            t.u = ts * np.exp(1j * (f1 - f2))

    elif kind == "no_overlap":
        if isinstance(other, tuple):
            t.u = self.u
            for i, o in enumerate(other):
                i_pos1 = np.abs(t.u) > 0
                i_pos2 = np.abs(o.u) > 0
                if (i_pos1 & i_pos2).any():
                    raise ValueError("The field {i} overlap with a previous one")
                t.u -= o.u
        else:
            t1 = np.abs(self.u)
            t2 = np.abs(other.u)
            i_pos1 = t1 > 0
            i_pos2 = t2 > 0
            if (i_pos1 & i_pos2).any():
                raise ValueError("The two fields overlap")

    elif kind == "refractive_index":
        if isinstance(other, tuple):
            t.n = self.n
            for o in other:
                t.n -= o.n - o.n_background
        else:
            t.n = self.n - (other.n - other.n_background)

    return t


def rmul(cls, number: float | complex | int, kind: Options_rmul = "intensity"):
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

    from diffractio.scalar_sources_X import Scalar_source_X
    from diffractio.scalar_sources_XY import Scalar_source_XY
    from diffractio.scalar_masks_X import Scalar_mask_X
    from diffractio.scalar_masks_XY import Scalar_mask_XY
    from diffractio.scalar_fields_XZ import Scalar_field_XZ
    from diffractio.scalar_fields_XY import Scalar_field_XY
    from diffractio.scalar_masks_XZ import Scalar_mask_XZ
    from diffractio.scalar_fields_Z import Scalar_field_Z
    from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
    from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ

    if isinstance(cls, Scalar_mask_XY):
        t = Scalar_mask_XY(cls.x, cls.y, cls.wavelength)
    elif isinstance(cls, Scalar_source_XY):
        t = Scalar_source_XY(cls.x, cls.y, cls.wavelength)
    elif isinstance(cls, Scalar_mask_X):
        t = Scalar_mask_X(cls.x, cls.wavelength)
    elif isinstance(cls, Scalar_source_X):
        t = Scalar_source_X(cls.x, cls.wavelength)
    elif isinstance(cls, Scalar_mask_XZ):
        t = Scalar_mask_XZ(cls.x, cls.z, cls.wavelength)
    elif isinstance(cls, Scalar_field_XZ):
        t = Scalar_field_XZ(cls.x, cls.z, cls.wavelength)
    elif isinstance(cls, Scalar_field_Z):
        t = Scalar_field_Z(cls.z, cls.wavelength)
    elif isinstance(cls, Scalar_field_XYZ):
        t = Scalar_field_XYZ(cls.x, cls.y, cls.z, cls.wavelength)
    elif isinstance(cls, Scalar_mask_XYZ):
        t = Scalar_mask_XYZ(cls.x, cls.y, cls.z, cls.wavelength)
    elif isinstance(cls, Scalar_field_XY):
        t = Scalar_field_XY(cls.x, cls.y, cls.wavelength)

    if kind == "intensity":
        t.u = cls.u * np.sqrt(number)

    elif kind == "amplitude":
        t.u = cls.u * number

    elif kind == "phase":
        ampltiude = np.abs(cls.u)
        phase = np.angle(cls.u)
        t.u = ampltiude * np.exp(1j * number * phase)

    return t


def computer_parameters(verbose: bool = False) -> tuple[int, float, float, float]:
    """Determine several computer Args:
        - number of processors
        - available memory
        - total memory
        - max frequency

    Args:
        verbose (bool): If True prints data

    Returns:
        num_max_processors (int): number of processors
        info_memory (int) : Gbytes
        memory_available (int): % available memory
        freq_max (int): Maximum frequency (GHz)
    """

    freq_max = psutil.cpu_freq()
    info_memory = psutil.virtual_memory()[0] / 1024**3
    memory_available = psutil.virtual_memory().available * 100 / psutil.virtual_memory().total

    num_max_processors = multiprocessing.cpu_count()

    if verbose:
        print("number of processors: {}".format(num_max_processors))
        print("total memory        : {:1.1f} Gb".format(info_memory))
        print("available memory    : {:1.0f} %".format(memory_available))
        print("max frequency       : {:1.0f} GHz".format(freq_max[2]))

    return num_max_processors, info_memory, memory_available, freq_max[2]


def clear_all():
    """clear all variables"""
    all = [var for var in globals() if var[0] != "_"]
    for var in all:
        del globals()[var]


def several_propagations(source, masks, distances: tuple[float]):
    """performs RS propagation through several masks

    Args:
        source (Scalar_source_XY): illumination
        masks (tuple): list with several (Scalar_masks_XY)
        distances (tuple): list with seera distances


    Returns:
        Scalar_field_XY: u0 field at the last plane given by distances
        Scalar_field_XY: u1 field just at the plane of the last mask
    """

    u0 = source

    for mask, distance in zip(masks, distances):
        u1 = u0 * mask
        u0 = u1.RS(z=distance)

    return u0, u1  # en el último plano y justo despues


def get_date():
    """gets current date and hour.

    Returns:
        (str): date in text
    """
    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d_%H_%M_%S")
    return date


def save_data_common(cls, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
    """Common save data function to be used in all the modules.
    The methods included are: npz, matlab

    Args:
        filename(str): filename
        add_name = (str): suffix to the name, if 'date' includes a date
        description(str): text to be stored in the dictionary to save.
        verbose(bool): If verbose prints filename.

    Returns:
        (str): filename. If False, file could not be saved.
    """

    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d_%H_%M_%S")

    if add_name == "date":
        add_name = "_" + date
    extension = filename.split(".")[-1]
    file = filename.split(".")[0]
    final_filename = file + add_name + "." + extension

    if verbose:
        print(final_filename)

    cls.__dict__["date"] = date
    cls.__dict__["description"] = description

    if extension == "npz":
        np.savez_compressed(file=final_filename, dict=cls.__dict__)

    elif extension == "mat":
        savemat(final_filename, cls.__dict__)

    return final_filename


def load_data_common(cls, filename: str, verbose: bool = False):
    """Common load data function to be used in all the modules.
        The methods included are: npz, matlab

    Args:
        cls(class): class X, XY, XZ, XYZ, etc..
        filename(str): filename
        verbose(bool): If True prints data
    """

    def print_data_dict(dict0: dict):
        for k, v in dict0.items():
            print("{:12} = {}".format(k, v))
        print("\nnumber of data = {}".format(len(dict0["x"])))

    extension = filename.split(".")[-1]

    try:
        if extension in ("npy", "npz"):
            npzfile = np.load(filename, allow_pickle=True)
            dict0 = npzfile["dict"].tolist()

        elif extension == "mat":
            dict0 = loadmat(file_name=filename, mdict=cls.__dict__)

        else:
            print("extension not supported")

        if verbose is True:
            print(dict0.keys())

        if dict0 is not None:
            if isinstance(dict0, dict):
                cls.__dict__ = dict0
            else:
                raise Exception("no dictionary in load_data")

        return dict0

    except IOError:
        print("could not open {}".format(filename))
        return None

    # with h5py.File('file.h5', 'r', libver='latest') as f:
    #     x_read = f['dict']['X'][:]  # [:] syntax extracts numpy array into memory
    #     y_read = f['dict']['Y'][:]


def print_axis_info(cls, axis: str):
    """Prints info about axis

    Args:
        cls(class): class of the modulus.
        axis(): axis x, y, z... etc.
    """

    x0 = eval("cls.{}[0]".format(axis))
    x1 = eval("cls.{}[-1]".format(axis))
    length = x1 - x0
    Dx = eval("cls.{}[1]-cls.{}[0]".format(axis, axis))
    axis_info = dict(axis=axis, min=x0, max=x1, length=length, Dx=Dx)
    print("   axis={axis}: min={min}, max={max}, length={length}, Dx={Dx}".format(**axis_info))


def date_in_name(filename: str) -> str:
    """introduces a date in the filename.

    Args:
        filename(str): filename

    Returns:
        (str): filename with current date
    """
    divided = filename.split(".")
    extension = divided[-1]
    rest = divided[0:-1]
    initial_name = ".".join(rest)
    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d_%H_%M_%S_%f")
    filename_2 = "{}_{}.{}".format(initial_name, date, extension)
    return filename_2


def get_instance_size_MB(cls, verbose: bool = False) -> float:
    size = 0
    for key, value in cls.__dict__.items():
        size += sys.getsizeof(key)
        if isinstance(value, np.ndarray):
            size += value.nbytes
        else:
            size += sys.getsizeof(value)

    if verbose:
        if size < 1024:
            print("size = {} bytes".format(size))
        elif size < 1024**2:
            print("size = {:2.2f} Kbytes".format(size / 1024))
        elif size < 1024**3:
            print("size = {:2.2f} Mbytes".format(size / 1024**2))
        elif size < 1024**4:
            print("size = {:2.2f} Gbytes".format(size / 1024**3))
    return size / 1024**2
