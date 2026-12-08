# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        Diffractio.py
# Purpose:     Class for controlling the other modules.
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Init module to control the rest of the modules.


"""
# flake8: noqa

from typing import Literal, overload

import numpy as np
from scipy.io import loadmat

from .config import Options_Diffractio_kind, Options_Diffractio_frame, Options_Diffractio_axes

from diffractio.scalar_fields_X import Scalar_field_X
from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
from diffractio.scalar_fields_XZ import Scalar_field_XZ
from diffractio.scalar_fields_Z import Scalar_field_Z

from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ
from diffractio.scalar_masks_XZ import Scalar_mask_XZ

from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.scalar_sources_XY import Scalar_source_XY

from diffractio.vector_fields_X import Vector_field_X
from diffractio.vector_fields_XY import Vector_field_XY
from diffractio.vector_fields_XYZ import Vector_field_XYZ
from diffractio.vector_fields_XZ import Vector_field_XZ
from diffractio.vector_fields_Z import Vector_field_Z

from diffractio.vector_masks_XY import Vector_mask_XY
from diffractio.vector_sources_XY import Vector_source_XY

from diffractio.utils_typing import NDArrayFloat

# Classes created by Diffractio, indexed by (kind, frame, axes).
# The axes are deduced from the coordinates given: x, y, z.
_CLASSES = {
    ("scalar", "source", "X"): Scalar_source_X,
    ("scalar", "mask", "X"): Scalar_mask_X,
    ("scalar", "field", "X"): Scalar_field_X,
    ("scalar", "source", "XY"): Scalar_source_XY,
    ("scalar", "mask", "XY"): Scalar_mask_XY,
    ("scalar", "field", "XY"): Scalar_field_XY,
    ("scalar", "mask", "XZ"): Scalar_mask_XZ,
    ("scalar", "field", "XZ"): Scalar_field_XZ,
    ("scalar", "mask", "XYZ"): Scalar_mask_XYZ,
    ("scalar", "field", "XYZ"): Scalar_field_XYZ,
    ("scalar", "field", "Z"): Scalar_field_Z,
    ("vector", "field", "X"): Vector_field_X,
    ("vector", "source", "XY"): Vector_source_XY,
    ("vector", "mask", "XY"): Vector_mask_XY,
    ("vector", "field", "XY"): Vector_field_XY,
    ("vector", "field", "XZ"): Vector_field_XZ,
    ("vector", "field", "XYZ"): Vector_field_XYZ,
    ("vector", "field", "Z"): Vector_field_Z,
}


class Diffractio:
    """Creates any diffractio object from its kind, frame and coordinates.

    The axes (X, XY, XZ, XYZ or Z) are deduced from the coordinates that are given.
    The object returned is an instance of the corresponding class
    (for example Scalar_mask_XY), not of Diffractio.

    An object without coordinates, filled later by dxf(), is created with axes.
    A saved object (save_data) is loaded with Diffractio.load(filename).

    Args:
        kind (str): 'scalar' or 'vector'.
        frame (str): 'source', 'mask' or 'field'.
        x (numpy.array | None): positions in x. Defaults to None.
        y (numpy.array | None): positions in y. Defaults to None.
        z (numpy.array | None): positions in z. Defaults to None.
        wavelength (float): wavelength of the incident field.
        n_background (float): refractive index of background. Defaults to 1.
        info (str): description of the data. Defaults to "".
        axes (str | None): 'X', 'XY', 'XZ', 'XYZ' or 'Z'. Only needed for an object without
            coordinates, e.g. before dxf(). If coordinates are also given, they must agree.

    Returns:
        The object of the class given by kind, frame and axes:

        ======  ======  =====================================================
        kind    axes    frames
        ======  ======  =====================================================
        scalar  X       source, mask, field
        scalar  XY      source, mask, field
        scalar  XZ      mask, field
        scalar  XYZ     mask, field
        scalar  Z       field
        vector  X       field
        vector  XY      source, mask, field
        vector  XZ      field
        vector  XYZ     field
        vector  Z       field
        ======  ======  =====================================================

    Raises:
        ValueError: if kind, frame or the combination of coordinates does not exist,
            or if axes does not agree with the coordinates.

    Example:
        >>> from diffractio import np, um
        >>> from diffractio.diffractio import Diffractio
        >>> x = np.linspace(-100 * um, 100 * um, 1024)
        >>> t = Diffractio('scalar', 'mask', x=x, wavelength=0.6328 * um)
        >>> type(t).__name__
        'Scalar_mask_X'
        >>> t0 = Diffractio('scalar', 'mask', axes='XY', wavelength=0.6328 * um)
        >>> type(t0).__name__
        'Scalar_mask_XY'
    """

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["source"],
        *,
        x: NDArrayFloat,
        y: None = ...,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_source_X: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["mask"],
        *,
        x: NDArrayFloat,
        y: None = ...,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_mask_X: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["field"],
        *,
        x: NDArrayFloat,
        y: None = ...,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_field_X: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["source"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_source_XY: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["mask"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_mask_XY: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["field"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_field_XY: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["mask"],
        *,
        x: NDArrayFloat,
        y: None = ...,
        z: NDArrayFloat = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_mask_XZ: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["field"],
        *,
        x: NDArrayFloat,
        y: None = ...,
        z: NDArrayFloat = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_field_XZ: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["mask"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: NDArrayFloat,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_mask_XYZ: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["field"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: NDArrayFloat,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_field_XYZ: ...

    @overload
    def __new__(
        cls,
        kind: Literal["scalar"],
        frame: Literal["field"],
        *,
        x: None = ...,
        y: None = ...,
        z: NDArrayFloat = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Scalar_field_Z: ...

    @overload
    def __new__(
        cls,
        kind: Literal["vector"],
        frame: Literal["field"],
        *,
        x: NDArrayFloat,
        y: None = ...,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Vector_field_X: ...

    @overload
    def __new__(
        cls,
        kind: Literal["vector"],
        frame: Literal["mask"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Vector_mask_XY: ...

    @overload
    def __new__(
        cls,
        kind: Literal["vector"],
        frame: Literal["source"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Vector_source_XY: ...

    @overload
    def __new__(
        cls,
        kind: Literal["vector"],
        frame: Literal["field"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Vector_field_XY: ...

    @overload
    def __new__(
        cls,
        kind: Literal["vector"],
        frame: Literal["field"],
        *,
        x: NDArrayFloat,
        y: None = ...,
        z: NDArrayFloat = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Vector_field_XZ: ...

    @overload
    def __new__(
        cls,
        kind: Literal["vector"],
        frame: Literal["field"],
        *,
        x: NDArrayFloat,
        y: NDArrayFloat,
        z: NDArrayFloat,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Vector_field_XYZ: ...

    @overload
    def __new__(
        cls,
        kind: Literal["vector"],
        frame: Literal["field"],
        *,
        x: None = ...,
        y: None = ...,
        z: NDArrayFloat = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
    ) -> Vector_field_Z: ...

    @overload
    def __new__(
        cls,
        kind: Options_Diffractio_kind,
        frame: Options_Diffractio_frame,
        *,
        x: NDArrayFloat | None = ...,
        y: NDArrayFloat | None = ...,
        z: NDArrayFloat | None = ...,
        wavelength: float = ...,
        n_background: float = ...,
        info: str = ...,
        axes: Options_Diffractio_axes | None = ...,
    ) -> "Diffractio": ...

    def __new__(
        cls,
        kind: Options_Diffractio_kind,
        frame: Options_Diffractio_frame,
        *,
        x: NDArrayFloat | None = None,
        y: NDArrayFloat | None = None,
        z: NDArrayFloat | None = None,
        wavelength: float = 0,
        n_background: float = 1.0,
        info: str = "",
        axes: Options_Diffractio_axes | None = None,
    ):

        if kind not in ("scalar", "vector"):
            raise ValueError(f"kind must be 'scalar' or 'vector', not {kind!r}")

        if frame not in ("source", "mask", "field"):
            raise ValueError(f"frame must be 'source', 'mask' or 'field', not {frame!r}")

        coordinates = {"x": x, "y": y, "z": z}
        given = "".join(name.upper() for name, value in coordinates.items() if value is not None)
        if axes is None:
            if given == "":
                raise ValueError("at least one of x, y, z must be given (or axes, for an object without coordinates)")
            axes = given
        elif axes not in ("X", "XY", "XZ", "XYZ", "Z"):
            raise ValueError(f"axes must be 'X', 'XY', 'XZ', 'XYZ' or 'Z', not {axes!r}")
        elif given not in ("", axes):
            raise ValueError(f"axes={axes!r} does not agree with the coordinates given ({given})")

        key = (kind, frame, axes)
        if key not in _CLASSES:
            frames = [f for (k, f, a) in _CLASSES if k == kind and a == axes]
            if frames:
                options = "available frames: " + ", ".join(frames)
            else:
                options = "no {} object exists with these axes".format(kind)
            raise ValueError(f"there is no {kind} {frame} with axes {axes} ({options})")

        positions = [coordinates[name.lower()] for name in axes]
        # The returned object is not a Diffractio instance, so __init__ is not called again.
        return _CLASSES[key](*positions, wavelength, n_background, info)

    @staticmethod
    def load(filename: str, verbose: bool = False):
        """Loads an object saved with save_data (.npz or .mat) with its own class.

        Args:
            filename (str): file written by save_data.
            verbose (bool): shows the data that are loaded.

        Returns:
            The object of the class it had when it was saved (for example Scalar_field_XZ).

        Raises:
            ValueError: if the file does not say which diffractio class it comes from.

        Example:
            >>> u = Diffractio.load("field.npz")
        """
        extension = filename.split(".")[-1]
        if extension in ("npy", "npz"):
            data = np.load(filename, allow_pickle=True)["dict"].tolist()
        elif extension == "mat":
            data = loadmat(filename)
        else:
            raise ValueError(f"extension .{extension} not supported: use .npz or .mat")

        name = str(np.squeeze(data.get("type", ""))) if isinstance(data, dict) else ""
        classes = {cls.__name__: cls for cls in _CLASSES.values()}
        if name not in classes:
            raise ValueError(f"{filename} does not say which diffractio class it comes from (type={name!r})")

        obj = classes[name]()
        obj.load_data(filename, verbose=verbose)
        return obj
