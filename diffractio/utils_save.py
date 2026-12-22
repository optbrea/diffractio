# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        utils_save.py
# Purpose:     Saving and loading diffractio objects in .npz, .mat and .h5 files
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------

"""Saving and loading diffractio objects (fields, masks, sources) in files.

Three formats, chosen by the extension of the file name:

* ``.npz``: NumPy (compressed). The default format: it only needs NumPy.
* ``.mat``: MATLAB (version 5, as written by scipy.io.savemat). Each array up to 2 GB.
* ``.h5``: HDF5 (needs the optional package h5py). For large fields: there is no size
  limit, it is compressed, and it can be read from MATLAB (h5read), Julia, C or HDFView.

What is stored:

* Every array attribute (x, z, u, n, Ex, ...) as an array of the file, with its name.
  The attributes of an object inside the object (for example the incident field u0 of
  a Scalar_mask_XZ) are stored as "u0/x", "u0/u", ... (a group in .h5, a struct in .mat).
* The other attributes (wavelength, info, quality, ...) in a text in JSON format,
  "diffractio_metadata", with the class of the object, the description, the date of
  saving and the version of diffractio. Also the shape and dtype of each array: .mat
  stores vectors as matrices (1, N), and they are put back as they were.

What is not stored:

* The meshgrids X, Y, Z when they are the grids of x, y, z (np.meshgrid in XY and XZ, utils_math.grid_XYZ in XYZ):
  they are rebuilt when loading. For a field XY they take as much space as the field itself.
* CONF_DRAWING (colors of the drawings): the loaded object takes the current configuration.

The files do not use pickle: they can be opened safely, and they do not depend on the
names of the classes of Python. Files written by the old save_data (a pickled dictionary
in .npz) can still be loaded.

Format version 2 (diffractio 2.0): the arrays of the XYZ frames have the axes (z, y, x). The XYZ files of
version 1 and of the old save_data, with the axes (y, x, z), are converted when they are loaded.
"""

import datetime
import json
import os
import warnings

import numpy as np
from scipy.io import loadmat, savemat

FORMAT_VERSION = 2  # 2: arrays of the XYZ frames with axes (z, y, x); before, (y, x, z)
METADATA_NAME = "diffractio_metadata"  # name of the JSON text inside the file
EXTENSIONS = ("npz", "mat", "h5")
NOT_SAVED = ("CONF_DRAWING",)  # drawing configuration, taken from the current one when loading
AXES = ("x", "y", "z")


# -------------------------------------------------------------------------------------------
# saving
# -------------------------------------------------------------------------------------------


def save_object(obj, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
    """Saves a diffractio object in a file .npz, .mat or .h5 (chosen by the extension).

    Args:
        obj: diffractio object (field, mask or source). It is not changed.
        filename (str): name of the file, with extension .npz, .mat or .h5.
        add_name (str): text added to the name, before the extension. If 'date', the date and hour.
        description (str): text stored in the file. load_data returns it.
        verbose (bool): if True, prints the name of the file.

    Returns:
        (str): name of the file written.

    Raises:
        ValueError: if the extension is not .npz, .mat or .h5.
        ImportError: for .h5 if h5py is not installed.
    """
    date = datetime.datetime.now().strftime("%Y-%m-%d_%H_%M_%S")

    # the extension is only what goes after the last dot of the name (not of the folder)
    root, extension = os.path.splitext(filename)
    extension = extension[1:].lower()
    _check_extension(filename, extension, EXTENSIONS)

    if add_name == "date":
        add_name = "_" + date
    final_filename = root + add_name + "." + extension

    # arrays: {"u": array, "u0/x": array, ...}; everything else goes into the metadata
    arrays = {}
    content = _encode_object(obj, arrays, path="")
    metadata = {
        "format": "diffractio",
        "format_version": FORMAT_VERSION,
        "diffractio_version": _diffractio_version(),
        "date": date,
        "description": description,
        "object": content,
    }
    metadata_text = json.dumps(metadata)

    if extension == "npz":
        _write_npz(final_filename, arrays, metadata_text)
    elif extension == "mat":
        _write_mat(final_filename, arrays, metadata_text)
    elif extension == "h5":
        _write_h5(final_filename, arrays, metadata_text)

    if verbose:
        print(final_filename)
    return final_filename


def _encode_object(obj, arrays: dict, path: str) -> dict:
    """Description of a diffractio object for the metadata; its arrays are put in 'arrays'."""
    attributes = {}
    meshgrid = _meshgrid_names(obj)

    for name, value in obj.__dict__.items():
        if name in NOT_SAVED or name in meshgrid:
            continue
        try:
            attributes[name] = _encode_value(value, arrays, path + name)
        except TypeError as error:
            warnings.warn(f"attribute '{path + name}' is not saved: {error}", stacklevel=4)

    return {"class": type(obj).__name__, "attributes": attributes, "meshgrid": meshgrid}


def _encode_value(value, arrays: dict, path: str) -> dict:
    """One value for the metadata, as a dictionary with one key that says its kind.

    {"value": 1.5}, {"complex": [1, 0.5]}, {"numpy": 1.5, "dtype": "<f8"}, {"tuple": [...]}, {"list": [...]}, {"dict": {...}},
    {"array": "u0/x", "shape": [...], "dtype": "float64"}, {"object": {...}}.
    """
    if _is_gpu_array(value):
        value = value.get()  # CuPy array: copied to the computer memory

    if isinstance(value, np.generic):
        # NumPy number, as np.float64(1.5): the value and its dtype, to recover the same type
        if value.dtype.kind not in "biufc":
            raise TypeError(f"NumPy value of dtype {value.dtype}")
        number = value.item()
        if isinstance(number, complex):
            number = [number.real, number.imag]
        return {"numpy": number, "dtype": value.dtype.str}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"value": value}
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc":  # bool, int, unsigned, float, complex
            raise TypeError(f"array of dtype {value.dtype}")
        arrays[path] = value
        return {"array": path, "shape": list(value.shape), "dtype": value.dtype.str}
    if isinstance(value, (tuple, list)):
        kind = "tuple" if isinstance(value, tuple) else "list"
        return {kind: [_encode_value(item, arrays, f"{path}_{i}") for i, item in enumerate(value)]}
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("dictionary with keys that are not text")
        return {"dict": {key: _encode_value(item, arrays, f"{path}_{key}") for key, item in value.items()}}
    if type(value).__name__ in _diffractio_classes():
        return {"object": _encode_object(value, arrays, path + "/")}

    raise TypeError(f"type {type(value).__name__}")


def _meshgrid_names(obj) -> list:
    """Names of the attributes X, Y, Z that are np.meshgrid(x, y, z) and need not be saved."""
    axes = [name for name in AXES if isinstance(obj.__dict__.get(name), np.ndarray) and obj.__dict__[name].ndim == 1]
    grids = [name.upper() for name in axes]
    if len(axes) < 2 or not all(isinstance(obj.__dict__.get(grid), np.ndarray) for grid in grids):
        return []

    for grid, values in zip(grids, _grids([obj.__dict__[name] for name in axes], views=True)):
        stored = obj.__dict__[grid]
        if stored.shape != values.shape or not np.array_equal(stored, values):
            return []
    return grids


def _grids(axes: list, views: bool = False) -> tuple:
    """Grids of the coordinates: np.meshgrid(x, y) in XY ((y, x)), np.meshgrid(x, z) in XZ ((z, x)), and the
    views of utils_math.grid_XYZ in XYZ ((z, y, x)), without memory. views: also XY and XZ as views (to compare)."""
    if len(axes) == 3:
        from .utils_math import grid_XYZ

        return grid_XYZ(*axes)
    if views:
        return tuple(np.broadcast_arrays(*np.meshgrid(*axes, sparse=True)))
    return tuple(np.meshgrid(*axes))


def _write_npz(filename: str, arrays: dict, metadata_text: str):
    np.savez_compressed(filename, **{METADATA_NAME: np.array(metadata_text)}, **arrays)


def _write_mat(filename: str, arrays: dict, metadata_text: str):
    # "u0/x" -> struct u0 with field x
    mdict = {METADATA_NAME: metadata_text}
    for path, value in arrays.items():
        *groups, name = path.split("/")
        place = mdict
        for group in groups:
            place = place.setdefault(group, {})
        place[name] = value
    savemat(filename, mdict, do_compression=True)


def _write_h5(filename: str, arrays: dict, metadata_text: str):
    h5py = _import_h5py()
    with h5py.File(filename, "w") as f:
        f.attrs[METADATA_NAME] = metadata_text
        for path, value in arrays.items():
            if value.ndim == 0:
                f.create_dataset(path, data=value)
            else:
                f.create_dataset(path, data=value, compression="gzip", compression_opts=4)


# -------------------------------------------------------------------------------------------
# loading
# -------------------------------------------------------------------------------------------


def read_file(filename: str) -> dict:
    """Reads a file written by save_data.

    Args:
        filename (str): file .npz, .mat or .h5.

    Returns:
        (dict): "class" (name of the class of the object), "attributes" (name -> value),
        "description", "date" (of saving) and "diffractio_version".

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the extension is not supported or the file was not written by diffractio.
    """
    extension = os.path.splitext(filename)[1][1:].lower()
    _check_extension(filename, extension, EXTENSIONS + ("npy",))
    if not os.path.exists(filename):
        raise FileNotFoundError(f"file {filename!r} does not exist")

    if extension in ("npz", "npy"):
        metadata_text, arrays = _read_npz(filename)
        if metadata_text is None:
            return _read_old_npz(filename)
    elif extension == "mat":
        metadata_text, arrays = _read_mat(filename)
    else:
        metadata_text, arrays = _read_h5(filename)

    if metadata_text is None:
        raise ValueError(f"{filename!r} was not written by save_data of diffractio")

    metadata = json.loads(metadata_text)
    content = metadata["object"]
    attributes = _decode_attributes(content, arrays)
    if metadata.get("format_version", 1) < 2:
        _convert_XYZ_axes(content["class"], attributes)
    return {
        "class": content["class"],
        "attributes": attributes,
        "description": metadata.get("description", ""),
        "date": metadata.get("date", ""),
        "diffractio_version": metadata.get("diffractio_version", ""),
    }


def load_into(obj, filename: str, verbose: bool = False) -> dict:
    """Loads a file written by save_data into an object.

    The attributes of the file replace those of the object. The attributes that are not in
    the file (CONF_DRAWING, or new attributes of the class) keep the values of the object.

    Args:
        obj: diffractio object.
        filename (str): file .npz, .mat or .h5.
        verbose (bool): if True, prints the class, the description and the attributes loaded.

    Returns:
        (dict): information of the file: "class", "description", "date" and "diffractio_version".
    """
    data = read_file(filename)
    obj.__dict__.update(data["attributes"])
    if verbose:
        _print_info(filename, data)
    return {key: data[key] for key in ("class", "description", "date", "diffractio_version")}


def load_object(filename: str, verbose: bool = False):
    """Loads a file written by save_data in a new object of the class it had when it was saved.

    Args:
        filename (str): file .npz, .mat or .h5.
        verbose (bool): if True, prints the class, the description and the attributes loaded.

    Returns:
        The object (for example a Scalar_mask_XZ).
    """
    data = read_file(filename)
    obj = new_object(data["class"])
    obj.__dict__.update(data["attributes"])
    if verbose:
        _print_info(filename, data)
    return obj


def _print_info(filename: str, data: dict):
    print(f"{filename}: {data['class']}, saved {data['date']}")
    if data["description"]:
        print(data["description"])
    print("attributes:", ", ".join(data["attributes"]))


def new_object(class_name: str):
    """Empty object of a diffractio class, given its name."""
    classes = _diffractio_classes()
    if class_name not in classes:
        raise ValueError(f"the file does not say which diffractio class it comes from ({class_name!r})")
    return classes[class_name]()


def _decode_attributes(content: dict, arrays: dict) -> dict:
    """Attributes of an object from its description in the metadata, with the meshgrids."""
    attributes = {name: _decode_value(entry, arrays) for name, entry in content["attributes"].items()}

    grids = content.get("meshgrid", [])
    if grids:
        axes = [attributes[grid.lower()] for grid in grids]
        for grid, values in zip(grids, _grids(axes)):
            attributes[grid] = values
    return attributes


def _convert_XYZ_axes(class_name: str, attributes: dict):
    """Files of the XYZ frames written before diffractio 2.0 (format version 1 and the old save_data): the arrays
    with the axes (y, x, z) are transposed to (z, y, x) and X, Y, Z are rebuilt (in place)."""
    if not class_name.endswith("_XYZ"):
        return
    x, y, z = (attributes.get(name) for name in AXES)
    if not all(isinstance(v, np.ndarray) and v.ndim == 1 for v in (x, y, z)):
        return
    old_shape = (y.size, x.size, z.size)

    def convert(value):
        if isinstance(value, np.ndarray) and value.shape == old_shape:
            return np.ascontiguousarray(np.transpose(value, (2, 0, 1)))
        if isinstance(value, tuple):
            return tuple(convert(item) for item in value)
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    for name, value in attributes.items():
        if name not in ("X", "Y", "Z"):
            attributes[name] = convert(value)
    if any(name in attributes for name in ("X", "Y", "Z")):
        attributes["X"], attributes["Y"], attributes["Z"] = _grids([x, y, z])


def _decode_value(entry: dict, arrays: dict):
    if "value" in entry:
        return entry["value"]
    if "complex" in entry:
        return complex(*entry["complex"])
    if "numpy" in entry:
        number = entry["numpy"]
        if isinstance(number, list):
            number = complex(*number)
        return np.dtype(entry["dtype"]).type(number)
    if "tuple" in entry:
        return tuple(_decode_value(item, arrays) for item in entry["tuple"])
    if "list" in entry:
        return [_decode_value(item, arrays) for item in entry["list"]]
    if "dict" in entry:
        return {key: _decode_value(item, arrays) for key, item in entry["dict"].items()}
    if "array" in entry:
        # .mat gives (1, N) for a vector (N,), and uint8 for bool: put back shape and dtype
        value = np.asarray(arrays[entry["array"]])
        return value.astype(np.dtype(entry["dtype"]), copy=False).reshape(entry["shape"])
    if "object" in entry:
        content = entry["object"]
        obj = new_object(content["class"])
        obj.__dict__.update(_decode_attributes(content, arrays))
        return obj
    raise ValueError(f"unknown entry in the file: {entry}")


def _read_npz(filename: str):
    with np.load(filename, allow_pickle=False) as data:
        names = list(data.keys())
        if METADATA_NAME not in names:
            return None, {}
        arrays = {name: data[name] for name in names if name != METADATA_NAME}
        return str(data[METADATA_NAME]), arrays


def _read_old_npz(filename: str) -> dict:
    """File of the old save_data: the dictionary of the object, saved with pickle."""
    with np.load(filename, allow_pickle=True) as data:
        if "dict" not in data:
            raise ValueError(f"{filename!r} was not written by save_data of diffractio")
        attributes = data["dict"].tolist()
    if not isinstance(attributes, dict):
        raise ValueError(f"{filename!r} was not written by save_data of diffractio")

    attributes = {name: value for name, value in attributes.items() if name not in NOT_SAVED}
    description = attributes.pop("description", "")
    _convert_XYZ_axes(str(attributes.get("type", "")), attributes)
    return {
        "class": str(attributes.get("type", "")),
        "attributes": attributes,
        "description": description,
        "date": attributes.get("date", ""),
        "diffractio_version": "",
    }


def _read_mat(filename: str):
    data = loadmat(filename, simplify_cells=True)  # structs -> dictionaries
    if METADATA_NAME not in data:
        return None, {}

    # struct u0 with field x -> "u0/x"
    arrays = {}

    def flatten(place: dict, prefix: str):
        for name, value in place.items():
            if isinstance(value, dict):
                flatten(value, prefix + name + "/")
            else:
                arrays[prefix + name] = value

    flatten({k: v for k, v in data.items() if not k.startswith("__") and k != METADATA_NAME}, "")
    return str(data[METADATA_NAME]), arrays


def _read_h5(filename: str):
    h5py = _import_h5py()
    arrays = {}
    with h5py.File(filename, "r") as f:
        if METADATA_NAME not in f.attrs:
            return None, {}
        metadata_text = f.attrs[METADATA_NAME]

        def read(name, item):
            if isinstance(item, h5py.Dataset):
                arrays[name] = item[()]

        f.visititems(read)
    if isinstance(metadata_text, bytes):
        metadata_text = metadata_text.decode()
    return str(metadata_text), arrays


# -------------------------------------------------------------------------------------------
# auxiliary
# -------------------------------------------------------------------------------------------


def _check_extension(filename: str, extension: str, valid: tuple):
    if extension == "":
        raise ValueError(f"{filename!r} has no extension: use .npz, .mat or .h5")
    if extension not in valid:
        raise ValueError(f"extension '.{extension}' of {filename!r} not supported: use .npz, .mat or .h5")


def _import_h5py():
    try:
        import h5py
    except ImportError:
        raise ImportError("files .h5 need the package h5py: pip install h5py") from None
    return h5py


def _diffractio_classes() -> dict:
    """{name: class} of all the diffractio classes (imported here to avoid circular imports)."""
    from .diffractio import _CLASSES

    return {cls.__name__: cls for cls in _CLASSES.values()}


def _diffractio_version() -> str:
    from . import __version__

    return __version__


def _is_gpu_array(value) -> bool:
    return type(value).__module__.split(".")[0] == "cupy"
