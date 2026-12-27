# !/usr/bin/env python3
"""Tests of save_data, load_data and Diffractio.load in the formats .npz, .mat and .h5.

Each object is saved and loaded back: every attribute must come back with the same
shape, type and values (round trip). Also: paths with dots, unknown extensions, errors
when loading, files without pickle and files written by the old save_data.
"""

import importlib.util
import os
import sys

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.scalar_fields_Z import Scalar_field_Z
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ
from diffractio.scalar_masks_XZ import Scalar_mask_XZ
from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.scalar_sources_XY import Scalar_source_XY
from diffractio.vector_fields_XY import Vector_field_XY
from diffractio.vector_fields_XZ import Vector_field_XZ

# h5py is optional: the tests of .h5 are skipped without it
without_h5py = pytest.mark.skipif(importlib.util.find_spec("h5py") is None, reason="needs h5py")
FORMATS = ["npz", "mat", pytest.param("h5", marks=without_h5py)]

# drawing configuration: it is not saved, the loaded object takes the current one
NOT_SAVED = {"CONF_DRAWING"}


def assert_same_value(a, b, name):
    """Same value and same kind of value (array, number, text, None, object...)."""
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray), f"{name}: {type(b).__name__} instead of an array"
        assert b.shape == a.shape, f"{name}: shape {a.shape} -> {b.shape}"
        assert b.dtype == a.dtype, f"{name}: dtype {a.dtype} -> {b.dtype}"
        assert np.array_equal(a, b), f"{name}: different values"
    elif hasattr(a, "__dict__"):
        assert type(b) is type(a), f"{name}: {type(a).__name__} -> {type(b).__name__}"
        assert_same_object(a, b, name + ".")
    elif isinstance(a, (tuple, list)):
        assert type(b) is type(a), f"{name}: {type(a).__name__} -> {type(b).__name__}"
        assert len(b) == len(a), f"{name}: length {len(a)} -> {len(b)}"
        for i, (ai, bi) in enumerate(zip(a, b)):
            assert_same_value(ai, bi, f"{name}[{i}]")
    elif a is None:
        assert b is None, f"{name}: None -> {b!r}"
    else:
        assert isinstance(b, type(a)), f"{name}: {type(a).__name__} -> {type(b).__name__}"
        assert b == a, f"{name}: {a!r} -> {b!r}"


def assert_same_object(a, b, prefix=""):
    """All the attributes of a (except NOT_SAVED) are in b with the same value."""
    for name, value in a.__dict__.items():
        if name in NOT_SAVED:
            continue
        assert name in b.__dict__, f"{prefix}{name} missing"
        assert_same_value(value, b.__dict__[name], prefix + name)


def make_objects():
    """Small objects of several classes, with the kinds of attributes found in practice."""
    x = np.linspace(-30 * um, 30 * um, 32)
    y = np.linspace(-20 * um, 20 * um, 16)
    z = np.linspace(0 * um, 40 * um, 8)
    wavelength = 0.6328 * um

    s1 = Scalar_source_X(x, wavelength)
    s1.gauss_beam(x0=0, w0=10 * um, z0=0)

    u_z = Scalar_field_Z(z, wavelength)
    u_z.u = np.exp(1j * z)

    s2 = Scalar_source_XY(x, y, wavelength)
    s2.gauss_beam(w0=10 * um, r0=(0, 0), z0=0)

    # XZ after BPM: refractive index, incident field u0 (an object) and quality (a tuple)
    m_xz = Scalar_mask_XZ(x, z, wavelength)
    m_xz.layer(r0=(0, 10 * um), depth=10 * um, refractive_index=1.5 + 0.01j)
    m_xz.incident_field(s1)
    m_xz.BPM(verbose=False)

    m_xyz = Scalar_mask_XYZ(x, y, z, wavelength)
    m_xyz.incident_field(s2)
    m_xyz.WPM(verbose=False)

    E = Vector_field_XY(x, y, wavelength)
    E.Ex = s2.u.copy()
    E.Ey = 1j * s2.u

    V = Vector_field_XZ(x, z, wavelength)
    V.Ex = m_xz.u.copy()

    return {"X": s1, "Z": u_z, "XY": s2, "XZ": m_xz, "XYZ": m_xyz, "vector_XY": E, "vector_XZ": V}


OBJECTS = make_objects()


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("kind", list(OBJECTS))
def test_round_trip(tmp_path, kind, fmt):
    """B140: every attribute comes back the same (.mat changed shapes and types, or failed)."""
    obj = OBJECTS[kind]
    filename = str(tmp_path / f"field.{fmt}")

    assert obj.save_data(filename) == filename
    assert os.path.exists(filename)

    loaded = Diffractio.load(filename)
    assert type(loaded) is type(obj)
    assert_same_object(obj, loaded)

    # load_data in an object of the same class
    other = type(obj)()
    other.load_data(filename)
    assert_same_object(obj, other)


def test_load_into_other_class(tmp_path):
    """A source can be loaded into a field of the same dimension, as before."""
    filename = str(tmp_path / "source.npz")
    OBJECTS["XY"].save_data(filename)
    u = Scalar_field_XY()
    u.load_data(filename)
    assert np.array_equal(u.u, OBJECTS["XY"].u)
    assert u.intensity().shape == OBJECTS["XY"].u.shape


def test_path_with_dots(tmp_path):
    """B141: a folder with a dot in its name, and './': the file is written where it is said."""
    folder = tmp_path / "data.v1"
    folder.mkdir()
    filename = str(folder / "field.npz")
    assert OBJECTS["XY"].save_data(filename) == filename
    assert os.listdir(folder) == ["field.npz"]

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert OBJECTS["XY"].save_data("./field2.npz") == "./field2.npz"
        assert os.path.exists(tmp_path / "field2.npz")
    finally:
        os.chdir(cwd)


def test_add_name_date(tmp_path):
    """add_name='date' goes between the name and the extension, also with dots in the folder."""
    folder = tmp_path / "data.v1"
    folder.mkdir()
    final = OBJECTS["XY"].save_data(str(folder / "field.npz"), add_name="date")
    assert os.path.dirname(final) == str(folder)
    name = os.path.basename(final)
    assert name.startswith("field_") and name.endswith(".npz")
    assert os.path.exists(final)


@pytest.mark.parametrize("filename", ["field.h4", "field", "field.txt"])
def test_unknown_extension(tmp_path, filename):
    """B141: an unknown extension (or none) raises ValueError and writes nothing."""
    with pytest.raises(ValueError):
        OBJECTS["XY"].save_data(str(tmp_path / filename))
    assert os.listdir(tmp_path) == []


def test_save_errors_are_not_hidden(tmp_path):
    """B142: a folder that does not exist gives an error, not False."""
    with pytest.raises(OSError):
        OBJECTS["XY"].save_data(str(tmp_path / "missing_folder" / "field.npz"))


def test_load_missing_file(tmp_path):
    """B142: a missing file raises FileNotFoundError (it printed a message and returned None)."""
    with pytest.raises(FileNotFoundError):
        Scalar_field_XY().load_data(str(tmp_path / "missing.npz"))
    with pytest.raises(FileNotFoundError):
        Vector_field_XY().load_data(str(tmp_path / "missing.npz"), verbose=True)
    with pytest.raises(FileNotFoundError):
        Diffractio.load(str(tmp_path / "missing.npz"))


def test_load_unknown_extension(tmp_path):
    """B142: an unknown extension raises ValueError (it gave UnboundLocalError)."""
    filename = tmp_path / "field.txt"
    filename.write_text("text")
    with pytest.raises(ValueError):
        Scalar_field_XY().load_data(str(filename))


@pytest.mark.parametrize("fmt", FORMATS)
def test_save_does_not_change_the_object(tmp_path, fmt):
    """B143: save_data added 'description' to the object and changed its 'date'."""
    obj = OBJECTS["XZ"]
    before = dict(obj.__dict__)
    obj.save_data(str(tmp_path / f"field.{fmt}"), description="a layer")
    assert obj.__dict__.keys() == before.keys()
    assert obj.date == before["date"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_description(tmp_path, fmt):
    """The description and the date of saving are in the file, and load_data returns them."""
    filename = str(tmp_path / f"field.{fmt}")
    OBJECTS["XY"].save_data(filename, description="gauss beam, w0 = 10 um")
    info = Scalar_field_XY().load_data(filename)
    assert info["description"] == "gauss beam, w0 = 10 um"
    assert info["class"] == "Scalar_source_XY"
    assert len(info["date"]) > 0


def test_npz_without_pickle(tmp_path):
    """The .npz file can be read without pickle, and the meshgrids X, Y are not stored."""
    filename = str(tmp_path / "field.npz")
    OBJECTS["XZ"].save_data(filename)
    with np.load(filename, allow_pickle=False) as data:
        names = list(data.keys())
        for name in names:
            data[name]
    assert "u" in names and "n" in names and "x" in names
    assert "X" not in names and "Z" not in names


def test_h5_meshgrids_not_stored(tmp_path):
    """In .h5 the arrays are datasets and the meshgrids are rebuilt when loading."""
    h5py = pytest.importorskip("h5py")
    filename = str(tmp_path / "field.h5")
    OBJECTS["XYZ"].save_data(filename)
    with h5py.File(filename, "r") as f:
        assert "u" in f and "x" in f
        assert "X" not in f and "Y" not in f and "Z" not in f
    loaded = Diffractio.load(filename)
    assert np.array_equal(loaded.X, OBJECTS["XYZ"].X)


def test_meshgrid_saved_when_different(tmp_path):
    """If X is not the meshgrid of x, y, it is stored as it is."""
    u = Scalar_field_XY(OBJECTS["XY"].x, OBJECTS["XY"].y, 0.6328 * um)
    u.X = u.X * 2
    filename = str(tmp_path / "field.npz")
    u.save_data(filename)
    loaded = Diffractio.load(filename)
    assert np.array_equal(loaded.X, u.X)


def test_old_npz_file(tmp_path):
    """Files written by the old save_data (a pickled dictionary) can still be loaded."""
    obj = OBJECTS["XY"]
    filename = str(tmp_path / "old.npz")
    np.savez_compressed(file=filename, dict=obj.__dict__)
    loaded = Diffractio.load(filename)
    assert type(loaded) is type(obj)
    assert np.array_equal(loaded.u, obj.u)


def test_h5_without_h5py(tmp_path, monkeypatch):
    """Without h5py, .h5 gives a clear ImportError and .npz still works."""
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match="h5py"):
        OBJECTS["XY"].save_data(str(tmp_path / "field.h5"))
    OBJECTS["XY"].save_data(str(tmp_path / "field.npz"))


@pytest.mark.parametrize("kind", ["X", "XY", "XZ", "vector_XY"])
def test_loaded_objects_can_be_drawn(tmp_path, kind):
    """The loaded object (created empty by Diffractio.load) has what draw needs."""
    import matplotlib.pyplot as plt

    filename = str(tmp_path / "field.npz")
    OBJECTS[kind].save_data(filename)
    Diffractio.load(filename).draw()
    plt.close("all")
