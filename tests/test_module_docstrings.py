"""The docstrings of the modules scalar_* and vector_* (shown in the API of the documentation) follow
the same template and do not cite methods that do not exist.

Template: first line "Class_name: what it is."; how it is created with Diffractio(...); the shape of
the arrays; main attributes; main methods by groups, written as ``name``. Every ``name`` must be a
method or attribute of the class or a function of the module, so that the lists do not become old
when a method is renamed or removed.
"""

import importlib
import inspect
import re

import pytest

MODULES = {
    "scalar_fields_X": "Scalar_field_X",
    "scalar_fields_XY": "Scalar_field_XY",
    "scalar_fields_XZ": "Scalar_field_XZ",
    "scalar_fields_XYZ": "Scalar_field_XYZ",
    "scalar_fields_Z": "Scalar_field_Z",
    "scalar_masks_X": "Scalar_mask_X",
    "scalar_masks_XY": "Scalar_mask_XY",
    "scalar_masks_XZ": "Scalar_mask_XZ",
    "scalar_masks_XYZ": "Scalar_mask_XYZ",
    "scalar_sources_X": "Scalar_source_X",
    "scalar_sources_XY": "Scalar_source_XY",
    "vector_fields_X": "Vector_field_X",
    "vector_fields_XY": "Vector_field_XY",
    "vector_fields_XZ": "Vector_field_XZ",
    "vector_fields_XYZ": "Vector_field_XYZ",
    "vector_fields_Z": "Vector_field_Z",
    "vector_masks_XY": "Vector_mask_XY",
    "vector_sources_XY": "Vector_source_XY",
}

TYPOS = ("monocromatic", "preferibly", "mifcron", "poychromatic", "polychormatic", "appy_mask", "wavdelength", "chriped")


def docstring(module_name):
    module = importlib.import_module(f"diffractio.{module_name}")
    return module, inspect.getdoc(module) or ""


@pytest.mark.parametrize("module_name, class_name", MODULES.items())
def test_first_line_names_the_class(module_name, class_name):
    _, doc = docstring(module_name)
    assert doc.splitlines()[0].startswith(f"{class_name}: "), doc.splitlines()[0]


@pytest.mark.parametrize("module_name, class_name", MODULES.items())
def test_how_to_create_it(module_name, class_name):
    _, doc = docstring(module_name)
    assert "Diffractio(" in doc


@pytest.mark.parametrize("module_name, class_name", MODULES.items())
def test_cited_names_exist(module_name, class_name):
    module, doc = docstring(module_name)
    cls = getattr(module, class_name)
    cited = re.findall(r"``([A-Za-z_]\w*)``", doc)
    assert len(cited) >= 5, "the main methods are written as ``name``"
    missing = [name for name in cited if not hasattr(cls, name) and not hasattr(module, name)]
    assert missing == []


@pytest.mark.parametrize("module_name, class_name", MODULES.items())
def test_no_typos(module_name, class_name):
    _, doc = docstring(module_name)
    assert [typo for typo in TYPOS if typo in doc] == []
