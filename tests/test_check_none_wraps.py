"""B122: the decorator utils_common.check_none returned a function called 'wrapper' without docstring nor signature
(no functools.wraps): the 360 decorated methods (BPM, WPM, draw, ...) had no help, no documentation in Sphinx and
no signature in the editors. Now check_none keeps the name, the docstring and the signature."""

import importlib
import inspect

import pytest

MODULES = [
    "scalar_fields_X", "scalar_fields_XY", "scalar_fields_XZ", "scalar_fields_XYZ", "scalar_fields_Z",
    "scalar_masks_X", "scalar_masks_XY", "scalar_masks_XZ", "scalar_masks_XYZ",
    "vector_fields_X", "vector_fields_XY", "vector_fields_XZ", "vector_fields_XYZ", "vector_fields_Z",
    "vector_masks_XY", "vector_sources_XY",
]  # fmt: skip


@pytest.mark.parametrize("module", MODULES)
def test_no_method_is_called_wrapper(module):
    mod = importlib.import_module(f"diffractio.{module}")
    wrong = [
        f"{cls.__name__}.{name}"
        for cls in vars(mod).values()
        if inspect.isclass(cls) and cls.__module__ == mod.__name__
        for name, method in vars(cls).items()
        if callable(method) and getattr(method, "__name__", name) == "wrapper"
    ]
    assert wrong == []


def test_doc_and_signature():
    from diffractio.scalar_fields_XZ import Scalar_field_XZ

    assert Scalar_field_XZ.BPM.__name__ == "BPM"
    assert "Beam propagation method" in Scalar_field_XZ.BPM.__doc__
    assert "absorbing_edges" in inspect.signature(Scalar_field_XZ.BPM).parameters
