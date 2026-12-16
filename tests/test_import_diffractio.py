"""from diffractio import Diffractio is the same factory and units do not load the classes."""

import subprocess
import sys


def test_import_factory_from_package():
    from diffractio import Diffractio
    from diffractio.diffractio import Diffractio as Diffractio_module

    assert Diffractio is Diffractio_module


def test_units_do_not_load_classes():
    """Only units are imported: the modules of the classes are not loaded."""
    code = (
        "import sys; from diffractio import um, mm; print(any(m.startswith('diffractio.scalar_') for m in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_unknown_attribute():
    import pytest

    import diffractio

    with pytest.raises(AttributeError):
        diffractio.does_not_exist
