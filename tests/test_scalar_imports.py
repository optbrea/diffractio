# !/usr/bin/env python3
"""The scalar modules do not import the vector modules nor py_pol (B151).

scalar_fields_XYZ imported Vector_field_XZ and Vector_field_XY without using them, so any scalar XYZ
program loaded the vector modules and py_pol. Each check runs in a new Python, where nothing is imported yet.
"""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "diffractio.scalar_fields_X",
        "diffractio.scalar_fields_XY",
        "diffractio.scalar_fields_XZ",
        "diffractio.scalar_fields_XYZ",
        "diffractio.scalar_masks_XYZ",
        "diffractio.scalar_sources_XY",
    ],
)
def test_scalar_module_does_not_import_vector_modules(module):
    code = (
        f"import sys, {module}; "
        "loaded = sorted(m for m in sys.modules if m.startswith(('py_pol', 'diffractio.vector'))); "
        "print(','.join(loaded))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == ""
