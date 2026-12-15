"""B14: v_globals={} (and dict_constants=dict()) as default arguments: the same dict is shared by all the calls and
eval(expression, v_globals, ...) adds '__builtins__' to it, so the default and the dict of the user changed with
each call. Now the default is None and the functions work with a copy."""

import inspect

import numpy as np
import pytest

from diffractio import um
from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ
from diffractio.scalar_masks_XZ import Scalar_mask_XZ
from diffractio.utils_multiprocessing import auxiliary_multiprocessing

METHODS = [
    (Scalar_mask_X, "mask_from_function", "v_globals"),
    (Scalar_mask_XY, "mask_from_function", "v_globals"),
    (Scalar_mask_XYZ, "mask_from_function", "v_globals"),
    (Scalar_mask_XYZ, "object_by_surfaces", "v_globals"),
    (Scalar_mask_XYZ, "extrude_mask_XY", "v_globals"),
    (Scalar_mask_XYZ, "extrude_mask_XZ", "v_globals"),
    (Scalar_mask_XZ, "object_by_surfaces", "v_globals"),
    (Scalar_mask_XZ, "extrude_mask", "v_globals"),
    (Scalar_mask_XZ, "mask_from_function", "v_globals"),
    (Scalar_mask_XZ, "mask_from_array", "v_globals"),
    (auxiliary_multiprocessing, "execute_multiprocessing", "dict_constants"),
]


@pytest.mark.parametrize("cls, method, name", METHODS, ids=[f"{c.__name__}.{m}" for c, m, _ in METHODS])
def test_default_is_None(cls, method, name):
    assert inspect.signature(getattr(cls, method)).parameters[name].default is None


def test_dict_of_the_user_is_not_changed():
    x = np.linspace(-100 * um, 100 * um, 64)
    v_globals = {"f": 500 * um}
    t = Scalar_mask_X(x, 0.6 * um)
    t.mask_from_function(index=1.5, f1="0", f2="(self.x**2) / (2 * f)", v_globals=v_globals, radius=50 * um)
    assert v_globals == {"f": 500 * um}

    t.mask_from_function(index=1.5, f1="0", f2="self.x**2 / 1000")
    t2 = Scalar_mask_X(x, 0.6 * um)
    t2.mask_from_function(index=1.5, f1="0", f2="self.x**2 / 1000", v_globals={})
    np.testing.assert_allclose(t.u, t2.u)
