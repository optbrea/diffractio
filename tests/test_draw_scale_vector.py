"""All the scales in all the 2D drawings of the vector fields (B227)."""

from typing import get_args

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio.config import Draw_Vector_XY_Options, Draw_Vector_XZ_Options
from diffractio.vector_fields_XY import Vector_field_XY
from diffractio.vector_fields_XZ import Vector_field_XZ

horizontal = np.linspace(-15, 15, 40)
vertical = np.linspace(-10, 10, 30)
cases = [("XY", kind) for kind in get_args(Draw_Vector_XY_Options)]
cases += [("XZ", kind) for kind in get_args(Draw_Vector_XZ_Options) if kind != "all"]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def field(frame):
    if frame == "XY":
        u = Vector_field_XY(horizontal, vertical, 0.6328)
    else:
        u = Vector_field_XZ(vertical, horizontal, 0.6328)
        u.n = np.where(u.X**2 + u.Z**2 < 20, 1.5, 1.0).astype(complex)
    # beam towards +z, with the three components
    beam = np.exp(-(u.X**2) / 40).astype(complex)
    u.Ex, u.Ey, u.Ez = beam, 0.5j * beam, 0.3 * beam
    u.Hx, u.Hy, u.Hz = -0.5j * beam, beam, 0.2 * beam
    return u


@pytest.mark.parametrize("scale", ["scaled", "equal", "auto", ""])
@pytest.mark.parametrize("frame, kind", cases)
def test_scale(frame, kind, scale):
    field(frame).draw(kind=kind, scale=scale)
    plt.gcf().canvas.draw()  # matplotlib checks the scale here
    axes = [ax for ax in plt.gcf().axes if ax.images]
    assert axes
    if scale in ("scaled", "equal"):
        assert all(ax.get_aspect() == 1 for ax in axes)
