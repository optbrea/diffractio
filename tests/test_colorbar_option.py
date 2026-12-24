"""Option colorbar of all the drawings with colorbars (B153).

Before, each drawing had its own option, with different names and values: has_colorbar in Scalar_field_XY.draw
(documented as bool, but True drew nothing) and Scalar_field_XYZ.draw_XY (default the string "False"),
colorbar_kind in Scalar_field_XZ.draw and draw_refractive_index (True gave ValueError of matplotlib), colorbar_kind
in two private drawings of Vector_field_XZ, and nothing in the other vector drawings, the vector masks and the 3D
drawings (always with colorbars).

Now all of them have colorbar: False or None (without colorbar), True (the usual orientation of the drawing),
'vertical' or 'horizontal'. The 3D drawings (pyvista) accept True or False. has_colorbar and colorbar_kind still
work, with a DeprecationWarning (removed in 2.2).
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_drawing import colorbar_option, draw_several_fields

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 64)
y = np.linspace(-15 * um, 15 * um, 48)
z = np.linspace(0, 10 * um, 16)
Z0 = 376.73


# ----------------------------------------------------------------------------------------------------- fields


def scalar_XY():
    u = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=8 * um, z0=0)
    return u


def scalar_XZ():
    t = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength, n_background=1.0)
    t.square(r0=(0, 5 * um), size=(10 * um, 4 * um), refractive_index=1.5)
    t.u = np.exp(1j * t.X / um) * np.exp(-(t.X**2) / (8 * um) ** 2)
    return t


def scalar_XYZ():
    t = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength, n_background=1.0)
    t.cube(r0=(0, 0, 5 * um), size=(10 * um, 8 * um, 4 * um), refractive_index=1.5)
    t.u = np.ones_like(t.n)
    return t


def vector_XY():
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(scalar_XY_square(), v=(1, 0.5j))
    E.Hx, E.Hy, E.Hz = -E.Ey / Z0, -E.Ex / Z0, 0 * E.Ex
    return E


def scalar_XY_square():
    u = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u.gauss_beam(r0=(0, 0), w0=8 * um, z0=0)
    return u


def vector_XZ():
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=8 * um, z0=0)
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex, E0.Ey = u0.u, 0.5j * u0.u
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.FP_WPM(verbose=False)
    return E


def vector_XYZ():
    u = scalar_XYZ()
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    E.Ex = u.u.astype(complex)
    E.Ey = np.zeros_like(E.Ex)
    E.Ez = np.zeros_like(E.Ex)
    return E


def vector_mask_XY():
    m = Diffractio("vector", "mask", x=x, y=x, wavelength=wavelength)
    m.polarizer_linear(azimuth=30 * np.pi / 180)
    return m


def colorbars():
    """Orientations of the colorbars of all the open figures."""
    found = []
    for number in plt.get_fignums():
        for ax in plt.figure(number).axes:
            if ax.get_label() == "<colorbar>" or hasattr(ax, "_colorbar"):
                found.append(ax._colorbar.orientation)
    return found


# (name, function that draws with the given options, usual orientation, has colorbar by default)
DRAWINGS = [
    ("XY intensity", lambda **kw: scalar_XY().draw(kind="intensity", **kw), "vertical", False),
    ("XY phase", lambda **kw: scalar_XY().draw(kind="phase", **kw), "vertical", False),
    ("XY field", lambda **kw: scalar_XY().draw(kind="field", **kw), "horizontal", True),
    ("XZ intensity", lambda **kw: scalar_XZ().draw(kind="intensity", **kw), "vertical", False),
    ("XZ refractive_index", lambda **kw: scalar_XZ().draw(kind="refractive_index", **kw), "vertical", False),
    ("XZ draw_refractive_index", lambda **kw: scalar_XZ().draw_refractive_index(**kw), "vertical", False),
    ("XYZ draw_XY", lambda **kw: scalar_XYZ().draw_XY(z0=5 * um, **kw), "vertical", False),
    ("XYZ draw_XZ", lambda **kw: scalar_XYZ().draw_XZ(y0=0, **kw), "vertical", False),
    ("XYZ draw_YZ", lambda **kw: scalar_XYZ().draw_YZ(x0=0, **kw), "vertical", False),
    ("several fields", lambda **kw: draw_several_fields([scalar_XY(), scalar_XY()], **kw), "horizontal", True),
    ("vector XY intensity", lambda **kw: vector_XY().draw(kind="intensity", **kw), "vertical", True),  # B180
    ("vector XY intensities", lambda **kw: vector_XY().draw(kind="intensities", **kw), "horizontal", True),
    ("vector XY phases", lambda **kw: vector_XY().draw(kind="phases", **kw), "horizontal", True),
    ("vector XY EH", lambda **kw: vector_XY().draw(kind="EH", **kw), "horizontal", True),
    ("vector XY stokes", lambda **kw: vector_XY().draw(kind="stokes", **kw), "horizontal", True),
    ("vector XY param_ellipses", lambda **kw: vector_XY().draw(kind="param_ellipses", **kw), "horizontal", True),
    # ellipses drew the intensity with a second draw, which forgot the option colorbar (B178)
    ("vector XY ellipses", lambda **kw: vector_XY().draw(kind="ellipses", **kw), "vertical", True),  # B180
    ("vector XZ intensity", lambda **kw: vector_XZ().draw(kind="intensity", **kw), "horizontal", True),
    ("vector XZ intensities", lambda **kw: vector_XZ().draw(kind="intensities", **kw), "horizontal", True),
    ("vector XZ fields", lambda **kw: vector_XZ().draw(kind="fields", **kw), "horizontal", True),
    ("vector XZ EH", lambda **kw: vector_XZ().draw(kind="EH", **kw), "horizontal", True),
    ("vector XZ irradiance", lambda **kw: vector_XZ().draw(kind="irradiance", **kw), "horizontal", True),
    ("vector XZ stokes", lambda **kw: vector_XZ().draw(kind="stokes", **kw), "horizontal", True),
    ("vector XZ param_ellipses", lambda **kw: vector_XZ().draw(kind="param_ellipses", **kw), "horizontal", True),
    ("vector XZ refractive_index", lambda **kw: vector_XZ().draw(kind="refractive_index", **kw), "horizontal", True),
    ("vector XZ directions", lambda **kw: vector_XZ().draw(kind="directions", **kw), "horizontal", True),
    ("vector XZ ellipses", lambda **kw: vector_XZ().draw(kind="ellipses", **kw), "horizontal", True),
    ("vector XZ arrows", lambda **kw: vector_XZ().draw(kind="arrows", **kw), "horizontal", True),
    ("vector XYZ draw_XY", lambda **kw: vector_XYZ().draw_XY(z0=5 * um, kind="intensity", **kw), "vertical", True),  # B180
    ("vector XYZ draw_XZ", lambda **kw: vector_XYZ().draw_XZ(y0=0, kind="intensity", **kw), "horizontal", True),
    ("vector XYZ draw_YZ", lambda **kw: vector_XYZ().draw_YZ(x0=0, kind="intensity", **kw), "horizontal", True),
    ("vector mask amplitudes", lambda **kw: vector_mask_XY().draw(kind="amplitudes", **kw), "vertical", True),
    ("vector mask phases", lambda **kw: vector_mask_XY().draw(kind="phases", **kw), "vertical", True),
    ("vector mask jones", lambda **kw: vector_mask_XY().draw(kind="jones", **kw), "vertical", True),
    ("vector mask jones_ap", lambda **kw: vector_mask_XY().draw(kind="jones_ap", **kw), "vertical", True),
]
IDS = [d[0] for d in DRAWINGS]


def draw_and_get_colorbars(function, **kwargs):
    plt.close("all")
    function(**kwargs)
    found = colorbars()
    plt.close("all")
    return found


# ------------------------------------------------------------------------------------------------------ tests


def test_colorbar_option_values():
    assert colorbar_option(False) is None
    assert colorbar_option(None) is None
    assert colorbar_option(True) == "vertical"
    assert colorbar_option(True, default="horizontal") == "horizontal"
    assert colorbar_option("vertical", default="horizontal") == "vertical"
    assert colorbar_option("horizontal") == "horizontal"
    with pytest.raises(ValueError, match="colorbar"):
        colorbar_option("right")


def test_colorbar_option_deprecated_names():
    with pytest.warns(DeprecationWarning, match="has_colorbar"):
        assert colorbar_option(False, has_colorbar="horizontal") == "horizontal"
    with pytest.warns(DeprecationWarning, match="colorbar_kind"):
        assert colorbar_option(False, colorbar_kind="vertical") == "vertical"
    with pytest.warns(DeprecationWarning, match="has_colorbar"):
        assert colorbar_option(True, has_colorbar="False") is None  # old default of Scalar_field_XYZ.draw_XY


@pytest.mark.parametrize("name, function, usual, default", DRAWINGS, ids=IDS)
def test_default(name, function, usual, default):
    """Without the option, each drawing keeps its colorbars as before."""
    found = draw_and_get_colorbars(function)
    assert bool(found) == default
    assert all(orientation == usual for orientation in found)


@pytest.mark.parametrize("name, function, usual, default", DRAWINGS, ids=IDS)
def test_without_colorbar(name, function, usual, default):
    assert draw_and_get_colorbars(function, colorbar=False) == []


@pytest.mark.parametrize("name, function, usual, default", DRAWINGS, ids=IDS)
def test_with_colorbar(name, function, usual, default):
    """True draws the colorbars with the usual orientation of the drawing (before, True drew nothing in XY and
    gave ValueError in XZ)."""
    found = draw_and_get_colorbars(function, colorbar=True)
    assert found
    assert all(orientation == usual for orientation in found)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
@pytest.mark.parametrize("name, function, usual, default", DRAWINGS, ids=IDS)
def test_orientation(name, function, usual, default, orientation):
    found = draw_and_get_colorbars(function, colorbar=orientation)
    assert found
    assert all(o == orientation for o in found)


@pytest.mark.parametrize(
    "function, old",
    [
        (lambda **kw: scalar_XY().draw(kind="intensity", **kw), "has_colorbar"),
        (lambda **kw: scalar_XYZ().draw_XY(z0=5 * um, **kw), "has_colorbar"),
        (lambda **kw: scalar_XZ().draw(kind="intensity", **kw), "colorbar_kind"),
        (lambda **kw: scalar_XZ().draw_refractive_index(**kw), "colorbar_kind"),
        (lambda **kw: scalar_XYZ().draw_XZ(y0=0, **kw), "colorbar_kind"),
        (lambda **kw: vector_XZ().draw(kind="refractive_index", **kw), "colorbar_kind"),
    ],
)
def test_old_names_still_work(function, old):
    with pytest.warns(DeprecationWarning, match=old):
        found = draw_and_get_colorbars(function, **{old: "horizontal"})
    assert found == ["horizontal"] * len(found) and found


@pytest.mark.parametrize("field", [scalar_XYZ, vector_XYZ])
def test_3D_colorbar(field, monkeypatch):
    pv = pytest.importorskip("pyvista")
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    kind = "refractive_index" if field is scalar_XYZ else "intensity"
    pl = field().draw(kind=kind, drawing="slices", show=False)
    assert len(pl.scalar_bars) > 0
    pl.close()
    pl = field().draw(kind=kind, drawing="slices", show=False, colorbar=False)
    assert len(pl.scalar_bars) == 0
    pl.close()
    with pytest.raises(ValueError, match="colorbar"):
        field().draw(kind=kind, drawing="slices", show=False, colorbar="vertical")
