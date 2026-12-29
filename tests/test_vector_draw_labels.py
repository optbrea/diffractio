"""Labels and color limits of the vector drawings.

- Every colorbar says the magnitude and its units (SI: E in V/m, H in A/m, S in W/m2, u in J/m3), or that the
  scale is logarithmic or normalized; the axes say the position in um, all with the same format.
- B117: the symmetric limits of signed fields (E, H) used max(.) instead of max|.|: a component mostly
  negative (H_y = -E_x / Z0) was drawn saturated.
- B118: Vector_field_XZ.draw('ellipses') and Vector_field_XY.draw('ellipses') failed (IndexError) with fewer points than ellipses (31 by default).
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 0.6328 * um
x = np.linspace(-20 * um, 20 * um, 64)
z = np.linspace(0, 10 * um, 16)
Z0 = 376.73


def field_XY():
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=8 * um, z0=0)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u0, v=(1, 0.5j))
    E.Hx, E.Hy, E.Hz = -E.Ey / Z0, -E.Ex / Z0, 0 * E.Ex  # H_y mostly negative
    return E


def field_XZ():
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=8 * um, z0=0)
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex, E0.Ey = -u0.u, 0.5j * u0.u  # E_x mostly negative at z = 0
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E.incident_field(E0)
    E.FPWPM(verbose=False)
    E.Ex = -np.abs(E.Ex)  # E_x negative everywhere
    return E


def images_of(figure):
    return [ax.images[0] for ax in figure.axes if ax.images and ax.get_label() != "<colorbar>"]


def test_symmetric_limits_XY_EH():
    plt.close("all")
    E = field_XY()
    E.draw(kind="EH")
    images = images_of(plt.gcf())
    H_abs_max = np.abs(np.real(E.Hy)).max()
    assert images[4].get_clim() == pytest.approx((-H_abs_max, H_abs_max), rel=1e-6)  # H_y
    plt.close("all")


def test_symmetric_limits_XZ_E():
    plt.close("all")
    E = field_XZ()
    E.draw(kind="E")
    images = images_of(plt.gcf())
    E_abs_max = np.abs(np.real(E.Ex)).max()
    assert images[0].get_clim() == pytest.approx((-E_abs_max, E_abs_max), rel=1e-6)
    plt.close("all")


KINDS_XY = ["intensity", "intensities", "intensities_rz", "phases", "EH", "E2H2", "fields", "stokes",
            "param_ellipses", "ellipses"]
KINDS_XZ = ["intensity", "intensities", "phases", "fields", "E", "H", "EH", "E2H2", "poynting_vector",
            "poynting_vector_averaged", "poynting_total", "energy_density", "irradiance", "current",
            "current_total", "absorption", "stokes", "ellipses",
            "param_ellipses", "refractive_index", "directions", "arrows"]
AXIS_LABELS = {"", r"x ($\mu$m)", r"y ($\mu$m)", r"z ($\mu$m)"}


def colorbar_and_axis_labels(field, kind, **kwargs):
    plt.close("all")
    field.draw(kind=kind, **kwargs)
    colorbars, axes = [], []
    for number in plt.get_fignums():
        for ax in plt.figure(number).axes:
            if ax.get_label() == "<colorbar>":
                colorbars.append(ax.get_xlabel() or ax.get_ylabel())
            else:
                axes += [ax.get_xlabel(), ax.get_ylabel()]
    plt.close("all")
    return colorbars, axes


@pytest.mark.parametrize("frame, kind", [("XY", k) for k in KINDS_XY] + [("XZ", k) for k in KINDS_XZ])
def test_every_colorbar_has_a_label(frame, kind):
    field = field_XY() if frame == "XY" else field_XZ()
    colorbars, axes = colorbar_and_axis_labels(field, kind)
    assert colorbars and all(colorbars), colorbars
    assert set(axes) <= AXIS_LABELS, set(axes) - AXIS_LABELS


def test_units_and_scales():
    field = field_XZ()
    assert colorbar_and_axis_labels(field, "intensity")[0] == [r"$|E|^2$ (V$^2$/m$^2$)"]
    assert colorbar_and_axis_labels(field, "intensity", logarithm=2)[0] == [r"$|E|^2$ (log, 2 decades)"]
    assert colorbar_and_axis_labels(field, "intensity", normalize="maximum")[0] == [r"$|E|^2$ (normalized)"]
    assert colorbar_and_axis_labels(field, "EH")[0] == [r"Re($E_i$) (V/m)", r"Re($H_i$) (A/m)"]
    assert colorbar_and_axis_labels(field, "energy_density")[0] == [r"$\langle u \rangle$ (J/m$^3$)"]


@pytest.mark.parametrize("frame", ["XY", "XZ"])
def test_ellipses_with_few_points(frame):
    """B118: more ellipses than points."""
    plt.close("all")
    field = field_XY() if frame == "XY" else field_XZ()
    field.draw(kind="ellipses", num_ellipses=(100, 100))
    plt.close("all")


def test_phase_y_masked_with_its_own_intensity():
    """B116: Vector_field_XZ.draw('phases') hid the phase of Ey where Ex had no light (intensity of Ex used)."""
    plt.close("all")
    u_left = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u_left.gauss_beam(x0=-10 * um, w0=3 * um, z0=0)
    u_right = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u_right.gauss_beam(x0=10 * um, w0=3 * um, z0=0)
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    E0.Ex, E0.Ey = u_left.u, np.exp(1j) * u_right.u
    E = Diffractio("vector", "field", x=x, z=z[:2], wavelength=wavelength)
    E.incident_field(E0)
    E.FPWPM(verbose=False)
    E.draw(kind="phases")
    phase_y = np.asarray(images_of(plt.gcf())[1].get_array())  # (x, z)
    ix = np.argmin(np.abs(x - 10 * um))
    assert np.abs(phase_y[ix, 0]) > 10  # degrees: Ey has light here
    plt.close("all")


def test_component_without_light_is_dark():
    """B119: in intensities_rz, I_z had its own scale, so a component without light (Ez = 0) was drawn with
    the color of the middle of the colormap (limits (0, 0)). Now I_r and I_z share the scale."""
    plt.close("all")
    E = field_XY()
    E.Ez = 0 * E.Ex
    E.draw(kind="intensities_rz")
    images = images_of(plt.gcf())
    assert images[1].get_clim() == images[0].get_clim()
    assert images[1].get_clim()[1] > 0
    plt.close("all")


def overlapping_texts(figure):
    """Texts of the images (axis x label, ticks, title) and images covered by a colorbar."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    colorbars = [ax for ax in figure.axes if ax.get_label() == "<colorbar>"]
    panels = [ax for ax in figure.axes if ax.get_label() != "<colorbar>"]
    found = []
    for colorbar in colorbars:
        box = colorbar.get_tightbbox(renderer)
        for ax in panels:
            texts = [ax.xaxis.label, ax.title, *ax.get_xticklabels()]
            found += [t.get_text() for t in texts if t.get_text() and t.get_window_extent(renderer).overlaps(box)]
            if ax.get_window_extent(renderer).overlaps(colorbar.get_window_extent(renderer)):
                found.append(f"image {ax.get_title()!r}")
    return found


@pytest.mark.parametrize("frame, kind", [("XY", k) for k in KINDS_XY] + [("XZ", k) for k in KINDS_XZ])
def test_colorbars_horizontal_and_not_overlapping(frame, kind):
    """The colorbars are horizontal, below the images, and do not cover the labels of the axes. The XY
    drawings of one image (intensity, ellipses) have a vertical colorbar at its right (B180)."""
    plt.close("all")
    field = field_XY() if frame == "XY" else field_XZ()
    field.draw(kind=kind)
    figure = plt.gcf()
    vertical = frame == "XY" and kind in ("intensity", "ellipses")
    for colorbar in (ax for ax in figure.axes if ax.get_label() == "<colorbar>"):
        position = colorbar.get_position()
        assert (position.height > position.width) if vertical else (position.width > position.height)
    assert overlapping_texts(figure) == []
    plt.close("all")


def test_XZ_draw_H():
    """kind='H': real part of Hx, Hy, Hz with symmetric limits and units of H; 'E' does not need H."""
    plt.close("all")
    E = field_XZ()
    E.Hx, E.Hy, E.Hz = 0.002 * E.Ey, 0.001 * E.Ex, 0 * E.Ex
    E.draw(kind="H")
    images = images_of(plt.gcf())
    H_max = max(np.abs(np.real(h)).max() for h in (E.Hx, E.Hy))
    assert images[1].get_clim() == pytest.approx((-H_max, H_max), rel=1e-6)
    assert np.allclose(np.asarray(images[1].get_array()), np.real(E.Hy).T)
    E.Hx = E.Hy = E.Hz = None
    E.draw(kind="E")
    with pytest.raises(ValueError):
        E.draw(kind="H")
    plt.close("all")


@pytest.mark.parametrize("field", [field_XY, field_XZ])
@pytest.mark.parametrize("layout, shape", [(None, (1, 4)), ("2x2", (2, 2)), ((2, 2), (2, 2)), ("4x1", (4, 1))])
def test_layout_of_stokes(field, layout, shape):
    plt.close("all")
    axes = field().draw(kind="stokes", layout=layout)
    grid = axes[0].get_subplotspec().get_gridspec()
    assert (grid.nrows, grid.ncols) == shape
    assert [ax.get_title() for ax in axes] == [f"$S_{i}$" for i in range(4)]
    with pytest.raises(ValueError, match="layout"):
        field().draw(kind="stokes", layout=(1, 3))
    plt.close("all")
