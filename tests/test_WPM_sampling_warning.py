# !/usr/bin/env python3

"""Warning of WPM when the sampling is too coarse (B75, Brenner and Singer 1993, Eq. 11).

WPM takes the refractive index constant in each step dz: an inclined or curved surface becomes a staircase, and with
dz not small compared with wavelength / delta_n the result is wrong without any warning (a glass lens in air with
dz = 1 um and wavelength 0.555 um had no focus). Now WPM, FP_WPM and BWPM warn when dz > wavelength / (10 delta_n),
with delta_n the jump of the index at the inclined or curved surfaces, where the edge of the jump moves laterally
from one plane to the next. Surfaces perpendicular to z (slabs, walls along z, thin masks of one plane) and
structures that do not change along z give no warning.
"""

import warnings

import numpy as np
import pytest

from diffractio import Diffractio, um
from diffractio.utils_math import warn_WPM_sampling

wavelength = 0.555 * um


def sampling_warnings(function) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return [str(w.message) for w in caught if "is too large for the inclined" in str(w.message)]


def lens_XZ(dz: float, kind: str = "scalar"):
    x = np.linspace(-30 * um, 30 * um, 256)
    z = np.arange(0, 40 * um + dz / 2, dz)
    t = Diffractio(kind, "mask" if kind == "scalar" else "field", x=x, z=z, wavelength=wavelength)
    if kind == "scalar":
        t.lens(r0=(0, 5 * um), aperture_radius=20 * um, radii=(30 * um, -30 * um), thickness=12 * um,
               refractive_index=1.5, mask=None)
        u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
        u0.plane_wave()
        t.incident_field(u0)
    return t


def test_dz_too_large_for_a_lens():
    messages = sampling_warnings(lambda: lens_XZ(1 * um).WPM(verbose=False))
    assert any("dz = 1 um is too large" in m for m in messages)


def test_dz_fine_for_a_lens():
    messages = sampling_warnings(lambda: lens_XZ(0.05 * um).WPM(verbose=False))
    assert messages == []


def test_surface_perpendicular_to_z_gives_no_warning():
    """A slab with faces perpendicular to z: no staircase, any dz."""
    x = np.linspace(-30 * um, 30 * um, 256)
    z = np.arange(0, 40 * um, 2 * um)
    t = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    t.layer(r0=(0, 10 * um), depth=10 * um, refractive_index=1.5)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave()
    t.incident_field(u0)
    assert sampling_warnings(lambda: t.WPM(verbose=False)) == []


def test_structure_invariant_in_z_gives_no_warning():
    """A waveguide along z: the index does not change between planes."""
    n = np.ones((100, 256))
    n[:, 100:156] = 1.5
    result = warn_WPM_sampling(n, wavelength, dz=5 * um, axis_z=0, method="WPM")
    assert result["delta_n"] == 0
    assert result["dz_max"] == np.inf


def test_thin_masks_give_no_warning():
    """Thin masks (add_thin_mask) are layers of one plane with faces perpendicular to z: no staircase."""
    x = np.linspace(-100 * um, 100 * um, 1024)
    z = np.linspace(-5 * um, 300 * um, 120)  # dz = 2.6 um
    t_grating = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t_grating.ronchi_grating(x0=0 * um, period=20 * um)
    t_lens = Diffractio("scalar", "mask", x=x, wavelength=wavelength)
    t_lens.lens(x0=0 * um, focal=200 * um)
    u = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength)
    u.add_thin_mask(t_grating, z0=50 * um)
    u.add_thin_mask(t_lens, z0=100 * um)
    assert warn_WPM_sampling(u.n, wavelength, dz=z[1] - z[0], axis_z=0, method="WPM")["delta_n"] == 0


def test_walls_along_z_give_no_warning():
    """A binary grating of some thickness: its walls are parallel to z and its faces perpendicular."""
    n = np.ones((60, 200))
    for i0 in range(0, 200, 40):
        n[20:40, i0 : i0 + 20] = 1.5
    assert warn_WPM_sampling(n, wavelength, dz=1 * um, axis_z=0, method="WPM")["delta_n"] == 0


def test_sphere_XYZ_FP_WPM():
    """A sphere sampled with dz = 2 um in Vector_field_XYZ.FP_WPM."""
    x = np.linspace(-15 * um, 15 * um, 32)
    z = np.arange(0, 30 * um, 2 * um)
    t = Diffractio("scalar", "mask", x=x, y=x, z=z, wavelength=wavelength)
    t.sphere(r0=(0, 0, 15 * um), radius=(8 * um, 8 * um, 8 * um), refractive_index=1.5)
    u0 = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    u0.plane_wave()
    E0 = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E0.constant_polarization(u0, v=(1, 0))
    E = Diffractio("vector", "field", x=x, y=x, z=z, wavelength=wavelength)
    E.n = t.n
    E.incident_field(E0)
    messages = sampling_warnings(lambda: E.FP_WPM(verbose=False))
    assert any("FP_WPM: dz = 2 um" in m for m in messages)


def test_delta_n_of_a_wedge():
    """A wedge of glass (n = 1.5) in water (n = 1.33): delta_n = 0.17 and dz_max = wavelength / 1.7."""
    nz, nx = 50, 200
    n = np.full((nz, nx), 1.33)
    for j in range(nz):
        n[j, : 50 + 2 * j] = 1.5
    result = warn_WPM_sampling(n, wavelength, dz=0.01 * um, axis_z=0, method="WPM")
    assert result["delta_n"] == pytest.approx(0.17)
    assert result["dz_max"] == pytest.approx(wavelength / (10 * 0.17))


def test_axis_z_last():
    """XYZ: z is the last axis of n."""
    n = np.full((20, 30, 40), 1.0)
    for j in range(40):
        n[:, : 5 + j % 20, j] = 1.5
    result = warn_WPM_sampling(n, wavelength, dz=0.01 * um, axis_z=-1, method="WPM")
    assert result["delta_n"] == pytest.approx(0.5)


def test_verbose_prints_the_sampling(capsys):
    """With verbose the sampling is printed, also when dz is fine."""
    lens_XZ(0.05 * um).WPM(verbose=True)
    assert "WPM: dz = 0.05 um, delta_n = 0.5 at inclined or curved surfaces" in capsys.readouterr().out
    n = np.ones((100, 256))
    warn_WPM_sampling(n, wavelength, dz=1 * um, axis_z=0, method="WPM", verbose=True)
    assert "no inclined or curved surfaces" in capsys.readouterr().out
