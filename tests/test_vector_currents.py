"""Currents and absorbed power of the vector fields: get and draw of 'current', 'current_total' and 'absorption'.

With the phasors e^{-i w t} of diffractio, a material of refractive index n in a background n_b has the current
    J = -i w eps0 (n^2 - n_b^2) E       (A/m^2),   zero out of the objects
so that curl H = -i w eps0 n_b^2 E + J. The time average of the absorbed power is
    q = 1/2 w eps0 Im(n^2) |E|^2        (W/m^3) = 1/2 Re(J . E*) in a background without absorption.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.constants import c as c_light
from scipy.constants import epsilon_0 as eps0
from scipy.constants import mu_0 as mu0
from scipy.integrate import trapezoid

from diffractio import Diffractio, um
from diffractio.rigorous import cylinder, cylinder_efficiencies

Z0 = np.sqrt(mu0 / eps0)
METER = 1e-6  # the lengths of diffractio are in um

wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength
omega = c_light * k0 / METER
GOLD = 0.18 + 3.43j


def slab_wave(n, n_background=1.0):
    """Plane wave along z, polarized along x, in a homogeneous medium n."""
    x = np.linspace(-1 * um, 1 * um, 16)
    z = np.linspace(0, 1 * um, 2001)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength, n_background=n_background)
    wave = np.exp(1j * n * k0 * E.Z)
    E.Ex, E.Ey, E.Ez = wave, 0 * wave, 0 * wave
    E.Hx, E.Hy, E.Hz = 0 * wave, n / Z0 * wave, 0 * wave
    E.n = n * np.ones_like(wave)
    return E


@pytest.mark.parametrize("n_background", [1.0, 1.33])
def test_current_is_the_source_of_the_ampere_law(n_background):
    """curl H + i w eps0 n_b^2 E = J, with the derivative of H computed numerically (sign and units of J)."""
    E = slab_wave(1.5 + 0.2j, n_background)
    Jx, Jy, Jz = E.get("current")
    curl_x = -np.gradient(E.Hy, E.z * METER, axis=0, edge_order=2)  # (curl H)_x = -dHy/dz
    expected = curl_x + 1j * omega * eps0 * n_background**2 * E.Ex
    np.testing.assert_allclose(Jx[2:-2], expected[2:-2], rtol=1e-4)
    assert not Jy.any() and not Jz.any()


def test_current_total():
    E = slab_wave(1.5 + 0.2j)
    np.testing.assert_allclose(E.get("current_total"), np.abs(E.get("current")[0]), rtol=1e-12)


def test_no_current_without_object():
    E = slab_wave(1.33, n_background=1.33)
    assert not E.get("current_total").any()
    assert not E.get("absorption").any()


def test_absorption_is_the_work_of_the_field_on_the_current():
    E = slab_wave(1.5 + 0.2j)
    work = 0.5 * np.real(E.get("current")[0] * np.conj(E.Ex))
    q = E.get("absorption")
    assert not np.iscomplexobj(q)
    np.testing.assert_allclose(q, work, rtol=1e-12)


def test_absorption_is_the_flux_lost():
    """Poynting theorem: the integral of q along z is the power that has disappeared."""
    E = slab_wave(1.5 + 0.2j)
    Sz = E.get("irradiance", mode="Sz")[:, 0]
    absorbed = trapezoid(E.get("absorption")[:, 0], E.z * METER)
    np.testing.assert_allclose(absorbed, Sz[0] - Sz[-1], rtol=1e-4)


@pytest.mark.parametrize("polarization", ["TM", "TE"])
@pytest.mark.parametrize("index", [GOLD, 1.5 + 0.05j])
def test_absorption_of_a_cylinder(polarization, index):
    """The absorption added up in the cylinder is that of the Mie coefficients, Q_abs (independent calculation)."""
    radius = 0.3 * um
    # midpoints of a fine grid, only on the cylinder
    N = 1200
    x = (np.arange(N) + 0.5) / N * 2.02 * radius - 1.01 * radius
    E = cylinder(x, x, radius, index, wavelength, polarization=polarization)
    power = E.get("absorption").sum() * ((x[1] - x[0]) * METER) ** 2  # W per meter of cylinder
    incident = 1 / (2 * Z0) * 2 * radius * METER
    _, _, Q_abs = cylinder_efficiencies(radius, index, wavelength, polarization=polarization)
    np.testing.assert_allclose(power / incident, Q_abs, rtol=0.01)


def test_H_is_not_needed():
    E = slab_wave(1.5 + 0.2j)
    E.Hx = E.Hy = E.Hz = None
    for kind in ("current", "current_total", "absorption"):
        E.get(kind)


def test_a_plane_XY_has_no_object():
    """In X, XY and Z there is no volume with refractive index: error, not a matrix of zeros."""
    x = np.linspace(-5 * um, 5 * um, 16)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E.constant_polarization(u=1, v=(1, 0))
    for kind in ("current", "current_total", "absorption"):
        with pytest.raises(ValueError, match="XZ"):
            E.get(kind)


@pytest.mark.parametrize("kind, num_images, unit", [("current", 3, "A/m$^2$"), ("current_total", 1, "A/m$^2$"),
                                                    ("absorption", 1, "W/m$^3$")])
def test_draw_XZ(kind, num_images, unit):
    x = np.linspace(-0.5 * um, 0.5 * um, 64)
    E = cylinder(x, x, 0.3 * um, GOLD, wavelength)
    E.draw(kind, draw_borders=True)
    fig = plt.gcf()
    assert sum(len(ax.images) + len([c for c in ax.collections if hasattr(c, "get_array")]) > 0
               for ax in fig.axes) >= num_images
    assert any(unit in ax.get_xlabel() + ax.get_ylabel() for ax in fig.axes)
    plt.close("all")


def test_XYZ():
    x = np.linspace(-1 * um, 1 * um, 12)
    z = np.linspace(0, 1 * um, 10)
    E = Diffractio("vector", "field", x=x, y=x, z=z, wavelength=wavelength)
    E.Ex = np.ones_like(E.Ex)
    E.n = np.where(E.X > 0, 1.5 + 0.1j, 1.0)
    inside = E.X > 0
    J = E.get("current_total")
    np.testing.assert_allclose(J[inside], omega * eps0 * abs((1.5 + 0.1j) ** 2 - 1), rtol=1e-12)
    assert not J[~inside].any()
    np.testing.assert_allclose(E.get("absorption")[inside], 0.5 * omega * eps0 * 0.3, rtol=1e-12)
