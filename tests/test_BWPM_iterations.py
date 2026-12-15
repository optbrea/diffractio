"""BWPM with multiple reflections (Wende et al., Opt. Express 31, 28874, 2023, eqs. 10-11 and Fig. 2).

Each iteration is a forward pass, which stores the waves reflected backwards at every interface, and a backward
pass, which propagates them and stores the waves reflected forwards, the sources of the next forward pass.
num_iterations=1 is the previous BWPM (one reflection). A slab is a Fabry-Perot etalon: with enough iterations
the reflected and transmitted amplitudes tend to the Airy formulas and R + T to 1.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_optics import fresnel_equations_kx

wavelength = 1 * um
k0 = 2 * np.pi / wavelength
n_slab = 1.5
L = 40 * um
xs = -L / 2 + L / 32 * np.arange(32)
zs = np.linspace(0, 12 * um, 1201)
dz = zs[1] - zs[0]
slab = (zs >= 4 * um) & (zs < 6.5 * um)  # 2.5 um, as in Wende 2023, Fig. 2
thickness = slab.sum() * dz
front = (zs > 1 * um) & (zs < 3 * um)
behind = zs > 8 * um


def slab_BWPM(num_iterations, theta=0.0, polarization="x", n=n_slab, tolerance=None):
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.plane_wave(theta=theta)
    E0 = Diffractio("vector", "field", x=xs, wavelength=wavelength)
    E0.Ex = u0.u if polarization == "x" else np.zeros_like(u0.u)
    E0.Ey = u0.u if polarization == "y" else np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=xs, z=zs, wavelength=wavelength)
    E.incident_field(E0)
    E.n[slab, :] = n
    back = E.BWPM(absorbing_edges=False, num_iterations=num_iterations, tolerance=tolerance, verbose=False)
    return E, back


def airy(theta, polarization, n=n_slab):
    """Amplitudes r, t of the transverse component (Ex for TM, Ey for TE) of a slab in air."""
    kx = np.array([k0 * np.sin(theta)])
    _, _, r_TM, r_TE = fresnel_equations_kx(kx, wavelength, 1.0, n, [0, 0, 1, 1], has_draw=False)
    r12 = (r_TM if polarization == "x" else r_TE)[0]
    r23 = -r12
    kz = k0 * np.sqrt(n**2 - np.sin(theta) ** 2)
    phase = np.exp(2j * kz * thickness)
    r = (r12 + r23 * phase) / (1 + r12 * r23 * phase)
    T = 1 - abs(r) ** 2  # no absorption
    return abs(r), np.sqrt(T)


def amplitudes(E, back, polarization):
    component = "Ex" if polarization == "x" else "Ey"
    reflected = np.abs(getattr(back, component)[front, :]).mean()
    transmitted = np.abs(getattr(E, component)[behind, :]).mean()
    return reflected, transmitted


@pytest.mark.parametrize("polarization", ["x", "y"])
def test_slab_converges_to_airy(polarization):
    E, back = slab_BWPM(num_iterations=6, polarization=polarization)
    r, t = amplitudes(E, back, polarization)
    r_airy, t_airy = airy(0, polarization)
    assert r == pytest.approx(r_airy, abs=5e-3)
    assert t == pytest.approx(t_airy, abs=5e-3)
    assert r**2 + t**2 == pytest.approx(1, abs=5e-3)


@pytest.mark.parametrize("polarization", ["x", "y"])
def test_slab_oblique(polarization):
    theta = np.arcsin(8 * wavelength / L)  # plane wave of the FFT grid, about 11.5 degrees
    E, back = slab_BWPM(num_iterations=6, theta=theta, polarization=polarization)
    r, t = amplitudes(E, back, polarization)
    r_airy, t_airy = airy(theta, polarization)
    assert r == pytest.approx(r_airy, abs=5e-3)
    assert t == pytest.approx(t_airy, abs=5e-3)  # the same angle in front and behind: transverse amplitudes


def test_error_decreases_with_iterations():
    """|R + T - 1| decreases with the number of iterations (Wende 2023, Fig. 2c), for a high index slab."""
    errors = []
    for num in (1, 2, 4, 8):
        E, back = slab_BWPM(num_iterations=num, n=3.5)
        r, t = amplitudes(E, back, "x")
        errors.append(abs(r**2 + t**2 - 1))
    assert all(b < a for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 2e-3


def test_one_iteration_is_single_reflection():
    """num_iterations=1 (default): the reflected wave is r12 + t12 r23 t21 e^{2i delta}, without the echoes."""
    E1, back1 = slab_BWPM(num_iterations=1)
    E_default = Diffractio("vector", "field", x=xs, z=zs, wavelength=wavelength)
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.plane_wave()
    E0 = Diffractio("vector", "field", x=xs, wavelength=wavelength)
    E0.Ex, E0.Ey = u0.u, np.zeros_like(u0.u)
    E_default.incident_field(E0)
    E_default.n[slab, :] = n_slab
    back_default = E_default.BWPM(absorbing_edges=False, verbose=False)
    np.testing.assert_allclose(back1.Ex, back_default.Ex, atol=1e-12)
    np.testing.assert_allclose(E1.Ex, E_default.Ex, atol=1e-12)


def test_tolerance_stops_early():
    """With tolerance, the loop stops when the power of the new reflected sources is below it."""
    E, back = slab_BWPM(num_iterations=50, tolerance=1e-6)
    assert E.BWPM_iterations < 50
    r, t = amplitudes(E, back, "x")
    assert r**2 + t**2 == pytest.approx(1, abs=5e-3)


def tmm_r(indexes, thicknesses, wavelength):
    """Normal incidence: amplitude reflection of a stack in air (characteristic matrices)."""
    k = 2 * np.pi / wavelength
    M = np.eye(2, dtype=complex)
    for n, d in zip(indexes, thicknesses):
        delta = n * k * d
        M = M @ np.array([[np.cos(delta), -1j * np.sin(delta) / n], [-1j * n * np.sin(delta), np.cos(delta)]])
    B, C = M @ np.array([1, 1])
    return (B - C) / (B + C)


def bragg_mirror(wavelength_incident, solver, num_iterations):
    """5 pairs of quarter wave layers (2.3 and 1.38) designed for 1 um."""
    x = -10 * um + 20 * um / 16 * np.arange(16)
    dz_ = 0.005 * um
    z = np.arange(0, 6 * um, dz_)
    n = np.ones_like(z)
    position, layers = 1 * um, []
    for _ in range(5):
        for index in (2.3, 1.38):
            thickness_layer = 1 * um / (4 * index)
            inside = (z >= position) & (z < position + thickness_layer)
            n[inside] = index
            layers.append((index, inside.sum() * dz_))
            position += thickness_layer
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength_incident)
    u0.plane_wave()
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength_incident)
    E0.Ex, E0.Ey = u0.u, np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength_incident)
    E.incident_field(E0)
    E.n = np.repeat(n[:, None], len(x), axis=1).astype(complex)
    back = E.BWPM(absorbing_edges=False, num_iterations=num_iterations, solver=solver)
    R = np.abs(back.Ex[(z > 0.2 * um) & (z < 0.8 * um)]).mean() ** 2
    T = np.abs(E.Ex[z > position + 0.5 * um]).mean() ** 2
    R_tmm = abs(tmm_r(*zip(*layers), wavelength_incident)) ** 2
    return R, T, R_tmm


@pytest.mark.parametrize("wavelength_incident", [1 * um, 0.85 * um])
def test_bragg_mirror_gmres(wavelength_incident):
    """A Bragg mirror against the transfer matrices: the reflections of the layers add in phase."""
    R, T, R_tmm = bragg_mirror(wavelength_incident, "gmres", 40)
    assert R == pytest.approx(R_tmm, abs=1e-4)
    assert R + T == pytest.approx(1, abs=1e-4)


def test_bragg_mirror_series_diverges():
    """One pass already reflects |sum r| > 1: the series diverges and warns."""
    with pytest.warns(UserWarning, match="diverges"):
        bragg_mirror(1 * um, "series", 10)


def test_slab_gmres_same_as_series():
    E_series, back_series = slab_BWPM(num_iterations=10, n=3.5)
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.plane_wave()
    E0 = Diffractio("vector", "field", x=xs, wavelength=wavelength)
    E0.Ex, E0.Ey = u0.u, np.zeros_like(u0.u)
    E = Diffractio("vector", "field", x=xs, z=zs, wavelength=wavelength)
    E.incident_field(E0)
    E.n[slab, :] = 3.5
    back = E.BWPM(absorbing_edges=False, num_iterations=20, solver="gmres", tolerance=1e-8)
    assert E.BWPM_iterations < 10
    np.testing.assert_allclose(back.Ex, back_series.Ex, atol=2e-3)
    np.testing.assert_allclose(E.Ex, E_series.Ex, atol=2e-3)
