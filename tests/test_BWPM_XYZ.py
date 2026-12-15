"""BWPM in Vector_field_XYZ (Wende et al., Opt. Express 31, 28874, 2023).

In 3D the reflection couples Ex and Ey (2x2 matrix of eqs. 8-9 with kx and ky). Checks independent of it:
- with ky = 0 the field is the same as in Vector_field_XZ;
- a plane wave with (kx, ky) at the bins (3, 4) is the plane wave of the bins (5, 0) rotated: the reflected
  field must be rotated in the same way;
- a slab gives the Airy reflectance, also with multiple reflections and GMRES.
"""

import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

wavelength = 1 * um
k0 = 2 * np.pi / wavelength
L = 20 * um
N = 32
xs = -L / 2 + L / N * np.arange(N)
zs = np.arange(0, 6 * um, 0.02 * um)
interface = zs >= 3 * um
front = (zs > 0.5 * um) & (zs < 2.5 * um)


def plane_wave_XYZ(mx, my, polarization, n=None, num_iterations=1, solver="series"):
    """Plane wave of the FFT bins (mx, my) with transverse polarization (px, py) on the index n(z)."""
    E0 = Diffractio("vector", "field", x=xs, y=xs, wavelength=wavelength)
    wave = np.exp(1j * 2 * np.pi / L * (mx * E0.X + my * E0.Y))
    E0.Ex, E0.Ey = polarization[0] * wave, polarization[1] * wave
    E = Diffractio("vector", "field", x=xs, y=xs, z=zs, wavelength=wavelength)
    E.incident_field(E0)
    E.n[:, :, :] = (np.ones_like(zs) if n is None else n)[None, None, :]
    back = E.BWPM(absorbing_edges=False, num_iterations=num_iterations, solver=solver, tolerance=1e-8)
    return E, back


def test_XYZ_same_as_XZ():
    """ky = 0, TM and TE: the same reflected and total fields as in XZ."""
    n = np.where(interface, 1.5, 1.0)
    for polarization in ((1, 0), (0, 1)):
        E3, back3 = plane_wave_XYZ(5, 0, polarization, n)
        E0 = Diffractio("vector", "field", x=xs, wavelength=wavelength)
        wave = np.exp(1j * 2 * np.pi / L * 5 * xs)
        E0.Ex, E0.Ey = polarization[0] * wave, polarization[1] * wave
        E2 = Diffractio("vector", "field", x=xs, z=zs, wavelength=wavelength)
        E2.incident_field(E0)
        E2.n[:, :] = n[:, None]
        back2 = E2.BWPM(absorbing_edges=False)
        for name in ("Ex", "Ey", "Ez"):
            np.testing.assert_allclose(getattr(back3, name)[0, :, :].T, getattr(back2, name), atol=1e-10)
            np.testing.assert_allclose(getattr(E3, name)[0, :, 1:].T, getattr(E2, name)[1:], atol=1e-10)


@pytest.mark.parametrize("polarization", [(1, 0), (0, 1), (0.6, 0.8j)])
def test_rotation(polarization):
    """Bins (3, 4) = bins (5, 0) rotated by phi = atan2(4, 3): the reflected transverse field rotates too."""
    n = np.where(interface, 1.5, 1.0)
    c, s = 3 / 5, 4 / 5
    _, back0 = plane_wave_XYZ(5, 0, polarization, n)
    rotated = (c * polarization[0] - s * polarization[1], s * polarization[0] + c * polarization[1])
    _, back1 = plane_wave_XYZ(3, 4, rotated, n)
    # amplitudes of the reflected plane waves (constant in x, y after removing the carrier)
    iz = np.argmax(front)
    a0 = np.array([back0.Ex[0, 0, iz], back0.Ey[0, 0, iz], back0.Ez[0, 0, iz]])
    a1 = np.array([back1.Ex[0, 0, iz], back1.Ey[0, 0, iz], back1.Ez[0, 0, iz]])
    expected = np.array([c * a0[0] - s * a0[1], s * a0[0] + c * a0[1], a0[2]])
    np.testing.assert_allclose(a1, expected, atol=1e-10)
    assert np.abs(a0[:2]).max() > 0.1


def airy_R(n, thickness, sin_theta, polarization):
    from diffractio.utils_optics import fresnel_equations_kx

    kx = np.array([k0 * sin_theta])
    _, _, r_TM, r_TE = fresnel_equations_kx(kx, wavelength, 1.0, n, [0, 0, 1, 1], has_draw=False)
    r12 = (r_TM if polarization == "TM" else r_TE)[0]
    phase = np.exp(2j * k0 * np.sqrt(n**2 - sin_theta**2) * thickness)
    return abs((r12 - r12 * phase) / (1 - r12**2 * phase)) ** 2


@pytest.mark.parametrize("solver", ["series", "gmres"])
def test_slab_oblique_mixed(solver):
    """A slab (n = 2.5) and an oblique wave (bins 3, 4) polarized along x, a mixture of TE and TM."""
    slab = (zs >= 2 * um) & (zs < 3.5 * um)
    n = np.where(slab, 2.5, 1.0)
    thickness = slab.sum() * (zs[1] - zs[0])
    E, back = plane_wave_XYZ(3, 4, (1, 0), n, num_iterations=30, solver=solver)
    sin_theta = 5 * wavelength / L
    cos_theta = np.sqrt(1 - sin_theta**2)
    # E = (1, 0) along x: transverse TM part 3/5 (along k_perp = (3, 4) / 5) and TE part 4/5. The whole TM
    # field is its transverse part / cos(theta): |E|^2 = 0.36 / cos^2 + 0.64
    power_TM, power_TE = 0.36 / cos_theta**2, 0.64
    R_TM = airy_R(2.5, thickness, sin_theta, "TM")
    R_TE = airy_R(2.5, thickness, sin_theta, "TE")
    expected = (R_TM * power_TM + R_TE * power_TE) / (power_TM + power_TE)
    before = (zs > 0.2 * um) & (zs < 1.8 * um)
    E2 = np.abs(back.Ex[:, :, before]) ** 2 + np.abs(back.Ey[:, :, before]) ** 2 + np.abs(back.Ez[:, :, before]) ** 2
    assert E2.mean() / (power_TM + power_TE) == pytest.approx(expected, abs=2e-3)


def test_without_interfaces_same_as_FP_WPM():
    """In a homogeneous medium there is nothing to reflect: BWPM gives the FP_WPM field."""
    u0 = Diffractio("scalar", "source", x=xs, y=xs, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=(3 * um, 3 * um), z0=0)
    E0 = Diffractio("vector", "field", x=xs, y=xs, wavelength=wavelength)
    E0.Ex, E0.Ey = u0.u, 0.5j * u0.u
    fields = []
    for method in ("FP_WPM", "BWPM"):
        E = Diffractio("vector", "field", x=xs, y=xs, z=zs[:60], wavelength=wavelength, n_background=1.3)
        E.incident_field(E0)
        getattr(E, method)(absorbing_edges=True)
        fields.append(E)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        np.testing.assert_allclose(getattr(fields[1], name)[:, :, 1:], getattr(fields[0], name)[:, :, 1:], atol=1e-12)
