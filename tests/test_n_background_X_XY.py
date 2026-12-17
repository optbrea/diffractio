# !/usr/bin/env python3

"""Background medium n_background of the scalar X and XY fields (B164).

n_background is the refractive index of the medium where the light propagates up to the observation plane:

* RS propagates in n_background (an explicit n still wins) and CZT always does. The new fields keep n_background.
* The products of fields keep n_background.
* Masks defined by a focal length or by an angle are defined in the medium: the phase of a lens of focal f is
  -k0 n_background r**2 / (2 f).
* Masks defined by a material (refractive_index) have the phase k0 (n - n_background) h: in X, lens_spherical
  used R = (n - n_background) f, but the phase k0 (n - 1) h; in XY n_background was ignored.

With n_background = 1 nothing changes.
"""

import numpy as np
import pytest

from diffractio import Diffractio, degrees, mm, um

wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength
n_b = 1.33


def curvature(r: np.ndarray, phase: np.ndarray) -> float:
    """Coefficient a of phase = a r**2 + b r**4 + c near the axis (the r**4 term of the spherical surfaces is fitted
    apart, so it does not change a)."""
    _, _, a, _, _ = np.polyfit(r, np.unwrap(phase), 4)
    return a


def slope(x: np.ndarray, phase: np.ndarray) -> float:
    """Coefficient a of phase = a x + c."""
    a, _ = np.polyfit(x, np.unwrap(phase), 1)
    return a


def slit_X(n_background: float):
    x = np.linspace(-100 * um, 100 * um, 1024)
    u = Diffractio("scalar", "mask", x=x, wavelength=wavelength, n_background=n_background)
    u.slit(x0=0, size=40 * um)
    return u


def square_XY(n_background: float):
    x = np.linspace(-60 * um, 60 * um, 128)
    u = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength, n_background=n_background)
    u.square(r0=(0, 0), size=30 * um)
    return u


# Propagation


def test_RS_X_propagates_in_n_background():
    u_medium = slit_X(n_b).RS(z=200 * um, verbose=False)
    u_explicit = slit_X(1).RS(z=200 * um, n=n_b, verbose=False)
    assert np.allclose(u_medium.u, u_explicit.u, rtol=0, atol=1e-12)
    assert u_medium.n_background == n_b


def test_RS_X_explicit_n_wins():
    u_explicit = slit_X(n_b).RS(z=200 * um, n=1, verbose=False)
    u_air = slit_X(1).RS(z=200 * um, verbose=False)
    assert np.allclose(u_explicit.u, u_air.u, rtol=0, atol=1e-12)
    assert u_explicit.n_background == 1


def test_CZT_X_propagates_in_n_background():
    """CZT in a medium n is CZT in vacuum with the wavelength in the medium."""
    xout = np.linspace(-80 * um, 80 * um, 256)
    u_medium = slit_X(n_b).CZT(z=500 * um, xout=xout)
    vacuum = slit_X(1)
    vacuum.wavelength = wavelength / n_b
    u_vacuum = vacuum.CZT(z=500 * um, xout=xout)
    assert np.allclose(u_medium.u, u_vacuum.u, rtol=0, atol=1e-12)
    assert u_medium.n_background == n_b


def test_RS_XY_propagates_in_n_background():
    u_medium = square_XY(n_b).RS(z=1 * mm)
    u_explicit = square_XY(1).RS(z=1 * mm, n=n_b)
    assert np.allclose(u_medium.u, u_explicit.u, rtol=0, atol=1e-12)
    assert u_medium.n_background == n_b


def test_CZT_XY_propagates_in_n_background():
    xout = np.linspace(-50 * um, 50 * um, 64)
    u_medium = square_XY(n_b).CZT(z=500 * um, xout=xout, yout=xout)
    vacuum = square_XY(1)
    vacuum.wavelength = wavelength / n_b
    u_vacuum = vacuum.CZT(z=500 * um, xout=xout, yout=xout)
    assert np.allclose(u_medium.u, u_vacuum.u, rtol=0, atol=1e-12)
    assert u_medium.n_background == n_b


@pytest.mark.parametrize("kind", ["X", "XY"])
def test_product_keeps_n_background(kind):
    u = slit_X(n_b) if kind == "X" else square_XY(n_b)
    t = slit_X(n_b) if kind == "X" else square_XY(n_b)
    assert (u * t).n_background == n_b


# Masks defined by a focal length or an angle: defined in the medium


def test_lens_X_paraxial_phase_in_medium():
    x = np.linspace(-50 * um, 50 * um, 1001)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength, n_background=n_b)
    t.lens(x0=0, focal=5 * mm)
    assert curvature(x, np.angle(t.u)) == pytest.approx(-k0 * n_b / (2 * 5 * mm), rel=1e-3)


def test_lens_XY_paraxial_phase_in_medium():
    x = np.linspace(-50 * um, 50 * um, 501)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength, n_background=n_b)
    t.lens(r0=(0, 0), focal=5 * mm)
    row = np.angle(t.u[x.size // 2, :])
    assert curvature(x, row) == pytest.approx(-k0 * n_b / (2 * 5 * mm), rel=1e-3)


def test_lens_cylindrical_XY_paraxial_phase_in_medium():
    x = np.linspace(-50 * um, 50 * um, 501)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength, n_background=n_b)
    t.lens_cylindrical(x0=0, focal=5 * mm, refractive_index=None)
    row = np.angle(t.u[x.size // 2, :])
    assert curvature(x, row) == pytest.approx(-k0 * n_b / (2 * 5 * mm), rel=1e-3)


def test_biprism_fresnel_X_angle_in_medium():
    x = np.linspace(10 * um, 50 * um, 401)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength, n_background=n_b)
    t.biprism_fresnel(angle=1 * degrees, x0=0)
    assert abs(slope(x, np.angle(t.u))) == pytest.approx(k0 * n_b * np.sin(1 * degrees), rel=1e-6)


def test_prism_XY_angle_in_medium():
    x = np.linspace(-50 * um, 50 * um, 201)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength, n_background=n_b)
    t.prism(r0=(0, 0), angle_wedge=1 * degrees)
    row = np.angle(t.u[x.size // 2, :])
    assert slope(x, row) == pytest.approx(k0 * n_b * np.sin(1 * degrees), rel=1e-6)


# Masks defined by a material: phase k0 (n - n_background) h


@pytest.mark.parametrize("n_background", [1.0, n_b])
def test_lens_spherical_X_phase_in_medium(n_background):
    x = np.linspace(-50 * um, 50 * um, 1001)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength, n_background=n_background)
    t.lens_spherical(x0=0, radius=0, focal=5 * mm, refractive_index=1.5)
    assert curvature(x, np.angle(t.u)) == pytest.approx(-k0 * n_background / (2 * 5 * mm), rel=1e-3)


@pytest.mark.parametrize("n_background", [1.0, n_b])
def test_lens_spherical_XY_phase_in_medium(n_background):
    x = np.linspace(-50 * um, 50 * um, 501)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength, n_background=n_background)
    t.lens_spherical(r0=(0, 0), focal=5 * mm, refractive_index=1.5)
    row = np.angle(t.u[x.size // 2, :])
    assert curvature(x, row) == pytest.approx(-k0 * n_background / (2 * 5 * mm), rel=1e-3)


@pytest.mark.parametrize("n_background", [1.0, n_b])
def test_lens_cylindrical_XY_phase_in_medium(n_background):
    x = np.linspace(-50 * um, 50 * um, 501)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength, n_background=n_background)
    t.lens_cylindrical(x0=0, focal=5 * mm, refractive_index=1.5)
    row = np.angle(t.u[x.size // 2, :])
    assert curvature(x, row) == pytest.approx(-k0 * n_background / (2 * 5 * mm), rel=1e-3)


def test_prism_X_material():
    x = np.linspace(-50 * um, 50 * um, 401)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength, n_background=n_b)
    t.prism(x0=0, n=1.5, angle=1 * degrees)
    assert slope(x, np.angle(t.u)) == pytest.approx(k0 * (1.5 - n_b) * np.tan(1 * degrees), rel=1e-6)


def test_mask_from_function_X_material():
    x = np.linspace(-50 * um, 50 * um, 401)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength, n_background=n_b)
    t.mask_from_function(x0=0, index=1.5, f1=0, f2="0.01 * self.x", v_globals={}, radius=0)
    assert slope(x, np.angle(t.u)) == pytest.approx(k0 * (1.5 - n_b) * 0.01, rel=1e-6)


def test_axicon_XY_material():
    x = np.linspace(-50 * um, 50 * um, 401)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=wavelength, n_background=n_b)
    t.axicon(r0=(0, 0), refractive_index=1.5, angle=1 * degrees, radius=100 * um)
    half = np.angle(t.u[x.size // 2, x.size // 2 + 5 :])
    expected = -k0 * (1.5 - n_b) * np.tan(1 * degrees)
    assert slope(x[x.size // 2 + 5 :], half) == pytest.approx(expected, rel=1e-6)


# The focus, measured


@pytest.mark.parametrize("lens", ["lens", "lens_spherical"])
def test_focus_X_in_medium(lens):
    """A lens of focal f in water focuses at f (CZT along the axis, in the medium)."""
    focal = 2 * mm
    x = np.linspace(-160 * um, 160 * um, 4096)
    t = Diffractio("scalar", "mask", x=x, wavelength=wavelength, n_background=n_b)
    if lens == "lens":
        t.lens(x0=0, focal=focal, radius=120 * um)
    else:
        t.lens_spherical(x0=0, radius=120 * um, focal=focal, refractive_index=1.8)
    zs = np.linspace(0.5 * focal, 2 * focal, 601)
    intensity = np.abs(t.CZT(z=zs, xout=0.0).u) ** 2
    assert zs[np.argmax(intensity)] == pytest.approx(focal, rel=0.02)


# Sources: defined in the medium (B164, second part). A source in a medium n is the source in vacuum with the
# wavelength in the medium, wavelength / n: the angles are measured in the medium and the Rayleigh distance is
# pi w0**2 n / wavelength.

sources_X = {
    "plane_wave": dict(A=1, theta=2 * degrees, z0=10 * um),
    "gauss_beam": dict(x0=5 * um, w0=10 * um, z0=300 * um, theta=1 * degrees),
    "super_gauss_beam": dict(x0=0, w0=20 * um, z0=-200 * um, power=4),
    "spherical_wave": dict(A=1, x0=0, z0=-500 * um),
}

sources_XY = {
    "plane_wave": dict(A=1, theta=2 * degrees, phi=30 * degrees),
    "gauss_beam": dict(r0=(0, 0), w0=(10 * um, 15 * um), z0=(300 * um, 100 * um), theta=1 * degrees),
    "spherical_wave": dict(r0=(0, 0), z0=-500 * um),
    "hermite_gauss_beam": dict(r0=(0, 0), A=1, w0=10 * um, n=1, m=2, z=0, z0=200 * um),
    "laguerre_beam": dict(r0=(0, 0), A=1, w0=10 * um, n=1, l=1, z=0, z0=200 * um),
    "bessel_beam": dict(A=1, r0=(0, 0), alpha=1 * degrees, n=0, z0=50 * um),
}


@pytest.mark.parametrize("name", sources_X)
def test_sources_X_in_medium(name):
    x = np.linspace(-60 * um, 60 * um, 512)
    u_medium = Diffractio("scalar", "source", x=x, wavelength=wavelength, n_background=n_b)
    u_vacuum = Diffractio("scalar", "source", x=x, wavelength=wavelength / n_b)
    getattr(u_medium, name)(**sources_X[name])
    getattr(u_vacuum, name)(**sources_X[name])
    assert np.allclose(u_medium.u, u_vacuum.u, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", sources_XY)
def test_sources_XY_in_medium(name):
    x = np.linspace(-60 * um, 60 * um, 128)
    u_medium = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength, n_background=n_b)
    u_vacuum = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength / n_b)
    getattr(u_medium, name)(**sources_XY[name])
    getattr(u_vacuum, name)(**sources_XY[name])
    assert np.allclose(u_medium.u, u_vacuum.u, rtol=1e-12, atol=1e-12)


def test_plane_wave_X_angle_in_medium():
    x = np.linspace(-50 * um, 50 * um, 401)
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength, n_background=n_b)
    u.plane_wave(theta=2 * degrees)
    assert slope(x, np.angle(u.u)) == pytest.approx(k0 * n_b * np.sin(2 * degrees), rel=1e-6)


def test_gauss_beam_X_waist_in_medium():
    """A Gaussian beam with its waist at z0 = 1 mm in water has its waist there (CZT along z, in the medium)."""
    x = np.linspace(-150 * um, 150 * um, 2048)
    u = Diffractio("scalar", "source", x=x, wavelength=wavelength, n_background=n_b)
    u.gauss_beam(x0=0, w0=8 * um, z0=1 * mm)
    zs = np.linspace(0.5 * mm, 1.5 * mm, 201)
    intensity = np.abs(u.CZT(z=zs, xout=0.0).u) ** 2
    assert zs[np.argmax(intensity)] == pytest.approx(1 * mm, abs=10 * um)


# Vector XY fields: VRS and VCZT propagate in n_background


def vector_square(n_background: float):
    x = np.linspace(-60 * um, 60 * um, 128)
    E = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength, n_background=n_background)
    square = square_XY(1).u
    E.Ex = square
    E.Ey = 0.5j * square
    E.Ez = np.zeros_like(square)
    return E


def test_VRS_XY_propagates_in_n_background():
    E_medium = vector_square(n_b).VRS(z=1 * mm)
    E_explicit = vector_square(1).VRS(z=1 * mm, n=n_b)
    for component in ("Ex", "Ey", "Ez"):
        assert np.allclose(getattr(E_medium, component), getattr(E_explicit, component), rtol=0, atol=1e-12)
    assert E_medium.n_background == n_b


def test_VCZT_XY_propagates_in_n_background():
    xout = np.linspace(-50 * um, 50 * um, 64)
    E_medium = vector_square(n_b).VCZT(z=500 * um, xout=xout, yout=xout)
    vacuum = vector_square(1)
    vacuum.wavelength = wavelength / n_b
    E_vacuum = vacuum.VCZT(z=500 * um, xout=xout, yout=xout)
    for component in ("Ex", "Ey", "Ez"):
        assert np.allclose(getattr(E_medium, component), getattr(E_vacuum, component), rtol=0, atol=1e-12)
    assert E_medium.n_background == n_b
