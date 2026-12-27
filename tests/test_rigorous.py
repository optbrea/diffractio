"""Rigorous solutions (diffractio.rigorous) against known results, and between them."""

import numpy as np
import pytest

from diffractio import Diffractio, degrees, um
from diffractio import rigorous as rg
from diffractio.utils_optics import fresnel_equations, transmitances_reflectances
from diffractio.vector_fields_XYZ import Vector_field_XYZ
from diffractio.vector_fields_XZ import Vector_field_XZ

wavelength = 0.6328 * um
k0 = 2 * np.pi / wavelength
silver = 0.06 + 4.2j
angles = np.array([0, 20, 50, 70]) * degrees


# Multilayers -------------------------------------------------------------------------------------


@pytest.mark.parametrize("n1, n2", [(1, 1.5), (1.5, 1), (1, silver), (1 + 1j, 1.5)])
def test_multilayer_one_interface_is_fresnel(n1, n2):
    result = rg.multilayer([n1, n2], [], wavelength, angles)
    assert np.array(result) == pytest.approx(np.array(transmitances_reflectances(angles, wavelength, n1, n2)))
    result = rg.multilayer([n1, n2], [], wavelength, angles, amplitudes=True)
    expected = fresnel_equations(angles, wavelength, n1, n2, has_draw=False)
    assert np.array(result) == pytest.approx(np.array(expected))


def test_multilayer_airy():
    n, d = 3.5, 2.5 * um
    wavelengths = np.linspace(1.2, 1.6, 50)
    r = (1 - n) / (1 + n)
    phase = np.exp(4j * np.pi * n * d / wavelengths)
    expected = np.abs(r * (1 - phase) / (1 - r**2 * phase)) ** 2
    _T_TM, T_TE, R_TM, R_TE = rg.multilayer([1, n, 1], [d], wavelengths)
    assert R_TM == pytest.approx(expected)
    assert R_TE == pytest.approx(expected)
    assert T_TE == pytest.approx(1 - expected)


def test_multilayer_coatings():
    n_ideal = np.sqrt(1.5)
    assert rg.multilayer([1, n_ideal, 1.5], [0.55 / (4 * n_ideal)], 0.55)[3] == pytest.approx(0, abs=1e-15)
    # Bragg mirror of N pairs of quarter-wave layers: R = ((1 - Y) / (1 + Y))**2, with Y = (nH / nL)**(2 N) at air
    n_H, n_L, N = 2.3, 1.38, 6
    n = [1] + [n_H, n_L] * N + [1]
    d = [0.55 / (4 * value) for value in n[1:-1]]
    Y = (n_H / n_L) ** (2 * N)
    assert rg.multilayer(n, d, 0.55)[2] == pytest.approx(((1 - Y) / (1 + Y)) ** 2)


def test_multilayer_energy_and_thick_metal():
    T_TM, T_TE, R_TM, R_TE = rg.multilayer([1, 2, 1.38, 1.5], [0.3, 0.5], wavelength, angles)
    assert T_TM + R_TM == pytest.approx(1)
    assert T_TE + R_TE == pytest.approx(1)
    T_TM, T_TE, R_TM, R_TE = rg.multilayer([1, silver, 1.5], [0.02], wavelength, angles)
    assert np.all(1 - T_TM - R_TM > 0) and np.all(1 - T_TE - R_TE > 0)  # absorption
    thick = rg.multilayer([1, silver, 1.5], [500 * um], wavelength, angles)
    assert thick[0] == pytest.approx(0) and thick[1] == pytest.approx(0)
    assert thick[2] == pytest.approx(transmitances_reflectances(angles, wavelength, 1, silver)[2])


@pytest.mark.parametrize("amplitudes", [False, True])
def test_multilayer_without_layers_has_the_shape_of_wavelength(amplitudes):
    wavelengths = np.linspace(0.4, 0.8, 5)
    results = rg.multilayer([1, 1.5], [], wavelengths, amplitudes=amplitudes)
    for value, expected in zip(results, rg.multilayer([1, 1.5], [], 0.5, amplitudes=amplitudes)):
        assert value.shape == wavelengths.shape
        assert np.allclose(value, expected)
        value[0] = 0  # it is not a read-only view


def test_multilayer_arrays_and_errors():
    index = np.array([1.5, 1.6, 1.7])  # dispersion
    wavelengths = np.array([0.4, 0.5, 0.6])
    R = rg.multilayer([1, index, 1], [1.0], wavelengths, 0.3)[3]
    each = [rg.multilayer([1, n, 1], [1.0], w, 0.3)[3] for n, w in zip(index, wavelengths)]
    assert R == pytest.approx(each)
    assert rg.multilayer([1, 1.5, 1], [1.0], wavelengths[:, None], angles)[0].shape == (3, 4)
    with pytest.raises(ValueError, match="thicknesses"):
        rg.multilayer([1, 1.5, 1], [], wavelength)


# Cylinder and sphere: Maxwell equations and boundary conditions ----------------------------------

x_small = np.linspace(-1.2, 1.2, 241) * um
objects = [(1.5, 1.0), (1.0, 1.33), (silver, 1.0), (1.5 + 0.1j, 1.33)]


def residual_of_maxwell(field, step):
    """Relative error of curl E = i k0 Z0 H and curl H = -i k0 n**2 E / Z0, out of the surface. Arrays (z, x) or (z, y, x)."""

    def curl(F):
        Fx, _Fy, _Fz = F
        dz = [np.gradient(f, step, axis=0, edge_order=2) for f in F]
        dx = [np.gradient(f, step, axis=-1, edge_order=2) for f in F]
        dy = [np.gradient(f, step, axis=1, edge_order=2) if Fx.ndim == 3 else 0 * f for f in F]
        return np.array([dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]])

    E = np.array([field.Ex, field.Ey, field.Ez])
    H = rg.Z0 * np.array([field.Hx, field.Hy, field.Hz])
    uniform = np.ones(field.n.shape, dtype=bool)  # points whose neighbours have the same index
    for axis in range(field.n.ndim):
        for shift in (-1, 1):
            uniform &= np.roll(field.n, shift, axis) == field.n
    uniform[tuple([0, -1] if a == 0 else slice(None) for a in range(field.n.ndim))] = False
    uniform = uniform & (np.arange(field.n.shape[-1]) % (field.n.shape[-1] - 1) != 0)
    if field.n.ndim == 3:
        uniform[:, [0, -1]] = False
    faraday, ampere = curl(E) - 1j * k0 * H, curl(H) + 1j * k0 * field.n**2 * E

    def relative(difference, reference):
        return np.linalg.norm(difference[:, uniform]) / np.linalg.norm(reference[:, uniform])

    return relative(faraday, k0 * H), relative(ampere, k0 * field.n**2 * E)


@pytest.mark.parametrize("polarization", ["TM", "TE"])
@pytest.mark.parametrize("n, n_background", objects)
@pytest.mark.parametrize("function", [rg.cylinder, rg.sphere])
def test_boundary_conditions(function, n, n_background, polarization):
    """At both sides of the surface the tangential E and H are equal, and so is the normal n**2 E."""
    radius, delta = 0.7, 1e-6
    for angle in np.array([10, 60, 130, -75]) * degrees:
        x0, z0 = radius * np.sin(angle), radius * np.cos(angle)
        sides = []
        for r in (radius - delta, radius + delta):
            x = np.array([r * np.sin(angle)])
            z = np.array([r * np.cos(angle)])
            f = function(x, z, radius, n, wavelength, n_background=n_background, polarization=polarization)
            along = np.cos(angle), -np.sin(angle)  # tangent, in the plane
            normal = np.sin(angle), np.cos(angle)
            sides.append(
                [
                    (f.Ex * along[0] + f.Ez * along[1])[0, 0],
                    f.Ey[0, 0],
                    rg.Z0 * (f.Hx * along[0] + f.Hz * along[1])[0, 0],
                    rg.Z0 * f.Hy[0, 0],
                    (f.n**2 * (f.Ex * normal[0] + f.Ez * normal[1]))[0, 0],
                    rg.Z0 * (f.Hx * normal[0] + f.Hz * normal[1])[0, 0],
                ]
            )
        assert np.array(sides[0]) == pytest.approx(np.array(sides[1]), abs=1e-3), (x0, z0)


@pytest.mark.parametrize("polarization", ["TM", "TE"])
@pytest.mark.parametrize("n, n_background", objects)
def test_cylinder_maxwell(n, n_background, polarization):
    field = rg.cylinder(x_small, x_small, 0.7, n, wavelength, n_background, polarization)
    assert isinstance(field, Vector_field_XZ)
    assert max(residual_of_maxwell(field, x_small[1] - x_small[0])) < 0.02


@pytest.mark.parametrize("polarization", ["TM", "TE"])
@pytest.mark.parametrize("n, n_background", [(1.5, 1.0), (1.5 + 0.1j, 1.33)])
def test_sphere_maxwell(n, n_background, polarization):
    s = np.linspace(-0.6, 0.6, 49)
    field = rg.sphere(s, s, 0.4, n, wavelength, y=s, n_background=n_background, polarization=polarization)
    assert isinstance(field, Vector_field_XYZ)
    assert max(residual_of_maxwell(field, s[1] - s[0])) < 0.05
    plane = rg.sphere(s, s, 0.4, n, wavelength, n_background=n_background, polarization=polarization)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "n"):
        assert getattr(plane, name) == pytest.approx(getattr(field, name)[:, 24, :], abs=1e-12)


@pytest.mark.parametrize("function", [rg.cylinder, rg.sphere])
@pytest.mark.parametrize("polarization", ["TM", "TE"])
def test_without_object_is_the_plane_wave(function, polarization):
    n = 1.33
    x, z = np.linspace(-1, 1, 31), np.linspace(-1.5, 1, 41)
    r0 = (0.1, 0.2) if function is rg.cylinder else (0.1, 0.0, 0.2)
    field = function(x, z, 0.5, n, wavelength, n_background=n, polarization=polarization, r0=r0)
    wave = np.exp(1j * k0 * n * field.Z)
    zeros = np.zeros_like(wave)
    if polarization == "TM":
        expected = wave, zeros, zeros, zeros, n * wave, zeros
    else:
        expected = zeros, wave, zeros, -n * wave, zeros, zeros
    for value, reference in zip((field.Ex, field.Ey, field.Ez, field.Hx, field.Hy, field.Hz), expected):
        factor = rg.Z0 if value is field.Hx or value is field.Hy or value is field.Hz else 1
        assert factor * value == pytest.approx(reference, abs=1e-8)


@pytest.mark.parametrize("function", [rg.cylinder, rg.sphere])
def test_position_of_the_object(function):
    r0 = (0.3, -0.2) if function is rg.cylinder else (0.3, 0.0, -0.2)
    x, z = np.linspace(-1, 1, 21), np.linspace(-1, 1, 21)
    moved = function(x, z, 0.4, 1.5, wavelength, r0=r0)
    centered = function(x - 0.3, z + 0.2, 0.4, 1.5, wavelength)
    assert moved.Ex == pytest.approx(centered.Ex * np.exp(-1j * k0 * 0.2))


@pytest.mark.parametrize("function", [rg.cylinder, rg.sphere])
def test_large_metal_is_finite(function):
    """J_n(m k r) overflows in a metal of this size without the scaled functions."""
    x = np.linspace(-40, 40, 41)
    field = function(x, x, 30, silver, wavelength)
    assert np.all(np.isfinite(field.Ex)) and np.all(np.isfinite(field.Hy))
    assert np.abs(field.Ex[20, 20]) == 0  # no light at the center


def test_mie_known_values():
    """Example of Bohren and Huffman (1983), appendix A: Q_ext = Q_sca = 3.10543."""
    Q_ext, Q_sca, _Q_abs = rg.sphere_efficiencies(0.525, 1.55, 0.6328)
    assert Q_ext == pytest.approx(3.10543, abs=1e-5)
    assert Q_sca == pytest.approx(3.10543, abs=1e-5)
    # small spheres: Rayleigh scattering
    size = 0.01
    alpha = (1.5**2 - 1) / (1.5**2 + 2)
    Q_sca = rg.sphere_efficiencies(size / k0, 1.5, wavelength)[1]
    assert Q_sca == pytest.approx(8 / 3 * size**4 * alpha**2, rel=1e-3)
    # large spheres: the extinction tends to 2
    assert rg.sphere_efficiencies(300 * um, 1.5 + 0.1j, wavelength)[0] == pytest.approx(2, abs=0.02)


@pytest.mark.parametrize("n, absorbs", [(1.5, False), (silver, True), (1.5 + 0.05j, True)])
def test_efficiencies_energy(n, absorbs):
    results = [rg.sphere_efficiencies(0.5, n, wavelength, 1.33)]
    results += [rg.cylinder_efficiencies(0.5, n, wavelength, 1.33, polarization) for polarization in ("TM", "TE")]
    for Q_ext, Q_sca, Q_abs in results:
        assert Q_ext == pytest.approx(Q_sca + Q_abs)
        assert Q_abs > 1e-3 if absorbs else Q_abs == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("polarization", ["TM", "TE"])
def test_cylinder_absorption_from_the_field(polarization):
    """The Poynting vector that enters in a circle around the cylinder is Q_abs times the incident one."""
    radius, n = 0.5, 1.5 + 0.05j
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    flux = 0
    for angle in angles:
        x, z = np.array([0.8 * np.sin(angle)]), np.array([0.8 * np.cos(angle)])
        f = rg.cylinder(x, z, radius, n, wavelength, polarization=polarization)
        S_x = np.real(f.Ey * np.conj(f.Hz) - f.Ez * np.conj(f.Hy))
        S_z = np.real(f.Ex * np.conj(f.Hy) - f.Ey * np.conj(f.Hx))
        flux -= rg.Z0 * (S_x * np.sin(angle) + S_z * np.cos(angle))[0, 0] * 0.8 * 2 * np.pi / angles.size
    Q_abs = rg.cylinder_efficiencies(radius, n, wavelength, polarization=polarization)[2]
    assert flux / (2 * radius) == pytest.approx(Q_abs, rel=1e-6)


@pytest.mark.parametrize("polarization", ["TM", "TE"])
def test_cylinder_and_FPWPM(polarization):
    """Low contrast: FPWPM is valid, and gives the same E and H as the exact solution."""
    x, z = np.linspace(-15, 15, 512), np.linspace(-4, 6, 200)
    radius, n = 3 * um, 1.05
    exact = rg.cylinder(x, z, radius, n, wavelength, polarization=polarization)
    u0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    wave = np.exp(1j * k0 * z[0]) * np.ones_like(x, dtype=complex)
    u0.Ex, u0.Ey = (wave, 0 * wave) if polarization == "TM" else (0 * wave, wave)
    field = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    field.incident_field(u0)
    field.n = exact.n
    field.FPWPM(absorbing_edges=False)
    center = np.abs(x) < 6
    for name in ("Ex", "Hy") if polarization == "TM" else ("Ey", "Hx"):
        a, b = getattr(field, name)[:, center], getattr(exact, name)[:, center]
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 0.06, name


@pytest.mark.parametrize("n", [1.5, silver])
@pytest.mark.parametrize("radius", [0.05, 0.3, 5])
@pytest.mark.parametrize("function", [rg.cylinder, rg.sphere])
def test_radial_interpolation(function, radius, n, monkeypatch):
    """The interpolation of the radial functions, for speed, gives the same field as computing them at each point."""
    x, z = np.linspace(-3, 3, 71) * radius, np.linspace(-2.9, 3.1, 70) * radius
    field = function(x, z, radius, n, wavelength)
    monkeypatch.setattr(rg, "_radial_interpolation", lambda radii, k: (radii, lambda values: values))
    direct = function(x, z, radius, n, wavelength)
    for name in ("Ex", "Ez", "Hy"):
        factor = rg.Z0 if name == "Hy" else 1
        assert factor * getattr(field, name) == pytest.approx(factor * getattr(direct, name), abs=1e-8)


def test_polarization_error():
    with pytest.raises(ValueError, match="polarization"):
        rg.cylinder(x_small, x_small, 1, 1.5, wavelength, polarization="s")
    with pytest.raises(ValueError, match="polarization"):
        rg.sphere(x_small, x_small, 1, 1.5, wavelength, polarization="s")


# RCWA --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n2", [1.45, silver])
def test_rcwa_uniform_layers_are_a_multilayer(n2):
    theta = 35 * degrees
    layers = [(0.37, 2.0), (0.2, [(0, 1.3, 1.5)])]
    orders, *efficiencies = rg.rcwa_1d(layers, 1.3, wavelength, 1, n2, theta, 5)
    expected = rg.multilayer([1, 2, 1.5, n2], [0.37, 0.2], wavelength, theta)
    for value, reference in zip(efficiencies, expected):
        assert value[orders == 0][0] == pytest.approx(reference)
        assert np.abs(value[orders != 0]) == pytest.approx(0, abs=1e-20)


def test_rcwa_energy_and_position():
    grating = [(0.5, [(0, 0.4, 1.5)])]
    _orders, T_TM, T_TE, R_TM, R_TE = rg.rcwa_1d(grating, 1.0, wavelength, 1, 1.5, 0.2, 25)
    assert T_TM.sum() + R_TM.sum() == pytest.approx(1)
    assert T_TE.sum() + R_TE.sum() == pytest.approx(1)
    # the efficiencies do not depend on the position of the ridge
    moved = rg.rcwa_1d([(0.5, [(0.83, 1.23, 1.5)])], 1.0, wavelength, 1, 1.5, 0.2, 25)
    assert moved[1] == pytest.approx(T_TM)
    # a layer of the medium n1 does nothing, and a layer can be divided in two
    divided = rg.rcwa_1d([(0.3, 1.0), (0.2, grating[0][1]), (0.3, grating[0][1])], 1.0, wavelength, 1, 1.5, 0.2, 25)
    assert divided[2] == pytest.approx(T_TE)


def test_rcwa_convergence_TM_metal():
    """With the factorization of Li, TM converges in a metallic grating."""
    grating = [(0.1, [(0, 0.5, 0.22 + 6.71j)])]
    R = [rg.rcwa_1d(grating, 1.0, 1.0, 1, 0.22 + 6.71j, 30 * degrees, N, (0, 0, 1, 0))[3].sum() for N in (30, 60)]
    assert R[0] == pytest.approx(R[1], rel=0.01)
    assert 0 < R[1] < 1


def test_rcwa_thin_element_limit():
    """A shallow grating with a large period is a thin phase element, except for the Fresnel losses."""
    n, period = 1.5, 60 * um
    height = wavelength / (2 * (n - 1))  # phase pi: there is no order 0, and the orders +-1 have 4 / pi**2
    orders, T_TM, T_TE, _, _ = rg.rcwa_1d([(height, [(0, period / 2, n)])], period, wavelength, 1, n, 0, 150)
    for T in (T_TM, T_TE):
        assert T[np.abs(orders) == 1] / 0.96 == pytest.approx(4 / np.pi**2, rel=0.03)
        assert T[orders == 0][0] < 0.01


@pytest.mark.parametrize("sign", [1, -1])
def test_rcwa_blazed_direction(sign):
    """The light goes towards the thick part of a prism: height growing with x, positive order."""
    n, period = 1.5, 40 * um
    height = wavelength / (n - 1)
    x = np.array([0, period])
    layers = rg.layers_from_profile(x, [0, height] if sign > 0 else [height, 0], n, 32)
    assert sum(thickness for thickness, _ in layers) == pytest.approx(height)
    orders, _, T_TE, _, _ = rg.rcwa_1d(layers, period, wavelength, 1, n, 0, 90, (0, 1, 0, 0))
    assert orders[np.argmax(T_TE)] == sign
    assert T_TE.max() > 0.85


def test_layers_from_profile():
    x = np.linspace(0, 2, 401)
    layers = rg.layers_from_profile(x, 0.5 - 0.5 * np.cos(np.pi * x), 1.5, 2)
    (t1, top), (t2, bottom) = layers
    assert t1 == t2 == pytest.approx(0.5)
    assert np.array(top) == pytest.approx(np.array([(2 / 3, 4 / 3, 1.5)]), abs=1e-4)
    assert np.array(bottom) == pytest.approx(np.array([(1 / 3, 5 / 3, 1.5)]), abs=1e-4)


def test_rcwa_errors_and_outputs():
    result = rg.rcwa_1d([(0.5, [(0, 0.4, 1.5)])], 1.0, wavelength, outputs=(False, True, False, False))
    assert [value is None for value in result] == [False, True, False, True, True]
    with pytest.raises(ValueError, match="overlap"):
        rg.rcwa_1d([(0.5, [(0, 0.4, 1.5), (0.3, 0.6, 1.5)])], 1.0, wavelength)
    with pytest.raises(ValueError, match="wider"):
        rg.rcwa_1d([(0.5, [(0, 1.4, 1.5)])], 1.0, wavelength)
    with pytest.raises(ValueError, match="x1 < x2"):
        rg.rcwa_1d([(0.5, [(0.4, 0.2, 1.5)])], 1.0, wavelength)
    with pytest.raises(ValueError, match="real"):
        rg.rcwa_1d([(0.5, 1.5)], 1.0, wavelength, n1=1 + 0.1j)
