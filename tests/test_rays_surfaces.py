"""Refraction and reflection of utils_rays.Rays at planes, spheres and cylinders, and the field of the rays."""

import warnings

import numpy as np
import pytest

from diffractio import Diffractio, degrees
from diffractio.utils_rays import Cylinder, Plane, Rays, Sphere, ray_axes
from tests.test_rays import converging, grid, k, wavelength


def rays_from_point(source, directions, distance, n=1.0, jones=(1, 0.5j)):
    """Rays of a spherical wave exp(i k r) / r, at a distance from its source."""
    d = np.asarray(directions, dtype=float)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    ones = np.ones(len(d))
    J = np.tile(np.array(jones, dtype=complex) / np.linalg.norm(jones), (len(d), 1))
    return Rays(
        position=np.asarray(source) + distance * d,
        direction=d,
        power=1.0 * ones,
        irradiance=1.0 * ones,
        jones=J * np.exp(1j * k * n * distance),
        curvature=np.tile(np.eye(2) / distance, (len(d), 1, 1)),
        spread=0 * ones,
        n=n * ones,
        wavelength=wavelength,
    )


def test_backward_axes():
    d = np.random.default_rng(1).normal(size=(50, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    e1, e2 = ray_axes(d)
    np.testing.assert_allclose(np.cross(e1, e2), d, atol=1e-12)
    np.testing.assert_allclose((e1 * d).sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(ray_axes(np.array([0.0, 0, -1])), [[1, 0, 0], [0, -1, 0]], atol=1e-15)


def test_propagate_and_return_through_focus():
    """The change of phase at a focus is undone when the rays go back (in XYZ it is 180 degrees: its sign is not seen)."""
    rays = converging("XZ", 60, grid(50, 1024), np.array([0, 5.0])).to_rays()
    back = rays.propagate(110).propagate(5.0)
    np.testing.assert_allclose(back.jones, rays.jones, atol=1e-6 * np.abs(rays.jones).max())


@pytest.mark.parametrize("angle", [0, 30, 56.3, 80])
@pytest.mark.parametrize("n1, n2", [(1.0, 1.5), (1.5, 1.0)])
def test_plane_fresnel(angle, n1, n2):
    """Directions, amplitudes TE and TM and energy at a plane."""
    theta = angle * degrees
    d = [[np.sin(theta), 0, np.cos(theta)]]
    total = n1 * np.sin(theta) > n2
    for jones, is_te in (((0, 1), True), ((1, 0), False)):
        rays = rays_from_point((0, 0, 0), d, 10, n1, jones)
        reflected = rays.reflect(Plane((0, 0, 20)), n2)
        np.testing.assert_allclose(reflected.direction[0], [np.sin(theta), 0, -np.cos(theta)], atol=1e-12)
        assert reflected.position[0, 2] == pytest.approx(20)
        if total:
            np.testing.assert_allclose(reflected.power, rays.power)
            with pytest.raises(ValueError, match="total internal reflection"):
                rays.refract(Plane((0, 0, 20)), n2)
            continue
        out = rays.refract(Plane((0, 0, 20)), n2)
        ci, ct = np.cos(theta), np.sqrt(1 - (n1 / n2 * np.sin(theta)) ** 2)
        assert out.direction[0, 0] == pytest.approx(n1 / n2 * np.sin(theta))
        if is_te:
            t, r = 2 * n1 * ci / (n1 * ci + n2 * ct), (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
        else:
            t, r = 2 * n1 * ci / (n2 * ci + n1 * ct), (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
        arriving = rays.propagate(20)
        np.testing.assert_allclose(np.linalg.norm(out.E()), np.linalg.norm(arriving.E()) * t)
        np.testing.assert_allclose(np.linalg.norm(reflected.E()), np.linalg.norm(arriving.E()) * abs(r), atol=1e-12)
        # boundary conditions: tangential components of E and H
        for one, two, three in ((arriving.E(), reflected.E(), out.E()), (arriving.H(), reflected.H(), out.H())):
            np.testing.assert_allclose((one + two)[0, :2], three[0, :2], atol=1e-12 * np.abs(one).max())
        assert out.power[0] + reflected.power[0] == pytest.approx(rays.power[0])
        np.testing.assert_allclose(np.linalg.norm(out.direction, axis=1), 1)


@pytest.mark.parametrize("mode", ["refract", "reflect"])
@pytest.mark.parametrize(
    "surface",
    [
        Sphere((3, -5, 90), 40),
        Sphere((3, -5, 10), 45, "back"),
        Cylinder((3, 0, 90), 40),
        Plane((0, 0, 50), (0.3, -0.2, 1)),
    ],
)
def test_curvature_and_phase(surface, mode):
    """Oblique spherical wave: the direction and the phase of a near ray are those of the curvature of the central one,
    and the irradiance follows the area between near rays."""
    h = 1e-4
    centre = np.array([0.12, 0.2, 1.0])
    centre /= np.linalg.norm(centre)
    e1, e2 = ray_axes(centre)
    rays = rays_from_point((-2, 1, 0), [centre, centre + h * e1, centre + h * e2], 20)
    out = getattr(rays, mode)(surface, 1.5)
    out = out._advance(np.full(3, 7.0))
    d, n = out.direction[0], out.n[0]
    e = np.stack(ray_axes(d))
    shift = out.position[1:] - out.position[0]
    across = shift @ e.T  # (rays, axes)
    np.testing.assert_allclose((out.direction[1:] - d) @ e.T, across @ out.curvature[0], atol=5e-3 * h)
    # phase: optical path of each ray, against the local wave of the central one
    path = np.array([np.angle(row @ out.jones[0].conj()) for row in out.jones[1:]])
    local = k * n * (shift @ d + 0.5 * np.einsum("na,ab,nb->n", across, out.curvature[0], across))
    np.testing.assert_allclose(np.angle(np.exp(1j * (path - local))), 0, atol=2e-3)
    # conservation of energy in the tube of three rays
    initial = np.linalg.norm(np.cross(*(rays.position[1:] - rays.position[0])))
    final = abs(np.cross(*(shift - (shift @ d)[:, None] * d)) @ d)
    np.testing.assert_allclose(out.irradiance[0] * final, out.power[0] * initial, rtol=2e-3)


def test_lens_focal_length():
    """Paraxial focal length of a thick lens (lensmaker), and diverging lens with surfaces 'back'."""
    n = 1.5
    for R1, R2, thickness in ((80, -120, 12), (-80, 120, 5), (60, 200, 10)):
        x = np.array([-0.1, 0.05, 0.1])
        rays = rays_from_point((0, 0, -1e9), np.column_stack((x, 0 * x, np.full(3, 1e9))), 1e9)
        rays.position[:] = np.column_stack((x, 0 * x, np.full(3, -30.0)))
        first, second = Sphere.from_vertex((0, 0, 0), R1), Sphere.from_vertex((0, 0, thickness), R2)
        out = rays.refract(first, n).refract(second, 1.0)
        focal = 1 / ((n - 1) * (1 / R1 - 1 / R2 + (n - 1) * thickness / (n * R1 * R2)))
        np.testing.assert_allclose(out.direction[:, 0] / out.direction[:, 2], -x / focal, rtol=1e-3)
        back = focal * (1 - (n - 1) * thickness / (n * R1))
        np.testing.assert_allclose(out.curvature[:, 0, 0], -1 / back, rtol=1e-3)


def test_mirrors():
    """Concave mirror: the light returns to its focus, R / 2 from the vertex. Metal: Fresnel at normal incidence."""
    x = np.array([-0.5, 0.0, 0.5])
    rays = rays_from_point((0, 0, -1e9), np.column_stack((x, 0 * x, np.full(3, 1e9))), 1e9)
    rays.position[:] = np.column_stack((x, 0 * x, np.zeros(3)))
    out = rays.reflect(Sphere((0, 0, 0), 100, "back"), np.inf)
    np.testing.assert_allclose(out.power, rays.power)
    np.testing.assert_allclose(out.propagate(50).position[:, 0], 0, atol=1e-4)
    np.testing.assert_allclose(out.curvature[1], -np.eye(2) / 50, atol=1e-9)
    np.testing.assert_allclose(out.E()[1] + rays._advance(np.full(3, 100.0)).E()[1], 0, atol=1e-6)  # E = 0 there
    metal = 0.14 + 3.7j
    np.testing.assert_allclose(rays.reflect(Plane((0, 0, 9)), metal).power, abs((1 - metal) / (1 + metal)) ** 2)


def test_ball_and_missing_rays():
    """Inside a ball the rays start at the surface; those that do not reach it are removed."""
    ball = Sphere((0, 0, 50), 20)
    x = np.array([0.0, 5, 10, 30])
    rays = rays_from_point((0, 0, -1e9), np.column_stack((x, 0 * x, np.full(4, 1e9))), 1e9)
    rays.position[:] = np.column_stack((x, 0 * x, np.zeros(4)))
    inside = rays.refract(ball, 1.5)
    assert len(inside) == 3
    out = inside.refract(ball, 1.0)
    np.testing.assert_allclose(np.linalg.norm(out.position - [0, 0, 50], axis=1), 20)
    # deviation of a ball: 2 (i - t)
    i = np.arcsin(x[:3] / 20)
    np.testing.assert_allclose(np.arctan2(-out.direction[:, 0], out.direction[:, 2]), 2 * (i - np.arcsin(x[:3] / 30)))
    with pytest.raises(ValueError, match="no ray reaches"):
        rays[3:].refract(ball, 1.5)
    with pytest.raises(ValueError, match="absorption"):
        rays.refract(ball, 1.5 + 0.1j)
    with pytest.raises(ValueError, match="side"):
        Sphere((0, 0, 0), 1, "left")


@pytest.mark.parametrize("frame, num_rays, tolerance", [("XZ", 100, 0.05), ("XYZ", 1600, 0.08)])
def test_to_field(frame, num_rays, tolerance):
    """The field of the rays is that of the wave, E and H, at the same plane, before the focus and after it."""
    x, focal, NA = (grid(226, 3840), 240, 0.3) if frame == "XZ" else (grid(90, 512), 60, 0.6)
    y = None if frame == "XZ" else x
    rays = converging(frame, focal, x, np.array([0, 5, 10.0]), NA).to_rays(num_rays=num_rays, seeds="uniform")
    for z in (0.5 * focal, 1.8 * focal):
        E = converging(frame, focal, x, np.array([0.0, z]), NA)
        F = rays.to_field(x, y, z)
        for names in (("Ex", "Ey", "Ez"), ("Hx", "Hy", "Hz")):
            exact, new = (np.stack([getattr(a, name) for name in names]) for a in (E, F))
            exact = exact[:, -1]
            assert np.linalg.norm(new - exact) < tolerance * np.linalg.norm(exact)


@pytest.mark.parametrize("frame, num_rays, tolerance", [("XZ", 30, 0.015), ("XYZ", 400, 0.03), ("XYZ", 1600, 0.006)])
def test_to_field_power(frame, num_rays, tolerance):
    """The interpolation between the rays does not reduce the maximum nor the power of a Gaussian beam."""
    x = grid(80, 512) if frame == "XZ" else grid(60, 400)
    y = None if frame == "XZ" else x
    r2 = x**2 if frame == "XZ" else x**2 + x[:, None] ** 2
    u = np.exp(-r2 / 9**2) + 0j
    if frame == "XZ":
        E = Diffractio("vector", "field", x=x, z=np.array([0, 0.05, 0.1]), wavelength=wavelength)
        E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    else:
        E = Diffractio("vector", "field", x=x, y=x, z=np.array([0, 0.05, 0.1]), wavelength=wavelength)
        E0 = Diffractio("vector", "field", x=x, y=x, wavelength=wavelength)
    E0.Ex, E0.Ey = u, 0.5j * u
    E.incident_field(E0)
    E.FPWPM(absorbing_edges=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the amplitude changes between neighbouring rays, but their phases agree
        F = E.to_rays(num_rays=num_rays, seeds="uniform").to_field(x, y)
    wave = E.intensity()[-1]
    assert np.sum(F.intensity()) / np.sum(wave) == pytest.approx(1, abs=tolerance)
    assert np.max(F.intensity()) / np.max(wave) == pytest.approx(1, abs=tolerance)


def test_to_field_warnings():
    x = grid(60, 1024)
    rays = converging("XZ", 60, x, np.array([0, 5, 10.0])).to_rays(seeds="uniform")
    with pytest.warns(UserWarning, match="do not agree"):
        rays[::12].to_field(x)
    with pytest.warns(UserWarning, match="step of x is too large"):
        rays.to_field(x[::40])
    with pytest.raises(ValueError, match="same plane"):
        rays.refract(Cylinder((0, 0, 60), 40), 1.5).to_field(x)


@pytest.mark.parametrize("azimuth", [0, 90])
def test_lens_against_FPWPM(azimuth):
    """A beam focused by a glass rod surface (XZ): the field inside the glass, of the rays and of FPWPM, for TM and TE."""
    x, dz = grid(100, 2048), 0.05
    z = np.arange(0, 60, dz)
    surface = Cylinder((0, 0, 110), 100)
    E = Diffractio("vector", "field", x=x, z=z, wavelength=wavelength)
    E0 = Diffractio("vector", "field", x=x, wavelength=wavelength)
    u = np.exp(-((x - 8) ** 2) / 14**2)
    E0.Ex, E0.Ey = u * np.cos(azimuth * degrees) + 0j, u * np.sin(azimuth * degrees) + 0j
    X, Z = np.meshgrid(x, z - dz / 2)  # the index of the plane j is that of the interval before it
    E.n = np.where(X**2 + (Z - 110) ** 2 < 100**2, 1.5, 1.0).astype(complex)
    E.incident_field(E0)
    E.FPWPM(absorbing_edges=False, kappa=0.05)

    rays = E.to_rays(z0=5.0, num_rays=120, seeds="uniform").refract(surface, 1.5)
    F = rays.to_field(x, z=z[-1])
    exact, new = (np.stack([getattr(a, name) for name in ("Ex", "Ey", "Ez")]) for a in (E, F))
    exact = exact[:, -1]
    overlap = np.vdot(new, exact)
    assert abs(np.angle(overlap)) < 0.3
    assert abs(overlap) / np.linalg.norm(new) / np.linalg.norm(exact) > 0.995
    assert np.linalg.norm(new) / np.linalg.norm(exact) == pytest.approx(1, abs=0.03)
