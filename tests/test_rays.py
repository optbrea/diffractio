"""Rays from a plane of Vector_field_XZ and Vector_field_XYZ (to_rays, utils_rays.Rays)."""

import numpy as np
import pytest

from diffractio import Diffractio, degrees, um
from diffractio.utils_rays import Rays, ray_axes

wavelength = 0.6 * um
k = 2 * np.pi / wavelength


def field(frame, waves, x, z, n=1.0, width=None, y=None):
    """Sum of plane waves (direction, E) at z[0], with a Gaussian envelope of width (um), propagated with FPWPM."""
    axes = {"x": x} if frame == "XZ" else {"x": x, "y": x if y is None else y}
    E = Diffractio("vector", "field", z=z, wavelength=wavelength, n_background=n, **axes)
    E0 = Diffractio("vector", "field", wavelength=wavelength, **axes)
    X, Y = (x, 0) if frame == "XZ" else np.meshgrid(x, axes["y"])
    envelope = np.exp(-(X**2 + Y**2) / width**2)
    E0.Ex = sum(e[0] * np.exp(1j * k * n * (d[0] * X + d[1] * Y)) for d, e in waves) * envelope
    E0.Ey = sum(e[1] * np.exp(1j * k * n * (d[0] * X + d[1] * Y)) for d, e in waves) * envelope
    E.incident_field(E0)
    E.FPWPM(absorbing_edges=False, verbose=False)
    return E


def grid(size, num):
    return (np.arange(num) - num // 2) * size / num


def converging(frame, focal, x, z, NA=0.3):
    """Wave that converges to the axis at a distance focal from z[0], linear polarization at 30 degrees."""
    axes = {"x": x} if frame == "XZ" else {"x": x, "y": x}
    E = Diffractio("vector", "field", z=z, wavelength=wavelength, **axes)
    E0 = Diffractio("vector", "field", wavelength=wavelength, **axes)
    r2 = x**2 if frame == "XZ" else x**2 + x[:, None] ** 2
    u = np.exp(-1j * k * np.sqrt(r2 + focal**2)) * np.exp(-r2 / (0.5 * NA * focal) ** 2)
    E0.Ex, E0.Ey = u * np.cos(30 * degrees), u * np.sin(30 * degrees)
    E.incident_field(E0)
    E.FPWPM(absorbing_edges=False, verbose=False)
    return E


def test_ray_axes():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(50, 3))
    d[:, 2] = np.abs(d[:, 2])
    d /= np.linalg.norm(d, axis=1)[:, None]
    e1, e2 = ray_axes(d)
    np.testing.assert_allclose(np.cross(e1, e2), d, atol=1e-12)
    np.testing.assert_allclose((e1 * d).sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(ray_axes(np.array([0.0, 0, 1]))[0], [1, 0, 0])


@pytest.mark.parametrize("n", [1.0, 1.5])
@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_tilted_beam(frame, n):
    """Direction, index, power and circular polarization of a wide tilted beam."""
    theta, phi = 20 * degrees, (0 if frame == "XZ" else 35 * degrees)
    d = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    e1, e2 = ray_axes(d)
    x = grid(60, 1024) if frame == "XZ" else grid(41, 256)
    E = field(frame, [(d, (e1 + 1j * e2) / np.sqrt(2))], x, np.linspace(0, 3, 13), n, width=14 if frame == "XZ" else 9)
    rays = E.to_rays()
    centre = rays.irradiance > 0.3 * rays.irradiance.max()
    angle = np.arccos(np.clip(rays.direction[centre] @ d, -1, 1))
    # the Poynting vector of circular light has a part of spin, about wavelength / width: 0.6 and 1 degrees here
    assert angle.max() < 1.1 * degrees
    assert rays.spread.max() < 2 * degrees
    np.testing.assert_allclose(rays.n, n)
    jones = rays.jones[centre]
    np.testing.assert_allclose(jones[:, 1] / jones[:, 0], 1j, atol=0.02)
    flux = E.get("poynting_vector_averaged")[2][-1].sum() * (x[1] - x[0]) ** (1 if frame == "XZ" else 2)
    np.testing.assert_allclose(rays.power.sum(), flux, rtol=0.01)


@pytest.mark.parametrize("seeds", ["power", "uniform"])
@pytest.mark.parametrize("frame", ["XZ", "XYZ"])
def test_converging_wave(frame, seeds):
    """All the rays cross at the focus, and the curvature gives its distance."""
    focal = 60 * um
    x = grid(50, 1024) if frame == "XZ" else grid(41, 256)
    E = converging(frame, focal, x, np.linspace(0, 5, 11))
    rays = E.to_rays(seeds=seeds)
    distance = focal - rays.position[:, 2]
    at_focus = rays.position + rays.direction * (distance / rays.direction[:, 2])[:, None]
    bright = rays.irradiance > 0.1 * rays.irradiance.max()
    assert np.abs(at_focus[bright, :2]).max() < 0.5 * um
    radius = np.linalg.norm(rays.position - [0, 0, focal], axis=1)[bright]
    curvatures = np.linalg.eigvalsh(rays.curvature[bright])
    np.testing.assert_allclose(curvatures[:, 0], -1 / radius, rtol=0.05)
    np.testing.assert_allclose(curvatures[:, 1], 0 if frame == "XZ" else -1 / radius, rtol=0.05, atol=1e-6)
    if seeds == "power" and frame == "XZ":
        np.testing.assert_allclose(rays.power, rays.power.mean(), rtol=1e-6)


@pytest.mark.parametrize(
    "frame, NA, x, focal, z_end, tolerance",
    [
        ("XZ", 0.3, grid(226, 3840), 240, 120, 0.02),
        ("XZ", 0.3, grid(226, 3840), 240, 432, 0.045),
        ("XYZ", 0.6, grid(90, 512), 60, 30, 0.035),
        ("XYZ", 0.6, grid(90, 512), 60, 110, 0.09),
    ],
)
def test_propagate_against_FPWPM(frame, NA, x, focal, z_end, tolerance):
    """The field of the propagated rays is that of the wave: amplitude, phase and polarization, before the focus and
    after it, with the change of phase at the focus (-90 degrees in XZ, -180 in XYZ). The Fresnel number is 9; the
    error of geometrical optics is inversely proportional to it."""
    rays = converging(frame, focal, x, np.array([0, 5, 10.0]), NA).to_rays().propagate(z_end)
    E = converging(frame, focal, x, np.array([0.0, z_end]), NA)  # homogeneous medium: only two planes are needed
    index = np.round((rays.position[:, :2] - x[0]) / (x[1] - x[0])).astype(int)
    shift = (x[index] - rays.position[:, :2]) * [1, frame == "XYZ"]  # from the ray to the nearest pixel
    pixel = (-1, index[:, 0]) if frame == "XZ" else (-1, index[:, 1], index[:, 0])
    exact = np.stack([component[pixel] for component in (E.Ex, E.Ey, E.Ez)], axis=1)
    ray_field = rays.E() * np.exp(1j * k * (rays.direction[:, :2] * shift).sum(axis=1))[:, None]
    error = np.linalg.norm(ray_field - exact, axis=1) / np.linalg.norm(exact, axis=1)
    bright = rays.irradiance > 0.3 * rays.irradiance.max()
    assert error[bright].max() < tolerance


@pytest.mark.parametrize("window", [0, 1, 3])
def test_window_without_bias(window):
    """The window does not move the focus, although the intensity changes in it: averaging the Poynting vector, the
    rays crossed 40 % further with a window of 3 um."""
    x = grid(50, 1024)
    rays = converging("XZ", 60 * um, x, np.array([0, 15, 30.0])).to_rays(window=window)
    side = np.abs(rays.position[:, 0]) > 2 * um
    crossing = rays.position[:, 2] - rays.position[:, 0] * rays.direction[:, 2] / rays.direction[:, 0]
    np.testing.assert_allclose(crossing[side], 60 * um, atol=1.5 * um)


def test_crossed_beams_warn():
    """Two waves at +-20 degrees: the mean direction is z, the spread is 20 degrees and there is a warning."""
    d = [np.array([sign * np.sin(20 * degrees), 0, np.cos(20 * degrees)]) for sign in (1, -1)]
    E = field("XZ", [(d[0], (0, 1, 0)), (d[1], (0, 1, 0))], grid(60, 1024), np.linspace(0, 0.5, 6), width=14)
    with pytest.warns(UserWarning, match="spread of directions"):
        rays = E.to_rays()
    bright = rays.irradiance > 0.3 * rays.irradiance.max()
    np.testing.assert_allclose(np.median(rays.spread[bright]), 20 * degrees, rtol=0.1)


def test_save_and_errors(tmp_path):
    E = converging("XZ", 60 * um, grid(50, 512), np.linspace(0, 5, 6))
    rays = E.to_rays(num_rays=20)
    assert len(rays) == 20
    loaded = Rays.load(rays.save_data(str(tmp_path / "rays.npz")))
    np.testing.assert_array_equal(loaded.jones, rays.jones)
    assert loaded.wavelength == wavelength
    names, table = rays.to_table()
    text = np.genfromtxt(rays.save_data(str(tmp_path / "rays.csv")), delimiter=",", names=True)
    assert list(text.dtype.names) == names
    np.testing.assert_allclose(text["J1_real"], table[:, names.index("J1_real")])
    rays.draw(length=20)
    with pytest.raises(ValueError, match="extension"):
        rays.save_data("rays.txt")
    with pytest.raises(ValueError, match="seeds"):
        E.to_rays(seeds="random")
    E.Hx = None
    with pytest.raises(ValueError, match="needs the fields"):
        E.to_rays()
