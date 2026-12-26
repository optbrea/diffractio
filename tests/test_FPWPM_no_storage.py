"""Vector_field_XY.FPWPM (plane by plane, without the volume) gives the field of Vector_field_XYZ.FPWPM, and the
coefficients kept by schmidt_kernel do not change the result."""

import numpy as np
import pytest

from diffractio import Diffractio, degrees, um, vector_fields_XZ
from diffractio.backend import gpu_available

wavelength = 0.6 * um
names = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
devices = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not gpu_available(), reason="without GPU"))]

x = np.linspace(-6, 6, 96)
y = np.linspace(-5, 5, 80)
z = np.linspace(0, 6, 101)


def ball(x, y, z, wavelength):
    X, Y, Z = np.meshgrid(x, y, z)
    return np.where(X**2 + Y**2 + (Z - 3) ** 2 < 2.3**2, 1.5, 1.0)


def incident():
    E0 = Diffractio("vector", "field", x=x, y=y, wavelength=wavelength)
    X, Y = np.meshgrid(x, y)
    E0.Ex = np.exp(-(X**2 + Y**2) / 3**2) * np.exp(2j * np.pi / wavelength * np.sin(10 * degrees) * X)
    E0.Ey = 0.5j * E0.Ex
    return E0


def volume(absorbing_edges, kappa=0.0):
    E = Diffractio("vector", "field", x=x, y=y, z=z, wavelength=wavelength)
    E.n = np.moveaxis(ball(x, y, z, wavelength), -1, 0).astype(complex)
    E.incident_field(incident())
    E.FPWPM(absorbing_edges=absorbing_edges, kappa=kappa)
    return E


def assert_same(plane, E, index):
    for name in names:
        exact = getattr(E, name)[index]
        np.testing.assert_allclose(getattr(plane, name), exact, atol=1e-10 * np.abs(getattr(E, name)).max())


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("absorbing_edges, kappa", [(True, 0.0), (False, 0.05), ("outside", 0.0)])
def test_same_as_volume(absorbing_edges, kappa, device):
    E = volume(absorbing_edges, kappa)
    roi = x[20:60:3], y[10:50:2], z[[7, 8, 50, 100]]
    output = incident().FPWPM(
        ball, z, num_sampling=(12, 10, 5), ROI=roi, r_pos=(x[40], y[30]), z_pos=z[33],
        absorbing_edges=absorbing_edges, kappa=kappa, device=device,
    )  # fmt: skip
    assert_same(output.last, E, -1)
    assert_same(output.plane, E, 33)
    np.testing.assert_array_equal(output.plane.n, E.n[33])
    assert_same(output.roi, E, np.ix_([7, 8, 50, 100], range(10, 50, 2), range(20, 60, 3)))
    for name in ("Ex", "Ey", "Ez"):
        np.testing.assert_allclose(getattr(output.axis, name), getattr(E, name)[:, 30, 40], atol=1e-10)
    j = np.argmax(E.intensity().max(axis=(1, 2)))
    assert output.z_max == z[j]
    assert_same(output.maximum, E, j)
    assert output.global_view.Hy.shape == (5, 10, 12)
    np.testing.assert_allclose(output.global_view.Ex[-1, 0, 0], E.Ex[-1, 0, 0], atol=1e-10)

    # only Ex and Ey at the steps
    fast = incident().FPWPM(ball, z, get_maximum=False, absorbing_edges=absorbing_edges, kappa=kappa, device=device)
    assert_same(fast.last, E, -1)
    assert fast.global_view is fast.roi is fast.axis is fast.plane is fast.maximum is fast.z_max is None


def test_homogeneous_number_and_wrong_shape():
    output = incident().FPWPM(lambda x, y, z, wavelength: 1.0, z[:5], absorbing_edges=False)
    np.testing.assert_allclose(np.abs(output.last.Ex).sum(), np.abs(incident().Ex).sum(), rtol=0.01)
    assert output.z_max is not None
    with pytest.raises(ValueError, match="shape"):
        incident().FPWPM(lambda x, y, z, wavelength: np.ones((len(x), len(y))), z[:5])


def test_warns_large_step():
    with pytest.warns(UserWarning, match="dz = .* too large"):
        incident().FPWPM(ball, z[::10], get_maximum=False)


@pytest.mark.parametrize("device", devices)
def test_to_rays(device):
    E = volume(False)
    output = incident().FPWPM(ball, z[:3], absorbing_edges=False, device=device)
    rays, reference = output.last.to_rays(z0=z[2]), E.to_rays(z0=z[2])
    np.testing.assert_allclose(rays.position, reference.position)
    np.testing.assert_allclose(rays.direction, reference.direction, atol=1e-9)
    with pytest.raises(ValueError, match="needs the fields"):
        incident().to_rays()


@pytest.mark.parametrize("full", [True, False])
def test_cache_full(monkeypatch, full):
    """Without memory for the coefficients they are computed at each step, with the same result."""
    E = volume(True)
    if full:
        monkeypatch.setattr(vector_fields_XZ, "_fits_in_cache", lambda *args: False)
    assert_same(incident().FPWPM(ball, z).last, E, -1)
