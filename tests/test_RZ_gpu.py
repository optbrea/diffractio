"""Frames R and RZ in the GPU (device='gpu'): the same results as in the CPU.

The quasi-discrete Hankel transform is a product by a matrix N x N, which stays in the GPU; PWD, WPM (Hankel-WPM of
Scalar_field_RZ and Scalar_field_R), axial_field and RS accept device, as the algorithms of XZ and XYZ.
"""

import numpy as np
import pytest

from diffractio import Diffractio, mm, um
from diffractio.backend import gpu_available

needs_gpu = pytest.mark.skipif(not gpu_available(), reason="CuPy or a GPU are not available")

wavelength = 0.5 * um
RTOL = 1e-9


def close(a, b, rtol=RTOL):
    """Same arrays up to rounding errors, relative to the largest value."""
    a, b = np.asarray(a), np.asarray(b)
    assert type(a) is np.ndarray and type(b) is np.ndarray  # results in the computer memory, not in the GPU
    assert a.shape == b.shape
    return np.abs(a - b).max() <= rtol * max(np.abs(b).max(), 1e-300)


R_LENS = np.linspace(0, 120 * um, 700)


def lens_source(m=0):
    """Lens of focal 1 mm illuminated by a plane wave (m = 0) or by a Laguerre-Gauss beam (m != 0)."""
    r = R_LENS
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength, m=m)
    if m == 0:
        u0.plane_wave()
    else:
        u0.laguerre_beam(w0=30 * um, n=0, z0=0)
    t = Diffractio("scalar", "mask", r=r, wavelength=wavelength, m=m)  # the positions r of the field
    t.lens(focal=1 * mm, radius=100 * um, kind="hyperbolic")
    return u0 * t


@needs_gpu
@pytest.mark.parametrize("m", [0, 2])
def test_PWD_R(m):
    u = lens_source(m)
    one = {device: u.PWD(0.5 * mm, device=device).u for device in ("cpu", "gpu")}
    assert close(one["gpu"], one["cpu"])
    z = np.linspace(0.8 * mm, 1.2 * mm, 37)
    several = {device: u.PWD(z, device=device).u for device in ("cpu", "gpu")}
    assert close(several["gpu"], several["cpu"])


@needs_gpu
def test_PWD_RZ_in_groups():
    """PWD of Scalar_field_RZ, also when the planes are computed in several groups."""
    u0 = lens_source()
    z = np.linspace(0.9 * mm, 1.1 * mm, 50)
    fields = {}
    for device, num_planes in (("cpu", None), ("gpu", None), ("gpu", 7)):
        field = Diffractio("scalar", "field", r=R_LENS, z=z, wavelength=wavelength)
        field.incident_field(u0)
        field.PWD(device=device, num_planes=num_planes)
        fields[device, num_planes] = field.u
    assert close(fields["gpu", None], fields["cpu", None])
    assert close(fields["gpu", 7], fields["cpu", None])


def plano_convex_lens():
    r = np.linspace(0, 60 * um, 600)
    z = np.linspace(0, 120 * um, 241)
    lens = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
    lens.lens(z0=5 * um, aperture_radius=40 * um, radii=(np.inf, -200 * um), thickness=10 * um, refractive_index=1.5)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.plane_wave()
    u0.u[u0.r > 40 * um] = 0
    lens.incident_field(u0)
    return lens


@needs_gpu
@pytest.mark.parametrize("kappa", [0.0, 0.05])
@pytest.mark.parametrize("absorbing_edges", [True, False])
def test_WPM_RZ(kappa, absorbing_edges):
    fields = {}
    for device in ("cpu", "gpu"):
        lens = plano_convex_lens()
        lens.WPM(absorbing_edges=absorbing_edges, kappa=kappa, device=device)
        fields[device] = lens.u
    assert np.abs(fields["cpu"][-1]).max() > 0.1  # light reaches the last plane
    assert close(fields["gpu"], fields["cpu"])


@needs_gpu
def test_WPM_RZ_planes_in_groups():
    """The planes of the field are copied from the GPU in groups: any size of group gives the same field."""
    fields = {}
    for device, num_planes in (("cpu", None), ("gpu", 1), ("gpu", 50), ("gpu", None)):
        lens = plano_convex_lens()
        lens.WPM(device=device, num_planes=num_planes)
        fields[device, num_planes] = lens.u
    for key in (("gpu", 1), ("gpu", 50), ("gpu", None)):
        assert close(fields[key], fields["cpu", None])


def ball_lens(r, z, wavelength):
    """Sphere of radius 30 um and n = 1.5 centred at z = 40 um."""
    return np.where(r**2 + (z - 40 * um) ** 2 < (30 * um) ** 2, 1.5, 1.0)


@needs_gpu
def test_WPM_R_all_outputs():
    r = np.linspace(0, 80 * um, 500)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.gauss_beam(w0=20 * um, z0=0)
    z = np.linspace(0, 150 * um, 301)
    out = {
        device: u0.WPM(
            ball_lens,
            z,
            num_sampling=(128, 61),
            ROI=(np.linspace(0, 10 * um, 64), np.linspace(90 * um, 130 * um, 41)),
            r_pos=0,
            z_pos=100 * um,
            get_u_max=True,
            kappa=0.02,
            device=device,
        )
        for device in ("cpu", "gpu")
    }
    u_last, gv, roi, axis, plane, u_max, z_max = out["gpu"]
    c_last, c_gv, c_roi, c_axis, c_plane, c_max, cz_max = out["cpu"]
    assert close(u_last.u, c_last.u)
    assert close(gv.u, c_gv.u) and close(gv.n, c_gv.n)
    assert close(roi.u, c_roi.u)
    assert close(axis.u, c_axis.u)
    assert close(plane.u, c_plane.u)
    assert close(u_max.u, c_max.u) and z_max == cz_max


@needs_gpu
@pytest.mark.parametrize("kind", ["RS", "spectrum"])
def test_axial_field(kind):
    u = lens_source()
    z = np.linspace(0.9 * mm, 1.1 * mm, 300)
    axis = {device: u.axial_field(z, kind=kind, num_planes=64, device=device).u for device in ("cpu", "gpu")}
    assert close(axis["gpu"], axis["cpu"])


@needs_gpu
@pytest.mark.parametrize("m", [0, 1])
def test_RS(m):
    u = lens_source(m)
    radii = np.linspace(0, 5 * um, 21)
    result = {device: u.RS(1 * mm, radii=radii, device=device) for device in ("cpu", "gpu")}
    assert close(result["gpu"], result["cpu"])


@needs_gpu
def test_default_device():
    """Without device, the default device of diffractio.backend is used."""
    from diffractio import backend

    u = lens_source()
    cpu = u.PWD(1 * mm).u
    backend.set_default_device("gpu")
    try:
        gpu = u.PWD(1 * mm).u
    finally:
        backend.set_default_device("cpu")
    assert close(gpu, cpu)


def test_device_cpu_is_the_default_algorithm():
    """device='cpu' gives exactly the result without device (also without a GPU)."""
    u = lens_source()
    assert np.array_equal(u.PWD(1 * mm, device="cpu").u, u.PWD(1 * mm).u)
    lens_a, lens_b = plano_convex_lens(), plano_convex_lens()
    lens_a.WPM(device="cpu")
    lens_b.WPM()
    assert np.array_equal(lens_a.u, lens_b.u)
