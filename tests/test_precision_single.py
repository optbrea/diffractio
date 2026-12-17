# !/usr/bin/env python3
"""Single precision (backend.precision): complex64 computation, fields stored in complex128."""

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.backend import get_default_precision, gpu_available, precision, set_default_precision
from diffractio.scalar_fields_XY import _kernel_RS
from diffractio.scalar_masks_XY import Scalar_mask_XY

wavelength = 0.6328 * um
devices = ["cpu"] + (["gpu"] if gpu_available() else [])


def _aperture(num=256):
    x = np.linspace(-100 * um, 100 * um, num)
    t = Scalar_mask_XY(x, x, wavelength)
    t.circle(r0=(0, 0), radius=40 * um)
    return t


def test_precision_context_restores():
    assert get_default_precision() == "double"
    with precision("single"):
        assert get_default_precision() == "single"
    assert get_default_precision() == "double"
    with pytest.raises(ValueError, match="precision"):
        set_default_precision("half")


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("z", [2 * mm, 20 * mm])
def test_RS_XY_single_close_to_double(device, z):
    t = _aperture()
    u_double = t.RS(z=z, verbose=False, device=device)
    with precision("single"):
        u_single = t.RS(z=z, verbose=False, device=device)
    assert u_single.u.dtype == np.complex128  # stored in complex128
    I_double, I_single = np.abs(u_double.u) ** 2, np.abs(u_single.u) ** 2
    assert np.abs(I_single - I_double).max() < 1e-4 * I_double.max()
    bright = I_double > 0.01 * I_double.max()
    phase_error = np.angle(u_single.u * np.conj(u_double.u))[bright]
    assert np.abs(phase_error).max() < 1e-3


@pytest.mark.parametrize("device", devices)
def test_RS_XY_single_with_amplification(device):
    t = _aperture(128)
    u_double = t.RS(z=10 * mm, amplification=(2, 1), verbose=False, device=device)
    with precision("single"):
        u_single = t.RS(z=10 * mm, amplification=(2, 1), verbose=False, device=device)
    assert u_single.u.shape == u_double.u.shape
    assert np.abs(u_single.u - u_double.u).max() < 1e-3 * np.abs(u_double.u).max()


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("sign", [1, -1])
def test_kernel_RS_single_phase_at_large_distances(device, sign):
    """k R ~ 1e6 rad: float32 would round the phase by ~0.1 rad; the large phase is computed in double."""
    from diffractio.backend import get_backend

    bk = get_backend(device)
    x = np.linspace(-500 * um, 500 * um, 101)
    z = np.array([sign * 200 * mm])[:, None, None]
    k = 2 * np.pi / wavelength
    H_double = _kernel_RS(x[None, None, :], x[None, :, None], wavelength, z, 1.0, "z", np, sign)
    with precision("single"):
        X, Y = bk.real(x)[None, None, :], bk.real(x)[None, :, None]
        H_single = bk.to_numpy(_kernel_RS(X, Y, wavelength, bk.asarray(z), 1.0, "z", bk.xp, sign))
    assert H_single.dtype == np.complex64
    assert np.abs(np.angle(H_single * np.conj(H_double))).max() < 1e-3
    assert np.allclose(np.abs(H_single), np.abs(H_double), rtol=1e-4)
    assert k * 200 * mm > 1e6


@pytest.mark.parametrize("device", devices)
def test_RS_XYZ_and_VRS_single_close_to_double(device):
    from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
    from diffractio.vector_sources_XY import Vector_source_XY

    t = _aperture(128)
    z = np.linspace(1 * mm, 3 * mm, 4)
    results = {}
    for value in ("double", "single"):
        with precision(value):
            u = Scalar_field_XYZ(t.x, t.y, z, wavelength)
            u.incident_field(t)
            u.RS(verbose=False, device=device)
            E = Vector_source_XY(t.x, t.y, wavelength)
            E.constant_polarization(u=t, v=(1, 0))
            results[value] = (u.u, E.VRS(z=2 * mm, verbose=False, device=device))
    u_d, E_d = results["double"]
    u_s, E_s = results["single"]
    assert u_s.dtype == np.complex128 and E_s.Ex.dtype == np.complex128
    assert np.abs(u_s - u_d).max() < 1e-3 * np.abs(u_d).max()
    for component in ("Ex", "Ez"):
        a, b = getattr(E_s, component), getattr(E_d, component)
        assert np.abs(a - b).max() < 1e-3 * np.abs(E_d.Ex).max()
