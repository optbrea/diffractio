"""utils_math.evaluate and exp_i: numexpr for large NumPy arrays, NumPy otherwise, with the same results."""

import numpy as np
import pytest

from diffractio import degrees, um, utils_math
from diffractio.scalar_masks_XY import Scalar_mask_XY
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ
from diffractio.scalar_masks_XZ import Scalar_mask_XZ
from diffractio.utils_math import evaluate, exp_i

rng = np.random.default_rng(5)


@pytest.mark.parametrize("size", [10, 300])  # 100 and 90000 elements: NumPy and numexpr
def test_evaluate_as_numpy(size):
    X, Y = rng.random((2, size, size))
    expected = np.sqrt(X**2 + Y**2) * np.exp(1j * X) + np.where(X > Y, 1, 0)
    result = evaluate("sqrt(X**2 + Y**2) * exp(1j * X) + where(X > Y, 1, 0)", dict(X=X, Y=Y))
    np.testing.assert_allclose(result, expected, rtol=1e-13)


def test_evaluate_falls_back_to_eval():
    """Expressions that numexpr cannot compute (np.*, functions of the user) are evaluated with eval."""
    X = rng.random((300, 300))
    np.testing.assert_allclose(
        evaluate("np.sqrt(X) + f(X)", dict(X=X), dict(np=np, f=lambda a: 2 * a)), np.sqrt(X) + 2 * X
    )


def test_evaluate_scalars():
    assert evaluate("a * b + 1", dict(a=2.0, b=3.0)) == 7.0


@pytest.mark.parametrize("size", [10, 300])
@pytest.mark.parametrize("kind", ["real", "complex"])
def test_exp_i(size, kind):
    phase = rng.random((size, size)) * 20
    if kind == "complex":
        phase = phase + 0.1j * rng.random((size, size))
    np.testing.assert_allclose(exp_i(phase), np.exp(1j * phase), rtol=1e-13, atol=1e-15)
    assert exp_i(0.5) == pytest.approx(np.exp(0.5j))


def masks_XY():
    x = np.linspace(-100 * um, 100 * um, 128)
    results = {}
    t = Scalar_mask_XY(x=x, y=x, wavelength=0.6328 * um)
    t.lens(r0=(5 * um, 0), focal=(2000 * um, 3000 * um), radius=80 * um, angle=20 * degrees)
    results["lens"] = t.u.copy()
    t.axicon(r0=(0, 0), radius=80 * um, angle=1 * degrees, refractive_index=1.5)
    results["axicon"] = t.u.copy()
    t.lens_spherical(r0=(0, 0), radius=80 * um, focal=2000 * um, refractive_index=1.5)
    results["lens_spherical"] = t.u.copy()
    t.prism(r0=(0, 0), angle_wedge=1 * degrees, angle=10 * degrees)
    results["prism"] = t.u.copy()
    t.fresnel_lens(r0=(0, 0), focal=2000 * um, radius=80 * um, kind="phase", phase=np.pi)
    results["fresnel_lens"] = t.u.copy()
    return results


def masks_XYZ():
    x = np.linspace(-30 * um, 30 * um, 48)
    results = {}
    rotation = dict(kind="axis", point=(0, 0, 0), axis=(1, 1, 0), angle=25 * degrees)
    for name, call in {
        "sphere": lambda t: t.sphere(
            r0=(2 * um, 0, 0), radius=(12 * um, 9 * um, 10 * um), refractive_index=1.5, rotation=rotation
        ),
        "cube": lambda t: t.cube(
            r0=(0, 1 * um, 0), size=(20 * um, 14 * um, 10 * um), refractive_index=1.5, rotation=rotation
        ),
        "cylinder": lambda t: t.cylinder(
            r0=(0, 0, 3 * um), radius=(8 * um, 6 * um), length=30 * um, refractive_index=1.5, rotation=rotation
        ),
        "lens": lambda t: t.lens(
            r0=(0, 0, -5 * um),
            aperture_radius=20 * um,
            radii=(40 * um, -40 * um),
            thickness=10 * um,
            refractive_index=1.5,
        ),
    }.items():
        t = Scalar_mask_XYZ(x=x, y=x, z=x, wavelength=0.6328 * um)
        call(t)
        results[name] = t.n.copy()
    t = Scalar_mask_XYZ(x=x, y=x, z=x, wavelength=0.6328 * um)
    rotated = t.__XYZ_rotate__(
        dict(kind="point", point=(1 * um, 2 * um, 0), angle=(10 * degrees, 20 * degrees, 30 * degrees))
    )
    results["rotate_point"] = np.array(rotated)
    return results


def masks_XZ():
    x = np.linspace(-40 * um, 40 * um, 256)
    z = np.linspace(0, 60 * um, 256)
    t = Scalar_mask_XZ(x=x, z=z, wavelength=0.6328 * um)
    t.lens(
        r0=(0, 10 * um),
        aperture_radius=30 * um,
        radii=(50 * um, -50 * um),
        thickness=15 * um,
        refractive_index=1.5,
        angle=10 * degrees,
    )
    return {"lens_XZ": t.n.copy()}


@pytest.mark.parametrize("make", [masks_XY, masks_XYZ, masks_XZ])
def test_same_masks_by_both_paths(monkeypatch, make):
    """The same masks by NumPy (threshold larger than any array) and by numexpr (threshold 1)."""
    monkeypatch.setattr(utils_math, "NUMEXPR_MIN_SIZE", 10**12)
    by_numpy = make()
    monkeypatch.setattr(utils_math, "NUMEXPR_MIN_SIZE", 1)
    by_numexpr = make()
    for name, value in by_numexpr.items():
        np.testing.assert_allclose(value, by_numpy[name], rtol=1e-12, atol=1e-12, err_msg=name)


def test_numpy_scalars_use_numexpr(monkeypatch):
    """NumPy scalars (np.float64) are numbers, not arrays: the expression is still computed with numexpr."""
    import numexpr

    calls = []
    original = numexpr.evaluate
    monkeypatch.setattr(numexpr, "evaluate", lambda *a, **k: calls.append(1) or original(*a, **k))
    monkeypatch.setattr(utils_math, "NUMEXPR_MIN_SIZE", 10)
    X = np.linspace(0, 1, 100)
    result = utils_math.evaluate("X * a + b", dict(X=X, a=np.float64(2.0), b=np.cos(0.5)))
    assert calls
    assert np.allclose(result, X * 2 + np.cos(0.5))
