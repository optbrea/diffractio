"""cut_resample of the fields X, Z, XY, XZ and of the vector fields XY, XZ (B129).

As in Scalar_field_XYZ (B128, tests/test_cut_resample_XYZ.py): the limits are included also when cropping, the
real and imaginary parts are interpolated (before, the amplitude and the phase, or np.imag(u) as the phase in X and
Z: errors over 100 % where the phase jumps from -pi to pi), the refractive index takes the value of the nearest
point, the magnetic field is cut only if it has been computed, n is cut also in Vector_field_XY, and n_background is
kept with new_field=True.

The grids have different numbers of points in each axis and the field is off-centre, so that any swap of axes is
detected. The phase turns several times, changing less than 0.4 rad between pixels (step 0.5).
"""

import numpy as np
import pytest

from diffractio import Diffractio

x = np.linspace(-10, 10, 41)
y = np.linspace(-6, 6, 25)
z = np.linspace(0, 12, 25)
COORDINATES = {"x": x, "y": y, "z": z}
LIMITS = {"x": (-5, 5), "y": (-4, 4), "z": (2, 10)}
NUM_POINTS = {"x": 81, "y": 33, "z": 33}  # steps 0.125, 0.25, 0.25: every 4, 2, 2 points are those of the grid
EVERY = {"x": 4, "y": 2, "z": 2}
N_BACKGROUND = 1.33


def exact(**coordinates):
    """Smooth field, off-centre, with a phase that turns several times."""
    a = coordinates.get("x", 0)
    b = coordinates.get("y", 0) + coordinates.get("z", 0)
    b_center = 4.5 if "z" in coordinates else -0.5
    amplitude = np.exp(-((a - 1) ** 2) / 20 - (b - b_center) ** 2 / 20)
    return amplitude * np.exp(1j * (0.8 * a + 0.3 * b))


# kind, frame, axes of the arrays (in their order), components of the field
FRAMES = {
    "X": ("scalar", ["x"], ["u"]),
    "Z": ("scalar", ["z"], ["u"]),
    "XY": ("scalar", ["y", "x"], ["u"]),
    "XZ": ("scalar", ["z", "x"], ["u"]),
    "vector XY": ("vector", ["y", "x"], ["Ex", "Ey", "Ez"]),
    "vector XZ": ("vector", ["z", "x"], ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]),
}
HAS_N = {"XZ", "vector XY", "vector XZ"}


def grid(axes, coordinates):
    """Meshgrid in the order of the arrays, as a dict name -> array."""
    return dict(zip(axes, np.meshgrid(*[coordinates[a] for a in axes], indexing="ij")))


def box(meshes, margin=0.0):
    """Region of n = 1.5, off-centre. With margin > 0, the points inside at more than margin from its border."""
    inside = np.abs(meshes["x"] - 3) < 2.5 - margin
    if "z" in meshes:
        inside = inside & (meshes["z"] > 4.2 + margin)
    if "y" in meshes:
        inside = inside & (np.abs(meshes["y"] + 1) < 2 - margin)
    return inside


def make(frame, with_H=True):
    kind, axes, components = FRAMES[frame]
    coordinates = {a: COORDINATES[a] for a in axes}
    field = Diffractio(kind, "field", **coordinates, wavelength=0.6, n_background=N_BACKGROUND)
    meshes = grid(axes, COORDINATES)
    values = exact(**meshes)
    for i, component in enumerate(components):
        setattr(field, component, (1 + 0.1 * i) * values)
    if kind == "vector" and not with_H:
        field.Hx = field.Hy = field.Hz = None
    if frame in HAS_N:
        field.n = np.where(box(meshes), 1.5, N_BACKGROUND).astype(complex)
    return field


def arguments(frame, resample=False):
    """Arguments of cut_resample: limits (x, y, z order of the method) and num_points."""
    _, axes, _ = FRAMES[frame]
    order = [a for a in "xyz" if a in axes]
    kwargs = {f"{a}_limits": LIMITS[a] for a in order}
    if resample:
        kwargs["num_points"] = NUM_POINTS[order[0]] if len(order) == 1 else tuple(NUM_POINTS[a] for a in order)
    return kwargs


def check_axes(result, axes, resample):
    for a in axes:
        values = getattr(result, a)
        np.testing.assert_allclose(values[[0, -1]], LIMITS[a])  # the limits are included
        if resample:
            assert len(values) == NUM_POINTS[a]


@pytest.mark.parametrize("frame", list(FRAMES))
@pytest.mark.parametrize("new_field", [True, False])
def test_crop(frame, new_field):
    _, axes, components = FRAMES[frame]
    field = make(frame)
    result = field.cut_resample(**arguments(frame), new_field=new_field)
    if new_field:
        np.testing.assert_array_equal(field.x if "x" in axes else field.z, COORDINATES[axes[-1]])  # unchanged
    else:
        assert result is None
        result = field

    check_axes(result, axes, resample=False)
    meshes = grid(axes, {a: getattr(result, a) for a in axes})
    for i, component in enumerate(components):
        np.testing.assert_allclose(getattr(result, component), (1 + 0.1 * i) * exact(**meshes), atol=1e-14)
    if frame in HAS_N:
        np.testing.assert_array_equal(result.n == 1.5, box(meshes))
    assert result.n_background == N_BACKGROUND


@pytest.mark.parametrize("frame", list(FRAMES))
def test_resample(frame):
    _, axes, components = FRAMES[frame]
    result = make(frame).cut_resample(**arguments(frame, resample=True), new_field=True)

    check_axes(result, axes, resample=True)
    meshes = grid(axes, {a: getattr(result, a) for a in axes})
    expected = exact(**meshes)
    every = tuple(slice(None, None, EVERY[a]) for a in axes)
    for i, component in enumerate(components):
        values = getattr(result, component)
        assert values.shape == expected.shape
        # interpolation of the real and imaginary parts: small error, also where the phase jumps
        assert np.abs(values - (1 + 0.1 * i) * expected).max() < 0.06
        # at the points of the old grid the values are exact
        np.testing.assert_allclose(values[every], (1 + 0.1 * i) * expected[every], atol=1e-12)
    assert result.n_background == N_BACKGROUND


@pytest.mark.parametrize("frame", sorted(HAS_N))
def test_resample_n_keeps_its_values(frame):
    _, axes, _ = FRAMES[frame]
    result = make(frame).cut_resample(**arguments(frame, resample=True), new_field=True)
    assert set(np.unique(result.n)) <= {1.5 + 0j, N_BACKGROUND + 0j}
    meshes = grid(axes, {a: getattr(result, a) for a in axes})
    inside = box(meshes, margin=0.25)  # half the old step: the nearest point is inside the box
    np.testing.assert_array_equal(result.n[inside], 1.5)


@pytest.mark.parametrize("resample", [False, True])
def test_vector_XZ_without_H(resample):
    """B97: H is None while it has not been computed; it stays None."""
    result = make("vector XZ", with_H=False).cut_resample(**arguments("vector XZ", resample), new_field=True)
    assert result.Hx is None and result.Hy is None and result.Hz is None
    assert result.Ex.shape == (len(result.z), len(result.x))


def test_vector_XZ_does_not_print(capsys):
    make("vector XZ").cut_resample(**arguments("vector XZ", resample=True), new_field=True)
    assert capsys.readouterr().out == ""


def test_vector_XY_cuts_n_in_place():
    field = make("vector XY")
    field.cut_resample(**arguments("vector XY"))
    assert field.n.shape == field.Ex.shape == (len(field.y), len(field.x))


@pytest.mark.parametrize("frame", ["XY", "XZ", "vector XY", "vector XZ"])
@pytest.mark.parametrize("no_limits", [None, ""])
def test_no_limits_keep_the_field(frame, no_limits):
    _, axes, components = FRAMES[frame]
    field = make(frame)
    kwargs = {f"{a}_limits": no_limits for a in "xyz" if a in axes}
    result = field.cut_resample(**kwargs, new_field=True)
    for a in axes:
        np.testing.assert_array_equal(getattr(result, a), COORDINATES[a])
    np.testing.assert_array_equal(getattr(result, components[0]), getattr(field, components[0]))


@pytest.mark.parametrize("interp_kind", ["linear", "quadratic", "cubic"])
def test_X_interp_kind(interp_kind):
    result = make("X").cut_resample(**arguments("X", resample=True), new_field=True, interp_kind=interp_kind)
    tolerance = 0.06 if interp_kind == "linear" else 0.005
    assert np.abs(result.u - exact(x=result.x)).max() < tolerance


@pytest.mark.parametrize("frame", ["XY", "XZ", "vector XY", "vector XZ"])
@pytest.mark.parametrize("degree", [1, 3, 5])
def test_2D_interp_kind(frame, degree):
    """interp_kind = (degree of the spline of the field, not used): 1 linear, 3 cubic, 5 quintic."""
    _, axes, components = FRAMES[frame]
    result = make(frame).cut_resample(**arguments(frame, resample=True), new_field=True, interp_kind=(degree, 1))
    meshes = grid(axes, {a: getattr(result, a) for a in axes})
    tolerance = 0.06 if degree == 1 else 0.005
    assert np.abs(getattr(result, components[0]) - exact(**meshes)).max() < tolerance
