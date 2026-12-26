"""utils_math: the functions without other tests, each one against a known result."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import genlaguerre

from diffractio import Diffractio, degrees, um
from diffractio import utils_math as m

x = np.linspace(0, 10, 1001)


# Extrema, edges and cuts -------------------------------------------------------------------------


def test_nextpow2():
    assert [m.nextpow2(value) for value in (1, 5, 8, 9)] == [0, 3, 3, 4]
    with np.errstate(divide="ignore"):
        assert m.nextpow2(0) == 0
        assert m.nextpow2(np.array([0, 1, 9])).tolist() == [0, 0, 4]


@pytest.mark.parametrize("pixels, tolerance", [(0, 0.006), (2, 1e-4)])
def test_find_local_extrema(pixels, tolerance):
    positions, values, indexes = m.find_local_extrema("minima", np.cos(x), x, pixels)
    assert positions == pytest.approx([np.pi, 3 * np.pi], abs=tolerance)  # the last one was lost
    assert values == pytest.approx([-1, -1], abs=1e-4)
    assert indexes.tolist() == [314, 942]
    positions, values, _ = m.find_local_extrema("maxima", np.cos(x), x, pixels)
    assert positions == pytest.approx([2 * np.pi], abs=tolerance)  # x = 0 is an end of the interval


def test_find_local_extrema_near_the_ends_and_constant_zones():
    y = np.array([1, 0, 1, 1, 1, 1, 2, 1.0])
    assert m.find_local_extrema("minima", y, np.arange(8.0), 2)[2].tolist()[0] == 1
    assert m.find_local_extrema("maxima", y, np.arange(8.0), 2)[2].tolist()[-1] == 6
    assert m.find_local_extrema("minima", np.ones(10), np.arange(10.0))[2].size == 0


def test_find_extrema(capsys):
    values = np.zeros((4, 5))
    values[3, 1], values[2, 4] = 7, -2
    axes = np.arange(5) * 10.0, np.arange(4) * 1.0
    indexes, xy, value = m.find_extrema(values, *axes, kind="max", verbose=True)
    assert (indexes.tolist(), xy.tolist(), value.tolist()) == ([[1, 3]], [[10, 3]], [7])
    assert "7" in capsys.readouterr().out
    indexes, xy, value = m.find_extrema(values, *axes, kind="min")
    assert (indexes.tolist(), xy.tolist(), value.tolist()) == ([[4, 2]], [[40, 2]], [-2])


@pytest.mark.parametrize("kind", ["amplitude", "phase"])
@pytest.mark.parametrize("inverted", [False, True])
def test_get_edges(kind, inverted, tmp_path, capsys):
    f = np.where((x > 2) & (x < 4) | (x > 6), 1.0, 0.0)
    f = 1 - f if inverted else f  # with more falling than raising edges it failed
    field = f if kind == "amplitude" else np.exp(1j * f)
    name = str(tmp_path / "edges")
    positions, types, raising, falling = m.get_edges(x, field, kind, min_step=0.1, verbose=True, filename=name)
    assert positions == pytest.approx([2, 4, 6], abs=0.01)
    assert types.tolist() == ([-1, 1, -1] if inverted else [1, -1, 1])
    assert len(raising) == (1 if inverted else 2)
    assert np.sort(np.concatenate((raising, falling))) == pytest.approx(positions)
    assert np.loadtxt(f"{name}_pos_transitions.txt") == pytest.approx(positions, abs=1e-5)
    assert "raising" in capsys.readouterr().out


def test_cut_function():
    axis, y = np.arange(11.0), np.ones(11)
    for center in (None, "", 5):
        assert np.flatnonzero(m.cut_function(axis, y, 4, center)).tolist() == [3, 4, 5, 6, 7]  # both ends
    assert np.flatnonzero(m.cut_function(axis, y, 2, 1)).tolist() == [0, 1, 2]
    assert m.cut_function(axis, y, 10) == pytest.approx(np.ones(11))
    assert (y == 1).all()  # the input was changed


def test_chirped_grating_of_limited_length():
    t = Diffractio("scalar", "mask", x=np.linspace(-50, 50, 1001), wavelength=0.6 * um)
    t.chirped_grating("phase", "10", x0=0, amp_min=0, amp_max=1, phase_max=np.pi, delta_x=0, length=40 * um)
    lit = t.x[np.abs(t.u) > 0]
    assert (lit[0], lit[-1]) == pytest.approx((-20, 20))


# Amplitude, phase and levels ---------------------------------------------------------------------


def test_reduce_to_1_keeps_the_phase():
    mask = SimpleNamespace(u=np.array([2, -2, 3j, 0.5, 0, 1.00001 * np.exp(0.3j)]))
    assert m.reduce_to_1(mask).u == pytest.approx(np.array([1, -1, 1j, 0.5, 0, np.exp(0.3j)]))


def test_reduce_to_1_of_a_sum_of_masks():
    t = Diffractio("scalar", "mask", x=x, wavelength=0.6 * um)
    t.u = 2 * np.exp(1j * x)
    t.reduce_to_1()
    assert t.u == pytest.approx(np.exp(1j * x))


def test_amplitude_and_phase():
    u = np.array([1, -1, 2, -3, 2j])
    assert m.get_amplitude(u) == pytest.approx([1, 1, 2, 3, 2])
    assert m.get_amplitude(u, sign=True)[:4] == pytest.approx([1, -1, 2, -3])  # it was 0, 1, 0, 3
    assert m.get_phase(u) == pytest.approx(np.array([1, -1, 1, -1, 1j]))
    assert m.amplitude2phase(np.array([0, 0.5, 0.25j])) == pytest.approx(np.array([1, -1, 1j]))
    assert m.phase2amplitude(u) == pytest.approx([0, np.pi, 0, np.pi, np.pi / 2])


def test_discretize():
    ramp = np.linspace(0.01, 1, 100)
    levels = m.discretize(ramp * np.exp(0.5j), "amplitude", 4)  # it returned None
    assert np.unique(np.abs(levels).round(6)) == pytest.approx([0.125, 0.375, 0.625, 0.875])
    assert np.angle(levels) == pytest.approx(0.5)
    assert np.abs(np.abs(levels) - ramp).max() <= 0.1251

    phase = m.discretize(2 * np.exp(1j * np.linspace(-3.1, 3.1, 101)), "phase", 4)
    assert np.abs(phase) == pytest.approx(2)
    assert len(np.unique(np.round(phase, 6))) == 4
    with pytest.raises(ValueError, match="kind"):
        m.discretize(ramp, "other")


def test_binarize_and_normalize():
    v = np.array([0, 0.5, 0.6, 2])
    assert m.binarize(v).tolist() == [0, 0, 1, 1]
    assert m.binarize(v, 1, 2).tolist() == [1, 1, 1, 2]
    assert m.normalize(np.array([3.0, 4])) == pytest.approx([0.6, 0.8])
    assert m.normalize(np.array([1.0, 3]), order=1) == pytest.approx([0.25, 0.75])
    with pytest.raises(ValueError, match="norm"):
        m.normalize(np.zeros(2))


# Vectors -----------------------------------------------------------------------------------------


def test_products():
    a, b = np.array([1.0, 2, 3]), np.array([-1, 0.5, 2])
    assert m.vector_product(a, b) == pytest.approx(np.cross(a, b))
    assert m.dot_product(a, b) == pytest.approx(np.dot(a, b))
    assert (m.delta_kronecker(2, 2), m.delta_kronecker(2, 3)) == (1, 0)


def test_divergence_and_curl():
    axes = np.linspace(0, 1, 6), np.linspace(0, 2, 7), np.linspace(0, 3, 8)
    X, Y, Z = m.grid_XYZ(*axes)
    E = (2 * X + 5 * Y, 3 * Y - 4 * Z, 7 * Z + 6 * X)
    assert m.divergence(E, axes) == pytest.approx(np.full(X.shape, 12.0))
    # (dEz/dy - dEy/dz, dEx/dz - dEz/dx, dEy/dx - dEx/dy)
    for component, value in zip(m.curl(E, axes), (4, -6, -5)):
        assert component == pytest.approx(np.full(X.shape, float(value)))


def test_plane_wave_has_no_divergence_and_H_is_its_curl():
    axis = np.linspace(0, 1, 60)
    X, Y, Z = m.grid_XYZ(axis, axis, axis)
    k, e = np.array([2.0, 0, 1]), np.array([1.0, 3, -2])  # e perpendicular to k
    wave = np.exp(1j * (k[0] * X + k[2] * Z))
    inside = (slice(1, -1),) * 3
    E = [c * wave for c in e]
    assert np.abs(m.divergence(E, (axis,) * 3)[inside]).max() < 2e-3
    for component, value in zip(m.curl(E, (axis,) * 3), 1j * np.cross(k, e)):
        assert np.abs(component - value * wave)[inside].max() < 2e-3


def test_polar_coordinates():
    rho, phi = m.cart2pol(np.array([1.0, 0, -2]), np.array([0, 3.0, 0]))
    assert rho == pytest.approx([1, 3, 2])
    assert phi == pytest.approx([0, np.pi / 2, np.pi])
    assert np.array(m.pol2cart(rho, phi)) == pytest.approx(np.array([[1, 0, -2], [0, 3, 0]]), abs=1e-12)


# Convolutions ------------------------------------------------------------------------------------


def test_convolutions_and_correlations():
    rng = np.random.default_rng(1)
    a, b = rng.random(31), rng.random(7)
    assert m.fft_convolution1d(a, b) == pytest.approx(np.convolve(a, b, "same"))
    assert m.fft_correlation1d(a, b) == pytest.approx(np.correlate(a, b, "same"))
    rows, columns = np.outer(a, a[:20]), np.outer(b, b[:5])
    separable = np.outer(np.convolve(a, b, "same"), np.convolve(a[:20], b[:5], "same"))
    assert m.fft_convolution2d(rows, columns) == pytest.approx(separable)
    separable = np.outer(np.correlate(a, b, "same"), np.correlate(a[:20], b[:5], "same"))
    assert m.fft_correlation2d(rows, columns) == pytest.approx(separable)


def test_fft_filter():
    weights = np.hanning(11)
    assert m.fft_filter(np.full(50, 3.0), weights) == pytest.approx(np.full(50, 3.0))  # also at the edges
    line = np.arange(50.0)
    assert m.fft_filter(line, weights)[6:-6] == pytest.approx(line[6:-6])
    assert m.fft_filter(np.ones(50), weights, normalize=False)[0] < 0.7


@pytest.mark.parametrize("start", [-50, 0])
def test_filter_of_a_field(start):
    """The amplitude is kept, and the field does not move although x = 0 is not at the center."""
    u = Diffractio("scalar", "field", x=np.linspace(start, start + 100, 1001), wavelength=0.6 * um)
    center = start + 50
    u.u = 2 * np.exp(-(((u.x - center) / 20) ** 2)) + 0j
    before = u.u.copy()
    u.filter(size=2 * um)
    assert np.abs(u.u - before).max() < 0.01


# Rotation ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("angle, position", [(90, (6, 10)), (180, (10, 6)), (-90, (14, 10)), (0, (10, 14))])
def test_rotate_image_of_one_pixel(angle, position):
    axis = np.arange(21.0)
    image = np.zeros((21, 21))
    image[10, 14] = 1
    rotated = m.rotate_image(axis, axis, image, angle, (10, 10))
    assert np.unravel_index(rotated.argmax(), rotated.shape) == position  # it was moved one pixel
    assert rotated.max() == pytest.approx(1)


@pytest.mark.parametrize("pivot", [(0, 0), (3.5, -2), (20, 15)])
def test_rotate_image_with_different_steps(pivot):
    xr, zr = np.linspace(-15, 15, 151), np.linspace(-20, 20, 101)

    def spot(x0, z0):
        return np.exp(-((xr[None, :] - x0) ** 2 + (zr[:, None] - z0) ** 2) / 9)

    z_pivot, x_pivot = pivot
    angle = 30 * degrees
    x0, z0 = 4.0, 2.0
    x1 = x_pivot + (x0 - x_pivot) * np.cos(angle) + (z0 - z_pivot) * np.sin(angle)
    z1 = z_pivot - (x0 - x_pivot) * np.sin(angle) + (z0 - z_pivot) * np.cos(angle)
    rotated = m.rotate_image(xr, zr, spot(x0, z0), 30, pivot)
    assert rotated.shape == (101, 151)
    assert np.abs(rotated - spot(x1, z1)).max() < 0.01


def test_rotate_XY():
    axis_x, axis_y = np.linspace(-20, 20, 200), np.linspace(-20, 20, 128)
    u = Diffractio("scalar", "field", x=axis_x, y=axis_y, wavelength=0.6 * um)

    def spot(x0, y0):
        return (1 + 1j) * np.exp(-((u.X - x0) ** 2 + (u.Y - y0) ** 2) / 9)

    u.u = spot(8, 0)
    rotated = u.rotate(90 * degrees, new_field=True)  # counterclockwise, around the center
    assert np.abs(rotated.u - spot(0, 8)).max() < 0.02


def test_apodization_multiplies_the_field():
    axis = np.linspace(-20, 20, 101)
    u = Diffractio("scalar", "field", x=axis, y=axis, wavelength=0.6 * um)
    u.u = 2j * np.ones_like(u.X)
    for power in (10, 9):  # with an odd power it grew at one side
        new = u.duplicate()
        new.apodization(power)
        assert new.u[50, 50] == pytest.approx(2j)
        assert np.abs(new.u[50, [0, -1]]) == pytest.approx(2 / np.e)


# Special functions -------------------------------------------------------------------------------


def test_zernike_polynomials_are_orthonormal():
    axis = np.linspace(-1, 1, 601)
    X, Y = np.meshgrid(axis, axis)
    orders = [(0, 0), (1, -1), (1, 1), (2, 0), (2, 2), (3, -1), (4, 0), (4, -4)]
    values = np.array([m.fZernike(X * 5, Y * 5, n, k, radius=5).ravel() for n, k in orders])
    products = values @ values.T * (axis[1] - axis[0]) ** 2 / np.pi
    assert products == pytest.approx(np.eye(len(orders)), abs=0.02)
    defocus = np.sqrt(3) * (2 * (X**2 + Y**2) - 1) * (X**2 + Y**2 < 1)
    inside = np.abs(X**2 + Y**2 - 1).ravel() > 1e-9  # without the points on the border
    assert values[3][inside] == pytest.approx(defocus.ravel()[inside])


@pytest.mark.parametrize("n, k", [(0, 0), (1, 3), (4, 2)])
def test_laguerre(n, k):
    assert m.laguerre_polynomial_nk(x, n, k) == pytest.approx(genlaguerre(n, k)(x), abs=1e-9)


def test_filter_edges():
    y = np.linspace(-3, 3, 31)
    edge_x, edge_y = m.filter_edge_1D(x, 1, 8), m.filter_edge_1D(y, 1, 8)
    assert edge_x[[0, 500, 1000]] == pytest.approx([1 / np.e, 1, 1 / np.e])
    assert m.filter_edge_2D(x, y, 1, 8) == pytest.approx(np.outer(edge_y, edge_x))


def test_aspheric_sag():
    r = np.linspace(0, 5, 11)
    assert m.aspheric_sag(r, 1 / 10) == pytest.approx(10 - np.sqrt(100 - r**2))
    assert m.aspheric_sag(r, 1 / 10, -1) == pytest.approx(r**2 / 20)
    assert m.aspheric_sag(r, 0, a=(1e-3, 1e-5)) == pytest.approx(1e-3 * r**4 + 1e-5 * r**6)
    assert np.isnan(m.aspheric_sag(11, 1 / 10))
