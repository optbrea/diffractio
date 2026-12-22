"""absorbing_edges='outside': the window is extended in x, the absorbing mask is in the added part, and the result
is cut to the window. The whole window keeps the right field, also near its edges, where absorbing_edges=True
absorbs it. Reference: the same propagation in a window 4 times wider without absorber, cut to the window."""

import numpy as np
import pytest

from diffractio import um, utils_math
from diffractio.diffractio import Diffractio

wavelength = 0.5 * um
x = np.linspace(-25 * um, 25 * um, 512)
z = np.linspace(0, 100 * um, 201)


OFFSET = 3 * len(x) // 2  # x is xb[OFFSET : OFFSET + len(x)]


def wide_x():
    """Window 4 times wider with the same step, that contains the points of x."""
    return x[0] + (np.arange(4 * len(x)) - OFFSET) * (x[1] - x[0])


def tilted_beam(xs, zs, theta, n=1.0):
    u0 = Diffractio("scalar", "source", x=xs, wavelength=wavelength)
    u0.gauss_beam(x0=10 * um, w0=4 * um, z0=0, theta=theta)
    u = Diffractio("scalar", "mask", x=xs, z=zs, wavelength=wavelength, n_background=n)
    u.incident_field(u0)
    return u


def reference(theta, method):
    xb = wide_x()
    big = tilted_beam(xb, z, theta)
    getattr(big, method)(absorbing_edges=False, verbose=False)
    i0 = OFFSET
    return big.u[:, i0 : i0 + len(x)]


@pytest.mark.parametrize("method", ["WPM", "BPM"])
@pytest.mark.parametrize("theta_degrees", [10, 25])
def test_outside_keeps_the_whole_window(method, theta_degrees):
    theta = np.radians(theta_degrees)
    u_ref = reference(theta, method)
    I_max = (np.abs(u_ref) ** 2).max()

    outside = tilted_beam(x, z, theta)
    getattr(outside, method)(absorbing_edges="outside", verbose=False)
    inside = tilted_beam(x, z, theta)
    getattr(inside, method)(absorbing_edges=True, verbose=False)

    assert outside.u.shape == (len(z), len(x))
    error_outside = (np.abs(outside.u - u_ref) ** 2).max() / I_max
    error_inside = (np.abs(inside.u - u_ref) ** 2).max() / I_max
    assert error_outside < 1e-6
    assert error_inside > 0.1  # the mask inside the window absorbs the field near the edges


def test_outside_continues_the_refractive_index():
    """An object that reaches the edge of the window continues outside it (here, a layer on x > 0 up to the
    edge): the field equals that of a window 4 times wider with the same layer."""
    theta = np.radians(10)
    u = tilted_beam(x, z, theta)
    u.n[(u.X > 0) & (u.Z > 40 * um) & (u.Z < 60 * um)] = 1.5
    u.WPM(absorbing_edges="outside", verbose=False)

    xb = wide_x()
    big = tilted_beam(xb, z, theta)
    big.n[(big.X > 0) & (big.Z > 40 * um) & (big.Z < 60 * um)] = 1.5
    big.WPM(absorbing_edges=True, verbose=False)
    i0 = OFFSET
    u_ref = big.u[:, i0 : i0 + len(x)]
    assert (np.abs(u.u - u_ref) ** 2).max() / (np.abs(u_ref) ** 2).max() < 1e-4


def test_outside_keeps_n_and_sources():
    u = tilted_beam(x, z, 0)
    n_before = u.n.copy()
    u.WPM(absorbing_edges="outside", verbose=False)
    assert np.array_equal(u.n, n_before)
    assert u.x.shape == x.shape


def test_unknown_string():
    u = tilted_beam(x, z, 0)
    with pytest.raises(ValueError, match="absorbing_edges"):
        u.WPM(absorbing_edges="inside", verbose=False)


# ----- the other methods: a tilted beam that leaves the window, against a window 4 times wider -----

# small windows: the default factor (1.5) leaks ~1e-4 here, 2 is needed
@pytest.fixture
def factor_2(monkeypatch):
    monkeypatch.setattr(utils_math, "OUTSIDE_FACTOR", 2.0)


def test_factor_is_read_at_each_call(monkeypatch):
    assert utils_math.outside_padding(100) == 25
    monkeypatch.setattr(utils_math, "OUTSIDE_FACTOR", 1.2)
    assert utils_math.outside_padding(100) == 10
    with pytest.raises(ValueError):
        utils_math.outside_padding(100, factor=0.5)


def test_factor_1_is_absorbing_edges_true(monkeypatch):
    """Without extension, 'outside' is the absorbing mask in the window: the factor reaches the propagation."""
    monkeypatch.setattr(utils_math, "OUTSIDE_FACTOR", 1.0)
    u_outside = tilted_beam(x, z, np.radians(25))
    u_outside.WPM(absorbing_edges="outside", verbose=False)
    u_true = tilted_beam(x, z, np.radians(25))
    u_true.WPM(absorbing_edges=True, verbose=False)
    np.testing.assert_allclose(u_outside.u, u_true.u, atol=1e-12)


xs = np.linspace(-10 * um, 10 * um, 64)
ys = np.linspace(-8 * um, 8 * um, 48)
zs = np.linspace(0, 30 * um, 61)
THETA = np.radians(20)


def wide(c):
    """Coordinates 4 times wider with the same step, and the slice of c inside them."""
    offset = 3 * len(c) // 2
    return c[0] + (np.arange(4 * len(c)) - offset) * (c[1] - c[0]), slice(offset, offset + len(c))


def beam_X(x_):
    u0 = Diffractio("scalar", "source", x=x_, wavelength=wavelength)
    u0.gauss_beam(x0=4 * um, w0=2 * um, z0=0, theta=THETA)
    return u0


def beam_XY(x_, y_):
    u0 = Diffractio("scalar", "source", x=x_, y=y_, wavelength=wavelength)
    u0.gauss_beam(r0=(4 * um, 2 * um), w0=2 * um, z0=0, theta=THETA, phi=np.radians(30))
    return u0


def check(field, reference):
    error = (np.abs(field - reference) ** 2).max() / (np.abs(reference) ** 2).max()
    assert error < 1e-5, error


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
def test_outside_vector_XZ(method, factor_2):
    def run(x_, edges):
        u0 = beam_X(x_)
        E0 = Diffractio("vector", "field", x=x_, wavelength=wavelength)
        E0.Ex, E0.Ey = u0.u, 0.5 * u0.u
        E = Diffractio("vector", "field", x=x_, z=zs, wavelength=wavelength)
        E.incident_field(E0)
        out = getattr(E, method)(absorbing_edges=edges, verbose=False)
        return E, out

    E, out = run(xs, "outside")
    xb, window = wide(xs)
    big, out_big = run(xb, False)
    for name in ("Ex", "Ey", "Ez", "Hy"):
        assert getattr(E, name).shape == (len(zs), len(xs))
        check(getattr(E, name), getattr(big, name)[:, window])
    if method == "BWPM":  # the field propagated backwards, cut to the window
        assert out.Ex.shape == E.Ex.shape


@pytest.mark.parametrize("method", ["BPM", "WPM"])
def test_outside_scalar_XYZ(method, factor_2):
    def run(x_, y_, edges):
        u = Diffractio("scalar", "mask", x=x_, y=y_, z=zs, wavelength=wavelength)
        u.incident_field(beam_XY(x_, y_))
        getattr(u, method)(absorbing_edges=edges, verbose=False)
        return u

    u = run(xs, ys, "outside")
    (xb, wx), (yb, wy) = wide(xs), wide(ys)
    big = run(xb, yb, False)
    assert u.u.shape == (len(zs), len(ys), len(xs))
    check(u.u, big.u[:, wy, wx])


@pytest.mark.parametrize("method", ["FP_WPM", "BWPM"])
def test_outside_vector_XYZ(method, factor_2):
    def run(x_, y_, edges):
        u0 = beam_XY(x_, y_)
        E0 = Diffractio("vector", "field", x=x_, y=y_, wavelength=wavelength)
        E0.Ex, E0.Ey = u0.u, 0.5 * u0.u
        E = Diffractio("vector", "field", x=x_, y=y_, z=zs, wavelength=wavelength)
        E.incident_field(E0)
        getattr(E, method)(absorbing_edges=edges, verbose=False)
        return E

    E = run(xs, ys, "outside")
    (xb, wx), (yb, wy) = wide(xs), wide(ys)
    big = run(xb, yb, False)
    for name in ("Ex", "Ey", "Ez"):
        assert getattr(E, name).shape == (len(zs), len(ys), len(xs))
        check(getattr(E, name), getattr(big, name)[:, wy, wx])


def test_outside_WPM_without_storing_X(factor_2):
    fn = lambda x_, z_, wavelength_: np.ones_like(x_)  # noqa: E731
    out = beam_X(xs).WPM(fn=fn, zs=zs, absorbing_edges="outside", num_sampling=(len(xs), len(zs)), x_pos=xs[40])
    xb, window = wide(xs)
    ref = beam_X(xb).WPM(fn=fn, zs=zs, absorbing_edges=False, num_sampling=(len(xb), len(zs)), x_pos=xs[40])
    assert out[0].u.shape == xs.shape
    check(out[0].u, ref[0].u[window])  # final field
    check(out[1].u, ref[1].u[:, window])  # global view, in the window
    check(out[3].u, ref[3].u)  # along z at a point of the grid (x = 0 is not one)


def test_outside_WPM_without_storing_XY(factor_2):
    fn = lambda x_, y_, z_, wavelength_: np.ones((len(y_), len(x_)))  # noqa: E731
    out = beam_XY(xs, ys).WPM(fn=fn, zs=zs, absorbing_edges="outside")
    (xb, wx), (yb, wy) = wide(xs), wide(ys)
    ref = beam_XY(xb, yb).WPM(fn=fn, zs=zs, absorbing_edges=False)
    assert out[0].u.shape == (len(ys), len(xs))
    check(out[0].u, ref[0].u[wy, wx])


# a plane wave that fills the window is continued out of it (amplitude of the edge, phase with its local slope):
# zero in the added part would be a slit at the edges of the window, which diffracts into it


def plane_wave_XZ(theta):
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.plane_wave(theta=theta)
    u = Diffractio("scalar", "mask", x=x, z=np.linspace(0, 30 * um, 61), wavelength=wavelength)
    u.incident_field(u0)
    return u


@pytest.mark.parametrize("method", ["WPM", "BPM"])
@pytest.mark.parametrize("theta_degrees", [0, 10])
def test_outside_plane_wave_is_not_cut(method, theta_degrees, factor_2):
    """The amplitude stays 1 in the window (with zeros in the added part, the edges of the window diffract: ~0.5).
    The edge of the added part still diffracts, so the added part must cover z tan(theta) + sqrt(wavelength z):
    factor 2 here. Amplitude only: BPM is paraxial."""
    u = plane_wave_XZ(np.radians(theta_degrees))
    getattr(u, method)(absorbing_edges="outside", verbose=False)
    error = np.abs(np.abs(u.u) - 1).max()
    assert error < 1e-2, error


def test_extend_field_continues_plane_waves():
    k = 2 * np.pi / wavelength
    xe = utils_math.padded_coordinates(x, 40)
    wave = np.exp(1j * k * np.sin(0.3) * xe)
    np.testing.assert_allclose(utils_math.extend_field(wave[40:-40], 40), wave, atol=1e-9)
    beam_2D = np.exp(1j * k * (0.2 * xe[None, :] - 0.1 * xe[:, None]))
    np.testing.assert_allclose(utils_math.extend_field(beam_2D[40:-40, 40:-40], (40, 40)), beam_2D, atol=1e-9)
    zeros = np.zeros(10, dtype=complex)  # a field that is zero at the edges stays zero
    np.testing.assert_array_equal(utils_math.extend_field(zeros, 3), np.zeros(16))
