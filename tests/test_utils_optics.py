"""utils_optics: each function against a result known from the theory."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import Diffractio, degrees, um
from diffractio import utils_optics as uo

x = np.linspace(-50 * um, 50 * um, 2001)
y = np.linspace(-40 * um, 40 * um, 1001)  # other number of points and other step than x
wx, wy = 7 * um, 4 * um


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def gaussian_2D(angle=0.0, x0=3 * um, y0=-5 * um):
    X, Y = np.meshgrid(x - x0, y - y0)
    u, v = X * np.cos(angle) + Y * np.sin(angle), -X * np.sin(angle) + Y * np.cos(angle)
    return np.exp(-2 * (u / wx) ** 2 - 2 * (v / wy) ** 2)


# Roughness ---------------------------------------------------------------------------------------


def correlation_length(h, step):
    """Distance where the autocorrelation of h falls to 1/e."""
    h = h - h.mean()
    correlation = np.fft.irfft(np.abs(np.fft.rfft(h, 2 * h.size)) ** 2)[: h.size]
    return step * np.argmax(correlation < correlation[0] / np.e)


def test_roughness_1D():
    np.random.seed(1)
    x_long = np.linspace(0, 20_000 * um, 20_001)
    h = uo.roughness_1D(x_long, t=20 * um, s=0.5 * um)
    assert h.shape == x_long.shape
    assert h.std() == pytest.approx(0.5, rel=0.06)
    assert h.mean() == pytest.approx(0, abs=0.06)
    assert correlation_length(h, 1 * um) == pytest.approx(20, rel=0.15)


def test_roughness_1D_uniform():
    np.random.seed(1)
    h = uo.roughness_1D(np.arange(10_000.0), t=1, s=2, kind="uniform")
    assert np.abs(h).max() <= 1
    assert h.std() == pytest.approx(2 / np.sqrt(12), rel=0.03)


def test_roughness_2D_has_the_axes_y_x():
    np.random.seed(1)
    xr, yr = np.arange(0, 600.0), np.arange(0, 500.0)
    h = uo.roughness_2D(xr, yr, t=(12, 4), s=2)
    assert h.shape == (500, 600)
    assert h.std() == pytest.approx(2, rel=0.06)
    along_x = np.mean([correlation_length(row, 1) for row in h[::10]])
    along_y = np.mean([correlation_length(column, 1) for column in h.T[::10]])
    assert along_x == pytest.approx(12, rel=0.2)
    assert along_y == pytest.approx(4, rel=0.25)
    assert uo.roughness_2D(xr[:50], yr[:40], t=3, s=1).shape == (40, 50)


# Widths ------------------------------------------------------------------------------------------


def test_beam_width_1D():
    u = np.exp(-(((x - 3) / wx) ** 2))
    assert uo.beam_width_1D(u, x) == pytest.approx((2 * wx, 3))
    # it failed: intensity - intensity - min()
    with_background = np.sqrt(np.abs(u) ** 2 + 0.3)
    assert uo.beam_width_1D(with_background, x, remove_background=True) == pytest.approx((2 * wx, 3))


@pytest.mark.parametrize("angle", [0, 30 * degrees])
def test_beam_width_2D(angle):
    intensity = gaussian_2D(angle)
    dx, dy, axis, moments = uo.beam_width_2D(x, y, intensity)
    assert (dx, dy) == pytest.approx((2 * wx, 2 * wy), rel=1e-3)
    assert axis == pytest.approx(angle, abs=1e-3)
    assert moments[:2] == pytest.approx((3, -5), rel=1e-3)
    again = uo.beam_width_2D(x, y, intensity + 1, remove_background=True)
    assert again[:2] == pytest.approx((dx, dy), rel=1e-3)


def test_beam_width_2D_draw(capsys):
    step = slice(None, None, 20)
    uo.beam_width_2D(x[step], y[step], gaussian_2D()[step, step], has_draw=True, verbose=True)
    assert "principal_axis" in capsys.readouterr().out
    assert len(plt.gca().patches) == 1


@pytest.mark.parametrize("percentage", [0.5, 0.2])
@pytest.mark.parametrize("background, remove", [(0, None), (0.5, "min")])
def test_FWHM1D(percentage, background, remove):
    intensity = np.exp(-2 * ((x - 3) / wx) ** 2) + background
    width = uo.FWHM1D(x, intensity, percentage, remove, has_draw=True)
    assert width == pytest.approx(wx * np.sqrt(-2 * np.log(percentage)), rel=1e-3)
    # the points drawn at the sides are on the curve
    for line in plt.gca().lines[-2:]:
        assert np.interp(line.get_xdata()[0], x, intensity) == pytest.approx(line.get_ydata()[0])
        assert line.get_ydata()[0] == pytest.approx(intensity.min() * bool(remove) + percentage, rel=0.02)


def test_FWHM1D_remove_mean():
    intensity = np.where(np.abs(x) < 25, 1 - np.abs(x) / 25, 0)  # triangle: mean 0.25
    mean = intensity.mean()
    assert uo.FWHM1D(x, intensity, 0.5, "mean") == pytest.approx(25 * (1 - mean), rel=1e-3)


def test_FWHM1D_with_few_points_and_side_lobes():
    x_few = np.arange(-20, 21.0)
    intensity = np.exp(-2 * ((x_few - 0.3) / 7) ** 2)
    for percentage in (0.2, 0.35, 0.5, 0.8):  # the error was up to 10 %
        width = uo.FWHM1D(x_few, intensity, percentage)
        assert width == pytest.approx(7 * np.sqrt(-2 * np.log(percentage)), rel=0.012)
    lobes = np.exp(-2 * (x / 3) ** 2) + 0.5 * np.exp(-2 * ((np.abs(x) - 20) / 3) ** 2)
    assert uo.FWHM1D(x, lobes, 0.5) == pytest.approx(3 * np.sqrt(2 * np.log(2)), rel=1e-3)


def test_FWHM1D_cut_by_the_window():
    half = x >= 0
    intensity = np.exp(-2 * (x[half] / wx) ** 2)
    assert uo.FWHM1D(x[half], intensity) == pytest.approx(wx * np.sqrt(np.log(2) / 2), rel=1e-3)
    assert uo.FWHM1D(x, np.ones_like(x)) == pytest.approx(100)


def test_FWHM2D_in_the_order_x_y():
    fwhm = uo.FWHM2D(x, y, gaussian_2D(), has_draw=True, xlim=(-20, 20))
    assert fwhm == pytest.approx((wx * np.sqrt(2 * np.log(2)), wy * np.sqrt(2 * np.log(2))), rel=1e-3)


def test_beam_widths_XYZ_in_the_order_x_y():
    z = np.array([0.0, 1.0])
    u = Diffractio("scalar", "field", x=x[::10], y=y[::10], z=z, wavelength=0.6 * um)
    u.u = np.sqrt(np.stack([gaussian_2D()[::10, ::10]] * 2)).astype(complex)
    width_x, width_y, _ = u.beam_widths(kind="FWHM2D", has_draw=(False, False))
    assert width_x == pytest.approx(wx * np.sqrt(2 * np.log(2)), rel=0.01)
    assert width_y == pytest.approx(wy * np.sqrt(2 * np.log(2)), rel=0.01)


def test_DOF(capsys):
    z = np.linspace(-100, 100, 4001)
    widths = 5 * np.sqrt(1 + ((z - 10) / 20) ** 2)
    dof, waist, positions = uo.DOF(z, widths, has_draw=True, verbose=True)
    assert dof == pytest.approx(40, abs=0.1)
    assert waist == pytest.approx(5)
    assert positions == pytest.approx([-10, 10, 30], abs=0.05)
    assert capsys.readouterr().out
    assert uo.DOF(z, widths, w_factor=2, w_fixed=5)[0] == pytest.approx(2 * 20 * np.sqrt(3), abs=0.1)


# MTF ---------------------------------------------------------------------------------------------


def test_get_MTF_frequency(capsys):
    freqs = np.linspace(0, 100, 11)
    MTF = 1 - freqs / 100
    assert uo.get_MTF_frequency(freqs, MTF, 0.55) == pytest.approx(45)  # interpolated; it was 40
    assert "45" in capsys.readouterr().out
    assert uo.get_MTF_frequency(freqs, 1 - freqs / 1000, 0.5) is None
    assert "does not cross" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["1D", "2D"])
def test_MTF_ideal(kind, capsys):
    MTF, cut = uo.MTF_ideal(
        0.5 * um, 10_000 * um, 100_000 * um, np.array([-100, 0, 100, 200, 300.0]), kind, has_draw=True, verbose=True
    )
    assert cut == pytest.approx(200)  # 1 / (wavelength F#) = 1 / (0.5e-3 mm x 10)
    middle = 0.5 if kind == "1D" else 2 / np.pi * (np.pi / 3 - np.sqrt(3) / 4)
    assert MTF == pytest.approx([middle, 1, middle, 0, 0], abs=1e-12)
    assert "200" in capsys.readouterr().out
    assert len(uo.MTF_ideal(0.5, 10, 100, kind=kind)[0]) == 1000


def test_MTF_ideal_without_warnings():
    """arccos was calculated also above the cut-off frequency."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MTF = uo.MTF_ideal(0.5, 10, 100, np.array([0.0, 100.0, 1e4]), kind="2D")[0]
    assert MTF[0] == pytest.approx(1) and 0 < MTF[1] < 1 and MTF[2] == 0


def test_MTF_ideal_kind():
    with pytest.raises(ValueError, match="kind"):
        uo.MTF_ideal(0.5, 10, 100, kind="3D")


def test_MTF_parameters(capsys):
    freqs = np.linspace(-250, 250, 5001)
    ideal = uo.MTF_ideal(0.5, 10, 100, freqs)[0]
    real = uo.MTF_ideal(0.5, 5, 100, freqs)[0]  # half the aperture
    strehl, ratio, at_real, at_ideal = uo.MTF_parameters((freqs, real), (freqs, ideal), lines_mm=50, verbose=True)
    assert (strehl, ratio, at_real, at_ideal) == pytest.approx((0.5, 0.5 / 0.75, 0.5, 0.75), rel=2e-3)
    assert "Strehl" in capsys.readouterr().out


# Spectra, normalization and parameters -----------------------------------------------------------


def test_spectra():
    wavelengths = np.linspace(0.4, 0.8, 401)
    gauss = uo.gauss_spectrum(wavelengths, 0.6, 0.03)
    assert gauss.sum() == pytest.approx(1)
    assert np.sum(gauss * wavelengths) == pytest.approx(0.6)
    assert np.sqrt(np.sum(gauss * (wavelengths - 0.6) ** 2)) == pytest.approx(0.03, rel=1e-3)
    assert uo.gauss_spectrum(wavelengths, 0.6, 0.03, normalize=False).max() == pytest.approx(1)
    assert uo.uniform_spectrum(wavelengths) == pytest.approx(1 / 401)
    assert (uo.uniform_spectrum(np.array([1, 2]), normalize=False) == 1).all()


@pytest.mark.parametrize("kind", ["amplitude", "intensity"])
def test_normalize_scalar(kind):
    u = Diffractio("scalar", "field", x=x, wavelength=0.6 * um)
    u.u = 3j * np.exp(-((x / wx) ** 2))
    new = u.normalize(kind=kind, new_field=True)
    assert np.abs(u.u).max() == pytest.approx(3)
    assert new.intensity().max() == pytest.approx(1)  # with 'intensity' it was 1/9
    u.normalize(kind=kind)
    assert u.u == pytest.approx(new.u)


@pytest.mark.parametrize("axes", ["x", "xy", "xz", "xyz", "z"])
def test_normalize_vector_keeps_the_relation_of_E_and_H(axes):
    positions = {name: np.linspace(0, 1, 3 + i) for i, name in enumerate(axes)}
    field = Diffractio("vector", "field", **positions, wavelength=0.6 * um)
    names = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    for i, name in enumerate(names):
        setattr(field, name, np.full(field.Ex.shape, i + 1.0, dtype=complex))
    field.normalize("intensity")
    values = [np.unique(getattr(field, name)).item() for name in names]
    assert values == pytest.approx(np.arange(1, 7) / np.sqrt(14))


def test_normalize_kind():
    u = Diffractio("scalar", "field", x=x, wavelength=0.6 * um)
    with pytest.raises(ValueError, match="kind"):
        u.normalize(kind="power")


def test_field_parameters():
    u = np.array([1, -2, 1j])
    amplitude, intensity, phase = uo.field_parameters(u)
    assert amplitude == pytest.approx([1, 2, 1])
    assert intensity == pytest.approx([1, 4, 1])
    assert phase == pytest.approx([0, np.pi, np.pi / 2])
    assert uo.field_parameters(u, has_amplitude_sign=True)[0][:2] == pytest.approx([1, -2])


def test_convert_phase2heigths():
    assert uo.convert_phase2heigths(2 * np.pi, 0.6, 1.5 + 0.1j, 1) == pytest.approx(1.2)


# Fresnel equations -------------------------------------------------------------------------------

theta = np.array([0, 20, 40, 60, 80]) * degrees
silver = 0.06 + 4.2j


@pytest.mark.parametrize("n1, n2", [(1, 1.5), (1.5, 1), (1, silver), (1.5, silver)])
def test_fresnel_equations(n1, n2):
    t_TM, t_TE, r_TM, r_TE = uo.fresnel_equations(theta, 0.6, n1, n2, has_draw=False)
    cos_1 = np.cos(theta)
    cos_2 = np.sqrt(1 - (n1 / n2 * np.sin(theta)) ** 2 + 0j)
    assert r_TE == pytest.approx((n1 * cos_1 - n2 * cos_2) / (n1 * cos_1 + n2 * cos_2))
    assert r_TM == pytest.approx((n2 * cos_1 - n1 * cos_2) / (n2 * cos_1 + n1 * cos_2))
    assert t_TE == pytest.approx(2 * n1 * cos_1 / (n1 * cos_1 + n2 * cos_2))
    assert t_TM == pytest.approx(2 * n1 * cos_1 / (n2 * cos_1 + n1 * cos_2))


@pytest.mark.parametrize("n1, n2", [(1, 1.5), (1.5, 1), (1, silver), (1.5, silver)])
def test_energy_is_conserved(n1, n2):
    T_TM, T_TE, R_TM, R_TE = uo.transmitances_reflectances(theta, 0.6, n1, n2)
    assert T_TE + R_TE == pytest.approx(np.ones(5))
    assert T_TM + R_TM == pytest.approx(np.ones(5))  # with metals T_TM was wrong
    from_kx = uo.transmitances_reflectances_kx(2 * np.pi / 0.6 * n1 * np.sin(theta), 0.6, n1, n2, has_draw=False)
    assert np.array(from_kx) == pytest.approx(np.array([T_TM, T_TE, R_TM, R_TE]))


@pytest.mark.parametrize("n1, n2", [(1 + 1j, 1), (1 + 1j, 1.5), (1.5 + 0.1j, silver)])
def test_transmittance_from_absorbing_medium(n1, n2):
    """T is the ratio of the fluxes Re(E x H*) along z of the transmitted and incident waves. T_TE was wrong. B237"""
    T_TM, T_TE, _, _ = uo.transmitances_reflectances(theta, 0.6, n1, n2)
    t_TM, t_TE, _, _ = uo.fresnel_equations(theta, 0.6, n1, n2, has_draw=False)
    cos_1 = np.cos(theta)
    cos_2 = np.sqrt(1 - (n1 / n2 * np.sin(theta)) ** 2 + 0j)
    # TE: H = n cos E;  TM: Ex = cos E, H = n E
    assert T_TE == pytest.approx(np.real(n2 * cos_2) * abs(t_TE) ** 2 / np.real(n1 * cos_1))
    assert T_TM == pytest.approx(np.real(np.conj(n2) * cos_2) * abs(t_TM) ** 2 / np.real(np.conj(n1) * cos_1))
    # at normal incidence there is no difference between TE and TM
    T_TM, T_TE, _, _ = uo.transmitances_reflectances(np.array([0.0]), 0.6, n1, n2)
    assert T_TE == pytest.approx(T_TM)


def test_brewster_and_total_reflection():
    brewster = np.array([np.arctan(1.5)])
    assert uo.transmitances_reflectances(brewster, 0.6, 1, 1.5)[2] == pytest.approx(0, abs=1e-12)
    beyond = np.array([50 * degrees])
    assert uo.transmitances_reflectances(beyond, 0.6, 1.5, 1)[2:] == (pytest.approx(1), pytest.approx(1))


def test_fresnel_outputs():
    only = [False, True, False, True]
    t_TM, t_TE, r_TM, r_TE = uo.fresnel_equations(theta, 0.6, 1, 1.5, only, has_draw=False)
    assert t_TM is None and r_TM is None and len(t_TE) == len(r_TE) == 5
    T_TM, T_TE, R_TM, R_TE = uo.transmitances_reflectances(theta, 0.6, 1, 1.5, only)
    assert T_TM is None and R_TM is None and len(T_TE) == len(R_TE) == 5


@pytest.mark.parametrize("function", [uo.fresnel_equations, uo.fresnel_equations_kx])
def test_fresnel_drawings(function):
    argument = theta if function is uo.fresnel_equations else 2 * np.pi / 0.6 * 1.5 * np.sin(theta)
    results = function(argument, 0.6, 1.5, 1, has_draw=True, kind="amplitude_phase")
    # total reflection: the phase of the reflected waves is drawn (in fresnel_equations it was always 0)
    lines = plt.gcf().axes[1].lines
    for line, value in zip(lines, results):
        assert line.get_ydata() == pytest.approx(np.angle(value) / degrees)
    function(argument, 0.6, 1.5, 1, has_draw=True, kind="real_imag")
    for line, value in zip(plt.gcf().axes[1].lines, results):  # it was divided by degrees
        assert line.get_ydata() == pytest.approx(np.imag(value))


@pytest.mark.parametrize("function", [uo.transmitances_reflectances, uo.transmitances_reflectances_kx])
def test_transmitances_drawings(function):
    results = function(theta, 0.6, 1, 1.5, has_draw=True)
    for line, value in zip(plt.gca().lines, results):
        assert line.get_ydata() == pytest.approx(value)
    assert [line.get_label()[1] for line in plt.gca().lines] == ["T", "T", "R", "R"]  # they were t and r


# Extrema and envelopes ---------------------------------------------------------------------------

angles = np.linspace(-10, 10, 20_001) * degrees


def slit(width=50 * um, wavelength=0.5 * um):
    return np.sinc(width * np.sin(angles) / wavelength) ** 2


@pytest.mark.parametrize("is_angles", [True, False])
@pytest.mark.parametrize("has_logarithm", [True, False])
def test_determine_extrema_of_a_slit(is_angles, has_logarithm, capsys):
    (i_min, i_max), (minima, maxima), (I_min, I_max) = uo.determine_extrema(
        slit(), angles, is_angles=is_angles, change_order_0=False, has_logarithm=has_logarithm
    )
    order = np.round(50 * np.sin(minima) / 0.5)
    assert np.sin(minima) == pytest.approx(order * 0.5 / 50, abs=2e-5)
    assert set(np.abs(order)) == set(range(1, 18))
    assert I_min == pytest.approx(0, abs=1e-5)
    assert I_max.max() == pytest.approx(1)
    assert (np.diff(I_min) != 0).any() and len(i_max) == len(maxima)
    assert "minima" in capsys.readouterr().out


def test_determine_extrema_with_the_central_maximum():
    without = uo.determine_extrema(slit(), angles, change_order_0=False, has_draw=False, verbose=False)
    with_0 = uo.determine_extrema(slit(), angles, change_order_0=True, has_draw=False, verbose=False)
    assert set(with_0[0][0]) - set(without[0][0]) == {10_000}


@pytest.mark.parametrize("has_logarithm", [True, False])
def test_envelopes(has_logarithm):
    envelope = np.exp(-((angles / (8 * degrees)) ** 2))
    intensity = envelope * (1 + 0.6 * np.cos(2 * np.pi * 100 * np.sin(angles)))
    upper, lower, contrast = uo.envelopes(angles, intensity, has_draw=True, has_logarithm=has_logarithm)
    inside = np.abs(angles) < 9 * degrees
    assert upper[inside] == pytest.approx(1.6 * envelope[inside], rel=0.01)
    assert lower[inside] == pytest.approx(0.4 * envelope[inside], rel=0.01)
    assert contrast[inside] == pytest.approx(0.6, abs=0.01)


# Refractive index of a file ----------------------------------------------------------------------


def test_refractive_index(monkeypatch):
    pd = pytest.importorskip("pandas")
    wavelengths = np.linspace(0.4, 0.8, 41)
    n, kappa = 1.5 + 0.01 / wavelengths**2, 0.1 * wavelengths
    table = pd.DataFrame({"Wavelength, µm": wavelengths, "n": n, "k": kappa})
    monkeypatch.setattr(pd, "read_excel", lambda filename: table)  # openpyxl is not needed
    assert uo.refractive_index("glass.xlsx", 0.6328) == pytest.approx((1.5 + 0.01 / 0.6328**2, 0.06328), abs=1e-4)
    data = uo.refractive_index("glass.xlsx", 0.6328, raw=True, has_draw=True)
    assert np.array(data) == pytest.approx(np.array([wavelengths, n, kappa]))
