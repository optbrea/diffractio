"""MTF, MTF_profile, MTF_profiles, MTF_radial and beam_width_4s of Scalar_field_XY compared with analytical results.

Gaussian field exp(-x**2 / wx**2 - y**2 / wy**2), rotated an angle:
    - MTF of the intensity: exp(-pi**2 (wx**2 fx**2 + wy**2 fy**2) / 2), and of the field, its square.
    - D4sigma widths: 2 wx and 2 wy.
Focus of a lens with a circular aperture: diffraction limited MTF, with cutoff frequency D / (wavelength focal).
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.special import j1

from diffractio import degrees, um
from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.utils_optics import MTF_ideal, beam_width_2D

wavelength = 0.6328 * um
# different windows, numbers of points and steps in x and y, to detect swapped axes
x = np.linspace(-60 * um, 60 * um, 241)
y = np.linspace(-50 * um, 50 * um, 251)
fx = np.linspace(-60, 60, 121)  # cycles / mm
fy = np.linspace(-50, 50, 81)
wx, wy = 12 * um, 7 * um


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def gaussian(wx=wx, wy=wy, angle=0.0, r0=(0.0, 0.0)):
    u = Scalar_field_XY(x, y, wavelength)
    X, Y = u.X - r0[0], u.Y - r0[1]
    along = X * np.cos(angle) + Y * np.sin(angle)
    across = -X * np.sin(angle) + Y * np.cos(angle)
    u.u = np.exp(-(along**2) / wx**2 - across**2 / wy**2).astype(complex)
    return u


def MTF_gaussian(fx, fy, incoherent=True, wx=wx, wy=wy):
    """fx and fy in cycles / mm"""
    exponent = np.pi**2 * ((wx * fx / 1000) ** 2 + (wy * fy / 1000) ** 2)
    return np.exp(-exponent / 2) if incoherent else np.exp(-exponent)


@pytest.mark.parametrize("incoherent", [True, False])
@pytest.mark.parametrize("r0", [(0.0, 0.0), (5 * um, -8 * um)])
def test_MTF_gaussian(incoherent, r0):
    """The MTF does not depend on the position of the beam."""
    mtf = gaussian(r0=r0).MTF(fx, fy, incoherent=incoherent)
    assert mtf.shape == (len(fy), len(fx))
    assert np.allclose(mtf, MTF_gaussian(*np.meshgrid(fx, fy), incoherent), atol=1e-6)


@pytest.mark.parametrize("angle", [0, 30 * degrees, 90 * degrees, -45 * degrees])
@pytest.mark.parametrize("incoherent", [True, False])
def test_MTF_profile_gaussian(angle, incoherent):
    freqs, mtf = gaussian().MTF_profile(fx, fy, angle=angle, length=45, incoherent=incoherent)
    assert np.allclose((freqs[0], freqs[-1]), (-45, 45))
    assert np.allclose(mtf, MTF_gaussian(freqs * np.cos(angle), freqs * np.sin(angle), incoherent), atol=3e-3)


def test_MTF_profile_does_not_invent_values():
    """Without length, the profile must not have values other than those of the MTF, beyond the frequencies asked for."""
    f = np.linspace(-20, 20, 81)
    freqs, mtf = gaussian().MTF_profile(f, f, angle=0, incoherent=True)
    valid = np.isfinite(mtf)
    assert np.allclose((freqs[0], freqs[-1]), (-20, 20)) and valid.all()
    freqs, mtf = gaussian().MTF_profile(f, f, angle=0, length=30, incoherent=True)
    valid = np.isfinite(mtf)
    assert np.array_equal(valid, np.abs(freqs) <= 20)
    assert np.allclose(mtf[valid], MTF_gaussian(freqs[valid], 0), atol=3e-3)


def test_MTF_profiles_are_the_profiles():
    u, angles = gaussian(), [0, 30 * degrees, 90 * degrees]
    freqs, mtfs = u.MTF_profiles(fx, fy, angles=angles, length=45, npixels=300, incoherent=True)
    assert freqs.shape == mtfs.shape == (3, 300)
    for f, mtf, angle in zip(freqs, mtfs, angles):
        assert np.allclose(mtf, MTF_gaussian(f * np.cos(angle), f * np.sin(angle)), atol=3e-3)


@pytest.mark.parametrize("incoherent", [True, False])
def test_MTF_radial_gaussian(incoherent):
    freqs, mtf = gaussian(wx=10 * um, wy=10 * um).MTF_radial(fx, fy, incoherent=incoherent, has_draw=False)
    # without the first bins, which have few frequencies, not at the center of the bin
    sel = (freqs > 3) & (freqs < 50)
    assert np.allclose(mtf[sel], MTF_gaussian(freqs[sel], 0, incoherent, 10 * um, 10 * um), atol=0.015)


def test_MTF_radial_has_draw_False():
    gaussian().MTF_radial(fx, fy, has_draw=False)
    assert plt.get_fignums() == []


def test_MTF_radial_without_empty_bins():
    """With few frequencies there are rings without points: they must not appear as MTF = 0."""
    f = np.linspace(-20, 20, 41)
    freqs, mtf = gaussian(wx=10 * um, wy=10 * um).MTF_radial(f, f, incoherent=True, has_draw=False)
    sel = np.isfinite(mtf) & (freqs > 3) & (freqs < 19)
    assert np.allclose(mtf[sel], MTF_gaussian(freqs[sel], 0, True, 10 * um, 10 * um), atol=0.02)


def diffraction_limited(f, cutoff):
    s = np.clip(np.abs(f) / cutoff, 0, 1)
    return 2 / np.pi * (np.arccos(s) - s * np.sqrt(1 - s**2))


def test_MTF_circular_aperture():
    """Airy pattern in a large window. The rings outside the window give an error of 1 %."""
    diameter, focal = 2000 * um, 20000 * um
    cutoff = 1000 * diameter / (wavelength * focal)  # 158 cycles / mm
    x0 = np.linspace(-200 * um, 200 * um, 401)
    u = Scalar_field_XY(x0, x0, wavelength)
    v = np.pi * diameter * np.sqrt(u.X**2 + u.Y**2) / (wavelength * focal) + 1e-12
    u.u = (2 * j1(v) / v).astype(complex)

    f = np.linspace(-200, 200, 201)
    f_ideal = np.linspace(0, 150, 50)
    ideal, freq_cut = MTF_ideal(wavelength, diameter, focal, f_ideal, kind="2D")
    assert np.isclose(freq_cut, cutoff)
    assert np.allclose(ideal, diffraction_limited(f_ideal, cutoff))
    for angle in (0, 45 * degrees):
        freqs, mtf = u.MTF_profile(f, f, angle=angle, length=190, incoherent=True)
        assert np.allclose(mtf, diffraction_limited(freqs, cutoff), atol=0.02)

    # coherent: the pupil, 1 up to half of the cutoff frequency
    freqs, mtf = u.MTF_profile(f, f, angle=0, length=190, incoherent=False)
    assert np.allclose(mtf[np.abs(freqs) < 0.4 * cutoff], 1, atol=0.1)
    assert np.allclose(mtf[np.abs(freqs) > 0.6 * cutoff], 0, atol=0.1)


@pytest.mark.parametrize("r0", [(0.0, 0.0), (6 * um, -4 * um)])
def test_beam_width_4s_gaussian(r0):
    dx, dy, _, moments = gaussian(r0=r0).beam_width_4s(has_draw=False)
    assert np.allclose((dx, dy), (2 * wx, 2 * wy), rtol=1e-4)
    assert np.allclose(moments, (*r0, wx**2 / 4, wy**2 / 4, 0), atol=1e-3)


@pytest.mark.parametrize("angle", [20 * degrees, -35 * degrees])
def test_beam_width_4s_rotated_gaussian(angle):
    dx, dy, principal_axis, _ = gaussian(angle=angle).beam_width_4s(has_draw=False)
    assert np.allclose((dx, dy), (2 * wx, 2 * wy), rtol=1e-4)
    assert np.isclose(principal_axis, angle, atol=1e-4)


def test_beam_width_4s_uniform_circle():
    """4 sigma of a uniform circle is its diameter."""
    u = Scalar_field_XY(x, y, wavelength)
    u.u = (u.X**2 + u.Y**2 < (30 * um) ** 2).astype(complex)
    dx, dy, _, _ = u.beam_width_4s(has_draw=False)
    assert np.allclose((dx, dy), 60 * um, rtol=0.01)


@pytest.mark.parametrize("function", ["beam_width_4s", "beam_width_2D"])
@pytest.mark.parametrize("widths, angle", [((12, 7), 0), ((7, 12), 0), ((12, 7), 20 * degrees), ((7, 12), 20 * degrees)])
def test_beam_width_drawing(widths, angle, function):
    """The 4 sigma ellipse drawn is the contour 1 / e**2 of the Gaussian beam."""
    u = gaussian(*widths, angle=angle)
    if function == "beam_width_4s":
        u.beam_width_4s(has_draw=True)
    else:
        beam_width_2D(x, y, np.abs(u.u) ** 2, has_draw=True)
    ellipse = plt.gca().artists[0] if len(plt.gca().artists) else plt.gca().patches[0]
    points = ellipse.get_patch_transform().transform(ellipse.get_path().vertices)
    along = points[:, 0] * np.cos(angle) + points[:, 1] * np.sin(angle)
    across = -points[:, 0] * np.sin(angle) + points[:, 1] * np.cos(angle)
    assert np.allclose((along / widths[0]) ** 2 + (across / widths[1]) ** 2, 1, atol=0.1)
