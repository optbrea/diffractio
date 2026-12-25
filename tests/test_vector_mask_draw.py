"""Vector_mask_XY.draw (B187): kinds, null elements and phase of null amplitudes.

- The four elements of the Jones matrix are always drawn. An element that is 0 (J01 and J10 of a diagonal mask) is
  drawn as 0, also its phase.
- The phase of an element is drawn as 0 where its amplitude is below percentage_intensity of the largest amplitude
  of the four elements: the phase of 0 is not defined, and that of rounding errors (1e-17) is noise.
- An unknown kind raises ValueError (before, nothing was drawn; 'jones' was compared as a substring). 'amplitude'
  and 'phase', as in the drawings of the fields, are 'amplitudes' and 'phases'.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.diffractio import Diffractio

x = np.linspace(-50 * um, 50 * um, 64)
wavelength = 0.6328 * um


def mask(kind="quarter_waveplate"):
    m = Diffractio("vector", "mask", x=x, y=x, wavelength=wavelength)
    if kind == "quarter_waveplate":
        m.quarter_waveplate(azimuth=0)  # diagonal: J01 = J10 = 0
    else:
        m.polarizer_linear(azimuth=30 * np.pi / 180)  # four elements different from 0
    return m


def panels(figure):
    """Image of each panel of a figure, by its title."""
    return {
        ax.get_title(): np.ma.filled(ax.get_images()[0].get_array().astype(float), np.nan)
        for ax in figure.axes
        if ax.get_images()
    }


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


@pytest.mark.parametrize(
    "kind, figures",
    [("amplitudes", 1), ("phases", 1), ("jones", 2), ("jones_real", 1), ("jones_imag", 1), ("jones_ap", 2)]
)
def test_four_elements_drawn(kind, figures):
    result = mask().draw(kind=kind)
    assert len(result) == figures
    for figure in result:
        assert sorted(panels(figure)) == ["J00", "J01", "J10", "J11"]


def test_null_elements():
    amplitudes, phases = mask().draw(kind="jones_ap")
    for name in ("J01", "J10"):
        assert np.all(panels(amplitudes)[name] == 0)
        assert np.all(panels(phases)[name] == 0)


def test_phase_of_rounding_errors_is_0():
    m = mask("polarizer")
    m.M01 = m.M01 + 1e-17 * np.exp(2j * np.pi * np.random.default_rng(0).random(m.M01.shape))  # noise
    m.pupil(r0=(0, 0), radius=30 * um)  # 0 outside the circle
    m.M10 = 1e-17 * np.exp(2j * np.pi * np.random.default_rng(1).random(m.M10.shape))  # only noise
    (phases,) = m.draw(kind="phases")
    images = panels(phases)
    assert np.all(images["J10"] == 0)
    for phase in images.values():
        assert np.all(phase[m.X**2 + m.Y**2 > (32 * um) ** 2] == 0)


@pytest.mark.parametrize("alias, kind", [("amplitude", "amplitudes"), ("phase", "phases")])
def test_singular_names(alias, kind):
    assert len(mask().draw(kind=alias)) == 1


def test_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        mask().draw(kind="jone")


def test_jones_real_and_imag():
    """'jones_real' and 'jones_imag' are the two figures of 'jones'."""
    m = mask()
    real, imag = m.draw(kind="jones")
    for kind, figure, part in (("jones_real", real, np.real), ("jones_imag", imag, np.imag)):
        (alone,) = m.draw(kind=kind)
        assert np.allclose(panels(alone)["J11"], part(m.M11))
        assert all(np.array_equal(panels(alone)[name], panels(figure)[name]) for name in panels(figure))


@pytest.mark.parametrize("kind, same", [("jones_ampl", "amplitudes"), ("jones_phase", "phases")])
def test_jones_ampl_and_phase(kind, same):
    (figure,), (expected,) = mask().draw(kind=kind), mask().draw(kind=same)
    assert figure.get_suptitle() == expected.get_suptitle() == same
    assert all(np.array_equal(panels(figure)[name], panels(expected)[name]) for name in panels(expected))
