"""Masks saved in GDSII files and loaded again, and files drawn with gdstk."""

import numpy as np
import pytest

from diffractio import Diffractio, mm, um

gdstk = pytest.importorskip("gdstk")

from diffractio.utils_gdsii import polygons_to_pixels, read_gdsii


def mask(nx=120, ny=90):
    """Different sizes and steps in x and y, so that an exchange of axes is seen."""
    x, y = 3 * um + (np.arange(nx) - 50) * 0.5 * um, -7 * um + (np.arange(ny) - 40) * 0.4 * um
    return Diffractio("scalar", "mask", x=x, y=y, wavelength=0.6328 * um)


@pytest.fixture
def filename(tmp_path):
    return str(tmp_path / "mask.gds")


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("shape", ["random", "circle", "all"])
def test_amplitude_is_recovered(filename, shape, invert):
    t = mask()
    if shape == "random":
        t.u = 1.0 * (np.random.default_rng(0).random(t.X.shape) > 0.5)
    elif shape == "circle":
        t.circle(r0=(5, -3), radius=11)
    else:
        t.u = np.ones(t.X.shape)
        if invert:
            with pytest.raises(ValueError, match="nothing"):
                t.save_gdsii(filename, invert=True)
            return
    assert t.save_gdsii(filename, invert=invert) == {1: None}
    new = mask()
    new.gdsii(filename, invert=invert)
    np.testing.assert_array_equal(new.u, t.u)


def test_polygons_are_in_their_place(filename):
    """A square: its area and its borders, in um, are those of the pixels."""
    t = mask()
    t.u = 1.0 * ((abs(t.X - 5) < 4.1) & (abs(t.Y + 3) < 2.1))
    t.save_gdsii(filename)
    points = np.concatenate(read_gdsii(filename)[1])
    xs, ys = t.x[abs(t.x - 5) < 4.1], t.y[abs(t.y + 3) < 2.1]
    np.testing.assert_allclose(points.min(axis=0), [xs[0] - 0.25, ys[0] - 0.2], atol=1e-3)
    np.testing.assert_allclose(points.max(axis=0), [xs[-1] + 0.25, ys[-1] + 0.2], atol=1e-3)


def phases(t, levels):
    return np.random.default_rng(1).integers(0, levels, t.X.shape) * 2 * np.pi / levels


@pytest.mark.parametrize("process, levels", [("etchings", 2), ("etchings", 8), ("levels", 5)])
@pytest.mark.parametrize("invert", [False, True])
def test_phase_is_recovered(filename, process, levels, invert):
    t = mask()
    t.u = np.exp(1j * (phases(t, levels) + 0.2 / levels))  # small errors, that are rounded
    layers = t.save_gdsii(filename, "phase", levels, process, invert=invert, first_layer=10)
    assert list(layers) == list(range(10, 10 + len(layers)))
    assert all((phase < 0) == invert for phase in layers.values())
    new = mask()
    new.gdsii(filename, layers)
    constant = 2 * np.pi * (levels - 1) / levels if invert else 0
    np.testing.assert_allclose(new.u * np.exp(1j * constant), np.exp(1j * phases(t, levels)), atol=1e-12)


def test_layers_of_the_etchings(filename):
    t = mask()
    t.u = np.exp(1j * phases(t, 8))
    layers = t.save_gdsii(filename, "phase", 8)
    assert layers == pytest.approx({1: np.pi, 2: np.pi / 2, 3: np.pi / 4})
    new = mask()
    new.gdsii(filename, 2)  # one layer, as an image
    level = np.round(phases(t, 8) * 4 / np.pi).astype(int)
    np.testing.assert_array_equal(new.u.real, (level & 2) > 0)


@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("levels", [2, 4, 8])
def test_smooth_edges_of_a_lens(filename, levels, invert):
    """The area of each layer is that of the zones of the lens, and the levels are those of the pixels."""
    x = np.linspace(-100, 100, 401) * um
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=0.6328 * um)
    t.lens(r0=(0, 0), focal=1.5 * mm)
    layers = t.save_gdsii(filename, "phase", levels, edges="smooth", invert=invert)
    new = t.duplicate()
    new.gdsii(filename, layers)
    constant = 2 * np.pi * (levels - 1) / levels if invert else 0
    difference = np.angle(new.u * np.exp(1j * constant) / t.u)
    # half a level, as if it was rounded, except in a few pixels that are crossed by an edge
    assert (abs(difference) < 1.05 * np.pi / levels).mean() > 0.99


def test_smooth_circle(filename):
    """The amplitude goes from 1 to 0 in some pixels: the area is that of the circle, with an error of 0.1 %."""
    x = np.linspace(-20, 20, 81) * um
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=0.6328 * um)
    t.u = np.clip((12.3 - np.hypot(t.X, t.Y)) / 3 + 0.5, 0, 1)
    t.save_gdsii(filename, edges="smooth")
    area = sum(gdstk.Polygon(points).area() for points in read_gdsii(filename)[1])
    assert area == pytest.approx(np.pi * 12.3**2, rel=1e-3)


def test_file_with_references_paths_and_units(filename):
    """A file of another program: in nm, with a cell that is repeated, a path and two layers."""
    library = gdstk.Library(unit=1e-9, precision=1e-10)
    piece = library.new_cell("PIECE")
    piece.add(gdstk.rectangle((0, 0), (2000, 1000), layer=3))
    main = library.new_cell("MAIN")
    main.add(gdstk.Reference(piece, columns=3, rows=1, spacing=(4000, 1000)))
    main.add(gdstk.FlexPath([(0, 3000), (10000, 3000)], 1000, layer=4))
    library.write_gds(filename)

    t = Diffractio("scalar", "mask", axes="XY", wavelength=0.6328 * um)
    t.gdsii(filename, num_pixels=(100, 35))
    assert t.x[0] == pytest.approx(0.05)
    expected = ((t.Y < 1) & (t.X % 4 < 2)) | (t.Y > 2.5)
    np.testing.assert_array_equal(t.u.real, expected)

    t.gdsii(filename, layers=[3], cell="PIECE")
    np.testing.assert_array_equal(t.u.real, (t.Y < 1) & (t.X < 2))


def test_polygons_with_holes_and_overlaps():
    x = np.arange(20) + 0.5
    ring = gdstk.boolean(gdstk.rectangle((2, 2), (12, 12)), gdstk.rectangle((5, 5), (9, 9)), "not")
    image = polygons_to_pixels([*ring, gdstk.rectangle((10, 10), (30, 15))], x, x)
    X, Y = np.meshgrid(x, x)
    square = lambda a, b, c, d: (X > a) & (X < b) & (Y > c) & (Y < d)
    np.testing.assert_array_equal(image, (square(2, 12, 2, 12) & ~square(5, 9, 5, 9)) | square(10, 30, 10, 15))


def test_errors(filename, tmp_path):
    t = mask()
    t.circle(r0=(5, -3), radius=11)
    for wrong in (
        {"kind": "other"},
        {"edges": "other"},
        {"kind": "phase", "levels": 6},
        {"kind": "phase", "levels": 1},
    ):
        with pytest.raises(ValueError):
            t.save_gdsii(filename, **wrong)
    with pytest.raises(ValueError):
        t.save_gdsii(filename, "phase", 4, process="other")
    t.save_gdsii(filename)
    for wrong in ({"layers": 7}, {"cell": "other"}, {"layers": {1: np.pi}, "invert": True}):
        with pytest.raises(ValueError):
            t.gdsii(filename, **wrong)
    with pytest.raises(ValueError, match="num_pixels"):
        Diffractio("scalar", "mask", axes="XY", wavelength=0.6328 * um).gdsii(filename)
    text = tmp_path / "text.gds"
    text.write_text("this is not a GDSII file")
    with pytest.raises(ValueError, match="not a GDSII"):
        t.gdsii(str(text))
