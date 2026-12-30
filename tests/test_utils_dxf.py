"""load_dxf, and the method dxf of the masks XY and XZ, with files drawn here."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import Diffractio, um

ezdxf = pytest.importorskip("ezdxf")

from diffractio.utils_dxf import binarize, load_dxf, set_pixel_size  # noqa: E402


@pytest.fixture
def filename(tmp_path):
    """Frame of 40 x 20 with a filled rectangle at the lower left quarter: x from 0 to 20, y from 0 to 10."""
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_solid([(0, 0), (20, 0), (0, 10), (20, 10)], dxfattribs={"color": 7})
    msp.add_point((40, 20), dxfattribs={"color": 7})
    path = tmp_path / "rectangle.dxf"
    doc.saveas(path)
    return str(path)


def is_lower_left(image, margin=3):
    """The image, with y growing with the rows, is 1 only at the lower left quarter (without its borders)."""
    rows, columns = image.shape
    expected = np.zeros(image.shape)
    expected[: rows // 2, : columns // 2] = 1
    sure = np.ones(image.shape, dtype=bool)
    sure[:margin] = sure[-margin:] = sure[rows // 2 - margin : rows // 2 + margin] = False
    sure[:, :margin] = sure[:, -margin:] = sure[:, columns // 2 - margin : columns // 2 + margin] = False
    return np.array_equal(image[sure], expected[sure])


def test_load_dxf(filename, tmp_path, monkeypatch, capsys):
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.chdir(folder)
    figures = plt.get_fignums()
    image, p_min, p_max, msp = load_dxf(filename, (200, 100), verbose=True)
    assert image.shape == (100, 200)
    assert set(np.unique(image)) == {0, 1}
    assert is_lower_left(np.flipud(image))
    assert p_min == pytest.approx([0, 0])
    assert p_max == pytest.approx([40, 20])
    assert len(msp) == 2
    assert "p_max" in capsys.readouterr().out
    assert os.listdir(folder) == []  # it wrote temp.png in the working folder
    assert plt.get_fignums() == figures  # and it left a figure open


def test_load_dxf_errors(tmp_path):
    with pytest.raises(OSError, match="cannot be read"):
        load_dxf(str(tmp_path / "missing.dxf"), (10, 10))
    text = tmp_path / "text.dxf"
    text.write_text("this is not a drawing")
    with pytest.raises((OSError, ValueError), match="load_dxf"):
        load_dxf(str(text), (10, 10))


def test_binarize_and_pixel_size():
    assert binarize(np.array([[0, 128], [129, 255]])).tolist() == [[0, 0], [1, 1]]
    assert binarize(np.array([0.2, 0.7]), 0.5).tolist() == [0, 1]
    figure = set_pixel_size(plt.figure(dpi=50), (300, 200))
    assert figure.get_size_inches() * 50 == pytest.approx([300, 200])
    plt.close(figure)


@pytest.mark.parametrize("units, factor", [("um", 1), ("mm", 1000), ("inches", 25400)])
def test_mask_XY(filename, units, factor):
    t = Diffractio("scalar", "mask", axes="XY", wavelength=0.6 * um)
    t.dxf(filename, num_pixels=(200, 100), units=units)
    assert (t.x[0], t.x[-1], t.y[0], t.y[-1]) == pytest.approx((0, 40 * factor, 0, 20 * factor))
    assert is_lower_left(np.real(t.u))


def test_mask_XY_with_axes_extent_and_invert(filename):
    x, y = np.linspace(0, 40, 200), np.linspace(0, 20, 100)
    t = Diffractio("scalar", "mask", x=x, y=y, wavelength=0.6 * um)
    t.dxf(filename)
    assert is_lower_left(np.real(t.u))
    t.dxf(filename, invert=True)
    assert is_lower_left(1 - np.real(t.u))
    from diffractio.scalar_masks_XY import Scalar_mask_XY

    t = Scalar_mask_XY(None, None, 0.6 * um)
    t.dxf(filename, num_pixels=(200, 100), extent=(-1, 1, -3, 3))
    assert (t.x[0], t.x[-1], t.y[0], t.y[-1]) == (-1, 1, -3, 3)


def test_mask_XZ(filename):
    x, z = np.linspace(0, 20, 100), np.linspace(0, 40, 200)
    t = Diffractio("scalar", "mask", x=x, z=z, wavelength=0.6 * um, n_background=1)
    t.dxf(filename, n_max=1.5)
    # horizontal axis of the drawing: z; vertical axis: x. The arrays are (z, x)
    assert t.n.shape == (200, 100)
    assert is_lower_left((np.real(t.n).T - 1) / 0.5)


@pytest.mark.parametrize("extent", [None, (-1, 1, 5, 9)])
def test_mask_XZ_without_axes(filename, extent):
    from diffractio.scalar_masks_XZ import Scalar_mask_XZ

    t = Scalar_mask_XZ(None, None, 0.6 * um)
    t.dxf(filename, n_max=1.5, num_pixels=(200, 100), extent=extent)
    limits = (0, 20, 0, 40) if extent is None else extent
    assert (t.x[0], t.x[-1], t.z[0], t.z[-1]) == pytest.approx(limits)
    assert is_lower_left((np.real(t.n).T - 1) / 0.5)


# With the positions of the mask, the drawing is at its coordinates (B236) ------------------------------------------


@pytest.fixture
def rectangle(tmp_path):
    """Only a filled rectangle, x from 0 to 20, y from 0 to 10."""
    doc = ezdxf.new()
    doc.modelspace().add_solid([(0, 0), (20, 0), (0, 10), (20, 10)], dxfattribs={"color": 7})
    path = tmp_path / "only_rectangle.dxf"
    doc.saveas(path)
    return str(path)


def limits(positions, inside):
    """First and last positions inside the object."""
    return positions[inside][0], positions[inside][-1]


@pytest.mark.parametrize("num_x, num_y", [(121, 61), (601, 61), (121, 601)])
def test_XY_real_coordinates(rectangle, num_x, num_y):
    x, y = np.linspace(-10, 50, num_x), np.linspace(-20, 40, num_y)
    t = Diffractio("scalar", "mask", x=x, y=y, wavelength=0.6 * um)
    t.dxf(rectangle)
    inside = np.real(t.u) > 0.5
    dx, dy = x[1] - x[0], y[1] - y[0]
    assert limits(x, inside.any(axis=0)) == pytest.approx((0, 20), abs=1.5 * dx)
    assert limits(y, inside.any(axis=1)) == pytest.approx((0, 10), abs=1.5 * dy)
    assert inside.sum() * dx * dy == pytest.approx(200, abs=60 * max(dx, dy))


@pytest.mark.parametrize("num_z", [101, 401, 1601])
def test_XZ_does_not_depend_on_the_number_of_planes(rectangle, num_z):
    """The object was narrower in z with more planes."""
    x, z = np.linspace(-20, 20, 161), np.linspace(-10, 90, num_z)
    t = Diffractio("scalar", "mask", x=x, z=z, wavelength=0.6 * um)
    t.dxf(rectangle, n_max=1.5)
    inside = np.real(t.n) > 1.25
    assert limits(z, inside.any(axis=1)) == pytest.approx((0, 20), abs=1.5 * (z[1] - z[0]))
    assert limits(x, inside.any(axis=0)) == pytest.approx((0, 10), abs=1.5 * (x[1] - x[0]))


def test_units_with_positions(filename):
    x, y = np.linspace(0, 40, 200) * 1000, np.linspace(0, 20, 100) * 1000
    t = Diffractio("scalar", "mask", x=x, y=y, wavelength=0.6 * um)
    t.dxf(filename, units="mm")
    assert is_lower_left(np.real(t.u))
    with pytest.raises(ValueError, match="units"):
        t.dxf(filename, units="cm")


def test_out_of_the_window(filename):
    x = np.linspace(100, 200, 50)
    t = Diffractio("scalar", "mask", x=x, y=x, wavelength=0.6 * um)
    with pytest.warns(UserWarning, match="out of the window"):
        t.dxf(filename)
    assert not np.any(t.u)


def test_pixels_that_are_not_square(filename):
    """Without positions the drawing fills the image, also with another proportion of pixels."""
    t = Diffractio("scalar", "mask", axes="XY", wavelength=0.6 * um)
    t.dxf(filename, num_pixels=(100, 300))
    assert is_lower_left(np.real(t.u))


def test_XZ_background_is_n_background(rectangle):
    """The drawing was n_background + n_max - n_min: 1.83 instead of 1.5 with n_background = 1.33 and n_min = 1 (B246)."""
    x, z = np.linspace(-20, 20, 81), np.linspace(-10, 30, 81)
    t = Diffractio("scalar", "mask", x=x, z=z, wavelength=0.6 * um, n_background=1.33)
    t.dxf(rectangle, n_max=1.5)
    np.testing.assert_allclose(np.unique(t.n), [1.33, 1.5])
    n = t.n.copy()
    t.n[:] = 1.33
    with pytest.warns(DeprecationWarning, match="n_min"):
        t.dxf(rectangle, n_max=1.5, n_min=1)
    np.testing.assert_array_equal(t.n, n)
