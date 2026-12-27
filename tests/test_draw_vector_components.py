"""Drawings of the components of the fields: points drawn in large fields (B228, B229), the field is not modified by
its drawing (B230), and labels of the panels (B231)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.scalar_fields_XZ import Scalar_field_XZ
from diffractio.utils_drawing import draw_several_fields, reduce_matrix_size
from diffractio.vector_fields_X import Vector_field_X
from diffractio.vector_fields_XY import Vector_field_XY
from diffractio.vector_fields_XZ import Vector_field_XZ

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def vector_field(cls, num_1=30, num_2=24):
    """Random field, with light in all the components."""
    axes = [np.linspace(-10, 10, num_1), np.linspace(-8, 8, num_2)]
    u = cls(*axes[: 1 if cls is Vector_field_X else 2], 0.6)
    rng = np.random.default_rng(1)
    for name in COMPONENTS:
        shape = u.Ex.shape
        setattr(u, name, rng.normal(size=shape) + 1j * rng.normal(size=shape))
    return u


def images():
    return [ax for ax in plt.gcf().axes if ax.images]


def test_reduce_matrix_size_each_axis():
    x, y = np.arange(1600), np.arange(3100)
    image = np.zeros((len(y), len(x)))
    assert reduce_matrix_size("standard", x, y, image).shape == (517, 534)
    assert reduce_matrix_size("standard", x, y[:900], image[:900]).shape == (900, 1600)


@pytest.mark.parametrize("kind", ["intensities", "phases", "fields", "intensities_rz"])
def test_large_fields_XY(kind):
    u = vector_field(Vector_field_XY, 1600, 3100)
    u.draw(kind=kind)
    assert {ax.images[0].get_array().shape for ax in images()} == {(517, 534)}


@pytest.mark.parametrize("options", [{}, {"normalize": True}, {"logarithm": 2}])
@pytest.mark.parametrize(
    "cls, kinds",
    [
        (Vector_field_X, ("intensities", "fields", "stokes")),
        (Vector_field_XY, ("EH", "E2H2", "intensities", "fields")),
        (Vector_field_XZ, ("E", "H", "EH", "E2H2", "intensities", "phases")),
    ],
)
def test_vector_drawings_do_not_modify_the_field(cls, kinds, options):
    u = vector_field(cls)
    before = [getattr(u, name).copy() for name in COMPONENTS]
    for kind in kinds:
        u.draw(kind=kind, **options)
        for name, old in zip(COMPONENTS, before):
            np.testing.assert_array_equal(getattr(u, name), old, err_msg=f"{kind} {name}")


@pytest.mark.parametrize("kind", ["intensity", "amplitude", "phase", "field", "real_field"])
def test_scalar_drawings_do_not_modify_the_field(kind):
    u = Scalar_field_XY(np.linspace(-10, 10, 30), np.linspace(-8, 8, 24), 0.6)
    u.u = np.exp(-(u.X**2 + u.Y**2) / 8 + 1j * u.X)
    before = u.u.copy()
    u.draw(kind=kind)
    np.testing.assert_array_equal(u.u, before)


def test_title_of_real_field():
    u = Scalar_field_XY(np.linspace(-10, 10, 30), np.linspace(-8, 8, 24), 0.6)
    u.u = np.exp(1j * u.X)
    u.draw(kind="real_field", title="a title")
    assert plt.gcf().get_suptitle() == "a title"


def test_draw_incident_field_XZ_saves_the_file(tmp_path):
    """The name of the file was given by position to Scalar_field_X.draw."""
    u = Scalar_field_XZ(np.linspace(-10, 10, 30), np.linspace(0, 8, 24), 0.6)
    u.u0.u = np.ones_like(u.x, dtype=complex)
    filename = tmp_path / "incident.png"
    u.draw_incident_field(filename=str(filename))
    assert filename.exists()


def test_draw_several_fields_does_not_modify_the_field():
    u = Scalar_field_XY(np.linspace(-10, 10, 30), np.linspace(-8, 8, 24), 0.6)
    u.u = np.exp(-(u.X**2 + u.Y**2) / 8 + 1j * u.X)
    before = u.u.copy()
    draw_several_fields((u, u), kinds=("real", "real"))
    np.testing.assert_array_equal(u.u, before)


def test_draw_refractive_index_does_not_modify_n():
    u = Scalar_field_XZ(np.linspace(-10, 10, 30), np.linspace(0, 8, 24), 0.6)
    u.n = np.where(np.abs(u.X) < 4, 1.5 + 0.1j, 1.0 + 0j)
    before = u.n.copy()
    u.draw_refractive_index(kind="real")
    np.testing.assert_array_equal(u.n, before)


@pytest.mark.parametrize("draw_z, columns", [(True, 3), (False, 2)])
@pytest.mark.parametrize("kind, square", [("EH", ""), ("E2H2", "^2")])
@pytest.mark.parametrize("cls, labels", [(Vector_field_XY, "xy"), (Vector_field_XZ, "zx")])
def test_labels_of_EH(cls, labels, kind, square, draw_z, columns):
    vector_field(cls).draw(kind=kind, draw_z=draw_z)
    axes = images()
    assert len(axes) == 2 * columns
    for i, ax in enumerate(axes):
        row, column = divmod(i, columns)
        assert ax.get_title() == f"{'EH'[row]}$_{'xyz'[column]}{square}$"
        assert ax.get_xlabel() == (rf"{labels[0]} ($\mu$m)" if row == 1 else "")
        assert ax.get_ylabel() == (rf"{labels[1]} ($\mu$m)" if column == 0 else "")


@pytest.mark.parametrize("kind", ["E", "H"])
def test_labels_of_E_XZ(kind):
    vector_field(Vector_field_XZ).draw(kind=kind)
    assert [ax.get_xlabel() for ax in images()] == [r"z ($\mu$m)"] * 3
    assert [ax.get_ylabel() for ax in images()] == [r"x ($\mu$m)", "", ""]
