"""Scalar_mask_XZ.image with images of any size (B243), dust of Scalar_mask_X (B244) and kind of video (B245)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import um
from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.scalar_masks_XZ import Scalar_mask_XZ

WAVELENGTH = 0.6328 * um


def _mask_with_image(tmp_path, shape_image, shape_mesh):
    """Mask of shape_mesh = (z, x) with an image that is white in the first half of its rows (z)."""
    data = np.zeros(shape_image)
    data[: shape_image[0] // 2] = 1
    filename = str(tmp_path / "image.png")
    plt.imsave(filename, data, cmap="gray", vmin=0, vmax=1)
    z = np.linspace(0, 20 * um, shape_mesh[0])
    x = np.linspace(-10 * um, 10 * um, shape_mesh[1])
    mask = Scalar_mask_XZ(x, z, WAVELENGTH)
    mask.image(filename, n_max=1.5, n_min=1.0, invert=True)
    return mask


@pytest.mark.parametrize("shape_image", [(50, 40), (128, 64), (300, 200)])
def test_image_is_fitted_to_the_mesh(tmp_path, shape_image):
    mask = _mask_with_image(tmp_path, shape_image, (128, 64))
    assert mask.n.shape == mask.X.shape == (128, 64)
    # far from the step, the two halves of the image are at the same place of the mesh
    np.testing.assert_allclose(mask.n[:60], 1.5, atol=1e-6)
    np.testing.assert_allclose(mask.n[68:], 1.0, atol=1e-6)


@pytest.mark.parametrize("percentage", [0.05, 0.2])
def test_dust_returns_the_covered_fraction(percentage):
    np.random.seed(1)
    mask = Scalar_mask_X(np.linspace(-500 * um, 500 * um, 4096), WAVELENGTH)
    _, percentage_real = mask.dust(percentage=percentage, size=20 * um)
    assert percentage_real == pytest.approx(np.mean(np.abs(mask.u) < 0.5), abs=1e-6)
    assert percentage_real < 0.5


def test_video_with_a_wrong_kind_is_an_error(tmp_path):
    x = np.linspace(-5 * um, 5 * um, 16)
    field = Scalar_field_XYZ(x, x, np.linspace(0, 5 * um, 3), WAVELENGTH)
    with pytest.raises(ValueError, match="kind"):
        field.video(str(tmp_path / "video.webm"), kind="wrong")
