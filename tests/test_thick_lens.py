"""Paraxial thick lens: utils_math.thick_lens, and the focal returned by the lenses of the XZ and XYZ masks (B155)."""

import numpy as np
import pytest

from diffractio import um
from diffractio.scalar_masks_X import Scalar_mask_X
from diffractio.scalar_masks_XYZ import Scalar_mask_XYZ
from diffractio.scalar_masks_XZ import Scalar_mask_XZ
from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.utils_math import thick_lens, thick_lens_focal


def lensmaker(R1, R2, d, n, n0=1.0):
    """Focal length from the power P = P1 + P2 - d P1 P2 / n."""
    P1 = 0 if R1 is None else (n - n0) / R1
    P2 = 0 if R2 is None else (n0 - n) / R2
    return n0 / (P1 + P2 - d * P1 * P2 / n)


class Test_thick_lens:
    def test_keys(self):
        info = thick_lens((100, -100), 20, 1.5)
        for key in ("f", "FFL", "BFL", "z_V1", "z_V2", "z_H1", "z_H2", "z_F1", "z_F2"):
            assert key in info

    def test_biconvex_symmetric(self):
        R, d, n = 100, 20, 1.5
        info = thick_lens((R, -R), d, n, z0=10)
        f = lensmaker(R, -R, d, n)
        assert info["f"] == pytest.approx(f)
        assert info["z_V1"] == 10 and info["z_V2"] == 30
        # symmetric lens: principal planes symmetric about the centre
        assert info["z_H1"] - 10 == pytest.approx(30 - info["z_H2"])
        assert info["z_F1"] == pytest.approx(info["z_H1"] - f)
        assert info["z_F2"] == pytest.approx(info["z_H2"] + f)
        assert info["BFL"] == pytest.approx(info["z_F2"] - info["z_V2"])
        assert info["FFL"] == pytest.approx(info["BFL"])

    def test_thin_lens_limit(self):
        info = thick_lens((50, -80), 1e-9, 1.5)
        assert info["f"] == pytest.approx(1 / (0.5 * (1 / 50 + 1 / 80)))
        assert info["z_H1"] == pytest.approx(0, abs=1e-6)
        assert info["z_H2"] == pytest.approx(0, abs=1e-6)

    def test_plano_convex(self):
        # plane face first: H2 at the curved (second) face, BFL = f
        d, n = 10, 1.5
        info = thick_lens((None, -50), d, n)
        assert info["f"] == pytest.approx(100)
        assert info["z_H2"] == pytest.approx(d)
        assert info["BFL"] == pytest.approx(100)
        assert info["z_H1"] == pytest.approx(d / n)

    def test_convex_plano(self):
        # curved face first: H1 at the first face, BFL = f - d / n
        d, n = 10, 1.5
        info = thick_lens((50, np.inf), d, n)
        assert info["f"] == pytest.approx(100)
        assert info["z_H1"] == pytest.approx(0)
        assert info["BFL"] == pytest.approx(100 - d / n)

    def test_in_water(self):
        info = thick_lens((100, -100), 20, 1.5, n0=1.33)
        assert info["f"] == pytest.approx(lensmaker(100, -100, 20, 1.5, n0=1.33))
        assert info["f"] == pytest.approx(395.66, abs=0.01)

    def test_no_power(self):
        info = thick_lens((None, None), 5, 1.5)
        assert np.isinf(info["f"]) and np.isinf(info["BFL"]) and np.isinf(info["z_F2"])

    def test_complex_index_uses_real_part(self):
        assert thick_lens((100, -100), 20, 1.5 + 0.01j)["f"] == pytest.approx(thick_lens((100, -100), 20, 1.5)["f"])

    def test_thick_lens_focal_unchanged(self):
        assert thick_lens_focal((1 / 100, -1 / 100), 20, 1.5) == pytest.approx(lensmaker(100, -100, 20, 1.5))
        assert thick_lens_focal((0, 0), 20, 1.5) == np.inf


class Test_focal_of_masks:
    """B155: the focal returned by lens() and aspheric_lens() ignored n_background."""

    def mask_XZ(self, n_background):
        x = np.linspace(-60 * um, 60 * um, 64)
        z = np.linspace(0, 60 * um, 64)
        return Scalar_mask_XZ(x=x, z=z, wavelength=0.6328 * um, n_background=n_background)

    def mask_XYZ(self, n_background):
        x = np.linspace(-60 * um, 60 * um, 16)
        z = np.linspace(0, 60 * um, 16)
        return Scalar_mask_XYZ(x=x, y=x, z=z, wavelength=0.6328 * um, n_background=n_background)

    @pytest.mark.parametrize("n_background", [1.0, 1.33])
    def test_lens_XZ(self, n_background):
        focal, _ = self.mask_XZ(n_background).lens(
            r0=(0, 10 * um),
            aperture_radius=50 * um,
            radii=(100 * um, -100 * um),
            thickness=20 * um,
            refractive_index=1.5,
        )
        assert focal == pytest.approx(lensmaker(100, -100, 20, 1.5, n0=n_background))

    @pytest.mark.parametrize("n_background", [1.0, 1.33])
    def test_aspheric_lens_XZ(self, n_background):
        focal, _ = self.mask_XZ(n_background).aspheric_lens(
            r0=(0, 10 * um),
            aperture_radius=50 * um,
            cx=(1 / (100 * um), -1 / (100 * um)),
            thickness=20 * um,
            refractive_index=1.5,
        )
        assert focal == pytest.approx(lensmaker(100, -100, 20, 1.5, n0=n_background))

    @pytest.mark.parametrize("n_background", [1.0, 1.33])
    def test_lens_XYZ(self, n_background):
        focal, _ = self.mask_XYZ(n_background).lens(
            r0=(0, 0, 10 * um),
            aperture_radius=50 * um,
            radii=(100 * um, -100 * um),
            thickness=20 * um,
            refractive_index=1.5,
        )
        assert focal == pytest.approx(lensmaker(100, -100, 20, 1.5, n0=n_background))

    def test_gradient_index_gives_nan(self):
        focal, _ = self.mask_XZ(1.0).lens(
            r0=(0, 10 * um),
            aperture_radius=50 * um,
            radii=(100 * um, -100 * um),
            thickness=20 * um,
            refractive_index="1.5 + 0 * X",
        )
        assert np.isnan(focal)


def test_focus_of_wpm_propagation():
    """The maximum of intensity on the axis after a slow lens is near the paraxial focus z_F2.

    The beam is limited to the aperture of the lens. The surfaces are steps of dz in the grid, so the optical path has
    errors up to dz (n - 1): dz (n - 1) = lambda / 10 here (with dz = 0.75 um there is no focus). The maximum is
    ~1 um before z_F2 by diffraction (Fresnel number ~ 10) and a few um more by spherical aberration.
    """
    wavelength = 0.5 * um
    R, d, n, aperture = 300 * um, 20 * um, 1.5, 40 * um
    x = np.linspace(-150 * um, 150 * um, 2048)
    z = np.linspace(0, 450 * um, 4500)
    z0 = 10 * um

    u0 = Scalar_source_X(x=x, wavelength=wavelength)
    u0.plane_wave()
    slit = Scalar_mask_X(x=x, wavelength=wavelength)
    slit.slit(x0=0, size=2 * aperture)
    t = Scalar_mask_XZ(x=x, z=z, wavelength=wavelength, n_background=1.0)
    t.incident_field(u0 * slit)
    t.lens(r0=(0, z0), aperture_radius=aperture, radii=(R, -R), thickness=d, refractive_index=n)
    t.WPM(verbose=False)

    info = thick_lens((R, -R), d, n, z0=z0)
    axis = np.abs(t.u[:, np.argmin(np.abs(x))]) ** 2
    after = z > z0 + d + 50 * um
    z_max = z[after][np.argmax(axis[after])]
    assert z_max == pytest.approx(info["z_F2"], abs=0.025 * info["f"])
    assert z_max < info["z_F2"]
