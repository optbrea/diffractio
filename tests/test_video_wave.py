"""video_wave of Scalar_field_XZ: the wave in motion, real part of u exp(-i w t)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image, ImageSequence

from diffractio import um
from diffractio.scalar_fields_XZ import Scalar_field_XZ


def plane_wave(num_z=200):
    x, z = np.linspace(-5 * um, 5 * um, 16), np.linspace(0 * um, 6 * um, num_z)
    field = Scalar_field_XZ(x=x, z=z, wavelength=2 * um)
    field.u = np.exp(2j * np.pi * z / field.wavelength)[:, None] * np.ones(len(x))
    return field


def images(monkeypatch, field, tmp_path, **options):
    """The data of each frame that is drawn."""
    from matplotlib.image import AxesImage

    seen, set_data = [], AxesImage.set_data
    monkeypatch.setattr(AxesImage, "set_data", lambda self, A: (seen.append(np.array(A)), set_data(self, A))[1])
    field.video_wave(str(tmp_path / "wave.gif"), **options)
    return seen


def test_the_wave_travels_towards_z(monkeypatch, tmp_path):
    field = plane_wave()
    frames = images(monkeypatch, field, tmp_path, frames_period=8)
    k = 2 * np.pi / field.wavelength
    shifts = {round(float(np.angle(np.sum(f[0] * np.exp(-1j * k * field.z))) % (2 * np.pi) / (2 * np.pi) * 8)) % 8 for f in frames}
    assert shifts == set(range(8))  # all the phases of a period
    last = frames[-7:]  # consecutive frames: the crest advances one eighth of the wavelength
    for i, f in enumerate(last, start=1):
        np.testing.assert_allclose(f[0], np.cos(k * (field.z - i * field.wavelength / 8)), atol=1e-6)


def test_frames_periods_and_figures(tmp_path):
    figures, path = plt.get_fignums(), tmp_path / "wave.gif"
    field = plane_wave()
    u = field.u.copy()
    field.video_wave(str(path), periods=2, frames_period=6, fps=10)
    assert sum(1 for _ in ImageSequence.Iterator(Image.open(path))) == 12
    assert plt.get_fignums() == figures  # it closes its figure
    np.testing.assert_array_equal(field.u, u)  # and the field does not change


def test_gain_changes_the_scale_of_colors(monkeypatch, tmp_path):
    from matplotlib.image import AxesImage

    limits = []
    monkeypatch.setattr(AxesImage, "set_clim", lambda self, vmin=None, vmax=None: limits.append((vmin, vmax)))
    plane_wave().video_wave(str(tmp_path / "wave.gif"), frames_period=2, gain=4)
    np.testing.assert_allclose(limits[-1], (-0.25, 0.25))


def test_warning_when_the_wave_is_not_sampled(tmp_path):
    with pytest.warns(UserWarning, match="video_wave"):
        plane_wave(num_z=5).video_wave(str(tmp_path / "wave.gif"), frames_period=2)
