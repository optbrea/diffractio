"""Scale of Scalar_field_XYZ.video and Scalar_field_XZ.video: logarithm, normalize, and limits common to all the planes
(B247). Each frame is as the image of its plane."""

from contextlib import contextmanager

import matplotlib.pyplot as plt
import numpy as np
import pytest

from diffractio import scalar_fields_XYZ as module
from diffractio import scalar_fields_XZ as module_XZ
from diffractio import um
from diffractio.scalar_fields_X import Scalar_field_X
from diffractio.scalar_fields_XY import Scalar_field_XY
from diffractio.utils_drawing import log_scale

AMPLITUDES = np.array([1.0, 2.0, 0.1])  # of each plane


class Recorder:
    """Instead of the writer of the video: it keeps the image and the limits of the colors of each frame."""

    def __init__(self):
        self.images, self.limits = [], []

    @contextmanager
    def saving(self, fig, filename, dpi):
        self.fig = fig
        yield

    def grab_frame(self, **kwargs):
        image = self.fig.axes[0].images[0]
        self.images.append(np.array(image.get_array()))
        self.limits.append(image.get_clim())


@pytest.fixture
def profile():
    x = np.linspace(-10 * um, 10 * um, 21)
    X, Y = np.meshgrid(x, x)
    return 0.5 + 0.5 * np.exp(-(X**2 + Y**2) / 25)  # between 0.5 and 1, it is never 0


def make_video(monkeypatch, profile, **options):
    x = np.linspace(-10 * um, 10 * um, 21)
    field = module.Scalar_field_XYZ(x, x, np.linspace(0, 10 * um, 3), 0.6328 * um)
    field.u = AMPLITUDES[:, None, None] * profile * np.array([1, -1, 1])[:, None, None] + 0j
    recorder = Recorder()
    monkeypatch.setattr(module, "video_writer", lambda filename, fps: recorder)
    field.video("video.webm", **options)
    assert len(recorder.images) == 3
    return recorder


def test_intensity_from_0_to_the_maximum_of_all_the_planes(monkeypatch, profile):
    video = make_video(monkeypatch, profile)
    for image, amplitude, limits in zip(video.images, AMPLITUDES, video.limits):
        np.testing.assert_allclose(image, (amplitude * profile) ** 2)
        assert limits == pytest.approx((0, 4))


def test_real_with_symmetric_limits(monkeypatch, profile):
    video = make_video(monkeypatch, profile, kind="real")
    assert video.images[1].min() == pytest.approx(-2)
    for limits in video.limits:
        assert limits == pytest.approx((-2, 2))


def test_logarithm_with_the_maximum_of_all_the_planes(monkeypatch, profile):
    video = make_video(monkeypatch, profile, logarithm=2)
    for image, amplitude, limits in zip(video.images, AMPLITUDES, video.limits):
        np.testing.assert_allclose(image, log_scale((amplitude * profile) ** 2, 2, reference=4))
        assert limits == pytest.approx((0, 1))


@pytest.mark.parametrize("normalize", [True, "maximum"])
@pytest.mark.parametrize("logarithm", [0, 2])
def test_normalize_each_plane(monkeypatch, profile, normalize, logarithm):
    video = make_video(monkeypatch, profile, normalize=normalize, logarithm=logarithm)
    expected = log_scale(profile**2, 2) if logarithm else profile**2
    for image, limits in zip(video.images, video.limits):
        np.testing.assert_allclose(image, expected)
        assert limits == pytest.approx((0, 1))


def test_normalize_mean(monkeypatch, profile):
    video = make_video(monkeypatch, profile, normalize="mean")
    for image, limits in zip(video.images, video.limits):
        assert image.mean() == pytest.approx(1)
        assert limits == pytest.approx((0, (profile**2).max() / (profile**2).mean()))


def test_phase_is_not_scaled(monkeypatch, profile):
    plain = make_video(monkeypatch, profile, kind="phase")
    scaled = make_video(monkeypatch, profile, kind="phase", logarithm=2, normalize=True)
    np.testing.assert_array_equal(plain.images, scaled.images)
    assert scaled.limits[0] == pytest.approx((-np.pi, np.pi))


@pytest.mark.parametrize("normalize", [False, True, "mean"])
def test_field_without_light(monkeypatch, profile, normalize):
    video = make_video(monkeypatch, 0 * profile, logarithm=1, normalize=normalize)
    assert not np.any(video.images)


@pytest.mark.parametrize("kind", ["intensity", "amplitude", "phase"])
@pytest.mark.parametrize("logarithm", [0, 2])
def test_XYZ_frames_as_the_images(monkeypatch, profile, kind, logarithm):
    dark = np.where(profile > 0.6, profile, 0)  # with points without light
    video = make_video(monkeypatch, dark, kind=kind, logarithm=logarithm, normalize=True)
    x = np.linspace(-10 * um, 10 * um, 21)
    for amplitude, frame in zip(AMPLITUDES * [1, -1, 1], video.images):
        image = Scalar_field_XY(x, x, 0.6328 * um)
        image.u = amplitude * dark + 0j
        image.draw(kind, logarithm=logarithm, normalize=True)
        expected = np.ma.filled(plt.gca().images[0].get_array(), np.nan)
        plt.close("all")
        if kind == "phase":
            expected = np.radians(expected)  # the images are in degrees
            assert np.isnan(expected).any()
        np.testing.assert_allclose(np.ma.filled(np.ma.masked_invalid(frame), np.nan), expected, atol=1e-12)


@pytest.mark.parametrize("kind", ["intensity", "amplitude", "phase"])
@pytest.mark.parametrize("logarithm", [0, 2])
@pytest.mark.parametrize("normalize", [True, False])
def test_XZ_frames_as_the_images(monkeypatch, kind, logarithm, normalize):
    x, z = np.linspace(-10 * um, 10 * um, 41), np.linspace(0, 10 * um, 4)
    profile = np.where(np.abs(x) < 7, np.exp(-(x**2) / 25), 0) * np.exp(1j * x / 5)
    field = module_XZ.Scalar_field_XZ(x, z, 0.6328 * um)
    field.u = np.array([1, 2, 0.1, 0.5])[:, None] * profile
    lines, limits = [], []

    class Animation:
        def __init__(self, fig, animate, frames, **kwargs):
            for i in frames:
                animate(i)
                lines.append(fig.axes[0].lines[0].get_ydata())
                limits.append(fig.axes[0].get_ylim())

        def save(self, *args, **kwargs):
            pass

    monkeypatch.setattr(module_XZ.animation, "FuncAnimation", Animation)
    field.video(kind, logarithm=logarithm, normalize=normalize, frames_reduction=1, filename="video.webm")
    assert len(lines) == 4 and len(set(limits)) == 1
    if normalize is False and kind != "phase":  # the planes are compared
        maximum = [line.max() for line in lines]
        assert maximum[1] > maximum[0] > maximum[2]
        assert limits[0] == pytest.approx((0, 1.05 * maximum[1]))
        return
    for i, line in enumerate(lines):
        image = Scalar_field_X(x, 0.6328 * um)
        image.u = field.u[i]
        image.draw(kind, logarithm=logarithm, normalize=normalize)
        np.testing.assert_allclose(line, plt.gca().lines[0].get_ydata(), atol=1e-12)
        plt.close("all")
