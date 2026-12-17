"""Videos in WebM (VP9). The videos were only .mp4 (H.264) or .avi: VS Code does not play H.264 ('no video with
supported format and MIME type found'). Now the writers are chosen by the extension with utils_drawing.video_writer:
.webm (VP9: browsers, readthedocs and VS Code), .mp4 (H.264 with yuv420p), .avi and .gif."""

import json
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from diffractio import mm, um
from diffractio.scalar_fields_XYZ import Scalar_field_XYZ
from diffractio.scalar_fields_XZ import Scalar_field_XZ
from diffractio.scalar_sources_X import Scalar_source_X
from diffractio.utils_drawing import video_writer

has_ffmpeg = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not has_ffmpeg, reason="needs ffmpeg and ffprobe")


def codec(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)["streams"][0]["codec_name"]


def field_XZ():
    x = np.linspace(-50 * um, 50 * um, 64)
    z = np.linspace(50 * um, 250 * um, 40)
    u0 = Scalar_source_X(x=x, wavelength=0.6328 * um)
    u0.gauss_beam(x0=0, w0=10 * um, z0=0)
    u = Scalar_field_XZ(x=x, z=z, wavelength=0.6328 * um)
    u.incident_field(u0)
    u.RS(verbose=False)
    return u


def field_XYZ():
    x = np.linspace(-50 * um, 50 * um, 32)
    z = np.linspace(1 * mm, 2 * mm, 6)
    u = Scalar_field_XYZ(x=x, y=x, z=z, wavelength=0.6328 * um)
    u.u = np.ones_like(u.u)
    return u


def test_unknown_extension():
    with pytest.raises(ValueError, match="webm"):
        video_writer("video.mov", fps=10)


@needs_ffmpeg
@pytest.mark.parametrize("extension, expected", [(".webm", "vp9"), (".mp4", "h264")])
def test_XZ_video(tmp_path, extension, expected):
    path = tmp_path / f"video{extension}"
    field_XZ().video(filename=str(path), time_video=1, frames_reduction=4)
    assert codec(path) == expected


@needs_ffmpeg
@pytest.mark.parametrize("extension, expected", [(".webm", "vp9"), (".mp4", "h264")])
def test_XYZ_video(tmp_path, extension, expected):
    path = tmp_path / f"video{extension}"
    field_XYZ().video(str(path), fps=5)
    assert codec(path) == expected


@needs_ffmpeg
def test_video_slices_webm(tmp_path):
    pytest.importorskip("pyvista")
    path = tmp_path / "slices.webm"
    field_XYZ().video_slices(str(path), num_frames=3, window_size=(200, 200))
    assert codec(path) == "vp9"
