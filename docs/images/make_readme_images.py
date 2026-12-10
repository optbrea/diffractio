"""Regenerate the figures of README.rst that are in docs/images.

    python docs/images/make_readme_images.py              # the three figures
    python docs/images/make_readme_images.py slices star  # only some of them

- readme_3D_slices.gif: a plane wave through a glass sphere (WPM in 3D); the XY plane moves along z
  (Scalar_field_XYZ.video_slices). About 30 seconds.
- readme_rotating_star_xz.gif: the video docs/source/examples_scalar/rotating_star_xz.mp4 as a GIF.
- readme_3D_projections.png: the projections with sliders of the notebook
  docs/source/tutorial_scalar/scalar_XYZ/wpm-bpm 3d.ipynb (output of the cell with drawing="projections"
  and sliders=True). Execute that notebook first if the drawing has changed.

It needs ffmpeg for readme_rotating_star_xz.gif. Run it from any folder: the paths are relative to this file.
"""

import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from diffractio import Diffractio, um

IMAGES = Path(__file__).resolve().parent
SOURCE = IMAGES.parent / "source"

# palette per GIF: few colors and 'diff' mode keep the files small (< 2.5 MB)
GIF_FILTER = (
    "fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
    "[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
    "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
)


def to_gif(source: str, gif: Path, fps: int, width: int, colors: int, framerate: int | None = None):
    """Convert a video or a numbered sequence of images to a GIF that loops."""
    command = ["ffmpeg", "-v", "error", "-y"]
    if framerate is not None:
        command += ["-framerate", str(framerate)]
    command += ["-i", source, "-vf", GIF_FILTER.format(fps=fps, width=width, colors=colors), "-loop", "0", str(gif)]
    subprocess.run(command, check=True)
    print(f"{gif.name}: {gif.stat().st_size / 1e6:.2f} MB")


def sphere():
    """Glass sphere illuminated by a plane wave, propagated with WPM."""
    x = np.linspace(-50 * um, 50 * um, 128)
    y = np.linspace(-50 * um, 50 * um, 128)
    z = np.linspace(0 * um, 150 * um, 160)
    wavelength = 2 * um

    mask = Diffractio("scalar", "mask", x=x, y=y, z=z, wavelength=wavelength)
    mask.sphere(r0=(15 * um, 0 * um, 50 * um), radius=(22 * um, 22 * um, 22 * um), refractive_index=1.5)

    source = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    source.plane_wave()
    mask.incident_field(source)
    mask.WPM(has_edges=False, verbose=False)
    return mask


def make_slices():
    """readme_3D_slices.gif: the XY plane goes along z and back (98 frames)."""
    gif = sphere().video_slices(
        IMAGES / "readme_3D_slices.gif",
        drawing="slices",
        normal="z",
        num_frames=50,
        fps=12,
        window_size=(480, 480),
        logarithm=1e3,
        draw_borders=True,
        slice_center=(15 * um, 0, 50 * um),
    )
    print(f"readme_3D_slices.gif: {Path(gif).stat().st_size / 1e6:.2f} MB")


def make_star():
    """readme_rotating_star_xz.gif from the video of the example rotating_star_xz."""
    video = SOURCE / "examples_scalar" / "rotating_star_xz.mp4"
    to_gif(str(video), IMAGES / "readme_rotating_star_xz.gif", fps=10, width=440, colors=64)


def make_projections():
    """readme_3D_projections.png: saved output of the notebook wpm-bpm 3d (projections with sliders)."""
    notebook = SOURCE / "tutorial_scalar" / "scalar_XYZ" / "wpm-bpm 3d.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and '"projections"' in code and "sliders=True" in code:
            for output in cell.get("outputs", []):
                png = output.get("data", {}).get("image/png")
                if png:
                    (IMAGES / "readme_3D_projections.png").write_bytes(base64.b64decode(png))
                    print("readme_3D_projections.png: from", notebook.name)
                    return
    raise RuntimeError(f"no image of 'projections' with sliders in {notebook}: execute the notebook first")


FIGURES = {"slices": make_slices, "star": make_star, "projections": make_projections}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
