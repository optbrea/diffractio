"""Regenerate the figures of README.rst that are in docs/images.

    python docs/images/make_readme_images.py                  # all the figures
    python docs/images/make_readme_images.py fields star_rgb  # only some of them

- readme_3D_EH.gif: fields E and H of a plane wave focused by a glass sphere (FP_WPM in 3D); the sliders move the
  planes of the six drawings, which rotate together. About 10 seconds.
- readme_3D_slices.gif (not in README.rst now; the pages of the old versions in PyPI use it): a plane wave through a glass sphere (WPM in 3D); the XY plane moves along z
  (Scalar_field_XYZ.video_slices). About 30 seconds.
- readme_rotating_star_mono.gif and readme_rotating_star_rgb.gif: a larger rotating star with red light, and
  with red, green and blue light (three WPM for each angle, one color channel each). About 40 seconds.
- readme_3D_projections.png: the projections with sliders of the notebook
  docs/source/tutorial_scalar/scalar_XYZ/wpm_bpm_xyz.ipynb (output of the cell with drawing="projections"
  and sliders=True). Execute that notebook first if the drawing has changed.

Run it from any folder: the paths are relative to this file.
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np

from diffractio import Diffractio, um

IMAGES = Path(__file__).resolve().parent
SOURCE = IMAGES.parent / "source"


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
        logarithm=3,
        draw_borders=True,
        slice_center=(15 * um, 0, 50 * um),
    )
    print(f"readme_3D_slices.gif: {Path(gif).stat().st_size / 1e6:.2f} MB")


def make_fields(width: int = 720):
    """readme_3D_EH.gif: the sliders move the plane z, then x, then y, and the view of the six drawings rotates."""
    from matplotlib import colormaps
    from matplotlib.colors import to_rgb
    from PIL import Image

    x = np.linspace(-3 * um, 3 * um, 128)
    z = np.linspace(-2.5 * um, 5 * um, 200)
    wavelength = 0.6328 * um

    source = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    source.plane_wave()
    E0 = Diffractio("vector", "source", x=x, y=x, wavelength=wavelength)
    E0.constant_polarization(source, v=(1, 0))
    mask = Diffractio("scalar", "mask", x=x, y=x, z=z, wavelength=wavelength)
    mask.sphere(r0=(0 * um, 0 * um, 0 * um), radius=1.5 * um, refractive_index=1.5)

    EM = Diffractio("vector", "field", x=x, y=x, z=z, wavelength=wavelength)
    EM.refractive_index_from_scalarXYZ(mask)
    EM.incident_field(E0)
    EM.FP_WPM(absorbing_edges=False, kappa=0.05, verbose=False)

    start = (0 * um, 0 * um, 1.6 * um)
    pl = EM.draw(
        kind="EH",
        drawing="slices",
        scale="scaled",
        slice_center=start,
        draw_borders=True,
        sliders=True,
        off_screen=True,
        show=False,
    )
    sliders = pl.widgets.slider_widgets
    camera = pl.renderers[0].camera  # the same in all the panels
    camera.zoom(0.95)  # place for the rotation
    position, up = camera.position, camera.up

    def sweep(first, low, high, num_frames):
        """Positions first -> high -> low -> first, slower at the ends."""
        middle, amplitude = (low + high) / 2, (high - low) / 2
        phase = np.arcsin((first - middle) / amplitude) + 2 * np.pi * np.arange(num_frames) / num_frames
        return middle + amplitude * np.sin(phase)

    moves = [(2, value) for value in sweep(start[2], z[0], z[-1], 32)]
    moves += [(axis, value) for axis in (0, 1) for value in sweep(start[axis], x[0], x[-1], 23)]
    # rotation of the view, in degrees: around the vertical axis and, less, up and down. It is periodic: the GIF loops
    phase = 2 * np.pi * np.arange(len(moves)) / len(moves)
    azimuths, elevations = 35 * np.sin(phase), 8 * np.sin(2 * phase)

    images = []
    for (axis, value), azimuth, elevation in zip(moves, azimuths, elevations):
        sliders[axis].GetRepresentation().SetValue(value)
        sliders[axis].InvokeEvent("InteractionEvent")
        camera.position, camera.up = position, up
        camera.Azimuth(azimuth)
        camera.Elevation(elevation)
        for renderer in pl.renderers:
            renderer.reset_camera_clipping_range()
        pl.render()
        image = Image.fromarray(pl.screenshot(None, return_img=True)).convert("RGB")
        images.append(image.resize((width, width * image.height // image.width), Image.Resampling.LANCZOS))
    pl.close()

    # one palette for all the frames, with the colors of the colormap and the grays, that take few pixels, and the
    # most used of the others (the sphere over the field)
    mosaic = np.concatenate([np.asarray(image) for image in images[::11]])
    others = np.array(Image.fromarray(mosaic).quantize(colors=84, method=Image.Quantize.MEDIANCUT).getpalette())
    field = np.round(255 * colormaps["seismic"](np.linspace(0, 1, 119))[:, :3]).astype(int)
    grays = np.repeat(np.linspace(0, 255, 41).round().astype(int), 3)
    # border of the sphere, from its color to white and to a light gray blue (its surface)
    border = np.array(to_rgb("deepskyblue"))
    border = np.concatenate(
        [border + np.linspace(0, 0.8, 6)[:, None] * (np.array(end) - border) for end in ((1, 1, 1), (0.7, 0.85, 0.9))]
    )
    border = np.round(255 * border).astype(int)
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.concatenate((field.ravel(), grays, border.ravel(), others[: 3 * 84])).tolist())
    pictures = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    gif = IMAGES / "readme_3D_EH.gif"
    pictures[0].save(gif, save_all=True, append_images=pictures[1:], duration=100, loop=0, optimize=True)
    print(f"{gif.name}: {len(images)} frames, {gif.stat().st_size / 1e6:.2f} MB")


WAVELENGTHS_RGB = (0.633 * um, 0.532 * um, 0.450 * um)  # red, green, blue channels
STAR_CENTER = (0 * um, 22 * um)  # (x, z)
RADIUS_STAR = 15 * um  # tips
RADIUS_INNER = RADIUS_STAR * np.sin(np.radians(18)) / np.sin(np.radians(54))  # inner vertices of the pentagram
RADIUS_HOLE = 4.4 * um  # air hole in the centre


def n_glass(wavelength: float) -> float:
    """Refractive index of a BK7-like glass (Cauchy): 1.515 (red), 1.519 (green), 1.525 (blue)."""
    return 1.5046 + 0.00420 * um**2 / wavelength**2


def star_frames_rgb(angles: np.ndarray, num_x: int = 1024, step: int = 2) -> np.ndarray:
    """Intensity of the rotating star for the three wavelengths.

    Returns:
        np.ndarray: (num_angles, 3, num_z, num_x) intensities, subsampled by step
    """
    x0 = np.linspace(-25 * um, 25 * um, num_x)
    z0 = np.linspace(0 * um, 50 * um, num_x)
    center = STAR_CENTER

    frames = np.zeros((len(angles), 3, num_x // step, num_x // step), dtype=np.float32)
    for channel, wavelength in enumerate(WAVELENGTHS_RGB):
        source = Diffractio("scalar", "source", x=x0, wavelength=wavelength)
        source.gauss_beam(A=1, x0=0 * um, z0=0 * um, w0=7 * um, theta=0)
        field = Diffractio("scalar", "mask", x=x0, z=z0, wavelength=wavelength, n_background=1)
        field.incident_field(source)
        for i, angle in enumerate(angles):
            phi = np.pi + angle + np.arange(10) * np.pi / 5  # phi = pi: tip towards -z
            radii = np.where(np.arange(10) % 2 == 0, RADIUS_STAR, RADIUS_INNER)
            vertices = np.column_stack((center[1] + radii * np.cos(phi), center[0] + radii * np.sin(phi)))
            field.clear_refractive_index()
            field.clear_field()
            field.polygon(vertices=vertices, refractive_index=n_glass(wavelength))
            field.cylinder(r0=center, radius=(RADIUS_HOLE, RADIUS_HOLE), refractive_index=1)
            field.WPM(verbose=False)
            frames[i, channel] = np.abs(field.u[::step, ::step]) ** 2
        print(f"  {wavelength / um:.3f} um: {len(angles)} frames")
    return frames


def star_outline(angle: float):
    """(x, z) curves of the borders of the star and of the hole."""
    center = STAR_CENTER
    phi = np.pi + angle + np.arange(11) * np.pi / 5
    radii = np.where(np.arange(11) % 2 == 0, RADIUS_STAR, RADIUS_INNER)
    circle = np.linspace(0, 2 * np.pi, 100)
    return [
        (center[0] + radii * np.sin(phi), center[1] + radii * np.cos(phi)),
        (center[0] + RADIUS_HOLE * np.cos(circle), center[1] + RADIUS_HOLE * np.sin(circle)),
    ]


def star_gif(images: list, gif: Path, fps: int = 12):
    """GIF that loops, with one palette for all the frames (from a mosaic of some of them): smaller, no flicker."""
    from PIL import Image

    sample = images[:: max(1, len(images) // 8)]
    palette = Image.fromarray(np.concatenate(sample, axis=1)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    pictures = [Image.fromarray(image).quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    pictures[0].save(gif, save_all=True, append_images=pictures[1:], duration=1000 // fps, loop=0, optimize=True)
    print(f"{gif.name}: {gif.stat().st_size / 1e6:.2f} MB")


def star_images(data: np.ndarray, angles: np.ndarray, title: str, width: int, cmap: str | None = None) -> list:
    """Frames of the star drawn with matplotlib: data (num_angles, 3, z, x) as RGB, or (num_angles, z, x) with cmap."""
    import matplotlib.pyplot as plt

    def image_data(frame):
        return np.transpose(frame, (2, 1, 0)) if cmap is None else frame.T

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(width / 100, 0.8 * width / 100), dpi=100, layout="constrained")
        image = ax.imshow(
            image_data(data[0]), extent=(0, 50, -25, 25), origin="lower", interpolation="bilinear", cmap=cmap
        )
        if cmap is not None:
            image.set_clim(0, 1)
        lines = [ax.plot(z, x, color="white", lw=0.6, alpha=0.6)[0] for x, z in star_outline(angles[0])]
        ax.set_xlabel(r"z ($\mu m$)")
        ax.set_ylabel(r"x ($\mu m$)")
        ax.set_title(title, fontsize=10)
        images = []
        for frame, angle in zip(data, angles):
            image.set_data(image_data(frame))
            for line, (x, z) in zip(lines, star_outline(angle)):
                line.set_data(z, x)
            fig.canvas.draw()
            images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    return images


def make_star_rgb(top: float = 0.5, saturation: float = 1.5, width: int = 400):
    """readme_rotating_star_mono.gif and readme_rotating_star_rgb.gif: the rotating star with red light, and with
    red, green and blue light (72 WPM per color, about 40 s).

    The amplitude, sqrt(I), is divided by top times its maximum (and cut at 1). In the polychromatic GIF each
    wavelength is drawn in its own channel, with the common maximum of the three: where they overlap the light is
    white, and the colored beams are due to the diffraction (it scales with the wavelength) and to the dispersion
    of the glass. The colors are made more saturated by the factor saturation (a visual enhancement, 1 = no
    change). The monochromatic GIF is the red channel (633 nm) with the colormap of the intensity.
    """
    import matplotlib

    matplotlib.use("Agg")

    angles = np.radians(np.arange(72))  # 72 degrees is the same star as 0 degrees: the GIF loops
    frames = star_frames_rgb(angles)
    rgb = np.clip(np.sqrt(frames / frames.max()) / top, 0, 1)
    grey = rgb.mean(axis=1, keepdims=True)
    rgb = np.clip(grey + saturation * (rgb - grey), 0, 1)
    red = np.clip(np.sqrt(frames[:, 0] / frames[:, 0].max()) / top, 0, 1)

    images = star_images(red, angles, r"$\lambda$ = 633 nm", width, cmap="gist_heat")
    star_gif(images, IMAGES / "readme_rotating_star_mono.gif")
    images = star_images(rgb, angles, r"$\lambda$ = 633, 532, 450 nm", width)
    star_gif(images, IMAGES / "readme_rotating_star_rgb.gif")


def make_projections():
    """readme_3D_projections.png: saved output of the notebook wpm_bpm_xyz (projections with sliders)."""
    notebook = SOURCE / "tutorial_scalar" / "scalar_XYZ" / "wpm_bpm_xyz.ipynb"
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


FIGURES = {"fields": make_fields, "slices": make_slices, "star_rgb": make_star_rgb, "projections": make_projections}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
