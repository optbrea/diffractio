#!/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        quarantine.py
# Purpose:     Functions not used by diffractio, its tests or its examples
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------

# flake8: noqa

"""Functions in quarantine.

These functions were in utils_common, utils_drawing, utils_optics and utils_tests, but nothing in
diffractio, its tests or its examples uses them (2026-12-11). They still work, but each one warns
with a DeprecationWarning: they will be removed in version 2.2 unless someone needs them. If you use
one of them, please tell us (https://github.com/optbrea/diffractio/issues), and it will go back to
its module.

    from diffractio.quarantine import width_percentage
"""

import datetime
import multiprocessing
import os
import time
import warnings

import matplotlib.image as mpimg

from .__init__ import degrees, np, plt, um
from .utils_math import nearest
from .utils_typing import NDArrayComplex, NDArrayFloat


def _warn_quarantine(name: str):
    """Warns that a function of this module will be removed."""
    warnings.warn(
        f"diffractio.quarantine.{name} is not used by diffractio and will be removed in version 2.2. "
        "If you need it, please open an issue at https://github.com/optbrea/diffractio/issues",
        DeprecationWarning,
        stacklevel=3,
    )


# ---- from utils_common


def several_propagations(source, masks, distances: tuple[float]):
    """performs RS propagation through several masks

    Args:
        source (Scalar_source_XY): illumination
        masks (tuple): list with several (Scalar_masks_XY)
        distances (tuple): list with seera distances


    Returns:
        Scalar_field_XY: u0 field at the last plane given by distances
        Scalar_field_XY: u1 field just at the plane of the last mask
    """

    _warn_quarantine("several_propagations")
    u0 = source

    for mask, distance in zip(masks, distances):
        u1 = u0 * mask
        u0 = u1.RS(z=distance)

    return u0, u1  # en el último plano y justo despues


def computer_parameters(verbose: bool = False) -> tuple[int, float, float, float]:
    """Determine several computer Args:
        - number of processors
        - available memory
        - total memory
        - max frequency

    Args:
        verbose (bool): If True prints data

    Returns:
        num_max_processors (int): number of processors
        info_memory (int) : Gbytes
        memory_available (int): % available memory
        freq_max (int): Maximum frequency (GHz)
    """

    _warn_quarantine("computer_parameters")
    try:
        import psutil  # not a dependency of diffractio: only this function uses it
    except ImportError as error:
        raise ImportError("computer_parameters needs psutil: pip install psutil") from error

    freq_max = psutil.cpu_freq()
    info_memory = psutil.virtual_memory()[0] / 1024**3
    memory_available = psutil.virtual_memory().available * 100 / psutil.virtual_memory().total

    num_max_processors = multiprocessing.cpu_count()

    if verbose:
        print(f"number of processors: {num_max_processors}")
        print(f"total memory        : {info_memory:1.1f} Gb")
        print(f"available memory    : {memory_available:1.0f} %")
        print(f"max frequency       : {freq_max[2]:1.0f} GHz")

    return num_max_processors, info_memory, memory_available, freq_max[2]


def print_axis_info(cls, axis: str):
    """Prints info about axis

    Args:
        cls(class): class of the modulus.
        axis(): axis x, y, z... etc.
    """

    _warn_quarantine("print_axis_info")
    x0 = eval(f"cls.{axis}[0]")
    x1 = eval(f"cls.{axis}[-1]")
    length = x1 - x0
    Dx = eval(f"cls.{axis}[1]-cls.{axis}[0]")
    axis_info = dict(axis=axis, min=x0, max=x1, length=length, Dx=Dx)
    print("   axis={axis}: min={min}, max={max}, length={length}, Dx={Dx}".format(**axis_info))


def date_in_name(filename: str) -> str:
    """introduces a date in the filename.

    Args:
        filename(str): filename

    Returns:
        (str): filename with current date
    """
    _warn_quarantine("date_in_name")
    divided = filename.split(".")
    extension = divided[-1]
    rest = divided[0:-1]
    initial_name = ".".join(rest)
    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d_%H_%M_%S_%f")
    filename_2 = f"{initial_name}_{date}.{extension}"
    return filename_2

# ---- from utils_drawing


def view_image(filename: str):
    """reproduces image

    Args:
        filename (str): filename
    """
    _warn_quarantine("view_image")
    if filename != "" and filename is not None:
        mpimg.imread(filename)
        plt.show()


def change_image_size(image_name: str, length: str = "800x600", final_filename: str = "prueba.png", dpi: int = 100):
    """change the size with imageMagick

    Args:
        image_name (str): name of file
        length (str): size of image
        final_filename (str): final filename
        dpi (int): dpi

    Examples:

    convert image_name -resize '1000' -units 300 final_filename.png
        - anchura 1000 - mantiene forma
    convert image_name -resize 'x200' final_filename.png
        - height  200  - mantiene forma
    convert image_name -resize '100x200>' final_filename.png
        - mantiene forma, lo que sea mayor
    convert image_name -resize '100x200<' final_filename.png
        - mantiene forma, lo que sea menor
    convert image_name -resize '@1000000' final_filename.png
        - mantiene la forma, con 1Mpixel
    convert image_name -resize '100x200!' final_filename.png
        - obliga a tener el tamaño, no mantiene escala
    """
    _warn_quarantine("change_image_size")
    texto = f"convert {image_name} -resize {length} {final_filename}"
    print(texto)
    os.system(texto)


def extract_image_from_video(
    nombre_video: str | None = None, num_frame: str = "[0, ]", final_filename: str = "prueba.png"
):
    """Extract images form a video using imageMagick.

    convert 'animacion.avi[15,]' animacion_frame.png. Extracts frame 15 (only 15)
    convert 'animacion.avi[15]' animacion_frame.png. Extracts the first 15
    convert 'animacion.avi[5,10]' animacion_frame.png. Extracts frame 5 and 10
    """

    _warn_quarantine("extract_image_from_video")
    texto = "convert '%s%s' %s" % (nombre_video, num_frame, final_filename)
    print(texto)
    os.system(texto)


def make_video_from_file(self, files: list, filename: str = ""):
    """make a video from file

    Args:
        files (tuple): files to add
        filename (bool, optional): final filename. Defaults to "".
    """
    _warn_quarantine("make_video_from_file")
    print("Start", files)
    if not (filename) == "":
        print("Making movie animation.mpg - this make take a while")
        texto = "mencoder 'mf://_tmp*.png' -mf kind=png:fps=10 -ovc lavc -lavcopts vcodec=wmv2 -oac copy -o " + filename
        # texto = "mencoder 'mf://home/_tmp*.png' -mf kind=png:fps=10 -ovc lavc -lavcopts vcodec=wmv2 -oac copy -o " + filename
        os.system(texto)
        # os.system("convert _tmp*.png animation2.gif")  # este sale muy grande
        # esto podria hacer mas pequeno convert -geometry 400 -loop 5  animation2.gif animation3.gif
        # cleanup
        print(files)
        for fname in files:
            os.remove(fname)
    print("exit", files)

# ---- from utils_optics


def width_percentage(x: NDArrayFloat, y: NDArrayFloat, percentage: float = 0.5, verbose: bool = False):
    """beam width (2*sigma) given at a certain height from maximum

    Args:
        x (np.array): x
        y (np.array): y
        percentage (float): percentage of height. For example: 0.5

    Returns:
        (float): width, width of at given %
        (tuple): x_list: (x[i_left], x[i_max], x[i_right])
        (tuple): x_list: (i_left, i_max, i_right)

    Notes:
        y=np.exp(-x**2/(s**2))  percentage=1/e -> width = 2*s
        y=np.exp(-x**2/(s**2))  percentage=1/e**4 -> width = 4*s
        y=np.exp(-x**2/(2*s**2))  percentage=1/e**2 =  -> width = 4*s

    """

    _warn_quarantine("width_percentage")
    maximum = y.max()
    level = percentage * maximum
    i_max = np.argmax(y)

    if i_max == 0:
        i_left = 0
        print("beam width out of range")
    else:
        i_left, _, _ = nearest(y[0:i_max], level)

    if i_max == len(y) - 1:
        i_right = len(y) - 1
        print("beam width out of range")
    else:
        i_right, _, _ = nearest(y[i_max:-1], level)
        i_right = i_right + i_max

    if verbose is True:
        print(i_left, i_max, i_right)

    width = x[i_right] - x[i_left]

    x_list = (x[i_left], x[i_max], x[i_right])
    i_list = (i_left, i_max, i_right)

    return width, x_list, i_list


def detect_intensity_range(
    x: NDArrayFloat, intensity: NDArrayFloat, percentage: float = 0.95, has_draw: bool = True, logarithm=True
):
    """Determines positions x_min, x_max where intensity of the beam is percentage

    Args:
        x (np.array): x positions
        intensity (np.array): Intensity of the 1D beam
        percentage (float): value 0-1 representing the percentage of intensity between area
        has_draw (bool): if True draws the field an the range
        logarithm (float): when has_draw, draws logarithm or normal intensity

    Returns:
        (float, float): positions (x_min, right) where intensity beam is enclosed at %.
    """

    _warn_quarantine("detect_intensity_range")
    I_cum = intensity.cumsum()

    pc = percentage + (1 - percentage) / 2
    Icum_min = (1 - pc) * I_cum.max()
    Icum_max = I_cum.max() * pc

    I_min = intensity.min()
    I_max = intensity.max()

    i_min, _, _ = nearest(I_cum, Icum_min)
    i_max, _, _ = nearest(I_cum, Icum_max)

    x_min = x[i_min]
    x_max = x[i_max]

    if has_draw is True:
        _, ax = plt.subplots()

        if logarithm is True:
            I2 = np.log(intensity + 1)
            I_min2 = np.log(I_min + 1)
            I_max2 = np.log(I_max + 1)

            I2 = I2 / I2.max()
            I_max2 = I_max2 / I_max2.max()
        else:
            I2 = intensity
            I_min2 = I_min
            I_max2 = I_max

        ax.plot(x, I2, c="r", alpha=1, lw=4)

        x_bordes = [x_min, x_max, x_max, x_min, x_min]
        y_bordes = [I_min2, I_min2, I_max2, I_max2, I_min2]

        ax.fill(x_bordes, y_bordes, c="r", alpha=0.25)

    return x_min, x_max


def get_cut_frequency(focal: float, diameter: float, wavelength: float):
    """Determines the cut frequency of a lens.
    Args:
        wavelength (float): wavelength of incoming light beam
        diameter (float): diameter of lens
        focal (float): focal distance of lens
    Returns:
        (float) freq_cut: maximum frequency of the lens
    """

    _warn_quarantine("get_cut_frequency")
    F_number = focal / diameter
    freq_cut = 1000.0 / (wavelength * F_number)  # in mm

    return freq_cut


def lines_mm_2_cycles_degree(lines_mm: NDArrayFloat, focal: float):
    """Converts lines/mm to cycles/degree. JA Gomez-Pedrero
    Args:
        lines_mm (numpy.array or float): lines_per_mm
        focal (float): focal of lens
    """

    _warn_quarantine("lines_mm_2_cycles_degree")
    frec_cycles_deg = 180 * focal * lines_mm / np.pi

    return frec_cycles_deg


def lorentz_spectrum(wavelengths: NDArrayFloat, w_central: float, Dw: float, normalize: bool = True):
    """
    Returns weights for a Lorentz spectrum

    Args:
        wavelengths (NDArrayFloat): array with wavelengths
        w_central (float): central wavelength
        Dw (float): width of the spectrum
        normalize (bool, optional): if True sum of weights is 1. Defaults to True.

    Returns:
        weights (float): Lorentz spectrum
    """

    _warn_quarantine("lorentz_spectrum")
    weights = 1 / (1 + ((wavelengths - w_central) / (Dw / 2)) ** 2)

    if normalize is True:
        weights = weights / weights.sum()

    return weights


def convert_amplitude2heigths(amplitude: NDArrayComplex, wavelength: float, kappa: float, n_background: float):
    """Amplitude and it is converted to a depth. It is useful to convert Scalar_mask_X to Scalar_mask_XZ.

    Args:
        phase (np.array): Phases
        wavelength (float): wavelength
        kappa (float): refractive index of material.
        n_background (float): refractive index of background

    Returns:
        (np.array): depths related to amplitudes
    """

    _warn_quarantine("convert_amplitude2heigths")
    eps_depth = 1e-4

    amplitude[amplitude < eps_depth] = eps_depth

    depth = np.log(amplitude) * wavelength / (-2 * np.pi * kappa)

    return depth


def size_from_diffraction_minima(
    angles_minima: np.array, wavelength, size_slit: float | None = None, has_draw: bool = False, verbose: bool = False
):
    """We have the minima of a 1D diffraction pattern and determine the size.

    _extended_summary_

    Returns:
        angles_minima (np.array):
        wavelength (float):
        size_slit (float | None):
        has_draw (bool): It draws the far field with the maxima and minima.
        verbose (bool): if True, it prints the maxima and minima.
    """
    _warn_quarantine("size_from_diffraction_minima")
    diff_angles = np.diff(angles_minima)
    diff_angles = np.diff(np.sin(angles_minima))
    sizes_slit = wavelength / diff_angles

    # i_bad = np.where(sizes_slit<0.6*size_slit)
    # sizes_slit[i_bad] = sizes_slit[i_bad]*2

    # i_good = np.where(sizes_slit<1.2*size_slit)
    # size_slit_measured_center = sizes_slit[i_good].max()

    diameter_fitting = np.polyfit(angles_minima[0:-1], sizes_slit, 2)
    estimated_diameter_fitting = diameter_fitting[2]
    size_slit_measured_center = estimated_diameter_fitting

    if size_slit is not None:
        percent_error_size_slit_center = 100 * (size_slit_measured_center - size_slit) / size_slit
        error_size_slit_center = size_slit_measured_center - size_slit
    else:
        error_size_slit_center = None

    # quadratic fitting to the diffraction minima
    fitting = np.poly1d(diameter_fitting)
    diameter_squared = fitting(angles_minima)

    if has_draw:
        plt.figure(figsize=(20, 5))

        plt.plot(angles_minima[0:-1] / degrees, sizes_slit, "kx", label="local size")
        if size_slit is not None:
            plt.plot(
                np.array([angles_minima[0], angles_minima[-1]]) / degrees,
                (size_slit, size_slit),
                "r--",
                label="real size",
            )
        plt.plot(
            np.array([angles_minima[0], angles_minima[-1]]) / degrees,
            (size_slit_measured_center, size_slit_measured_center),
            "g--",
            label="measured size center",
        )
        plt.plot(angles_minima / degrees, diameter_squared, "k", label="fitting")

        plt.legend()

        if size_slit is not None:
            plt.title(
                f" {size_slit / um:.2f}  Measured slit size:  {size_slit_measured_center / um:.2f}, error:  {error_size_slit_center * 1000:.2f} nm = {percent_error_size_slit_center:.2f}%"
            )

        plt.xlim(angles_minima[0] / degrees, angles_minima[-1] / degrees)
        plt.xlabel(r"$\theta$ (degrees)")
        plt.ylabel("Diameter estimation")

    if verbose:
        print("sizes_slit")
        print(sizes_slit)
        print(f"estimated diameter: {estimated_diameter_fitting / um:.2f} um")

    return sizes_slit, size_slit_measured_center, error_size_slit_center

# ---- from utils_tests


def benchmark_num_pixels(function, n_max: int = 10):
    """This function is for benchmarking using an increasing number of pixels 2**n.

    Args:
        function (function): Functions that has as argument the number of pixels 2**n.
    """

    _warn_quarantine("benchmark_num_pixels")
    n = np.array(range(6, n_max + 1))
    NUM_PIXELS = 2**n
    time_array = np.zeros_like(NUM_PIXELS, dtype="double")

    for n_pixels, i in zip(NUM_PIXELS, range(len(NUM_PIXELS))):
        t1 = time.time_ns()()
        function(num_data=n_pixels)
        t2 = time.time_ns()
        time_array[i] = (t2 - t1) * 1000
        print(n[i], n_pixels, t1, t2, time_array[i])

    plt.figure()
    plt.plot(n, time_array, "ko", ms=12)
    plt.figure()
    plt.plot(NUM_PIXELS, time_array / NUM_PIXELS, "ko", ms=12)
