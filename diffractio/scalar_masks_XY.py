# !/usr/bin/env python3


# ----------------------------------------------------------------------
# Name:        scalar_masks_XY.py
# Purpose:     Class for defining and manipulating scalar masks in XY plane
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_mask_XY: masks in a plane XY, with the transmittance in u.

Created with ``Diffractio("scalar", "mask", x=x, y=y, wavelength=wavelength)``. Its parent is Scalar_field_XY:
it has all its methods (propagation, parameters, drawing).

Lengths are in micrometres (um = 1). u has shape (len(y), len(x)): u[j, i] is the transmittance at (x[i],
y[j]).

Main methods:

    * General: ``mask_from_function``, ``image``, ``dxf``, ``gdsii``, ``save_gdsii``, ``set_amplitude``, ``set_phase``,
      ``inverse_amplitude``, ``inverse_phase``, ``area``, ``filter``, ``widen``, ``make_edge``,
      ``extrude_mask_x``, ``one_level``, ``two_levels``, ``gray_scale``, ``insert_array_masks``,
      ``repeat_structure``, ``masks_to_positions``
    * Apertures: ``slit``, ``double_slit``, ``slit_series``, ``square``, ``circle``, ``ring``, ``rings``,
      ``cross``, ``crossed_slits``, ``polygon``, ``regular_polygon``, ``star``, ``triangle``,
      ``super_gauss_circular``, ``super_gauss_square``, ``square_circle``, ``super_ellipse``,
      ``superformula``, ``circular_sector``, ``angular_aperture``, ``arrow``, ``arrow_thin``, ``dots``,
      ``dots_regular``, ``photon_sieve``, ``edge_series``, ``sinusoidal_slit``, ``bullseye``,
      ``radial_skeleton``, ``angular_skeleton``, ``squares_nxm``
    * Prisms and lenses: ``prism``, ``lens``, ``lens_spherical``, ``aspheric``, ``lens_cylindrical``,
      ``fresnel_lens``, ``axicon``, ``axicon_binary``, ``biprism_fresnel``, ``elliptical_phase``
    * Gratings and spirals: ``sine_grating``, ``sine_edge_grating``, ``ronchi_grating``, ``binary_grating``,
      ``blazed_grating``, ``fourier_grating``, ``forked_grating``, ``grating_2D``, ``grating_2D_chess``,
      ``radial_grating``, ``angular_grating``, ``hyperbolic_grating``, ``hammer``, ``archimedes_spiral``,
      ``laguerre_gauss_spiral``, ``hermite_gauss_binary``, ``laguerre_gauss_binary``
    * Rough masks: ``roughness``, ``edge_rough``, ``slit_rough``, ``double_slit_rough``, ``circle_rough``,
      ``ring_rough``, ``fresnel_lens_rough``
"""

import matplotlib.figure as mpfig
import matplotlib.image as mpimg
import matplotlib.path as mpath
from PIL import Image
from scipy.signal import fftconvolve
from scipy.special import eval_hermite

from .__init__ import degrees, mm, np, plt, sp, um
from .config import Options_squares_nxm, bool_raise_exception
from .scalar_fields_XY import Scalar_field_XY
from .scalar_sources_XY import Scalar_source_XY
from .utils_common import check_none, import_optional
from .utils_math import (
    cart2pol,
    exp_i,
    fft_convolution2d,
    get_amplitude,
    gray_levels,
    laguerre_polynomial_nk,
    make_edge,
    nearest,
    nearest2,
    surface_from_function,
)
from .utils_optics import roughness_1D, roughness_2D
from .utils_typing import Any, NDArray, NDArrayComplex, NDArrayFloat, npt


class Scalar_mask_XY(Scalar_field_XY):
    """Class for working with XY scalar masks.

    Args:
        x (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n`
        y (numpy.array): linear array with equidistant positions for y values
        wavelength (float): wavelength of the incident field
        info (str): String with info about the simulation

    Attributes:
        self.x (numpy.array): linear array with equidistant positions. The number of data is preferibly :math:`2^n` .
        self.y (numpy.array): linear array with equidistant positions for y values
        self.wavelength (float): wavelength of the incident field.
        self.u (numpy.array): (x,z) complex field
        self.info (str): String with info about the simulation
    """

    def __init__(
        self,
        x: NDArrayFloat | None = None,
        y: NDArrayFloat | None = None,
        wavelength: float | None = None,
        n_background: float = 1.0,
        info: str = "",
    ):

        super().__init__(x, y, wavelength, n_background, info)
        self.type = "Scalar_mask_XY"

    @check_none("u", raise_exception=bool_raise_exception)
    def set_amplitude(self, q: bool = True, positive: bool = False, amp_min: float = 0.0, amp_max: float = 1.0):
        """Makes that the mask has only amplitude.

        Args:
            q (int): 0 - amplitude as it is and phase is removed. 1 - take phase and convert to amplitude

            positive (int): 0 - value may be positive or negative (sign of the real part of the mask, if q=0).
                1 - value is only positive
        """

        amplitude = np.abs(self.u)
        phase = np.angle(self.u)

        if q == False:
            if positive is False:
                # sign of the real part, as utils_math.get_amplitude. B218
                self.u = amp_min + (amp_max - amp_min) * get_amplitude(self.u, sign=True)
            elif positive is True:
                self.u = amp_min + (amp_max - amp_min) * amplitude
        else:
            if positive is False:
                self.u = amp_min + (amp_max - amp_min) * phase
            elif positive is True:
                self.u = amp_min + (amp_max - amp_min) * np.abs(phase)


    @check_none("u", raise_exception=bool_raise_exception)
    def set_phase(self, q: bool = True, phase_min: float = 0.0, phase_max: float = np.pi):
        """Makes the mask as phase,
        q=0: Pass amplitude to 1.
        q=1: amplitude pass to phase
        """

        amplitude = np.abs(self.u)
        phase = np.angle(self.u)

        if q == 0:
            self.u = exp_i(phase)
        if q == 1:
            self.u = exp_i(phase_min + (phase_max - phase_min) * amplitude)

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def area(self, percentage: float, verbose: bool = False):
        """Computes area where mask is not 0

        Args:
            percentage_maximum (float): percentage from maximum intensity to compute

        Returns:
            float: area (in um**2)

        Example:
            area(percentage=0.001)
        """

        intensity = self.intensity()

        max_intensity = intensity.max()  # Find the maximum intensity

        # Calculate the number of pixels above the threshold
        num_pixels_above_threshold = np.sum(intensity > max_intensity * percentage)

        # Total number of pixels
        total_pixels = intensity.size

        # Calculate the pixel dimensions
        delta_x = self.x[1] - self.x[0]
        delta_y = self.y[1] - self.y[0]

        # Compute the area based on the proportion of pixels above the threshold
        area = (num_pixels_above_threshold) * (delta_x * delta_y)

        # max_intensity = intensity.max()
        # num_pixels_1 = sum(sum(intensity > max_intensity * percentage))
        # num_pixels = len(self.x) * len(self.y)
        # delta_x = self.x[1] - self.x[0]
        # delta_y = self.y[1] - self.y[0]

        # area = (num_pixels_1 / num_pixels) * (delta_x * delta_y)

        if verbose is True:
            if area < 10000:
                print(f"area: {area:2.2f} um^2")
            else:
                print(f"area: {area / mm**2:2.2f} mm^2")

        return area

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def inverse_amplitude(self, new_field: bool = False):
        """Inverts the amplitude of the mask, phase is equal as initial

        Args:
            new_field (bool): If True it returns a Scalar_mask_XY object, else, it modifies the existing object


        Returns:
            Scalar_mask_XY:  If new_field is True, it returns a Scalar_mask_XY object.
        """

        amplitude = np.abs(self.u)
        phase = np.angle(self.u)

        new_amplitude = (1 - amplitude) * exp_i(phase)

        if new_field is False:
            self.u = new_amplitude
        else:
            new = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            new.u = new_amplitude
            return new

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def inverse_phase(self, new_field: bool = False):
        """Inverts the phase of the mask, amplitude is equal as initial

        Args:
            new_field (bool): If True it returns a Scalar_mask_XY object, else, it modifies the existing object


        Returns:
            Scalar_mask_XY:  If new_field is True, it returns a Scalar_mask_XY object.
        """

        amplitude = np.abs(self.u)
        phase = np.angle(self.u)

        new_amplitude = amplitude * exp_i(-phase)

        if new_field is False:
            self.u = new_amplitude
        else:
            new = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            new.u = new_amplitude
            return new

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def filter(self, mask, new_field: bool = True, binarize=False, normalize: bool = False):
        """Widens a field using a mask

        Args:
            mask (diffractio.Scalar_mask_XY): filter
            new_field (bool): If True, develop new Field
            binarize (bool, float): If False nothing, else binarize in level
            normalize (bool): If True divides the mask by sum.
        """

        f1 = np.abs(mask.u)

        if normalize is True:
            f1 = f1 / f1.sum()

        covolved_image = fft_convolution2d(f1, np.abs(self.u))
        if binarize is not False:
            covolved_image[covolved_image > binarize] = 1
            covolved_image[covolved_image <= binarize] = 0

        if new_field is True:
            new = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
            new.u = covolved_image
            return new
        else:
            self.u = covolved_image

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def widen(self, radius: float, new_field: bool = True, binarize=True, mask: str = "square"):
        """Widens a mask using a convolution of a certain radius

        Args:
            radius (float): radius of convolution in micrometers.
            new_field (bool): returns a new XY field
            binarize (bool): binarizes result.
            mask (str or Scalar_mask_XY): mask for the convolution
        """

        filter = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        if mask == "square":
            filter.square(r0=(0 * um, 0 * um), size=2 * radius, angle=0 * degrees)
        elif mask == "circle":
            filter.circle(r0=(0 * um, 0 * um), radius=radius, angle=0 * degrees)
        else:
            filter = mask

        image = np.abs(self.u)
        filter_normalized = np.abs(filter.u) / np.abs(filter.u.sum())

        covolved_image = fft_convolution2d(image, filter_normalized)
        minimum = 0.01 * covolved_image.max()

        if binarize is True:
            covolved_image[covolved_image > minimum] = 1
            covolved_image[covolved_image <= minimum] = 0
        else:
            covolved_image = covolved_image / covolved_image.max()

        if new_field is True:
            filter.u = covolved_image
            return filter
        else:
            self.u = covolved_image

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def make_edge(self, edge_size, filter="square", new_field=False):

        new_mask = make_edge(self, edge_size, filter=filter, new_field=True)

        if new_field is True:
            return new_mask
        else:
            self.u = new_mask.u

    # __MASKS____________________________________________

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def extrude_mask_x(self, mask_X, y0: float = None, y1: float = None, kind: str = "unique", normalize: bool = None):
        """
        Converts a Scalar_mask_X in volumetric between z0 and z1 by growing between these two planes
        Args:
            mask_X (Scalar_mask_X): an amplitude mask of type Scalar_mask_X.
            y0 (float): initial  position of mask
            y1 (float): final position of mask
            kind (str): 'superpose', 'unique'
            normalize (str): if 'cut' (>1 -> 1), 'normalize', None
        """

        if y0 is None:
            y0 = self.y[0]
        if y1 is None:
            y1 = self.y[-1]

        iy0, _, _ = nearest(vector=self.y, number=y0)
        iy1, _, _ = nearest(vector=self.y, number=y1)

        for i, index in enumerate(range(iy0, iy1)):
            if kind == "unique":
                self.u[index, :] = mask_X.u
            elif kind == "superpose":
                self.u[index, :] = self.u[index, :] + mask_X.u

        if normalize == "cut":
            self.u[self.u > 1] = 1
        elif normalize == "normalize":
            maximum = np.abs(self.u.max())
            self.u = self.u / maximum

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def mask_from_function(
        self, r0: float | list, index: float, f1, f2, radius: float = 0, v_globals: dict | None = None
    ):
        """phase mask defined between 2 surfaces $f_1$ and $f_2$:  $h(x,y)=f_2(x,y)-f_1(x,y)$

        Args:
            r0 (float, float): center of cross
            index (float): refractive index
            f1 (str, float or array): first surface: expression with self, np, sp and degrees, number or array
            f2 (str, float or array): second surface
            radius (float, float) or (float): size of mask
            v_globals (dict): dictionary with globals
            mask (bool): If True applies mask
        """
        v_globals = {} if v_globals is None else dict(v_globals)

        if isinstance(radius, (float, int, complex)):
            radius = (radius, radius)

        k = 2 * np.pi / self.wavelength

        if radius[0] > 0:
            amplitude = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            amplitude.circle(r0, radius, 0 * degrees)
            t = amplitude.u
        else:
            t = 1

        v_locals = {"self": self, "np": np, "sp": sp, "degrees": degrees}

        # surfaces as expressions, numbers or arrays, with the shape of X (B161)
        F2 = surface_from_function(f2, v_locals, v_globals, self.X.shape)
        F1 = surface_from_function(f1, v_locals, v_globals, self.X.shape)
        self.u = t * exp_i(k * (index - self.n_background) * (F2 - F1))
        self.u[t == 0] = 0

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def image(
        self,
        filename: str = "",
        channel: int = 0,
        normalize: bool = True,
        lengthImage: bool = False,
        invert: bool = False,
        angle: float = 0,
    ):
        """Converts an image file XY mask. If the image is color, we get the first Red frame

        Args:
            filename (str): filename of the image
            channel (int): number of channel RGB to get the image
            normalize (bool): if True normalizes the image
            lengthImage (bool, int): If False does nothing, if number resize image
            invert (bool): if True the image is inverted
            angle (float): rotates image a certain angle

        Returns
            str: filename
        """

        im = Image.open(filename)
        im = im.transpose(1)
        colores = im.split()
        image = colores[channel]

        if lengthImage is False:
            length = self.u.shape
            image = image.resize(length)

        if lengthImage is True:
            length = im.size
            self.x = np.linspace(self.x[0], self.x[-1], length[0])
            self.y = np.linspace(self.y[0], self.y[-1], length[1])
            self.X, self.Y = np.meshgrid(self.x, self.y)

        if angle != 0:
            image = image.rotate(angle)

        data = np.array(image)

        if invert is True:
            data = data.max() - data

        if normalize is True:
            data = (data - data.min()) / (data.max() - data.min())

        self.u = data
        return filename

    def dxf(
        self,
        filename_dxf: str,
        num_pixels: tuple[int, int] | None = None,
        extent: tuple[float] | None = None,
        units: str = "um",
        invert: bool = False,
        verbose: bool = False,
    ):
        """Loads a DXF file. The drawing is converted to an image of 0 and 1, with the pixels of the mask.

        - If the mask has positions x and y, the drawing is at its own coordinates (see units), and it does not
          depend on the number of pixels. num_pixels and extent are not used.
        - If it does not, the positions are those of the drawing or, with extent, the drawing is scaled to fill it.

        Args:
            filename_dxf (str): name of the file .dxf
            num_pixels (tuple[int, int] | None): pixels (x, y), only for a mask without positions.
            extent (tuple[float] | None): (x_min, x_max, y_min, y_max), in um, only for a mask without positions.
            units (str): units of the coordinates of the file: 'um', 'mm' or 'inches'. Files are usually in mm.
            invert (bool): if True, the drawing is 0 and the background 1.
            verbose (bool): if True, prints the size of the drawing.
        """
        import_optional("ezdxf", "dxf")
        from .utils_dxf import load_dxf, units_to_um

        factor = units_to_um(units)
        axes = None
        if self.x is not None:
            num_pixels = len(self.x), len(self.y)
            axes = self.x / factor, self.y / factor

        image_new, p_min, p_max, msp = load_dxf(filename_dxf, num_pixels, verbose, axes)
        image_new = np.flipud(image_new)

        p_min, p_max = p_min * factor, p_max * factor

        if self.x is None:
            if extent is None:
                self.x = np.linspace(p_min[0], p_max[0], num_pixels[0])
                self.y = np.linspace(p_min[1], p_max[1], num_pixels[1])
                self.X, self.Y = np.meshgrid(self.x, self.y)
                self.u = np.zeros_like(self.X, dtype=complex)
            else:
                self.x = np.linspace(extent[0], extent[1], num_pixels[0])
                self.y = np.linspace(extent[2], extent[3], num_pixels[1])
                self.X, self.Y = np.meshgrid(self.x, self.y)
                self.u = np.zeros_like(self.X, dtype=complex)
        if invert is True:
            image_new = 1 - image_new

        self.u = image_new

    def gdsii(
        self,
        filename: str,
        layers: int | list | dict | None = None,
        cell: str | None = None,
        num_pixels: tuple[int, int] | None = None,
        invert: bool = False,
    ):
        """Loads a GDSII file, the format of the masks for lithography. The polygons are at their own coordinates.

        - Without phases, the mask is 1 inside the polygons and 0 outside.
        - With layers={number: phase}, each layer adds its phase inside its polygons. This dictionary is returned by
          save_gdsii.

        Args:
            filename (str): name of the file .gds
            layers (int | list | dict | None): layers to load, or the phase (radians) of each one. If the phase of a
                layer is None, the mask is 0 outside its polygons. None: all the layers, without phases.
            cell (str | None): name of the cell. None: the main one.
            num_pixels (tuple[int, int] | None): pixels (x, y), only for a mask without positions. The drawing fills it.
            invert (bool): if True, the polygons are 0 and the background 1. Only for a mask without phases.
        """
        import_optional("gdstk", "gdsii")
        from .utils_gdsii import polygons_to_pixels, read_gdsii

        polygons = read_gdsii(filename, cell)
        if layers is None:
            layers = list(polygons)
        elif np.ndim(layers) == 0 and not isinstance(layers, dict):
            layers = [layers]
        missing = [layer for layer in layers if layer not in polygons]
        if missing:
            raise ValueError(f"gdsii: {filename} has not the layers {missing}, only {list(polygons)}")
        if not layers:
            raise ValueError(f"gdsii: {filename} has no polygons")
        if invert and isinstance(layers, dict):
            raise ValueError("gdsii: invert is only for masks without phases")

        if self.x is None:
            if num_pixels is None:
                raise ValueError("gdsii: a mask without positions needs num_pixels")
            points = np.concatenate([p for layer in layers for p in polygons[layer]])
            positions = []
            for low, high, number in zip(points.min(axis=0), points.max(axis=0), num_pixels):
                positions.append(low + (np.arange(number) + 0.5) * (high - low) / number)
            self.x, self.y = positions
            self.X, self.Y = np.meshgrid(self.x, self.y)

        if isinstance(layers, dict):
            self.u = np.ones((len(self.y), len(self.x)), dtype=complex)
            for layer, phase in layers.items():
                inside = polygons_to_pixels(polygons[layer], self.x, self.y)
                self.u = self.u * (inside if phase is None else np.where(inside, np.exp(1j * phase), 1))
        else:
            inside = polygons_to_pixels([p for layer in layers for p in polygons[layer]], self.x, self.y)
            self.u = (inside != invert).astype(complex)

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def save_gdsii(
        self,
        filename: str,
        kind: str = "amplitude",
        levels: int = 2,
        process: str = "etchings",
        edges: str = "pixels",
        invert: bool = False,
        first_layer: int = 1,
    ) -> dict:
        """Saves the mask in a GDSII file, the format used to fabricate it by lithography. Lengths in um.

        - kind='amplitude': one layer. The polygons are the open zones, those with more than half of the maximum
          amplitude.
        - kind='phase': the phase is rounded to a number of levels: 0, 2 pi / levels... The amplitude is not saved.
          With process='etchings', levels is 2, 4, 8..., and each layer is a step of the fabrication: the first layer
          has a phase pi, the second one pi/2, and their phases are summed. With process='levels' each layer is one
          level, without overlaps, as in grayscale lithography.

        The phase inside the polygons is higher than outside. To etch a material, the polygons must be the opposite
        zones, since the etched zones are thinner: invert=True. The depth of each layer is
        abs(phase) * wavelength / (2 pi (n - n_background)), where n is the refractive index of the material.

        Args:
            filename (str): name of the file .gds
            kind (str): 'amplitude' or 'phase'.
            levels (int): number of levels of the phase.
            process (str): 'etchings' or 'levels'.
            edges (str): 'pixels': the exact shape of the pixels, with steps. 'smooth': contours that cross the
                pixels, for curved shapes. The file is smaller, but the mask must have several pixels in each zone.
            invert (bool): if True, the polygons are the opposite zones: the opaque ones, or those with less phase.
            first_layer (int): number of the first layer.

        Returns:
            dict: phase (radians) inside the polygons of each layer. None: transparent. It is negative with invert.
            It is the argument layers of gdsii, to load the mask (with invert, there is a constant phase more).
        """
        import_optional("gdstk", "gdsii")
        from . import utils_gdsii as gds

        if kind not in ("amplitude", "phase"):
            raise ValueError(f"save_gdsii: kind must be 'amplitude' or 'phase', not {kind!r}")
        if edges not in ("pixels", "smooth"):
            raise ValueError(f"save_gdsii: edges must be 'pixels' or 'smooth', not {edges!r}")

        if kind == "amplitude":
            amplitude = np.abs(self.u)
            layers, functions = [None], [[amplitude - amplitude.max() / 2]]
            images = [functions[0][0] > 0]
        else:
            phase = np.angle(self.u)
            level = np.round(phase * levels / (2 * np.pi)).astype(int) % levels
            chosen = gds.phase_layers(levels, process)
            if invert:  # the same phases, but from the highest level down
                level, phase = levels - 1 - level, 2 * np.pi * (levels - 1) / levels - phase
            layers = [-value if invert else value for value in chosen]
            images = [np.isin(level, group) for group in chosen.values()]
            functions = [gds.phase_function(phase, group, levels) for group in chosen.values()]

        polygons, table = [], {}
        for i, (value, image, group) in enumerate(zip(layers, images, functions)):
            layer = first_layer + i
            if kind == "amplitude" and invert:
                image, group = ~image, [-group[0]]
            if edges == "pixels":
                polygons += gds.pixels_to_polygons(image, self.x, self.y, layer)
            else:
                for function in group:
                    polygons += gds.contour_to_polygons(function, self.x, self.y, layer)
            if image.any():  # an empty layer is not in the file
                table[layer] = value
        if not polygons:
            raise ValueError("save_gdsii: the mask has nothing to draw")
        gds.write_gdsii(filename, polygons)
        return table

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def repeat_structure(self, num_repetitions: tuple[int, int], position: str = "center", new_field: bool = True):
        """Repeat the structure (n x m) times.

        Args:
            num_repetitions (int, int): Number of repetitions of the mask
            position (string or number,number): 'center', 'previous' or initial position. Initial x
            new_field (bool): If True, a new mask is produced, else, the mask is modified.

        """

        u0 = self.u
        x0 = self.x
        y0 = self.y
        wavelength = self.wavelength

        u_new = np.tile(u0, (num_repetitions[1], num_repetitions[0]))

        x_min = x0[0]
        x_max = x0[-1]

        y_min = y0[0]
        y_max = y0[-1]

        x_new = np.linspace(num_repetitions[0] * x_min, num_repetitions[0] * x_max, num_repetitions[0] * len(x0))
        y_new = np.linspace(num_repetitions[1] * y_min, num_repetitions[1] * y_max, num_repetitions[1] * len(y0))

        center_x = (x_new[-1] + x_new[0]) / 2
        center_y = (y_new[-1] + y_new[0]) / 2

        if position == "center":
            x_new = x_new - center_x
            y_new = y_new - center_y

        elif position == "previous":
            x_new = x_new - x_new[0] + x0[0]
            y_new = y_new - y_new[0] + y0[0]

        elif isinstance(position, np.array):
            x_new = x_new - x_new[0] + position[0]
            y_new = y_new - y_new[0] + position[1]

        if new_field is True:
            t_new = Scalar_mask_XY(x=x_new, y=y_new, wavelength=wavelength, n_background=self.n_background)
            t_new.u = u_new
            return t_new
        else:
            self.u = u_new
            self.x = x_new
            self.y = y_new

    @check_none("x", "y", "u", raise_exception=bool_raise_exception)
    def masks_to_positions(
        self, pos: tuple[float] | NDArrayFloat, new_field: bool = True, binarize: bool = False, normalize: bool = False
    ):
        """
        Place a certain mask on several positions.

        Args:
        pos (float, float) or (np.array, np.array): (x,y) point or points where mask is placed.
        new_field (bool): If True, a new mask is produced, else, the mask is modified. Default: True.
        binarize (bool, float): If False nothing, else binarize in level. Default: False.
        normalize (bool): If True divides the mask by sum. Default: False.

        Example:
            masks_to_positions(np.array([[0,100,100],[0,-100,100]]),new_field=True)
        """

        lens_array = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        lens_array.dots(r0=pos)

        f1 = self.u

        if normalize is True:
            f1 = f1 / f1.sum()

        covolved_image = fft_convolution2d(f1, lens_array.u)

        if binarize is not False:
            covolved_image[covolved_image > binarize] = 1
            covolved_image[covolved_image <= binarize] = 0

        if new_field is True:
            new = Scalar_field_XY(self.x, self.y, self.wavelength, self.n_background)
            new.u = covolved_image
            return new
        else:
            self.u = covolved_image

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def polygon(self, vertices: NDArrayFloat):
        """Draws a polygon with the vertices given in a Nx2 numpy array.

        Args:
            vertices (np.array): Nx2 array with the x,y positions of the vertices.

        Example:
            >>> x0 = np.linspace(-3*mm, 3*mm, 512)
            >>> y0 = np.linspace(-3*mm, 3*mm, 512)
            >>> wavelength = 0.6328 *um
            >>> vertices = np.array([(0*mm, 0*mm), (2*mm, 0*mm), (2*mm, 1*mm),(0*mm, 1*mm)])
            >>> t = Scalar_mask_XY(x0, y0, wavelength)
            >>> t.polygon(vertices)
            >>> t.draw()
        """

        # points of the grid inside the polygon, with their positions and the exact vertices
        path = mpath.Path(np.asarray(vertices, dtype=float))
        points = np.column_stack((self.X.ravel(), self.Y.ravel()))
        in_polygon = path.contains_points(points).reshape(self.X.shape)

        self.u[in_polygon] = 1

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def regular_polygon(self, num_vertices: int, radius: float, angle: float = 0 * degrees):
        """Generates a regular polygon.

        Args:
            num_vertices (int): num_vertices
            radius (float): external radius
            angle (float): angle of rotation

        Returns:
            vertices (np.array): position of vertices

        """

        i_vertices = np.array(range(num_vertices + 1))
        angles = 2 * np.pi * i_vertices / num_vertices

        x_vertices = radius * np.cos(angles + angle + 90 * degrees)
        y_vertices = radius * np.sin(angles + angle + 90 * degrees)

        vertices = np.column_stack((x_vertices, y_vertices))

        self.polygon(vertices)

        return vertices

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def star(self, num_peaks: int, radii: tuple[float, float], angle: float = 0 * degrees):
        """Generates a regular polygon

        Args:
            num_peaks (int): number of peaks.
            radii (float, float): external radius
            angle (float): angle of rotation

        Returns:
            vertices (np.array): position of vertices
        """
        radii = np.array(radii)

        i_vertices = np.array(range(num_peaks))
        angles = 2 * np.pi * i_vertices / num_peaks

        phase_shift = 2 * np.pi / (2 * num_peaks)

        x_vertices_max = radii[0] * np.cos(angles + angle + 90 * degrees)
        y_vertices_max = radii[0] * np.sin(angles + angle + 90 * degrees)
        vertices_max = np.column_stack((x_vertices_max, y_vertices_max))

        x_vertices_min = radii[1] * np.cos(angles + angle + phase_shift + 90 * degrees)
        y_vertices_min = radii[1] * np.sin(angles + angle + phase_shift + 90 * degrees)
        vertices_min = np.column_stack((x_vertices_min, y_vertices_min))

        # Find the maximum number of rows between both matrices
        max_num_rows = 2 * num_peaks

        # Create an empty interleaved matrix with twice the number of rows
        interleaved_matrix = np.empty((max_num_rows, 2))

        # Interleave the rows from both matrices
        interleaved_matrix[:max_num_rows:2] = vertices_max
        interleaved_matrix[1:max_num_rows:2] = vertices_min

        self.polygon(interleaved_matrix)

        return interleaved_matrix

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def triangle(self, r0: tuple[float], slope: float, height: float, angle: float):
        """Create a triangle mask. It uses the equation of a straight line: y = -slope * (x - x0) + y0

        Args:
            r0 (float, float): Coordinates of the top corner of the triangle
            slope (float): Slope if the equation above
            height (float): Distance between the top corner of the triangle and the basis of the triangle
            angle (float): Angle of rotation of the triangle
        """
        if isinstance(r0, (float, int)):
            x0, y0 = (r0, r0)
        elif r0 is None:
            x0 = 0 * um
            y0 = height / 2
        else:
            x0, y0 = r0

        # rotation around the vertex r0, not around the centre of the window
        Xrot, Yrot = self.__rotate__(angle, (x0, y0))
        u = np.zeros_like(self.X)

        inside = (Yrot < -slope * np.abs(Xrot)) & (Yrot > -height)
        u[inside] = 1
        u[u > 1] = 1
        self.u = u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def photon_sieve(self, t1, r0: tuple[float, float], top_one: bool = True):
        """Copies of the mask t1 (a hole centred at (0, 0)) centred at the points r0: a photon sieve.

        Args:
            t1 (Scalar_mask_XY): mask of one hole, centred at (0, 0), with the same x and y as self.
            r0 (float, float) or array (N, 2): (x, y) point or points where the holes are centred. The points
                outside the window are not used.
            top_one (bool): If True, max(abs(mask)) = 1 where the holes overlap.

        Returns:
            (int): number of holes in the mask
        """
        r0 = np.atleast_2d(np.asarray(r0, dtype=float))
        x0, y0 = r0[:, 0], r0[:, 1]
        inside = (x0 > self.x.min()) & (x0 < self.x.max()) & (y0 > self.y.min()) & (y0 < self.y.max())
        centres = np.zeros_like(self.X)
        for x_i, y_i in zip(x0[inside], y0[inside]):
            i_x, _, _ = nearest(self.x, x_i)
            i_y, _, _ = nearest(self.y, y_i)
            centres[i_y, i_x] = 1
        num_points = int(centres.sum())
        u = fftconvolve(centres, t1.u, mode="same")
        if top_one:
            A = np.abs(u)
            A[A > 1] = 1
            u = A * exp_i(np.angle(u))
        # the mask has the axes (y, x) of the field: before it was transposed, with x and y swapped (B186)
        self.u = u
        return num_points

    @check_none("x", "y", "X", "Y", raise_exception=bool_raise_exception)
    def insert_array_masks(self, t1, space: tuple[float], margin: tuple[float] | float = 0, angle: float = 0 * degrees):
        """Generates a matrix of shapes given in t1.

        Args:
            t1 (Scalar_mask_XY): Mask of the desired figure to be drawn
            space (float, float) or (float): spaces between figures.
            margin (float, float) or (float): extra space outside the mask
            angle (float): Angle to rotate the matrix of circles

        Returns:
            (int): number of points in the mask

        Example:

            A = Scalar_mask_XY(x, y, wavelength)

            A.ring(r0, radius1, radius2, angle)

            insert_array_masks(t1 = A, space = 50*um, angle = 0*degrees)
        """

        if isinstance(space, (int, float)):
            delta_x, delta_y = (space, space)
        else:
            delta_x, delta_y = space

        if isinstance(margin, (float, int)):
            margin_x, margin_y = (margin, margin)
        else:
            margin_x, margin_y = margin

        assert delta_x > 0 and delta_y > 0

        uj = np.zeros_like(self.X)

        X = margin_x + np.arange(self.x.min(), self.x.max() + delta_x, delta_x)
        Y = margin_y + np.arange(self.y.min(), self.y.max() + delta_y, delta_y)
        for i, x_i in enumerate(X):
            i_xcercano, _, _ = nearest(self.x, x_i)
            for j, y_j in enumerate(Y):
                j_ycercano, _, _ = nearest(self.y, y_j)
                if x_i < self.x.max() and x_i > self.x.min() and y_j < self.y.max() and y_j > self.y.min():
                    uj[i_xcercano, j_ycercano] = 1
        num_points = int(uj.sum())
        u = fftconvolve(uj, t1.u, mode="same")
        u[u > 1] = 1
        self.u = u
        return num_points

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def dots(self, r0: tuple[float, float]):
        """Generates 1 or several point masks at positions r0

        Args:
            r0 (float, float) or (np.array, np.array): (x,y) point or points where mask is 1

        """
        x0, y0 = r0
        u = np.zeros_like(self.X)

        if type(r0[0]) in (int, float):
            i_x0, _, _ = nearest(self.x, x0)
            i_y0, _, _ = nearest(self.y, y0)
            u[i_y0, i_x0] = 1
        else:
            i_x0s, _, _ = nearest2(self.x, x0)
            i_y0s, _, _ = nearest2(self.y, y0)
            for i_x0, i_y0 in zip(i_x0s, i_y0s):
                u[i_y0, i_x0] = 1

        self.u = u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def dots_regular(
        self, xlim: tuple[float, float], ylim: tuple[float, float], num_data: tuple[int, int], verbose: bool = False
    ):
        """Generates n x m or several point masks.

        Args:
            xlim (float, float): (xmin, xmax) positions
            ylim (float, float): (ymin, ymax) positions
            num_data (int, int): (x, y) number of points
        """
        x0, x1 = xlim
        y0, y1 = ylim
        nx, ny = num_data
        x_points = np.linspace(x0, x1, nx)
        y_points = np.linspace(y0, y1, ny)

        u = np.zeros_like(self.X)
        i_x0, _, _ = nearest2(self.x, x_points)
        i_y0, _, _ = nearest2(self.y, y_points)
        if verbose is True:
            print(i_x0)
            print(i_y0)

        iX, iY = np.meshgrid(i_x0, i_y0)
        u[iY, iX] = 1  # (y, x). B222

        self.u = u

    @check_none("X", raise_exception=bool_raise_exception)
    def one_level(self, level: float = 0):
        """Sets one level for all the image.

        Args:
            level (float): value
        """
        self.u = level * np.ones(self.X.shape)

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def two_levels(self, level1: float = 0, level2: float = 1, x_edge: float = 0.0, angle: float = 0 * degrees):
        """Divides the field in two levels

        Args:
            level1 (float): value of first level
            level2 (float): value of second level
            x_edge (float): position of division
            angle (float): angle of rotation in radians
        """
        Xrot, Yrot = self.__rotate__(angle, (x_edge, 0))
        self.u = level1 * np.ones(self.X.shape)
        self.u[Xrot > 0] = level2

    @check_none("X", raise_exception=bool_raise_exception)
    def edge_series(
        self,
        r0: tuple[float, float],
        period: float,
        a_coef: NDArrayFloat,
        b_coef: NDArrayFloat | None = None,
        angle: float = 0 * degrees,
        invert: bool = True,
    ):
        """Creates a linear aperture using the Fourier coefficients.

        Args:
            x0 (float): x-axis displacement (for 'fslit' function)
            period (float): Function period

            a_coef (np.array, 2 rows and x columns): coefficients that multiply the cosine function.
            b_coef (np.array, 2 rows and x columns): coefficients that multiply the sine function.
            angle (float): angle of rotation in radians
            invert (bool): inverts transmittance values (for 'fslit' function)

            For both arrays:
            First row: coefficient orders
            Second row: coefficient values

        Example:
            t1.edge_series(x0=0, period=50, a_coef=np.array(
                [[0,1],[100,50]]), angle = 0*degrees, invert=False)
        """

        x0, y0 = r0
        Xrot, Yrot = self.__rotate__(angle, (x0, y0))  # around r0, not around the centre of the window

        u = np.zeros_like(self.X)

        asol = a_coef[1][0] / 2
        bsol = 0

        _, num_coefs_a = a_coef.shape
        for i in range(num_coefs_a):
            asol = asol + a_coef[1][i] * np.cos(2 * np.pi * a_coef[0][i] * Yrot / period)

        if b_coef is not None:
            _, num_coefs_b = b_coef.shape
            for i in range(num_coefs_b):
                bsol = bsol + b_coef[1][i] * np.sin(2 * np.pi * b_coef[0][i] * Yrot / period)

        sol = asol + bsol

        if invert is True:
            u[(Xrot > sol)] = 1
            u[(Xrot < sol)] = 0
        else:
            u[(Xrot < sol)] = 1
            u[(Xrot > sol)] = 0

        self.u = u

    @check_none("X", "x", "y", "u", raise_exception=bool_raise_exception)
    def edge_rough(
        self,
        s: float,
        t: float,
        level1: float = 0,
        level2: float = 1,
        x_edge: float = 0.0,
        angle: float = 0 * degrees,
        invert: bool = True,
    ):
        """
        edge_rough: rough edge

        Divides the field in two levels, with a rough edge.

        Args:
            s (float): std of rough edge
            t (float): correlation length of rough edge
            level1 (float, optional): value of the first level. Defaults to 0.
            level2 (float, optional): value of the second level. Defaults to 1.
            x_edge (_type_, optional): position of division. Defaults to 0.
            angle (float, optional): angle of rotation in radians. Defaults to 0*degrees.

        Returns:
            NDArray: edge
        """

        Xrot, Yrot = self.__rotate__(angle, (x_edge, 0))  # around the edge, as two_levels

        self.u = level1 * np.ones(self.X.shape)

        edge = roughness_1D(self.y, s=s, t=t)

        _, Edge = np.meshgrid(self.x, edge)

        inside = Edge < Xrot

        self.u[inside] = level2
        return edge

    @check_none("u", raise_exception=bool_raise_exception)
    def slit(self, x0: float, size: float, angle: float = 0 * degrees):
        """Slit: 1 inside, 0 outside

        Args:
            x0 (float): center of slit
            size (float): size of slit
            angle (float): angle of rotation in radians
        """
        # slit
        xmin = -size / 2
        xmax = +size / 2

        # rotation of the slit
        Xrot, Yrot = self.__rotate__(angle, (x0, 0))

        u = np.zeros(np.shape(self.X))
        ix = (Xrot < xmax) & (Xrot > xmin)
        u[ix] = 1
        self.u = u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def slit_rough(self, x0: float, width: float, s: float, t: float, angle: float = 0 * degrees):
        """Creates a lineal function using the Fourier coefficients.

        Args:
            x0 (float): position of the center of the slit
            width (float): slit width
            s (float): std of rough edge
            t (float): correlation length of rough edge
            angle (float): angle of rotation in radians

        Example:
            t1.slit_series(x0=0, width=10, period1=50,
                        period2=20, a_coef1=np.array([[0,1],[100,50]]) )
        """

        t1 = Scalar_mask_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=self.n_background)
        edge1 = t1.edge_rough(x_edge=x0 - width / 2, s=s, t=t, angle=angle, invert=True)
        t2 = Scalar_mask_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=self.n_background)
        edge2 = t2.edge_rough(x_edge=x0 + width / 2, s=s, t=t, angle=angle, invert=False)

        self.u = t1.u - t2.u
        return edge1, edge2

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def slit_series(
        self,
        x0: float,
        width: float,
        period1: float,
        period2: float,
        Dy: float,
        a_coef1: NDArrayFloat,
        a_coef2: NDArrayFloat,
        b_coef1: NDArrayFloat | None = None,
        b_coef2: NDArrayFloat | None = None,
        angle: float = 0 * degrees,
    ):
        """Creates a lineal function using the Fourier coefficients.

        Args:
            x0 (float): position of the center of the slit
            width (float): slit width
            period1 (float): Period of the first function
            period2 (float): Period of the second function
            Dy (float, float): Shifts of the edges
            a_coef1 (np.array, 2 rows and x columns): coefficients that multiply the cosine in the first function.
            a_coef2 (np.array, 2 rows and x columns): coefficients that multiply the cosine in the second function.
            b_coef1 (np.array, 2 rows and x columns): coefficients that multiply the sine in the first function.
            b_coef2 (np.array, 2 rows and x columns): coefficients that multiply the sine in the second function.
            For the arrays: First row - coefficient orders, Second row - coefficient values
            angle (float): angle of rotation in radians

        Example:
            t1.slit_series(x0=0, width=10, period1=50,
                           period2=20, a_coef1=np.array([[0,1],[100,50]]) )
        """
        dy1, dy2 = Dy

        t1 = Scalar_mask_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=self.n_background)
        t1.edge_series(
            r0=(x0 - width / 2, dy1), period=period1, a_coef=a_coef1, b_coef=b_coef1, angle=angle, invert=True
        )
        t2 = Scalar_mask_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=self.n_background)
        t2.edge_series(
            r0=(x0 + width / 2, dy2), period=period2, a_coef=a_coef2, b_coef=b_coef2, angle=angle, invert=False
        )

        self.u = t1.u * t2.u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def double_slit(self, x0: float, size: float, separation: float, angle: float = 0 * degrees):
        """double slit: 1 inside, 0 outside

        Args:
            x0 (float): center of double slit
            size (float): size of slit
            separation (float): separation between slit centers
            angle (float): angle of rotation in radians
        """

        slit1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        slit2 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        # the two slits
        slit1.slit(x0=x0 - separation / 2, size=size, angle=angle)
        slit2.slit(x0=x0 + separation / 2, size=size, angle=angle)

        self.u = slit1.u + slit2.u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def double_slit_rough(
        self, x0: float, width: float, separation: float, s: float, t: float, angle: float = 0 * degrees
    ):
        """Creates a double slit with rough edges.

        Args:
            x0 (float): position of the center of the slit
            width (float): slit width
            s (float): std of rough edge
            t (float): correlation length of rough edge
            angle (float): angle of rotation in radians
        Returns:
            edge1, edge2, edge3, edge4
        """

        t1 = Scalar_mask_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=self.n_background)
        edge1, edge2 = t1.slit_rough(x0=x0 - separation / 2, width=width, s=s, t=t, angle=angle)

        t2 = Scalar_mask_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=self.n_background)
        edge3, edge4 = t2.slit_rough(x0=x0 + separation / 2, width=width, s=s, t=t, angle=angle)

        self.u = t1.u + t2.u
        return edge1, edge2, edge3, edge4

    @check_none("X", raise_exception=bool_raise_exception)
    def square(self, r0: tuple[float, float], size: tuple[float, float] | float, angle: float = 0 * degrees):
        """Square: 1 inside, 0 outside

        Args:
            r0 (float, float): center of square
            size (float, float) or (float): size of slit
            angle (float): angle of rotation in radians

        """

        if isinstance(size, (float, int)):
            sizex, sizey = size, size
        else:
            sizex, sizey = size

        x0, y0 = r0

        xmin = -sizex / 2
        xmax = +sizex / 2
        ymin = -sizey / 2
        ymax = +sizey / 2

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        u = np.zeros(np.shape(self.X))
        inside = (Xrot < xmax) & (Xrot > xmin) & (Yrot < ymax) & (Yrot > ymin)
        u[inside] = 1
        self.u = u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def gray_scale(self, num_levels: int, level_min: float = 0.0, level_max: float = 1.0, kind: str = "amplitude"):
        """Vertical strips of the same width with equispaced levels of transmittance.

        Args:
            num_levels (int): number of levels (strips), at most the number of points in x.
            level_min (float): first level.
            level_max (float): last level.
            kind (str): 'amplitude': the levels are ``|t|``; 'intensity': the levels are ``|t|^2``.
        """
        profile = gray_levels(len(self.x), num_levels, level_min, level_max, kind)
        self.u = np.tile(profile, (len(self.y), 1))

    def circle(self, r0: tuple[float, float], radius: float, angle: float = 0 * degrees):
        """Creates a circle or an ellipse.

        Args:
            r0 (float, float): center of circle/ellipse
            radius (float, float) or (float): radius of circle/ellipse
            angle (float): angle of rotation in radians

        Example:

            circle(r0=(0*um, 0*um), radius=(250*um, 125*um), angle=0*degrees)
        """
        x0, y0 = r0

        if isinstance(radius, (float, int, complex)):
            radiusx, radiusy = (radius, radius)
        else:
            radiusx, radiusy = radius

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        u = np.zeros(np.shape(self.X))
        inside = Xrot**2 / radiusx**2 + Yrot**2 / radiusy**2 < 1
        u[inside] = 1
        self.u = u

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def circular_sector(self, r0: tuple[float, float], radii: float | tuple[float], angles: tuple[float, float]):
        """Generates a circular sector.

        Args:
            r0 (float, float): position of center
            radii (float) or (float, float): radius
            angles (float, float): initial and final angle in radians.
        """

        if np.ndim(radii) == 0:
            radii = (0, radii)

        # Shift the grid to the center
        X_shifted = self.X - r0[0]
        Y_shifted = self.Y - r0[1]

        # Convert to polar coordinates
        rho = np.sqrt(X_shifted**2 + Y_shifted**2)
        theta = np.arctan2(Y_shifted, X_shifted)

        # Normalize angles to [0, 2π]
        theta = np.mod(theta, 2 * np.pi)
        angle_start, angle_end = np.mod(angles[0], 2 * np.pi), np.mod(angles[1], 2 * np.pi)

        # Handle angle wrapping
        if angle_start > angle_end:
            angle_mask = (theta >= angle_start) | (theta <= angle_end)
        else:
            angle_mask = (theta >= angle_start) & (theta <= angle_end)

        # Create the mask
        radius_mask = (rho >= radii[0]) & (rho <= radii[1])
        sector_mask = angle_mask & radius_mask

        self.u[sector_mask] = 1

    def radial_skeleton(
        self, r0: tuple[float, float], num_arms: int, width: float, length: float = 0, radius: float = 0
    ):
        """Radial Skeletonn: central circle or not with n numbers of arms.

        Args:
            r0 (tuple[float, float]): central circle center.
            num_arms (int): number of arms.
            width (float): width of arms.
            length (float, optional): length of arms. Defaults to 0.
            radius (float, optional): radius of the central circle. Defaults to 0.

        """

        self.type = "Scalar_mask_XY"
        angles = np.linspace(0, 180 * degrees, num_arms + 1)
        rectangle = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        mask = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        if length == 0:
            length = np.sqrt((self.x[-1] - self.x[0]) ** 2 + (self.y[-1] - self.y[0]) ** 2)

        for angle in angles[0:-1]:
            rectangle.square(r0=r0, size=(length, width), angle=angle)
            mask = mask + rectangle

        # Add the central circle if radius is greater than 0
        if radius > 0:
            circle = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            circle.circle(r0=r0, radius=radius)
            mask = mask + circle

        self.u = mask.u
        self.inverse_amplitude()

    def angular_skeleton(
        self,
        r0: tuple[float, float],
        period: float,
        fill_factor: float,
        first_radius=0,
        num_rings: int = 0,
        verbose: bool = False,
    ):
        """Structure based on several rings, with the same thickness.

        Args:
            r0 (float, float): (x0,y0) center.
            period: thickness of the rings.
            fill_factor: Ratio between the ring thickness and the period (thickness/period).
                It defines the proportion of each period that is filled with material.
            first radius: radius of the central circle.
            num_rings: number of rings. If num_rings=0, the number of rings is infinity
            verbose: If True, prints additional information about the structure.
        """

        if num_rings == 0:
            num_rings = np.sqrt((self.x[-1] - self.x[0]) ** 2 + (self.y[-1] - self.y[0]) ** 2) / (2 * period)
            num_rings = int(num_rings)

        thickness = fill_factor * period

        centers = np.array(range(1, num_rings + 1)) * period

        if first_radius > period:
            first_radius = first_radius % period

        centers = centers + first_radius

        inner_radius = centers - thickness / 2
        outer_radius = centers + thickness / 2

        if verbose:
            print("Inner radii:", inner_radius)
            print("Outer radii:", outer_radius)
            print("Number of rings:", num_rings)
            print("Thickness:", thickness)
            print("Period:", period)

        self.rings(r0=r0, inner_radius=inner_radius, outer_radius=outer_radius)
        self.inverse_amplitude()

    def bullseye(
        self,
        r0: tuple[float, float],
        num_arms: int,
        period: float,
        fill_factor: float,
        first_radius=0,
        radius: float = 0,
        num_rings: int = 0,
    ):
        """Bullseye: A structure based on multiple concentric rings of equal thickness (angular skeleton).
                    It may include a central circle and a set of radial arms (radial skeleton).

        Args:
            r0 (tuple[float, float]): center of the angular and radial skeleton.
            num_arms (int): number of arms.
            width (float): width of the arm.
            period (float): thickness of the rings.
            fill_factor (float): Ratio between the ring thickness and the period (thickness/period).
                                It defines the proportion of each period that is filled with material.
            first_radius (int, optional): radius of the first radius of th agular skeleton. Defaults to 0.
            radius (float, optional): radius of the central circle of the radial skeleton. Defaults to 0.
            num_rings (int, optional): number of rings of the angular skeleton. If 0, they fill the window. Defaults to 0.

        Returns:
            angular skeleton mask + radial skeleton mask.
        """

        thickness = period * fill_factor

        length = np.sqrt((self.x[-1] - self.x[0]) ** 2 + (self.y[-1] - self.y[0]) ** 2)

        t1 = self.duplicate()
        t1.angular_skeleton(
            r0=r0, period=period, fill_factor=fill_factor, first_radius=first_radius, num_rings=num_rings
        )
        t1.inverse_amplitude()

        t2 = self.duplicate()
        t2.radial_skeleton(r0=r0, num_arms=num_arms, length=length, width=thickness, radius=radius)
        t2.inverse_amplitude()

        t3 = self.duplicate()
        t3.circle(r0=r0, radius=radius - thickness)

        t4 = t1 + t2
        t4.inverse_amplitude()

        t4 = t4 + t3
        self.u = t4.u
        self.type = "Scalar_mask_XY"

    def super_gauss_circular(
        self, r0: tuple[float, float], radius: tuple[float] | float, power: float = 2, angle: float = 0 * degrees
    ):
        """Supergauss mask.

        Args:
            r0 (float, float): center of circle
            radius (float, float) or (float): radius of circle
            power (float): value of exponential
            angle (float): angle of rotation in radians

        """

        if isinstance(radius, (float, int, complex)):
            radiusx, radiusy = (radius, radius)
        else:
            radiusx, radiusy = radius

        x0, y0 = r0

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))
        R = np.sqrt(Xrot**2 / (2 * radiusx**2) + Yrot**2 / (2 * radiusy**2))
        self.u = np.exp(-(R**power))

    def super_gauss_square(
        self, r0: tuple[float, float], size: tuple[float, float] | float, power: float = 2.0, angle: float = 0.0
    ):
        """Gauss Beam.

        Args:
            r0 (float, float): (x,y) position of center
            w0 (float, float): (wx,wy) minimum beam width
            z0 (float): (z0x, z0y) position of beam width for each axis (could be different)
            power (float): power of the super-Gaussian profile
            angle (float): rotation angle of the axis of the elliptical gaussian amplitude


        """

        if isinstance(size, (float, int, complex)):
            size = (size, size)

        if isinstance(power, (float, int, complex)):
            power = (power, power)

        sizex, sizey = size
        x0, y0 = r0
        powx, powy = power

        # rotation around r0, not around (0, 0)
        Xrot, Yrot = self.__rotate__(angle, (x0, y0))
        amplitude = np.exp(-(np.abs(Xrot) ** powx) / ((sizex / 2) ** powx)) * np.exp(
            -(np.abs(Yrot) ** powy) / (sizey / 2) ** powy
        )

        self.u = amplitude
        return self

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def square_circle(self, r0: float, R1: float, R2: float, s: float, angle: float = 0 * degrees):
        """Between circle and square, depending on fill factor s

        s=0 circle, s=1 square

        Args:
            r0 (float, float): center of square_circle
            R1 (float): radius of first axis
            R2 (float): radius of first axis
            s (float): [0-1] shape parameter: s=0 circle, s=1 square
            angle (float): angle of rotation in radians

        Reference:
            M. Fernandez Guasti, M. De la Cruz Heredia "diffraction pattern of a circle/square aperture" J.Mod.Opt. 40(6) 1073-1080 (1993)

        """
        t1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        t1.square(r0=r0, size=(2 * R1, 2 * R2), angle=angle)
        x0, y0 = r0

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))
        F = Xrot**2 / R1**2 + Yrot**2 / R2**2 - s**2 * Xrot**2 * Yrot**2 / (R1**2 * R2**2)

        Z1 = F < 1
        Z = np.sqrt(Z1) * t1.u

        self.u = Z

    @check_none("X", raise_exception=bool_raise_exception)
    def angular_aperture(self, a_coef: NDArrayFloat, b_coef: NDArrayFloat | None = None, angle: float = 0 * degrees):
        """Creates a radial function using the Fourier coefficients.

        Args:

            a_coef (np.array, 2 rows and x columns): coefficients that multiply the cosine function.
            b_coef (np.array, 2 rows and x columns): coefficients that multiply the sine function.
            angle (float): angle of rotation in radians

            For a_coef and b_coef, the first row are the coefficient orders  and the second row are coefficient values.
        Example:

            angular_aperture(t, a_coef=np.array(
                [[0,1],[20,10]]),  angle= 0*degrees)
        """

        Xrot, Yrot = self.__rotate__(angle)

        u = np.zeros_like(self.X)

        r = np.sqrt(Xrot**2 + Yrot**2)

        phi = np.arctan2(Yrot, Xrot)

        asol = 0
        bsol = 0

        _, num_coefs_a = a_coef.shape
        for i in range(num_coefs_a):
            asol = asol + a_coef[1][i] * np.cos(a_coef[0][i] * phi)

        if b_coef is not None:
            _, num_coefs_b = b_coef.shape
            for i in range(num_coefs_b):
                bsol = bsol + b_coef[1][i] * np.sin(b_coef[0][i] * phi)

        sol = asol + bsol

        inside = r - abs(sol) < 0
        u[inside] = 1
        self.u = u
        return inside

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def ring(self, r0: tuple[float, float], radius1: tuple[float], radius2: tuple[float], angle: tuple[float] = 0.0):
        """Ring.

        Args:
            r0 (float, float): center of ring
            radius1 (float, float) or (float): inner radius
            radius2 (float, float) or (float): outer radius
            angle (float): angle of rotation in radians
        """

        ring1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        ring2 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        ring1.circle(r0, radius1, angle)
        ring2.circle(r0, radius2, angle)

        self.u = np.abs(ring2.u - ring1.u)

    @check_none("x", "y", "X", raise_exception=bool_raise_exception)
    def rings(self, r0: tuple[float, float], inner_radius: NDArrayFloat, outer_radius: NDArrayFloat):
        """Structure based on several rings, with radius given by inner_radius and outer_radius.

        Args:
            r0 (float, float): (x0,y0) - center of lens
            inner_radius (np.array): inner radius
            outer_radius (np.array): inner radius
            mask (bool): if True, mask with size radius of maximum outer radius
        """

        x0, y0 = r0
        angle = 0

        radius = outer_radius.max()

        u = np.zeros_like(self.X)
        ring = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        num_rings = len(inner_radius)

        for i in range(num_rings):
            ring.ring(r0, inner_radius[i], outer_radius[i], angle)
            u = u + ring.u

        self.u = u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def cross(self, r0: tuple[float, float], size: float | tuple[float], angle: float = 0 * degrees):
        """Cross

        Args:
            r0 (float, float): center of cross
            size (float, float) or (float): length, width of cross
            angle (float): angle of rotation in radians
        """

        t1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        t2 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        t1.square(r0, size, angle)

        t2.square(r0, size, angle + 90 * degrees)

        t3 = t1.u + t2.u
        t3[t3 > 0] = 1

        self.u = t3

    def prism(self, r0: tuple[float, float], angle_wedge: float, angle: float = 0 * degrees):
        """prism which produces a certain angle

        Args:
            r0 (float, float): center wedge
            angle_wedge (float): angle of wedge in x direction
            angle (float): angle of rotation in radians

        """

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        x0, y0 = r0
        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        self.u = exp_i(k * (Xrot) * np.sin(angle_wedge))

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def lens(
        self,
        r0: tuple[float, float],
        focal: float | NDArrayFloat,
        radius: float = 0,
        angle: float = 0 * degrees,
        kind: str = "paraxial",
    ):
        """Thin lens: paraxial or without aberrations (hyperbolic).

        Args:
            r0 (float, float): (x0,y0) - center of lens
            focal (float, float) or (float): focal length of lens, measured in the medium n_background
            radius (float, float) or (float): radius of lens mask.
                If radius = 0, no mask is applied
            angle (float): angle of axis in radians
            kind (str): 'paraxial' (default), phase -k r**2 / (2 f), exact only near the axis (with exact
                propagation and a large numerical aperture it has spherical aberration), or 'hyperbolic', phase
                -k (sqrt(r**2 + f**2) - f): a lens without aberrations, that sends a plane wave to the focus for any
                aperture. They are the same for small apertures.
                With two different focal lengths, 'hyperbolic' is the sum of two cylindrical lenses without
                aberrations, along x and y.

        Example:
            lens(r0=(0*um, 0*um),focal=(5*mm, 10*mm), radius=100*um, angle: 0.)
        """

        if kind not in ("paraxial", "hyperbolic"):
            raise ValueError(f"kind must be 'paraxial' or 'hyperbolic', not {kind!r}")
        if isinstance(radius, (float, int, complex)):
            radius = (radius, radius)
        if isinstance(focal, (float, int, complex)):
            focal = (focal, focal)

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        x0, y0 = r0
        f1, f2 = focal

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        if radius[0] > 0:
            amplitude = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            amplitude.circle(r0, radius, angle)
            t = amplitude.u
        else:
            t = 1

        if kind == "paraxial":
            h = Xrot**2 / (2 * f1) + Yrot**2 / (2 * f2)
        elif f1 == f2:
            # optical path from each point to the focus, minus the one from the center (f < 0: diverging)
            h = np.sign(f1) * (np.sqrt(Xrot**2 + Yrot**2 + f1**2) - np.abs(f1))
        else:
            h = np.sign(f1) * (np.sqrt(Xrot**2 + f1**2) - np.abs(f1)) + np.sign(f2) * (
                np.sqrt(Yrot**2 + f2**2) - np.abs(f2)
            )
        self.u = t * exp_i(-(k * h + np.pi))

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def lens_spherical(self, r0: tuple[float, float], focal: float, refractive_index: float = 1.5, radius: float = 0.0):
        """Spherical lens, without paraxial approximation. The focal distance and the refractive index are used for the definition.
        When the refractive index decreases, the radius of curvature decreases and less paraxial.
        Now, only one focal.

        Args:
            r0 (float, float): (x0,y0) - center of lens
            focal (float): focal length of lens, measured in the medium n_background
            refractive_index (float): refractive index
            radius (float): radius of lens mask

        lens_spherical:
            lens(r0=(0*um, 0*um), radius= 200*um, focal= 10*mm, refractive_index=1.5)
        """

        if isinstance(radius, (float, int, complex)):
            radius = (radius, radius)

        k = 2 * np.pi / self.wavelength

        x0, y0 = r0
        angle = 0.0

        # plano-convex lens in the medium n_background: power (n - n_background) / R and focal length,
        # measured in the medium, n_background / power
        R = (refractive_index - self.n_background) * focal / self.n_background

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        if radius[0] > 0:
            amplitude = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            amplitude.circle(r0, radius, angle)
            t = amplitude.u
        else:
            t = 1

        # f < 0 (R < 0): the surface curves the other way (B159)
        h = np.sign(R) * (np.sqrt(R**2 - (Xrot**2 + Yrot**2)) - np.abs(R))

        h[R**2 - (Xrot**2 + Yrot**2) < 0] = 0
        self.u = t * exp_i(k * (refractive_index - self.n_background) * h)
        self.u[t == 0] = 0

        return h

    @check_none("x", "y", "X", "Y", raise_exception=bool_raise_exception)
    def aspheric(self, r0: tuple[float, float], c: float, k: float, a: list, n0: float, n1: float, radius: float = 0.0):
        r"""asferic surface.

        $z = \frac{c r^2}{1+\np.sqrt{1-(1+k) c^2 r^2 }}+\sum{a_i r^{2i}}$

        Args:
            x0 (float): position of center
            c (float): base curvature at vertex, inverse of radius
            k (float): conic constant
            a (tuple): order aspheric coefficients: A4, A6, A8, ...
            n0 (float): refractive index of first medium
            n1 (float): refractive index of second medium
            radius (float): radius of aspheric surface

            Conic Constant    Surface Type
            k = 0             spherical
            k = -1            Paraboloid
            k < -1            Hyperboloid
            -1 < k < 0        Ellipsoid
            k > 0             Oblate eliposid

        References:
            https://www.edmundoptics.com/knowledge-center/application-notes/optics/all-about-aspheric-lenses/

        """
        x0, y0 = r0

        s2 = (self.X - x0) ** 2 + (self.Y - y0) ** 2

        t1 = c * s2 / (1 + np.sqrt(1 - (1 + k) * c**2 * s2))

        t2 = 0
        if a is not None:
            for i, ai in enumerate(a):
                t2 = t2 + ai * s2 ** (2 + i)

        t3 = t1 + t2

        if radius > 0:
            amplitude = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            amplitude.circle(r0, radius, 0)
            t = amplitude.u
        else:
            t = 1

        self.u = t3 * exp_i(2 * np.pi * (n1 - n0) * t / self.wavelength)

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def lens_cylindrical(
        self, x0: float, focal: float, refractive_index: float = 1.5, radius: float = 0, angle: float = 0 * degrees
    ):
        """Cylindrical lens, without paraxial approximation. The focal distance and the refractive index are used for the definition. When the refractive index decreases, the radius of curvature decreases and less paraxial. When refractive_index is None or 0, then the paraxial approximation is used

        Args:
            x0 (float): center of lens
            focal (float): focal length of lens, measured in the medium n_background
            refractive_index (float): refractive index
            radius (float): radius of lens mask

        lens_spherical:
            lens(r0=0, radius= 200*um, focal= 10*mm, refractive_index=1.5)
        """

        k = 2 * np.pi / self.wavelength

        r0 = (x0, 0)

        Xrot, Yrot = self.__rotate__(angle, r0)

        if radius > 0:
            amplitude = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            amplitude.circle(r0, radius, angle)
            t = amplitude.u
        else:
            t = 1

        if refractive_index in (None, 0):
            phase = -k * self.n_background * Xrot**2 / (2 * focal)
        else:
            # plano-convex lens in the medium n_background: power (n - n_background) / R and focal length,
            # measured in the medium, n_background / power
            R = (refractive_index - self.n_background) * focal / self.n_background
            # f < 0 (R < 0): the surface curves the other way (B159)
            h = np.sign(R) * (np.sqrt(R**2 - Xrot**2) - np.abs(R))
            h[R**2 - (Xrot**2) < 0] = 0
            phase = k * (refractive_index - self.n_background) * h

        self.u = t * exp_i(phase)

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def fresnel_lens(
        self,
        r0: tuple[float, float],
        focal: float,
        levels: tuple[float, float] = (1.0, 0.0),
        kind: str = "amplitude",
        phase: float = 0.0,
        radius: float = 0.0,
        angle: float = 0 * degrees,
    ):
        """Fresnel lens, amplitude (0,1) or phase (0-phase)

        Args:
            r0 (float, float): (x0,y0) - center of lens
            focal (float, float) or (float): focal length of lens, measured in the medium n_background
            radius (float, float) or (float): radius of lens mask
            levels (float, float): levels (1,0) or other of the lens
            kind (str):  'amplitude' or 'phase'
            phase (float): phase shift for phase lens
            angle (float): angle of axis in radians

        Example:
            fresnel_lens( r0=(0*um, 0*um), focal=(5*mm, 10*mm), radius=200*um, angle=0*degrees, kind: str = 'amplitude',phase=np.pi)
        """

        if isinstance(radius, (float, int, complex)):
            radius = (radius, radius)
        if isinstance(focal, (float, int, complex)):
            focal = (focal, focal)

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        f1, f2 = focal

        Xrot, Yrot = self.__rotate__(angle, r0)

        if radius[0] > 0:
            amplitude = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
            amplitude.circle(r0, radius, angle)
            t1 = amplitude.u
        else:
            t1 = 1

        t2 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        # t2.u = np.cos(k * ((Xrot**2 / (2 * f1)) + Yrot**2 / (2 * f2)))
        t2.u = np.sin(k * ((Xrot**2 / (2 * f1)) + Yrot**2 / (2 * f2)))

        if kind == "amplitude":
            t2.u[t2.u > 0] = levels[0]
            t2.u[t2.u <= 0] = levels[1]

        if kind == "phase":
            t2.u[t2.u > 0] = 1
            t2.u[t2.u <= 0] = 0
            t2.u = exp_i(t2.u * phase)

        self.u = t2.u * t1

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def axicon(
        self,
        r0: tuple[float, float],
        refractive_index: float,
        angle: float,
        radius: float = 0,
        off_axis_angle: float = 0 * degrees,
        reflective: bool = False,
    ):
        """Axicon.

        Args:
            r0 (float, float): (x0,y0) - center of lens
            refractive_index (float): refractive index
            angle (float): angle of the axicon
            radius (float): radius of lens mask
            off_axis_angle (float): angle when it works off-axis
            reflective (bool): True if the axicon works in reflective mode.
        """

        k0 = 2 * np.pi / self.wavelength
        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium
        x0, y0 = r0

        r = np.sqrt((self.X - x0) ** 2 + (self.Y - y0) ** 2)

        u_mask = np.zeros_like(self.X)
        inside = r < radius
        u_mask[inside] = 1

        if off_axis_angle == 0 * degrees:
            t_off_axis = 1
        else:
            t_off_axis = exp_i(-(k * self.X * np.sin(off_axis_angle)))

        if reflective is True:
            self.u = u_mask * np.exp(-2j * k * r * np.tan(angle)) * t_off_axis

        else:
            self.u = u_mask * exp_i(-(k0 * (refractive_index - self.n_background) * r * np.tan(angle))) * t_off_axis

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def axicon_binary(self, r0: tuple[float, float], period: float, radius: float = 0.0):
        """axicon_binary. Rings with equal period

        Args:
            r0 (float, float): (x0,y0) - center of lens
            radius (float): radius of lens mask
            period (float): distance of rings

        Example:
            axicon_binary(r0=(0*um, 0*um),  period=20*um, radius=200*um)
        """

        x0, y0 = r0

        r = np.sqrt((self.X - x0) ** 2 + (self.Y - y0) ** 2)

        if radius > 0:
            u_mask = np.zeros_like(self.X)
            inside = r < radius
            u_mask[inside] = 1
        else:
            u_mask = 1

        t = np.cos(2 * np.pi * r / period) * u_mask

        t[t <= 0] = 0
        t[t > 0] = 1

        self.u = t

    @check_none("X", raise_exception=bool_raise_exception)
    def biprism_fresnel(self, r0: tuple[float, float], width: float, height: float, n: float):
        """Fresnel biprism.

        Args:
            r0 (float, float): (x0,y0) - center of lens
            width (float): width
            height (float): height of axicon
            n (float): refractive index

        Example:
            biprism_fresnel(r0=(0*um, 0*um), width=100 * \
                            um, height=5*um, n=1.5)
        """

        k = 2 * np.pi / self.wavelength
        x0, y0 = r0

        xp = self.X > 0
        xn = self.X <= 0

        # height from the base to the surface
        h = np.zeros_like(self.X)
        h[xp] = -2 * height / width * (self.X[xp] - x0) + 2 * height
        h[xn] = 2 * height / width * (self.X[xn] - x0) + 2 * height
        # No existencia de heights negativas
        iremove = h < 0
        h[iremove] = 0

        # transmission region
        u = np.zeros(np.shape(self.X))
        inside = np.abs(self.X - x0) < width
        u[inside] = 1

        self.u = u * exp_i(k * (n - self.n_background) * h)

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def radial_grating(
        self, r0: tuple[float, float], period: float, phase: float, radius: float, is_binary: bool = True
    ):
        """Radial grating.

        Args:
            r0 (float, float): (x0,y0) - center of lens
            period (float): period of the grating
            phase (float): initial phase
            radius (float): radius of the grating (masked)
            is_binary (bool): if True binary else, scaled

        Example:
            radial_grating(r0=(0*um, 0*um), period=20*um,
                           phase=0*um, radius=400*um, is_binary=True)
        """

        x0, y0 = r0
        r = np.sqrt((self.X - x0) ** 2 + (self.Y - y0) ** 2)
        t = 0.5 * (1 + np.sin(2 * np.pi * (r - phase) / period))
        if is_binary is True:
            i0 = t <= 0.5
            t[i0] = 0
            i1 = t > 0.5
            t[i1] = 1
        u = np.zeros(np.shape(self.X))
        inside = r < radius
        u[inside] = 1
        self.u = u * t

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def angular_grating(
        self, r0: tuple[float, float], num_petals: int, phase: float, radius: float, is_binary: bool = True
    ):
        """Angular grating.

        Args:
            r0 (float, float): (x0,y0) - center of lens
            period (float): period of the grating
            phase (float): initial phase
            radius (float): radius of the grating (masked)
            is_binary (bool): if True binary else, scaled

        Example:
            angular_grating(r0=(0*um, 0*um), num_petals =20,
                            phase=0*um, radius=400*um, is_binary=True)
        """

        x0, y0 = r0
        r = np.sqrt((self.X - x0) ** 2 + (self.Y - y0) ** 2)
        theta = np.arctan((self.Y - y0) / (self.X - x0))

        t = (1 + np.cos((theta - phase) * num_petals)) / 2
        if is_binary is True:
            i0 = t <= 0.5
            t[i0] = 0
            i1 = t > 0.5
            t[i1] = 1

        u = np.zeros(np.shape(self.X))
        inside = r < radius
        u[inside] = 1

        self.u = u * t

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def arrow(self, r0, length, width, percent=0.5, angle_arrow=45 * degrees, has_draw=False, verbose=False):
        """
        arrow. Generates an arrow in the plane of the mask. The arrow is filled.

        Args:
            r0 (float, float): position of the arrow. starting at the center of the shaft
            length (float): length of the arrow
            width (float): width of the shaft
            percent (float, optional): percentage of the arrowhead with respect the total length. Defaults to 0.5.
            angle_arrow (float, optional): Angle of the arrow. Defaults to 45*degrees.
            has_draw (bool, optional): If True, the arrow is drawn. Defaults to False.
            verbose (bool, optional): If True, the vertices of the arrow are printed. Defaults to False.

        Todo:
            implement rotation of the arrow
        """

        dx, dy = r0

        vertices = np.array(
            [
                (0, -width / 2),
                (length * percent, -width / 2),
                (length * percent, -length * percent * np.tan(angle_arrow)),
                (length, 0),
                (length * percent, length * percent * np.tan(angle_arrow)),
                (length * percent, width / 2),
                (0, width / 2),
                (0, -width / 2),
            ]
        )

        vertices[:, 0] = vertices[:, 0] + dx
        vertices[:, 1] = vertices[:, 1] + dy

        if verbose:
            print("Arrow vertices:")
            print(vertices)

        if has_draw:
            plt.figure()
            plt.plot(vertices[:, 0], vertices[:, 1], "ko", ms=4)
            plt.fill(vertices[:, 0], vertices[:, 1], "k", alpha=0.5)
            plt.axis("scaled")

        self.polygon(vertices)

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def arrow_thin(self, r0, length, width, length_lateral, angle_arrow=45 * degrees, has_draw=False, verbose=False):
        """
        arrow. Generates an arrow in the plane of the mask. The arrow is filled.

        Args:
            r0 (float, float): position of the arrow. starting at the center of the shaft
            length (float): length of the arrow
            width (float): width of the shaft
            percent (float, optional): percentage of the arrowhead with respect the total length. Defaults to 0.5.
            angle_arrow (float, optional): Angle of the arrow. Defaults to 45*degrees.
            has_draw (bool, optional): If True, the arrow is drawn. Defaults to False.
            verbose (bool, optional): If True, the vertices of the arrow are printed. Defaults to False.

        Todo:
            implement rotation of the arrow
        """

        x0, y0 = r0

        l, w, s, a = length, width, length_lateral, angle_arrow

        vertices = np.array(
            [
                [0, -w / 2],
                [l, -w / 2],
                [l - s * np.cos(a), -w / 2 - s * np.sin(a)],
                [l - s * np.cos(a) + w * np.sin(a), -w / 2 - s * np.sin(a) - w * np.cos(a)],
                # [l+w, -w/2],
                [l + w + 2 * w * np.cos(a), 0],
                # [l+w, +w/2],
                [l - s * np.cos(a) + w * np.sin(a), +w / 2 + s * np.sin(a) + w * np.cos(a)],
                [l - s * np.cos(a), +w / 2 + s * np.sin(a)],
                [l, +w / 2],
                [0, +w / 2],
                [0, -w / 2],
            ]
        )

        vertices[:, 0] = vertices[:, 0] + x0
        vertices[:, 1] = vertices[:, 1] + y0

        if verbose:
            print("Arrow vertices:")
            print(vertices)

        if has_draw:
            plt.figure()
            plt.plot(vertices[:, 0], vertices[:, 1], "ko", ms=4)
            plt.fill(vertices[:, 0], vertices[:, 1], "k", alpha=0.5)
            plt.axis("scaled")

        self.polygon(vertices)

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def hyperbolic_grating(
        self, r0: tuple[float, float], period: float, radius: float, is_binary: bool, angle: float = 0 * degrees
    ):
        """Hyperbolic grating.

        Args:
            r0 (float, float): (x0,y0) - center of lens
            period (float): period of the grating
            radius (float): radius of the grating (masked)
            is_binary (bool): if True binary else, scaled
            angle (float): angle of the grating in radians

        Example:
            hyperbolic_grating(r0=(0*um, 0*um), period=20 * \
                               um, radius=400*um, is_binary=True)
        """

        x0, y0 = r0
        # distance from the generatrix to the axis of the cone

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        r = np.sqrt((self.X - x0) ** 2 + (self.Y) ** 2)
        x_positions = np.sqrt(np.abs((Xrot) ** 2 - (Yrot) ** 2))

        t = (1 + np.sin(2 * np.pi * x_positions / period)) / 2
        if is_binary is True:
            i0 = t <= 0.5
            t[i0] = 0
            i1 = t > 0.5
            t[i1] = 1

        u = np.zeros(np.shape(self.X))
        inside = r < radius
        u[inside] = 1

        self.u = u * t

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def hammer(
        self, r0: tuple[float, float], size: tuple[float, float] | float, hammer_width: float, angle: float = 0 * degrees
    ):
        """Square with hammer (like in lithography). Not very useful, an example

        Args:
            r0 (float, float): (x0,y0) - center of square
            size (float, float) or (float): size of the square
            hammer_width (float): width of hammer
            angle (float): angle of the grating in radians

        Example:
             hammer(r0=(0*um, 0*um), size=(250*um, 120*um),
                    hammer_width=5*um, angle=0*degrees)
        """

        if np.size(size) == 1:
            size = (np.ravel(size)[0], np.ravel(size)[0])

        t1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        th1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        th2 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        th3 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        th4 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        t1.square(r0, size, angle)

        x0, y0 = r0
        sizex, sizey = size
        xmin = x0 - sizex / 2
        xmax = x0 + sizex / 2
        ymin = y0 - sizey / 2
        ymax = y0 + sizey / 2

        th1.square(r0=(xmin, ymin), size=(hammer_width, hammer_width), angle=angle)
        th2.square(r0=(xmin, ymax), size=(hammer_width, hammer_width), angle=angle)
        th3.square(r0=(xmax, ymin), size=(hammer_width, hammer_width), angle=angle)
        th4.square(r0=(xmax, ymax), size=(hammer_width, hammer_width), angle=angle)

        t3 = t1.u + th1.u + th2.u + th3.u + th4.u
        t3[t3 > 0] = 1
        self.u = t3

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def archimedes_spiral(
        self, r0: tuple[float, float], period: float, phase: float, p: int, radius: float, is_binary: bool
    ):
        """Archimedes spiral

        Args:
            r0 (float, float): (x0,y0) - center of archimedes_spiral
            period (float): period of spiral
            phase (float): initial phase of spiral
            p (int): power of spiral
            radius (float): radius of the mask
            is_binary (bool): if True binary mask

        Example:
            archimedes_spiral(r0=(0*um, 0*um), period=20*degrees,
                              phase=0*degrees, p=1, radius=200*um, is_binary=True)
        """

        x0, y0 = r0

        # distance from the generatrix to the axis of the cone
        r = np.sqrt((self.X - x0) ** 2 + (self.Y - y0) ** 2)
        theta = np.arctan((self.Y - y0) / (self.X - x0))
        # transmission region
        t = 0.5 * (1 + np.sin(2 * np.pi * np.sign(self.X) * ((r / period) ** p + (theta - phase) / (2 * np.pi))))
        if is_binary is True:
            i0 = t <= 0.5
            t[i0] = 0
            i1 = t > 0.5
            t[i1] = 1

        u = np.zeros(np.shape(self.X))
        inside = r < radius
        u[inside] = 1

        self.u = u * t

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def laguerre_gauss_spiral(self, r0: tuple[float, float], kind: str, n: int, l: int, w0: float, z: float):
        """laguerre_gauss spiral

        Args:
            r0 (float, float): (x0,y0) - center of laguerre_gauss_spiral
            kind (str): 'amplitude' or 'phase'
            n (int): of spiral
            l (int): power of spiral
            w0 (float): width of spiral
            z (float): propagation distance

        Example:
            laguerre_gauss_spiral(
                r0=(0*um, 0*um), kind='amplitude', l=1, w0=625*um, z=0.01*um)
        """

        u_ilum = Scalar_source_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=self.n_background)

        u_ilum.laguerre_beam(A=1, n=n, l=l, r0=r0, w0=w0, z=z, z0=0)

        length = (self.x.max() - self.x[0]) / 2

        t1 = Scalar_mask_XY(x=self.x, y=self.y, wavelength=self.wavelength, n_background=self.n_background)
        t1.circle(r0=r0, radius=(length, length), angle=0 * degrees)

        intensity = np.angle(u_ilum.u)
        intensity = intensity / intensity.max()

        mask = np.zeros_like(intensity)
        mask[intensity > 0] = 1

        if kind == "phase":
            mask = exp_i(np.pi * mask)

        self.u = t1.u * mask

    def forked_grating(
        self, r0: tuple[float, float], period: float, l: int, alpha: int, kind: str, angle: float = 0 * degrees
    ):
        """Forked grating: np.exp(1.j * alpha * np.cos(l * THETA - 2 * np.pi / period * (Xrot - r0[0])))

        Args:
            r0 (float, float): (x0,y0) - center of forked grating
            period (float): basic period of the grating
            l (int): *
            alpha (int): *
            kind (str): 'amplitude' or 'phase'
            angle (float): angle of the grating in radians

        Example:
            forked_grating(r0=(0*um, 0*um), period=20 * \
                           um, l=2, alpha=1, angle=0*degrees)
        """
        x0, y0 = r0

        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        THETA = np.arctan2(Xrot, Yrot)

        self.u = exp_i(alpha * np.cos(l * THETA - 2 * np.pi / period * (Xrot)))

        phase = np.angle(self.u)

        phase[phase < 0] = 0
        phase[phase > 0] = 1

        if kind == "amplitude":
            self.u = phase
        elif kind == "phase":
            self.u = exp_i(np.pi * phase)

    def sine_grating(
        self, x0: float, period: float, amp_min: float = 0, amp_max: float = 1, angle: float = 0 * degrees
    ):
        """Sinusoidal grating:  self.u = amp_min + (amp_max - amp_min) * (1 + np.cos(2 * np.pi * (Xrot - phase) / period))/2

        Args:
            x0 (float): phase shift
            period (float): period of the grating
            amp_min (float): minimum amplitude
            amp_max (float): maximum amplitude
            angle (float): angle of the grating in radians

        Example:
             sine_grating(period=40*um, amp_min=0, amp_max=1,
                          x0=0*um, angle=0*degrees)
        """
        Xrot, Yrot = self.__rotate__(angle, (x0, 0))

        # sinusoidal profile
        self.u = amp_min + (amp_max - amp_min) * (1 + np.sin(2 * np.pi * (Xrot - x0) / period)) / 2

    @check_none("X", raise_exception=bool_raise_exception)
    def sine_edge_grating(
        self, r0: tuple[float, float], period: float, lp: float, ap: float, phase: float, radius: float, is_binary: bool
    ):
        """Generate sin grating

        Args:
            r0 (tuple[float]): _description_
            period (float): _description_
            lp (float): _description_
            ap (float): _description_
            phase (float): _description_
            radius (float): _description_
            is_binary (bool): _description_
        """

        x0, y0 = r0

        r = np.sqrt((self.X - x0) ** 2 + (self.Y - y0) ** 2)

        phase_shift = phase + ap * np.sin(2 * np.pi * self.Y / lp)

        t = (1 + np.sin(2 * np.pi * (self.X - phase_shift) / period)) / 2

        if is_binary:
            i0 = t <= 0.5
            t[i0] = 0
            i1 = t > 0.5
            t[i1] = 1

        u = np.zeros(np.shape(self.X))
        inside = r < radius
        u[inside] = 1

        self.u = u * t

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def ronchi_grating(self, x0: float, period: float, fill_factor: float = 0.5, angle: float = 0 * degrees):
        """Amplitude binary grating with fill factor: self.u = amp_min + (amp_max - amp_min) * (1 + np.cos(2 * np.pi * (Xrot - phase) / period))/2

        Args:
            x0 (float):  phase shift
            period (float): period of the grating
            fill_factor (float): fill_factor
            angle (float): angle of the grating in radians

        Notes:
            Ronchi grating when fill_factor = 0.5.

            It is obtained from a sinusoidal, instead as a sum of slits, for speed.

            The equation to determine the position y0 is: y0=np.cos(np.pi*fill_factor)

        Example:
            ronchi_grating(x0=0*um, period=40*um, fill_factor=0.5,  angle=0)
        """
        t = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        y0 = np.cos(np.pi * fill_factor)

        t.sine_grating(period=period, amp_min=-1, amp_max=1, x0=x0, angle=angle)

        t.u[t.u > y0] = 1
        t.u[t.u <= y0] = 0

        self.u = t.u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def binary_grating(
        self,
        x0: float,
        period: float,
        fill_factor: float = 0.5,
        a_min: float = 0,
        a_max: float = 1,
        phase: float = 0 * degrees,
        angle: float = 0 * degrees,
    ):
        """Binary grating (amplitude and/or phase). The minimum and maximum value of amplitude and phase can be controlled.

         Args:
            x0 (float):  phase shift
            period (float): period of the grating
            fill_factor (float): fill_factor
            a_min (float): minimum amplitude
            a_max (float): maximum amplitude
            phase (float): max phase shift in phase gratings
            angle (float): angle of the grating in radians

        Example:
            binary_grating( x0=0, period=40*um, fill_factor=0.5,
                           a_min=0, a_max=1, phase=0*degrees, angle=0*degrees)
        """
        t = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        t.ronchi_grating(x0=x0, period=period, fill_factor=fill_factor, angle=angle)
        amplitude = a_min + (a_max - a_min) * t.u
        self.u = amplitude * exp_i(phase * t.u)

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def blazed_grating(self, period: float, phase_max: float, x0: float, angle: float = 0 * degrees):
        """Blazed grating.

         Args:
            period (float): period of the grating
            phase_max (float): maximum phase of the blazed grating
            x0 (float): initial displacement of the grating
            angle (float): angle of the grating in radians

        Example:
            blazed_grating(period=40*um, phase_max=2*np.pi, x0, angle=0*degrees)
        """
        k = 2 * np.pi / self.wavelength
        # tilt of the fringes
        Xrot, Yrot = self.__rotate__(angle, (x0, 0))

        num_periods = (self.x[-1] - self.x[0]) / period

        # Height computation
        phase = (Xrot - x0) * phase_max * num_periods / (self.x[-1] - self.x[0])

        # normalization between 0 and 2pi
        phase = np.remainder(phase, phase_max)
        self.u = exp_i(phase)

    def fourier_grating(
        self, x0: float, period: float, fourier: np.ndarray = None, orders: list = None, values: list = None
    ):
        """
        Generates a 2D diffraction grating profile using Fourier coefficients.

        Args:
            x0     : Center of the grating.
            fourier: Array of Fourier coefficients [order: value].
            orders : List of Fourier coefficients orders.
            values : List os Fourier coefficientes values.

        Returns:
            self : Object with the generated grating stored in self.u as a 2D array.
        """

        if orders is not None:
            orders = np.array(orders)

        if values is not None:
            values = np.array(values)

        if fourier is None:
            fourier = np.transpose([orders, values])

        t = np.zeros_like(self.x, dtype=complex)

        for n, a in fourier:
            t += a * exp_i(2 * np.pi * n * self.x / period)

        Txy = np.tile(t, (len(self.y), 1))  # Replicate the x axis transmittance in every point of the y axis.

        self.u = Txy

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def grating_2D(
        self,
        r0: tuple[float, float],
        period: float,
        fill_factor: float,
        a_min: float = 0,
        a_max: float = 1.0,
        phase: float = 0,
        angle: float = 0 * degrees,
    ):
        """2D binary grating

         Args:
            r0 (float, r0):  initial position
            period (float, float): period of the grating
            fill_factor (float): fill_factor
            a_min (float): minimum amplitude
            a_max (float): maximum amplitude
            phase (float): max phase shift in phase gratings
            angle (float): angle of the grating in radians

        Example:
            grating_2D(period=40.*um, a_min=0, a_max=1., phase=0. * \
                       np.pi/2, x0=0, fill_factor=0.75, angle=0.0*degrees)
        """
        if isinstance(period, (float, int)):
            period = period, period

        t1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        t2 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        t1.binary_grating(r0[0] + period[0] / 8, period[0], fill_factor, 0, 1, 0, angle)
        t2.binary_grating(r0[1] + period[1] / 4, period[1], fill_factor, 0, 1, 0, angle + 90 * degrees)

        t2_grating = t1 * t2

        self.u = a_min + (a_max - a_min) * t2_grating.u
        self.u = self.u * exp_i(phase * t2_grating.u)

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def grating_2D_chess(
        self,
        r0: tuple[float, float],
        period: float,
        fill_factor: float,
        a_min: float = 0.0,
        a_max: float = 1.0,
        phase: float = 0.0,
        angle: float = 0 * degrees,
    ):
        """2D binary grating as chess

         Args:
            r0 (float, r0):  initial position
            period (float): period of the grating
            fill_factor (float): fill_factor
            a_min (float): minimum amplitude
            a_max (float): maximum amplitude
            phase (float): max phase shift in phase gratings
            angle (float): angle of the grating in radians

        Example:
            grating_2D_chess(r0=(0*um, 0*um), period=40.*um, fill_factor=0.75, a_min=0, a_max=1., phase=0. * \
                             np.pi/2, angle=0.0*degrees)
        """

        if isinstance(period, (float, int)):
            period = period, period

        t1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        t2 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        t1.binary_grating(r0[0], period[0], fill_factor, 0, 1, 0, angle)
        t2.binary_grating(r0[1], period[1], fill_factor, 0, 1, 0, angle + 90 * degrees)

        t2_grating = t1 * t2
        t2_grating.u = np.logical_xor(t1.u, t2.u)

        self.u = a_min + (a_max - a_min) * t2_grating.u
        self.u = self.u * exp_i(phase * t2_grating.u)

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def squares_nxm(
        self,
        kind: Options_squares_nxm = "amplitude",
        num_levels: int | tuple[int, int] = 256,
        border_size: float = 0 * um,
    ):
        """Generates a matrix with nxm squares with a different value of the transmittance

        Args:
            kind (str): "intensity" "gray_levels", "amplitude
            num_levels (int | tuple[int, int], optional): _description_. Defaults to 256.
            border_size (float, optional): size of border of suqares. Defaults to 0.
        Returns:
            _type_: _description_
        """

        if isinstance(num_levels, (int)):
            num_rows = num_columns = np.sqrt(num_levels).astype(int)
        else:
            num_rows, num_columns = num_levels

        size_x = (self.x[-1] - self.x[0] - num_rows * border_size) / num_rows
        size_y = (self.y[-1] - self.y[0] - num_columns * border_size) / num_columns

        pos_x = np.linspace(self.x[0] + size_x / 2, self.x[-1] - size_x / 2, num_rows)
        pos_y = np.linspace(self.y[0] + size_y / 2, self.y[-1] - size_y / 2, num_columns)

        t1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        levels = range(num_rows * num_columns)
        k = 0
        for j in range(num_columns):
            for i in range(num_rows - 1, -1, -1):
                # print(pos_x[i], pos_y[j])
                t1.square(r0=(pos_x[i], pos_y[j]), size=(size_x, size_y), angle=0 * degrees)
                self.u = self.u + levels[k] * t1.u
                k += 1

        if kind == "intensity":
            self.u = self.u / self.intensity()
        elif kind == "amplitude":
            self.u = self.u / self.u.max()

        return self

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def roughness(self, t: float, s: float, refractive_index: float = -1.0):
        """Generation of a rough surface. According to Ogilvy p.224

        Args:
            t (float, float): (tx, ty), correlation length of roughness
            s (float): std of heights
            refractive_index (float): refractive index, if -1 it is reflexion

        Example:
            roughness(t=(50*um, 25*um), s=1*um)
        """

        h_corr = roughness_2D(self.x, self.y, t, s)

        k = 2 * np.pi / self.wavelength
        if refractive_index == -1:
            # reflection in the medium: optical path -2 n_background h
            self.u = exp_i(-2 * k * self.n_background * h_corr)
        else:
            self.u = exp_i(k * (refractive_index - self.n_background) * h_corr)
        return h_corr

    def circle_rough(self, r0: tuple[float, float], radius: float, angle: float, sigma: float):
        """Circle with a rough edge.

        Args:
            r0 (float,float): location of center
            radius (float): radius of circle
            angle (float): when radius are not equal, axis of ellipse
            sigma  (float): std of roughness
        """

        x0, y0 = r0
        Xrot, Yrot = self.__rotate__(angle, (x0, y0))  # around r0, not around the centre of the window

        u = np.zeros(np.shape(self.X))

        random_part = np.random.randn(Yrot.shape[0], Yrot.shape[1])
        inside = Xrot**2 + Yrot**2 - (radius + sigma * random_part) ** 2 < 0
        u[inside] = 1
        self.u = u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def ring_rough(self, r0: tuple[float, float], radius1: float, radius2: float, angle: float, sigma: float):
        """Ring with a rough edge

        Args:
            r0 (float,float): location of center
            radius1 (float): inner radius
            radius2 (float): outer radius
            angle (float): when radius are not equal, axis of ellipse
            sigma  (float): std of roughness
        """

        ring1 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        ring2 = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        ring1.circle_rough(r0, radius1, angle, sigma)
        ring2.circle_rough(r0, radius2, angle, sigma)

        # ring2.u - ring1.u gives the transmittance between the two rings
        self.u = ring2.u - ring1.u

    @check_none("x", "y", raise_exception=bool_raise_exception)
    def fresnel_lens_rough(self, r0: tuple[float, float], radius: float, focal, angle: float, sigma: float):
        """Ring with a rough edge

        Args:
            r0 (float,float): location of center
            radius (float): maximum radius of mask
            focal (float): outer radius
            angle (float): when radius are not equal, axis of ellipse
            sigma  (float): std of roughness
        """
        lens = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)
        ring = Scalar_mask_XY(self.x, self.y, self.wavelength, self.n_background)

        R0 = np.sqrt(self.wavelength * focal)
        num_rings = int(round((radius / R0) ** 2))

        radius_0 = np.sqrt(self.wavelength * focal * 4) / 2
        ring.circle_rough(r0, radius_0, angle, sigma)
        lens.u = lens.u + ring.u

        for m in range(3, num_rings + 2, 2):
            inner_radius = np.sqrt((m - 1) * self.wavelength * focal)
            outer_radius = np.sqrt(m * self.wavelength * focal)
            ring.ring_rough(r0, inner_radius, outer_radius, angle=angle, sigma=sigma)
            lens.u = lens.u + ring.u
        self.u = lens.u

    @check_none("X", raise_exception=bool_raise_exception)
    def super_ellipse(
        self, r0: tuple[float, float], radius: float, n: tuple[int, int] = (2, 2), angle: float = 0 * degrees
    ):
        """Super_ellipse. Abs((Xrot - x0) / radiusx)^n1 + Abs()(Yrot - y0) / radiusy)=n2

        Args:
            r0 (float, float): center of super_ellipse
            radius (float, float): radius of the super_ellipse
            n (float, float) =  degrees of freedom of the next equation, n = (n1, n2)
            angle (float): angle of rotation in radians

        Note:
            n1 = n2 = 1: for a square
            n1 = n2 = 2: for a circle
            n1 = n2 = 0.5: for a superellipse

        References:
            https://en.wikipedia.org/wiki/Superellipse


        Example:
            super_ellipse(r0=(0*um, 0*um), radius=(250 * \
                          um, 125*um), angle=0*degrees)
        """

        if isinstance(r0, (float, int)):
            x0, y0 = (r0, r0)
        else:
            x0, y0 = r0

        if isinstance(n, (int, float)):
            nx, ny = (n, n)
        else:
            nx, ny = n

        assert nx > 0 and ny > 0

        if isinstance(radius, (float, int)):
            radiusx, radiusy = (radius, radius)
        else:
            radiusx, radiusy = radius

        # Rotation of the super-ellipse
        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        # Definition of transmittance
        u = np.zeros_like(self.X)
        inside = np.abs((Xrot) / radiusx) ** nx + np.abs((Yrot) / radiusy) ** ny < 1
        u[inside] = 1
        self.u = u

    @check_none("X", raise_exception=bool_raise_exception)
    def superformula(
        self, r0: tuple[float, float], radius: float, n: tuple[int, int, int], m: float, angle: float = 0 * degrees
    ):
        """superformula. Abs((Xrot - x0) / radiusx)^n1 + Abs()(Yrot - y0) / radiusy)=n2

        Args:
            r0 (float, float): center of super_ellipse
            radius (float, float): radius of the super_ellipse
            n (float, float, float):  n1, n2, n3 parameters
            m (float): num of petals
            angle (float): angle of rotation in radians


        Note:
            n1 = n2 = 1: for a square
            n1 = n2 = 2: for a circle
            n1 = n2 = 0.5: for a superellipse

        References:
            Gielis, J. "A Generic Geometric Transformation that Unifies a Wide Range of Natural and Abstract Shapes." Amer. J. Botany 90, 333-338, 2003.
            https://mathworld.wolfram.com/Superellipse.html

        Example:
            superformula(r0=(0*um, 0*um),  radius=(1.5*mm, 1.5*mm), n=(1, 1, 1), m=8, angle=0*degrees)
        """

        if isinstance(r0, (float, int)):
            x0, y0 = (r0, r0)
        else:
            x0, y0 = r0

        n1, n2, n3 = n

        if isinstance(radius, (float, int)):
            radiusx, radiusy = (radius, radius)
        else:
            radiusx, radiusy = radius

        # Rotation of the super-ellipse
        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        R = np.sqrt(Xrot**2 + Yrot**2)
        Theta = np.arctan2(Yrot, Xrot)

        u = np.zeros_like(self.u)

        factor = max(radiusx, radiusy)

        term1 = np.abs(np.cos(0.25 * m * Theta) / (radiusx / factor)) ** n2
        term2 = np.abs(np.sin(0.25 * m * Theta) / (radiusy / factor)) ** n3
        r_theta = (term1 + term2) ** (-1 / n1) * factor

        inside = R < r_theta

        u[inside] = 1
        self.u = u

    def elliptical_phase(self, f1, f2, angle: float):
        """Elliptical phase

        Args:
            f1 (float): focal f1
            f2 (float): focal f2
            angle (float): angle
        """

        k = 2 * np.pi * self.n_background / self.wavelength  # wavenumber in the medium

        Xrot, Yrot = self.__rotate__(angle)

        phase = k * (Xrot**2 / (2 * f1) + Yrot**2 / (2 * f2))

        self.u = exp_i(phase)

    def sinusoidal_slit(
        self, size: float, x0: float, amplitude: float, phase: float, period: float, angle: float = 0 * degrees
    ):
        """
        This function will create a sinusoidal wave-like slit.

        Args:
            x0 (float): center of slit
            size (float): size of slit
            amplitude (float, float): Phase between the wave-like borders of the slit.
            phase (float): Phase between the wave-like borders of the slit
            period (float): wavelength of the wave-like border of the slit
            angle (float): Angle to be rotated the sinusoidal slit

        Example:
            sinusoidal_slit(y0=(10*um, -10*um), amplitude=(10*um, 20*um),
                            phase=0*degrees, angle=0*degrees, period=(50*um, 35*um))
        """

        if isinstance(amplitude, (int, float)):
            amplitude1, amplitude2 = (amplitude, amplitude)
        else:
            amplitude1, amplitude2 = amplitude

        if isinstance(period, (int, float)):
            period1, period2 = (period, period)
        else:
            period1, period2 = period

        assert amplitude1 > 0 and amplitude2 > 0 and period1 > 0 and period2 > 0

        Xrot, Yrot = self.__rotate__(angle, (x0, 0))

        u = np.zeros_like(self.X)
        X_sin1 = +size / 2 + amplitude1 * np.sin(2 * np.pi * Yrot / period1)
        X_sin2 = -size / 2 + amplitude2 * np.sin(2 * np.pi * Yrot / period2 + phase)
        inside_1 = (X_sin1 > Xrot) & (X_sin2 < Xrot)
        u[inside_1] = 1
        self.u = u

    def crossed_slits(self, r0: tuple[float, float], slope: float, angle: float = 0 * degrees):
        """This function will create a crossed slit mask.

        Args:
            r0 (float, float): center of the crossed slit
            slope (float, float): slope of the slit
            angle (float): Angle of rotation of the slit

        Example:
            crossed_slits(r0 = (-10*um, 20*um),  slope = 2.5, angle = 30*degrees)
        """
        if isinstance(slope, (float, int)):
            slope_x, slope_y = (slope, slope)
        else:
            slope_x, slope_y = slope

        if isinstance(r0, (float, int)):
            x0, y0 = (r0, r0)
        else:
            x0, y0 = r0

        # Rotation of the crossed slits
        Xrot, Yrot = self.__rotate__(angle, (x0, y0))

        u = np.zeros_like(self.X)
        Y1 = slope_x * np.abs(Xrot)  # + y0
        Y2 = slope_y * np.abs(Xrot)  # + y0

        if (slope_x > 0) and (slope_y < 0):
            inside = (Yrot > Y1) | (Yrot < Y2)
        elif (slope_x < 0) and (slope_y > 0):
            inside = (Yrot < Y1) | (Yrot > Y2)
        elif (slope_x < 0) and (slope_y < 0):
            Y2 = -Y2 + 2 * y0
            inside = (Yrot < Y1) | (Yrot > Y2)
        else:
            Y2 = -Y2 + 2 * y0
            inside = (Yrot > Y1) | (Yrot < Y2)

        u[inside] = 1
        self.u = u

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def hermite_gauss_binary(self, r0: tuple[float, float], w0: tuple[float], n: int, m: int):
        """Binary phase mask to generate an Hermite Gauss beam.

        Args:
            r0 (float, float): (x,y) position of source.
            w0 (float, float): width of the beam.
            n (int): order in x.
            m (int): order in y.

        Example:
             hermite_gauss_binary(r0=(0*um, 0*um), w0=(100*um, 50*um), n=2, m=3)
        """
        X = self.X - r0[0]
        Y = self.Y - r0[1]
        r2 = np.sqrt(2)
        wx, wy = w0

        E = eval_hermite(n, r2 * X / wx) * eval_hermite(m, r2 * Y / wy)
        phase = np.pi * (E > 0)

        self.u = exp_i(phase)

    @check_none("X", "Y", raise_exception=bool_raise_exception)
    def laguerre_gauss_binary(self, r0: tuple[float, float], w0: float, n: int, l: int):
        """Binary phase mask to generate a Laguerre Gauss beam.

        Args:
            r0 (float, float): (x,y) position of source.
            w0 (float): width of the beam (only one value, since the beam is circular).
            n (int): radial order.
            l (int): angular order.

        Example:
             laguerre_gauss_binary(r0=(0*um, 0*um), w0=1*um, n=0, l=0)
        """
        # Prepare space
        X = self.X - r0[0]
        Y = self.Y - r0[1]
        Ro2 = X**2 + Y**2
        Th = np.arctan2(Y, X)

        # Calculate amplitude
        E = laguerre_polynomial_nk(2 * Ro2 / w0**2, n, l)
        phase = np.pi * (E > 0)

        self.u = exp_i(phase + l * Th)
