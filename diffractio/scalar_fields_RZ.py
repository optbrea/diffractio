# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_fields_RZ.py
# Purpose:     Class and functions for scalar fields with rotational symmetry along z, u(r, z) exp(i m phi)
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_field_RZ: scalar field with rotational symmetry, u(r, z) exp(i m phi), in a medium with rotational
symmetry, n(r, z).

Created with ``Diffractio("scalar", "field", r=r, z=z, wavelength=wavelength, m=0)``. It is the parent of
Scalar_mask_RZ, which defines the refractive index.

The propagation is the wave propagation method with rotational symmetry, Hankel-WPM (Schmidt et al. 2017): at
each plane the field is decomposed in plane waves with the quasi-discrete Hankel transform of order m, each
plane wave gets the phase of each refractive index of the plane, and the field at each point takes the waves
of the refractive index of that point. The angular order m is preserved by a medium with rotational symmetry.
A 3D problem with rotational symmetry is computed as a 2D one: it is about two orders of magnitude faster than
Scalar_field_XYZ.WPM, with much less memory.

The positions r are the zeros of J_m (see Scalar_field_R): r = 0 is not included. The field on the axis is
computed exactly from the spectrum with ``axial_field``.

Lengths are in micrometres (um = 1). u and n have the shape (len(z), len(r)), as in Scalar_field_XZ.

Main attributes:

    * r (numpy.array): radial positions (zeros of J_m), z (numpy.array): equidistant positions along z.
    * m (int): angular order.
    * wavelength (float), n_background (float).
    * u (numpy.array): complex field u(r, z); n (numpy.array): refractive index n(r, z).
    * u0 (Scalar_field_R): incident field at z[0].

Main methods:

    * Field and data: ``incident_field``, ``duplicate``, ``clear_field``, ``clear_refractive_index``,
      ``save_data``, ``load_data``, ``final_field``, ``to_XZ``
    * Propagation: ``PWD`` (homogeneous medium), ``WPM`` (Hankel-WPM, inhomogeneous medium)
    * Parameters: ``intensity``, ``power``, ``axial_field``, ``profile_transversal``, ``profile_longitudinal``,
      ``search_focus``
    * Drawing: ``draw``, ``draw_refractive_index``

References:
    S. Schmidt, S. Thiele, A. Herkommer, A. Tunnermann and H. Gross, "Rotationally symmetric formulation of the
    wave propagation method - application to the straylight analysis of diffractive lenses", Opt. Lett. 42,
    1612 (2017).
"""
# flake8: noqa

import time


from .__init__ import mm, np, plt
from .backend import get_backend
from .config import CONF_DRAWING, bool_raise_exception
from .scalar_fields_R import Hankel_transform, Scalar_field_R, hankel_positions, hankel_WPM_step
from .utils_common import check_none, get_date
from .utils_drawing import colorbar_option, normalize_draw, phase_colormap
from .utils_save import load_into, save_object
from .utils_typing import NDArrayFloat


class Scalar_field_RZ:
    """Class for scalar fields with rotational symmetry along z.

    Args:
        r (numpy.array): radial positions. Only its maximum and its length are used: the positions are those of
            the quasi-discrete Hankel transform (see Scalar_field_R).
        z (numpy.array): equidistant positions along z.
        wavelength (float): wavelength of the incident field.
        n_background (float): refractive index of background.
        info (str): String with info about the simulation.
        m (int): angular order: the field is u(r, z) exp(i m phi). Defaults to 0.

    Attributes:
        self.r (numpy.array): radial positions (zeros of J_m).
        self.r_max (float): radius of the window.
        self.z (numpy.array): positions along z.
        self.m (int): angular order.
        self.u (numpy.array): (z, r) complex field.
        self.n (numpy.array): (z, r) refractive index.
        self.u0 (Scalar_field_R): incident field at z[0].
    """

    def __init__(
        self,
        r: NDArrayFloat | None = None,
        z: NDArrayFloat | None = None,
        wavelength: float | None = None,
        n_background: float = 1.0,
        info: str = "",
        m: int = 0,
    ):
        self.m = int(m)
        self.z = z
        self.wavelength = wavelength
        self.n_background = n_background
        if r is not None:
            r = np.asarray(r, dtype=float)
            self.r_max = float(np.max(r))
            self.r = hankel_positions(self.r_max, len(r), self.m)
        else:
            self.r_max = None
            self.r = None
        if self.r is not None and z is not None:
            self.u = np.zeros((len(z), len(self.r)), dtype=complex)
            self.n = n_background * np.ones((len(z), len(self.r)), dtype=complex)
            self.u0 = Scalar_field_R(None, wavelength, n_background, info, self.m)
            self.u0.r, self.u0.r_max = self.r, self.r_max
            self.u0.u = np.zeros(self.r.shape, dtype=complex)
        else:
            self.u = None
            self.n = None
            self.u0 = None
        self.info = info
        self.type = "Scalar_field_RZ"
        self.date = get_date()

    @property
    def hankel(self) -> Hankel_transform:
        """Quasi-discrete Hankel transform of the field (not saved: it is built from r_max, len(r) and m)."""
        return Hankel_transform(self.r_max, len(self.r), self.m)

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents main data of the attributes."""
        intensity = np.abs(self.u) ** 2
        print(f"{self.type}\n - r:  {self.r.shape},   z:  {self.z.shape},   u:  {self.u.shape},   m: {self.m}")
        print(f" - rmin:       {self.r[0]:2.4f} um,  rmax:      {self.r_max:2.2f} um")
        print(
            f" - zmin:       {self.z[0]:2.2f} um,  zmax:      {self.z[-1]:2.2f} um,  Dz:   {self.z[1] - self.z[0]:2.4f} um"
        )
        print(f" - nmin:       {np.abs(self.n).min():2.2f},     nmax:      {np.abs(self.n).max():2.2f}")
        print(f" - Imin:       {intensity.min():2.2f},     Imax:      {intensity.max():2.2f}")
        print(f" - wavelength: {self.wavelength:2.4f} um")
        print(f" - date:       {self.date}")
        if self.info != "":
            print(f" - info:       {self.info}")
        return ""

    def _field_R(self, u) -> Scalar_field_R:
        field = Scalar_field_R(None, self.wavelength, self.n_background, self.info, self.m)
        field.r, field.r_max = self.r, self.r_max
        field.u = u
        return field

    @check_none("r", "z", raise_exception=bool_raise_exception)
    def incident_field(self, u0: Scalar_field_R, z0: float | None = None):
        """Incident field at z[0], as Scalar_field_XZ.incident_field.

        Args:
            u0 (Scalar_field_R): field with the same r and m (for example a Scalar_source_R, or a source
                multiplied by a mask).
            z0 (float | None): only None (z[0]) is accepted: sources inside the window are not implemented.
        """
        if z0 is not None and not np.isclose(z0, self.z[0]):
            raise ValueError("Scalar_field_RZ.incident_field: the incident field is at z[0] (z0=None)")
        if len(u0.r) != len(self.r) or u0.m != self.m or not np.isclose(u0.r_max, self.r_max):
            raise ValueError("the incident field must have the same r (r_max and number of points) and m")
        self.u0 = self._field_R(np.array(u0.u, dtype=complex))
        self.u[0, :] = self.u0.u

    def duplicate(self, clear: bool = False):
        """Duplicates the instance."""
        new = Scalar_field_RZ(None, self.z, self.wavelength, self.n_background, self.info, self.m)
        new.__dict__.update({key: value for key, value in self.__dict__.items()})
        new.u = np.zeros_like(self.u) if clear else self.u.copy()
        new.n = self.n.copy()
        new.u0 = self.u0.duplicate() if self.u0 is not None else None
        return new

    def clear_field(self):
        """Removes the field: u = 0."""
        self.u = np.zeros_like(self.u, dtype=complex)

    @check_none("r", "z", "n", raise_exception=bool_raise_exception)
    def clear_refractive_index(self):
        """n = n_background everywhere."""
        self.n = self.n_background * np.ones_like(self.n, dtype=complex)

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the field in a file .npz, .mat or .h5 (chosen by the extension). See Scalar_field_X.save_data."""
        return save_object(self, filename, add_name, description, verbose)

    def load_data(self, filename: str, verbose: bool = False) -> dict:
        """Loads in this field a file written by save_data. See Scalar_field_X.load_data."""
        return load_into(self, filename, verbose)

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def PWD(
        self,
        n: complex | None = None,
        matrix: bool = False,
        verbose: bool = False,
        device: str | None = None,
        num_planes: int | None = None,
    ):
        """Plane wave decomposition (PWD): propagation of the incident field u0 (at z[0]) to all the planes z in a
        homogeneous medium of refractive index n, as Scalar_field_XZ.PWD, with the Hankel transform instead of the
        FFT. It is exact, and all the planes are computed at once from the spectrum of u0 (the planes need not be
        equidistant). Light that reaches r_max comes back into the window (see Scalar_field_R.PWD).

        Args:
            n (complex | None): refractive index. Defaults to None (n_background). The refractive index of the
                object, self.n, is not used: for an inhomogeneous medium use WPM.
            matrix (bool): if True, returns the field u.
            verbose (bool): if True, prints the time.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            num_planes (int | None): planes computed together (None: as many as fit in the memory of the device).
        """
        if n is None:
            n = self.n_background
        t1 = time.time()
        bk = get_backend(device)
        self.u = self.hankel.propagate_planes(self.u0.u, self.wavelength, n, self.z - self.z[0], bk, num_planes)
        if verbose:
            print(f"Time = {time.time() - t1:2.2f} s")
        if matrix:
            return self.u
        return None

    @check_none("r", "z", "u", "n", raise_exception=bool_raise_exception)
    def WPM(
        self,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        matrix: bool = False,
        verbose: bool = False,
        kappa: float = 0.0,
        device: str | None = None,
        num_planes: int | None = None,
    ):
        """Wave propagation method with rotational symmetry, Hankel-WPM (Schmidt et al. 2017, Eq. 4):

            u(r, z + dz) = sum_a I_a(r, z) H_m^-1{ exp(i kz_a dz) H_m{u(r, z)} },  kz_a = sqrt((k0 n_a)^2 - kr^2),

        where I_a is 1 where the refractive index of the plane z is n_a (scalar_fields_R.hankel_WPM_step). At each
        plane the field is transformed once, and the inverse transforms of all the refractive indexes of the plane
        are computed together. The cost grows with the number of different refractive indexes in each plane (a structure made of a few
        materials is fast; a gradient index is slow).

        Args:
            absorbing_edges (bool): if True, at each plane the field is multiplied by a super-Gaussian
                exp(-(r / (0.95 r_max))^pow_edge), as in Scalar_field_XZ.WPM: the light that reaches the edge of
                the window is absorbed. Without it, it comes back into the window (the discrete transform describes
                a field that repeats beyond r_max).
            pow_edge (int): power of the super-Gaussian.
            matrix (bool): if True, returns the field u.
            verbose (bool): if True, prints the time.
            kappa (float): damping, in units of k0, of the plane waves close to the cut-off of the lowest
                refractive index of each plane (see utils_math.WPM_damping). Defaults to 0 (no damping).
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
                The field stays in the device; the refractive indexes of each plane are found in the CPU.
            num_planes (int | None): in a GPU, planes of the field copied together to the computer (None: as many as
                fit in its memory).

        For long propagations or very dense sampling, Scalar_field_R.WPM computes the same without storing all
        the planes.
        """
        dz = np.diff(self.z)
        if not np.allclose(dz, dz[0], rtol=1e-6, atol=0):
            raise ValueError("WPM needs equidistant z")
        dz = dz[0]
        h = self.hankel
        bk = get_backend(device)
        cache = {}
        edge = np.exp(-((self.r / (0.95 * self.r_max)) ** pow_edge)) if absorbing_edges else 1.0
        t1 = time.time()
        self.u[0, :] = self.u0.u
        if not bk.is_gpu:
            for j in range(1, len(self.z)):
                self.u[j, :] = hankel_WPM_step(h, self.u[j - 1, :], self.n[j - 1, :], self.wavelength, dz, cache, kappa)
                if absorbing_edges:
                    self.u[j, :] *= edge
        else:
            # the field stays in the GPU; its planes are copied to the computer in blocks of num_planes
            xp = bk.xp
            num_r = len(self.r)
            if num_planes is None:
                num_planes = bk.group_size(16 * num_r, len(self.z) - 1, reserved=64 * num_r * 8)
            num_planes = max(1, int(num_planes))
            edge = bk.asarray(edge) if absorbing_edges else 1.0
            field = bk.asarray(np.array(self.u0.u, dtype=complex))
            block = xp.empty((num_planes, num_r), dtype=complex)
            start = 1  # plane of self.u where the block starts
            for j in range(1, len(self.z)):
                field = hankel_WPM_step(h, field, self.n[j - 1, :], self.wavelength, dz, cache, kappa, bk)
                if absorbing_edges:
                    field = field * edge
                block[j - start] = field
                if j - start + 1 == num_planes or j == len(self.z) - 1:
                    self.u[start : j + 1, :] = bk.to_numpy(block[: j - start + 1])
                    start = j + 1
        if verbose:
            t2 = time.time()
            print(f"Time = {t2 - t1:2.2f} s, time/loop = {(t2 - t1) / len(self.z) * 1000:2.4} ms")
        if matrix:
            return self.u
        return None

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def final_field(self) -> Scalar_field_R:
        """Field at the last plane z[-1], as a Scalar_field_R (to propagate it further or to use it as a source)."""
        return self._field_R(self.u[-1, :].copy())

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def profile_transversal(
        self,
        kind: str = "intensity",
        z0: float = 0.0,
        logarithm: float = 0.0,
        normalize: bool = False,
        new_field: bool = False,
        has_draw: bool = True,
        filename: str = "",
    ):
        """Profile along r at the plane nearest to z0, as Scalar_field_XZ.profile_transversal.

        Args:
            kind (str): 'intensity', 'amplitude', 'phase' or 'refractive_index'.
            z0 (float): position of the plane.
            logarithm (float): If > 0, logarithmic scale with this number of decades (only for the drawing).
            normalize (bool): If True, maximum 1 (only for the drawing).
            new_field (bool): if True, returns the field at the plane as a Scalar_field_R.
            has_draw (bool): if True, draws the profile.
            filename (str): if not '' stores drawing in file.

        Returns:
            numpy.array (the profile) or Scalar_field_R (new_field=True).
        """
        i_z = int(np.argmin(np.abs(self.z - z0)))
        u = self.u[i_z, :]
        profiles = {
            "intensity": np.abs(u) ** 2,
            "amplitude": np.abs(u),
            "phase": np.angle(u),
            "refractive_index": np.real(self.n[i_z, :]),
        }
        if kind not in profiles:
            raise ValueError(f"kind must be one of {tuple(profiles)}, not {kind!r}")
        if has_draw:
            values = profiles[kind]
            if kind in ("intensity", "amplitude"):
                values = normalize_draw(values, logarithm, normalize)
            fig = plt.figure()
            plt.plot(self.r, values, "k", lw=2)
            plt.xlabel(r"r ($\mu$m)")
            plt.ylabel(f"{kind} (z = {self.z[i_z]:.2f} $\\mu$m)")
            plt.xlim(0, self.r_max)
            if filename != "":
                fig.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)
        if new_field:
            return self._field_R(u.copy())
        return profiles[kind]

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def profile_longitudinal(
        self,
        kind: str = "intensity",
        logarithm: float = 0.0,
        normalize: bool = False,
        new_field: bool = False,
        has_draw: bool = True,
        filename: str = "",
    ):
        """Profile along z on the axis r = 0 (computed exactly with axial_field), as
        Scalar_field_XZ.profile_longitudinal with x0 = 0.

        Args:
            kind (str): 'intensity', 'amplitude' or 'phase'.
            logarithm (float): If > 0, logarithmic scale with this number of decades (only for the drawing).
            normalize (bool): If True, maximum 1 (only for the drawing).
            new_field (bool): if True, returns the field on the axis as a Scalar_field_Z.
            has_draw (bool): if True, draws the profile.
            filename (str): if not '' stores drawing in file.

        Returns:
            numpy.array (the profile) or Scalar_field_Z (new_field=True).
        """
        axis = self.axial_field()
        profiles = {"intensity": np.abs(axis.u) ** 2, "amplitude": np.abs(axis.u), "phase": np.angle(axis.u)}
        if kind not in profiles:
            raise ValueError(f"kind must be one of {tuple(profiles)}, not {kind!r}")
        if has_draw:
            values = profiles[kind]
            if kind in ("intensity", "amplitude"):
                values = normalize_draw(values, logarithm, normalize)
            fig = plt.figure()
            plt.plot(self.z, values, "k", lw=2)
            plt.xlabel(r"z ($\mu$m)")
            plt.ylabel(f"{kind} (r = 0)")
            plt.xlim(self.z[0], self.z[-1])
            if filename != "":
                fig.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)
        if new_field:
            return axis
        return profiles[kind]

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def search_focus(self, verbose: bool = True) -> tuple[float, float]:
        """Position of the maximum intensity, as Scalar_field_XZ.search_focus. For m = 0 the maximum is searched
        also on the axis (axial_field), which is not one of the positions r.

        Returns:
            (r, z) of the maximum.
        """
        intensity = np.abs(self.u) ** 2
        i_z, i_r = np.unravel_index(np.argmax(intensity), intensity.shape)
        r_focus, z_focus, maximum = self.r[i_r], self.z[i_z], intensity[i_z, i_r]
        if self.m == 0:
            axis = np.abs(self.axial_field().u) ** 2
            if axis.max() >= maximum:
                r_focus, z_focus = 0.0, self.z[int(np.argmax(axis))]
        if verbose:
            print(f"r = {r_focus:2.3f} um, z = {z_focus:2.3f} um")
        return r_focus, z_focus

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def intensity(self) -> NDArrayFloat:
        """Intensity abs(u)^2, (z, r)."""
        return np.abs(self.u) ** 2

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def power(self) -> NDArrayFloat:
        """Power at each plane, 2 pi int abs(u(r))^2 r dr."""
        return 2 * np.pi * (np.abs(self.u) ** 2 @ self.hankel.weights)

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def axial_field(self):
        """Field on the axis r = 0 at each plane z, computed exactly from the spectrum of each plane.

        Returns:
            Scalar_field_Z: field u(0, z) (0 for m != 0).
        """
        from .scalar_fields_Z import Scalar_field_Z

        field = Scalar_field_Z(self.z, self.wavelength, self.n_background, self.info)
        if self.m != 0:
            field.u = np.zeros(self.z.shape, dtype=complex)
            return field
        h = self.hankel
        field.u = (2 / h.S) * (h.forward(self.u) @ (1 / h.J1))
        return field

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def to_XZ(self, x: NDArrayFloat):
        """Scalar_field_XZ with the cut y = 0 of the field, u(abs(x), z) exp(i m phi) with phi = 0 (x > 0) or pi
        (x < 0), and of the refractive index. The field is interpolated linearly from the positions r.

        Args:
            x (numpy.array): positions of the Scalar_field_XZ.

        Returns:
            Scalar_field_XZ
        """
        from .scalar_fields_XZ import Scalar_field_XZ

        field = Scalar_field_XZ(x, self.z, self.wavelength, self.n_background, self.info)
        ax = np.abs(x)
        sign = np.where(x < 0, np.exp(1j * self.m * np.pi), 1)
        r_ext = np.concatenate(([0.0], self.r))
        axis = self.axial_field().u
        u_ext = np.concatenate((axis[:, None], self.u), axis=1)
        n_ext = np.concatenate((self.n[:, :1], self.n), axis=1)
        for j in range(len(self.z)):
            u_j = np.interp(ax, r_ext, u_ext[j].real) + 1j * np.interp(ax, r_ext, u_ext[j].imag)
            field.u[j, :] = np.where(ax <= self.r_max, u_j, 0) * sign
            index = np.clip(np.searchsorted(r_ext, ax), 0, len(r_ext) - 1)
            field.n[j, :] = np.where(ax <= self.r_max, n_ext[j, index], self.n_background)
        field.u0.u = field.u[0, :].copy()
        return field

    def _image(self, values, mirror: bool, z_scale: str):
        """Values (z, r) as an image (r, z), mirrored to -r if mirror, and its extent."""
        image = values.transpose()
        r_low = 0.0
        if mirror:
            image = np.concatenate((image[::-1, :], image), axis=0)
            r_low = -self.r_max
        factor = mm if z_scale == "mm" else 1
        extension = [self.z[0] / factor, self.z[-1] / factor, r_low, self.r_max]
        return image, extension

    @check_none("r", "z", "u", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: str = "intensity",
        logarithm: float = 0.0,
        normalize: bool = False,
        mirror: bool = False,
        draw_borders: bool = False,
        colorbar: bool | str | None = False,
        colormap_kind=None,
        z_scale: str = "um",
        r_limits: tuple[float, float] | None = None,
        scale: str = "",
        percentage_intensity: float | None = None,
        interpolation: str = "bilinear",
        filename: str = "",
    ):
        """Draws the field u(r, z), with z horizontal and r vertical, as Scalar_field_XZ.draw.

        Args:
            kind (str): 'intensity', 'amplitude', 'phase', 'real' or 'refractive_index'.
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale).
            normalize (bool): If True, max(intensity) = 1.
            mirror (bool): If True, draws also -r: the cut y = 0 of the field (phase + m pi at -r).
            draw_borders (bool): If True, draws the borders of the objects (changes of the refractive index).
            colorbar (bool, str or None): False or None: without colorbar; True or 'vertical'; 'horizontal'.
            colormap_kind: colormap. Defaults to None (CONF_DRAWING).
            z_scale (str): 'um' or 'mm'.
            r_limits (float, float) | None: limits of r in the drawing.
            scale (str): '', 'scaled' or 'equal' (same scale in z and r, with z_scale='um'), as Scalar_field_XZ.draw.
            percentage_intensity (float | None): in 'phase', pixels with less intensity (relative to the maximum)
                are drawn in CONF_DRAWING['color_no_light']. Defaults to None (CONF_DRAWING).
            interpolation (str): interpolation of imshow.
            filename (str): if not '' stores drawing in file.

        Returns:
            matplotlib.image.AxesImage
        """
        if kind == "refractive_index":
            return self.draw_refractive_index(
                mirror=mirror, colorbar=colorbar, colormap_kind=colormap_kind, z_scale=z_scale, r_limits=r_limits, scale=scale, filename=filename
            )
        orientation = colorbar_option(colorbar, "vertical", "Scalar_field_RZ.draw")
        intensity = np.abs(self.u) ** 2
        u = self.u
        if kind == "intensity":
            values = normalize_draw(intensity, logarithm, normalize)
        elif kind == "amplitude":
            values = normalize_draw(np.abs(u), logarithm, normalize)
        elif kind == "phase":
            if percentage_intensity is None:
                percentage_intensity = CONF_DRAWING["percentage_intensity"]
            values = np.angle(u)
            values[intensity < percentage_intensity * intensity.max()] = np.nan
        elif kind == "real":
            values = np.real(u)
        else:
            raise ValueError(
                f"kind must be 'intensity', 'amplitude', 'phase', 'real' or 'refractive_index', not {kind!r}"
            )
        image, extension = self._image(values, mirror, z_scale)
        if mirror and kind in ("phase", "real") and self.m % 2 == 1:
            half = len(self.r)
            image[:half] = -image[:half] if kind == "real" else np.angle(np.exp(1j * (image[:half] + np.pi)))

        if colormap_kind in (None, "", [], True):
            colormap_kind = {
                "intensity": CONF_DRAWING["color_intensity"],
                "amplitude": CONF_DRAWING["color_intensity"],
                "phase": CONF_DRAWING["color_phase"],
                "real": CONF_DRAWING["color_real"],
            }[kind]
        if kind == "phase":
            colormap_kind = phase_colormap(colormap_kind)

        fig = plt.figure()
        h1 = plt.imshow(
            image, interpolation=interpolation, aspect="auto", origin="lower", extent=extension, cmap=colormap_kind
        )
        if kind == "phase":
            h1.set_clim(-np.pi, np.pi)
        elif kind == "real":
            limit = np.nanmax(np.abs(image))
            h1.set_clim(-limit, limit)
        if draw_borders:
            self._draw_borders(mirror, z_scale)
            plt.sci(h1)  # the image, not the borders, for colorbar and clim
        plt.xlabel(r"z (mm)" if z_scale == "mm" else r"z ($\mu m$)")
        plt.ylabel(r"r ($\mu m$)")
        if scale != "":
            plt.axis(scale)
        if r_limits is not None:
            plt.ylim(r_limits)
        if orientation is not None:
            plt.colorbar(h1, orientation=orientation, shrink=0.66)
        if filename != "":
            fig.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.1)
        return h1

    def _draw_borders(self, mirror: bool, z_scale: str):
        """Contours where ``|n|`` changes, as in utils_optics.detect_surfaces: also absorbing objects (B196)."""
        n = np.abs(self.n)
        levels = np.unique(n)
        if len(levels) < 2:
            return
        image, extension = self._image(n, mirror, z_scale)
        z = np.linspace(extension[0], extension[1], image.shape[1])
        r = np.linspace(extension[2], extension[3], image.shape[0])
        plt.contour(z, r, image, levels=(levels[1:] + levels[:-1]) / 2, colors="w", linewidths=0.5)

    @check_none("r", "z", "n", raise_exception=bool_raise_exception)
    def draw_refractive_index(
        self,
        kind: str = "all",
        mirror: bool = False,
        colorbar: bool | str | None = False,
        colormap_kind=None,
        z_scale: str = "um",
        r_limits: tuple[float, float] | None = None,
        scale: str = "",
        filename: str = "",
    ):
        """Draws the refractive index n(r, z).

        Args:
            kind (str): 'all' (abs(n)), 'real' (real part; n_background where n is complex) or 'imag',
                as Scalar_field_XZ.draw_refractive_index.
            mirror (bool): If True, draws also -r.
            colorbar (bool, str or None): False or None: without colorbar; True or 'vertical'; 'horizontal'.
            colormap_kind: colormap. Defaults to None (CONF_DRAWING['color_n']).
            z_scale (str): 'um' or 'mm'.
            r_limits (float, float) | None: limits of r in the drawing.
            scale (str): '', 'scaled' or 'equal' (same scale in z and r, with z_scale='um').
            filename (str): if not '' stores drawing in file.

        Returns:
            matplotlib.image.AxesImage
        """
        if colormap_kind in (None, "", [], True):
            colormap_kind = CONF_DRAWING["color_n"]
        if kind == "all":
            values = np.abs(self.n)
        elif kind == "real":
            values = np.real(self.n).copy()
            values[np.abs(np.imag(self.n)) > 0] = np.real(self.n_background)
        elif kind == "imag":
            values = np.imag(self.n)
        else:
            raise ValueError(f"kind must be 'all', 'real' or 'imag', not {kind!r}")
        orientation = colorbar_option(colorbar, "vertical", "Scalar_field_RZ.draw_refractive_index")
        image, extension = self._image(values, mirror, z_scale)
        fig = plt.figure()
        h1 = plt.imshow(
            image, interpolation="nearest", aspect="auto", origin="lower", extent=extension, cmap=colormap_kind
        )
        plt.xlabel(r"z (mm)" if z_scale == "mm" else r"z ($\mu m$)")
        plt.ylabel(r"r ($\mu m$)")
        if scale != "":
            plt.axis(scale)
        if r_limits is not None:
            plt.ylim(r_limits)
        if orientation is not None:
            plt.colorbar(h1, orientation=orientation, shrink=0.66)
        if filename != "":
            fig.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.1)
        return h1
