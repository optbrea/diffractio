# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        scalar_fields_R.py
# Purpose:     Class and functions for scalar fields with rotational symmetry, u(r) exp(i m phi)
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""
Scalar_field_R: scalar field with rotational symmetry, u(r, phi) = u(r) exp(i m phi), at a plane z.

Created with ``Diffractio("scalar", "field", r=r, wavelength=wavelength, m=0)``. It is the parent of
Scalar_source_R and Scalar_mask_R, which have all its methods.

A field with rotational symmetry is described by a function of r and the angular order m (m = 0 for a
field that does not depend on phi). The propagation uses the quasi-discrete Hankel transform of order m
(Guizar-Sicairos and Gutierrez-Vega, 2004), which preserves the energy as the FFT does in Cartesian
coordinates. Its positions are not equidistant: they are proportional to the zeros of the Bessel function
J_m, r_n = j_{m,n} r_max / j_{m,N+1}, and r = 0 is not one of them. Any r given (for example
np.linspace(0, r_max, N)) is replaced by these N positions, with the same r_max. The field at other radii,
r = 0 included, is computed exactly from the spectrum with ``field_at``.

Lengths are in micrometres (um = 1). u has the shape of r.

Main attributes:

    * r (numpy.array): radial positions (zeros of J_m).
    * m (int): angular order.
    * wavelength (float): wavelength. The field is monochromatic.
    * n_background (float): refractive index of the background.
    * u (numpy.array): complex field u(r).
    * info, type, date (str): description, class and date of the object.

Main methods:

    * Field and data: ``duplicate``, ``clear_field``, ``save_data``, ``load_data``, ``field_at``,
      ``spectrum``, ``to_XY``
    * Propagation: ``PWD`` (plane wave decomposition, to a plane or to several planes, Scalar_field_RZ),
      ``RS`` (Rayleigh-Sommerfeld, without the effects of the window, for small regions), ``axial_field``,
      ``WPM`` (Hankel-WPM without storing all the planes, the refractive index given by a function)
    * Parameters: ``intensity``, ``power``, ``encircled_energy``, ``radius_encircled_energy``, ``get``,
      ``normalize``, ``conjugate``
    * Drawing: ``draw``

Functions and classes of the module: ``hankel_positions``, ``Hankel_transform``, ``hankel_WPM_step``.

References:
    M. Guizar-Sicairos and J. C. Gutierrez-Vega, "Computation of quasi-discrete Hankel transforms of integer
    order for propagating optical wave fields", J. Opt. Soc. Am. A 21, 53 (2004).
"""
# flake8: noqa

from functools import lru_cache

from scipy.special import jn_zeros, jv

from .__init__ import degrees, np, plt
from .backend import Backend, get_backend
from .config import bool_raise_exception
from .utils_common import check_none, get_date, get_scalar
from .utils_drawing import normalize_draw
from .utils_math import WPM_damping, evaluate, index_on_plane, nearest, uniform_step
from .utils_optics import normalize_field
from .utils_save import load_into, save_object
from .utils_typing import NDArrayComplex, NDArrayFloat


@lru_cache(maxsize=4)
def _bessel_zeros(num_points: int, m: int):
    """Zeros j_{m,1..N} and j_{m,N+1} of J_m, and abs(J_{m+1}(j_{m,n}))."""
    zeros = jn_zeros(m, num_points + 1)
    j, S = zeros[:-1], zeros[-1]
    return j, S, np.abs(jv(m + 1, j))


@lru_cache(maxsize=2)
def _transform_matrix(num_points: int, m: int) -> NDArrayFloat:
    """Symmetric matrix of the quasi-discrete Hankel transform. It does not depend on r_max."""
    j, S, J1 = _bessel_zeros(num_points, m)
    return 2 * jv(m, np.outer(j, j) / S) / (np.outer(J1, J1) * S)


@lru_cache(maxsize=2)
def _transform_matrix_in(num_points: int, m: int, device: str):
    """The matrix of _transform_matrix in a GPU, copied once (it stays there while it is in the cache)."""
    return get_backend(device).asarray(_transform_matrix(num_points, m))


def _rows_times_symmetric(xp, rows, T):
    """rows @ T for a symmetric matrix T, with the fastest product of each device (a few rows by a large matrix):

    - CPU (OpenBLAS): T @ rows.T, 3 to 17 times faster than rows @ T for 2 to 8 rows and N = 4000.
    - GPU (cuBLAS): rows @ T in groups of 4 rows when there are at most 16 (6.3 -> 1.4 ms for 8 rows and N = 4000).
    """
    if xp is np:
        return (T @ rows.T).T
    if rows.shape[0] <= 16:
        return xp.concatenate([rows[i : i + 4] @ T for i in range(0, rows.shape[0], 4)])
    return rows @ T


def _kernel_RS_R(xp, R2, z, k: float):
    """Kernel of Rayleigh-Sommerfeld exp(i k R) / R (z / R) (1 - 1 / (i k R)), from R^2. In the CPU it is computed
    with numexpr (all the threads, no intermediate arrays), in the GPU with CuPy."""
    variables = {"R2": R2, "z": z, "ik": 1j * k}
    if xp is np:
        R = evaluate("sqrt(R2)", variables)
        return evaluate("exp(ik * R) / R * (z / R) * (1 - 1 / (ik * R))", {**variables, "R": R})
    R = xp.sqrt(R2)
    return xp.exp(1j * k * R) / R * (z / R) * (1 - 1 / (1j * k * R))


def hankel_positions(r_max: float, num_points: int, m: int = 0) -> NDArrayFloat:
    """Radial positions of the quasi-discrete Hankel transform of order m: r_n = j_{m,n} r_max / j_{m,N+1}.

    Args:
        r_max (float): radius of the window, where the field is 0.
        num_points (int): number of positions.
        m (int): angular order.

    Returns:
        numpy.array: positions, from about 2.4 r_max / N (m = 0) to r_max (r = 0 is not included).
    """
    j, S, _ = _bessel_zeros(int(num_points), abs(int(m)))
    return j * r_max / S


class Hankel_transform:
    """Quasi-discrete Hankel transform of order m (Guizar-Sicairos and Gutierrez-Vega, 2004).

    The field u(r_n) at the positions r_n and its spectrum at the radial spatial frequencies kr_n = j_{m,n} / r_max
    are related by the same symmetric matrix T: the transform preserves the energy, and the forward and inverse
    transforms are exact inverses of each other. The coefficients b = T (u / J1) are the spectrum in the units
    used internally; the spectrum F(kr) = int u(r) J_m(kr r) r dr is b J1 r_max^2 / S.

    The methods accept a backend bk (diffractio.backend.get_backend): with a GPU the arrays given are in the GPU,
    and so are the results; the matrix is copied to the GPU once. Without bk (or with the CPU) they are NumPy.

    Args:
        r_max (float): radius of the window.
        num_points (int): number of positions.
        m (int): angular order.

    Attributes:
        r (numpy.array): positions.
        kr (numpy.array): radial spatial frequencies (rad/um).
        weights (numpy.array): sum(weights abs(u)^2) = int abs(u)^2 r dr.
    """

    def __init__(self, r_max: float, num_points: int, m: int = 0):
        self.r_max = float(r_max)
        self.num_points = int(num_points)
        self.m = abs(int(m))
        self.j, self.S, self.J1 = _bessel_zeros(self.num_points, self.m)
        self.r = self.j * self.r_max / self.S
        self.kr = self.j / self.r_max
        self.weights = 2 * self.r_max**2 / (self.S**2 * self.J1**2)
        self._in_device = {}  # J1 and kr in each GPU

    @property
    def T(self) -> NDArrayFloat:
        return _transform_matrix(self.num_points, self.m)

    def arrays(self, bk: Backend | None = None):
        """(xp, T, J1, kr) in the device of bk: NumPy arrays for the CPU (or bk None), CuPy arrays for a GPU."""
        if bk is None or not bk.is_gpu:
            return np, self.T, self.J1, self.kr
        if bk.name not in self._in_device:
            self._in_device[bk.name] = (bk.asarray(self.J1), bk.asarray(self.kr))
        J1, kr = self._in_device[bk.name]
        return bk.xp, _transform_matrix_in(self.num_points, self.m, bk.name), J1, kr

    def apply_T(self, x: NDArrayComplex, bk: Backend | None = None) -> NDArrayComplex:
        """x @ T. A complex x is computed as one real product of its real and imaginary parts: numpy would
        convert the real matrix T to complex in each product (slow and N^2 complex numbers of memory)."""
        xp, T, _, _ = self.arrays(bk)
        x = xp.asarray(x)
        rows = x.reshape(-1, x.shape[-1])
        is_complex = xp.iscomplexobj(x)
        if is_complex:
            rows = xp.concatenate((rows.real, rows.imag), axis=0)
        product = _rows_times_symmetric(xp, rows, T)
        if is_complex:
            num = product.shape[0] // 2
            product = product[:num] + 1j * product[num:]
        return product.reshape(x.shape)

    def forward(self, u: NDArrayComplex, bk: Backend | None = None) -> NDArrayComplex:
        """Coefficients of the spectrum of u. u may have several planes: shape (..., N)."""
        return self.apply_T(u / self.arrays(bk)[2], bk)

    def inverse(self, b: NDArrayComplex, bk: Backend | None = None) -> NDArrayComplex:
        """Field at the positions r from the coefficients b. b may have several planes: shape (..., N)."""
        return self.apply_T(b, bk) * self.arrays(bk)[2]

    def spectrum(self, u: NDArrayComplex) -> NDArrayComplex:
        """Spectrum F(kr) = int u(r) J_m(kr r) r dr at the frequencies kr."""
        return self.forward(u) * self.J1 * self.r_max**2 / self.S

    def field_at(self, b: NDArrayComplex, r: NDArrayFloat) -> NDArrayComplex:
        """Field at any radii r (r = 0 included) from the coefficients b, as the series of Bessel functions."""
        r = np.atleast_1d(np.asarray(r, dtype=float))
        return (2 / self.S) * ((b / self.J1) @ jv(self.m, np.outer(self.kr, r)))

    def propagator(
        self, wavelength: float, n: complex, z: float | NDArrayFloat, bk: Backend | None = None
    ) -> NDArrayComplex:
        """exp(i kz z) with kz = sqrt((k0 n)^2 - kr^2): plane waves and evanescent waves. z may be an array."""
        xp, _, _, kr = self.arrays(bk)
        k0 = 2 * np.pi / wavelength
        kz = xp.sqrt((k0 * n) ** 2 - kr.astype(complex) ** 2)
        kz = xp.where(xp.imag(kz) < 0, -kz, kz)  # evanescent waves decay
        return xp.exp(1j * (xp.asarray(z, dtype=float)[..., None] * kz))  # shape of z, then N

    def propagate_planes(
        self,
        u: NDArrayComplex,
        wavelength: float,
        n: complex,
        z: NDArrayFloat,
        bk: Backend | None = None,
        num_planes: int | None = None,
    ) -> NDArrayComplex:
        """Field u propagated to the distances z (plane wave decomposition), a NumPy array (len(z), N).

        The planes are computed in groups of num_planes (None: as many as fit in the memory, see
        Backend.group_size); in a GPU each group is copied to the computer when it is computed.
        """
        bk = get_backend("cpu") if bk is None else bk
        z = np.asarray(z, dtype=float)
        b = self.forward(bk.asarray(u), bk)
        result = np.empty((len(z), self.num_points), dtype=complex)

        def compute(group):
            planes = self.inverse(b[None, :] * self.propagator(wavelength, n, bk.asarray(z[group]), bk), bk)
            result[group] = bk.to_numpy(planes)

        if num_planes is None:  # propagator, real and imaginary parts, product and field: about 64 N bytes per plane
            num_planes = bk.group_size(64 * self.num_points, len(z))
        bk.compute_in_groups(compute, np.arange(len(z)), max(1, int(num_planes)))
        return result


def hankel_WPM_step(
    h: Hankel_transform,
    u: NDArrayComplex,
    n_plane: NDArrayComplex,
    wavelength: float,
    dz: float,
    cache: dict,
    kappa: float = 0.0,
    bk: Backend | None = None,
) -> NDArrayComplex:
    """One step dz of the Hankel-WPM (Schmidt et al. 2017, Eq. 4):

        u(r, z + dz) = sum_a I_a(r, z) H_m^-1{ exp(i kz_a dz) H_m{u(r, z)} },  kz_a = sqrt((k0 n_a)^2 - kr^2),

    where I_a is 1 where the refractive index of the plane is n_a. The field is transformed once, and the inverse
    transforms of all the refractive indexes of the plane are computed together, in one product by the matrix.

    Args:
        h (Hankel_transform): transform of the field.
        u (numpy.array): field at the plane z.
        n_plane (numpy.array): refractive index at the plane z, at the positions r.
        wavelength (float): wavelength.
        dz (float): step.
        cache (dict): propagators of each refractive index, computed once (an empty dict for the first step).
        kappa (float): damping of the plane waves close to the cut-off (see utils_math.WPM_damping).
        bk (Backend | None): device of u, of the result and of the propagators of the cache (None: the CPU).
            n_plane is always a NumPy array: the refractive indexes are found in the CPU (only N values).

    Returns:
        numpy.array (cupy.array in a GPU): field at the plane z + dz.
    """
    xp = h.arrays(bk)[0]
    indexes, which = np.unique(n_plane, return_inverse=True)
    for n_a in indexes:
        if n_a not in cache:
            cache[n_a] = h.propagator(wavelength, n_a, dz, bk)
    b = h.forward(u, bk)
    if kappa:
        b = b * xp.asarray(WPM_damping(h.kr, n_plane, 2 * np.pi / wavelength, dz, kappa))
    if len(indexes) == 1:
        return h.inverse(b * cache[indexes[0]], bk)
    fields = h.inverse(xp.stack([b * cache[n_a] for n_a in indexes]), bk)  # (indexes, r)
    return fields[xp.asarray(which.ravel()), xp.arange(len(u))]


class Scalar_field_R:
    """Class for scalar fields with rotational symmetry, u(r) exp(i m phi).

    Args:
        r (numpy.array): radial positions. Only its maximum and its length are used: the positions are those of
            the quasi-discrete Hankel transform (hankel_positions), with the same r_max and number of points.
        wavelength (float): wavelength of the incident field.
        n_background (float): refractive index of background.
        info (str): String with info about the simulation.
        m (int): angular order: the field is u(r) exp(i m phi). Defaults to 0.

    Attributes:
        self.r (numpy.array): radial positions (zeros of J_m).
        self.r_max (float): radius of the window.
        self.m (int): angular order.
        self.wavelength (float): wavelength of the incident field.
        self.u (numpy.array): complex field. The size is equal to self.r.
        self.info (str): description of data.
        self.type (str): class of the field.
        self.date (str): date when performed.
    """

    def __init__(
        self,
        r: NDArrayFloat | None = None,
        wavelength: float = 0,
        n_background: float = 1.0,
        info: str = "",
        m: int = 0,
    ):
        self.m = int(m)
        self.wavelength = wavelength
        self.n_background = n_background
        if r is not None:
            r = np.asarray(r, dtype=float)
            self.r_max = float(np.max(r))
            self.r = hankel_positions(self.r_max, len(r), self.m)
            self.u = np.zeros(self.r.shape, dtype=complex)
        else:
            self.r_max = None
            self.r = None
            self.u = None
        self.info = info
        self.type = "Scalar_field_R"
        self.date = get_date()

    @property
    def hankel(self) -> Hankel_transform:
        """Quasi-discrete Hankel transform of the field (not saved: it is built from r_max, len(r) and m)."""
        return Hankel_transform(self.r_max, len(self.r), self.m)

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def __str__(self):
        """Represents main data of the attributes."""
        intensity = np.abs(self.u) ** 2
        phase = np.angle(self.u) / degrees
        print(f"{self.type}\n - r:  {self.r.shape},   u:  {self.u.shape},   m: {self.m}")
        print(f" - rmin:       {self.r[0]:2.4f} um,  rmax:      {self.r_max:2.2f} um")
        print(f" - Imin:       {intensity.min():2.2f},     Imax:      {intensity.max():2.2f}")
        print(f" - phase_min:  {phase.min():2.2f} deg, phase_max: {phase.max():2.2f} deg")
        print(f" - wavelength: {self.wavelength:2.4f} um")
        print(f" - date:       {self.date}")
        if self.info != "":
            print(f" - info:       {self.info}")
        return ""

    def _check_same_grid(self, other):
        if (
            not isinstance(other, Scalar_field_R)
            or len(other.r) != len(self.r)
            or other.m != self.m
            or not np.isclose(other.r_max, self.r_max)
        ):
            raise ValueError("the fields must have the same r (r_max and number of points) and m")

    def _new(self, u: NDArrayComplex | None = None):
        """Scalar_field_R with the same grid, wavelength and m, and the field u."""
        field = Scalar_field_R(None, self.wavelength, self.n_background, self.info, self.m)
        field.r, field.r_max = self.r, self.r_max
        field.u = np.zeros_like(self.u) if u is None else u
        return field

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def __add__(self, other):
        """Adds two fields (for example two sources). Returns u1 + u2."""
        self._check_same_grid(other)
        return self._new(self.u + other.u)

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def __sub__(self, other):
        """Subtracts two fields. Returns u1 - u2."""
        self._check_same_grid(other)
        return self._new(self.u - other.u)

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def __mul__(self, other):
        """Multiplies a field by a mask (or two masks): the light crosses both. Returns u1 * u2.

        The angular order of the product is that of the field. A mask does not depend on phi: its m only gives the
        positions r, so a field with m != 0 is multiplied by a mask created with the same m. Two fields with m != 0
        cannot be multiplied (the product would have the order m1 + m2, with other positions r)."""
        if np.isscalar(other):
            return self._new(self.u * other)
        if len(other.r) != len(self.r) or not np.isclose(other.r_max, self.r_max):
            raise ValueError("the fields must have the same r (r_max and number of points)")
        has_mask = "Scalar_mask_R" in (self.type, other.type)
        if self.m != 0 and other.m != 0 and not (has_mask and self.m == other.m):
            raise ValueError("only one of the two fields can have m != 0 (or a mask created with the m of the field)")
        if not np.allclose(other.r, self.r):
            raise ValueError("the fields must have the same r: create the mask with the m of the field")
        field = self._new(self.u * other.u)
        field.m = max(self.m, other.m, key=abs)
        return field

    def __rmul__(self, number: float | complex):
        """Multiplies the field by a number."""
        return self._new(self.u * number)

    def duplicate(self, clear: bool = False):
        """Duplicates the instance."""
        field = self._new(None if clear else self.u.copy())
        field.type = self.type
        return field

    def clear_field(self):
        """Removes the field: u = 0."""
        self.u = np.zeros_like(self.u, dtype=complex)

    def save_data(self, filename: str, add_name: str = "", description: str = "", verbose: bool = False) -> str:
        """Saves the field in a file .npz, .mat or .h5 (chosen by the extension). See Scalar_field_X.save_data."""
        return save_object(self, filename, add_name, description, verbose)

    def load_data(self, filename: str, verbose: bool = False) -> dict:
        """Loads in this field a file written by save_data. See Scalar_field_X.load_data."""
        return load_into(self, filename, verbose)

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def intensity(self) -> NDArrayFloat:
        """Intensity abs(u)^2."""
        return np.abs(self.u) ** 2

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def power(self) -> float:
        """Power of the field, 2 pi int abs(u(r))^2 r dr."""
        return 2 * np.pi * float(np.sum(self.hankel.weights * np.abs(self.u) ** 2))

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def spectrum(self) -> tuple[NDArrayFloat, NDArrayComplex]:
        """Hankel transform of order m of the field, F(kr) = int u(r) J_m(kr r) r dr.

        Returns:
            tuple: kr (numpy.array), the radial spatial frequencies (rad/um), and F (numpy.array), the spectrum. The
            angle of the plane waves is arcsin(kr / (k0 n_background)).
        """
        h = self.hankel
        return h.kr, h.spectrum(self.u)

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def field_at(self, r: float | NDArrayFloat) -> NDArrayComplex:
        """Field at any radii, r = 0 included, computed exactly from the spectrum.

        The positions of the field are the zeros of J_m, so r = 0 is not one of them. For m != 0, u(0) = 0.

        Args:
            r (float or numpy.array): radii.

        Returns:
            numpy.array: field at these radii.
        """
        h = self.hankel
        return h.field_at(h.forward(self.u), r)

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def PWD(
        self,
        z: float | NDArrayFloat,
        n: complex | None = None,
        new_field: bool = True,
        device: str | None = None,
        num_planes: int | None = None,
    ):
        """Plane wave decomposition (PWD): propagation in a homogeneous medium, exact in the scalar approximation.
        The field is decomposed in plane waves with the Hankel transform, each plane wave gets the phase kz z,
        kz = sqrt((k0 n)^2 - kr^2), and the evanescent waves decay. As Scalar_field_XZ.PWD and Scalar_field_XYZ.PWD,
        with the Hankel transform instead of the FFT.

        There are no approximations and no conditions on z (it can be negative). As with the FFT in Cartesian
        coordinates, the discrete spectrum describes a field that repeats beyond r_max: light that reaches r_max
        comes back into the window, so the window must be larger than the beam at the distances computed.

        Args:
            z (float or numpy.array): distance, or distances.
            n (complex | None): refractive index. Defaults to None (n_background).
            new_field (bool): for one distance, if True returns a new Scalar_field_R; else the field changes.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).
            num_planes (int | None): for several distances, planes computed together (None: as many as fit in the
                memory of the device).

        Returns:
            Scalar_field_R (one distance) or Scalar_field_RZ (several distances: the planes z, at the distances z
            from this plane, as Scalar_field_RZ.PWD).
        """
        if n is None:
            n = self.n_background
        h = self.hankel
        bk = get_backend(device)
        if np.ndim(z) == 0:
            b = h.forward(bk.asarray(self.u), bk)
            u_new = bk.to_numpy(h.inverse(b * h.propagator(self.wavelength, n, z, bk), bk))
            if new_field:
                return self._new(u_new)
            self.u = u_new
            return None

        from .scalar_fields_RZ import Scalar_field_RZ

        z = np.asarray(z, dtype=float)
        field = Scalar_field_RZ(self.r, z, self.wavelength, n, self.info, self.m)
        field.r, field.r_max = self.r, self.r_max
        field.u = h.propagate_planes(self.u, self.wavelength, n, z, bk, num_planes)
        field.u0 = field._field_R(field.u[0, :].copy())
        return field

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def WPM(
        self,
        fn,
        zs: NDArrayFloat,
        num_sampling: tuple[int, int] | None = None,
        ROI: tuple[NDArrayFloat, NDArrayFloat] | None = None,
        r_pos: float | None = None,
        z_pos: float | None = None,
        get_u_max: bool = True,
        absorbing_edges: bool = True,
        pow_edge: int = 80,
        verbose: bool = False,
        kappa: float = 0.0,
        device: str | None = None,
    ):
        """Hankel-WPM without storing all the planes, as Scalar_field_X.WPM and Scalar_field_XY.WPM, for long
        propagations or very dense sampling. The refractive index is given by a function and only some parts of the
        field are stored:

        - global view with the sampling given by num_sampling.
        - field at the last plane.
        - field at the plane with maximum intensity (focus of a lens, for example).
        - region of interest given by ROI.
        - field along z at the radius r_pos (r_pos = 0: on the axis, computed exactly from the spectrum).
        - field at the plane z_pos.

        Each step is scalar_fields_R.hankel_WPM_step, the same as Scalar_field_RZ.WPM. In a homogeneous medium (fn
        constant) the result is that of PWD, which is faster.

        Args:
            fn (function): fn(r, z, wavelength) returns the refractive index at the plane z, at the positions r: a
                number or an array with the shape of r.
            zs (np.array): equidistant positions z, from the plane of this field (zs[0]).
            num_sampling (int, int) or None: (len_r, len_z) of the global view, a Scalar_field_RZ with the Hankel
                positions of len_r points and the same r_max. If None, it is not stored.
            ROI (np.array, np.array) or None: r and z of a region of interest stored with high density, a
                Scalar_field_RZ (only r.max() and len(r) are used, see Scalar_field_R). If None, it is not stored.
            r_pos (float or None): If not None, the field along z at the radius r_pos is stored.
            z_pos (float or None): If not None, the field at the plane z_pos is stored.
            get_u_max (bool): If True, returns field at z position with maximum intensity.
            absorbing_edges (bool): if True, super-Gaussian absorbing edge at r_max (see Scalar_field_RZ.WPM).
            pow_edge (int): power of the super-Gaussian.
            verbose (bool): If True prints the time.
            kappa (float): damping of the plane waves close to the cut-off (see utils_math.WPM_damping).
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend). The
                field stays in the device; fn is evaluated in the CPU.

        Returns:
            u_iter (Scalar_field_R): field at the last plane
            u_out_gv (Scalar_field_RZ or None): global view
            u_out_roi (Scalar_field_RZ or None): field at ROI positions
            u_axis_r (Scalar_field_Z or None): field along z at r_pos
            u_axis_z (Scalar_field_R or None): field at z_pos
            u_max (Scalar_field_R or None): field at the plane with maximum intensity
            z_max (float or None): position with maximum intensity
        """
        import time

        from .scalar_fields_RZ import Scalar_field_RZ
        from .scalar_fields_Z import Scalar_field_Z

        dz = uniform_step(zs, "WPM")
        h = self.hankel
        bk = get_backend(device)
        xp = bk.xp
        cache = {}
        edge = bk.asarray(np.exp(-((self.r / (0.95 * self.r_max)) ** pow_edge))) if absorbing_edges else 1.0

        # stored parts: (field RZ, Bessel matrix from the spectrum to its positions, plane of each z)
        stored = []
        u_out_gv, u_out_roi = None, None
        parts = []
        if num_sampling is not None:
            len_r, len_z = num_sampling
            u_out_gv = Scalar_field_RZ(
                np.linspace(0, self.r_max, len_r),
                np.linspace(zs[0], zs[-1], len_z),
                self.wavelength,
                self.n_background,
                "from WPM",
                self.m,
            )
            parts.append(u_out_gv)
        if ROI is not None:
            r_roi, z_roi = ROI
            u_out_roi = Scalar_field_RZ(r_roi, z_roi, self.wavelength, self.n_background, "from WPM", self.m)
            parts.append(u_out_roi)
        for u_out in parts:
            u_out.n = np.ones_like(u_out.u)
            bessel = bk.asarray((2 / h.S) * jv(self.m, np.outer(h.kr, u_out.r)) / h.J1[:, None])
            stored.append((u_out, bessel, np.array([nearest(zs, z_j)[0] for z_j in u_out.z])))
            u_out.u0 = u_out._field_R(np.zeros(len(u_out.r), dtype=complex))

        u_axis_r = None
        if r_pos is not None:
            u_axis_r = Scalar_field_Z(np.asarray(zs), self.wavelength, self.n_background, self.info)
            bessel_pos = bk.asarray((2 / h.S) * jv(self.m, h.kr * r_pos) / h.J1)
        u_axis_z = None
        if z_pos is not None:
            index_zpos = nearest(zs, z_pos)[0]
        u_max, z_max, I_max = (self.duplicate(), zs[0], -1.0) if get_u_max else (None, None, None)

        t1 = time.time()
        field = bk.asarray(np.array(self.u, dtype=complex))
        for j in range(len(zs)):
            n_plane = index_on_plane(
                fn(self.r, np.array([zs[j]]), self.wavelength), (len(self.r),), "fn(r, z, wavelength)"
            )
            n_plane = np.broadcast_to(n_plane, self.r.shape)
            if stored or r_pos is not None:
                b = h.forward(field, bk)
            if r_pos is not None:
                u_axis_r.u[j] = bk.to_numpy(b @ bessel_pos)
            for u_out, bessel, planes in stored:
                where = np.flatnonzero(planes == j)
                if where.size:
                    u_out.u[where, :] = bk.to_numpy(b @ bessel)[None, :]
                    u_out.n[where, :] = np.interp(u_out.r, self.r, np.real(n_plane))[None, :]
            if z_pos is not None and j == index_zpos:
                u_axis_z = self._new(np.array(bk.to_numpy(field)))
            if get_u_max:
                intensity = float(xp.max(xp.abs(field) ** 2))
                if intensity > I_max:
                    I_max, z_max = intensity, zs[j]
                    u_max.u = np.array(bk.to_numpy(field))
            if j == len(zs) - 1:
                break
            field = hankel_WPM_step(h, field, n_plane, self.wavelength, dz, cache, kappa, bk)
            if absorbing_edges:
                field = field * edge
        for u_out, *_ in stored:
            u_out.u0.u = u_out.u[0, :].copy()
        if verbose:
            print(f"Time = {time.time() - t1:2.2f} s, time/loop = {(time.time() - t1) / len(zs) * 1000:2.4} ms")

        u_iter = self._new(bk.to_numpy(field))
        return u_iter, u_out_gv, u_out_roi, u_axis_r, u_axis_z, u_max, z_max

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def axial_field(
        self,
        z: NDArrayFloat,
        n: complex | None = None,
        kind: str = "RS",
        num_planes: int = 256,
        device: str | None = None,
    ):
        """Field on the axis r = 0 at the distances z > 0, without propagating the whole field.

        Args:
            z (numpy.array): distances.
            n (complex | None): refractive index. Defaults to None (n_background).
            kind (str):
                'RS' (default): Rayleigh-Sommerfeld integral on the axis,
                u(0, z) = 1 / (i lambda) int u(r) exp(i k R) / R (z / R) (1 - 1 / (i k R)) 2 pi r dr, R = sqrt(r^2 + z^2),
                with the quadrature weights of the Hankel transform. It is exact (as the angular spectrum) and
                it is not affected by the window: the field outside r_max is 0. It needs z larger than a few
                wavelengths.
                'spectrum': Eq. 7 of Schmidt et al. 2017, u(0, z) = int F(kr) exp(i kz z) kr dkr with the discrete
                spectrum. The discrete spectrum describes a field that repeats beyond r_max (as the FFT in
                Cartesian coordinates), and the repetitions reach the axis: the error decreases slowly with r_max
                (3 % with r_max = 1.5 times the aperture at the focus of a lens, 0.4 % with 12 times).
            num_planes (int): planes computed together (memory: num_planes x len(r) complex numbers).
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            Scalar_field_Z: field u(0, z). For m != 0 the field on the axis is 0.
        """
        from .scalar_fields_Z import Scalar_field_Z

        if kind not in ("RS", "spectrum"):
            raise ValueError(f"kind must be 'RS' or 'spectrum', not {kind!r}")
        if n is None:
            n = self.n_background
        z = np.atleast_1d(np.asarray(z, dtype=float))
        field = Scalar_field_Z(z, self.wavelength, n, self.info)
        if self.m != 0:
            field.u = np.zeros(z.shape, dtype=complex)
            return field
        h = self.hankel
        bk = get_backend(device)
        xp = bk.xp
        field.u = np.zeros(z.shape, dtype=complex)
        if kind == "spectrum":
            b = h.forward(bk.asarray(self.u), bk)
            weights = b / h.arrays(bk)[2]
            for i in range(0, len(z), num_planes):
                planes = h.propagator(self.wavelength, n, bk.asarray(z[i : i + num_planes]), bk)
                field.u[i : i + num_planes] = bk.to_numpy((2 / h.S) * (planes @ weights))
            return field
        k = 2 * np.pi * n / self.wavelength
        source = bk.asarray(h.weights * self.u * 2 * np.pi * k / (2j * np.pi))  # 1 / (i lambda) in the medium
        r = bk.asarray(self.r)
        for i in range(0, len(z), num_planes):
            zi = bk.asarray(z[i : i + num_planes, None])
            field.u[i : i + num_planes] = bk.to_numpy(_kernel_RS_R(xp, r[None, :] ** 2 + zi**2, zi, k) @ source)
        return field

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def RS(
        self,
        z: float,
        radii: NDArrayFloat | None = None,
        n: complex | None = None,
        num_angles: int | None = None,
        new_field: bool = False,
        device: str | None = None,
    ):
        """Rayleigh-Sommerfeld propagation to a plane z, at the radii given, as Scalar_field_XY.RS:

            u(rho, z) = 1 / (i lambda) int int u(r) exp(i m phi) exp(i k R) / R (z / R) (1 - 1 / (i k R)) r dr dphi,
            R = sqrt(r^2 + rho^2 - 2 r rho cos(phi) + z^2),

        with the quadrature weights of the Hankel transform in r and the trapezoidal rule in phi (exponentially
        precise for a periodic function). It is exact and it is not affected by the window (the field outside
        r_max is 0), but its cost is len(r) x len(radii) x num_angles: it is meant for a region of a few
        wavelengths, for example the focus of a lens. For the whole plane use PWD.

        Args:
            z (float): distance (larger than a few wavelengths).
            radii (numpy.array | None): radii where the field is computed. Defaults to None (the positions r).
            n (complex | None): refractive index. Defaults to None (n_background).
            num_angles (int | None): points of the integral in phi, in [0, pi]. Defaults to None: enough for the
                largest phase difference, 2 k r_max max(radii) / z.
            new_field (bool): if True (and radii is None), returns a Scalar_field_R; else the field at the radii.
            device (str | None): "cpu", "gpu" or "gpu:N"; None: the default device (diffractio.backend).

        Returns:
            numpy.array or Scalar_field_R: field at the radii.
        """
        if n is None:
            n = self.n_background
        k = 2 * np.pi * np.real(n) / self.wavelength
        rho = self.r if radii is None else np.atleast_1d(np.asarray(radii, dtype=float))
        h = self.hankel
        r = self.r[self.u != 0]
        source = (h.weights * self.u)[self.u != 0] * k / (2j * np.pi)  # 1 / (i lambda) in the medium
        if num_angles is None:
            num_angles = int(2 * k * r.max(initial=0) * rho.max(initial=0) / z) + 64
        phi = np.linspace(0, np.pi, num_angles)
        # trapezoidal rule on [0, 2 pi), using that the kernel is even in phi: cos(m phi)
        weights_phi = np.full(num_angles, 2 * np.pi / (2 * (num_angles - 1)))
        weights_phi[[0, -1]] /= 2
        weights_phi *= 2 * np.cos(self.m * phi)
        bk = get_backend(device)
        xp = bk.xp
        r, source, weights_phi, cos_phi = (bk.asarray(a) for a in (r, source, weights_phi, np.cos(phi)))
        result = xp.zeros(rho.shape, dtype=complex)
        r2, two_r = (r**2)[:, None], 2 * r[:, None]
        for i, rho_i in enumerate(rho):
            R2 = evaluate(
                "r2 + c - b * cos_phi", {"r2": r2, "c": rho_i**2 + z**2, "b": two_r * rho_i, "cos_phi": cos_phi}
            )
            result[i] = source @ (_kernel_RS_R(xp, R2, z, k) @ weights_phi)
        result = bk.to_numpy(result)
        if new_field and radii is None:
            return self._new(result)
        return result

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def encircled_energy(
        self, radii: NDArrayFloat | None = None, power: float | None = None, num_points: int = 2048
    ) -> tuple[NDArrayFloat, NDArrayFloat]:
        """Encircled energy: fraction of the power inside circles of radii given, as Scalar_field_XY.encircled_energy,
        2 pi int_0^radius abs(u)^2 r dr / power.

        The field is computed with field_at at num_points equidistant radii up to the largest radius, so the
        result is precise also for radii of a few positions of r.

        Args:
            radii (numpy.array or None): radii. None: 256 radii up to r_max.
            power (float or None): power of the whole beam, for instance the field before focusing. None: the
                power of this field.
            num_points (int): number of radii for the integral.

        Returns:
            radii (numpy.array), encircled energy (numpy.array): fraction of the power, in [0, 1].
        """
        if radii is None:
            radii = np.linspace(0, self.r_max, 256)
        radii = np.atleast_1d(np.asarray(radii, dtype=float))
        if power is None:
            power = self.power()
        rs = np.linspace(0, radii.max(), num_points)
        integrand = np.abs(self.field_at(rs)) ** 2 * rs
        cumulative = np.concatenate(([0], np.cumsum((integrand[1:] + integrand[:-1]) / 2 * np.diff(rs))))
        return radii, 2 * np.pi * np.interp(radii, rs, cumulative) / power

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def radius_encircled_energy(self, fractions: float | NDArrayFloat = 0.5, power: float | None = None):
        """Radius of the circle that encloses a fraction of the power, as Scalar_field_XY.radius_encircled_energy.

        Args:
            fractions (float or numpy.array): fractions of the power, in (0, 1).
            power (float or None): power of the whole beam. None: the power of this field.

        Returns:
            float or numpy.array: radii (nan if the fraction is not reached inside r_max).
        """
        radii, energy = self.encircled_energy(np.linspace(0, self.r_max, 4096), power)
        energy = np.maximum.accumulate(energy)
        values = np.interp(np.atleast_1d(fractions), energy, radii, right=np.nan)
        return float(values[0]) if np.ndim(fractions) == 0 else values

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def normalize(self, kind: str = "amplitude", new_field: bool = False):
        """Normalizes the field so that its maximum amplitude (or intensity) is 1. See Scalar_field_X.normalize."""
        return normalize_field(self, kind, new_field)

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def conjugate(self, new_field: bool = True):
        """Conjugates the field."""
        if new_field:
            field = self.duplicate()
            field.u = np.conj(self.u)
            return field
        self.u = np.conj(self.u)
        return None

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def get(self, kind: str):
        """Data of the field: 'intensity', 'phase' or 'field' (amplitude and phase). See Scalar_field_X.get."""
        return get_scalar(self, kind)

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def to_XY(self, x: NDArrayFloat, y: NDArrayFloat):
        """Scalar_field_XY with the field u(r) exp(i m phi), computed exactly with field_at.

        Args:
            x, y (numpy.array): positions of the Scalar_field_XY.

        Returns:
            Scalar_field_XY
        """
        from .scalar_fields_XY import Scalar_field_XY

        field = Scalar_field_XY(x, y, self.wavelength, self.n_background, self.info)
        R = np.sqrt(field.X**2 + field.Y**2)
        radii = np.linspace(0, R.max(), max(4 * len(self.r), 2048))
        values = self.field_at(radii)
        u = np.interp(R, radii, values.real) + 1j * np.interp(R, radii, values.imag)
        u[R > self.r_max] = 0
        field.u = u * np.exp(1j * self.m * np.arctan2(field.Y, field.X))
        return field

    @check_none("r", "u", raise_exception=bool_raise_exception)
    def draw(
        self,
        kind: str = "intensity",
        logarithm: float = 0.0,
        normalize: bool = False,
        cut_value: float | None = None,
        filename: str = "",
        mirror: bool = False,
    ):
        """Draws the field along r, as Scalar_field_X.draw.

        Args:
            kind (str): 'intensity', 'amplitude', 'phase' or 'field' (amplitude and phase).
            logarithm (float): If > 0, logarithmic scale with this number of decades (see log_scale).
            normalize (bool): If True, max(intensity) = 1.
            cut_value (float): If not None, cuts the maximum intensity to this value.
            mirror (bool): If True, draws also -r, as a cut of the field along x (phase + m pi at -r).
            filename (str): if not '' stores drawing in file.

        Returns:
            matplotlib.figure.Figure
        """
        if kind not in ("intensity", "amplitude", "phase", "field"):
            raise ValueError(f"kind must be 'intensity', 'amplitude', 'phase' or 'field', not {kind!r}")
        r, u = self.r, self.u
        if mirror:
            r = np.concatenate((-r[::-1], r))
            u = np.concatenate((u[::-1] * np.exp(1j * self.m * np.pi), u))
        amplitude = np.abs(u)
        phase = np.angle(u)
        phase[amplitude**2 < 0.001 * (amplitude**2).max()] = 0

        fig = plt.figure()
        if kind == "field":
            ax1 = fig.add_subplot(211)
            ax1.plot(r, normalize_draw(amplitude, logarithm, normalize, cut_value), "k")
            ax1.set_ylabel("amplitude")
            ax1.set_ylim(bottom=0)
            ax2 = fig.add_subplot(212, sharex=ax1)
            ax2.plot(r, phase, "k")
            ax2.set_ylabel("phase (rad)")
            ax2.set_ylim(-np.pi, np.pi)
            ax2.set_xlabel(r"$r\,(\mu m)$")
            ax1.set_xlim(r[0], r[-1])
        else:
            ax = fig.add_subplot(111)
            if kind == "phase":
                ax.plot(r, phase, "k")
                ax.set_ylim(-np.pi, np.pi)
            else:
                y = amplitude**2 if kind == "intensity" else amplitude
                ax.plot(r, normalize_draw(y, logarithm, normalize, cut_value), "k")
                ax.set_ylim(bottom=0)
            ax.set_xlim(r[0], r[-1])
            ax.set_xlabel(r"$r\,(\mu m)$")
            ax.set_ylabel(kind)
        if filename != "":
            fig.savefig(filename, dpi=100, bbox_inches="tight", pad_inches=0.1)
        return fig
