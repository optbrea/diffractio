# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        utils_rays.py
# Purpose:     Rays from the vector fields, for geometrical methods
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2026
# Licence:     GPLv3
# ----------------------------------------------------------------------

"""
Rays from a plane z of a vector field (Vector_field_XZ.to_rays and Vector_field_XYZ.to_rays), to continue the
propagation with geometrical methods (ray tracing, GTD, UTD).

Each ray has position, direction (that of the time averaged Poynting vector), power, irradiance, polarization with
phase (Jones vector in the axes of the ray) and curvature of the wavefront. There is one ray at each point, so the
light has to be locally a plane wave: Rays.spread measures it.

Accuracy: the difference with the wave is inversely proportional to the Fresnel number of the beam, a**2 /
(wavelength R), with a its half-width and R the radius of curvature: about 1.5 % for 9. With circular light the
Poynting vector has a part due to the spin, which turns the rays about wavelength / width (0.3 degrees for a Gaussian
beam of width 28 um and wavelength 0.6 um); it does not appear with linear light.

The class in this module is Rays:

    * Data: ``save_data``, ``load``, ``to_table``, ``E``, ``phase``, ``area``
    * Propagation: ``propagate``
    * Drawing: ``draw``
"""

import warnings
from dataclasses import dataclass, fields, replace

from scipy.constants import c, epsilon_0, mu_0

from .__init__ import np, plt
from .utils_typing import NDArrayComplex, NDArrayFloat

Z0 = np.sqrt(mu_0 / epsilon_0)  # impedance of free space
SPREAD_WARNING = np.deg2rad(15)  # above this angle, the light is not locally a plane wave


@dataclass
class Rays:
    """Rays at a plane z, in a homogeneous medium. N rays.

    Attributes:
        position (N, 3): x, y, z (um). In XZ, y = 0.
        direction (N, 3): unit vectors.
        power (N,): power carried by each ray: flux along z, irradiance x um (XZ) or irradiance x um**2 (XYZ).
        irradiance (N,): modulus of the time averaged Poynting vector.
        jones (N, 2): complex amplitudes of E along the axes e1 and e2 of the ray (see axes), with the phase.
        curvature (N, 2, 2): curvature matrix of the wavefront in the axes e1, e2 (1/um): positive if the light
            diverges. Its eigenvalues are the inverse of the principal radii of curvature.
        spread (N,): angle (radians) of the spread of directions around the ray: 0 for a plane wave.
        n (N,): refractive index of the medium.
        wavelength (float): wavelength in vacuum (um).
    """

    position: NDArrayFloat
    direction: NDArrayFloat
    power: NDArrayFloat
    irradiance: NDArrayFloat
    jones: NDArrayComplex
    curvature: NDArrayFloat
    spread: NDArrayFloat
    n: NDArrayFloat
    wavelength: float

    def __len__(self):
        return len(self.position)

    def __str__(self):
        return (
            f"Rays: {len(self)} rays, wavelength = {self.wavelength} um, power = {self.power.sum():.4g}, "
            f"maximum spread = {np.rad2deg(self.spread.max()):.1f} degrees"
        )

    def axes(self) -> tuple[NDArrayFloat, NDArrayFloat]:
        """Axes e1, e2 (N, 3) of the Jones vectors, perpendicular to the rays; (e1, e2, direction) is right-handed.

        They are the axes x and y after the rotation that takes z to the direction of the ray, so that for paraxial
        light the Jones vectors are the usual ones (Ex, Ey).
        """
        return ray_axes(self.direction)

    def E(self) -> NDArrayComplex:
        """Electric field (N, 3) of the rays, Ex, Ey, Ez."""
        e1, e2 = self.axes()
        return self.jones[:, :1] * e1 + self.jones[:, 1:] * e2

    @property
    def phase(self) -> NDArrayFloat:
        """Phase (radians) of the component, e1 or e2, with more light in the whole set of rays."""
        component = np.argmax((np.abs(self.jones) ** 2).sum(axis=0))
        return np.angle(self.jones[:, component])

    @property
    def area(self) -> NDArrayFloat:
        """Length (XZ, um) or area (XYZ, um**2) of the plane z that each ray represents."""
        return self.power / (self.irradiance * self.direction[:, 2])

    def propagate(self, z: float):
        """Rays at the plane z, in the same homogeneous medium (without edges or surfaces).

        The phase grows with the optical path, and the amplitude changes with the curvature of the wavefront,
        1 / sqrt((1 + s / R1)(1 + s / R2)). When the ray crosses a caustic (or a focal line) its phase changes -90
        degrees. At the caustic itself the amplitude is infinite: geometrical optics is not valid there.

        Args:
            z (float): position of the new plane (um).

        Returns:
            Rays
        """
        s = (z - self.position[:, 2]) / self.direction[:, 2]
        curvatures, axes = np.linalg.eigh(self.curvature)
        factors = 1 + s[:, None] * curvatures
        with np.errstate(divide="ignore", invalid="ignore"):
            amplitude = 1 / np.prod(np.sqrt(factors.astype(complex)), axis=1)
            new_curvatures = curvatures / factors
        phase = 2 * np.pi / self.wavelength * self.n * s
        return replace(
            self,
            position=self.position + s[:, None] * self.direction,
            irradiance=self.irradiance * np.abs(amplitude) ** 2,
            jones=self.jones * (amplitude * np.exp(1j * phase))[:, None],
            curvature=np.einsum("nij,nj,nkj->nik", axes, new_curvatures, axes),
        )

    def to_table(self) -> tuple[list[str], NDArrayFloat]:
        """Names of the columns and table (N, 18) with all the data of the rays, real numbers."""
        q = self.curvature
        columns = {
            **{name: self.position[:, i] for i, name in enumerate(("x", "y", "z"))},
            **{name: self.direction[:, i] for i, name in enumerate(("dx", "dy", "dz"))},
            "power": self.power,
            "irradiance": self.irradiance,
            "J1_real": self.jones[:, 0].real,
            "J1_imag": self.jones[:, 0].imag,
            "J2_real": self.jones[:, 1].real,
            "J2_imag": self.jones[:, 1].imag,
            "q11": q[:, 0, 0],
            "q12": q[:, 0, 1],
            "q22": q[:, 1, 1],
            "spread": self.spread,
            "n": self.n,
            "wavelength": np.full(len(self), self.wavelength),
        }
        return list(columns), np.column_stack(list(columns.values()))

    def save_data(self, filename: str) -> str:
        """Saves the rays in a .npz file (load it with Rays.load) or in a .csv file, to use it in other programs."""
        if filename.endswith(".npz"):
            np.savez_compressed(filename, **{f.name: getattr(self, f.name) for f in fields(self)})
        elif filename.endswith(".csv"):
            names, table = self.to_table()
            np.savetxt(filename, table, delimiter=",", header=",".join(names), comments="", fmt="%.12g")
        else:
            raise ValueError(f"Rays.save_data: the extension must be .npz or .csv, not {filename!r}")
        return filename

    @classmethod
    def load(cls, filename: str):
        """Rays from a .npz file saved with save_data."""
        with np.load(filename) as data:
            values = {f.name: data[f.name] for f in fields(cls)}
        values["wavelength"] = float(values["wavelength"])
        return cls(**values)

    def draw(self, length: float | None = None, ax=None, **kwargs):
        """Draws the rays in the plane XZ (projection, if they are of XYZ).

        Args:
            length (float | None): length along z of the drawing (um); negative: backwards. None: the width of the
                set of rays.
            ax: axes of matplotlib. None: new figure.
            **kwargs: options of plt.plot.

        Returns:
            ax
        """
        if ax is None:
            _, ax = plt.subplots()
        if length is None:
            length = np.ptp(self.position[:, 0])
        end = self.position + self.direction * (length / self.direction[:, 2])[:, None]
        options = {"color": "r", "lw": 0.5} | kwargs
        ax.plot(np.stack((self.position[:, 2], end[:, 2])), np.stack((self.position[:, 0], end[:, 0])), **options)
        ax.set_xlabel(r"z ($\mu$m)")
        ax.set_ylabel(r"x ($\mu$m)")
        return ax


def ray_axes(direction: NDArrayFloat) -> tuple[NDArrayFloat, NDArrayFloat]:
    """Axes x and y after the rotation that takes z to each direction (..., 3), with dz > 0."""
    dx, dy, dz = np.moveaxis(direction, -1, 0)
    e1 = np.stack((1 - dx**2 / (1 + dz), -dx * dy / (1 + dz), -dx), axis=-1)
    e2 = np.stack((-dx * dy / (1 + dz), 1 - dy**2 / (1 + dz), -dy), axis=-1)
    return e1, e2


def _ray_pixels(Sz, num_rays, seeds: str):
    """Internal: pixels (iy, ix) of the rays and power / (area of a pixel) of each one, from the flux Sz (y, x)."""
    num_y, num_x = Sz.shape
    lit = Sz > 1e-3 * Sz.max()
    if np.ndim(num_rays) == 0:  # in XYZ, about the square root in each axis
        num_rays = (num_rays, 1) if num_y == 1 else (max(1, round(np.sqrt(num_rays))),) * 2
    rays_x, rays_y = (int(num) for num in num_rays)

    if seeds == "uniform":
        ix, iy = (
            np.unique(np.linspace(0, len(axis) - 1, 2 * min(num, len(axis)) + 1).round().astype(int)[1::2])
            for num, axis in ((rays_x, Sz[0]), (rays_y, Sz[:, 0]))
        )
        iy, ix = (index.ravel() for index in np.meshgrid(iy, ix, indexing="ij"))
        area = Sz.size / len(ix)
        keep = lit[iy, ix]
        return iy[keep], ix[keep], (Sz[iy, ix] * area)[keep]
    if seeds != "power":
        raise ValueError(f"to_rays: seeds must be 'power' or 'uniform', not {seeds!r}")

    # the same power in each ray: strips in y with the same power, and in each one intervals in x with the same power
    flux = np.where(lit, Sz, 0)

    def middle(weights, num):  # pixels in the middle of num intervals with the same sum of weights
        cumulative = np.cumsum(weights)
        return np.searchsorted(cumulative, (np.arange(num) + 0.5) / num * cumulative[-1])

    strips = (np.cumsum(flux.sum(axis=1)) - flux.sum(axis=1) / 2) / flux.sum() * rays_y  # strip of each row
    strips = np.minimum(strips.astype(int), rays_y - 1)
    pixels, powers = [], []
    for strip in np.unique(strips):
        rows = np.flatnonzero(strips == strip)
        power = flux[rows].sum()
        if power == 0:
            continue
        row = rows[middle(flux[rows].sum(axis=1), 1)[0]]
        columns, repeated = np.unique(middle(flux[rows].sum(axis=0), rays_x), return_counts=True)
        good = lit[row, columns]
        if not good.any():
            continue
        pixels.append(np.stack((np.full(good.sum(), row), columns[good])))
        powers.append(repeated[good] * power / repeated[good].sum())  # rays in the same pixel are only one
    iy, ix = np.concatenate(pixels, axis=1)
    return iy, ix, np.concatenate(powers)


def _local_fit(S, energy, iy, ix, steps, window: float):
    """Internal: velocity of the energy S / u around each pixel, as a linear function of the position.

    Weighted least squares, with weights u x Gaussian of standard deviation window. With interference, S and u are
    those of the sum of the waves; and, unlike the local average of S, it has no bias towards the bright side when
    the intensity changes in the window.

    Returns:
        velocity (N, 3) at the pixels, and its derivatives (N, 3, 2) in x and y.
    """
    dy, dx = steps
    num_y, num_x = energy.shape
    half_x = max(1, int(np.ceil(3 * window / dx)))
    half_y = 0 if num_y == 1 else max(1, int(np.ceil(3 * window / dy)))
    offset_x, offset_y = np.arange(-half_x, half_x + 1), np.arange(-half_y, half_y + 1)
    sigma_x = max(window, 0.5 * dx)  # at least, the neighbouring pixels
    sigma_y = max(window, 0.5 * dy)
    gauss_x, gauss_y = np.exp(-0.5 * (offset_x * dx / sigma_x) ** 2), np.exp(-0.5 * (offset_y * dy / sigma_y) ** 2)

    velocity, gradient = np.zeros((len(ix), 3)), np.zeros((len(ix), 3, 2))
    for i, (row, column) in enumerate(zip(iy, ix)):
        in_y = (row + offset_y >= 0) & (row + offset_y < num_y)
        in_x = (column + offset_x >= 0) & (column + offset_x < num_x)
        rows, columns = row + offset_y[in_y], column + offset_x[in_x]
        patch = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
        weight = gauss_y[in_y][:, None] * gauss_x[in_x]
        u, flow = energy[patch] * weight, S[(slice(None), *patch)] * weight
        X, Y = offset_x[in_x] / half_x, offset_y[in_y][:, None] / max(half_y, 1)  # dimensionless
        basis = [np.ones_like(u), X * np.ones_like(u)] + ([Y * np.ones_like(u)] if half_y else [])
        matrix = np.array([[np.sum(u * p * q) for q in basis] for p in basis])
        coefs = np.linalg.lstsq(matrix, np.array([[np.sum(f * p) for f in flow] for p in basis]), rcond=1e-12)[0]
        velocity[i] = coefs[0]
        gradient[i, :, 0] = coefs[1] / (half_x * dx)
        if half_y:
            gradient[i, :, 1] = coefs[2] / (half_y * dy)
    return velocity, gradient


def rays_from_plane(
    E, H, n, x, y, z: float, wavelength: float, num_rays=100, seeds: str = "power", window: float | None = None
) -> Rays:
    """Rays from the electric and magnetic fields at a plane z (see Vector_field_XYZ.to_rays).

    Args:
        E, H (tuple): (Ex, Ey, Ez) and (Hx, Hy, Hz) at the plane, arrays (len(x),) or (len(y), len(x)).
        n (np.array): refractive index at the plane.
        x (np.array): positions x.
        y (np.array | None): positions y. None: XZ.
        z (float): position of the plane.
        wavelength (float): wavelength in vacuum.
        num_rays, seeds, window: see to_rays.

    Returns:
        Rays
    """
    has_y = y is not None
    shape = (len(y), len(x)) if has_y else (1, len(x))
    E = np.stack([np.reshape(e, shape) for e in E])
    H = np.stack([np.reshape(h, shape) for h in H])
    n = np.real(np.reshape(n, shape))
    dx = x[1] - x[0]
    dy = y[1] - y[0] if has_y else 1.0

    S = 0.5 * np.real(np.cross(E, np.conj(H), axis=0))
    energy = 0.25 * (epsilon_0 * n**2 * np.abs(E) ** 2 + mu_0 * np.abs(H) ** 2).sum(axis=0)
    if not np.any(S[2] > 0):
        raise ValueError(f"to_rays: there is no energy flow towards +z at z = {z} um")

    window = 2 * wavelength if window is None else window
    iy, ix, power = _ray_pixels(np.where(S[2] > 0, S[2], 0), num_rays, seeds)
    velocity, gradient = _local_fit(S, energy, iy, ix, (dy, dx), window)
    modulus = np.linalg.norm(velocity, axis=1)
    forward = velocity[:, 2] > 0.01 * modulus  # the local mean may go backwards where the field is weak
    if not forward.any():
        raise ValueError(f"to_rays: there is no energy flow towards +z at z = {z} um")
    iy, ix, power, velocity, gradient, modulus = (v[forward] for v in (iy, ix, power, velocity, gradient, modulus))
    d = velocity / modulus[:, None]
    e1, e2 = ray_axes(d)
    spread = np.arccos(np.clip(n[iy, ix] * modulus / c, 0, 1))
    E_rays = E[:, iy, ix].T
    jones = np.stack(((E_rays * e1).sum(axis=1), (E_rays * e2).sum(axis=1)), axis=1)

    # derivatives of the direction in the plane, D[:, i, j] = d direction_i / d x_j, and along z from
    # (d . grad) d = 0 (straight rays)
    D = np.zeros((len(ix), 3, 3))
    D[:, :, :2] = (gradient - d[:, :, None] * np.einsum("ni,nij->nj", d, gradient)[:, None, :]) / modulus[:, None, None]
    D[:, :, 2] = -(D[:, :, 0] * d[:, :1] + D[:, :, 1] * d[:, 1:2]) / d[:, 2:]
    e = np.stack((e1, e2), axis=1)
    curvature = np.einsum("nai,nij,nbj->nab", e, D, e)
    curvature = 0.5 * (curvature + curvature.transpose(0, 2, 1))

    rays = Rays(
        position=np.column_stack((x[ix], y[iy] if has_y else np.zeros(len(ix)), np.full(len(ix), float(z)))),
        direction=d,
        power=power * dx * dy,
        irradiance=np.sqrt((S[:, iy, ix] ** 2).sum(axis=0)),
        jones=jones,
        curvature=curvature,
        spread=spread,
        n=n[iy, ix],
        wavelength=float(wavelength),
    )
    wide = rays.spread > SPREAD_WARNING
    if wide.any():
        warnings.warn(
            f"to_rays: {wide.mean():.0%} of the rays at z = {z:.4g} um have a spread of directions larger than "
            f"{np.rad2deg(SPREAD_WARNING):.0f} degrees: several waves cross there (interference, a focus, the border "
            "of a shadow...), and one ray at each point does not describe the field. Use another plane, or discard "
            "the rays with a large Rays.spread",
            stacklevel=3,
        )
    return rays
