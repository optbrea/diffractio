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
Rays from a plane z of a vector field (to_rays of Vector_field_XZ, Vector_field_XYZ and Vector_field_XY), to continue
the propagation with geometrical methods (ray tracing, GTD, UTD), and the field of the rays at another plane
(Rays.to_field), to continue with wave methods.

Each ray has position, direction (that of the time averaged Poynting vector), power, irradiance, polarization with
phase (Jones vector in the axes of the ray) and curvature of the wavefront. There is one ray at each point, so the
light has to be locally a plane wave: Rays.spread measures it.

Accuracy: the difference with the wave is inversely proportional to the Fresnel number of the beam, a**2 /
(wavelength R), with a its half-width and R the radius of curvature: about 1.5 % for 9. With circular light the
Poynting vector has a part due to the spin, which turns the rays about wavelength / width (0.3 degrees for a Gaussian
beam of width 28 um and wavelength 0.6 um); it does not appear with linear light.

The classes in this module are Rays:

    * Data: ``save_data``, ``load``, ``to_table``, ``E``, ``H``, ``phase``, ``area``, ``rays[mask]``
    * Propagation: ``propagate``, ``refract``, ``reflect``
    * Field: ``to_field``
    * Drawing: ``draw``

and the surfaces for refract and reflect: Plane, Sphere and Cylinder (a circle in the frame XZ). Example, a lens:

    front, back = Sphere.from_vertex((0, 0, 100), 80), Sphere.from_vertex((0, 0, 110), -80)
    rays = E.to_rays().refract(front, 1.5).refract(back, 1.0)
    E_out = rays.to_field(x, y, z=120)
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
            For rays that travel towards -z, see ray_axes.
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

    def __getitem__(self, index):
        """Some of the rays: rays[mask], rays[10:20]. E.g. rays[np.hypot(*rays.position[:, :2].T) < radius]."""
        index = np.arange(len(self))[index]
        index = np.atleast_1d(index)
        return replace(self, **{f.name: getattr(self, f.name)[index] for f in fields(self) if f.name != "wavelength"})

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

    def H(self) -> NDArrayComplex:
        """Magnetic field (N, 3) of the rays, Hx, Hy, Hz: that of a plane wave, n d x E / Z0."""
        return self.n[:, None] / Z0 * np.cross(self.direction, self.E())

    @property
    def phase(self) -> NDArrayFloat:
        """Phase (radians) of the component, e1 or e2, with more light in the whole set of rays."""
        component = np.argmax((np.abs(self.jones) ** 2).sum(axis=0))
        return np.angle(self.jones[:, component])

    @property
    def area(self) -> NDArrayFloat:
        """Length (XZ, um) or area (XYZ, um**2) of the plane z that each ray represents."""
        return self.power / (self.irradiance * np.abs(self.direction[:, 2]))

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
        return self._advance((z - self.position[:, 2]) / self.direction[:, 2])

    def _advance(self, s: NDArrayFloat):
        """Internal: rays after a length s (N,) along each one, in the same medium. See propagate."""
        curvatures, axes = np.linalg.eigh(self.curvature)
        factors = 1 + s[:, None] * curvatures
        with np.errstate(divide="ignore", invalid="ignore"):
            amplitude = 1 / np.prod(np.sqrt(factors.astype(complex)), axis=1)
            new_curvatures = curvatures / factors
        amplitude = np.where(s < 0, amplitude.conj(), amplitude)  # backwards, the change of phase is undone
        phase = 2 * np.pi / self.wavelength * self.n * s
        return replace(
            self,
            position=self.position + s[:, None] * self.direction,
            irradiance=self.irradiance * np.abs(amplitude) ** 2,
            jones=self.jones * (amplitude * np.exp(1j * phase))[:, None],
            curvature=np.einsum("nij,nj,nkj->nik", axes, new_curvatures, axes),
        )

    def refract(self, surface, n: float):
        """Rays transmitted by a surface into a medium of refractive index n.

        Each ray travels to the surface in its medium, and there its direction is given by the Snell law, its Jones
        vector by the Fresnel coefficients (TE and TM), and the curvature of its wavefront by that of the surface, so
        the phase, the amplitude and the aberrations of the lens are included. The rays that do not reach the surface,
        and those with total internal reflection, are removed.

        Args:
            surface (Plane, Sphere or Cylinder): surface.
            n (float): refractive index of the medium after the surface, without absorption.

        Returns:
            Rays: at the surface, each one with its own z. Use propagate(z) for a plane.
        """
        if np.imag(n) != 0:
            raise ValueError("refract: the rays only travel in media without absorption (real refractive index)")
        return self._interact(surface, float(np.real(n)), reflected=False)

    def reflect(self, surface, n: complex):
        """Rays reflected by a surface, with a medium of refractive index n behind it. As refract.

        Args:
            surface (Plane, Sphere or Cylinder): surface.
            n (float, complex): refractive index of the medium behind the surface, complex in a metal. np.inf: perfect
                mirror.

        Returns:
            Rays: at the surface, each one with its own z. If they travel towards -z, propagate(z) needs a smaller z.
        """
        return self._interact(surface, n, reflected=True)

    def _interact(self, surface, n2, reflected: bool):
        """Internal: refract and reflect."""
        s = surface.distance(self.position, self.direction)
        hits = np.isfinite(s)
        if not hits.any():
            raise ValueError(f"no ray reaches the surface {surface}")
        rays = self[hits]._advance(s[hits])
        d, n1 = rays.direction, rays.n
        normal, shape = surface.normal_and_curvature(rays.position)
        cos_i = (normal * d).sum(axis=1)
        side = np.where(cos_i < 0, -1.0, 1.0)  # the normal, towards the second medium
        normal, shape, cos_i = normal * side[:, None], shape * side[:, None, None], np.abs(cos_i)

        # Fresnel coefficients, with s perpendicular to the plane of incidence and p = s x d in each wave
        if np.isinf(np.abs(n2)):
            cos_t, r_s, r_p = np.ones_like(cos_i), -np.ones_like(cos_i), np.ones_like(cos_i)
        else:
            cos_t = np.sqrt((1 - (n1 / n2) ** 2 * (1 - cos_i**2)).astype(complex))
            cos_t = np.where(cos_t.imag * np.real(n2) + cos_t.real * np.imag(n2) < 0, -cos_t, cos_t)  # it decays
            r_s = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
            r_p = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t)
        if reflected:
            keep = cos_i > 1e-6
            c_s, c_p, n_out, cos_out = r_s, r_p, n1, -cos_i
            d_out = d - 2 * cos_i[:, None] * normal
        else:
            keep = (cos_i > 1e-6) & (np.abs(cos_t.imag) < 1e-12) & (cos_t.real > 1e-6)
            if not keep.any():
                raise ValueError(f"total internal reflection of all the rays at the surface {surface}")
            c_s, c_p, n_out, cos_out = 1 + r_s, (1 + r_p) * n1 / n2, np.full(len(rays), n2), cos_t.real
            d_out = (n1 / n2)[:, None] * d + (cos_out - n1 / n2 * cos_i)[:, None] * normal

        s_axis = np.cross(normal, d)
        sin_i = np.linalg.norm(s_axis, axis=1)
        any_axis = rays.axes()[1]  # normal incidence: any axis of the surface
        any_axis = any_axis - (any_axis * normal).sum(axis=1)[:, None] * normal
        s_axis = np.where((sin_i > 1e-9)[:, None], s_axis / np.maximum(sin_i, 1e-9)[:, None], any_axis)
        s_axis /= np.linalg.norm(s_axis, axis=1)[:, None]
        E = rays.E()
        E_s = (E * s_axis).sum(axis=1)
        E_p = (E * np.cross(s_axis, d)).sum(axis=1)
        E_out = (c_s * E_s)[:, None] * s_axis + (c_p * E_p)[:, None] * np.cross(s_axis, d_out)

        # Curvature: the phases of the two waves are equal at the surface up to second order. With the matrices in the
        # plane tangent to the surface: n_out Q_out = n1 Q1 + (n_out cos_out - n1 cos_i) K
        tangent = np.stack((s_axis, np.cross(normal, s_axis)), axis=1)

        def to_tangent(direction):  # transverse components, in the axes of the ray, of the tangent vectors
            return np.einsum("nai,nbi->nab", np.stack(ray_axes(direction), axis=1), tangent)

        with np.errstate(divide="ignore", invalid="ignore"):
            A = to_tangent(d)
            matrix = np.einsum("n,nca,ncd,ndb->nab", n1, A, rays.curvature, A)
            matrix += np.einsum("n,nai,nij,nbj->nab", n_out * cos_out - n1 * cos_i, tangent, shape, tangent)
            matrix /= n_out[:, None, None]
        A = np.where(keep[:, None, None], to_tangent(d_out), np.eye(2))
        inverse = np.linalg.inv(A)
        curvature = np.einsum("nca,ncd,ndb->nab", inverse, matrix, inverse)

        ratio = (np.abs(E_out) ** 2).sum(axis=1) / (np.abs(E) ** 2).sum(axis=1) * n_out / n1
        e1, e2 = ray_axes(d_out)
        return replace(
            rays,
            direction=d_out,
            power=rays.power * ratio * np.abs(cos_out) / cos_i,
            irradiance=rays.irradiance * ratio,
            jones=np.stack(((E_out * e1).sum(axis=1), (E_out * e2).sum(axis=1)), axis=1),
            curvature=curvature,
            spread=np.minimum(rays.spread * n1 * cos_i / (n_out * np.maximum(np.abs(cos_out), 1e-6)), np.pi),
            n=n_out.astype(float),
        )[keep]

    def to_field(self, x: NDArrayFloat, y: NDArrayFloat | None = None, z: float | None = None):
        """Electric and magnetic fields of the rays at a plane z: the inverse of to_rays, to continue with a wave
        method (FPWPM, VRS...), e.g. near a focus or after a border.

        Around each ray the wave has the phase given by its direction and its curvature. At each point, the waves of
        the nearest rays, without the difference of phase, are interpolated (local fit of second degree). The field is
        zero at the points outside the area that the rays represent: with to_rays(seeds="uniform") it reaches the weak
        light around the beam, where seeds="power" puts few rays. At each point there has to be only one wave: a
        warning is given when the rays cross (after a caustic of an aberrated lens) or when they are too separated.
        With several sets of rays (reflected by two surfaces...), add their fields.

        Args:
            x (np.array): positions x of the field, with a step smaller than half a wavelength / sin(angle).
            y (np.array | None): positions y. None: the rays are of XZ.
            z (float | None): position of the plane. None: that of the rays, which has to be the same for all.

        Returns:
            Vector_field_XY, or Vector_field_X if y is None, with E and H.
        """
        from scipy.spatial import cKDTree

        if z is None:
            z = self.position[0, 2]
            if np.ptp(self.position[:, 2]) > 1e-6 * self.wavelength:
                raise ValueError("to_field: the rays are not in the same plane, z is needed")
        if np.ptp(self.n) > 1e-9:
            raise ValueError("to_field: the rays are in different media")
        rays = self.propagate(z)
        rays = rays[np.isfinite(rays.irradiance) & np.isfinite(rays.jones).all(axis=1)]
        x = np.asarray(x, dtype=float)
        n, k = float(rays.n[0]), 2 * np.pi / rays.wavelength * rays.n[0]
        num_axes = 1 if y is None else 2
        if y is None:
            points = x[:, None]
            cell, num_neighbours, beside = 0.5 * rays.area, 5, 2
        else:
            y = np.asarray(y, dtype=float)
            points = np.column_stack([a.ravel() for a in np.meshgrid(x, y)])
            cell, num_neighbours, beside = np.sqrt(rays.area), 16, 6
        for i, axis in enumerate((x, y)[:num_axes]):
            if len(axis) > 1 and np.max(np.abs(rays.direction[:, i])) * k * (axis[1] - axis[0]) > np.pi:
                warnings.warn(
                    f"to_field: the step of {'xy'[i]} is too large for the angles of the rays: it has to be smaller than "
                    f"{np.pi / k / np.max(np.abs(rays.direction[:, i])):.3g} um",
                    stacklevel=2,
                )

        num_neighbours = min(num_neighbours, len(rays))
        e = np.stack(rays.axes(), axis=1)
        waves = np.concatenate((rays.E(), rays.H() * Z0), axis=1)
        tree = cKDTree(rays.position[:, :num_axes])
        if len(rays) > beside:  # also as far as its neighbours: the rays are not in the middle of their areas
            cell = np.maximum(cell, 0.75 * tree.query(tree.data, k=beside + 1)[0][:, -1])
        result = np.zeros((len(points), 6), dtype=complex)
        energy = residue = 0.0
        for start in range(0, len(points), 100_000):
            block = points[start : start + 100_000]
            distance, near = tree.query(block, k=num_neighbours, workers=-1)
            distance, near = distance.reshape(len(block), -1), near.reshape(len(block), -1)
            lit = np.flatnonzero((distance <= 1.001 * cell[near]).any(axis=1))
            if lit.size == 0:
                continue
            distance, near = distance[lit], near[lit]
            shift = block[lit][:, None, :] - rays.position[near][..., :num_axes]
            along = np.einsum("mji,mji->mj", shift, rays.direction[near][..., :num_axes])
            across = np.einsum("mji,mjai->mja", shift, e[near][..., :num_axes])
            bent = np.einsum("mjab,mjb->mja", rays.curvature[near], across)
            phase = along + 0.5 * ((across * bent).sum(axis=-1) - along * (bent**2).sum(axis=-1))
            local = waves[near] * np.exp(1j * k * phase)[..., None]

            size = 1.01 * distance.max(axis=1, keepdims=True) + 1e-12
            weight = (1 - (distance / size) ** 2) ** 2
            u = shift / size[..., None]
            squares = [u[..., i] * u[..., j] for i in range(num_axes) for j in range(i, num_axes)]
            basis = np.stack([np.ones(near.shape), *(u[..., i] for i in range(num_axes)), *squares], axis=-1)
            num_terms = basis.shape[-1]
            matrix = np.einsum("mj,mja,mjb->mab", weight, basis, basis)
            matrix[:, range(1, num_terms), range(1, num_terms)] += 1e-3 * weight.sum(axis=1)[:, None]
            coefs = np.linalg.solve(matrix, np.einsum("mj,mja,mjc->mac", weight, basis, local))
            result[start + lit] = coefs[:, 0]

            weight = weight / weight.sum(axis=1, keepdims=True)
            energy += np.einsum("mj,mjc->", weight, np.abs(local) ** 2)
            residue += np.einsum("mj,mjc->", weight, np.abs(local - np.einsum("mja,mac->mjc", basis, coefs)) ** 2)
        if residue > 0.025 * energy:  # with less, the error of the field is about 10 % or lower
            warnings.warn(
                f"to_field: the waves of the neighbouring rays do not agree at z = {z:.4g} um: the rays cross there, or "
                "they are too separated. Use another plane, or more rays",
                stacklevel=2,
            )

        if y is None:
            from .vector_fields_X import Vector_field_X

            field, shape = Vector_field_X(x, rays.wavelength, n), x.shape
        else:
            from .vector_fields_XY import Vector_field_XY

            field, shape = Vector_field_XY(x, y, rays.wavelength, n), (len(y), len(x))
            field.n = np.full(shape, n, dtype=complex)
        for i, name in enumerate(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")):
            setattr(field, name, result[:, i].reshape(shape) / (1 if i < 3 else Z0))
        return field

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
            length (float, np.array or None): length along z of the drawing (um), in the direction of each ray;
                negative: backwards. None: the width of the set of rays.
            ax: axes of matplotlib. None: new figure.
            **kwargs: options of plt.plot.

        Returns:
            ax
        """
        if ax is None:
            _, ax = plt.subplots()
        if length is None:
            length = np.ptp(self.position[:, 0])
        end = self.position + self.direction * (length / np.abs(self.direction[:, 2]))[:, None]
        options = {"color": "r", "lw": 0.5} | kwargs
        ax.plot(np.stack((self.position[:, 2], end[:, 2])), np.stack((self.position[:, 0], end[:, 0])), **options)
        ax.set_xlabel(r"z ($\mu$m)")
        ax.set_ylabel(r"x ($\mu$m)")
        return ax


def ray_axes(direction: NDArrayFloat) -> tuple[NDArrayFloat, NDArrayFloat]:
    """Axes e1, e2 of the Jones vectors for each direction (..., 3): the axes x and y after the rotation that takes z to
    the direction. If the light travels towards -z (dz < 0), the axes x and -y after the rotation that takes -z to it.
    (e1, e2, direction) is right-handed."""
    sign = np.where(direction[..., 2] < 0, -1.0, 1.0)
    dx, dy, dz = np.moveaxis(direction, -1, 0) * sign
    e1 = np.stack((1 - dx**2 / (1 + dz), -dx * dy / (1 + dz), -dx), axis=-1)
    e2 = np.stack((-dx * dy / (1 + dz), 1 - dy**2 / (1 + dz), -dy), axis=-1)
    return e1, e2 * sign[..., None]


@dataclass
class Plane:
    """Plane surface for Rays.refract and Rays.reflect.

    Args:
        point (x, y, z): point of the plane (um).
        normal (nx, ny, nz): vector perpendicular to it, with any length. Defaults to z.
    """

    point: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def distance(self, position, direction):
        """Length along each ray to the surface; nan if it does not reach it."""
        normal = np.asarray(self.normal) / np.linalg.norm(self.normal)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (np.asarray(self.point) - position) @ normal / (direction @ normal)
        return np.where(np.isfinite(s) & (s > -1e-6), s, np.nan)

    def normal_and_curvature(self, position):
        """Unit normal (N, 3) and its derivatives (N, 3, 3), at points of the surface."""
        normal = np.asarray(self.normal) / np.linalg.norm(self.normal)
        return np.tile(normal, (len(position), 1)), np.zeros((len(position), 3, 3))


@dataclass
class Sphere:
    """Spherical surface for Rays.refract and Rays.reflect.

    Args:
        center (x, y, z): center (um).
        radius (float): radius (um).
        side (str | None): None: the whole sphere, and the rays stop at its first point. 'front' or 'back': only the
            half with z lower or higher than the center, for the surfaces of a lens. See from_vertex.
    """

    center: tuple[float, float, float]
    radius: float
    side: str | None = None

    _axes = np.array([1.0, 1.0, 1.0])  # not a field: directions where the surface is curved

    def __post_init__(self):
        if self.side not in (None, "front", "back"):
            raise ValueError(f"side must be None, 'front' or 'back', not {self.side!r}")
        if not self.radius > 0:
            raise ValueError("radius must be positive: see from_vertex for the radii with sign")

    @classmethod
    def from_vertex(cls, vertex: tuple[float, float, float], radius: float):
        """Surface of a lens, from its vertex (x, y, z) and its radius with sign: positive if the center is after the
        vertex (z higher)."""
        x, y, z = vertex
        return cls((x, y, z + radius), abs(radius), "front" if radius > 0 else "back")

    def distance(self, position, direction):
        """Length along each ray to the surface; nan if it does not reach it."""
        shift = (position - np.asarray(self.center)) * self._axes
        d = direction * self._axes
        a, b, c0 = (d**2).sum(axis=1), (shift * d).sum(axis=1), (shift**2).sum(axis=1) - self.radius**2
        with np.errstate(divide="ignore", invalid="ignore"):
            root = np.sqrt(b**2 - a * c0)
            solutions = np.stack(((-b - root) / a, (-b + root) / a))
        # after a refraction or a reflection in the same surface, the ray starts at it
        starts_at_surface = np.abs(c0) < 1e-9 * self.radius**2
        minimum = np.where(starts_at_surface & (self.side is None), 1e-6 * self.radius, -1e-6)
        good = np.isfinite(solutions) & (solutions > minimum)
        if self.side is not None:
            with np.errstate(invalid="ignore"):
                after = shift[:, 2] + solutions * d[:, 2] > 0
            good &= after == (self.side == "back")
        s = np.where(good, solutions, np.inf).min(axis=0)
        return np.where(np.isfinite(s), s, np.nan)

    def normal_and_curvature(self, position):
        """Unit normal (N, 3), outwards, and its derivatives (N, 3, 3), at points of the surface."""
        normal = (position - np.asarray(self.center)) * self._axes / self.radius
        return normal, (np.diag(self._axes) - normal[:, :, None] * normal[:, None, :]) / self.radius


@dataclass
class Cylinder(Sphere):
    """Cylindrical surface with its axis along y, for Rays.refract and Rays.reflect: a circle in the frame XZ, where the
    rays have to be refracted with cylinders, not with spheres. The arguments are those of Sphere; the position y of the
    center is not used."""

    _axes = np.array([1.0, 0.0, 1.0])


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
