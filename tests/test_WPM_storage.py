"""WPM without storing (Scalar_field_X.WPM and Scalar_field_XY.WPM): the stored parts are those of the full WPM. B69

Scalar_field_X.WPM(fn, zs) and Scalar_field_XY.WPM(fn, zs) take the refractive index from a function, plane by
plane, and store only some parts of the field: a global view (num_sampling), a region of interest (ROI), a
line along z (x_pos, r_pos) and a plane (z_pos). They must be the same as the field of Scalar_field_XZ.WPM and
Scalar_field_XYZ.WPM, which store all the planes, at the nearest points.

Before, the plane zs[0] (the incident field) was never stored: row k of the global view and of the ROI had
the plane of row k + 1, the last row was 0, repeated indexes skipped rows, u_axis_x.u[0] was 0, and in XY the
stored refractive index was the one of the previous plane.
"""

import numpy as np

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_math import grid_XYZ, nearest2

wavelength = 0.6328 * um


def index_X(x, z, wavelength):
    """Cylinder of radius 10 um centred at z = 12 um: shape (len(z), len(x)), as Scalar_mask_XZ.n."""
    X, Z = np.meshgrid(x, z)
    return np.where(X**2 + (Z - 12 * um) ** 2 < (10 * um) ** 2, 1.5 + 0j, 1.0 + 0j)


def index_XY(x, y, z, wavelength):
    """Sphere of radius 8 um centred at z = 10 um: shape (len(z), len(y), len(x)), squeezed."""
    X, Y, Z = grid_XYZ(x, y, np.atleast_1d(z))
    return np.squeeze(np.where(X**2 + Y**2 + (Z - 10 * um) ** 2 < (8 * um) ** 2, 1.5 + 0j, 1.0 + 0j))


def field_X():
    x = np.linspace(-30 * um, 30 * um, 256)
    zs = np.linspace(0, 30 * um, 61)
    u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
    u0.gauss_beam(x0=0, w0=12 * um, z0=0)
    full = Diffractio("scalar", "mask", x=x, z=zs, wavelength=wavelength)
    full.incident_field(u0)
    full.n = index_X(x, zs, wavelength)
    full.WPM(absorbing_edges=False, verbose=False)
    return u0, zs, full


def field_XY():
    x = np.linspace(-20 * um, 20 * um, 48)
    y = np.linspace(-16 * um, 16 * um, 40)
    zs = np.linspace(0, 20 * um, 21)
    u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
    u0.gauss_beam(r0=(0, 0), w0=10 * um, z0=0)
    full = Diffractio("scalar", "mask", x=x, y=y, z=zs, wavelength=wavelength)
    full.incident_field(u0)
    full.n = index_XY(x, y, zs, wavelength)
    full.WPM(absorbing_edges=False, verbose=False)
    return u0, zs, full


def test_X_global_view_ROI_and_axes():
    u0, zs, full = field_X()
    x = u0.x
    xout_roi, zout_roi = x[100:140], zs[10:25]
    u_iter, gv, roi, axis_x, axis_z, u_max, z_max = u0.WPM(
        index_X, zs, num_sampling=(64, 16), ROI=(xout_roi, zout_roi), x_pos=2 * um, z_pos=zs[20],
        get_u_max=True, absorbing_edges=False,
    )
    ix, _, _ = nearest2(x, gv.x)
    iz, _, _ = nearest2(zs, gv.z)
    np.testing.assert_allclose(gv.u, full.u[np.ix_(iz, ix)], atol=1e-12)
    np.testing.assert_allclose(gv.n, full.n[np.ix_(iz, ix)])

    ix, _, _ = nearest2(x, xout_roi)
    iz, _, _ = nearest2(zs, zout_roi)
    np.testing.assert_allclose(roi.u, full.u[np.ix_(iz, ix)], atol=1e-12)

    i_axis = np.argmin(np.abs(x - 2 * um))
    np.testing.assert_allclose(axis_x.u, full.u[:, i_axis], atol=1e-12)
    np.testing.assert_allclose(axis_z.u, full.u[20, :], atol=1e-12)
    np.testing.assert_allclose(u_iter.u, full.u[-1, :], atol=1e-12)

    i_max = np.argmax(np.max(np.abs(full.u) ** 2, axis=1))
    assert z_max == zs[i_max]
    np.testing.assert_allclose(u_max.u, full.u[i_max, :], atol=1e-12)


def test_X_global_view_denser_than_zs():
    """More rows than planes: repeated planes are stored in all their rows (before, rows were skipped)."""
    u0, zs, full = field_X()
    _, gv, *_ = u0.WPM(index_X, zs[:11], num_sampling=(32, 21), absorbing_edges=False)
    ix, _, _ = nearest2(u0.x, gv.x)
    iz, _, _ = nearest2(zs[:11], gv.z)
    np.testing.assert_allclose(gv.u, full.u[np.ix_(iz, ix)], atol=1e-12)


def test_XY_global_view_ROI_and_axes():
    u0, zs, full = field_XY()
    x, y = u0.x, u0.y
    ROI = (x[10:30], y[12:28], zs[5:15])
    u_iter, gv, roi, axis_r, axis_z, u_max, z_max = u0.WPM(
        index_XY, zs, num_sampling=(24, 20, 11), ROI=ROI, r_pos=(0, 0), z_pos=zs[8], get_u_max=True,
        absorbing_edges=False,
    )
    for stored, (xo, yo, zo) in ((gv, (gv.x, gv.y, gv.z)), (roi, ROI)):
        ix, _, _ = nearest2(x, xo)
        iy, _, _ = nearest2(y, yo)
        iz, _, _ = nearest2(zs, zo)
        np.testing.assert_allclose(stored.u, full.u[np.ix_(iz, iy, ix)], atol=1e-12)
        np.testing.assert_allclose(stored.n, full.n[np.ix_(iz, iy, ix)])

    i_x, i_y = np.argmin(np.abs(x)), np.argmin(np.abs(y))
    np.testing.assert_allclose(axis_r.u, full.u[:, i_y, i_x], atol=1e-12)
    np.testing.assert_allclose(axis_z.u, full.u[8], atol=1e-12)
    np.testing.assert_allclose(u_iter.u, full.u[-1], atol=1e-12)

    i_max = np.argmax(np.max(np.abs(full.u) ** 2, axis=(1, 2)))
    assert z_max == zs[i_max]
