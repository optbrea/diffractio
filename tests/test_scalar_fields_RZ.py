"""Fields with rotational symmetry: Scalar_field_R, Scalar_source_R, Scalar_mask_R, Scalar_field_RZ, Scalar_mask_RZ.

The quasi-discrete Hankel transform and the Hankel-WPM (Schmidt et al., Opt. Lett. 42, 1612, 2017) are compared
with analytic solutions and with the Cartesian methods of diffractio.
"""

import numpy as np
import pytest

from diffractio import Diffractio, degrees, mm, um
from diffractio.scalar_fields_R import Hankel_transform, hankel_positions

wavelength = 0.5 * um


def gauss_exact(r, z, w0, wavelength, n=1.0):
    """Gaussian beam with its waist at z = 0, as Scalar_source_R.gauss_beam."""
    k = 2 * np.pi * n / wavelength
    zR = k * w0**2 / 2
    w = w0 * np.sqrt(1 + (z / zR) ** 2)
    curvature = 0 if z == 0 else 1 / (z + zR**2 / z)
    return (w0 / w) * np.exp(-(r**2) / w**2) * np.exp(1j * (k * z + k * r**2 * curvature / 2 - np.arctan(z / zR)))


@pytest.mark.parametrize("m", [0, 1, 3])
def test_transform_is_its_own_inverse(m):
    h = Hankel_transform(50 * um, 300, m)
    rng = np.random.default_rng(1)
    u = rng.normal(size=300) + 1j * rng.normal(size=300)
    assert np.allclose(h.inverse(h.forward(u)), u, atol=1e-12)


@pytest.mark.parametrize("m", [0, 2])
def test_spectrum_of_gaussian(m):
    """int r^m exp(-r^2/w^2) J_m(kr r) r dr = kr^m (w^2/2)^(m+1) exp(-kr^2 w^2 / 4)."""
    h = Hankel_transform(100 * um, 500, m)
    w = 8 * um
    F = h.spectrum(h.r**m * np.exp(-(h.r**2) / w**2))
    exact = h.kr**m * (w**2 / 2) ** (m + 1) * np.exp(-(h.kr**2) * w**2 / 4)
    assert np.max(np.abs(F - exact)) < 1e-10 * np.max(np.abs(exact))


def test_positions_and_factory():
    r = np.linspace(0, 100 * um, 256)
    u = Diffractio("scalar", "field", r=r, wavelength=wavelength)
    assert type(u).__name__ == "Scalar_field_R"
    assert np.allclose(u.r, hankel_positions(100 * um, 256))
    assert u.r[0] > 0 and u.r[-1] < 100 * um
    t = Diffractio("scalar", "mask", r=r, z=np.linspace(0, 10 * um, 11), wavelength=wavelength, m=2)
    assert type(t).__name__ == "Scalar_mask_RZ" and t.m == 2 and t.u.shape == (11, 256)
    with pytest.raises(ValueError):
        Diffractio("scalar", "field", x=r, wavelength=wavelength, m=1)


def test_gauss_free_propagation_and_axis():
    r = np.linspace(0, 200 * um, 1024)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    w0 = 10 * um
    u0.gauss_beam(w0=w0)
    zR = np.pi * w0**2 / wavelength
    for z in (0.5 * zR, 3 * zR):
        u1 = u0.PWD(z)
        inside = u1.r < 30 * um
        assert np.max(np.abs(u1.u[inside] - gauss_exact(u1.r[inside], z, w0, wavelength))) < 1e-4
    z = np.linspace(0.1 * zR, 3 * zR, 7)
    axis = u0.axial_field(z)
    exact = np.array([gauss_exact(0.0, zi, w0, wavelength) for zi in z])
    assert np.max(np.abs(axis.u - exact)) < 1e-4
    # the power is preserved
    assert u0.PWD(2 * zR).power() == pytest.approx(u0.power(), rel=1e-9)
    assert u0.power() == pytest.approx(np.pi * w0**2 / 2, rel=1e-9)


def test_source_with_waist_away():
    """A beam with its waist at z0 propagated a distance z0 is the beam at its waist."""
    r = np.linspace(0, 200 * um, 1024)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.gauss_beam(w0=8 * um, z0=300 * um)
    u1 = u0.PWD(300 * um)
    inside = u1.r < 25 * um
    # 1.5e-4: the Gaussian beam is a paraxial solution, the propagation is exact
    assert np.max(np.abs(u1.u[inside] - gauss_exact(u1.r[inside], 0, 8 * um, wavelength))) < 5e-4


def test_laguerre_vortex_matches_XY():
    """Laguerre-Gauss of order m: to_XY gives Scalar_source_XY.laguerre_beam."""
    r = np.linspace(0, 60 * um, 512)
    m = 2
    u = Diffractio("scalar", "source", r=r, wavelength=wavelength, m=m)
    u.laguerre_beam(w0=6 * um, n=1, z0=-40 * um)
    x = np.linspace(-30 * um, 30 * um, 128)
    uxy = u.to_XY(x, x)
    ref = Diffractio("scalar", "source", x=x, y=x, wavelength=wavelength)
    ref.laguerre_beam(r0=(0, 0), A=1, w0=6 * um, n=1, l=m, z=40 * um, z0=0)
    assert np.max(np.abs(uxy.u - ref.u)) < 1e-3 * np.abs(ref.u).max()
    assert np.allclose(u.field_at(0.0), 0)


def test_lens_focus_against_XY():
    """Lens of a plane wave: the axial field from the spectrum and the XY propagation (RS) agree.

    Fresnel number a^2 / (lambda f) = 20: the focal shift (the maximum is closer than f) is 0.3 %."""
    r = np.linspace(0, 150 * um, 1024)
    t = Diffractio("scalar", "mask", r=r, wavelength=wavelength)
    t.lens(focal=1 * mm, radius=100 * um, kind="hyperbolic")  # the paraxial lens has spherical aberration
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.plane_wave()
    u1 = u0 * t
    assert type(u1).__name__ == "Scalar_field_R"
    z = np.linspace(0.9 * mm, 1.1 * mm, 81)
    axis = np.abs(u1.axial_field(z).u) ** 2
    assert z[np.argmax(axis)] == pytest.approx(1 * mm, abs=10 * um)
    # Fresnel approximation at the focus: I = (pi a^2 / (lambda f))^2
    assert axis.max() == pytest.approx((np.pi * (100 * um) ** 2 / (wavelength * 1 * mm)) ** 2, rel=0.02)
    # the same with the Cartesian field at the focus
    x = np.linspace(-150 * um, 150 * um, 1024)
    uxy = u1.to_XY(x, x)
    focus = uxy.RS(z=1 * mm, verbose=False)
    centre = np.abs(focus.u[512, 512]) ** 2
    assert centre == pytest.approx(np.abs(u1.axial_field(1 * mm).u[0]) ** 2, rel=0.02)
    # encircled energy of the Airy disk at the first zero: 0.838
    ef = u1.PWD(1 * mm)
    first_zero = 0.61 * wavelength * 1 * mm / (100 * um)
    _, energy = ef.encircled_energy([first_zero])
    assert energy[0] == pytest.approx(0.838, abs=0.01)
    # inverse of encircled_energy (where it grows: at the first zero it is flat)
    _, half = ef.encircled_energy([1.5 * um])
    assert ef.radius_encircled_energy(half[0]) == pytest.approx(1.5 * um, rel=1e-2)


def test_masks():
    r = np.linspace(0, 100 * um, 512)
    t = Diffractio("scalar", "mask", r=r, wavelength=wavelength)
    t.ring(20 * um, 40 * um)
    assert set(np.unique(np.abs(t.u))) == {0.0, 1.0}
    assert np.all(t.u[(t.r > 21 * um) & (t.r < 39 * um)] == 1)
    t.fresnel_lens(focal=1 * mm, kind="phase", radius=80 * um)
    assert np.allclose(np.abs(t.u[t.r < 80 * um]), 1)
    fraction = t.diffractive_lens(focal=1 * mm, radius=80 * um)
    assert fraction.min() >= 0 and fraction.max() <= 1
    # at the design wavelength the kinoform is the wrapped phase of the lens
    lens = Diffractio("scalar", "mask", r=r, wavelength=wavelength)
    lens.lens(focal=1 * mm, radius=80 * um)
    inside = t.r < 80 * um
    assert np.allclose(np.angle(t.u[inside] / lens.u[inside]), 0, atol=1e-6)
    t.axicon(refractive_index=1.5, angle=1 * degrees)
    t.thin_element(lambda r: 0.25 * um * (r < 10 * um), refractive_index=2.0)  # phase k0 (n - 1) h = pi
    assert np.angle(t.u[0]) == pytest.approx(np.pi)


def test_WPM_homogeneous_equals_propagation():
    r = np.linspace(0, 100 * um, 512)
    z = np.linspace(0, 200 * um, 101)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.gauss_beam(w0=5 * um)
    medium = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
    medium.semi_plane(0, 1.5)
    medium.incident_field(u0)
    medium.WPM(absorbing_edges=False)
    reference = u0.PWD(z, n=1.5)
    assert np.max(np.abs(medium.u - reference.u)) < 1e-10
    assert np.allclose(medium.power(), medium.power()[0], rtol=1e-9)
    # axial field from the planes and from the spectrum
    assert np.allclose(medium.axial_field().u, u0.axial_field(z, n=1.5, kind="spectrum").u, atol=1e-10)
    # Rayleigh-Sommerfeld on the axis (z > 0)
    assert np.allclose(medium.axial_field().u[5:], u0.axial_field(z[5:], n=1.5).u, atol=1e-4)


def test_WPM_plano_convex_lens():
    """Plano-convex lens: the focus of the Hankel-WPM field is at the paraxial back focal length."""
    r = np.linspace(0, 60 * um, 600)
    z = np.linspace(0, 400 * um, 801)
    lens = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
    focal, _ = lens.lens(
        z0=5 * um, aperture_radius=40 * um, radii=(np.inf, -200 * um), thickness=10 * um, refractive_index=1.5
    )
    assert focal == pytest.approx(400 * um)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.plane_wave()
    u0.u[u0.r > 40 * um] = 0
    lens.incident_field(u0)
    lens.WPM()
    behind = lens.profile_transversal(z0=20 * um, new_field=True, has_draw=False)
    zs = np.linspace(200 * um, 600 * um, 401)
    axis = np.abs(behind.axial_field(zs - 20 * um).u)
    # focus close to the paraxial focal length (from the back vertex, about f - t/n)
    assert zs[np.argmax(axis)] == pytest.approx(15 * um + focal - 10 * um / 1.5, rel=0.05)


def test_diffractive_lens_schmidt_2017():
    """Reduced version of Fig. 1b of Schmidt et al. 2017: kinoform lens, f = 0.8 mm, 45 zones, lambda0 = 500 nm.

    With the whole lens (notebook articles_scalar/hankel_WPM), the focus is at 0.783 mm with |E(0, z)| = 1.96 and
    the second order at 0.357 mm. Here the window and the number of points are smaller (12 zones)."""
    focal, zones = 800 * um, 12
    radius = np.sqrt(2 * zones * wavelength * focal)
    r = np.linspace(0, 1.5 * radius, 1500)
    z = np.linspace(-5 * um, 5 * um, 201)
    lens = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
    height = lens.diffractive_lens(z0=0, focal=focal, radius=radius, refractive_index=1.5)
    assert height == pytest.approx(1 * um)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength, n_background=1.5)
    u0.plane_wave()
    u0.u[u0.r > radius] = 0
    lens.incident_field(u0)
    lens.WPM()
    behind = lens.final_field()
    zs = np.linspace(0.6 * mm, 1 * mm, 401)
    axis = np.abs(behind.axial_field(zs).u)
    assert zs[np.argmax(axis)] == pytest.approx(focal, rel=0.03)
    # second order at f/2: present in WPM, absent in the thin element approximation (with 12 zones the tail of
    # the first order also reaches f/2)
    z2 = np.linspace(0.3 * mm, 0.5 * mm, 201)
    second = np.abs(behind.axial_field(z2).u).max()
    tea = Diffractio("scalar", "mask", r=r, wavelength=wavelength)
    tea.diffractive_lens(focal=focal, radius=radius)
    tea.u[tea.r > radius] = 0
    second_tea = np.abs(tea.axial_field(z2).u).max()
    assert second > 1.5 * second_tea


def test_absorbing_edges():
    """Without absorbing edges the light that reaches r_max comes back; with them it is absorbed."""
    r = np.linspace(0, 50 * um, 400)
    z = np.linspace(0, 1500 * um, 151)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.gauss_beam(w0=3 * um)  # divergence 0.05 rad: it reaches r_max at about 1 mm
    for absorbing, expected in ((False, True), (True, False)):
        medium = Diffractio("scalar", "field", r=r, z=z, wavelength=wavelength)
        medium.incident_field(u0)
        medium.WPM(absorbing_edges=absorbing)
        power = medium.power()
        assert (power[-1] > 0.9 * power[0]) == expected


def test_profiles_and_focus():
    r = np.linspace(0, 150 * um, 1024)
    z = np.linspace(0, 1.2 * mm, 241)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.plane_wave()
    t = Diffractio("scalar", "mask", r=r, wavelength=wavelength)
    t.lens(focal=1 * mm, radius=100 * um, kind="hyperbolic")
    u = (u0 * t).PWD(z)
    r_focus, z_focus = u.search_focus(verbose=False)
    assert r_focus == 0 and z_focus == pytest.approx(1 * mm, abs=10 * um)
    profile = u.profile_longitudinal(has_draw=False)
    assert profile.shape == z.shape
    transversal = u.profile_transversal(kind="amplitude", z0=1 * mm, has_draw=False)
    assert transversal.shape == u.r.shape
    xz = u.to_XZ(np.linspace(-150 * um, 150 * um, 601))
    assert np.abs(xz.u[200, 300]) ** 2 == pytest.approx(np.abs(u.axial_field().u[200]) ** 2, rel=1e-3)


def test_save_and_load(tmp_path):
    r = np.linspace(0, 50 * um, 128)
    u = Diffractio("scalar", "source", r=r, wavelength=wavelength, m=1)
    u.laguerre_beam(w0=5 * um)
    filename = str(tmp_path / "field_R.npz")
    u.save_data(filename)
    v = Diffractio.load(filename)
    assert type(v).__name__ == "Scalar_source_R" and v.m == 1
    assert np.allclose(v.u, u.u) and np.allclose(v.field_at(3 * um), u.field_at(3 * um))


def test_RS_off_axis():
    """Rayleigh-Sommerfeld at a few radii: the same as the spectrum (m = 2, beam far from the edge), the axial field
    on the axis, and the Airy disk at the focus of a lens."""
    from scipy.special import j1

    rho = np.linspace(0, 10 * um, 41)
    u = Diffractio("scalar", "source", r=np.linspace(0, 60 * um, 512), wavelength=wavelength, m=2)
    u.laguerre_beam(w0=6 * um, n=1, z0=-40 * um)
    reference = u.PWD(100 * um).field_at(rho)
    assert np.max(np.abs(u.RS(100 * um, rho) - reference)) < 1e-10 * np.abs(reference).max()

    t = Diffractio("scalar", "mask", r=np.linspace(0, 150 * um, 1024), wavelength=wavelength)
    t.lens(focal=1 * mm, radius=100 * um, kind="hyperbolic")
    focus = t.RS(1 * mm, rho)
    assert focus[0] == pytest.approx(t.axial_field([1 * mm]).u[0], rel=1e-12)
    v = 2 * np.pi / wavelength * 100 * um * rho[1:] / (1 * mm)
    airy = (2 * j1(v) / v) ** 2
    assert np.max(np.abs(np.abs(focus[1:]) ** 2 / np.abs(focus[0]) ** 2 - airy)) < 0.01


def test_PWD_of_RZ_is_the_same_as_R():
    r = np.linspace(0, 100 * um, 512)
    z = np.linspace(10 * um, 300 * um, 30)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength, m=1)
    u0.laguerre_beam(w0=8 * um)
    field = Diffractio("scalar", "field", r=r, z=z, wavelength=wavelength, m=1)
    field.incident_field(u0)
    field.PWD()
    reference = u0.PWD(z - z[0])
    assert np.max(np.abs(field.u - reference.u)) < 1e-12
    assert np.allclose(field.u[0], u0.u)


def test_objects_of_revolution():
    """Volumes of the objects: sum of 2 pi r dr dz of the points inside."""
    r = np.linspace(0, 30 * um, 600)
    z = np.linspace(0, 60 * um, 1201)
    t = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
    dz = z[1] - z[0]
    weights = t.hankel.weights / t.r  # dr at each position

    def volume(inside):
        return np.sum(inside * (2 * np.pi * t.r * weights)[None, :]) * dz

    assert volume(t.sphere(z0=20 * um, radius=10 * um, refractive_index=1.5)) == pytest.approx(
        4 / 3 * np.pi * 10**3, rel=0.01
    )
    t.clear_refractive_index()
    assert volume(t.cylinder(z0=35 * um, radius=8 * um, length=20 * um, refractive_index=1.5)) == pytest.approx(
        np.pi * 8**2 * 20, rel=0.01
    )
    assert np.all(t.n[(z > 36 * um) & (z < 54 * um)][:, t.r < 7.9 * um] == 1.5)


def test_WPM_of_R_without_storage():
    """Scalar_field_R.WPM (index given by a function, planes not stored) gives the same as PWD in vacuum and as
    Scalar_field_RZ.WPM through a lens."""
    r = np.linspace(0, 60 * um, 600)
    z = np.linspace(0, 300 * um, 301)
    u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
    u0.plane_wave()
    t = Diffractio("scalar", "mask", r=r, wavelength=wavelength)
    t.circle(radius=30 * um)
    u1 = u0 * t

    # vacuum: the same as PWD
    u_last, *_ = u1.WPM(lambda r, z, wavelength: 1.0, z, absorbing_edges=False)
    assert np.max(np.abs(u_last.u - u1.PWD(z[-1]).u)) < 1e-9

    # lens: the same as Scalar_mask_RZ.WPM
    lens = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
    lens.lens(z0=5 * um, aperture_radius=40 * um, radii=(np.inf, -100 * um), thickness=15 * um, refractive_index=1.5)
    lens.incident_field(u1)
    lens.WPM()
    index = lens.n.copy()

    def fn(r_, z_, wavelength_):
        return index[np.argmin(np.abs(z - z_[0])), :]

    u_last, gv, roi, axis, plane, u_max, z_max = u1.WPM(
        fn, z, num_sampling=(150, 61), ROI=(np.linspace(0, 10 * um, 50), z[200:260]), r_pos=0, z_pos=150 * um
    )
    assert np.max(np.abs(u_last.u - lens.u[-1])) < 1e-9
    assert np.max(np.abs(axis.u - lens.axial_field().u)) < 1e-8
    assert np.max(np.abs(plane.u - lens.u[150])) < 1e-9
    assert z_max == lens.z[np.argmax(np.max(np.abs(lens.u) ** 2, axis=1))]
    # global view: the field at its positions (field_at of the planes of lens)
    for i in (0, 30, 60):
        j = np.argmin(np.abs(z - gv.z[i]))
        assert np.max(np.abs(gv.u[i] - lens._field_R(lens.u[j]).field_at(gv.r))) < 1e-8
    assert roi.u.shape == (60, 50)


def test_draw_scale():
    """scale='scaled' draws z and r with the same scale and keeps r_limits, as Scalar_field_XZ.draw."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = np.linspace(0, 50 * um, 128)
    z = np.linspace(-5 * um, 5 * um, 41)
    lens = Diffractio("scalar", "mask", r=r, z=z, wavelength=0.5 * um)
    lens.sphere(z0=0 * um, radius=4 * um, refractive_index=1.5)
    for draw in (lens.draw, lens.draw_refractive_index):
        draw(r_limits=(0, 20 * um), scale="scaled")
        ax = plt.gca()
        assert ax.get_aspect() == 1.0
        assert ax.get_ylim() == pytest.approx((0, 20 * um))
        plt.close("all")


def test_vortex_times_lens():
    """B192: a field with m != 0 is multiplied by a mask created with its m (the mask does not depend on phi; its m
    only gives the positions r). Two fields with m != 0 cannot be multiplied."""
    r = np.linspace(0, 120 * um, 700)
    vortex = Diffractio("scalar", "source", r=r, wavelength=wavelength, m=2)
    vortex.laguerre_beam(w0=30 * um)
    lens = Diffractio("scalar", "mask", r=r, wavelength=wavelength, m=2)
    lens.lens(focal=1 * mm, radius=100 * um, kind="hyperbolic")
    for product in (vortex * lens, lens * vortex):
        assert product.m == 2
        assert np.array_equal(product.u, vortex.u * lens.u)
    # the focus of a vortex is a ring: no light on the axis
    focus = (vortex * lens).RS(1 * mm, np.linspace(0, 5 * um, 51))
    assert np.abs(focus[0]) < 1e-6 * np.abs(focus).max()
    with pytest.raises(ValueError, match="m != 0"):
        vortex * vortex
    with pytest.raises(ValueError, match="same r"):
        vortex * Diffractio("scalar", "mask", r=r, wavelength=wavelength)  # mask with m = 0: other positions r
