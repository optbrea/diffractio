=====
Usage
=====

To use Python diffraction and interference in a project:

.. code-block:: python

  import diffractio

The examples of this page can be executed in the browser, without installing anything:
`Usage in Google Colab <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/usage.ipynb>`_.

New procedure: Diffractio class
==================================

.. code-block:: python

  from diffractio import np
  from diffractio import um, degrees
  from diffractio import Diffractio

  x = np.linspace(-100 * um, 100 * um, 512)
  y = np.linspace(-100 * um, 100 * um, 512)
  wavelength = 0.6328 * um

  u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength, info='source')
  u0.plane_wave()

  t = Diffractio("scalar", "mask", x=x, y=y, wavelength=wavelength, info='mask')
  t.square(r0=(0,0), size=100*um, angle=0*degrees)

  u1 = u0 * t




X fields
=================

.. code-block:: python

  from diffractio import um, nm, mm, np
  from diffractio import Diffractio

  x = np.linspace(-500*um, 500*um, 4096)
  wavelength = .6328*um

  u0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
  u0.gauss_beam(x0=0, w0=300*um, z0=0)
  u0.draw(filename='usage1.png')

  t0=Diffractio("scalar", "mask", x=x, wavelength=wavelength)
  t0.slit(x0=0, size=250*um)
  t0.draw(filename='usage2.png')

  u1=t0*u0
  u2 = u1.RS(z=5*mm, new_field=True)
  u2.draw(filename='usage3.png')


.. figure:: images/usage1.png
  :width: 400
.. figure:: images/usage2.png
  :width: 400
.. figure:: images/usage3.png
  :width: 400




XZ fields
=================

.. code-block:: python

  from diffractio import um, nm, mm, np,degrees
  from diffractio import Diffractio

  x0 = np.linspace(-100*um, 100*um, 512)
  z0 = np.linspace(0*um, 300*um, 1024)
  wavelength = 5*um
  u0 = Diffractio("scalar", "source", x=x0, wavelength=wavelength)
  u0.gauss_beam(A=1, x0=0*um, z0=0*um, w0=75*um, theta=0*degrees)
  u0.draw(kind='field', filename='usage4.png')

  u1 = Diffractio("scalar", "mask", x=x0, z=z0, wavelength=wavelength)
  u1.incident_field(u0)
  u1.square(r0=(0*um, 100*um),
    size=(100*um, 100*um),
    angle=45*degrees,
    refractive_index=2)

  u1.draw_refractive_index(filename='usage5.png', scale='scaled')
  u1.WPM(verbose=False)
  u1.draw(logarithm=True, normalize='maximum', draw_borders=True, filename='usage6.png', scale='scaled');

.. figure:: images/usage4.png
  :width: 400
.. figure:: images/usage5.png
  :width: 400
.. figure:: images/usage6.png
  :width: 400

XY fields
=================

.. code-block:: python

  from diffractio import um, nm, mm, np, degrees
  from diffractio import Diffractio


  length = 1000*um
  x0 = np.linspace(-length/2, length/2, 512)
  y0 = np.linspace(-length/2, length/2, 512)
  wavelength = 0.6238*um

  focus=10*mm


  u0 = Diffractio("scalar", "source", x=x0, y=y0, wavelength=wavelength)

  u0.zernike_beam(A=1, r0=(0*um, 0*um), radius=length/2, n=[ 0,4,], m=[0,3,], c_nm=[ 1,0.25,])
  u0.draw(kind='phase', filename='usage7.png')

  t0 = Diffractio("scalar", "mask", x=x0, y=y0, wavelength=wavelength)
  t0.fresnel_lens(
    r0=(0*um, 0*um),
    radius=(500*um, 500*um),
    focal=(focus,focus),
    angle=0*degrees,
    kind='amplitude',
    phase=np.pi)
  t0.draw(filename='usage8.png')

  u1 = u0 * t0
  u2 = u1.RS(z=focus, new_field=True)
  u2.cut_resample(
    x_limits=(-100*um, 100*um),
    y_limits=(-100*um, 100*um),
    num_points=[1024, 1024],
    new_field=False)
  u2.draw(kind='intensity', logarithm=3, filename='usage9.png')


.. figure:: images/usage7.png
  :width: 400
.. figure:: images/usage8.png
  :width: 400
.. figure:: images/usage9.png
  :width: 400

Masks for lithography (GDSII)
==================================

A designed mask can be saved in a GDSII file, the format used to fabricate it by lithography. It needs the package
gdstk: ``pip install "diffractio[gdsii]"``. Here, a lens with 8 levels of phase is saved in 3 layers, one for each
etching. Then the file is loaded, to compute the focus of the lens that will be fabricated.

.. code-block:: python

  from diffractio import um, mm, np
  from diffractio import Diffractio

  x0 = np.linspace(-250*um, 250*um, 1024)
  y0 = np.linspace(-250*um, 250*um, 1024)
  wavelength = 0.6328*um
  focal = 5*mm

  t0 = Diffractio("scalar", "mask", x=x0, y=y0, wavelength=wavelength)
  t0.lens(r0=(0*um, 0*um), focal=focal, radius=250*um)
  layers = t0.save_gdsii('lens.gds', kind='phase', levels=8)
  print(layers)   # phase of each layer: pi, pi/2 and pi/4

  t1 = Diffractio("scalar", "mask", x=x0, y=y0, wavelength=wavelength)
  t1.gdsii('lens.gds', layers=layers)
  t1.pupil(r0=(0*um, 0*um), radius=250*um)
  t1.draw(kind='phase', filename='usage20.png')

  u0 = Diffractio("scalar", "source", x=x0, y=y0, wavelength=wavelength)
  u0.plane_wave()

  u1 = u0 * t1
  u2 = u1.RS(z=focal, new_field=True)
  u2.cut_resample(x_limits=(-50*um, 50*um), y_limits=(-50*um, 50*um), num_points=(512, 512))
  u2.draw(kind='intensity', logarithm=3, filename='usage21.png')

.. figure:: images/usage20.png
  :width: 400
.. figure:: images/usage21.png
  :width: 400

Masks of amplitude, smooth edges and other processes are in the notebook
:doc:`GDSII files <source/examples_scalar/masks_gdsii>`.

XYZ fields
=================

Arago (Poisson) spot: in the center of the shadow of an opaque disk there is light, a thin line along the axis.

.. code-block:: python

  from diffractio import degrees, mm, nm, np, um
  from diffractio import Diffractio

  x0 = np.linspace(-200*um, 200*um, 512)
  y0 = np.linspace(-200*um, 200*um, 512)
  z0 = np.linspace(1.6*mm, 2.6*mm, 64)
  wavelength = 532*nm

  u0 = Diffractio("scalar", "source", x=x0, y=y0, wavelength=wavelength)
  u0.gauss_beam(r0=(0*um, 0*um), w0=(130*um, 130*um), z0=0*um, A=1)

  t0 = Diffractio("scalar", "mask", x=x0, y=y0, wavelength=wavelength)
  t0.circle(r0=(0*um, 0*um), radius=(50*um, 50*um), angle=0*degrees)
  t0.inverse_amplitude()

  u1 = u0 * t0
  u1.draw(filename='usage10.png')

  uxyz = Diffractio("scalar", "mask", x=x0, y=y0, z=z0, wavelength=wavelength)
  uxyz.incident_field(u0=u1)

  uxyz.RS()

  uxyz.draw(kind='intensity', drawing='projections', filename='xyz_RS.png')


.. figure:: images/usage10.png
  :width: 400

.. figure:: images/xyz_RS.png
  :width: 600


RZ fields
=================

Fields with rotational symmetry are given by the radial coordinate: with ``r=r`` the object has axes R, and with
``r=r, z=z``, axes RZ. A lens in three dimensions is computed at the cost of a two-dimensional field.

.. code-block:: python

  from diffractio import um, np
  from diffractio import Diffractio

  r = np.linspace(0*um, 150*um, 1024)
  z = np.linspace(0*um, 500*um, 5001)
  wavelength = 0.6328*um

  u0 = Diffractio("scalar", "source", r=r, wavelength=wavelength)
  u0.plane_wave()

  u1 = Diffractio("scalar", "mask", r=r, z=z, wavelength=wavelength)
  u1.layer(z0=73*um, depth=4*um, refractive_index=1.5+2j)   # absorbing pupil around the lens
  u1.lens(z0=50*um, aperture_radius=100*um, radii=(250*um, -250*um),
      thickness=50*um, refractive_index=1.5, mask=None)
  u1.draw(kind='refractive_index', mirror=True, filename='usage15.png')

  u1.incident_field(u0)
  u1.WPM()
  u1.draw(logarithm=4, mirror=True, draw_borders=True, filename='usage16.png')

.. figure:: images/usage15.png
  :width: 400
.. figure:: images/usage16.png
  :width: 400


XY Vector fields
==================================

Focus of a lens of high numerical aperture (NA = 0.9) with light polarized along x. The lens rotates the electric field,
and at the focal plane the three components appear: Ex is an almost circular spot, Ey has four lobes and Ez two. Each
drawing has its own scale, as Ey and Ez are weaker than Ex.

.. code-block:: python

  from diffractio import np
  from diffractio import um, mm

  from diffractio import Diffractio

  x0 = np.linspace(-8*mm, 8*mm, 2048)
  y0 = np.linspace(-8*mm, 8*mm, 2048)
  wavelength = 0.6328*um

  radius = 1*mm
  focal = radius / 0.9

  EM0 = Diffractio("vector", "source", x=x0, y=y0, wavelength=wavelength)
  EM0.constant_polarization(u=1, v=(1, 0), radius=(radius, radius))

  EM1 = EM0.VFFT(radius=radius, focal=focal, new_field=True)
  EM1.cut_resample(x_limits=(-1*um, 1*um), y_limits=(-1*um, 1*um), num_points=(256, 256))

  EM1.normalize()

  EM1.draw(kind='intensities', filename='usage12.png')

.. figure:: images/usage12.png
    :width: 800


XZ Vector fields
==================================

A plane wave is reflected by an aluminium cylinder. BWPM computes the light in both directions: the incident and the
reflected waves interfere in curved fringes. The light is polarized at 45 degrees, so that both polarizations are
in the same drawing: Ex is the parallel one (E in the plane XZ; its component Ez is very weak here), and Ey the
perpendicular one.

.. code-block:: python

  from diffractio import np
  from diffractio import degrees, um
  from diffractio import Diffractio, plt, utils_math

  from py_pol.jones_vector import Jones_vector

  x0 = np.linspace(-7*um, 7*um, 1024)
  z0 = np.linspace(-8*um, 5*um, 650)
  wavelength = 0.6328*um

  u0 = Diffractio("scalar", "source", x=x0, wavelength=wavelength)
  u0.plane_wave()

  j0 = Jones_vector().general_azimuth_ellipticity(azimuth=45*degrees, ellipticity=0*degrees)

  t0 = Diffractio("scalar", "mask", x=x0, z=z0, wavelength=wavelength)
  t0.cylinder(r0=(0*um, 0*um), radius=(3*um, 3*um), refractive_index=1.37+7.6j)   # aluminium

  EH_xz = Diffractio("vector", "field", x=x0, z=z0, wavelength=wavelength)
  EH_xz.incident_field(u0=u0, j0=j0)
  EH_xz.refractive_index_from_scalarXZ(t0)

  utils_math.OUTSIDE_FACTOR = 3   # wider absorbing zone outside the window (1.5 by default)
  EH_xz.BWPM(absorbing_edges='outside', kappa=0.1)

  EH_xz.draw('intensities', draw_z=False, draw_borders=True, scale='scaled')
  for ax in plt.gcf().axes:
      for image in ax.images:
          image.set_clim(0, 1.8)   # saturated colors
  plt.savefig('usage17.png')

.. figure:: images/usage17.png
  :width: 800


XYZ Vector fields
==================================

A plane wave polarized along x is focused by a glass sphere. The six components of the fields E and H are drawn in
three planes: behind the sphere, the components Ez and Hz appear.

.. code-block:: python

  from diffractio import np
  from diffractio import um
  from diffractio import Diffractio

  x0 = np.linspace(-3*um, 3*um, 128)
  y0 = np.linspace(-3*um, 3*um, 128)
  z0 = np.linspace(-2.5*um, 5*um, 200)
  wavelength = 0.6328*um

  u0 = Diffractio("scalar", "source", x=x0, y=y0, wavelength=wavelength)
  u0.plane_wave()

  EM0 = Diffractio("vector", "source", x=x0, y=y0, wavelength=wavelength)
  EM0.constant_polarization(u0, v=(1, 0))

  t0 = Diffractio("scalar", "mask", x=x0, y=y0, z=z0, wavelength=wavelength)
  t0.sphere(r0=(0*um, 0*um, 0*um), radius=1.5*um, refractive_index=1.5)

  EH_xyz = Diffractio("vector", "field", x=x0, y=y0, z=z0, wavelength=wavelength)
  EH_xyz.refractive_index_from_scalarXYZ(t0)
  EH_xyz.incident_field(EM0)

  EH_xyz.FPWPM(kappa=0.5)

  EH_xyz.draw(kind='EH', drawing='slices', draw_borders=True, scale='scaled',
      slice_center=(0*um, 0*um, 1.6*um), filename='usage19.png')

.. figure:: images/usage19.png
  :width: 800

The cameras are linked: when one of the drawings is rotated, all of them rotate. With ``sliders=True``, three sliders
move the planes of the six drawings, in a separate window or in a notebook with ``jupyter_backend='trame'``:

.. code-block:: python

  EH_xyz.draw(kind='EH', drawing='slices', draw_borders=True, scale='scaled', sliders=True,
      jupyter_backend='window')

The Stokes parameters show the polarization in the volume. Here a gaussian beam with radial polarization is focused by a
larger sphere: S1 and S2 change sign around the axis, since the field is polarized along the radius, and S3 is almost
zero, since the polarization is linear.

.. code-block:: python

  from diffractio import np
  from diffractio import um
  from diffractio import Diffractio

  x0 = np.linspace(-15*um, 15*um, 128)
  y0 = np.linspace(-15*um, 15*um, 128)
  z0 = np.linspace(0*um, 40*um, 100)
  wavelength = 0.6328*um

  u0 = Diffractio("scalar", "source", x=x0, y=y0, wavelength=wavelength)
  u0.gauss_beam(r0=(0*um, 0*um), w0=8*um, z0=0*um)

  EM0 = Diffractio("vector", "source", x=x0, y=y0, wavelength=wavelength)
  EM0.radial_wave(u0, r0=(0*um, 0*um))

  t0 = Diffractio("scalar", "mask", x=x0, y=y0, z=z0, wavelength=wavelength)
  t0.sphere(r0=(0*um, 0*um, 12*um), radius=8*um, refractive_index=1.5)

  EH_xyz = Diffractio("vector", "field", x=x0, y=y0, z=z0, wavelength=wavelength)
  EH_xyz.refractive_index_from_scalarXYZ(t0)
  EH_xyz.incident_field(EM0)

  EH_xyz.FPWPM()

  EH_xyz.draw(kind='stokes', drawing='volume', logarithm=2, draw_borders=True, layout=(2, 2),
      scale='scaled', filename='usage18.png')

.. figure:: images/usage18.png
  :width: 600


CPU, threads and GPU
==================================

By default the propagations are computed in the CPU, and nothing needs to be configured. With an NVIDIA GPU and CuPy
(``pip install cupy-cuda12x``, or the package of the CUDA version of the computer), most of the propagation methods accept
``device='gpu'``. The fields are always NumPy arrays, so the rest of the code does not change.

.. code-block:: python

  from diffractio.backend import gpu_available, precision, set_default_device, set_num_threads

  set_num_threads(8)               # threads of the FFTs in the CPU

  if gpu_available():
      set_default_device('gpu')    # for all the methods...

  uxyz.RS(device='cpu')            # ...or only for one of them
  uxyz.RS(device='cpu', num_processors=4)   # planes z computed in parallel

  with precision('single'):        # faster in the GPU, only for RS (XY and XYZ) and VRS
      uxyz.RS()

More threads are not always faster, as they compete for the memory. The GPU is useful with large fields; with small ones,
the time to copy the data may be longer than the computation.
If CuPy does not find CUDA (``Failed to auto-detect CUDA root directory``), set the environment variable ``CUDA_PATH``
to its folder; with CUDA installed by pip, it is ``site-packages/nvidia/cuda_runtime``.
