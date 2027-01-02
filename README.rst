================================================
Diffractio: Python diffraction and interference
================================================


.. image:: https://img.shields.io/pypi/v/diffractio.svg
        :target: https://pypi.org/project/diffractio/

.. image:: https://img.shields.io/pypi/dm/diffractio
        :target: https://pypi.org/project/diffractio/

.. image:: https://static.pepy.tech/badge/diffractio
        :target: https://pepy.tech/projects/diffractio
        :alt: Total downloads

.. image:: https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue
        :target: https://pypi.org/project/diffractio/

.. image:: https://github.com/optbrea/diffractio/actions/workflows/tests.yml/badge.svg
        :target: https://github.com/optbrea/diffractio/actions/workflows/tests.yml
        :alt: Tests

.. image:: https://readthedocs.org/projects/diffractio/badge/?version=latest
        :target: https://diffractio.readthedocs.io/en/latest/
        :alt: Documentation Status

.. image:: https://img.shields.io/badge/license-GPLv3-blue.svg
        :target: https://github.com/optbrea/diffractio/blob/main/LICENSE

.. image:: https://img.shields.io/badge/DOI-10.1117%2F12.3021879-blue
        :target: https://doi.org/10.1117/12.3021879

.. image:: https://zenodo.org/badge/DOI/10.5281/zenodo.25532713.svg
        :target: https://doi.org/10.5281/zenodo.25532713

.. image:: https://img.shields.io/github/stars/optbrea/diffractio?style=social
        :target: https://github.com/optbrea/diffractio

.. image:: https://img.shields.io/github/last-commit/optbrea/diffractio
        :target: https://github.com/optbrea/diffractio/commits/main


.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/logo.png
   :width: 75
   :align: right


**Diffractio** is an open-source Python library to simulate diffraction, interference and the
propagation of light, with scalar and vector (polarized) fields, from 1D profiles to 3D volumes.

It is developed at the `Applied Optics Complutense Group`_ (`Universidad Complutense de Madrid`_)
and is used in research on diffractive optics, micro-optics and optical metrology, and in
teaching optics. For the vector calculations, it integrates with the `Py_pol`_ package to handle polarization.

* Documentation: https://diffractio.readthedocs.io/en/latest/
* Manual in PDF: https://diffractio.readthedocs.io/_/downloads/en/latest/pdf/
* Notebooks in Google Colab, without installing anything: https://diffractio.readthedocs.io/en/latest/readme.html#try-it-in-google-colab
* Source code: https://github.com/optbrea/diffractio/
* Package: https://pypi.org/project/diffractio/
* Free software: GNU General Public License, version 3 or (at your option) any later version (GPL-3.0-or-later).
  Copyright (c) 2019-2026, Luis Miguel Sanchez Brea

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme_3D_EH.gif
   :width: 720
   :alt: Electric and magnetic fields of the light focused by a glass sphere, computed with FPWPM in 3D

*Electric and magnetic fields of a plane wave, polarized along x, focused by a glass sphere (FPWPM in 3D). The light
comes from the left. The sliders move the planes of the six drawings, which also rotate together:*
``EM.draw(kind='EH', drawing='slices', sliders=True)``.


Highlights
----------------------

* **One entry point**: ``Diffractio('scalar' | 'vector', 'source' | 'mask' | 'field', x=..., y=..., z=...)``
  creates the right object; the frame (X, Z, R, XY, XZ, RZ, XYZ) is deduced from the axes.
* **Many propagation algorithms**: FFT, Rayleigh-Sommerfeld, Chirped Z-Transform, Plane Wave
  Decomposition, BPM and WPM for scalar fields; VFFT, VRS, VCZT, FPWPM and bidirectional BWPM
  (with multiple reflections) for vector fields.
* **Large libraries of sources and masks**: Gaussian, Bessel, vortex, Laguerre and Hermite beams,
  lenses, gratings, axicons, rough surfaces, masks from images, DXF and STL files...
* **From the design to the fabrication**: masks of amplitude, or of phase with several levels, are saved in GDSII
  files for lithography, with a layer for each etching. The file can be loaded to simulate what will be fabricated.
* **Physical quantities**: intensity, phase, Stokes parameters, Poynting vector, energy density,
  MTF, encircled energy, degree of paraxiality...
* **Visualization**: 2D drawings and videos with matplotlib, and interactive 3D drawings with
  PyVista (planes and isosurfaces moved with sliders, html files that open in any browser).
* **Fast**: parallel computation with threads, numexpr and optimized FFT-based kernels.
* **GPU**: with an NVIDIA card, most of the propagation algorithms (RS, CZT, BPM, WPM, VRS, VCZT, FPWPM, BWPM...)
  are also computed in the GPU, with ``device="gpu"``.
* **Validated**: the algorithms are tested against analytical solutions and published results
  (Rayleigh-Sommerfeld integral, Fresnel equations, Mie scattering, transfer matrices...).


Installation
----------------------

.. code-block:: bash

   pip install diffractio

The basic installation includes numpy, scipy, matplotlib, numexpr, Pillow and py_pol.
Optional features are installed with extras:

.. code-block:: bash

   pip install "diffractio[3d]"         # 3D drawings with PyVista
   pip install "diffractio[notebooks]"  # Jupyter, widgets and external Qt windows
   pip install "diffractio[gdsii]"      # GDSII files, to fabricate masks by lithography
   pip install "diffractio[all]"        # everything (also dxf, excel and slm), except the GPU
   pip install "diffractio[gpu]"        # GPU: CuPy for CUDA 12, with an NVIDIA card

Diffractio needs Python 3.10 or later. The development version is in the branch ``main`` of GitHub:

.. code-block:: bash

   pip install "git+https://github.com/optbrea/diffractio"


Quick start
----------------------

Diffraction by a circular aperture (Rayleigh-Sommerfeld), and focusing by a lens in the xz plane
(Wave Propagation Method). Units are micrometers (``um = 1``).

.. code-block:: python

   from diffractio import Diffractio, mm, np, um

   wavelength = 0.6328 * um
   x = np.linspace(-500 * um, 500 * um, 512)
   y = np.linspace(-500 * um, 500 * um, 512)

   u0 = Diffractio("scalar", "source", x=x, y=y, wavelength=wavelength)
   u0.plane_wave()

   t = Diffractio("scalar", "mask", x=x, y=y, wavelength=wavelength)
   t.circle(r0=(0 * um, 0 * um), radius=250 * um)

   u1 = (u0 * t).RS(z=50 * mm)
   u1.draw(kind="intensity", logarithm=1)

   # a lens in the xz plane, propagated with WPM
   x = np.linspace(-100 * um, 100 * um, 1024)
   z = np.linspace(0 * um, 400 * um, 1024)

   s0 = Diffractio("scalar", "source", x=x, wavelength=wavelength)
   s0.plane_wave()

   lens = Diffractio("scalar", "mask", x=x, z=z, wavelength=wavelength, n_background=1.0)
   lens.lens(r0=(0 * um, 20 * um), size=150 * um, radii=(200 * um, -200 * um), thickness=40 * um, refractive_index=1.5)
   lens.incident_field(s0)
   lens.WPM()
   lens.draw(kind="intensity", logarithm=1, draw_borders=True)

The GPU is used by adding ``device="gpu"``, for example ``(u0 * t).RS(z=50 * mm, device="gpu")``.


Try it in Google Colab
----------------------

These notebooks can be executed in the browser, **without installing anything**. Each notebook of the list has the
button *Open in Colab*, also in the documentation:

* `First steps: one short example of each type of field <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/usage.ipynb>`_

* Classical experiments:

  * `Diffraction by a slit <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_scalar/diffraction_slit.ipynb>`_
  * `Interferences with a Fresnel biprism <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_scalar/fresnel_biprism.ipynb>`_
  * `Interferometers <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_scalar/interferometers.ipynb>`_
  * `Talbot effect <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_scalar/talbot_effect.ipynb>`_
  * `Coherence and speckle <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_scalar/coherence.ipynb>`_
  * `Gratings with polychromatic light <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_scalar/polychromatic_and_random_gratings.ipynb>`_
  * `Diffractive lens <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_scalar/fresnel_lens.ipynb>`_

* Light inside lenses and micro-optics:

  * `Wave Propagation Method <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/tutorial_scalar/algorithms/WPM.ipynb>`_
  * `Converging lens with vector light <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_vector/converging_lens.ipynb>`_
  * `Half cylinder: fields and Poynting vector <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_vector/half_cylinder.ipynb>`_
  * `Catadioptric system, with the reflected light <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/articles_vector/bwpm_catadioptric_system.ipynb>`_

* Polarization:

  * `Radial, azimuthal and other vector beams <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/tutorial_vector/vector_XY/sources_xy.ipynb>`_
  * `Focusing with a high numerical aperture <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/examples_vector/high_na_focusing.ipynb>`_
  * `Segmented q-plate <https://colab.research.google.com/github/optbrea/diffractio/blob/main/docs/source/articles_vector/q_plate_segmented.ipynb>`_


More notebooks
----------------------

The `documentation <https://diffractio.readthedocs.io/en/latest/>`_ has many Jupyter notebooks:
`scalar tutorials <https://diffractio.readthedocs.io/en/latest/tutorials_scalar.html>`_,
`vector tutorials <https://diffractio.readthedocs.io/en/latest/tutorials_vector.html>`_,
`scalar examples <https://diffractio.readthedocs.io/en/latest/examples_scalar.html>`_ and
`vector examples <https://diffractio.readthedocs.io/en/latest/examples_vector.html>`_, and also
advanced examples, interactive drawings and reproductions of published articles.


Features
----------------------

Frames
=========

Scalar and vector fields are defined in five Cartesian frames:

* X: fields in the x axis.
* Z: fields in the z axis.
* XY: fields in the xy transversal plane.
* XZ: fields in the xz plane, z being the propagation direction.
* XYZ: fields in the xyz volume.

Scalar fields with rotational symmetry, :math:`u(r)\,e^{im\varphi}`, have two more frames, where a 3D
problem is computed at the cost of a 2D one:

* R: fields in a transversal plane, as a function of the radius r.
* RZ: fields as a function of r and the propagation direction z.

There are sources (generation of light) in X, R and XY, masks (diffractive and refractive optical
elements) in all the frames except Z, and fields (propagation, parameters and drawings) in all of
them. Vector sources and masks are defined in XY.


Scalar sources
=================

* Plane waves, spherical waves, Gaussian and super-Gaussian beams.
* Bessel, vortex, Laguerre-Gauss, Hermite-Gauss and Zernike beams.
* Several beams, wavelets and partially coherent fields.
* ...

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme1.png
   :width: 400


Scalar masks
=================

* Slits, double slits, circles, squares, rings, polygons, stars, superformula...
* Lenses, diffractive lenses, aspherical and cylindrical lenses, axicons, prisms, biprisms...
* Gratings: Ronchi, phase, radial, angular, sine, forked, blazed, multilevel, 2D, chess...
* Rough surfaces, gray-scale masks and masks from images.
* From files: images (.png), DXF and GDSII (2D) and STL (3D).
* To files: GDSII, for the fabrication by lithography.

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme2.png
   :height: 400

In the XZ and XYZ frames, volumetric objects can be defined with refractive indexes (also
complex and graded): layers, cylinders, spheres, lenses, wedges, prisms, gratings, objects from
surfaces and from functions. Any X mask can be extruded to XZ, and any XY mask to XYZ. The
objects of XYZ can be rotated.

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme3.png
   :height: 400


Scalar propagation algorithms
==============================

* **Fast Fourier Transform (FFT)**: far field in a single step.

* **Rayleigh-Sommerfeld (RS)** [Appl. Opt. 45(6), 1102-1110 (2006)]: propagation to a near or
  far plane in a single step, with shifted and amplified output windows. Parallel computation in
  XZ and XYZ.

* **Chirped Z-Transform (CZT)** [Light: Science and Applications 9, 119 (2020)]: propagation to a
  near or far plane in a single step, where the region of interest and the number of points can
  be chosen freely. From a XY mask the field is computed in XY, Z, XZ or XYZ.

* **Plane Wave Decomposition (PWD)** [Opt. Express 17, 19662 (2009)]: exact propagation in
  a homogeneous medium, in a single step and with the band limited. It is the option for short
  distances, where RS needs a very fine sampling.

* **Beam Propagation Method (BPM)** [Appl. Opt. 17, 3990-3998 (1978)]: propagation through
  volumetric elements and graded-index structures, with small variations of the refractive
  index.

* **Wave Propagation Method (WPM)** [Appl. Opt. 32, 4984 (1993); Opt. Express 24, 30188 (2016)]:
  propagation through inhomogeneous media at high numerical apertures, with propagation angles up
  to 85 degrees and without the limit of small index variations of BPM. Lenses, prisms, gratings
  and waveguides can be simulated.

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme_rotating_star_mono.gif
   :width: 400
   :alt: Red Gaussian beam through a rotating star of glass with a hole, computed with WPM

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme_rotating_star_rgb.gif
   :width: 400
   :alt: Red, green and blue Gaussian beams through a rotating star of glass with a hole, computed with WPM

*A Gaussian beam through a rotating glass star with a circular hole (WPM in XZ): with red light (top) and with
red, green and blue light (bottom), where diffraction and dispersion separate the colors.*


Vector sources and masks
=========================

Vector sources have any spatial distribution of the electric field, with constant polarization
(linear, circular, elliptical) or spatially varying polarization (azimuthal, radial, spiral...).

Vector masks are defined by Jones matrices: polarizers and retarders, scalar masks transformed
to vector masks, complementary masks, and masks with a Jones matrix for each level, as Spatial
Light Modulators (SLM). Arbitrary Jones matrices can be given with `Py_pol`_.

**Intensity of a vector field**

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme4.png
   :width: 700

**Polarization: Stokes parameters**

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme5.png
   :width: 700


Vector propagation algorithms
==============================

* **Vector Fast Fourier Transform (VFFT)**: (Ex, Ey, Ez) at the far field.

* **Vector Rayleigh-Sommerfeld (VRS)** [Laser Phys. Lett. 10(6), 065004 (2013)]: propagation of
  (Ex, Ey, Ez) from flat diffractive elements, including the longitudinal component.

* **Vector Chirped Z-Transform (VCZT)** [Light: Science and Applications 9, 119 (2020)].

* **Fast Polarized Wave Propagation Method (FPWPM)** [Opt. Express 30(22), 40161-40173 (2022)]:
  vector WPM through microoptical elements, in XZ and XYZ, with the electric and magnetic fields.

* **Bidirectional Wave Propagation Method (BWPM)** [Opt. Express 31, 28874-28890 (2023)]: vector
  propagation with reflected light, in XZ and XYZ, and multiple reflections (thin films,
  Fabry-Perot cavities, Bragg mirrors, antireflection coatings).


Analysis and visualization
===========================

* Fields can be added (interference) and masks can be multiplied, added and subtracted.
* Intensity, phase, Stokes parameters, polarization ellipses, Poynting vector, energy density and
  irradiance (SI units for the electromagnetic quantities).
* MTF, encircled energy, beam width, degree of paraxiality.
* Resampling, oversampling and regions of interest.
* Polychromatic and extended sources, with parallel computation.
* Drawings of intensity, phase, fields and refractive index, and videos.
* 3D drawings with PyVista: volumes, slices, projections, planes and isosurfaces moved with
  sliders, the borders of the objects over the field, and html files that open in any browser.
* Fields, masks and sources are saved to files and loaded again.
* Vector fields can be converted to py_pol objects.

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme_3D_projections.png
   :width: 600
   :alt: Projections XY, ZY, ZX and 3D of the focus of a glass sphere, with sliders

*Focus of a glass sphere (WPM in 3D): planes XY, ZY and ZX with the border of the sphere, and the
three planes in 3D. Each slider moves its plane.*

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/readme6.png
   :width: 600


Conventions
----------------------

The optical field is defined as:

.. math::
   u(x,y,z)=A e^{i(\vec{k} \cdot \vec{r}-\omega t)},

where :math:`A` is the amplitude, :math:`\vec{k}` the wave vector, :math:`\vec{r}` the position
vector, :math:`\omega` the angular frequency and :math:`t` the time. For vector fields:

.. math::
   \vec{E}(x,y,z)=\left[\begin{array}{c}
   E_{x}(x,y)\\
   E_{y}(x,y)\\
   E_{z}(x,y)
   \end{array}\right]e^{i(\vec{k} \cdot \vec{r}-\omega t)},

where :math:`E_x`, :math:`E_y` and :math:`E_z` are the components of the electric field.

The spatial unit is the micrometer: :math:`\mu m = 1`.


Citing
----------------------

If you use Diffractio in your research, please cite this paper:

   Luis Miguel Sanchez-Brea, Angela Soria-Garcia, Joaquin Andres-Porras, Veronica
   Pastor-Villarrubia, Mahmoud H. Elshorbagy, Jesus del Hoyo Muñoz, Francisco Jose Torcal-Milla and
   Javier Alda, "Diffractio: an open-source library for diffraction and interference
   calculations", Proc. SPIE 12997, Optics and Photonics for Advanced Dimensional Metrology III,
   129971B (2024); https://doi.org/10.1117/12.3021879

BibTeX:

.. code-block:: bibtex

   @inproceedings{10.1117/12.3021879,
      author = {Luis Miguel Sanchez-Brea and Angela Soria-Garcia and Joaquin Andres-Porras and Veronica Pastor-Villarrubia and Mahmoud H. Elshorbagy and Jesus del Hoyo Mu{\~n}oz and Francisco Jose Torcal-Milla and Javier Alda},
      title = {{Diffractio: an open-source library for diffraction and interference calculations}},
      volume = {12997},
      booktitle = {Optics and Photonics for Advanced Dimensional Metrology III},
      editor = {Peter J. de Groot and Felipe Guzman and Pascal Picart},
      organization = {International Society for Optics and Photonics},
      publisher = {SPIE},
      pages = {129971B},
      keywords = {Design of micro-optical devices, Diffractive optical elements, Propagation algorithms, Scalar propagation, Vector propagation},
      year = {2024},
      doi = {10.1117/12.3021879},
      URL = {https://doi.org/10.1117/12.3021879}
   }

To cite the software itself, use its DOI in Zenodo: https://doi.org/10.5281/zenodo.25532713. It resolves
to the last version; the page also lists the DOI of each version, to cite the one used in your work.

There is also a CITATION.cff file at the top of the project.


Authors
----------------------

.. image:: https://raw.githubusercontent.com/optbrea/diffractio/main/docs/images/logoUCM.png
   :width: 125
   :align: right

* Luis Miguel Sanchez Brea <optbrea@ucm.es>

  `Applied Optics Complutense Group`_,
  `Department of Optics`_,
  `Faculty of Physical Sciences`_,
  `Universidad Complutense de Madrid`_.
  Plaza de las Ciencias 1, ES-28040 Madrid (Spain)

The contributors are listed in `Credits
<https://diffractio.readthedocs.io/en/latest/authors.html>`_.


Contributing
----------------------

Bug reports, questions and suggestions are welcome in the `GitHub issues
<https://github.com/optbrea/diffractio/issues>`_. Contributions with pull requests are also
welcome: see CONTRIBUTING.rst.

.. _`Universidad Complutense de Madrid`: https://www.ucm.es/
.. _`Faculty of Physical Sciences`: https://fisicas.ucm.es/
.. _`Department of Optics`: https://www.ucm.es/doptica
.. _`Applied Optics Complutense Group`: https://www.ucm.es/aocg
.. _`Py_pol`: https://py-pol.readthedocs.io
