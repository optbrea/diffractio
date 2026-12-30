================================================
New Features
================================================

Summary of the main changes of each version. All the details are in HISTORY.rst.


2.1.0 (2027-01-01)
--------------------------------

Update is recommended: it corrects ``CZT`` and ``VCZT`` at large angles and near the mask, and the focus of lenses with
a high numerical aperture (``VFFT``), which were wrong in 2.0.0.

* ``CZT`` and ``VCZT``, in X and XY, agree with ``RS`` at any angle and distance.

* Rigorous solutions of the Maxwell equations, to check the approximate methods: new module ``diffractio.rigorous`` with
  multilayers, cylinder and sphere (Mie), and gratings (RCWA in 1D).

* From waves to rays and back: ``to_rays`` in the vector fields, and class ``utils_rays.Rays``, with refraction and
  reflection at planes, spheres and cylinders, and ``to_field``.

* ``FPWPM`` is the new name of ``FP_WPM``. ``Vector_field_XY.FPWPM(fn, zs)`` propagates plane by plane, without storing
  the volume, and it is up to 8 times faster in the GPU with large planes.

* Current and absorbed power in the objects: ``kind='current'``, ``'current_total'`` and ``'absorption'``.

* 3D drawings: fields E and H with linked cameras, Poynting vector by components, sliders beside the titles, real
  proportions and several rows of panels.

* Partially coherent sources given by their degree of coherence, elliptical beam widths (``FWHM2D_ellipse``), and
  polarization ellipses with a color for each sense of rotation.

* Videos of XYZ and XZ fields with the same scales as the images, also logarithmic.

* Documentation: guide of drawing, rigorous methods, limits of BWPM, reproduction of three articles, manual in PDF, and
  16 notebooks that open in Google Colab, one of them with the first steps.

* More than 50 bugs fixed.


Migrating from 2.0.0
~~~~~~~~~~~~~~~~~~~~

Most programs work without changes. All the details are in HISTORY.rst.

**Changes that need changes in the code**

* ``cut_value`` is removed from the drawings. Use ``logarithm``, or ``plt.clim(0, value)`` after the drawing.

* ``draw(kind='fill')`` and ``draw(kind='fft')`` of Scalar_field_X are removed: use ``'amplitude'``.

* ``v_globals`` is removed from ``Scalar_mask_XZ.mask_from_array``, where it had no effect.

* ``divergence`` and ``curl`` of ``utils_math`` take ``(Ex, Ey, Ez)`` with the arrays of Vector_field_XYZ.

* ``FP_WPM`` is deprecated: use ``FPWPM``. The names deprecated in 2.0 still work. All of them will be removed in 2.2.

**Results that change**

* ``CZT``, ``CZT_points`` and ``VCZT``, at large angles or near the mask.

* ``VFFT`` and ``IVFFT`` with a high numerical aperture: the lens is aplanatic, ``sin(theta) = r / focal``.

* ``RS``, ``CZT``, ``VRS`` and ``VCZT`` with z < 0: the field had the opposite sign. The intensity does not change. If a
  program corrected this sign, the correction must be removed.

* ``BPM`` in a medium with refractive index different from 1.

* ``normalize=True`` in the drawings, which did nothing, and ``normalize(kind='intensity')`` of the fields.

* ``FWHM2D`` returned the widths along x and y swapped, and ``FWHM1D`` had errors with few points.

* ``dxf`` masks have the size and the position of the file, ``dots`` of Scalar_mask_XZ and ``dots_regular`` of
  Scalar_mask_XY put the points at their positions, and ``apodization`` and ``filter`` keep the amplitude of the field.

* Transmittance of absorbing materials in ``transmitances_reflectances``.


2.0.0 (2026-12-22)
--------------------------------

* Unified API: ``Diffractio('scalar' | 'vector', 'source' | 'mask' | 'field', x=..., y=..., z=...)``,
  with ``from diffractio import Diffractio``, used in all the tutorials and examples.

* Lighter installation and faster import, with optional extras: ``3d``, ``dxf``, ``excel``,
  ``slm``, ``notebooks`` and ``all``. Python 3.10 or later.

* Faster propagation: parallel Rayleigh-Sommerfeld with threads (up to 13x), and WPM with many
  refractive indexes (up to 4.8x in XYZ).

* GPU (CuPy): FFT, RS, CZT, BPM, WPM, VRS, VCZT, VFFT, FP_WPM and BWPM with ``device='gpu'``, with
  the same results as the CPU.

* Fields with rotational symmetry, :math:`u(r)\,e^{im\varphi}`: new frames R (a plane) and RZ
  (``Diffractio(..., r=r)`` and ``Diffractio(..., r=r, z=z)``), with the quasi-discrete Hankel
  transform: plane wave decomposition, Rayleigh-Sommerfeld, and the Hankel-WPM through objects of
  revolution (lenses, spheres, diffractive lenses), also in the GPU. A lens of 4000 x 400 points
  takes 3.4 s in the CPU and 0.5 s in the GPU, where the same field in XYZ would need about 400 GB.

* XYZ fields with axes (z, y, x): ``u[k]`` is the plane ``z[k]``. Less memory and faster WPM and
  BPM (see the migration guide below).

* Vector propagation: bidirectional BWPM in XZ and XYZ, with multiple reflections; FP_WPM revised;
  electromagnetic quantities (Poynting vector, energy density, irradiance) in SI units.

* New analysis functions: degree of paraxiality, encircled energy, MTF rewritten, angular far
  field with CZT.

* 3D drawings with PyVista corrected and extended: real coordinates, planes and isosurfaces moved
  with sliders, borders of the objects, html files that open in any browser, and a separate window
  from a notebook (``jupyter_backend='window'``).

* New masks and sources: super-Gaussian beams, partially coherent fields, new XZ masks
  (polygon, blazed and multilevel gratings...), aberration-free (hyperbolic) lenses, and XYZ masks
  from CAD solids and STEP files (``Scalar_mask_XYZ.cad``, extra ``cad``).

* Warnings when the sampling is too coarse (RS, WPM) or the power is not conserved, and videos in
  WebM, which play in browsers, readthedocs and VS Code.

* Many bugs fixed in RS, BPM, WPM, FP_WPM, CZT, oversampling and rotations of XYZ masks, found with
  new tests against analytical solutions.

* New documentation: advanced examples, interactive drawings, and reproductions of published
  articles, scalar (axicon with a round tip) and vector (Mie scattering, catadioptric system with
  BWPM, microlenses of CMOS pixels).


Migrating from 1.1.0
~~~~~~~~~~~~~~~~~~~~

Version 2.0 changes some names, defaults and results. This list gives what must be changed in a
program written for 1.1.0. Names marked as *deprecated* still work in 2.0, with a
``DeprecationWarning``, and will be removed in 2.2. All the details are in HISTORY.rst.

**Changes that need changes in the code**

* **Installation.** ``pip install diffractio`` installs only the main dependencies. The 3D drawings
  need ``pip install "diffractio[3d]"`` (pyvista); other extras are ``dxf``, ``excel``, ``slm``,
  ``notebooks``, ``h5``, ``cad`` and ``gpu`` (CuPy); ``"diffractio[all]"`` installs all of them
  except ``gpu``.

* **Diffractio.** The coordinates and the wavelength are keyword arguments:
  ``Diffractio("scalar", "source", x=x, wavelength=wavelength)``. Before,
  ``Diffractio("scalar", "source", x, wavelength)`` created a wrong field without error; now it
  raises ``TypeError``.

* **Axes of the XYZ arrays.** ``u``, ``n``, ``Ex``, ``Ey``, ``Ez``, ``Hx``, ``Hy``, ``Hz`` and the
  arrays returned by ``get`` in Scalar_field_XYZ, Scalar_mask_XYZ and Vector_field_XYZ have shape
  ``(len(z), len(y), len(x))`` instead of ``(len(y), len(x), len(z))``:

  ========================  ========================  ===============================
  1.1.0                     2.0                       meaning
  ========================  ========================  ===============================
  ``u[:, :, k]``            ``u[k]``                  plane ``z[k]`` (axes (y, x))
  ``u[j, :, :]``            ``u[:, j, :]``            plane ``y[j]`` (axes (z, x))
  ``u[j, i, :]``            ``u[:, j, i]``            line along z at ``(x[i], y[j])``
  ``u.mean(axis=2)``        ``u.mean(axis=0)``        average over z
  ``np.zeros_like(u.X)``    ``np.zeros(u.X.shape)``   new array with the shape of the field
  ========================  ========================  ===============================

  ``X``, ``Y`` and ``Z`` are read-only views (``utils_math.grid_XYZ``): build new arrays with
  ``np.zeros(u.X.shape)``. The files saved with 1.1.0 are converted when they are loaded.

* **3D drawing.** ``Scalar_field_XYZ.draw`` is the 3D drawing with pyvista (``draw_XYZ`` is
  deprecated). The default view is ``'iso'``, with z to the right and x up, as in the XZ
  drawings.

* **Logarithmic scale.** ``logarithm`` in the drawings is the number of decades seen below the
  maximum (``logarithm=True`` is 1 decade), and it no longer depends on the units. A value of
  1.1.0 gives a different drawing: the equivalent is ``logarithm = log10(old * maximum)``. Values
  larger than 20 raise ``ValueError``.

* **Colorbars.** All the drawings use ``colorbar`` (``False``, ``True``, ``'vertical'`` or
  ``'horizontal'``); ``has_colorbar`` and ``colorbar_kind`` are deprecated.

* **plt.show().** The functions of the library no longer call ``plt.show()``: a script must call
  it, and the figures can be changed before (title, limits, ``savefig``).

* **FFT.** ``fft`` and ``ifft`` of Scalar_field_X and Scalar_field_XY take ``focal``, the focal
  length of the lens (``z`` is deprecated). The output is normalized: it is the field at the
  focal plane, independent of the sampling, and it keeps the power.

* **WPM and BPM.** ``has_edges`` is now ``absorbing_edges`` (``has_edges`` is deprecated).

* **Vector fields.** The electromagnetic quantities (``get('energy_density')``,
  ``'poynting_vector_averaged'``, ``'irradiance'``...) are in SI units, so their values change;
  ``'energy_density2'`` is removed. ``get(kind, is_matrix=False)`` returns scalar fields of the
  same frame in all the frames. ``Vector_field_XZ.draw('arrows')`` has new arguments
  (``num_arrows``, ``percentage_intensity``, ``proportional``).

* **Errors.** Errors that only printed a message now raise exceptions: a wrong ``kind`` in the
  drawings, a combination that does not exist in ``Diffractio``, ``save_data`` with an unknown
  extension, ``load_data`` of a missing file. ``load_data`` returns the information of the file.

* **Removed functions.** 13 functions that diffractio did not use are removed, and 16 are moved to
  ``diffractio.quarantine`` (deprecated). ``Scalar_mask_XYZ.stl`` returns ``(inside, mesh)``.
  ``RS`` in X and XY: ``xout`` and ``yout`` are the first (left, lower) position of the output
  window.

**Results that change**

Many bugs have been fixed (the list is in HISTORY.rst, *Fix bugs*). Some of them change the
results of programs that ran without errors in 1.1.0:

* BPM: ``u[0]`` is the incident field; the whole result was shifted ``dz`` in z.

* CZT gives the same field as RS: before it was shifted one pixel and had an extra global phase.

* Sources: ``spherical_wave`` (the axial phase was counted twice), ``gauss_beam`` and
  ``super_gauss_beam`` out of the centre or out of the waist, ``hermite_gauss_beam`` and
  ``laguerre_beam`` out of the waist.

* Vector_field_XY.VRS: ``Ez`` is computed with the derivatives of the kernel (it had errors of
  1-2 % in focused beams and was wrong for radial polarization).

* FP_WPM and BWPM: no power is created at evanescent waves (lenses of high contrast in TM).

* WPM without storing all the planes (``Scalar_field_X.WPM(fn, zs)`` and ``Scalar_field_XY.WPM``):
  the stored planes were shifted one plane.

* ``oversampling`` reaches the real edges of the pixels; ``utils_math.get_k`` uses by default
  the centred axis (``'+'``).

1.1.0 (2025-08-07)
--------------------------------

* numpy 2.0.

* New XY masks: widen, get_mask_size, arrow and make_edge.

* add_thin_mask in XZ and XYZ masks, to add an X or XY mask.

* wavelets in X and XY sources: fields made of spherical waves or Gaussian beams.

* MTF in scalar X and XY fields, for coherent and incoherent light.


1.0.0 (2025-01-14)
--------------------------------

* Improvements:

  - New Algorithms for Vector propagation, in particular FPWPM.

  - New 3D visualization tools, using pyvista.

  - Use of Ezdxf for 3X DXF parts.

  - Improvement in documentation and examples.

  - Typing variables in functions.
  
  


* Fix bugs:

  - ndgrid function -> meshgrid (for >2D matrices).


* Other:

  - Change license to GPLv3.


0.2.3 (2023-11-21)
--------------------------------

* Improvement:

  - XYZ drawings is removed temporally.

  - utils_slicer.py is deprecated.



* Fix bugs:

  - Bug in XYZ video

  - Blazed grating wrong defined. 
  
  - bug in Scalar_field_XY.kernelRSinverse

* New features:

  - XY masks: new polygon, regular_polygon, star, and superformula functions. 

  - XY masks: new circular_sector function.

  - XY masks: new lens_cyliindrical function.

  - X, XY, XYZ fields: new conjugate function.

  - WPM function without storing all the data.

  - X fields: inverse_amplitude, inverse_phase, pupil

