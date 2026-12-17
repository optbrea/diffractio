================================================
New Features
================================================

Summary of the main changes of each version. All the details are in HISTORY.rst.


2.0.0 (in development, branch v2)
----------------------------------

* Unified API: ``Diffractio('scalar' | 'vector', 'source' | 'mask' | 'field', x=..., y=..., z=...)``,
  with ``from diffractio import Diffractio``, used in all the tutorials and examples.

* Lighter installation and faster import, with optional extras: ``3d``, ``dxf``, ``excel``,
  ``slm``, ``notebooks`` and ``all``. Python 3.10 or later.

* Faster propagation: parallel Rayleigh-Sommerfeld with threads (up to 13x), and WPM with many
  refractive indexes (up to 4.8x in XYZ).

* GPU (CuPy): FFT, RS, CZT, BPM, WPM, VRS, VCZT, VFFT, FP_WPM and BWPM with ``device='gpu'``, with
  the same results as the CPU.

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

