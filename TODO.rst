================================================
Roadmap
================================================

Version 2.0 (2026-12-22)
----------------------------------------

Done:

- Unified API: Diffractio(kind, frame, x, y, z, ...) in all examples and tutorials.
- Lighter installation with optional extras.
- Performance: parallel Rayleigh-Sommerfeld with threads, faster WPM.
- 3D visualization of scalar XYZ fields with PyVista (sliders, isosurfaces, html files).
- BWPM in vector XZ and XYZ, with multiple reflections.
- Tutorials for vector XZ and vector XYZ.
- Tests of the algorithms against analytical solutions and published results.
- Performance: GPU (CuPy) for FFT, RS, CZT, BPM, WPM, VRS, VCZT, FPWPM and BWPM (device=).
- 3D visualization of vector XYZ fields with PyVista.
- Videos in WebM, which play in browsers, readthedocs and VS Code.
- Fields with rotational symmetry: frames R and RZ with the Hankel transform, also in the GPU.
- XYZ arrays with axes (z, y, x).

Version 2.1 (2027-01-01)
----------------------------------------

Done:

- CZT and VCZT at large angles and near the mask, and lenses with a high numerical aperture.
- Rigorous methods, to check the approximate ones: multilayers, cylinder, sphere and gratings (RCWA).
- Rays from vector fields, and fields from rays.
- FPWPM plane by plane, without storing the volume.
- Current and absorption in the objects.
- 3D drawings of the fields E and H.
- Notebooks in Google Colab.

Ideas for later versions
----------------------------------------
- Code structure: subpackages and pyproject.toml.
- Tests for every module.
- Vector WPM with the lateral gradient of the permittivity (Fertig 2010), for faces parallel to z and curved surfaces of high contrast.
- Polarization elements and anisotropic materials in vector masks, FPWPM and BWPM.
- Single precision in R and RZ.
- SI units (um = 1e-6). Diffractio keeps micrometers (um = 1).
- Nonlinear optics.

Bugs and requests: https://github.com/optbrea/diffractio/issues
