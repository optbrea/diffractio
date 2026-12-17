================================================
Roadmap
================================================

Version 2.0 (in development, branch v2)
----------------------------------------

Done:

- Unified API: Diffractio(kind, frame, x, y, z, ...) in all examples and tutorials.
- Lighter installation with optional extras.
- Performance: parallel Rayleigh-Sommerfeld with threads, faster WPM.
- 3D visualization of scalar XYZ fields with PyVista (sliders, isosurfaces, html files).
- BWPM in vector XZ and XYZ, with multiple reflections.
- Tutorials for vector XZ and vector XYZ.
- Tests of the algorithms against analytical solutions and published results.
- Performance: GPU (CuPy) for FFT, RS, CZT, BPM, WPM, VRS, VCZT, FP_WPM and BWPM (device=).
- 3D visualization of vector XYZ fields with PyVista.
- Videos in WebM, which play in browsers, readthedocs and VS Code.

In progress:

- Tests for every module.
- Code structure: subpackages and pyproject.toml.

Ideas for later versions
----------------------------------------
- SI units (um = 1e-6). Diffractio keeps micrometers (um = 1) until version 2.0 is finished.
- Vector masks in XYZ (extrude_mask_XY, extrude_mask_XZ, mask_from_function).
- Back propagation with FP_WPM in vector XZ and vector XYZ.
- Nonlinear optics.

Bugs and requests: https://github.com/optbrea/diffractio/issues
