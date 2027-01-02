=======
History
=======

Next version (in development)
--------------------------------

* Improvements:

  - GDSII files, for the fabrication of masks by lithography. Scalar_mask_XY.save_gdsii saves a mask of amplitude, or of phase with several levels: one layer for each etching (3 layers for 8 levels) or for each level, with the edges of the pixels or smooth ones. Scalar_mask_XY.gdsii loads a file, also with the phase of each layer, to propagate the mask that will be fabricated. New module utils_gdsii, and optional package gdstk: pip install "diffractio[gdsii]". New notebook examples_scalar/masks_gdsii. tests/test_gdsii.py.
  - New method PWD of Scalar_field_X and Scalar_field_XY: propagation in one step with plane waves, with the band limited (Matsushima and Shimobaba 2009). It is the option for short distances, where RS needs a very fine sampling: a slit of 80 um with a step of 0.64 um, at 20 um, has an error of 50 % with RS and lower than 0.001 % with PWD. At long distances, with the quality of RS larger than 1, RS is better. CPU and GPU. tests/test_PWD_band_limited.py.
  - PWD of Scalar_field_XZ and Scalar_field_XYZ: each plane is computed from the first one with the band limited, so the light that leaves the window does not come back through the other side (in the same slit, at 3 mm, the error is 0.3 % and not 9 %). The planes z do not need to be equidistant, and there is a new option device. The results change near the edges, and with a plane wave that fills the window, which is now diffracted by them, as in RS. band_limited=False gives the results of the previous versions.
  - PWD with the band limited, in X, XY, XZ and XYZ: the attribute quality is larger than 1 if the result is good, as in RS, and there is a warning when the distance is too long for the window (z > L^2 / (20 wavelength), L: width), where few plane waves remain and RS or CZT are better.
  - New method video_wave of Scalar_field_XZ: the wave in motion, as a .gif, .webm or .mp4 file. It is the real part of u exp(-i w t), with the image of draw(kind='real') and its options. tests/test_video_wave.py.

2.1.0 (2027-01-01)
--------------------------------

* Improvements:

  - Documentation: the page Credits includes the research projects that have partially funded Diffractio, and its registration as a computer program.
  - video of Scalar_field_XYZ and Scalar_field_XZ: each frame is as the image of its plane (utils_drawing.planes_of_video). In XYZ, new options logarithm and normalize, and new kind 'amplitude'. With normalize=True each plane is divided by its maximum, so the weak planes are also seen (in XZ it was the maximum of all the planes); by default all the planes have the same scale. The phase of the points without light is gray in XYZ and 0 in XZ, as in the images.
  - partial_coherence of Scalar_source_X and Scalar_source_XY: new options degree_of_coherence and distance, for example degree_of_coherence=0.5, distance=20 * um, instead of the correlation length and std of a rough surface (lc, s), which are used as before. New function utils_optics.roughness_from_coherence. New section in the notebook examples_scalar/partial_coherent_source, with the measured degree of coherence and the visibility of two slits.
  - utils_optics.FWHM2D_ellipse: widths along the major and minor axes of an elliptical beam, and its angle, with profiles at several angles fitted to an ellipse. FWHM2D measures only along x and y.
  - utils_optics.envelopes: the upper envelope is never below the intensity and the lower one never above it (before, they cut it at the side of the maxima and minima). They are tangent to the intensity, so the contrast changes slightly. The drawing of the differences is removed.
  - Vector_field_XY.draw and Vector_field_XZ.draw(kind='ellipses'): color_line=(right, left) or (right, left, linear) gives the color of each sense of rotation, and color_line='handedness' uses cyan, lime and white. By default there is only one color, as before. Example in the notebook tutorial_vector/vector_XY/drawing_xy. tests/test_coherence_ellipse_envelopes.py.
  - Tests: the figures and data are saved in only one folder, tests_results/last, which is emptied at the start of each run (before, a new folder of 90 MB each hour, never removed). pytest --results=NAME saves them in tests_results/NAME, which is kept, to compare two versions. New function utils_tests.results_folder, instead of the same block of code in 18 modules.
  - Tests: pytest --compare compares the figures of the tests with the accepted ones (tests_results/base) and writes a page with those that changed, tests_results/comparison/index.html; pytest --accept accepts the last ones. The random numbers of each test are always the same. test_fft of Scalar_field_XY used a field that other test modified, so its figure depended on the order of the tests.
  - Documentation: new notebook docs/source/usage.ipynb, the examples of the page Usage to execute in Google Colab. In that page, the example of XZ vector fields did not import plt.
  - Vector_field_XZ and Vector_field_XYZ, get and draw: new kinds 'current' (Jx, Jy, Jz, current in the objects, J = -i w eps0 (n^2 - n_b^2) E, in A/m^2), 'current_total' (its modulus) and 'absorption' (power absorbed in each point, 1/2 w eps0 Im(n^2) ``|E|^2``, in W/m^3). They only need E and the refractive index. The absorption added up in a gold film and in a metallic cylinder agrees with the exact one of diffractio.rigorous. New notebook examples_vector/currents_absorption, and drawings of the current in tutorial_xz, drawing_xyz and half_plane_metallic.
  - utils_drawing.draw_several_fields: new option scale='scaled' (or 'equal'), real proportions in the images XZ and RZ, as in Scalar_field_XZ.draw. By default they fill the panel, as before.
  - LICENSE has the complete text of the GPLv3 (before, only the notice, so GitHub did not recognize the license). The license does not change: GPL-3.0-or-later. It is also in CITATION.cff.
  - Internal: scipy.fft instead of scipy.fftpack, which is legacy in SciPy, in the functions that still used it (kernels of WPM and PWD, BPM). The results are the same.
  - Documentation: pages of the API for rigorous and utils_rays (the last one was in the index without its page). tests/test_api_pages.py checks that each module has its page and its entry. The tests of the .h5 files are skipped without h5py, which is optional.
  - New module diffractio.rigorous: rigorous solutions of the Maxwell equations for simple objects lit by a plane wave, to check the approximate methods (WPM, FPWPM, BWPM, thin element) and to know where they are valid, not to replace them. multilayer (stack of flat layers), cylinder and sphere (Mie solution), with the fields E and H as Vector_field_XZ (or Vector_field_XYZ for the sphere), cylinder_efficiencies and sphere_efficiencies (extinction, scattering and absorption), and rcwa_1d, with layers_from_profile, for the orders of a grating. The reference of each algorithm is in its docstring. tests/test_rigorous.py compares them with Fresnel, the Maxwell equations, the conservation of energy and published values. New notebook rigorous_methods (Practical guides, accuracy), with the errors of the approximate methods, and the load and time. The notebooks antireflection_coating, multiple_reflections and diffraction_scattering_shadows use this module instead of their own copies of the code.
  - Removed test_jupyter/test_Diffractio.ipynb: it only created Diffractio(kind, frame, ...) objects for each combination, which tests/test_diffractio.py already checks (valid and invalid combinations).
  - Documentation: the tutorials, examples, advanced examples and reproduction of articles are grouped in two sections, Scalar propagation and Vector propagation (docs/scalar_propagation.rst and docs/vector_propagation.rst), and Interactive simulations is inside About functioning. The pages keep their addresses. Titles corrected in seven notebooks (high_na_focusing, cascaded_apertures, fizeau_interferometer, backpropagation, add_fields, use_interact_visualize_profiles and masks_xz), whose sections were separate entries of the index.
  - Documentation: 'About functioning' is now 'Practical guides', and 'Developing new functions' is in Contributing. The addresses do not change.
  - Documentation: the reference of the modules is now 'API reference', grouped by topics (main class and units, sources, masks, fields, utilities) and with one page for each module (docs/api, generated by make docs). The addresses change: diffractio.html#... is now api/diffractio.<module>.html#... The index docs/modules.rst is written by hand: new modules have to be added there.
  - Documentation: new page 'Drawing: a general guide' in About functioning: the kinds of draw in each frame, the common options, the 3D drawings, how to change the default colors and how to save the figures.
  - Usage: new sections with RZ fields, XYZ vector fields, and CPU, threads and GPU, and new examples for XYZ, XY vector and XZ vector fields.
  - Vector_field_XYZ.draw(kind='stokes' or 'intensities', layout=(2, 2)): rows and columns of the panels, also as a text, '2x2' or '4x1', and '1x3' or '3x1' in the kinds with three panels. By default they are in a row, where they are small in a notebook.
  - Vector_field_XZ.draw and Vector_field_XYZ.draw: new kind 'H', real part of Hx, Hy and Hz, as 'E' for the electric field. In XZ, kind='E' does not need H any more.
  - Notebook BWPM: the biprism with faces at 45 degrees was wrong, since both faces reflect totally and the light goes back (more than 90 % solving the Helmholtz equation, less than 10 % with BWPM). It is replaced by the total internal reflection at a flat surface, compared with Fresnel, a biprism of 14 degrees and a rotated biprism, compared with the Helmholtz equation, with streamlines. New notebook limits_bwpm (Practical guides, accuracy): why BWPM fails when the light travels perpendicular to the axis z. The slit is in a screen of stainless steel.
  - Vector_field_XYZ.draw_poynting(drawing='arrows', proportional=True) and Vector_field_XZ.draw('arrows', proportional=True): the length of the arrows follows the logarithmic scale of logarithm, as the color, so the weak arrows are seen beside a focus.
  - Vector_field_XYZ.draw_poynting: new option opacity. The streamlines are thinner (tube_radius=0.0015, before 0.003) and transparent (opacity=0.4) by default, so they do not hide the focus and the objects.
  - Vector_mask_XY.draw: new kinds 'jones_real' and 'jones_imag', only one of the two figures of 'jones', for the masks with real or imaginary elements, and 'jones_ampl' and 'jones_phase', the same as 'amplitudes' and 'phases'.
  - Vector_field_XY.draw and Vector_field_XZ.draw(kind='stokes', layout='2x2'): rows and columns of the panels, as in the 3D drawings. By default they are in a row.
  - Polarization ellipses in XY and XZ: 21 x 21 by default (before, 11 x 11 in XY and 31 x 31 in XZ), and the arrowheads are larger (0.4 times the ellipses, before 0.3).
  - Vector_field_XYZ.draw_ellipses: 21 x 21 ellipses in each plane by default, as in XY and XZ (before, 9 x 9), and thinner lines, according to the number of ellipses: 2 pixels with 9 x 9 and 1.5 with 21 x 21 or more (before, 3 always). line_width sets another width.
  - Vector_field_XYZ.draw(kind='E' or 'EH'): real part of Ex, Ey, Ez (and Hx, Hy, Hz below) in 3D, in panels with the cameras linked, as in the XY and XZ drawings. In 'E', 'EH', 'intensities' and 'stokes' with drawing='slices', sliders=True adds three sliders, beside the titles, that move the planes in all the panels (video at the top of the README, docs/images/make_readme_images.py fields), and save_html saves them in a html file. The colorbar of the panels is vertical, so the drawings are 20 % larger.
  - drawing='projections' with sliders=True (3D drawings): the sliders are beside the titles of the planes, as in 'E' and 'EH', and not below, so the planes are larger. In tall and narrow planes the sliders start after the title.
  - FPWPM of Vector_field_XZ and Vector_field_XYZ: new name of FP_WPM, as in the article of the method (Fast Polarized Wave Propagation Method, FPWPM, Wende 2022, https://doi.org/10.1364/OE.469178), and its explanation is rewritten. FP_WPM still works with a DeprecationWarning, and will be removed in 2.2. The function FP_WPM_schmidt_kernel is now FPWPM_schmidt_kernel, without the old name.
  - Vector_field_XZ.to_rays and Vector_field_XYZ.to_rays: rays from a plane z (the last one by default), after FPWPM or BWPM, to continue with geometrical methods (ray tracing, GTD, UTD). Each ray has position, direction (time averaged Poynting vector), power, irradiance, Jones vector with phase, curvature of the wavefront and spread of directions (a warning is given when several waves cross). Class utils_rays.Rays: propagate (with the change of phase at the caustics), save_data (.npz or .csv), load and draw. tests/test_rays.py compares the propagated rays with FPWPM. New notebook examples_vector/rays_from_field.
  - Vector_field_XY.FPWPM(fn, zs): FPWPM plane by plane, without storing the volume, as Scalar_field_XY.WPM, for windows and samplings that do not fit in the memory. fn gives the refractive index at each plane (also as an array of the GPU). It returns the last plane and, if they are asked for, a global view, a region of interest, E along z at a point, a plane and the plane with the maximum intensity, with names (output.last, output.roi...). Same field as Vector_field_XYZ.FPWPM. tests/test_FPWPM_no_storage.py.
  - FPWPM and BWPM: the coefficients of each pair of refractive indexes are kept according to the memory of the device, not in 256 MB, which was not enough for large planes, and Ez and H are computed only where they are stored. With planes of 2496 x 2496 in a GPU RTX 4060, 0.14 s per step (before, 1.2 s).
  - Vector_field_XY.to_rays, and Rays.to_field: electric and magnetic fields of the rays at a plane (Vector_field_XY, or Vector_field_X in XZ), the inverse of to_rays, to continue with a wave method. The waves of the nearest rays are interpolated with a local fit of second degree, which keeps the maximum and the power of the beam (within 0.5 % with 1600 rays).
  - Rays.refract(surface, n) and Rays.reflect(surface, n), with the surfaces Plane, Sphere and Cylinder (a circle in XZ) of utils_rays, and from_vertex for the lenses: Snell law, Fresnel coefficients (TE and TM), change of curvature of the wavefront, total internal reflection and metallic mirrors. rays[mask] selects some rays, and Rays.H gives their magnetic field. tests/test_rays_surfaces.py compares them with the boundary conditions, the lensmaker equation and FPWPM. Example in the notebook examples_vector/rays_from_field.
  - New notebook articles_vector/FPWPM_microlens_vortex: reproduction of Fig. 5 of Wende et al., Opt. Express 30, 40161 (2022), a microlens of 305 um with a vortex plate and circular light, with FPWPM plane by plane in the GPU (2496 x 2496 x 1100 points, 2.9 minutes), compared with the integral of Richards and Wolf (ideal lens and real lens) and with the scalar WPM.
  - New notebook articles_vector/cylinder_diameter_polarization: reproduction of Figs. 2(a) and 5 of Sanchez-Brea, J. Opt. Soc. Am. A 22, 1402 (2005), the diameter of a metallic cylinder from its far field and its change with the polarization, compared with the exact series (perfect conductor and real metals) and with FPWPM, which is valid for the electric field along the axis, but does not see the change with the polarization.
  - New notebook articles_vector/vectorial_beam_shaping_DOE: reproduction of Jabbour and Kuebler, Opt. Express 16, 7203 (2008), a phase DOE that changes the focus of a lens of NA = 1.4 into a uniform square, designed with VFFT and IVFFT, and a variation of the algorithm that corrects the three components of the field and is more uniform. The uniformity of the article is not obtained for the large squares (50 and 100 wavelengths).
  - cut_value is removed from all the drawings, without a deprecated period. Instead of it: logarithm, or the limits of matplotlib after draw, plt.clim(0, value) or image.set_clim, that saturate the colors without changing the data. The arguments after normalize, if they are given by position, are now one place before.
  - Internal: the drawings of Vector_field_X and Vector_field_Z are in only one class, utils_drawing.Draw_vector_1D, and those of the Poynting vector, irradiance and energy density of Vector_field_XZ share their code. draw2D_XY and draw2D_xz are now utils_drawing.draw2D_axes, and their names are kept. The drawings of the components of E and H of Vector_field_XY and Vector_field_XZ use the same functions with and without the z component. The figures do not change, except the labels (B231).
  - Deprecated names of 2.0.0 (has_edges, has_colorbar, colorbar_kind, draw_XYZ, z in fft and ifft, and the module quarantine): they still work with a DeprecationWarning, and will be removed in 2.2, not in 2.1.
  - scale='scaled' in the 3D drawings: real proportions, as in the 2D drawings (the same as 'equal'). It was an error.
  - 3D drawings of Scalar_field_XYZ and Vector_field_XYZ: 'volume', 'clip', 'slider', 'isovalue', draw_poynting and draw_ellipses have the box of the field with its three walls at the back softly shaded, and also 'slices' and 'projections' when their planes are light (refractive index, S1, S2, S3), not in intensity (wall_shades: gray of each wall; draw_box=False: without them). The planes of 'slices' and 'projections' have a gray border, seen over white and black planes (the panels of 'intensities' and 'stokes' had no border), and their intersections are marked. With draw_borders=True the border of the objects is also drawn in each of the 3D planes, since the transparent surface alone was hardly seen. The three crossed planes also take more of the window. The numbers of the colorbar are white over dark backgrounds (they were black), and with has_grid=True the labels of the axes are inside the window; in the drawings with panels the grid extended to the title, so its labels did not correspond to the coordinates.
  - Vector_field_XYZ.draw and save_html: new kinds 'poynting_vector' (t = 0) and 'poynting_vector_averaged', with Sx, Sy and Sz in three panels with sign, and 'poynting_total' (modulus of the time average, the same as 'irradiance'), as in Vector_field_XZ. They need H.
  - Removed kind='fill' and kind='fft' from Scalar_field_X.draw (and Scalar_field_XZ.draw_incident_field): now they give ValueError. 'fft' divided the coordinates by degrees, which was wrong for the results of fft: they are positions with focal, and sin(theta) without it. Use 'amplitude'. The notebooks diffraction_slit, tutorial_x (scalar X) and FFT, which used 'fft', have the correct axis.
  - Documentation: manual in PDF (installation, usage and tutorials), generated by Read the Docs for each version, with the link in the README. The pages are chosen in docs/pdf_manual.rst.
  - CONTRIBUTING.rst updated: installation with requirements_dev.txt, GitHub Actions instead of Travis, documentation, and how to publish a version.

* Bugs fixed:

  - tests/test_packaging.py failed with pytest -n (tests in parallel): its two tests built the sdist at the same time in the same folder of the source tree, and one removed it while the other was using it. Now they are a single test, which builds it once.
  - Vector_field_XY.VFFT and IVFFT with a high numerical aperture (B194): the lens rotated the field an angle theta = r / focal, and the factor of the solid angle used sin(theta_max) = radius / sqrt(radius**2 + focal**2), while the positions at the focal plane are those of an aplanatic lens, sin(theta) = r / focal. Now both use sin(theta) = r / focal, and VFFT gives the three components of the integral of Richards and Wolf, with NA = radius / focal. **The results change with a high numerical aperture**: with NA = 0.9 the maximum of ``|Ey|^2`` divided by that of ``|Ex|^2`` was 0.0023 and it is 0.0047, and that of ``|Ez|^2`` was 0.110 and it is 0.152; with NA = 0.5, 0.033 and 0.035. If radius > focal (NA > 1) a warning is given and only the light with r < focal is used. tests/test_VFFT_high_aperture.py. Notebooks VFFT (radius = 8 um, the one of its pupil, instead of 64 um, and the scalar FFT with the same focal), gpu_fft and tutorial_xy re-executed.
  - Arrowheads of draw('ellipses') of Vector_field_XY and Vector_field_XZ (B195): head_width was 0.25 um and 0.5 um for any window, so they were invisible in a window of 250 um. By default (None) it is now 0.3 times the size of the ellipses; a value in um is used as before. tests/test_drawing_defaults.py.
  - draw_borders of Scalar_field_RZ (B196): it used only the real part of the refractive index, so absorbing objects with the real part of the background, as the default mask of lens() (1 + 2.05j), had no borders. Now it uses ``|n|``, as the other frames.
  - normalize=True in the drawings (B197): it wrote '(normalized)' in the colorbar, but the values did not change. Now it is the same as 'maximum'. The components drawn together (Ix, Iy, Iz; Ex, Ey, Ez...) are divided by their common maximum, also with 'maximum', which divided each one by its own maximum: a weak component is drawn weak. Weak fields are also normalized to 1 (1e-6 was added to the maximum).
  - draw('fields') of Vector_field_X and Vector_field_Z (B198): it gave RuntimeError. Also some labels of the axes of the 1D drawings were written as 'r$I_x$'.
  - draw('param_ellipses') of Vector_field_Z (B199): it gave AttributeError. In X and Z, the axis of h (handedness) goes now from -1 to 1, not from -180 to 180.
  - 'intensities_rz' (B200): removed from the options of draw in Vector_field_X and Vector_field_XZ, where it does not exist. It is only in Vector_field_XY.
  - draw of Scalar_field_X and Scalar_field_Z (B201): with a kind that does not exist it drew an empty figure. Now it gives ValueError with the options.
  - CONF_DRAWING (B202): the vector drawings read the colors when diffractio was imported, so changes made after had no effect; the same with percentage_intensity, also in the scalar drawings. Now the values are read each time that a field is drawn.
  - 3D drawings in a separate window, jupyter_backend='window' (B204): when the window was closed it stayed in the screen, frozen, until the kernel was restarted. Now it disappears.
  - Refractive index of Scalar_field_XZ and Scalar_field_RZ (B203): it was always drawn in blue. Now it uses CONF_DRAWING['color_n'], and Scalar_field_RZ.draw('refractive_index', colormap_kind=...) uses the given colormap.
  - FPWPM and BWPM of Vector_field_XZ and Vector_field_XYZ, and degree_of_paraxiality (B205): when the window is a whole number of wavelengths, as is usual with dx = wavelength / 5, kz of the grazing plane wave could be 1e-7 k0 by rounding, and not 0, so it was not removed (B91) and Ez and H were wrong (``|Ez|`` = 36 instead of 0.15 in a Gaussian beam). Now utils_math.is_grazing uses a tolerance, ``|kz| <= 1e-5 k``. tests/test_grazing_kz0.py.
  - FWHM2D, and Scalar_field_XYZ.beam_widths(kind='FWHM2D') (B206): it returned the widths along x and y swapped, and with other number of points in x and y it was wrong or it gave IndexError.
  - FWHM1D (B207): the interpolation went in the wrong direction when the nearest point was at the other side of the level: up to 10 % of error with few points in the peak. It takes now the crossings nearest to the maximum, so the side lobes do not count, and it works with a peak cut by the window.
  - normalize(kind='intensity') (B208): it divided the field by the maximum intensity, so the new maximum was 1/I_max and not 1. In the vector fields, normalize changed E but not H (wrong Poynting vector): now both are divided by the same number.
  - transmitances_reflectances and transmitances_reflectances_kx (B209): T_TM was wrong with absorbing materials (metals): T + R was not 1.
  - Drawings of fresnel_equations and fresnel_equations_kx (B210): the phase of the reflected waves was always 0, and with kind='real_imag' the imaginary part was divided by degrees.
  - beam_width_1D(remove_background=True) and get_MTF_frequency (B211): the first one gave always TypeError. The second one took the nearest point: now it interpolates, and it gives None if the MTF does not cross the level, as its documentation said.
  - load_dxf (B212): it wrote temp.png in the working folder, and it left a figure open. Now it works in memory. A file with errors that cannot be repaired gives a clear ValueError.
  - reduce_to_1 (B213): it did not reduce the amplitudes greater than 1 with other phase than 0, or it removed their phase. Now the amplitude is 1 and the phase is kept.
  - Scalar_field_XY.rotate (rotate_image) (B214): the image was moved up to one pixel, it was deformed when the steps of x and y are different, and with the center of rotation in the first row or column the result was empty.
  - Scalar_field_X.filter and Scalar_field_XY.apodization (B215): filter divided the field by its average (it did not keep the amplitude) and moved it if x = 0 is not at the center. apodization replaced the field by the apodizer, instead of multiplying it.
  - get_edges, cut_function and find_local_extrema (B216): get_edges gave IndexError with more falling than raising edges. cut_function (chirped_grating with length) lost the last point and changed the input array. find_local_extrema lost the last extremum; now the ends of the interval are not extrema.
  - divergence, curl, discretize(kind='amplitude') and get_amplitude(sign=True) of utils_math (B217): divergence and curl were wrong and gave TypeError: now they take (Ex, Ey, Ez) with the arrays of Vector_field_XYZ. discretize returned None, and get_amplitude gave 0 for the positive values.
  - Scalar_mask_XY.set_amplitude(q=False, positive=False) (B218): the positive real values were changed to 0, and the negative ones were positive. Now the amplitude has the sign of the real part of the mask.
  - Scalar_mask_XZ.mask_from_array (B219): angle did not rotate the surfaces. Now they rotate around r0.
  - Scalar_mask_XZ.dots (B220): the indexes of x and z were swapped, so the points were in other positions or it gave IndexError, and the refractive index of the rest was 0. Now it is n_background.
  - Scalar_mask_XY (B221): bullseye without num_rings, circular_sector with an integer radius and hammer with only one size gave TypeError. The documentation of laguerre_gauss_binary asked for two widths, but w0 is only one number.
  - Scalar_mask_XY.dots_regular (B222): the indexes of x and y were swapped, so the points were in other positions or it gave IndexError.
  - Scalar_field_XY.MTF_radial (B223): with few frequencies, the rings without points were MTF = 0; now they are interpolated from the others. It made a drawing also with has_draw=False.
  - Scalar_field_XY.MTF_profile, MTF_profiles and profile_angle (B224): out of the window the value at the border was repeated. Now it is nan (fill_value in profile_angle), and without length the profiles of the MTF finish at the border of the frequencies.
  - Drawings of beam_width_4s and beam_width_2D (B225): the ellipse was rotated (a beam wide in x was drawn wide in y). The widths and the angle returned were correct.
  - Drawings with more than 1000 points in one axis (B226), in Vector_field_XZ and Scalar_field_XY: the points of one axis were reduced with the number of points of the other. With 5000 points in z and 100 in x, only 10 of the points in x were drawn. Now each axis is reduced with its own number of points.
  - scale in the drawings (B227): 'equal' gave RuntimeError in the drawings whose panels share the axes ('E', 'H', 'EH', 'E2H2' and 'param_ellipses'), where now it is as 'scaled', and '' gave ValueError in many drawings of Vector_field_XY and Vector_field_XZ.
  - Drawings of Vector_field_XY, Vector_field_XZ and Scalar_field_XY with more than 1500 points in both axes (B228): as in B226, the points of x were reduced with the number of points of y, and those of y with that of x.
  - Vector_field_XY.draw('fields') with more than 1500 points in both axes (B229): IndexError.
  - Some drawings modified the field (B230), since np.real(u) is a view of u: 'real_field' of Scalar_field_XY, 'real' of draw_several_fields, and 'E', 'H' and 'EH' of the vector fields with cut_value (now removed). draw_refractive_index(kind='real') of Scalar_field_XZ changed the refractive index of the absorbing objects to that of the background. The calculations made after the drawing used the modified values.
  - Labels of the drawings of vector fields (B231): 'EH' and 'E2H2' of Vector_field_XY with draw_z=False had the labels of x and y in other panels and the titles of E2H2 without the square, 'E2H2' ignored draw_borders, and 'E' and 'H' of Vector_field_XZ had no label in z. 'real_field' of Scalar_field_XY did not draw its title.
  - BPM of Scalar_field_XZ and Scalar_field_XYZ in a medium with refractive index different from 1 (B232): the diffraction was always that of vacuum, so the light diffracted n times more: in a graded index with n0 = 1.5 the period was 256 um instead of 314 um. Now n_background is the reference index, and there is a warning if, in most of the planes, more than half of the points are far from it (more than 10 %). With n_background = 1 (elements in air) nothing changes. tests/test_BPM_reference_index.py. Notebooks fresnel_lens (re-executed) and variable_refractive_index (now with WPM: its objects, with n from 1.48 to 4, are in air, and the focus of BPM was at a wrong position).
  - utils_drawing.draw_several_fields (B234): kinds='real_field', which was in its documentation, drew again the image of the previous field, without an error, and normalize=True did nothing. Now the kinds are 'intensity', 'amplitude', 'phase' and 'real_field' (or 'real'), one for each field or one for all, and the unknown ones give ValueError. It draws any number of fields (before, 6 at most), with the new option layout='2x2', and it returns the figure and the axes. Besides XY, it draws the scalar fields XZ and RZ (images) and X, Z and R (lines), also in the same figure; the XYZ and vector fields give a clear TypeError.
  - RS at z = 0 (B235), where the integral is singular: Scalar_field_X and Scalar_field_XY gave a field equal to 0, or nan, without a warning about it, and Scalar_field_XZ and Scalar_field_XYZ gave nan in that plane, so draw(logarithm=...) was white. Now it is the incident field, and this plane does not give the warning of the sampling. tests/test_RS_z0.py.
  - dxf of Scalar_mask_XY and Scalar_mask_XZ (B236): the size and the position of the drawing depended on the number of pixels: a piece of 300 um was drawn with 750 um, and it was shorter with more planes z. Now, in a mask with positions, the drawing is at the coordinates of the file, in its units (before, units was ignored), with a warning if it is out of the window: the programs that load .dxf files have to use a window according to the drawing. In a mask without positions, it fills the image. Notebooks dxf_XY and dxf_XZ.
  - transmitances_reflectances and transmitances_reflectances_kx (B237): T_TE was wrong when the first medium is absorbing: with n1 = 1 + 1j and n2 = 1, at normal incidence, it was 0.8 and T_TM 1.6. Now both are 1.6. The curves of their drawings are labelled T and R, and not t and r.
  - CZT and CZT_points of Scalar_field_X, and VCZT of Vector_field_X (B238): wrong at large angles, at any distance. The phase was k x x' / z, instead of k x x' / R with R = sqrt(x**2 + z**2): the light of the angle theta was at tan(theta') = sin(theta), so the pattern was compressed and it ended at 45 degrees. For a glass cylinder of 4 um, compared with the exact solution, the error was 5 % between 10 and 15 degrees and 44 % between 20 and 30 degrees. Now, at 10 mm, it is less than 1 % until 45 degrees (near the object it is larger: 11 % between 30 and 45 degrees at 0.2 mm), and the time is between 1.5 and 2 times the previous one. Near the axis the result does not change. In XY, see B241. Notebooks CZT, angular_far_field, blazed_grating, backpropagation and dammann_grating computed again: in the last one the efficiency of the 19 orders is now that of the paper, 0.7556 (before, 0.7497, and the difference was explained with a factor cos(theta)**3 that was an effect of the approximation). New tests in tests/test_CZT_vs_RS.py.
  - CZT of Scalar_field_XY and VCZT of Vector_field_XY (B241): wrong at large angles, at any distance, as in X (B238). The phase is now k (x x' + y y') / R, with R = sqrt(x**2 + y**2 + z**2), instead of k (x x' + y y') / z. For two squares of 1 um, until 60 degrees, the error was 47 % and now it is less than 1 %. The directions of the output points are not equispaced, and the sum is interpolated from equispaced directions (relative error 1e-7), which takes several times longer: 0.3 s for 1024 x 1024 points in the CPU, before 0.07 s. At small angles the method and the time are the same as before. Close to the focus of lenses with a high aperture, see B242. Notebooks dammann_grating, partial_coherent_source, vector_grating_xy and VCZT computed again: in the first one, the efficiency of the 19 x 19 spots is 0.568 (design 0.571, before 0.556).
  - CZT, CZT_points and VCZT, in X and XY, near the mask (B242): wrong in the focus of lenses with a high aperture, as the distance between the points was approximated. At 8 - 20 um of a lens with a radius of 12.5 um the error was between 15 % and more than 100 %. Now, when the error of the phase is larger than 0.1 rad, the sum of RS is computed without approximations: a convolution, also with FFTs, whose result is evaluated at the output window with the chirp z-transform. The difference with the direct sum of RS is less than 1e-6, and the time is similar (up to 3 times longer with large windows). The sampling limit is that of RS: the input step must be small enough for the field. In XY, very large output windows at short distances still use the approximation: check=True. As the method depends on the output window, a line and a plane can differ slightly (less than 1 % of the maximum in the tests). Notebooks computed again: VCZT, VCZT_vs_VRS, vector_grating_xy, fpz_lens, blazed_grating, focal_shift, angular_far_field, backpropagation and MTF; CZT and high_na_focusing also with new text. New tests in tests/test_CZT_near.py.
  - image of Scalar_mask_XZ (B243): with an image of another size than the mask, the refractive index had the size of the image, without any warning. Now the image is resized to fill the mask. With the same size, the result does not change.
  - dust of Scalar_mask_X (B244): the percentage returned was that of the clean area. Now it is that of the dust, as in dust_different_sizes. The mask does not change.
  - video of Scalar_field_XYZ (B245): with a wrong kind it returned a text and there was no video. Now it gives ValueError. tests/test_masks_image_dust_video.py.
  - dxf of Scalar_mask_XZ (B246): the drawing had the index n_background + n_max - n_min, wrong if n_min was not n_background. Now the drawing has n_max and the rest keeps its index, n_background in a new mask. n_min is not used: it gives a DeprecationWarning, and it will be removed in 2.2.
  - video of Scalar_field_XYZ (B247): the colors of kind='real' had the limits of the first plane, and black in kind='intensity' was the minimum of the first plane and not 0. Now the limits are 0 (or -maximum in 'real') and the maximum of all the planes. In video of Scalar_field_XZ the last plane was never included. tests/test_video_XYZ_scale.py.
  - mask_from_array of Scalar_mask_XZ: v_globals is removed, as it was never used. If it is given, it is an error (TypeError).
  - RS, CZT and CZT_points, VRS and VCZT with z < 0, in X and XY (B239): the field had the opposite sign, so propagating +z and then -z gave -u instead of u. The intensity was right. The inverse kernel (kernelRSinverse) changed the sign twice, in its factor and in z. If a program corrected this sign, the correction must be removed. New tests in tests/test_RS_negative_z.py.
  - CZT_angular (B240): the labels of the polar drawing were -2, -4 and -6 dB, and they are -20, -40 and -60 dB. In the cartesian drawing, and in that of CZT_points, the vertical axis is I/Imax, and not log10(I/Imax). The curves do not change. New tests in tests/test_CZT_angular_draw.py.
  - RS at the distance of get_RS_minimum_z could warn 'quality 1.00 < 1' by rounding. Notebook quality_factor: distances where RS clearly fails (a quarter of the minimum distance), as with the present criterion the previous ones gave good results.
  - README: GPU, and a section with notebooks to execute in Google Colab. psutil is not a dependency since 2.0. Button 'Open in Colab' in 14 notebooks (classical experiments, WPM, vector beams, FPWPM and BWPM), which work in Colab with the version of PyPI. talbot_effect does not open a window in Colab.
  - Notebooks with equations wider than the page (q_plate_segmented, gauss_beam, high_na_focusing and six more): they are now in several lines.
  - Notebooks with a better sampling, after their warnings: fresnel_biprism, surfaces, masks_xz_procedures, tutorial_xyz and RS. interactive_in_diffractio with the present sign of the rotations.
  - utils_optics.MTF_ideal(kind='2D') gave a RuntimeWarning above the cut-off frequency. The values are the same.
  - New tests of utils_optics, utils_dxf and utils_math against known results: tests/test_utils_optics.py, tests/test_utils_dxf.py and tests/test_utils_math_functions.py.


2.0.0 (2026-12-22)
--------------------------------
Stable state. It includes the changes published in main after 1.1.0.

* Improvements:

  - Vector_field_XZ.draw('streamlines'): lines of energy flow, tangent to the time averaged Poynting vector <S>, over the irradiance ``|<S>|``, as Fig. 11.14 of Born and Wolf (as Vector_field_XYZ.draw_poynting(drawing='streamlines') in 3D). By default the lines start in the first plane with the same power between neighbouring lines (seeds='power'), so each tube of the flow carries the same energy and the lines are closer where the flux is larger; also seeds='uniform' or given points, and add_seeds for the closed lines around vortices. Options num_streamlines, seed_z, color_lines, line_width, arrow_size. New utils_drawing.draw_streamlines (any vector field given by its components, e.g. an exact solution) and streamline_seeds.
  - Vector_field_XZ.draw('arrows'): an integer num_arrows (21 by default, as the ellipses of Vector_field_XY) is the number of arrows along the longest side, with the same separation along z and x (a square grid); before it was the same number along z and x, and in a long field the arrows, whose length is set by the smallest separation, were tiny. New width_arrow (0.004), and larger heads. Size, width and color of the arrows: size_arrow, width_arrow, color_arrows. A tuple num_arrows is still the number along z and x.
  - New frames with rotational symmetry, u(r) exp(i m phi): R (a plane: scalar_fields_R, scalar_sources_R, scalar_masks_R) and RZ (scalar_fields_RZ, scalar_masks_RZ), created with Diffractio(..., r=r) and Diffractio(..., r=r, z=z), with the angular order m (Diffractio(..., m=...)). The positions r are those of the quasi-discrete Hankel transform of order m (zeros of J_m, Guizar-Sicairos and Gutierrez-Vega 2004), which preserves the energy. Scalar_field_R: PWD (plane wave decomposition with the Hankel transform, exact, to a plane or to several planes, a Scalar_field_RZ; also Scalar_field_RZ.PWD, as in XZ and XYZ), axial_field and RS (Rayleigh-Sommerfeld on the axis and at a few radii, exact and without the repetitions of the window that the discrete spectrum has), field_at (any radius, r = 0 included), encircled_energy, to_XY. Sources: plane wave, Gaussian, Laguerre-Gauss (vortex of charge m), Bessel, spherical wave. Masks: circle, ring, lens, Fresnel and diffractive (kinoform, multilevel) lenses, axicon, thin element. Scalar_field_R.WPM(fn, zs) propagates without storing the planes (only the final field, a region, the axis and the maximum, as Scalar_field_X.WPM and Scalar_field_XY.WPM); with fn constant it is the same as PWD. Scalar_field_RZ.WPM is the Hankel-WPM of Schmidt et al., Opt. Lett. 42, 1612 (2017): about 6 s for 4000 x 400 points, where Scalar_field_XYZ.WPM with the same sampling would need about 400 GB. Scalar_mask_RZ defines objects of revolution with the names of Scalar_mask_XYZ (sphere, cylinder, lens, aspheric_lens, layer) and diffractive_lens. tests/test_scalar_fields_RZ.py.
  - R and RZ in the GPU: Scalar_field_R.PWD, WPM, axial_field and RS, and Scalar_field_RZ.PWD and WPM accept device ('cpu', 'gpu', 'gpu:N'; None: the default device), as the algorithms of XZ and XYZ. The matrix of the Hankel transform is copied once to the GPU and the field stays there; the refractive indexes of each plane are found in the CPU (N values). The product by the matrix uses the fastest form of each device: in the CPU T @ x.T (T is symmetric; with OpenBLAS x @ T was 3 to 17 times slower for a few rows), in the GPU groups of 4 rows. Hankel-WPM of a lens, 4000 x 400 points: 15.9 s before, 3.4 s now in the CPU and 0.5 s in the GPU (RTX 4060 Laptop). PWD with many planes is a product of large matrices in double precision, which consumer GPUs compute slowly: there the GPU gains little. PWD of several planes and Scalar_field_RZ.WPM in the GPU work in groups of planes (num_planes). The kernel of Scalar_field_R.RS and axial_field is computed with numexpr in the CPU (all the threads): RS at 101 radii of a field of 4000 points, 4.5 s before, 2.4 s now and 0.14 s in the GPU. tests/test_RZ_gpu.py.

  - lens of Scalar_mask_X and Scalar_mask_XY with kind='paraxial' (default, phase -k r**2 / (2 f)) or 'hyperbolic' (phase -k (sqrt(r**2 + f**2) - f)): a lens without aberrations, that focuses at f with exact propagation (RS, CZT, VRS) and any numerical aperture; the paraxial phase has spherical aberration at large apertures (numerical aperture 0.45: the focus moves more than 2 %). tests/test_lens_hyperbolic.py.

  - Unified API: Diffractio('scalar' | 'vector', 'source' | 'mask' | 'field', x=..., y=..., z=..., wavelength=...). The frame is deduced from the axes given. Invalid combinations or typos raise ValueError instead of returning an empty object.

  - Documentation notebooks create objects with Diffractio(...) instead of importing each class (Scalar_mask_XY, Vector_source_XY, ...).

  - from diffractio import Diffractio (loaded only when used, so importing units stays fast). Diffractio(..., axes='XY') creates an object without coordinates (for dxf), and Diffractio.load(filename) returns a saved object with its own class.

  - Code style: ruff format with line length 120 (ruff.toml).

  - Scalar_field_XYZ.draw is the 3D drawing with pyvista (it was draw_XYZ), as draw of the X, XY and XZ fields draws their own dimensions; draw_XY, draw_XZ and draw_YZ are the 2D profiles. draw_XYZ still works with a DeprecationWarning and will be removed in 2.1. New kinds 'amplitude' and 'phase' in draw, save_html and video_slices: the phase in degrees, with a cyclic colormap and a fixed range (-180, 180), and 0 where the intensity is below percentage_intensity of its maximum (option of draw, as in the XY and XZ drawings; by default CONF_DRAWING['percentage_intensity']); only in the drawings of planes ('slices', 'projections', 'slider'), since a cyclic quantity has no sense as a volume or an isosurface (ValueError).
  - Phase drawings (Scalar_field_XY.draw, Scalar_field_XZ.draw, Scalar_field_XYZ.draw_YZ and draw): the pixels without light (intensity below percentage_intensity of the maximum) are drawn in gray, CONF_DRAWING['color_no_light'] = 'lightgray', and not as phase 0, which has a colour of the cyclic colormap. New utils_drawing.phase_colormap.
  - draw_XYZ(..., jupyter_backend='window'): separate vtk window, as in a .py, also inside a jupyter notebook (pyvista creates the plotter off screen in a notebook, so jupyter_backend cannot open a window).

  - Scalar_field_XYZ.video_slices(filename, drawing='slices' | 'projections', normal='z', num_frames, ...): gif (or mp4 with ffmpeg) with the plane normal to the axis normal moving through the field, forward and back so that it loops without jumps. The gif has one palette for all the frames (4 times smaller). docs/images/make_readme_images.py regenerates the figures of README.rst with it. README.rst shows the rotating glass star of the example rotating_objects_xz, larger, with red light and with red, green and blue light (one WPM per wavelength and one color channel each, with a dispersive glass).
  - Vector_field_XYZ.draw(kind, drawing, ...): 3D drawing with pyvista of a magnitude of the vector field: 'intensity', 'intensity_x', 'intensity_y', 'intensity_z', 'energy_density', 'irradiance' (both need H) and 'refractive_index', with all the drawings of Scalar_field_XYZ.draw ('volume', 'clip', 'slices', 'projections', 'slider', 'isovalue'), logarithm and draw_borders. Vector_field_XYZ.save_html and Vector_field_XYZ.video_slices save these magnitudes in an interactive html and in a gif (or mp4), as those of Scalar_field_XYZ. Vector_field_XYZ.draw(kind='intensities'): ``|Ex|^2``, ``|Ey|^2`` and ``|Ez|^2`` in three panels ('slices' or 'volume') with their common maximum, so a weak component is drawn weak, and the cameras linked (utils_drawing3D.draw_panels). The titles of the 3D panels have the same size also with letters below the line (y, p).
  - Vector_field_XYZ.draw(kind='stokes'): Stokes parameters of the transverse field, S0, S1, S2 and S3, in four panels ('slices' or 'volume') divided by the maximum of S0; S1, S2 and S3 with sign, between -1 and 1, with a diverging colormap (cmap_signed, 'seismic') and their own colorbar, transparent at 0 in 'volume'. utils_drawing3D.draw_panels(signed=...) draws components with sign.
  - Vector_field_XYZ.draw_poynting(drawing='arrows' or 'streamlines'): 3D drawing of the time averaged Poynting vector <S> (needs H), with arrows (one every some pixels, through the centre, where ``|<S>|`` is above percentage_intensity of the maximum of its plane z, of the same length or proportional to ``|<S>|``) or with the streamlines of the energy flow from the plane seed_z, colored by ``|<S>|`` (also in logarithmic scale). The drawing is made in the scaled coordinates, so the arrows and the tubes are not deformed. utils_drawing3D.vector_arrows, vector_streamlines and draw_vectors draw any vector field of a XYZ field.
  - Vector_field_XYZ.draw_ellipses(z0s, color='intensity' or 'handedness'): 3D drawing of the polarization ellipses E(t) = Re(E exp(-i w t)) in some planes z, out of the plane XY when Ez is not 0 (transverse=True: only Ex, Ey), one every some pixels where ``|E|^2`` is above percentage_intensity of the maximum of its plane, all of the same size, with a cone for the sense of rotation (none for linear polarization). Colored by ``|E|^2`` or by S3 / ``|E|^2`` (the sign of S3 of draw(kind='stokes')); x_limits and y_limits restrict the ellipses and the drawing to a region (a small focus). utils_drawing3D.polarization_ellipses and draw_ellipses.

  - Lighter installation and faster import (about 3.1 s to 2.0 s): pip install diffractio installs only numpy, scipy, matplotlib, numexpr, Pillow, psutil and py_pol. Optional extras: 3d (pyvista), dxf (ezdxf), excel (pandas, openpyxl), slm (opencv-python, screeninfo), notebooks (ipykernel, ipywidgets, ipympl, PySide6) and all. Their modules are imported only by the functions that use them (utils_common.import_optional), with an error that says which extra to install. Removed unused traitlets, nodejs and python-ffmpeg.

  - Python 3.10 or later is required.

  - GPU (first step): new module diffractio.backend. Scalar_field_X.fft/ifft, Scalar_field_XY.fft/ifft and Vector_field_XY.VFFT/IVFFT accept device='cpu' | 'gpu' | 'gpu:N' (None: the default device, set with backend.set_default_device). The fields keep NumPy arrays; the GPU (CuPy, optional: pip install cupy-cuda12x) is used only inside the algorithm. In the CPU the FFTs use scipy.fft with several threads (backend.set_num_threads). VFFT and IVFFT use less memory and compute each inverse FFT once (IVFFT computed them twice).

  - GPU, Rayleigh-Sommerfeld: Scalar_field_X.RS, Scalar_field_XY.RS (device=), Scalar_field_XZ.RS and Scalar_field_XYZ.RS (device=, num_planes=). Same fields as the CPU (1e-13). The CPU is also faster: X 10^6 points from 0.69 s to 0.20 s, XZ 10^5 x 128 from 2.2 s to 0.41 s, XY 1024x1024 from 0.51 s to 0.10 s, XYZ 256x256x64 from 1.6 s to 0.24 s (num_processors=1). The convolution is padded to a fast FFT size (backend.fast_len) instead of 2N-1; the kernel is built by broadcasting, without meshgrid, and in the CPU it is evaluated with numexpr (all the threads, 10x faster); the FFTs are computed on the same array (overwrite_x) and the GPU memory is freed at the end (4096x4096 with less than 4 GB in the GPU). XYZ.RS computes the FFT of u0 once and the planes z in groups (num_planes: from the free memory, halved if the GPU runs out of memory). In X and XZ the Hankel function of the kernel is J1 + i Y1 (backend.hankel1: exact, 3x faster than scipy.special.hankel1 in the CPU and 16x faster in the GPU). XZ.RS computes the FFT of u0 once; in the CPU it keeps the threads (num_processors), in the GPU it computes groups of planes. New functions RS_planes (scalar_fields_X and scalar_fields_XY), used by X/XZ and XY/XYZ, and backend.group_size and backend.compute_in_groups. On an RTX 4060 Laptop, 5x the CPU of 24 threads in X and about 2x in XZ, XY and XYZ (double precision is slow in consumer cards). Notebook functioning/gpu_rs.ipynb.

  - GPU, chirped z-transform: Scalar_field_X.CZT, Scalar_field_X.CZT_points and Scalar_field_XY.CZT accept device='cpu' | 'gpu'. New function utils_math.chirp_z_sum (Bluestein), for equispaced input and output grids of any size and position, in the CPU or in the GPU, with fast FFT sizes; the planes z are computed in groups (backend.group_size). The CPU is also faster: X 10^6 points from 0.69 s to 0.14 s, XY 2048x2048 from 0.56 s to 0.16 s, XYZ 256x256x32 from 0.26 s to 0.12 s. On an RTX 4060 Laptop, 3 to 8x the CPU. Bluestein_dft_x and Bluestein_dft_xy are no longer used.
  - GPU, vector chirped z-transform: Vector_field_X.VCZT and Vector_field_XY.VCZT accept device='cpu' | 'gpu', with the same output windows and returned types as CZT (internal functions scalar_fields_X.CZT_planes and scalar_fields_XY.CZT_planes). Times with Ez correct (4 CZT in XY): X 10^6 points from 1.61 s (before the changes in CZT) to 0.42 s in the CPU and 0.06 s in the GPU; XY 1024x1024 from 0.37 s to 0.11 s in the CPU and 0.05 s in the GPU. Vector_field_X.VCZT no longer has the argument yout, which was not used.
  - GPU, beam propagation method: Scalar_field_XZ.BPM and Scalar_field_XYZ.BPM accept device='cpu' | 'gpu' and num_planes. The loop (scalar_fields_XZ.step_by_step) is shared by XZ and XYZ: each step needs the previous one, so the planes are computed one after another, but blocks of planes of n and u are moved together to the device and the field stays in it. Same result in the CPU (identical to the previous version). On an RTX 4060 Laptop: XYZ 256x256x128 from 0.47 s to 0.25 s, 512x512x256 from 4.7 s to 2.8 s, XZ 65536x1024 from 2.3 s to 1.1 s; small XZ fields are faster in the CPU (4096x1024: 0.12 s in the CPU, 0.18 s in the GPU). In XYZ most of the time is spent moving n and u between the CPU and the GPU, as the planes z are not contiguous in the arrays (y, x, z).
  - GPU, wave propagation method: Scalar_field_X.WPM, Scalar_field_XY.WPM (device=), Scalar_field_XZ.WPM and Scalar_field_XYZ.WPM (device=, num_planes=). New function scalar_fields_X.WPM_step (one step of Schmidt et al. 2016 in the device: one FFT of the field and one inverse FFT for each refractive index of the plane) and scalar_fields_XZ.step_by_step, the loop of BPM and WPM in XZ and XYZ (it replaces BPM_steps). In X and XY the field stays in the device and only the stored parts (global view, ROI, axis, plane of maximum intensity) are moved to the computer. utils_math.WPM_damping accepts xp. Same result in the CPU (1e-10). On an RTX 4060 Laptop: X 10^5 x 1000 from 7.6 s to 1.3 s, XY 1024x1024x200 from 14.7 s to 3.3 s, XY 2048x2048x100 from 32 s to 6.8 s, XYZ 256x256x128 from 1.26 s to 0.60 s; small XZ fields are faster in the CPU (4096x1024: 0.36 s in the CPU, 0.57 s in the GPU). XZ.WPM with kind='scalar' is only computed in the CPU.
  - GPU, vector wave propagation method: Vector_field_XZ.FP_WPM, Vector_field_XZ.BWPM, Vector_field_XYZ.FP_WPM and Vector_field_XYZ.BWPM (device=, num_planes=). New function vector_fields_XZ.wpm_planes, the loop of a pass of FPWPM in XZ and XYZ (blocks of planes in the device, as step_by_step), and vector_fields_XZ.schmidt_kernel (one kernel for each pair of refractive indexes): FP_WPM is now a pass of _wpm_pass without reflections. The kernels (FP_PWD_kernel_simple, FP_WPM_schmidt_kernel, BWPM_kernel_simple, BWPM_schmidt_kernel, _propagate_in_layer) accept bk (None: CPU); the FFT of the incident field is computed once for all the pairs of indexes, the pairs that are not in the plane are skipped, and the reflection only computes Ex and Ey. utils_optics.fresnel_equations_kx accepts xp. Same result in the CPU (1e-10; references 22/22). On an RTX 4060 Laptop: XYZ 512x512x128 FP_WPM from 20.2 s to 5.2 s and BWPM from 47.4 s to 14.5 s, XZ 32768x512 FP_WPM from 6.6 s to 2.5 s and BWPM from 15.5 s to 6.3 s; small XZ fields are faster in the CPU (2048x512: FP_WPM 0.45 s in the CPU, 1.5 s in the GPU).
  - CZT and VCZT (X and XY): new argument check=False. With check=True the result is compared with the direct sum of RS (exact kernel) at a few output points (32 in X, 5x5 in XY) of the plane with the smallest ``|z|``, and a warning is given if the error is larger than 5 %: z is too short for the approximation of CZT. It costs about as much as CZT (more for large fields in X), so it is off by default. The sampling criterion of RS (RS_quality) does not detect this error, which does not depend on the sampling step. The warning points to the line of the user (new function utils_common.warn_user). New section on the validity of CZT in tutorial_scalar/algorithms/CZT.ipynb.

  - Parallel Rayleigh-Sommerfeld propagation (RS) in scalar XZ and XYZ with threads instead of processes: up to 13x faster than the previous default. num_processors is now the number of threads.

  - WPM (scalar XZ and XYZ) faster when the refractive index has many different values: one forward FFT per plane instead of one per index, and in XY/XYZ the indexes are propagated with threads (num_threads in WPM_schmidt_kernel). Same field as before; up to 4.8x faster in XYZ with 121 indexes per plane, 1.3x in XZ with a continuous index. The cost still grows with the number of indexes (Brenner 2017): discretize continuous indexes.

  - WPM (scalar X, XY, XZ, XYZ) warns before propagating when the estimated time is longer than 30 s (one thread of a normal computer) and some plane has more than 16 different refractive indexes, suggesting discretize_refractive_index. New utils_math.num_refractive_indexes and warn_WPM_cost.

  - execute_multiprocessing: on Linux, functions defined in a notebook also work with Python 3.14. If a worker process dies, a clear RuntimeError is raised instead of hanging.

  - oversampling works in all scalar frames (X, Z, XY, XZ, XYZ), with one factor per axis and new_field. Each pixel is divided into subpixels centred inside it.

  - PySide6 replaces PyQt5 for external windows ('%matplotlib qt').

  - Continuous integration (GitHub Actions) runs again: the runner installs the system libraries that PySide6 and pyvista need (libEGL, libGL) and draws off screen. Tests also run on the v2 branch.

  - Continuous integration with Python 3.13 and 3.14, the versions announced in the classifiers of setup.py (before 3.10 to 3.12).

  - requirements_dev.txt with build (tests/test_packaging.py builds the sdist and the wheel; without it the test was skipped in the CI) and pytest-timeout: pytest.ini gives each test 600 s, so a test that hangs (a window, a drawing) fails instead of stopping the run.

  - One configuration of pytest, pytest.ini of the root (testpaths = tests, qt_api = pyside6, timeout, filterwarnings). There were three: tests/pytest.ini, used with pytest tests (only qt_api), the pytest.ini of the root, used by the CI (only filterwarnings), and [tool:pytest] of setup.cfg, never read (collect_ignore is not an option of the configuration). The CI and the local runs had different options.

  - tests/test_packaging.py failed in the CI with Python 3.12 to 3.14: python -m build --no-isolation uses setuptools of the environment, which is not installed by default since Python 3.12. setuptools added to requirements_dev.txt; the test is skipped without it, and shows the output of build if it fails.

  - Workflow notebook-check.yml removed: it ran only on main, with 10 s for each cell and continue-on-error, so it always passed without checking the notebooks.

  - Vector_field_XY.VRS: Ez is now the convolution of Ex0 and Ey0 with dG/dx and dG/dy (Ye et al. 2013, kernels kind='x' and 'y'), which depend on the direction from each input point to each output point. Before, the input field was multiplied by X/r with the input coordinates and propagated with the kernel kind='0': Ez had errors of 1-2 % for focused beams and was wrong for radial polarization, and the field did not satisfy div E = 0. With new_field=True the input field is no longer changed (it took the axes of the output). VRS accepts device='cpu' | 'gpu'.

  - Vector XZ: BWPM algorithm, FP_WPM revised, drawing of the electric field E.

  - Vector_field_XYZ.BWPM: bidirectional propagation in 3D, with the 2x2 reflection matrix of Wende et al. 2023 (eqs. 8-9), which couples Ex and Ey when the plane of incidence is not xz or yz, and the same multiple reflections (num_iterations, tolerance, solver) as in XZ. The round trips do not keep Ez and H, to save memory.

  - WPM in structures of high contrast narrower than a few wavelengths (a glass rod or waveguide in air): WPM has a spurious mode at their boundaries, which grows along z (B74). The propagation methods warn when the power grows, which is not physical: scalar WPM (X, XY, XZ, XYZ) with sum ``|u|^2``, and vector FP_WPM and BWPM (XZ, XYZ) with the flux of the Poynting vector at the homogeneous planes. New argument kappa (default 0): damping of the plane waves close to the cut-off of the lowest refractive index (Schmidt et al. 2016, sec. 2.2), which removes this mode but also part of the light at high angles. Tests in tests/test_WPM_stability.py.
  - WPM (scalar XZ and XYZ) and FP_WPM and BWPM (vector XZ and XYZ) warn when dz is too large for the inclined or curved surfaces of the object (B75, Brenner and Singer 1993, Eq. 11): WPM takes the refractive index constant in each step, so these surfaces become a staircase, and with dz not small compared with wavelength / delta_n the result was wrong without any warning (a glass lens in air, wavelength 0.555 um, had no focus with dz = 1 um). The warning is given when dz > wavelength / (10 delta_n), with delta_n the largest jump of the refractive index where the edge of the jump moves laterally from one plane to the next; slabs, walls along z, thin masks (add_thin_mask) and structures that do not change along z give no warning. With verbose=True the sampling (dz, delta_n and the recommended dz) is printed also when dz is fine. The fraction is utils_math.WPM_SAMPLING_DZ_FRACTION. New utils_math.warn_WPM_sampling; tests/test_WPM_sampling_warning.py.

  - Vector_field_XZ.BWPM with multiple reflections: num_iterations round trips (forward and backward passes), tolerance, and solver='series' (Wende et al. 2023) or 'gmres', which also converges when many reflections add in phase (Bragg mirrors), where the series diverges. E.BWPM_iterations gives the number of iterations done. num_iterations=1 (default) is one reflection at each interface.

  - Vector X: VCZT (chirped z-transform).

  - Scalar X: CZT_angular and CZT_points for angular far field, with linear or logarithmic representation.

  - MTF rewritten for scalar X and XY: MTF_ideal, MTF_profiles, MTF_radial, cut frequency.

  - New masks:

    - XZ: shaped_slit, polygon, slit_vertex, super_ellipse, blazed_grating, multilevel_grating.

    - X and XY: super_gauss, super_gauss_circular, super_gauss_square.

  - New sources X and XY: super_gauss_beam and partial_coherence.

  - Scalar XZ: profile_transversal can return a Scalar_field_X (new_field).

  - Units: m and km.

  - degree_of_paraxiality(kind='flux' | 'energy') in Scalar_field_X, Scalar_field_XY, Vector_field_X and Vector_field_XY (from the plane wave spectrum), and in Vector_field_XZ and Vector_field_XYZ (P(z) from E and H). 'flux': mean cosine of the plane waves weighted with their energy (El Gawhary and Severini, Opt. Lett. 33, 1360, 2008); 'energy': (W_t - W_z) / W_t (Wang and Li, Phys. Lett. A 376, 1714, 2012).

  - encircled_energy(radii, r0, power) and radius_encircled_energy(fractions, r0, power) in the scalar and vector fields X, XY, XZ and XYZ: fraction of the power inside a circle (a slit in 1D, a square with shape='square'), and the radius that encloses a fraction (86.5 % gives the 1/e^2 radius of a Gaussian beam). power can be the field before focusing, since the power inside the window overestimates the encircled energy. Trapezoidal rule in the radius.

  - save_data and load_data in .h5 (HDF5, optional package h5py: pip install "diffractio[h5]"), as well as .npz and .mat: for large fields (no limit of 2 GB per array as in .mat), compressed, and readable from MATLAB (h5read), Julia, C or HDFView. New module utils_save, shared by all the fields, masks and sources (it replaces save_data_common and load_data_common of utils_common). The files have no pickle (safe to open, and they do not depend on the names of the Python classes): the arrays are stored with their names, and the other attributes, the description, the date of saving and the version in a JSON text. The meshgrids X, Y, Z (as large as the field in XY) and CONF_DRAWING are not stored: they are rebuilt when loading. Objects inside the object (u0 of a mask) are kept. Old .npz files can still be loaded.

  - Scalar_mask_XYZ.stl(filename, refractive_index, scale, r0, rotation, ...): scale multiplies the coordinates of the file (scale=mm for files in mm), r0 moves the centre of the object, and rotation turns it with the same dictionary and conventions as the other XYZ masks (sphere, cube, cylinder...). It reads also .obj, .ply, .vtk and the other formats of pyvista. New function utils_drawing3D.inside_mesh (points of a XYZ grid inside a closed surface).

  - Scalar_mask_XYZ.cad(shape, refractive_index, scale, r0, rotation, ..., tolerance): masks from solids made with build123d (a CAD library in Python: boolean operations, fillets, extrusions, revolutions, freeform surfaces), from .step and .brep files of CAD programs, and from meshes (.stl, .obj, .ply or pyvista). The solid is triangulated in memory (utils_drawing3D.shape_to_mesh, the points repeated at the seams are merged) and the points inside are found with VTK. A lens of build123d gives the voxels of Scalar_mask_XYZ.lens except 0.2-0.6 % at the surface. stl(filename, ...) is the same as cad(filename, ...). Optional extra: pip install "diffractio[cad]" (build123d needs numpy 2 or later).

* Fix bugs:

  - 3D drawings of the refractive index of Scalar_field_XYZ (drawing='slices', 'projections' and 'slider', B158): since the 3D planes were drawn without light (the color is the value), the background n = 1 had the first color of the colormap, white, as the window, and the planes could not be seen. The 3D planes of the refractive index are shaded again by the light (gray); those of the fields and the flat panels of 'projections' are not. Notebooks with these drawings executed again; in wpm_bpm_xyz the drawing of BPM had an old output (focus at the back of the sphere, as WPM), and the text explains now why BPM, paraxial, puts the focus inside the sphere of n = 2. Test in tests/test_drawing3D.py.
  - 3D drawings of Scalar_field_XYZ (refines B158): with light, the vertical planes facing away were gray. Now all the planes (refractive index and fields) are drawn without light, the color is the value, and each plane, 3D or flat, has a thin border, so the white background n = 1 is seen against the window. New _fit_view: the camera of each panel frames what is drawn (objects, planes and title) without the colorbars and sliders; reset_camera of pyvista used the bounding sphere and left wide margins, the drawings looked small. In 'projections' the colorbar of the 3D panel is vertical, at its right, where the panel has room. Tests in tests/test_drawing3D.py.
  - Counter of the propagations with verbose (WPM, BPM, PWD, RS of XZ, polychromatic): it did not end its line, so the next message was written after it ('WPM: 1023/1023Time = ...'), and the counters of XYZ and XZ stopped one step before the end. New utils_common.print_progress: it overwrites the line and ends it at the last step. tests/test_print_progress.py.
  - CZT (Scalar_field_X and Scalar_field_XY) gives the same complex field as RS far enough from the mask. Before, the field was shifted one pixel (B10: Bluestein took the output one position later, with an output step (xend - xstart) / N instead of / (N - 1)) and it had an extra global phase, exp(i (kz - 3 pi / 4)) in X and exp(ikz) in XY, with the opposite sign for negative z in XY (B100: the phase kz was in the two RS factors of the kernel). The intensity was right, but not chaining CZT or adding the field to others. The input grid does not need to be centred, and CZT with one output point or line gives the same values as the full plane. New tests/test_CZT_vs_RS.py.
  - VCZT (Vector_field_X and Vector_field_XY): Ez is now -(RS_x[Ex0] + RS_y[Ey0]), as in VRS. The kernel dG/dx is dG/dz (x - x') / z, so RS_x[Ex0] = (x CZT[Ex0] - CZT[x' Ex0]) / z, exactly, with two more CZT. Before, Ez was the CZT of Ex0 x' z / r^2 (+ Ey0 y' z / r^2), with the input coordinates only (the same error as B99 in VRS): Ez had relative errors close to 100 % (much smaller than the right value) and the field did not satisfy div E = 0 (B101). Now VCZT gives the same Ex, Ey and Ez as VRS (error < 1e-2 at 3 mm). New tests/test_VCZT_vs_VRS.py.

  - utils_math.filter_edge_1D and filter_edge_2D were larger than 1 at one side with an odd exponent (negative base). Now they use the absolute value: a super-Gaussian, symmetric for any exponent. New tests/test_filter_edge.py.

  - Scalar_field_XZ.draw(kind='refractive_index') printed 'bad kind parameter' instead of drawing the refractive index; now it calls draw_refractive_index, as in Vector_field_XZ. Notebook WPM uses it. New tests/test_draw_refractive_index_XZ.py.

  - surface_detection of Scalar_field_XZ, Scalar_field_XY, Scalar_field_XYZ, Vector_field_XZ and Vector_field_XY uses one common function, utils_optics.detect_surfaces(n, axes, mode, min_incr), with the same defaults in all of them (mode=1, min_incr=0.01). mode=1 (numpy.diff) puts one point at each step of ``|n|``, along each axis, at the midpoint between the two pixels: the borders drawn with draw_borders=True are one pixel thick instead of two, and have no shift of half a pixel. Fixed: XYZ raised ValueError with mode=1 (B106) and returned x instead of y; XY (a plane cut from an XYZ field) returned x and y swapped; with the previous defaults (numpy.gradient, min_incr=0.1) steps of n smaller than 0.2 were not detected; Vector_field_XY.refractive_index_from_scalarXY passed an argument that does not exist. New tests/test_surface_detection.py.

  - Scalar_field_XZ.smooth_refractive_index moved n (B98): fftshift after the convolution and kernels not centred on a pixel (the focus of a lens moved one pixel); type 2 used pixels_filtering as sigma in um, not in pixels; type 1 swapped the names of the axes; the docstring swapped the directions of types 2 and 3; the convolution was circular (it mixed the opposite edges of the window). Now the kernels are centred and in pixels (box of 2 pixels_filtering + 1 pixels along z for types 1 and 3, Gaussian of sigma pixels_filtering along x for type 2) and the edges are extended (scipy.ndimage, mode 'nearest'). The docstring says that it is for BPM: with WPM the smoothed index makes the computation very slow, discretize_refractive_index is better. New tests/test_smooth_refractive_index.py.

  - FP_WPM and BWPM (XZ and XYZ) increased the power of TM light in lenses of high contrast (B103): a plane wave evanescent in the medium of a pixel (no flux) was transmitted as a propagating wave in the next plane, with ``|t_TM a|`` close to 2 near the cut-off, so power was created at each step (x9 in 300 um for a cylinder of n = 1.5 in air; TE was not affected, ``|t_TE|`` is close to 0 there). Now those plane waves are removed (the growth falls to 24 %; the rest is the spurious grazing mode, which kappa removes, see the docstring). New tests/test_FP_WPM_evanescent.py.
  - FP_WPM and BWPM (XZ and XYZ) lit the shadow of a metallic screen (B112, regression of B103): in a metal, Re(n) < Im(n), the removal of the plane waves evanescent in the medium of the pixel (k_perp > Re(n) k0) left only k_perp ~ 0, so the pixels behind the screen got the mean field of the whole plane (``|E|^2`` = 1.45 instead of 0.01 for n = 0.01 + 50j). Now that removal applies only to dielectrics, Re(n) > Im(n). New tests/test_FP_WPM_metal_screen.py.
  - Scalar_field_XYZ.draw_YZ (B113): only the intensity was transposed, so kind='phase' failed (IndexError) when len(y) != len(z) and kind='amplitude' was drawn with z vertical; kind='real' took the 3D field (TypeError) and had no colormap. The phase is not normalized and has the range (-180, 180). New tests/test_phase_no_light.py.
  - Scalar_mask_X.gray_scale and Scalar_mask_XY.gray_scale: strips of the same width (they differ at most in one point; before 63 to 65 points for 1024/16), complex field as the other masks (it was float), ValueError when there are more levels than points (levels were lost without warning), and new option kind='amplitude' (default, levels of ``|t|``) or 'intensity' (levels of ``|t|^2``). New utils_math.gray_levels and tests/test_gray_scale.py.
  - has_edges is now absorbing_edges in BPM and WPM (X, XY, XZ, XYZ) and in FP_WPM and BWPM (XZ, XYZ): the name says what it does (an absorbing mask at the edges of the window; it is not a PML). has_edges still works with a DeprecationWarning and will be removed in 2.1. Notebook functioning/has_edges renamed to functioning/absorbing_edges. New utils_math.absorbing_edges_option and tests/test_absorbing_edges_name.py.
  - absorbing_edges='outside' in all the propagations with absorbing edges: BPM and WPM of Scalar_field_XZ and Scalar_field_XYZ, FP_WPM and BWPM of Vector_field_XZ and Vector_field_XYZ, and WPM of Scalar_field_X and Scalar_field_XY (without storing). The window is extended in x (and y) by utils_math.OUTSIDE_FACTOR (1.5 by default, read at each call, so it can be changed before a propagation), with the refractive index of its edges (an object that reaches the edge continues) the incident field continued out of the window (utils_math.extend_field: amplitude of the edge, phase with its local slope, so that a plane wave that fills the window is not cut by its edges, which diffract into it) and zero sources in the added part; the absorbing mask falls in the added part and the field is cut to the window. The whole window keeps the right field (error < 1e-6 against a window 4 times wider, also near the edges, where absorbing_edges=True absorbs the light that leaves the window), at the cost of OUTSIDE_FACTOR times more points (squared in XYZ). In small windows (tens of points) the thin mask leaks (~1e-4 with 1.5); OUTSIDE_FACTOR = 2 gives < 1e-8. New tests/test_absorbing_edges_outside.py; section in notebook functioning/absorbing_edges.
  - Scalar_field_XZ.smooth_refractive_index(draw_check=True) (B114): the differences of n were drawn transposed (array (z, x) with z in the horizontal axis), type_filter=3 failed (positions x drawn against z), and an unknown type_filter gave UnboundLocalError; now ValueError. Tests in tests/test_smooth_refractive_index.py.
  - Rotations of the XYZ masks checked against scipy.spatial.transform.Rotation: kind='axis' is an active rotation with the right-hand rule (Rotation.from_rotvec) and kind='point' with angle=(psi, phi, theta) is Goldstein z-x-z (Rotation.from_euler('ZXZ', [phi, theta, psi])); a positive angle in XY (counterclockwise) is a positive rotation around +z in XYZ, as XZ around +y. Docstrings with the order of the angles (the third one was called sigma); new tests in tests/test_masks_XYZ_rotation.py.
  - Vector_field_XY.draw(kind='param_ellipses') (B115): it called polarization_ellipse, which does not exist, and the option in config was ' param_ellipse' (with a space), so the test and the notebook asked for a kind that XY did not know and draw only printed a message. Now 'param_ellipses' as in XZ ('param_ellipse' also works). Vector_field_XY.draw and Vector_field_XZ.draw raise ValueError with an unknown kind (two notebooks had typos that were silently ignored: tutorial_vector_XY_draw and vector_grating_xy). The azimuth theta of the ellipse (-90..90 degrees) is drawn in this range in XY and XZ (it was -180..180). Draw_Vector_XY_Options and Draw_Vector_XZ_Options with all the kinds. New tests/test_vector_param_ellipse.py.
  - Colorbars of the vector drawings (Vector_field_XY and Vector_field_XZ) with the magnitude and its units (SI: E in V/m, H in A/m, ``|E|^2`` and Stokes in V^2/m^2, S in W/m^2, u in J/m^3, angles in degrees), or 'log, N decades' or 'normalized' when the values have no units: new utils_drawing.colorbar_label and UNITS. One format for the axes, x/y/z (um) (there were four). All the colorbars are horizontal, below the images, with the same thickness (new utils_drawing.add_colorbar): one for the figure when the images share the scale, one for each row when the rows have different units (E and H in EH and E2H2, before vertical or one for both), one under each image when each image has its own (fields, stokes, param_ellipses, which had one, of h, for A, B, theta and h); refractive_index, directions and arrows had vertical colorbars. They do not cover the labels of the axes. New tests/test_vector_draw_labels.py.
  - Vector_field_XZ.draw('phases') hid the phase of Ey where Ex had no light: the intensity of Ex was used for Ey (B116).
  - Symmetric color limits of signed fields used max instead of ``max|.|`` (B117): a component mostly negative was drawn saturated (Vector_field_XY.draw('EH'), Vector_field_XZ.draw('E')).
  - Vector_field_XZ.draw('ellipses') and Vector_field_XY.draw('ellipses') failed (IndexError) with fewer points than ellipses (B118): at most one ellipse per point.
  - Vector_field_XY.draw('intensities_rz'): I_z had its own scale, so a weak Ez was drawn strong and Ez = 0 with the color of the middle of the colormap (B119); now I_r and I_z share the scale, and an image without light is drawn dark.
  - Scalar_field_XZ.draw(draw_borders=True) and draw_refractive_index(draw_borders=True) after smooth_refractive_index drew bands as wide as the smoothed transition (B120): every pixel of the transition was detected as a border. smooth_refractive_index keeps the surfaces of the objects before smoothing, and the drawings use them while n does not change (a hash of n); tests in tests/test_smooth_refractive_index.py.
  - Vector_mask_XY.SLM (B102): the levels of the mask were np.int_(mask.u * (N - 1)): with a complex mask it dropped the imaginary part (ComplexWarning) and it truncated, so a level k/(N - 1) could fall in the state k - 1. Now ``|mask.u|``, rounded and clipped to the N states; tests/test_vector_mask_SLM.py.
  - Scalar_field_X.WPM and Scalar_field_XY.WPM with fn (B94): the refractive index returned by fn was reshaped to the plane: a wrong shape gave "cannot reshape array of size ...", a number failed, and a transposed array (len(x), len(y)) was used as a wrong index without warning. Now utils_math.index_on_plane accepts a number or the shape of the plane (axes of length 1 allowed, as np.meshgrid) and raises ValueError with the expected shape otherwise; tests/test_WPM_fn_shape.py.
  - Magnetic field not computed (B97): the vector propagators (VCZT of X and XY, VRS, VFFT) compute only E, but Vector_field_X kept H as zeros (drawn and used as if computed), Vector_field_XY had no attribute Hx (AttributeError in draw('EH')) and Vector_field_XZ.final_field failed with TypeError without H. Now H is None while it has not been computed in X and XY too (as in XZ and XYZ): get('H') and the drawings of H raise ValueError, final_field copies H only if it exists; docstrings say so. Vector_field_X.draw raises ValueError for unknown kinds (it printed and returned None) and Draw_Vector_X_Options includes param_ellipses; tests/test_vector_H_not_computed.py.
  - Scalar_field_XZ.BPM_polychromatic and WPM_polychromatic (B20): num_processors was accepted but ignored. Now the wavelengths are computed in num_processors threads in the CPU (1 in the GPU) and summed in their order, with the same result as with num_processors=1 (about 1.8 times faster with 4 threads, 8 wavelengths); docstrings of initial_field fixed (a function that returns the Scalar_field_XZ); tests/test_polychromatic_processors.py.
  - Scalar_field_XZ.WPM_polychromatic returned a new field with n = 1 everywhere, so draw(draw_borders=True) drew no borders (last cell of tutorial_scalar/scalar_XZ/tutorial_xz). Now it returns, as BPM_polychromatic, the field of the last wavelength, with its refractive index. Test in tests/test_polychromatic_processors.py.
  - Scalar_field_XZ.BPM_inverse and BPM_back_propagation (B121): they were not the inverse of BPM when n changes with x (error 4 % with a square of n = 1.5, 20 % with n = 4; exact only in homogeneous media). A BPM step is exp(i k0 dz n) after the diffraction; its inverse with phase conjugation is the diffraction after exp(i k0 dz n), but the reversed field was propagated in the forward order. Now __BPM__(phase_first=True) is used for the reversed propagation: the inverse is exact up to round-off for any real refractive index; tests/test_BPM_inverse.py.
  - tests/test_scalar_fields_XZ.py::test_BPM_backpropagation (B50): u1.u[:, -1] = 1 was meant as the last plane z but it is the last column x (old layout (nx, nz)), and the test only did assert True. Now it checks that BPM_inverse gives the incident field and that BPM_back_propagation of a source at the last plane keeps it and the power. No other leftovers of (nx, nz) in the XZ code or tests.
  - utils_common.check_none (B122): the decorator returned a function called 'wrapper' without docstring nor signature (no functools.wraps), so the 360 decorated methods (BPM, WPM, draw, ...) had no help(), no documentation in Sphinx and no signature in the editors. Now it uses functools.wraps; tests/test_check_none_wraps.py.
  - Mutable default arguments (B14): v_globals={} in mask_from_function (X, XY, XZ, XYZ), object_by_surfaces (XZ, XYZ), extrude_mask (XZ), extrude_mask_XY/XZ (XYZ) and mask_from_array (XZ), and dict_constants=dict() in auxiliary_multiprocessing.execute_multiprocessing: the dict was shared by all the calls and eval added '__builtins__' to it (also to the dict of the user). Now the default is None and the masks work with a copy; ruff B006 is clean; tests/test_mutable_defaults.py.
  - Vector_field_XYZ.draw_XZ and draw_YZ (B123): the arguments were passed by position to Vector_field_XZ.draw, whose order is different: draw_borders went to cut_value and filename to draw_borders, so the file was never saved. Now they are passed by name.
  - Vector_field_XYZ.draw_XY (B124): it always failed (TypeError), since it passed title, has_colorbar and reduce_matrix, which Vector_field_XY.draw does not accept. Now it has the arguments of Vector_field_XY.draw (logarithm, normalize, cut_value, filename and ``**kwargs``), passed by name.
  - get of the vector fields without H (B125): 'poynting_vector', 'poynting_vector_averaged', 'poynting_total', 'energy_density', 'irradiance' and 'directions' failed with TypeError (abs of None). Now they raise the same ValueError as get('H'): the magnetic field H has not been computed.
  - save_html and draw(filename='....html') (B126): with pyvista 0.49 each html gave a PyVistaDeprecationWarning (Plotter.export_html is deprecated). Now the html is exported with plotter.trame.export_html (trame-pyvista, installed with pyvista[jupyter]), and with Plotter.export_html in older versions of pyvista.
  - utils_drawing3D with pyvista < 0.47 (B157): pyvista._vtk.import_all (added for B134) does not exist in these versions, which import the VTK classes with pyvista, so import diffractio.utils_drawing3D failed with AttributeError (no 3D drawing, and Sphinx did not document the module). Now it is called only if it exists; tests/test_drawing3D_pyvista_versions.py.
  - Non-paraxial lenses with a negative focal length (B159): Scalar_mask_X.lens_spherical, Scalar_mask_XY.lens_spherical and Scalar_mask_XY.lens_cylindrical computed the height of the surface as h = sqrt(R**2 - r**2) - R with R = (n - 1) f; with f < 0 it is about 2 abs(R) - r**2 / (2 abs(R)), the same curvature as with f > 0, so the lens was converging. Now h = sign(R) (sqrt(R**2 - r**2) - abs(R)): near the axis the phase is -k r**2 / (2 f) for both signs, and f > 0 does not change. tests/test_lens_negative_focal.py.
  - Scalar_mask_X.lens_spherical (B163): the height of the surface used x instead of x - x0, so x0 moved only the aperture and the lens stayed centered at x = 0. Now it is centered at x0, as Scalar_mask_X.lens and Scalar_mask_XY.lens_spherical; docstring with the real arguments. tests/test_lens_spherical_X_center.py.
  - Vector_mask_XY * field (B160): E * P worked (M E), but P * E raised ValueError ('other thype ... is not correct'), and the branch of the product of two masks also accepted a Vector_field_XY and then failed with AttributeError (no M00). Now P * E = E * P = M E for Vector_source_XY and Vector_field_XY, P1 * P2 is still the light through P1 and then P2, and other types raise TypeError (before, AttributeError or UnboundLocalError). tests/test_vector_mask_mul.py.
  - mask_from_function of Scalar_mask_X and Scalar_mask_XY (B161): the surfaces had to be expressions (str); in X the default surfaces f1=0, f2=0 are numbers and were passed to eval, so giving only f2 raised TypeError; a constant surface ('0', '1') gave a number and self.u[t == 0] = 0 failed; in XY np was not available in the expressions (NameError). Now f1 and f2 can be expressions, numbers or arrays (utils_math.surface_from_function, broadcast to the shape of the field), and np is available in XY. tests/test_mask_from_function.py.
  - Aperture of Scalar_mask_X.mask_from_function and mask_from_array (B165): radius was passed to slit as the width, so the aperture was half of it (radius = 20 um: from -10 to 10 um). Now radius is the half width, as in Scalar_mask_X.lens and Scalar_mask_XY.mask_from_function. Notebook masks_x re-executed (mask_from_function: aperture of 100 um, twice as wide; mask_from_array with radius 0.75 mm, the same aperture as before). tests/test_mask_X_aperture_radius.py.
  - Background medium n_background of the scalar X and XY fields (B164): it is the medium where the light propagates up to the observation plane, as in XZ and XYZ, but RS used n = 1 unless n was given, CZT always propagated in vacuum, the products and the propagated fields lost n_background, and the masks ignored it (XY) or used it half (X: lens_spherical with R = (n - n_background) f and the phase k (n - 1) h). Now RS (n=None), get_RS_minimum_z, CZT, CZT_points and to_far_field propagate in n_background (an explicit n in RS still wins), the new fields keep it, the masks defined by a focal length or an angle are defined in the medium (lens, fresnel_lens, biprism_fresnel, roughness in X; prism, lens, fresnel_lens, elliptical_phase, lens_cylindrical without refractive_index in XY), and the masks of a material have the phase k (n - n_background) h, with R = (n - n_background) f / n_background in the spherical and cylindrical lenses (mask_from_function, mask_from_array, prism, biprism_fresnel_nh, lens_spherical in X; mask_from_function, lens_spherical, lens_cylindrical, biprism_fresnel, axicon, roughness in XY). With n_background = 1 nothing changes. Scalar_mask_X.dust_different_sizes passed 'dust' as n_background of its auxiliary masks. tests/test_n_background_X_XY.py.
  - Background medium n_background of the scalar sources X and XY and of the vector XY fields (B164, second part): the sources are defined in the medium, as a source in vacuum with the wavelength in the medium (plane waves with the angle in the medium, Gaussian, super-Gaussian, Hermite-Gauss and Laguerre beams with the Rayleigh distance pi w0**2 n_background / wavelength, spherical waves, Bessel beams...). Vector_field_XY.VRS (n=None) and VCZT propagate in n_background, and the new fields (sum, VRS, VCZT, VFFT and the products of vector masks) keep it. Nothing changes with n_background = 1.
  - Scalar_source_XY.bessel_beam with z0 != 0 (B166): the term z0 cos(theta) was added outside 1j k (...), so exp(z0 cos(theta)) multiplied the amplitude (z0 = 50 um: ``|u|`` = 5e21). Now z0 only shifts the phase, beta z0 with beta = k cos(alpha). tests/test_bessel_beam_z0.py.
  - Amplitude of Scalar_source_X.spherical_wave (B167): it used the amplitude of a three-dimensional point source, 1/R. In one dimension a point source is a line source and its wave is cylindrical, H0(k R) ~ exp(i k R) / sqrt(R), as RS of a source of one pixel. Now A exp(-i sign(z0) k R) / sqrt(R), as each axis of the astigmatic Scalar_source_XY.spherical_wave (also in wavelets with kind='spherical'). Notebooks sources_x, tutorial_x, RS, coherence, add_fields and multiprocessing re-executed. tests/test_spherical_wave_X.py.
  - Normalization of Vector_field_XY.VFFT and IVFFT (B168): the factor was sin(theta_max)**2 / (wavelength f), from Jahn and Bokor (2010), written for coordinates normalized with the radius of the pupil, without dx dy: the intensities depended on the grid and were about 1e-12 for usual lenses. Now the Debye integral in the coordinates of the lens, -i dx dy / (wavelength f) times the sum: with a small numerical aperture the peak is the one of Airy, (pi a**2 / (wavelength f))**2 for E = 1, for any grid; IVFFT divides by the same factor with the steps at the lens. Notebook gpu_fft re-executed. tests/test_VFFT_normalization.py.
  - Vertices of Scalar_mask_XY.polygon and Scalar_mask_XZ.polygon (B169): the vertices were moved to the nearest point of the grid and the points inside were found with the indexes, so a vertex could move half a pixel and the angle of a prism changed with the grid (+-0.04 degrees in a simulated prism). Now the points of the grid inside are found with their positions and the exact vertices (matplotlib Path.contains_points). Docstring of Scalar_mask_XZ.polygon fixed. Notebooks masks_xy, masks_xz and rotating_objects_xz re-executed. tests/test_polygon_vertices.py.
  - Circular polarizers of Vector_mask_XY (B176): RCP and LCP had M11 = 0.5j instead of 0.5, so they were not projectors (circular light of the other handedness was not blocked and linear light did not give half of the intensity), and their off-diagonal elements were swapped with respect to RCP2LCP and LCP2RCP, which had M11 = -0.5j instead of -0.5. Now the four follow py_pol (RCP is (1, i)/sqrt(2)): RCP = 1/2 [[1, -i], [i, 1]], LCP = 1/2 [[1, i], [-i, 1]], RCP2LCP = 1/2 [[1, -i], [-i, -1]] and LCP2RCP = 1/2 [[1, i], [i, -1]], Eq. (10) of Davis et al., Appl. Opt. 54, 9583 (2015). New notebook articles_vector/q_plate_segmented (segmented q-plate, Fig. 6 of that paper). tests/test_vector_circular_polarizers.py.
  - Rough surfaces utils_optics.roughness_1D and roughness_2D (B177): roughness_2D returned an array (len(x), len(y)) instead of (len(y), len(x)), so Scalar_mask_XY.roughness and Scalar_source_XY.partial_coherence failed with a window that is not square. Both took the first points of the convolution of the noise, where the noise is convolved with zeros: the standard deviation decreased near the left (and bottom) border, down to 70 % of s, in a band about the correlation length. Now the window is taken in the center of the noise, which has a margin of M points at each side, and the standard deviation is s everywhere. tests/test_roughness.py.
  - Vector_field_XY.draw('ellipses') (B178): the intensity of the background was drawn with self.draw('intensity'), which set the option colorbar to its default again, so colorbar='vertical' was ignored. Now the intensity is drawn directly and the option is kept.
  - Option scale of the XY drawings (B179): Vector_field_XY.draw had no option scale; with scale='auto', 'intensity' and 'ellipses' gave TypeError and the other kinds ignored it (always 'scaled'). Scalar_field_XY.draw(kind='field') also ignored it. Now all of them accept scale ('scaled' by default, 'auto', 'equal'...), as the XZ drawings. tests/test_draw_scale_XY.py.
  - Colorbars of images with a fixed aspect (B180): an image with scale='scaled' is smaller than its axes, and the colorbar was as long as the axes, longer than the image and far from it (much white space around the figures). Now utils_drawing.add_colorbar places the images and the colorbars together with the layout 'compressed' (not with one vertical colorbar for each of several images in a row, nor with a horizontal colorbar below narrow images, which would be too short), a colorbar along a short side of the images takes all that side with 3 ticks, and the gap is smaller. New utils_drawing.tight_layout and subplots_adjust, which do nothing in a figure with a layout engine (they would undo 'compressed'). Vector_field_XY.draw: the colorbar is vertical by default for 'intensity' and 'ellipses' (one image) and horizontal for the others. tests/test_colorbar_option.py.
  - Scalar_mask_XYZ.cad and stl (B182): utils_drawing3D.inside_mesh used vtkSelectEnclosedPoints (pyvista 'cell_locator', tolerance 0), whose random rays can cross the edges of the triangles: about 1000 points of 2 million, inside the solid and far from its surface, alone or in lines, were marked outside (holes in the mask; the volume was right). Now the points with a neighbour of the other value (the surface and these errors), and then the neighbours of the points that change, are checked with the sign of the distance to the surface (vtkImplicitPolyDataDistance, exact but slower), until none changes. The points on the surface (a plane face on a plane of the grid) are inside, as in the analytic masks. tests/test_cad_XYZ.py::test_points_far_from_the_surface_are_right.
  - Phase drawings of Vector_field_XY and Vector_field_XZ ('phases', 'fields', EH...) and utils_drawing.draw_several_fields (B183): the phase was set to 0 where the intensity is below percentage_intensity of its maximum, and 0 has a dark colour in the cyclic colormap, so the background without light was dark. Now these pixels are NaN and they are drawn in CONF_DRAWING['color_no_light'], as in the scalar phase drawings. tests/test_phase_no_light_vector.py.
  - utils_optics.thin_mask_index and Scalar_mask_XZ.add_thin_mask (B184): the amplitude of a phase mask (a lens) is 1 - 1e-16 at some points by rounding, and kappa was a tiny positive number there; draw_refractive_index('real'), which draws n_background where the index is complex, drew random lines in the lens (notebook masks_xz_procedures). Now an amplitude within 1e-12 of 1 is 1. tests/test_thin_mask_rounding.py.
  - Scalar_source_XY.hermite_gauss_beam and laguerre_beam out of the waist (B185): the curvature phase of hermite_gauss_beam was k x^2/R instead of k x^2/(2R), and laguerre_beam had the same factor, the Gouy phase (n+1)atan(z/zR) instead of (2n+abs(l)+1)atan(z/zR) and l instead of abs(l) in the Laguerre polynomial and the radial factor. A beam generated at z != z0 did not match the waist beam propagated to z (the waist of a beam from a source at a distance was in a wrong place). Now the overlap is > 0.999. tests/test_hermite_laguerre_propagation.py.
  - Scalar_mask_XY.photon_sieve (B186): the mask was transposed at the end, so a hole at (x0, y0) was placed at (y0, x0), and a window that is not square gave ValueError. Now the holes are at their positions; a single point (x0, y0) is also accepted. tests/test_photon_sieve.py.
  - Vector_mask_XY.draw (B187): an unknown kind drew nothing without error (kind='phase' in tests/test_vector_masks_XY.py), and 'jones' was compared as a substring (kind in ('jones')). Where an element is 0 up to rounding errors (1e-17), the random phase of the rounding errors was drawn. Now an unknown kind raises ValueError, 'amplitude' and 'phase' are accepted as 'amplitudes' and 'phases', the phase is drawn as 0 where the amplitude is below percentage_intensity (new option) of the largest one, and draw returns the figures. tests/test_vector_mask_draw.py.
  - Vector_field_XYZ.FP_WPM and BWPM (B188): with a source placed with incident_field(E0, z0), or without incident field, the whole field was NaN: the incident field Ex0, Ey0 was None (incident_field(E0, z0) also removed the incident field given before) and it was written at the first plane. Now, as in Vector_field_XZ, the incident field is zero by default and a source at z0 does not remove it. tests/test_vector_XYZ_sources.py.
  - Scalar_field_XYZ.check_intensity (B189): it did not return I(z), as its documentation and Scalar_field_XZ.check_intensity do. tests/test_check_intensity_XYZ.py.
  - Scalar_field_XYZ.search_focus (B190): x and y of the focus were exchanged (the index of the maximum was unpacked as (ix, iy, iz) in arrays (y, x, z)). tests/test_search_focus_XYZ.py.
  - Scalar_field_XYZ.to_Scalar_field_Z (B191): the cut at (x0, y0) was taken at (y0, x0). tests/test_to_Scalar_field_Z_XYZ.py.
  - Scalar_field_R * Scalar_mask_R with m != 0 (B192): a field with m != 0 could not be multiplied by any mask. A mask with m = 0 has other positions r (zeros of J_0), and the error asked to create the mask with the m of the field, but then the product failed with 'only one of the two fields can have m != 0'. A mask does not depend on phi (its m only gives the positions r), so now a field and a mask with the same m are multiplied; two fields with m != 0 are not. tests/test_scalar_fields_RZ.py::test_vortex_times_lens.
  - Source distribution (B193): the sdist did not include requirements.txt, which setup.py reads, so pip could not build diffractio from it, and it included docs/_build (the local html of the documentation): 154 MB, more than the 100 MB that PyPI accepts. MANIFEST.in includes requirements.txt and prunes docs/_build and tests/.pytest_cache (sdist of 8 MB); setup.py declares long_description_content_type (text/x-rst), which twine check asked for. tests/test_packaging.py builds the sdist and the wheel from it.
  - Documentation (B172): the videos of the notebooks (.webm, .mp4), linked with raw html (<video src=...>, Video(..., embed=False)), were not copied to the html output, so creating_video and rotating_objects_xz showed an empty player. Now docs/conf.py copies them next to their pages when the build finishes.
  - tests (B127): 16 test modules created their folder of results with os.makedirs without exist_ok=True when they were imported; with pytest -n auto two workers could create it at the same time and one failed (FileExistsError), so the whole run stopped. Now exist_ok=True, checked in tests/test_quick_fixes.py.
  - Scalar_field_XYZ.cut_resample (B128): cropping took the indexes of x in the axis of y (with len(x) != len(y) the field moved) and lost the last point of each axis; resampling used the axes in the order (x, y, z) (ValueError when len(x) != len(y)), interpolated the amplitude and the phase (errors over 100 % where the phase jumps from -pi to pi) and the refractive index linearly (false values at the borders of the objects). Now the limits are included, the real and imaginary parts are interpolated linearly in the order of the arrays (y, x, z), n takes the value of the nearest point, and num_points can be one number for the three axes.
  - cut_resample of Scalar_field_X, Z, XY, XZ and Vector_field_XY, XZ (B129): resampling interpolated the amplitude and the phase (X and Z: np.imag(u) as the phase; Z failed always with np.ezp), with errors over 100 % where the phase jumps from -pi to pi; the refractive index was interpolated (Vector_field_XZ: cubic splines of its modulus and phase, with values out of the range of n); Vector_field_XY did not cut n; Vector_field_XZ failed without H and printed the sizes; Scalar_field_XZ failed with x_limits=None; cropping lost the last point; new_field=True lost n_background. Now all the frames use utils_math.cut_resample_arrays, as Scalar_field_XYZ: the limits are included, the real and imaginary parts are interpolated (interp_kind: kind of interp1d in X and Z, degree of the spline in XY and XZ), n takes the value of the nearest point, H is cut only if it has been computed, and n_background is kept. tests/test_cut_resample_XY.py (PR #9) expects now the last point.
  - 3D drawings with planes ('slices', 'projections', 'slider' and the panels of draw_panels) (B130): the planes were lit, so a color was shaded by the orientation of the plane and the light (the white of the maximum, or of 0 in a diverging colormap, was drawn gray). Now the planes are drawn with lighting=False: the color is the value. The isosurfaces keep the lighting.
  - utils_drawing3D.voxelize_volume_diffractio (Scalar_mask_XYZ.stl, B131): with pyvista 0.49 it warned that extract_geometry and select_enclosed_points are deprecated. Now it uses extract_surface(algorithm=None) and select_interior_points(method='cell_locator'), the same vtkSelectEnclosedPoints (the same refractive index), with the old filters in older versions of pyvista.
  - add_thin_mask of Scalar_mask_XZ and Scalar_mask_XYZ (B132): amplitude.all() == 1 was True whenever no amplitude was 0, so a mask with amplitude 0.5 did not absorb (kappa = 0); log(0) warned where the amplitude is 0; Scalar_mask_XYZ.add_thin_mask with z0=None placed the layers along y and always failed. Now kappa = -wavelength ``log|t|`` / (2 pi h) where ``|t|`` > 0 (large where ``|t|`` = 0) and the layers of XYZ are along z. Tests in tests/test_add_thin_mask.py.
  - FP_WPM and BWPM of Vector_field_XZ and Vector_field_XYZ (B133): Ez and H at the first plane z0 were copied from the second plane, and in XZ also Ex and Ey, so z0 was not the incident field (XZ) or E and H at z0 had a phase difference exp(i k dz) (XYZ): <S>, the irradiance and the energy density at z0 were multiplied by cos(k dz), negative for some dz (energy flowing backwards). Now Ez and H at z0 are computed from the incident field in n(z0), and E at z0 is the incident field. Tests in tests/test_wpm_first_plane.py.
  - 3D drawings with the trame jupyter backend (B134): after drawing 'clip', the drawings 'slider' and 'isovalue' (and any outline) failed with AttributeError: 'vtkPolyDataAlgorithm' object has no attribute 'SetGenerateFaces'. trame walks the scene and receives the vtkOutlineFilter of the clip plane widget before its VTK module is imported, and VTK binds that name to the base class vtkPolyDataAlgorithm for the whole process. Now utils_drawing3D imports all the VTK classes used by pyvista (pyvista._vtk.import_all, about 0.1 s).
  - Vector_field_XZ.check_energy (B135): it drew four curves, and only the flux of Sz is conserved: ``|<S>|`` and <u> c/n grow where the light is focused and the transversal part was normalized to its own maximum. Now check_energy(x_limits=None, has_draw=True) returns flux, the flux of <Sz> between two lateral lines x1, x2 (85 % of the window by default, inside the absorbing edges), and lateral, the light that has left through these lines from z0, both normalized to the first plane: without absorption flux + lateral = 1. The degree of paraxiality is degree_of_paraxiality. Notebook tutorial_vector_XZ: BWPM with one iteration (the default) gives flux + lateral = 1.08 after the cylinder, since the transmitted light is that of FP_WPM; the docstrings of BWPM explain it, and that more iterations are exact for flat interfaces but approximate for curved ones.
  - Power warning of FP_WPM in Vector_field_XZ and Vector_field_XYZ (B136, after B133): the reference was the flux at the second plane, so the incident field at z0 seemed a growth when the absorbing edges remove light in the first step (8 % in XZ, 20 % in XYZ with a plane wave that fills the window). The reference is now the first plane.
  - add_thin_mask of Scalar_mask_XZ and Scalar_mask_XYZ (B137, after B132): ``|t|`` of a lens is 1 + 2e-16 at some pixels (rounding), which gave kappa ~ -1e-17, a gain. The waves evanescent in the layer (diffracted by a grating before the lens) took the growing branch of the square root and WPM grew x100 (a grating followed by a lens). Now ``|t|`` is limited to 1, a passive mask.
  - add_thin_mask of Scalar_mask_XZ and Scalar_mask_XYZ (B156): in XZ the phase of the mask (np.angle, in (-pi, pi]) gave Re(n) < n_background (0.86 for a lens in a layer of 3 um, and -9.9 with h=0); XYZ already subtracted its minimum. Now both use utils_optics.thin_mask_index: the phase starts at 0 where the light passes, so n_background <= Re(n) <= n_background + wavelength / h, and the transmittance is that of the mask but for a constant phase. With h=0 a phase mask needs Re(n) - n_background up to wavelength / dz, which no material has: a warning says so (in WPM it works as an ideal thin mask). Ronchi grating and lens in WPM: the maximum at the focus changes 1.4 % (h=0) and 5 % (h=3 um). Notebook masks_xz_procedures: lenses with h=3 and 6 um, real index drawn without borders. Tests in tests/test_add_thin_mask.py.
  - Drawings of Vector_field_XZ (B138): draw('intensity', 'poynting_total', 'energy_density', 'irradiance', 'directions') accepted cmap, and draw('ellipses', 'param_ellipses') color_intensity and color_phase, but always used the colors of CONF_DRAWING, as Scalar_field_XY.draw('field') with colormap_kind. Now they use the colors given (colormap_kind is the colormap of the intensity in 'field').
  - Default colormap of matplotlib (B139): Vector_mask_XY.draw and draw_several_fields called plt.set_cmap, which also sets rcParams['image.cmap']: after drawing a vector mask, every image drawn later without cmap had the colormap of the mask (twilight after draw('phases')). Now the colormap is given to each imshow.

  - save_data and load_data (B140 to B143, tests/test_save_load.py): .mat did not work (savemat cannot store None: half-written file and False; when loading, vectors (N,) came back as (1, N), numbers as 1x1 matrices, and Diffractio.load failed). The extension was found with split('.'), so a folder with a dot ('data.v1/field.npz') or './field.npz' wrote the file elsewhere (B141). An unknown extension, or none, returned the name of a file that was never written (B141). save_data returned False on any error and load_data printed a message and returned None, or gave UnboundLocalError (B142). save_data added 'description' to the object and changed its 'date' (B143).
  - Scalar_field_XYZ.RS printed 'time in RS= ...' also with verbose=False (B144).
  - numexpr 2.11 or later is required (B145): numexpr 2.10 with NumPy 2.4 gives wrong values, and sometimes NaN, when it combines arrays of different shapes with more than 4096 elements (the kernel of RS), without any error: RS of XY and XYZ fields, VRS and the CZT that are compared with them were wrong.
  - Scalar_mask_XYZ.stl (tests/test_stl_XYZ.py): it replaced the whole refractive index, so the objects inserted before disappeared (B146); n became float64, so an absorbing object inserted later lost its imaginary part (B147); Dx, Dy, Dz were declared float but only a tuple worked (B148); there was no scale, so a file in mm (as CAD programs write them) gave no voxel, without any warning (B149). Now it keeps the previous objects and the complex index, accepts a margin as one number or (before, after), and warns if no point of the grid is inside the object.
  - Scalar_mask_XYZ.cube(size=10) gave TypeError: one number is now the side of a cube (B150).
  - scalar_fields_XYZ imported Vector_field_XZ and Vector_field_XY without using them, so the scalar XYZ fields and masks loaded the vector modules and py_pol (B151, tests/test_scalar_imports.py).
  - Scalar_field_XYZ.draw_YZ had its own code, different from draw_XZ: it ignored draw_borders and filename, did not draw kind='refractive_index' ('bad kind parameter'), always drew a colorbar and returned None (B152). Now it is the drawing of draw_XZ (Scalar_field_XZ.draw, with its options) with y in the vertical axis, and it returns the image. The profiles XZ and YZ keep n_background. Tests in tests/test_draw_XYZ_profiles.py.
  - colorbar: the same option in all the drawings with colorbars (B153). Before, Scalar_field_XY.draw had has_colorbar (documented as bool, but True drew nothing), Scalar_field_XYZ.draw_XY had has_colorbar with the string 'False' as default, Scalar_field_XZ.draw and draw_refractive_index had colorbar_kind (True gave ValueError of matplotlib and it was not documented), two private drawings of Vector_field_XZ had colorbar_kind, and the other vector drawings, Vector_mask_XY.draw, utils_drawing.draw_several_fields and the 3D drawings always drew their colorbars. Now colorbar is False or None (without colorbar), True (the usual orientation of each drawing), 'vertical' or 'horizontal', in Scalar_field_XY.draw, Scalar_field_XZ.draw and draw_refractive_index, Scalar_field_XYZ.draw_XY, draw_XZ and draw_YZ, Vector_field_XY.draw, Vector_field_XZ.draw (also kind 'all'), Vector_field_XYZ.draw_XY, draw_XZ and draw_YZ, Vector_mask_XY.draw and draw_several_fields; the 3D drawings (Scalar_field_XYZ.draw, Vector_field_XYZ.draw, draw_poynting, draw_ellipses) accept colorbar=False. Each drawing keeps its colorbars by default. has_colorbar and colorbar_kind still work with a DeprecationWarning and will be removed in 2.1; the notebooks use colorbar. New utils_drawing.colorbar_option and colorbar_setting (add_colorbar follows it: horizontal, vertical or none) and tests/test_colorbar_option.py.
  - cut_resample of all the fields (X, Z, XY, XZ, XYZ and vector) with few points per wavelength (B154): the real and imaginary parts were interpolated separately, and where the phase changes by more than pi/2 between two points the interpolation passed near 0 between them: false fringes of intensity with the period of the old grid, and bright spots, where the intensity is uniform (tutorial_xz, zoom of a slit in n = 4 computed with WPM with dz = 0.69 um and lambda / n = 1.25 um: intensities from 0.13 to 1 before the slit). Now, where the local step of the phase is larger than pi/4 (utils_math.undersampling_weight: angle of u[i + 1] conj(u[i]) averaged over 5 points, so the change of sign at a zero of a well sampled field does not count), the modulus is interpolated by itself, with the phase of the interpolated field: the result is smooth, not wrong (uniform intensity before the slit, 5 % from a WPM with a fine step inside). Well sampled fields, also with zeros, are interpolated as before. Tests in tests/test_cut_resample_undersampled.py; tutorial_xz executed again.
  - Focal length returned by lens() and aspheric_lens() of Scalar_mask_XZ and Scalar_mask_XYZ (B155): it was the focal length in air, also with n_background != 1 (lens R = +-100 um, d = 20 um, n = 1.5 in water: 103.45 um instead of 395.66 um), and a gradient index (refractive_index as str) raised TypeError. Now it is computed in the medium n_background, with the real part of complex indices, and it is nan for a gradient index. New utils_math.thick_lens(radii, thickness, refractive_index, n0=1, z0=0): paraxial cardinal points of a thick lens (f, FFL, BFL and the positions of the vertices, principal planes and foci); thick_lens_focal uses it and has the new parameter n0. The notebook functioning/objects/masks_from_cad uses it and draws the principal planes and foci, and advanced_scalar/lenses has a new section with the cardinal points on a BPM propagation. Tests in tests/test_thick_lens.py, with a WPM propagation whose maximum on the axis is near z_F2.
  - New utils_benchmark.benchmark_threads(cases=None, num_threads=(1, None), size=1, repeats=3): times of RS and CZT in XY, RS in XZ and XYZ, WPM and BPM in XZ, WPM in XYZ and WPM_polychromatic in XZ in the CPU with different numbers of threads, setting both the threads of the FFTs (backend.set_num_threads) and num_processors; prints a table with the speedups. Notebook functioning/performance/benchmark_threads (in this computer WPM and BPM in XZ do not gain with threads, WPM in XYZ is slower with many threads, and RS gains up to ~4 threads). Tests in tests/test_benchmark.py.
  - Faster scalar WPM (Scalar_field_X, XY, XZ and XYZ): the time was not in the FFTs but in grouping the pixels of each plane by refractive index (xp.unique of complex numbers at every plane) and in computing again the propagator exp(i dz kz) of each index at every step. Now WPM_step takes a homogeneous plane (the most usual) with one comparison, finds the indexes of the other planes one by one with the masks it needs anyway, and keeps the propagator of each index in a cache (WPM_CACHE_BYTES = 256 MB per propagation); step_by_step makes the blocks of planes contiguous (the planes of XYZ are strided views) and num_refractive_indexes only sorts the planes that are not homogeneous. Same fields (tests/test_wpm_step_fast.py, against the previous step); in utils_benchmark, WPM_XZ 0.67 s -> 0.22 s, WPM_XYZ 1.22 s -> 0.56 s, WPM_polychromatic_XZ 2.08 s -> 1.16 s, and a plane 256 x 256 with 64 indexes 178 ms -> 115 ms.
  - Faster vector WPM (FP_WPM and BWPM of Vector_field_XZ and XYZ): schmidt_kernel computed again the plane waves of each pair of refractive indexes (square roots, Fresnel coefficients, transmission matrices) at every step, with xp.unique of both planes and fftshift of every output. The spectra are linear in the incident plane waves, so their coefficients are now computed once for each pair (with unit plane waves), in the order of the FFT, and kept in a cache for the propagation (VECTOR_WPM_CACHE_BYTES = 256 MB); the damping of kappa multiplies the incident plane waves; the pairs are taken one by one from the first pixel not done (a homogeneous pair of planes needs neither xp.unique nor xp.where; a pixel with n = nan gets 0, as before). Same fields (tests/test_fp_wpm_fast.py, against the previous kernels); FP_WPM XZ 2048 x 1024 0.74 s -> 0.26 s, BWPM XZ 1.63 s -> 0.66 s, FP_WPM XYZ 128 x 128 x 64 0.58 s -> 0.26 s, BWPM XYZ 1.46 s -> 0.70 s.
  - numexpr in masks: new utils_math.evaluate(expression, variables, global_variables=None), which computes an expression with numexpr when its arrays are NumPy arrays of at least NUMEXPR_MIN_SIZE = 2**16 points (all the threads, no intermediate arrays) and with NumPy otherwise (small or CuPy arrays, np.* or functions), and utils_math.exp_i(phase) = exp(1j phase). Used in the phase masks of Scalar_mask_XY (exp_i), in __rotate__ of XY and XZ, in the rotations of XYZ (__XYZ_rotate_axis__, __XYZ_rotate_point__), in sphere, cube, cylinder, mask_from_function and object_by_surfaces of XYZ, and in object_by_surfaces of XZ (which imported numexpr directly and ignored every error). Same masks with both paths (tests/test_numexpr_evaluate.py); 256^3 sphere 132 ms -> 16 ms, rotated sphere 443 ms -> 63 ms, rotated cube 372 ms -> 56 ms, cylinder 101 ms -> 15 ms; 2048^2 XY lens 174 ms -> 112 ms, axicon 99 ms -> 51 ms; rotated XZ lens 2048^2 402 ms -> 140 ms.
  - utils_benchmark.benchmark_threads prints each line with flush=True, so the table is seen while it runs when the output goes to a file or a pipe (tee).
  - Code style (ruff, no change of behaviour): str.format -> f-strings (UP032, 435), sorted imports (I001, 45 modules), extraneous parentheses and other automatic fixes in diffractio and tests.
  - Documentation reorganized: the interactive 3D notebooks (sliders_xyz, drawing_xyz_interactive) moved to interactive; coherent names without spaces: scalar_XYZ/wpm_bpm_xyz (was 'wpm-bpm 3d'), scalar_XYZ/wpm_xy_vs_xyz (was wpm_without_storing, title corrected: XY without storing compared with XYZ), examples_vector/fpz_lens (was 'vector FPZ'), vector_XY/tutorial_xy, sources_xy, masks_xy, drawing_xy, vector_XYZ/tutorial_xyz, drawing_xyz and vector_XZ/tutorial_xz (were tutorial_vector_*). BWPM links to the vector examples (Brewster angle, multiple reflections, antireflection coating, metallic half-plane). Notebooks fixed after executing all of them: mask_rotations (lens with aperture_radius), RS and masks_xyz_procedures (colorbar=True in the 3D drawings). files_jupyter, files_python and the API pages regenerated.
  - Notebook tutorial_vector/algorithms/BWPM reorganized: what BWPM adds to FP_WPM and the meaning of Ex (TM) and Ey (TE) in XZ; Brewster angle (reflected Ex vanishes, reflectances against the Fresnel equations from 0 to 70 degrees); Fabry-Perot slab (transmittance against the Airy formula, FP_WPM and one pass have no interference); antireflection coating (R from 4 % to 2.5e-6, no standing wave); slit of 2 wavelengths in a metallic screen (standing waves, Ez only from Ex); biprism with multiple reflections (num_iterations, tolerance); limits of WPM (walls parallel to z do not distinguish TE and TM).

  - RS of Scalar_field_X, XY, XZ and XYZ warn with warnings.warn when the sampling is too coarse (quality < 1, B62), also with verbose=False and once per call (the lowest quality of all the windows). Before, XZ printed it always with print, X and XY only with verbose=True, and XYZ never: a propagation with quality 0.41 gave wrong results without any warning. New utils_math.warn_RS_quality and tests/test_RS_sampling_warning.py.
  - get_RS_minimum_z and quality_factor (functions and methods of scalar_fields_X and scalar_fields_XY) did not use the criterion of RS (RS_quality, Shen and Wang 2006, Eq. 22), whose warning says 'see get_RS_minimum_z': in XY, a window of 250 um with 256 points and 0.6238 um gave z_min = 350 um, but RS warned until 1057 um (quality 0.45 at 350 um), and quality_factor gave 2 (X) and 2.8 (XY) times the quality of RS. They used sqrt(dx^2 + dy^2) instead of 2 dx, divided z_min by 2 (XY) and range / num as the step. New scalar_fields_X.RS_minimum_z, the inverse of RS_quality, used by all of them (z_min = 0 when any distance is good). Notebook tutorial_scalar/drawing/creating_video: the XYZ field with 512 points (z_min = 428 um, below the first plane of 500 um: no warning), the video shown with HTML as the XZ one (the cell was a placeholder of a YouTube thumbnail), and without axis='auto' (it had no effect). tests/test_RS_minimum_z.py.
  - Videos in WebM (VP9), which play in browsers, readthedocs and VS Code (VS Code does not play H.264: 'no video with supported format and MIME type found'). New utils_drawing.video_writer(filename, fps), which chooses the writer by the extension: .webm (VP9), .mp4 (H.264 with yuv420p), .avi or .gif (Pillow, without ffmpeg), with even sizes; used by the video methods of Scalar_field_XZ, Scalar_field_XY and Scalar_field_XYZ (XZ and XY used the default writer of matplotlib, XYZ only accepted .avi and .mp4 and printed a message with other extensions) and by video_slices (also .webm). The videos of the notebooks are now .webm: examples_scalar/rotating_objects_xz, tutorial_scalar/drawing/creating_video, scalar_XYZ/tutorial_xyz and scalar_XZ/drawing_xz. In rotating_objects_xz three formulas inside bold (**$\theta = 0^\circ$**) were shown as ':math:`theta = 0^circ`' in the documentation; now \boldsymbol. tests/test_video_webm.py.

  - Scalar_field_X.WPM(fn, zs) and Scalar_field_XY.WPM(fn, zs), the WPM without storing all the planes, stored the global view, the ROI and the axis shifted one plane (B69): the incident plane zs[0] was never stored, so row k had the plane of row k + 1 and the last row was 0; repeated planes of nearest2 skipped rows; u_axis_x.u[0] was 0; in XY the stored refractive index was the one of the previous plane, and in X it was computed at the output points, not at the grid. Now every plane zs[j], including zs[0], is stored in all its rows with its own refractive index, and the result is the same as Scalar_field_XZ.WPM and Scalar_field_XYZ.WPM at the nearest points. New tests/test_WPM_storage.py. The notebook functioning/WPM_ws is renamed functioning/wpm_without_storing.

  - Small bugs (tests/test_quick_fixes.py): Scalar_mask_XZ.repeat_structure failed with position='previous' (x0, z0 undefined, B03) and with a position (x, z) (isinstance(position, np.array), B04), and stretched the structure (x with len(z) points, between num * x_min and num * x_max, B05); now it copies it with the same steps, and new_field=False modifies the mask. setup.py declared a console script diffractio.cli:main that does not exist (B13). auxiliary_multiprocessing.execute_multiprocessing with Ncores=1 assigned to a range (B18). `self.type == "Scalar_source_X" or "Scalar_field_X"` (always True) in __add__ and __rmul__ of X, XY and XYZ, written as else (B58, same behaviour). Scalar_mask_X.fourier_grating ignored x0 (B61). Scalar_field_XYZ.RS_amplification removed: it called a method that does not exist; use Scalar_field_XY.RS(z, amplification) (B107).

  - BPM, WPM and FP_WPM/BWPM: has_edges as a number (the position z from which the absorbing edges are used) only worked in XZ; in Scalar_field_X.WPM, Scalar_field_XY.WPM and Scalar_field_XYZ.BPM/WPM it gave an error (B72). All of them use utils_math.planes_with_edges (True, False, a position z, or 0 or 1 for each plane). They all use one step dz = z[1] - z[0]: positions z that are not equispaced gave a wrong result without any warning; now they raise ValueError (utils_math.uniform_step, B75). New tests/test_WPM_inputs.py.

  - Rotation of masks (B63). Criterion of physics in all the frames: active rotations, counterclockwise for a positive angle (right-hand rule), around +z in XY and around +y in XZ (from +z towards +x), as XYZ. **XZ masks rotated in the opposite direction: scripts that rotate XZ objects must change the sign of the angle.** Every mask is rotated around its rotation point, as the mask without rotation seen from rotated coordinates (tests/test_mask_rotations.py, notebook functioning/mask_rotations). Scalar_field_XZ.rotate_field swapped x and z (a remnant of the old (nx, nz) arrays) and set to the background every index below 1.2; now it uses the same rotation as the masks, with center_rotation = (x, z). Scalar_mask_XZ: square ignored rotation_point with a numeric angle; aspheric_surface_z, aspheric_lens, lens, biprism, probe, super_ellipse, ronchi_grating and sine_grating have now rotation_point (angle=(angle, point) still works); probe measured its profile from length - z0 instead of z0 (empty when z0 > length; now from z0 to z0 + length); ronchi_grating did not rotate the lines and set to the background the rows outside the grating; square_circle was centred at (0, 0) and set to the background everything outside its rectangle, also other objects. Scalar_mask_XY: regular_polygon and star rotated in the opposite direction; triangle, edge_series, circle_rough, ring_rough and edge_rough rotated around the centre of the window and super_gauss_square around (0, 0), instead of r0 (the edge for edge_rough).
  - Notebook tutorial_scalar/scalar_XZ/masks_xz, section prism: the example kept angle=90 degrees from before the change of the sense of the rotations in XZ (B63), so the prism was rotated towards z < 0, out of the window; now angle=-90 degrees (base on z = 150 um, apex towards +z). Docstring of Scalar_mask_XZ.prism rewritten: positions of the base and the apex, meaning of angle (it spoke of a square and a semi-plane).

  - Aspheric surfaces (B110, B111): Scalar_mask_XZ.aspheric_lens, lens and Scalar_mask_XYZ.aspheric_lens, lens wrote the parameters in the formula as text, and "-0.025**2" is -(0.025**2) in Python, so a negative curvature changed the sign of c^2; the second surface had sqrt(1 + (1 + Q) c^2 x^2) instead of sqrt(1 - ...). Both errors cancelled for biconvex lenses, but concave surfaces and meniscus lenses were wrong. Scalar_mask_XZ.aspheric_surface_z had a2 and a3 inside the square root and a4 in the denominator. Now the surfaces follow the standard sag z = c r^2 / (1 + sqrt(1 - (1 + Q) c^2 r^2)) + a2 r^4 + ... (utils_math.aspheric_sag) and the focal length is the thick lens formula (utils_math.thick_lens_focal). **API change**: the aspheric coefficients are one tuple of any length for each surface, a=((a2, a3, ...), (a2, a3, ...)), instead of a2=, ..., a7= (XZ) or a list of pairs (XYZ), and aspheric_surface_z uses a=(a2, a3, ...); the size of lens and aspheric_lens is aperture_radius (a radius) in XZ and XYZ, instead of size (XZ) and diameter (XYZ), and the arguments follow the order r0, aperture_radius, cx | radii, thickness, refractive_index. Notebooks and tests updated. New tests/test_aspheric_surfaces.py.

  - Vector_field_XY.IVFFT was not the inverse of VFFT (B109): it applied the pupil, the factor G and the angles with the coordinates of the focal plane, as if they were those of the lens, and the output coordinates had no wavelength (VFFT and then IVFFT gave a field with overlap 0.0003 with the initial one). Now it undoes the steps of VFFT: centred inverse FFT, division by the amplitude of the lens inside the pupil and rotation back (transpose of M), at the positions of the lens wavelength * focal * fftshift(fftfreq(N, d)). It called self.pupil, which changed the field also with new_field=True (B95). New tests/test_IVFFT.py.

  - fft and ifft of Scalar_field_X and Scalar_field_XY, and VFFT of Vector_field_XY (B56, B96, B59): the axis was linspace(-f_N, f_N, N), with step 1/((N - 1) dx) instead of 1/(N dx), and with N even the zero order was half a pixel off 0; ifft applied fftshift after the transform, so fft and then ifft did not give the field back (a beam at x = 30 um came back at x = -170 um); the positions of VFFT at the focal plane were focal * frequency, without the wavelength. Now the transforms are centred (ifftshift before the FFT: origin at the pixel N//2, a centred even field has a real transform), the axes are fftshift(fftfreq(N, dx)) * wavelength (* z or * focal) (new function scalar_fields_X.fft_axis), ifft is the inverse of fft with the same z and shift, and remove0 is False by default (it was True in Scalar_field_XY and VFFT, a hidden high-pass filter). Scalar_field_XY.fft(new_field=False) did not update y, X and Y. With two fft (4f system) the image is u(-x) with shift=True: notebook spatial_filtering changed. New tests/test_fft_axes.py.

  - Scalar_field_X.to_far_field computed CZT at xout = sin(angles) z_obs, but CZT only uses xout[0], xout[-1] and len(xout): the field was computed on a grid uniform in x and labelled with the angles asked, and the approximation of CZT, exp(-i k x x'/z), goes with tan(theta) (B60). A plane wave at 20 degrees with angles from -40 to 40 degrees gave the maximum at 21.24 degrees. Now it is the Fraunhofer sum, cos(theta) sqrt(1/(lambda z_obs)) sum u(x') exp(-i k x' sin(theta)) dx', exact in direction at any angle: with the chirp z-transform when the angles are equispaced in sin(theta), directly otherwise. Notebooks coherence and polychromatic_and_random_gratings no longer say that the angles must be equispaced in sin(theta). New tests/test_far_field_X.py.

  - Scalar_mask_XZ.lens placed the absorbing pupil (mask=(thickness, n)) at z = r0[0] + thickness/2 - mask_thickness/2, with r0[0] the x position, and centred at x = 0: for a lens at z = 100...120 um the pupil was at z = 5...55 um (B73). Now the pupil is centred at the centre of the lens and rotated with it. Scalar_mask_XZ.slit ignored rotation_point and always rotated around r0. In Scalar_mask_XYZ.lens the pupil was a fixed circle of radius 400 um at (0, 0), with n = 2 + 2j, from z0 to z0 + thickness, whatever the diameter, the position and mask = (thickness, n): with windows smaller than 400 um there was no pupil. Now it is the circle of the lens, with the thickness and refractive index of mask, centred at the centre of the lens. New tests/test_lens_pupil.py.

  - Scalar_source_XY.spherical_wave multiplied exp(-i k R_x) by exp(-i k R_y): the axial phase k z0 appeared twice and the phase was not the one of a point source, so two spherical waves with different z0 (Michelson, wavelets) interfered wrongly (B57). Now A exp(-i sign(z0) k R) / R with R = sqrt((x - x0)^2 + (y - y0)^2 + z0^2), as in Scalar_source_X; with z0 = (z0x, z0y) different, an astigmatic wave with curvatures 1/z0x and 1/z0y. normalize=True in spherical_wave (X and XY) divided by the complex maximum taken by its real part; now the maximum amplitude is 1. Notebook interferometers no longer corrects the phase by hand. New tests/test_spherical_wave.py.

  - gauss_beam and super_gauss_beam of Scalar_source_X and Scalar_source_XY follow the standard definitions (B108): waist w0 at z = z0, amplitude sqrt(w0/w) in 1D and sqrt(w0x/wx) sqrt(w0y/wy) in 2D (before w0/w: the power changed with z0), Gouy phase psi/2 in 1D (before -psi) and (psi_x + psi_y)/2 in 2D (before psi_x + psi_y), axial phase -k z0 (before +k (z0x + z0y) in XY). In XY the wavefront was centred at (0, 0) instead of r0, so an off-centre beam with z0 != 0 was tilted towards the axis (r0 = (100, 0) um, z0 = 2 mm: the waist was at x = 50 um instead of 100 um), and the rotation alpha was applied before the shift r0 (the beam was not centred at r0). New function scalar_sources_X.gauss_beam_parameters. New tests/test_gauss_beam.py: gauss_beam(z0=d) propagated z with RS is gauss_beam(z0=d - z).

  - Drawings of Vector_field_XZ (intensity, intensities, phases, E, E2H2, poynting_vector, poynting_vector_averaged, poynting_total, energy_density, irradiance, param_ellipses) placed the colorbar with fig.add_axes and then called tight_layout, which warned 'Axes that are not compatible with tight_layout', cut the labels and overlapped the panels of E2H2 and param_ellipses (B105). Now the figures use layout='constrained' and fig.colorbar(..., ax=axs), with the colorbar below the panels. Tests in tests/test_vector_draw_XZ.py.

  - The borders of the refractive index (draw_borders=True) in the drawings of Vector_field_XZ and Vector_field_XY had points of size 0.1 that could hardly be seen; now 0.5 (utils_drawing.draw_edges).

  - Scalar_field_XYZ.draw_XZ and Vector_field_XYZ.draw_XZ, draw_YZ opened an empty figure before the drawing (B104). New tests/test_draw_XYZ_profiles.py.

  - incident_field(u0, z0) and other functions raised ValueError with numpy >= 2 when z0 or num_points was a numpy number (comparison with []). New utils_common.is_empty.

  - oversampling failed in X, Z and XYZ, and swapped the axes in XY and XZ when the factors were different.

  - Parallel RS in XZ used the kernel of the first z for every z: wrong field with negative z.

  - execute_multiprocessing hung forever with the 'forkserver' start method or when a worker died.

  - Pickling any method failed after importing diffractio (old Python 2 copyreg code removed).

  - Scalar XY and XYZ: CZT with y axis.

  - Scalar XZ: add_surfaces.

  - Vector XZ: cut_resample.

  - cut_resample in scalar and vector XY (issue #5, PR #9 by go165): XY fields store y along the rows and x along the columns. Vector_field_XY built and evaluated the splines with x and y swapped (rectangular grids raised ValueError), and the crop without resampling took the wrong rows and columns in both classes. Tests in tests/test_cut_resample_XY.py.

  - utils_math.amplitude2phase: missing 2 pi factor.

  - Scalar_field_Z.size and Vector_field_Z.get: missing imports. Vector_field_Z did not store n_background.

  - RS in scalar X and XY, checked against Shen and Wang (2006): a shifted output window (xout, yout) gave the field at the mirrored position; with amplification the output coordinates did not keep the original step (up to one pixel off); on a grid not centred at 0 the result was given on other coordinates; new_field=False failed in XY.

  - RS in scalar XZ: wrong Simpson weights, a ValueError when len(x) = 3 (mod 4), and a 1 % difference with Scalar_field_X.RS at the same z. Now it is the same Riemann sum as X.RS.

  - RS quality parameter: same criterion in X, XY and XZ (Shen and Wang 2006, Eq. 22), using the largest distance between input and output points. Before it could give meaningless values for a shifted window.

  - utils_math.nearest and nearest2: numbers given as one-element arrays, as matrices or as complex values failed. This broke Scalar_mask_XY.dots with arrays of positions and Scalar_mask_XZ.discretize_refractive_index (then WPM took more than 15 minutes in artifacts_bpm.ipynb; now 17 s). Points with D coordinates (vector with shape (M, D)) work as before, now also in nearest2, which is vectorised.

  - Vector fields: get('fields') and get('EH') failed when H had not been computed; now H is None. get('H') raises a clear ValueError.

  - Vector X, XY and Z: draw('intensities') returned 2 or 3 axes depending on Ez; now always (h1, h2, h3), with h3 = None when Ez is not drawn.

  - WPM and PWD (scalar X, XY, XZ, XYZ) with an odd number of points in x or y: fftshift instead of ifftshift before the inverse FFT added a linear phase at each step, so the beam was tilted (with dz = 0 the field changed by up to 2). Even numbers of points were correct.

  - Scalar_field_XY.WPM (without storing) failed with its default values: num_sampling=(512, 512) and ROI=(None, None) were unpacked as (x, y, z), and has_edges=True called np.ones_line. Now num_sampling and ROI are None by default (nothing stored), as in Scalar_field_X.WPM, and has_edges always refers to zs. The last plane is the same as Scalar_field_XYZ.WPM.

  - BPM (scalar XZ and XYZ), see PR #7: the kx axis was wrong (positive frequencies stretched, step from (N-1) dx; error with an odd number of points), so results were asymmetric. u[0] was the field after one step dz instead of the incident field, so the whole result was shifted dz in z. The absorbing edges only filtered the stored field, not the propagated one. Now a tilted plane wave in vacuum is exact (1e-10) and u[0] = u0, as in WPM.

  - BPM in scalar XYZ had the conjugate sign (exp(-ikz)): a converging lens defocused. The first plane was u0 plus the propagated field.

  - Scalar_field_XZ: BPM(division=...) failed (wrong arguments); BPM_inverse and BPM_back_propagation flipped x instead of z (written for the old (x, z) layout of u) and did not propagate. Now BPM_inverse gives the forward field from the last plane (phase conjugation), and BPM_back_propagation propagates backwards the fields placed in u.

  - 3D drawings with pyvista (Scalar_field_XYZ.draw_XYZ): the grid had the axes mixed (dimensions (ny, nz, nx), spacing (dy, dx, dz), no origin) and the data were reordered by trial and error, different in each kind of drawing, so masks and fields appeared rotated or mirrored, and the planes of 'projections' did not go through the field. Now x, y and z of the drawing are x, y and z of the field, with their real coordinates (new utils_drawing3D.pyvista_grid). The axes are scaled so that the three have the same length (scale='equal' for the real proportions) and the grid labels show real coordinates. The 'iso' view of pyvista looked along z when z was much longer than x and y; now it is isometric on the scaled axes.

  - voxelize_volume_diffractio (masks from STL files) swapped x and y.

  - Scalar_field_X.CZT with an array of z: the condition z.all() >= 0 was always true, so negative z were propagated with the forward kernel. Now each z uses its own kernel, as with a single z (tests/test_CZT_negative_z.py).

  - Scalar_field_XYZ.incident_field(u0, z0): u0 was also stored as the field at the first plane, so WPM and BPM emitted it twice (at z = 0 and at z0), and without z0 it was added to u[:, :, 0]. Now as in Scalar_field_XZ: without z0 it is the incident field (self.u0); with z0 it is a source added to u at z0.

  - Rotations of XYZ masks (rotation=dict(kind='axis' | 'point', ...) in sphere, cube, cylinder, aspheric_lens, mask_from_function, object_by_surfaces): with kind='point' the matrix of Euler angles used cos(phi) instead of sin(phi), so it was not a rotation; both kinds returned coordinates relative to the point, which the masks compared again with r0, so rotated objects were shifted (often out of the window). The dict was modified (point = r0 of the first object). Now kind='axis' rotates angle around axis (right-hand rule), kind='point' uses Euler angles z-x-z (psi, phi, theta), and point=None is the centre of the object.

  - Sliders of draw_XYZ ('slider', and 'projections' with sliders=True): the plane disappeared when it was moved far from its initial position (out of the clipping range of the camera, until the mouse moved the view), and at the lower end of the slider the cut was empty.

  - Scalar_field_XYZ.video: the .mp4 files used the mpeg4 codec, which browsers do not play, and a bitrate of 1e6 kbit/s at 300 dpi (24 MB for 250 frames). Now H.264 (yuv420p) with the bitrate chosen by ffmpeg, and a new option dpi (100 by default): 390 kB, playable in notebooks and readthedocs.

  - FP_WPM and BWPM (Vector_field_XZ, Vector_field_XYZ): the magnetic field is H = k x E / (k0 Z0), with Ez = -(kx Ex + ky Ey) / kz. Hy had an error of 2 % for paraxial fields and of several times its value for non-paraxial ones. Z0 = sqrt(mu0 / eps0) from scipy.constants (it was 376.82 ohms) (B64).

  - FP_WPM: the transmission matrix is that of Wende et al. 2022 (eqs. 5-7) for every plane wave, also for kx = 0; in Vector_field_XYZ the mean component (kx = ky = 0) was deleted, and in Vector_field_XZ it was approximated (B65).

  - Vector_field_XYZ.FP_WPM: the Fresnel coefficients use k_perp = sqrt(kx² + ky²) and the TE/TM directions of each plane wave; before only kx was used, so a wave tilted in y was treated as at normal incidence (B66).

  - WPM and BPM in XY and XYZ, FP_WPM in XYZ: the absorbing edges in y had the width of x, so with Ly < Lx the y edges were not absorbed. Vector_field_XYZ.FP_WPM used a circular filter with the radius of x instead of the rectangular one (B70).

  - WPM and BPM (Scalar_field_XZ, Scalar_field_XYZ), FP_WPM and BWPM (Vector_field_XZ, Vector_field_XYZ): a second call added its field to that of the first one. Now every propagation starts from the sources placed inside the volume with incident_field(u0, z0), which are kept in u_sources (E_sources) (B71).

  - Electromagnetic quantities of the vector fields, get(...), in SI units with complex phasors (B76-B82):

    - 'energy_density': <u> = 1/4 (eps0 Re(n²) ``|E|²`` + mu0 ``|H|²``). It used eps = n² mu0 and no 1/4 (Z0² + 1 times larger), and it was complex with a complex n. Now <S> / <u> = c / n for a plane wave.
    - 'poynting_vector_averaged' (and 'poynting_total', 'irradiance'): <S> = 1/2 Re(E x H*); the factor 1/2 was missing.
    - 'poynting_vector': instantaneous Poynting vector at t = 0, Re(E) x Re(H). Before it was Re(E x H), which is zero for a plane wave.
    - 'energy_density2' (with incoherent units) is removed; an unknown kind, or an unknown mode of 'irradiance', raises ValueError.
    - Vector_field_XZ.check_energy returns also the curve of the energy density and labels z in um.

  - Vector_field_XZ drawings: the colorbars were built from None (fig.colorbar(id_fig) with id_fig = None) and did not show the range of the data (0...1 for signed fields). Now each colorbar is that of its images, and draw('EH') has one colorbar for E and another for H, symmetric (B85).

  - Vector_field_XZ.draw('directions'): the axes are z and x (they were labelled x and y) (B86).

  - Vector_field_XZ.BWPM: reflection matrix of Wende et al. 2023 (eqs. 8-9, Gamma_r = kr²), written with the unit vector along k_perp; it used the Gamma of the transmission (``|r|`` = 0.36 instead of 0.20 for 1 -> 1.5) and gave no reflection at normal incidence. The reflected field is stored at the plane where it is generated (P = 1, Table 1), with Ez and H of a backward wave, and when it returns to the global coordinates only Ez, Hx and Hy change their sign (Ey and Hz changed it before) (B84).

  - Vector_field_XZ.BWPM: the forward and backward passes placed each interface one step dz apart, so a slab was dz thicker for the light going back (wrong phase of the multiple reflections) and the reflected field had a residual phase of about 2 k dz. Now every plane has the field at the left of its interface: the forward pass crosses the interface and then propagates, the backward pass propagates and then crosses it (Wende et al. 2023, Table 1) (B92).

  - FP_WPM (XZ, XYZ) and BWPM gave NaN in the whole field when a frequency of the FFT grid has kz = 0 exactly (k_perp = n k0, e.g. a window of a whole number of wavelengths): the kernels divided by kz. The grazing wave carries no flux along z and is removed (B91).

* Changes in behaviour:

  - Scalar_field_XZ.RS and RS_polychromatic use by default num_threads_default threads, the number of cores up to 8 (new constant of diffractio), instead of all the logical cores: with all of them the threads compete for the memory and RS is slower (24 threads: 0.067 s, 8 threads: 0.034 s, in the notebook parallel_RS_threads). tests/test_RS_threads_default.py.

  - XYZ arrays have shape (len(z), len(y), len(x)) instead of (len(y), len(x), len(z)), in Scalar_field_XYZ, Scalar_mask_XYZ and Vector_field_XYZ (u, n, Ex, Ey, Ez, Hx, Hy, Hz and the arrays returned by get). Each plane z is contiguous in memory: u[k] is the plane z[k] (a XY field), u[:, j, :] the plane y[j] with axes (z, x), as in XZ, and u[:, j, i] the line along z. X, Y, Z are read-only views of x, y, z (np.broadcast_to, new utils_math.grid_XYZ) that take no memory; to build a new array use np.zeros(u.X.shape), not np.zeros_like(u.X). WPM and BPM no longer reorder the arrays: with 512 x 512 x 128 points, 1.0 GB in memory instead of 1.8 GB at creation, and WPM 1.2 s instead of 2.1 s (BPM 0.9 s instead of 1.6 s). pyvista drawings use the arrays without transposing. to_Scalar_field_XZ(matrix=True) and to_Scalar_field_YZ(matrix=True) return arrays with z as first axis. Files: FORMAT_VERSION 2; XYZ files of version 1 (npz, mat, h5) and the old pickled npz are converted to the new order when loaded. Code that indexes the arrays must change: u[:, :, k] -> u[k], u[j, :, :] -> u[:, j, :] (now (z, x), without .T), u[j, i, :] -> u[:, j, i], sums over axis=(0, 1) -> axis=(1, 2). tests/test_XYZ_layout.py.

  - fft and ifft of Scalar_field_X and Scalar_field_XY with a focal z are normalized: the output is the field at the focal plane of the lens (Fraunhofer), 1 / sqrt(i wavelength z) sum u dx in X and 1 / (i wavelength z) sum u dx dy in XY, so the values do not depend on the grid (the peak of a circle is the one of Airy), the power is kept and two fft give the image -i u(-x). Before, the sum of the FFT without the factor. Without z (and with z = 0 in XY), the discrete Fourier transform, as before. The axes and the factor use the wavelength in the medium n_background. tests/test_fft_normalization.py.

  - fft and ifft of Scalar_field_X and Scalar_field_XY (B181): the parameter z is now focal, the focal length of the lens (output at its focal plane), as in Vector_field_XY.VFFT; it is not a distance of propagation. Without focal (default None) the output is in directions, sin(theta), in X and in XY. Before, z = 0, the default in XY, kept the coordinates of the input in XY (the frequencies were labelled with the positions of the mask), and gave the directions in X. focal = 0 raises ValueError. z still works, with a DeprecationWarning, and will be removed in 2.1. Notebooks with z= changed to focal=; FFT and diffraction_slit (XY without z) now use focal = 2 mm (the profile of diffraction_slit was empty). tests/test_fft_focal.py.

  - The functions of the library no longer call plt.show(): Scalar_field_XY.get_mask_size, profile, profile_angle and MTF (with has_draw) and Vector_field_XZ.__draw_all__. In a script plt.show() closed the figure, so it could not be changed from outside (title, limits, savefig). Vector_field_XZ.__draw_all__ no longer draws 'poynting_total', the same drawing as 'poynting_vector'.

  - Scalar_mask_XYZ.stl returns (inside, mesh), as the other masks return the points inside (before, (voi, mesh, bounds)). With Dx, Dy or Dz the frame changes and the field and the refractive index are set again. utils_drawing3D.voxelize_volume_diffractio keeps the objects inserted before.

  - save_data raises ValueError for an extension other than .npz, .mat or .h5, and the errors of writing (OSError) instead of returning False; load_data raises FileNotFoundError or ValueError instead of printing a message, and returns the information of the file ('class', 'description', 'date', 'diffractio_version'). load_data keeps the attributes of the object that are not in the file instead of replacing all of them.

  - Unused functions (not used by diffractio, its tests, its examples or the notebooks of the Optics II course): 13 removed (Scalar_field_XYZ.draw_proposal, Vector_field_XZ.bwpm_kernel, FP_PWD_kernel_simple_proposal, utils_math.Bluestein_dft_x and Bluestein_dft_xy, utils_common.clear_all, utils_drawing3D.show_stl, utils_drawing.concatenate_drawings and prepare_video, utils_multiprocessing.separate_from_iterable, utils_dxf.set_pixel_density, utils_tests.save_data_test), and 16 moved to the new module diffractio.quarantine, where they warn with a DeprecationWarning that they will be removed in version 2.1 (utils_optics: width_percentage, detect_intensity_range, get_cut_frequency, lines_mm_2_cycles_degree, lorentz_spectrum, convert_amplitude2heigths, size_from_diffraction_minima; utils_common: several_propagations, computer_parameters, print_axis_info, date_in_name; utils_drawing: view_image, change_image_size, extract_image_from_video, make_video_from_file; utils_tests: benchmark_num_pixels). The unused math functions stay in utils_math. Obsolete or useless TODO notes removed from the code. New tests/test_quarantine.py.

  - logarithm in the drawings is the number of decades seen below the maximum: log(1 + L ``|u|`` / ``max|u|``) / log(1 + L), with L = 10**logarithm and the sign of u, so the drawing does not depend on the units and is in [-1, 1] (logarithm=2: 1 % of the maximum is drawn at 15 %; True is 1 decade). It is the log stretch of astropy (LogStretch) and the bi-symmetric log transformation of Webber (2013). Before it was log(logarithm ``|u|`` + 1): for the vector quantities in SI units (irradiance ~1e-3 W/m², energy density ~1e-11 J/m³) it did almost nothing, and differently for each quantity (B83). logarithm > 20 raises ValueError, since a value written as L (logarithm=1e2) would now be 10**100: use log10(L).

  - logarithm in the vector drawings with several panels (Ix, Iy, Iz; S0..S3; Ex, Ey, Ez; Hx, Hy, Hz; Sx, Sy, Sz): the components share the maximum of the logarithm (normalize_draw_group), so a weak component is drawn weak, as before B83. With the maximum of each panel a negligible Iz was drawn as bright as Ix (and the Iz panel was always shown), and S3 = 0 was drawn as amplified noise.

  - Notebooks: logarithm in decades. Those written before B83 (44 notebooks, 125 drawings, many with logarithm=True) have logarithm = log10(logarithm_before * maximum), rounded to half a decade, which gives the drawings of before B83. In draw_several_fields with fields of very different maxima, one logarithm per panel. The tutorial logarithm.ipynb explains the scale.

  - Vector_field_XZ.draw('arrows'): arrows of the time averaged Poynting vector over the irradiance ``|<S>|``, not drawn where ``|<S>|`` is below percentage_intensity (5 %) of its maximum. By default all the arrows have the same length; with proportional=True it is ``|<S>|`` relative to its maximum. New arguments num_arrows (int or (int, int)), percentage_intensity, size_arrow, proportional and color_arrows; sep_x and sep_z (pixels between arrows) are kept as an alternative to num_arrows. Before, the length was S * size_arrow in absolute units, so the arrows depended on the units and were tiny (B87).

  - Vector_field_XZ.draw('arrows'): the density of the arrows could not be controlled with sep_x, sep_z as before B87, num_arrows only accepted a tuple and percentage_intensity was taken by draw() and never reached the arrows (B89).

  - Diffractio(kind, frame, ...): x, y, z, wavelength and the rest are keyword-only. Diffractio('scalar', 'source', x, wavelength) created an XY source with y = wavelength and wavelength = 0 without any error; now it raises TypeError (B55).

  - oversampling: the new coordinates reach the real edges of the pixels (16 pixels of 16 um: from +-120 um to +-127.5 um). Before, the mask was slightly stretched.

  - Diffractio(...) raises ValueError for combinations that do not exist.

  - Vector fields (X, Z, XY, XZ, XYZ): get(kind, is_matrix=False) returns scalar fields of the same frame instead of matrices, for any kind (for example get('E', is_matrix=False) gives Ex, Ey, Ez ready to draw). Before it only worked in XZ.

  - RS: xout and yout are the first (left, lower) position of the output window in X and XY. Without them the output window is centred on the input window and keeps its step. RS in XZ ignores xout.

  - BPM (scalar XZ and XYZ): u[0] is the incident field and the result is no longer shifted dz in z; fields placed in u with incident_field(u0, z0) are propagated, as in WPM.

  - draw_XYZ(draw_borders=True): surface of the mask (where n differs from n_background) over the drawing, and its cut (lines) in the planes of 'projections'; option border_color. The titles of 'projections' are 3D text, so they are also kept in html. draw_XYZ(drawing='projections', sliders=True): a slider in each plane (z in XY, x in ZY, y in ZX) that moves it, with its border and the same plane in the 3D panel.

  - Scalar_field_XYZ.save_html(filename, kind, drawing): saves the 3D drawing ('slices' or 'projections') in a html file, interactive with the mouse, that opens in any browser without python. The directories of filename are created. draw_XYZ has the options off_screen and show=False to build the drawing without showing it.

  - draw_XYZ: new drawings 'slider' (plane normal to x, y or z moved with a slider, option normal) and 'isovalue' (isosurface with a slider for its value; options isovalue for the initial value, opacity and cmap). Both update while the slider is dragged. They need the kernel running ('trame' backend or an external window).

  - draw_XYZ: new options scale, slice_center (None: centre; 'max': maximum of the data; or a point) and jupyter_backend ('static', 'html' or 'trame'). 'projections' draws the planes XY, ZY and ZX through slice_center and the three of them in 3D, with the same colour scale. The default camera is 'iso' instead of 'xy'. The options dimensions and spacing are no longer used: they come from x, y and z.

  - draw_XYZ: the default 3D view ('iso') follows the criterion of optics: the light comes from the left and goes to the right (z to the right) and x is up, as in the XZ drawings, seen from the side of the exit. Before z was up. The colorbars have no 'scalars' title and labels with 2 decimals, which overlapped in the 3D panel of 'projections', and they are narrower, so the last label is not cut. In 'projections' with sliders, the sliders are higher and the flat panels are zoomed out, so the titles of the sliders are not cut and the sliders do not cover the planes.

  - utils_math.get_k: the default flavour is now '+' (centred axis, the only one used in diffractio), written with numpy fftfreq. '-' gives the order of the FFT. Other values raise ValueError.

* Documentation and tests:

  - functioning/performance/parallel_RS_threads: times as the median of 3 runs after a first run not measured, and an XYZ case with 128 planes. In XZ the best time is with 4 to 8 threads (24 threads, all the logical cores, are slower: 0.067 s against 0.034 s with 8). In XYZ the default num_processors=1 computes the planes in groups that already use all the cores, so one plane per thread gains little (about 1.3 times); the text said that the number of threads had to be given.

  - installation.rst: how to update diffractio (pip install --upgrade, a given version, from the sources) and a table of the optional extras.

  - The notebooks of 'About functioning' are in four folders: accuracy (quality factor, power, absorbing edges, artifacts, backpropagation), performance (multiprocessing, threads, GPU, WPM without storing), objects (adding fields, surfaces, rotations, oversampling, dxf) and data (saving and loading, phase drawings, developing new functions).

  - New notebook functioning/data/save_load.ipynb, common to all the frames: save_data, load_data and Diffractio.load in .npz, .mat and .h5, what is inside the files (they can be read without diffractio), reading only one plane of a large XYZ field from a .h5 file, vector fields and errors.

  - New notebook functioning/objects/masks_from_cad.ipynb: Scalar_mask_XYZ.cad with build123d (a biconvex lens against Scalar_mask_XYZ.lens, spherical lenses of any kind with their paraxial parameters, propagation with WPM through a lens with an absorbing pupil, freeform lenses with Zernike polynomials (astigmatism and coma) against object_by_surfaces, a mechanical part with fillets and holes), STEP files and STL files in mm with scale, r0 and rotation.

  - Code in English: the variable ipasa (points inside the object of a mask) is now inside (outside where it meant the points outside), and the other Spanish names and comments are translated (draw_several_fields: num_rows, num_columns). Scalar_field_XY.discretize: argument phaseInicial renamed phase_initial; utils_multiprocessing.auxiliar_multiprocessing renamed auxiliary_multiprocessing. Removed _compute1Elipse__ of vector_fields_XY and vector_fields_XYZ, never called. Notebook WPM: introduction with the references and the characteristics of WPM.

  - pytest-xdist in requirements_dev.txt: pytest -n auto runs the tests in parallel (about 3 min to 1 min with 24 cores).

  - Compatible with pyvista 0.49 and vtk 9.7: test_draw_XYZ_isovalue finds the actor of the isosurface by its number of points (the mapper keeps a copy of the mesh), and draw_XYZ(drawing='slices') passes x, y, z of slice_orthogonal as keywords (positional arguments will raise TypeError in pyvista 0.50). The tests on GitHub failed since pyvista 0.49.

  - Documentation folders: advanced_scalar and advanced_vector (instead of examples_advanced) and a new interactive section (ipywidgets, ipympl, external Qt windows) with far_field_sliders. New examples, partly from the Optics II course of UCM: interferometers (plate, Michelson, doublet, Fabry-Perot), babinet_principle, coherence (speckle, temporal and spatial coherence, visibility), polychromatic_and_random_gratings, rotating_objects_xz (videos of a rotating square and star with WPM) and spatial_filtering (4f system, low/high/band pass, phase contrast). New vector examples: brewster_angle (BWPM reflectance and transmittance against the Fresnel equations), half_plane_metallic (standing wave and edge diffraction with BWPM) and biprism_vector_effects (longitudinal component and loss of contrast of TM fringes). reflection_refraction: the section 'At a layer' used n = 1 / arctan(pi/2 - angle), without physical meaning, and a beam at 65 degrees on faces almost parallel to z, out of the validity of FPWPM; now it shows the lateral displacement of a tilted plate against the theory (B90). New example degree_of_paraxiality (Gaussian beams TE and TM, focusing by a lens). New example encircled_energy (Airy pattern against Rayleigh, size of the spot along the focus, ensquared energy). New example multiple_reflections (Fabry-Perot slab against Airy, Bragg mirror against the transfer matrices, multiple beams of an oblique Gaussian beam on a thick plate). New example antireflection_coating (quarter-wave MgF2 and ideal coatings, spectrum against the transfer matrices, standing wave in front of bare and coated glass). New example reflections_3D (polarization of the multiple reflected beams of an oblique beam with azimuth 45 degrees on a plate, against Fresnel). New example elliptical_rod_3D (a Gaussian beam at 45 degrees on a rod of elliptical section, n = 1.33: FP_WPM against BWPM in cuts XZ, YZ and XY, standing waves, light reflected by the faces and guided light). Tutorial vector XZ: section on multiple reflections and refractions. New folder articles_vector with the reproduction of articles: diffraction_scattering_shadows (Fig. 6 of Berg and Sorensen 2018, a cylinder, TE and TM, and a sphere with kR = 151.5 against the exact series and the Mie solution, and BWPM 3D with 1 and 6 iterations on a smaller sphere) and bwpm_catadioptric_system (Fig. 3 of Wende et al. 2023, a fiber, an aspheric lens and a silver parabolic mirror built with the masks of diffractio, forward, backward and total fields with BWPM). New notebook functioning/artifacts_wpm_ez (vertical lines in E_z behind curved surfaces with WPM: the last step of the staircase diffracts grazing waves, whose E_z is large because of the factor 1/k_z, B93).

  - New notebooks: parallel RS with threads, blazed grating, angular far field, BWPM, FPWPM.

  - Rewritten with the Diffractio API: multiprocessing (1 vs N processes), oversampling_xy, external_qt.

  - New tests for the Diffractio factory, parallel propagation, execute_multiprocessing and oversampling. Tests never open windows (tests/conftest.py).

  - Notebooks updated to the current API: lenses (MTF), VRS_paper, vector_double_slit_experiment and vector_grating_xy (get('E', is_matrix=False)), WPM and WPM_vs_BPM (aspheric_lens thickness instead of depth), sources_x and sources_xy (super_gauss_beam power instead of pow). Docstring of Scalar_mask_XZ.aspheric_lens updated.

  - tests/test_vector_get_draw.py: get with is_matrix in all vector frames and draw('intensities'). New tests for nearest and nearest2.

  - tests/test_RS.py: RS compared with the direct Riemann sum of the Rayleigh-Sommerfeld integral and with the exact on-axis field of a circular aperture.

  - tests/test_WPM.py: WPM kernel (X and XY, with and without threads) compared with the original implementation; PWD and WPM with odd numbers of points (dz = 0 and exact tilted plane wave); get_k; warning for many refractive indexes; Scalar_field_XY.WPM against Scalar_field_XYZ.WPM.

  - tests/test_BPM.py: BPM in XZ and XYZ with exact tilted plane waves (even and odd numbers of points), layers in z, paraxial focus of a converging beam, absorbing edges, division, BPM_inverse and BPM_back_propagation.

  - New notebook drawing_xyz_interactive: interactive 3D drawings (rotate, move and zoom with the mouse) with the 'html' backend of pyvista, also kept in the saved notebook; isosurfaces with pyvista_grid. Needs pip install "pyvista[jupyter]".

  - Notebooks with pyvista drawings executed again with the corrected drawings: masks_xyz, masks_xyz_procedures, tutorial_xyz, wpm-bpm 3d, WPM_ws, lens_astigmatic. tutorial_xyz, masks_xyz, wpm-bpm 3d and WPM_ws use the Diffractio API. tutorial_xyz embeds the video as .mp4 (IPython.display.Video) instead of an .avi that could not be played.

  - New notebook sliders_xyz: masks and fields explored with sliders ('slider', 'isovalue') and a pyvista plane widget.

  - Notebook sliders_xyz rewritten: table with all the parameters of draw_XYZ, rotations of masks, scale, sliders in planes and projections, isosurfaces, borders of the mask, camera and background, save_html. tutorial_xyz, masks_xyz, masks_xyz_procedures and drawing_xyz_interactive executed again with the corrected rotations (the tilted cylinders are now tilted).
  - New notebook tutorial_vector/vector_XYZ/tutorial_vector_XYZ_draw: drawings of Vector_field_XYZ (profiles draw_XY, draw_XZ, draw_YZ; 3D draw of intensity, components, energy density, irradiance; intensities in panels with linear and radial polarization; save_html and video_slices), with a ball lens propagated with FP_WPM.
  - Notebook tutorial_vector_XYZ_draw: Stokes parameters in panels (kind='stokes') with radial polarization. Notebooks that use cut_resample (B129) and notebooks with 3D planes (B130) executed again.
  - Notebook examples_scalar/talbot_effect: new section on the Talbot effect in a focused beam (a grating and a lens as thin masks), with self-images bent as arcs centered at the focus.
  - New notebooks from use cases of LightTrans VirtualLab Fusion: examples_vector/high_na_focusing (ideal focusing at NA 0.9 with VRS, compared with the Richards-Wolf integral: widths 280/379 nm against 280/380 nm; VCZT is narrower at high NA, and check=True warns), examples_scalar/cascaded_apertures (point source and three and eleven circular apertures with RS, lambda = 1.25 cm: focus at z = 1130 mm, symmetric to the source) and examples_scalar/fizeau_interferometer (tilted flat, cylindrical and spherical surfaces, tilt and radius of curvature measured back from the fringes: 50 m -> 49.98 m; astigmatism and coma with carrier fringes).
  - New notebook articles_vector/microlens_cmos_pixels: reproduction of Huo et al., Opt. Express 18, 5861 (2010), microlenses in sub-2 um CMOS pixels with BWPM (figures 1, 2, 3, 4 and 7): optical efficiency and crosstalk within a few per cent of the FDTD of the paper.
  - New section of the documentation, articles_scalar, with the notebook axicon_round_tip: reproduction of Brzobohatý, Čižmár and Zemánek, Opt. Express 16, 12688 (2008), quasi-Bessel beam of an axicon with a round tip (hyperboloid). Perfect axicon against Eq. (3) (intensity on the axis) and J0^2 (profile); Fig. 2, intensity on the axis for a = 0, 10, 30 and 60 um (maximum of 1600 at 18 mm and modulation with period lambda / (1 - cos alpha_0) for a = 60 um). The field on the axis is computed with CZT in a single point.
  - Notebook examples_scalar/interferometers: new section on the Mach-Zehnder interferometer with a phase object (a Gaussian bump of phase) and a tilted reference wave, and the recovery of the phase with the Fourier transform method of Takeda, Ina and Kobayashi, J. Opt. Soc. Am. 72, 156 (1982): rms error 2e-5 rad without noise, and the limit of the method when the local frequency of the object reaches half the carrier frequency.
  - Notebook tutorial_scalar/scalar_XYZ/masks_xyz_procedures: the section 'Object by surfaces' (it was a TODO) explains the conditions of object_by_surfaces (Xrot, Yrot, Zrot, the position x0, y0, z0 of r0, and v_globals for other variables and functions) with a biconvex lens of two spherical surfaces and a circular aperture, tilted 30 degrees around its centre. In the section 'Mask from surface functions', the condition of the aperture was the square root of a comparison: now Xrot**2 + Yrot**2 < radius**2 (same mask).
  - Notebooks revised and executed again: advanced_scalar/MTF (focal 50 mm, logarithmic scale of 4 decades), functioning/data/phase_intensity (logarithmic intensity), tutorial_scalar/comparison/WPM_vs_BPM (lens with radii of 0.5 mm and aperture of 0.8 mm, absorbing edges from z = 200 um, logarithmic drawings) and CZT_vs_RS, tutorial_vector/vector_XZ/tutorial_xz (logarithmic E2H2), examples_vector/vector_grating_xy (without autoreload and rcParams), reflection_refraction, examples_scalar/scattering_small_cylinders and functioning/performance/gpu_propagation (borders and logarithmic drawings); unused imports removed.
  - Documentation cleaned for the release: empty cells removed from 15 notebooks; TODO notes resolved (masks_xyz_procedures: introduction, and the empty section 'Extrude radial from XZ', a function that does not exist, removed; masks_x: dust_different_sizes works, the covered fraction is smaller than percentage because the particles overlap; add_fields: the cell with add(..., 'distances'), not valid in 2D, removed; vector tutorial_xyz: the list of magnitudes of get); the empty section 'Some info about drawing for vector fields' removed (the drawings are in vector_XY/drawing_xy and vector_XYZ/drawing_xyz); three old .avi videos of scalar_XZ that no notebook used removed; TODO.rst updated (GPU, 3D vector drawings and WebM videos done).
  - Version 2.0.0 in setup.py, diffractio/__init__.py, docs/conf.py and CITATION.cff (they said 1.0.0; CITATION.cff with cff-version 1.2.0, the format that GitHub reads). The configuration of bumpversion in setup.cfg was at 0.1.8 with single quotes, which no longer matched: now 2.0.0, with double quotes, and also docs/conf.py and CITATION.cff. NEW.rst: GPU, hyperbolic lenses, CAD masks, warnings, WebM videos and articles_scalar. TODO.rst: back propagation with FP_WPM (BWPM in XZ and XYZ) and vector masks in XYZ (refractive_index_from_scalarXYZ with any scalar XYZ mask) are done; subpackages and pyproject.toml moved to later versions.
  - Dependencies and packaging reviewed for the release: the license classifier was not valid ('GPLv3 License', PyPI rejects unknown classifiers), now 'GNU General Public License v3 (GPLv3)'; psutil is no longer a dependency (only quarantine.computer_parameters used it, now imported inside the function); new extra 'gpu' (cupy-cuda12x, not in 'all'); setup_requires (pytest-runner, unmaintained), tests_require and test_suite removed; the wheel was 'py2.py3' (universal = 1 in setup.cfg), now 'py3'; docs/requirements.txt with sphinx >= 7, and pandoc installed in readthedocs (nbsphinx needs it); bump2version instead of bumpversion (unmaintained). Minimum versions: numpy >= 2.0, scipy >= 1.13, matplotlib >= 3.8 and py_pol >= 1.3. Development status: Production/Stable. AUTHORS: Pablo Rodríguez González and Fernando Sáenz Pérez as contributors (parallelization). README: all the images from the branch main (some were from v2, which will not exist after the merge).
  - Errors that only printed a message and went on now raise ValueError: draw with a wrong kind (XY, XZ, vector Z, prepare_drawing) or without coordinates (X, Z), chirped_grating_p/q, find_local_extrema and MTF_ideal with a wrong kind; load_dxf raised SystemExit (sys.exit), now OSError or ValueError; chirped gratings longer than the window warn. Debugging prints removed (the phase of chirped_grating_p/q in kind='phase', the overlap count of add with 'no_overlap', 'not valid for 2D' in add with 'distances' for 1D fields, the messages of auxiliary_multiprocessing). No bare except: utils_math.distance chooses the axis with ndim, and Vector_field_XYZ.to_Vector_field_XZ/YZ check whether H and n are None. add and sub with a tuple of fields modified the first field (t.u = self.u without copy); add failed with Scalar_field_X (only masks and sources were accepted), now it raises TypeError for unsupported classes. Tests in tests/test_prints_excepts.py.
  - Single precision (complex64) in the GPU and the CPU: backend.set_default_precision('single') or 'with backend.precision("single"):'; the fields are stored in complex128. First algorithms (backend.SINGLE_PRECISION): Scalar_field_XY.RS, Scalar_field_XYZ.RS and Vector_field_XY.VRS. The RS kernel in single precision keeps the large phase k abs(z) in double precision (R = abs(z) + (x^2 + y^2) / (R + abs(z))), since float32 rounds an argument of 1e5 rad by 0.01 rad; in the GPU it is one fused CuPy kernel, in the CPU numexpr in double. Errors of 1e-6 in the intensity and 2e-5 rad in the phase. RS of XY with 4096 x 4096 points: the GPU computation goes from 176 to 22 ms in a RTX 2080 Ti; the whole RS, 2.0 times faster (2.8 in a RTX 4060), limited by the copies between the computer and the GPU and by the creation of the new field. Tests in tests/test_precision_single.py.
  - Faster count of refractive indexes before WPM, with the same results: num_refractive_indexes (warning of cost of WPM in XZ and XYZ) removes the values one by one instead of sorting complex numbers (1024 x 1024 x 64: 0.96 -> 0.39 s), and warn_WPM_sampling takes the maximum in one pass. WPM of XYZ with 1024 x 1024 x 64 points: 3.4 -> 2.9 s in the GPU and 4.0 -> 3.6 s in the CPU; the rest is mostly the order of the axes (y, x, z) of XYZ. Tests in tests/test_WPM_checks_fast.py.
  - Notebooks with the changes of the wave propagation method, the lens and the medium: tutorial_scalar/algorithms/WPM, section 'Sampling in z' (a lens with dz = 1 um, with the warning and without focus, and with dz = 0.05 um; verbose prints the sampling); scalar_X/masks_x, paraxial and hyperbolic lens with numerical aperture 0.45 (the paraxial one focuses before f with half the peak); scalar_X/tutorial_x, propagation in a medium with n_background (the focal spot in water is narrower than in air).

  - tests/test_incident_field_XYZ.py: incident field at the beginning and source at z0 with WPM and BPM (zero before z0, same propagation as a field that starts at z0), as in XZ.

  - tests/test_masks_XYZ_rotation.py: rotations around the axis of a cylinder keep it, tilted cylinders (axis and Euler angles), the rotation dict is not modified, sphere and cube rotated around their centre.

  - Sphinx documentation without warnings of nested numbering (only index.rst is numbered), of missing images (the images of the interactive notebooks moved with them) and of docstrings (``|u|`` and similar written as literals, blank lines before indented lists). README with installation, quick start, highlights and animated images; links to the university, faculty, department and group in AUTHORS.
  - Sphinx documentation: ``|u|``, ``|z|``, ``|<S>|``, ``|E|^2`` and similar written as literals in HISTORY.rst and in 75 lines of docstrings (reStructuredText read them as substitutions: 40 errors), Example of Scalar_mask_XY.polygon as doctest, indentation of Scalar_mask_XY.axicon, and blank lines around the formulas of Scalar_field_X.to_far_field, Scalar_source_XY.gauss_beam, Vector_field_XY.VRS and VCZT.

  - RS notebook: the first Rayleigh-Sommerfeld integral is the exact one, with (ik - 1/R) as the kernel; it used only ik, the approximation for kR >> 1 (issue #3).

  - Docstrings of the modules scalar_* and vector_* (shown in the API of the documentation) with the same template: what the class is, how it is created with Diffractio(...), the shape of the arrays, main attributes and main methods by groups. They cited methods that no longer exist (RS_simple, polarization_states, gauss_wave...), missed those of v2 (CZT, WPM, VRS, BWPM, save_html...) and had parts copied from other modules. tests/test_module_docstrings.py checks that every method cited exists.

  - tests/test_drawing3D.py: coordinates of the pyvista grid with an off-centre sphere on a grid with different numbers of points in x, y, z; voxelize of an asymmetric box; all the drawings off screen; isometric view with z much longer than x, y; mp4 videos in H.264; sliders move the plane in real coordinates while dragged; save_html; draw_borders, titles and sliders of 'projections'; the planes are drawn in all the positions of the sliders.

  - Notebooks reviewed for the release: examples_vector/malus_law with an introduction; examples_vector/lens renamed half_cylinder (it is a half cylinder) and new examples_vector/converging_lens (a standard converging lens with vector propagation); examples_scalar/blazed_grating rewritten.

  - New notebook articles_scalar/dammann_grating (it was advanced_scalar/dammann): reproduction of Wu, Kang and Han, Optik 124, 2928 (2013), the powers of the 19 orders and the efficiency of the genetic algorithm design (Table 4), the sampling needed, the far field with a Gaussian beam and a lens (CZT, with the cos^3 of the angle), XZ and the 19 x 19 spots in 2D. double_grating moved to articles_scalar.

  - rotating_objects_xz moved to functioning/objects, only with the rotating square (the star removed).

  - masks_xz_procedures and masks_xyz_procedures: masks from build123d, a 2D sketch for XZ (a biconvex lens equal to Scalar_mask_XZ.lens, a prism with rounded corners, a pupil) and a 3D solid for XYZ (Scalar_mask_XYZ.cad).

  - examples_scalar/gauss_beam: 3D Gaussian beams characterized as in ISO 11146-1 (second moments, widths, azimuth, ellipticity, hyperbolic fit of the waist, Rayleigh length and M^2): a simple astigmatic beam, a general astigmatic (twisted) beam and a Hermite-Gauss HG10 beam (M^2 = 3), with a 3D view of the envelope with pyvista.

  - photon_sieve moved to articles_scalar and rewritten: the photon sieve of the hole-in-ring method of Pastor-Villarrubia et al., Optik 330, 172342 (2025), compared at the focus with the Fresnel zone plate of the same focal length and aperture (encircled power 0.383, article 0.379; the zone plate sends 18 % of its power to the Airy disk, as in the article).

  - advanced_vector/SLM: the SLM between a polarization state generator (polarizer and quarter wave plate) and a polarization state analyzer, with circularly polarized light. The four azimuths are optimized (scipy differential_evolution) for amplitude modulation (transmission 0.01 to 0.67, phase within 10 degrees) and for phase modulation (constant transmission within 0.6 %, 413 degrees of phase, close to the azimuths found before with particle swarm); a mask of 64 gray levels shows the two modes, and a lens written with a look-up table of phase (error 0.8 degrees) focuses a vortex beam.

  - tutorial_vector/vector_XZ/tutorial_xz: lines of energy flow, draw('streamlines'), with the default options and with other seeds, colors and widths.
  - articles_vector/half_plane_born_wolf: diffraction of a plane wave by a perfectly conducting half-plane, Sommerfeld's exact solution (Born and Wolf, Principles of Optics, §11.5) compared with BWPM: Figs. 11.11 (field behind the screen), 11.12 and 11.13 (amplitude and phase of H near the edge) and 11.14 (lines of energy flow with the vortices, draw('streamlines')), and the error of BWPM as a function of the distance to the edge, for E- and H-polarization.
  - articles_scalar/hankel_WPM_diffractive_lens: reproduction of Schmidt et al. 2017 with the frames R and RZ: the diffractive lens (f = 0.8 mm, 45 zones), the field behind the steps (Fig. 1a), the field on the axis with the second diffraction order at 0.36 mm that the thin element approximation does not predict (Fig. 1b) and the diffraction efficiencies of the first and second orders from 400 to 650 nm (Fig. 2).

  - tutorial_scalar/scalar_R and scalar_RZ: tutorials of the frames with rotational symmetry, and precision_and_times (comparison with XY and XYZ, effect of the window on the discrete spectrum, times).


1.1.0 (2025-08-07)
--------------------------------
Beta state

* Improvements:

  - numpy to 2.0.

  - new maskXY: widen, get_mask_size, arrow and make_edge.

  - 'scalar_mask_XZ' and 'scalar_mask_XYZ': add_thin_mask function has been implemented, to add a X_mask or XY mask in XZ or XYZ frames.

  - 'scalar_source_X' and scalar_source_XY: wavelets function has been implemented to generate a field with spherical waves or gaussian beams.
  
  - MTF function in scalar_XY and scalar_X fields has been improved to include incoherent and coherent cases.

  - profile_angle function in scalar_XY has been implemented to get 1D profile at any angle.

1.0.0 (2025-01-14)
--------------------------------
Beta state

  - Package has been moved to github: https://github.com/optbrea/diffractio/


* Improvements:

  - new fresnel_equations_kx, fresnel_equations, transmitances_reflectances_kx, transmitances_reflectances functions.
  
  - Pyvista has been implemented for 3D visualization. 

  - 'check_none' function (utils_common) has been implemented to check if a variable is None.

  - 'add function' (utils_common, and scalar_fields) has been modified to take into consideration different procedures for adding sources or masks.

  - 'oversampling function' has been implemented to increase the resolution of the masks (utils_common, and Scalar X, XY, XYZ, XZ, Z). This is also performed with the cut_resample function. However, this function oversamples with integer factors.

  - FP_WPM for vector XZ and XYZ fields has been implemented.

  - Implementation of scalar (intensity, phase, amplitude) and vector (irradiance, energy_density, etc) parameters in get function.

  - new module diffractio.py to import all the frames: u = Diffractio('scalar', 'source', x=x, wavelength=0.6328*um)  produced the same as u=Scalar_source_X(x=x, wavelength=0.6328*um)



* Fix bugs:

  - new definition of X mask: fresnel_lens
  
  - ndgrid -> meshgrid (this produced a lot of minor bugs)

  - bug in scalar_x field: kernelRSinverse and CZT when z<0. (backward propagation).
  

* Refactoring:

  - refraction_index -> refractive_index ... in all words.

  - XZ masks: sphere -> cylinder.
              semi-sphere -> semi-cylinder.
              square -> rectangle,


* New features:

  - XY masks: edge_rough, slit_rough, double_slit_rough, squares_nxm

  - XY masks: .dxf method for loading masks from .dxf files.

  - XZ masks: .dxf method for loading masks from .dxf files.

  - XZ masks: insert_array_masks, aspheric_lens, lens
  
  - XZ masks: New refractive_index_from_scalar_mask_XY method.
  
  - XYZ masks: .stl method for loading 3D masks from .stl files.

  - has_edges parameters in WPM and BPM methods can be an array masking in desired z positions.

  - vector XZ fields:   FPWPM algorithm has been implemented for vector propagation.

  - vector XYZ fields:   FPWPM algorithm has been implemented for vector propagation.

  - vector XY mask: q_plate, SLM, radial_polarizer, azimuthal_polarizer, RCP, LCP, RCP2LCP, LCP2 RCP.

  - new function: get_instance_size_MB to get the size of the instance in MBytes, and .size(verbose) method in all classes.

* Documentation:

  - New pages for the new features.
 
  - Changed citing reference to SPIE article:  Luis Miguel Sanchez-Brea, Angela Soria-Garcia, Joaquin Andres-Porras, Veronica Pastor-Villarrubia, Mahmoud H. Elshorbagy, Jesus del Hoyo Muñoz, Francisco Jose Torcal-Milla, and Javier Alda "Diffractio: an open-source library for diffraction and interference calculations", Proc. SPIE 12997, Optics and Photonics for Advanced Dimensional Metrology III, 129971B (18 June 2024); https://doi.org/10.1117/12.3021879 



0.2.3 (2023-11-21)
--------------------------------
Beta state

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


0.1.1 (2022-10-16)
--------------------------------
Beta state

* Vector fields are not longer paraxial.

  - The propagation algorithms implemented (VRS, VFFT and VCZT) provide :E_z: field. This allows to analyze longitudinal fields.The modules and classes eliminate changes their name. For example vector_paraxial_fields_X is now vector_fields_X.


* New propagation algorithm Chirped Z-Transform (CZT) is available for X and XY fields.

  - This algorithms produce similar results to RS and VRS fields, but there are significant advantages:

  - The output field is not necessarily the same as the input field. This is important, for example, when analyzing the focus of a lens, since the computing time is dedicated to areas with light.

  - The output field does not necessarily have the same dimensionality of the input field. For example, when the mask is XY, we can have the data only at (x=0, y=0, z) axis.

  - Acceleration in computing and reduction of memory usage.


* New modules for visualization and data analysis are provided.

  - Scalar_field_Z can be used, for example, to analysis of intensity light at axis.

  - Vector_fields_Z, Vector_fields_XZ, and Vector_fields_XYZ have been developed, as VCZT algorithm can provide these data.

* Plane Wave Descomposition algorithm (PWD) is deprecated.

* Some importante bugs have been solved. For example the definition of the spherical coordinates in some sources (which not used standard physics criterion).

* Mask parameters is removed in some XY masks, as lenses, FPZ, etc. The new way to do this is the .pupil() function.

* Smooth_refractive index can be used also for Wave Propagation Method algorithm (WPM).



0.1.0 (2022-10-12)
--------------------------------
Beta state


* Fix bugs:

  - radial and azimuthal vector waves
  - Change in criterion of plane waves to Physics (ISO 80000-2:2019 convention): https://en.wikipedia.org/wiki/Spherical_coordinate_system#Coordinate_system_conversions
  - constant_wave -> constant_polarization in vector_sources_XY
  - mask_circle -> pupil
  - 

* New vector_fields_XY:

  - vector_paraxial_fields -> vector_fields

* New schemes mainly for representation:

  - Scalar_field_Z
  - vector_X, vector_Z, vector_XZ, vector_XYZ


* New Scalar_mask_XY: 

  - angular_aperture 
  - edge_series 
  - slit_series 
  - rings


* New propagation algorithms:

  - WPM and BPM in 3D
  - WPM and BPM in 3D without storing intermediate planes
  - VFFT (vector FFT and inverse FFT)
  - VRS (vector Rayleigh-Sommerfeld propagation, with Ez field)
  - Chirped z-transform (CZT) for scalar fields
  - Chirped z-transform (VCZT) for vector fields


* Other:

  - Pupil function in XY and vector XY
  - Remove mask parameter from lenses. This may produce incompatibilities with former code
  - Improving drawings


0.0.13 (2021-08-11)
--------------------------------
Alpha state

* wpm bpm 3d, wpm without storing,  xy search focus
* fix bug 2D gratings
* fix bug aspheric X and new aspheric XY


0.0.11 and 0.0.12 (2021-05-09)
--------------------------------
Alpha state

* Solved big errata in vector_paraxial_masks
* Solved errata in XY: kernelRS and kernelRSinverse
* Improved documentation, tutorial and examples of vector_paraxial
* Scalar_mask_XY: dots
* Scalar_mask_X: dots
* change save_data in all classes to simplify
* Changes in docs to include WPM
* Execution tests



0.0.9 and 0.0.10 (2020-05-02)
--------------------------------
Alpha state

* Improvement to documentation (readthedocs)



0.0.7 and 0.0.8 (2020-05-02)
--------------------------------
Alpha state

* convert_mask -> extrude_mask
* Improved documentation
* Implemented PWD
* Reduced size of html



0.0.6 (2019-10-22)
------------------------
Alpha state

* Finished first version of examples and tutorial.


0.0.5 (2019-10-06)
------------------------
Alpha state

* Included vector (fields, sources, masks) modules, tests, and tutorial.

0.0.2 (2019-10-01)
------------------------
Alpha state

* copyreg removed (previous not worked)
* change fft to scipy: "from scipy.fftpack import fft, ifft, fftshift"


  First release on PyPI in pre-alpha state.



0.0.1 (2019-02-09)
------------------------
Pre-alpha state.

* Modules are passed to python3.

0.0.0 (2017-01-01)
------------------------
Pre-alpha state.

* I have been developing and using the module diffractio for at least 5 years for teaching and research. It was in python2 version and not completely clear.

