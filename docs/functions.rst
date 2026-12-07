Functions
=========

__init__.py
-----------

Functions: 0, 1 internal


  Internal: __getattr__

diffractio.py
-------------

Class **Diffractio**: 1 methods, 20 internal

  - load

  Internal: __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__

scalar_fields_X.py
------------------

Class **Scalar_field_X**: 35 methods, 7 internal

  - CZT
  - CZT_angular
  - CZT_points
  - MTF
  - RS
  - WPM
  - add
  - average_intensity
  - clear_field
  - conjugate
  - cut_resample
  - draw
  - duplicate
  - fft
  - filter
  - get
  - get_RS_minimum_z
  - get_edges
  - ifft
  - incident_field
  - insert_array_masks
  - insert_mask
  - intensity
  - inverse_amplitude
  - inverse_phase
  - load_data
  - normalize
  - oversampling
  - pupil
  - reduce_to_1
  - repeat_structure
  - rmul
  - save_data
  - size
  - to_far_field

  Internal: _RS_, __add__, __init__, __mul__, __rmul__, __str__, __sub__

Functions: 11, 0 internal

  - PWD_kernel
  - RS_quality
  - WPM_schmidt_kernel
  - extended_polychromatic_source
  - extended_source_multiprocessing
  - get_RS_minimum_z
  - kernelFresnel
  - kernelRS
  - kernelRSinverse
  - polychromatic_multiprocessing
  - quality_factor

scalar_fields_XY.py
-------------------

Class **Scalar_field_XY**: 46 methods, 14 internal

  - CZT
  - MTF
  - MTF_profile
  - MTF_profiles
  - MTF_radial
  - RS
  - WPM
  - add
  - apodization
  - average_intensity
  - beam_width_4s
  - binarize
  - clear_field
  - conjugate
  - cut_resample
  - discretize
  - draw
  - draw_profile
  - duplicate
  - fft
  - get
  - get_RS_minimum_z
  - get_amplitude
  - get_edges
  - get_mask_size
  - get_phase
  - ifft
  - incident_field
  - intensity
  - load_data
  - normalize
  - oversampling
  - profile
  - profile_angle
  - pupil
  - reduce_to_1
  - remove_phase
  - rmul
  - rotate
  - save_data
  - save_mask
  - search_focus
  - send_image_screen
  - size
  - surface_detection
  - video

  Internal: _RS_, __add__, __draw_amplitude__, __draw_field__, __draw_intensity__, __draw_phase__, __draw_real_field__, __draw_refractive_index__, __init__, __mul__, __rmul__, __rotate__, __str__, __sub__

Functions: 7, 1 internal

  - PWD_kernel
  - WPM_schmidt_kernel
  - get_RS_minimum_z
  - kernelFresnel
  - kernelRS
  - kernelRSinverse
  - quality_factor

  Internal: _bilinear_interpolate

scalar_fields_XYZ.py
--------------------

Class **Scalar_field_XYZ**: 40 methods, 9 internal

  - BPM
  - PWD
  - RS
  - RS_amplification
  - WPM
  - add
  - average_intensity
  - beam_widths
  - check_intensity
  - clear_field
  - clear_refractive_index
  - conjugate
  - cut_resample
  - draw_XY
  - draw_XYZ
  - draw_XZ
  - draw_YZ
  - draw_proposal
  - duplicate
  - final_field
  - get
  - incident_field
  - intensity
  - load_data
  - normalize
  - oversampling
  - reduce_to_1
  - rmul
  - save_data
  - save_html
  - search_focus
  - size
  - surface_detection
  - to_Scalar_field_XY
  - to_Scalar_field_XZ
  - to_Scalar_field_YZ
  - to_Scalar_field_Z
  - video
  - video_isovalue
  - xy_2_xyz

  Internal: _RS_single_z, __XYZ_rotate__, __XYZ_rotate_axis__, __XYZ_rotate_point__, __add__, __init__, __rmul__, __str__, __sub__

scalar_fields_XZ.py
-------------------

Class **Scalar_field_XZ**: 42 methods, 12 internal

  - BPM
  - BPM_back_propagation
  - BPM_inverse
  - BPM_polychromatic
  - PWD
  - RS
  - RS_polychromatic
  - WPM
  - WPM_polychromatic
  - average_intensity
  - beam_widths
  - check_intensity
  - clear_field
  - clear_refractive_index
  - cut_resample
  - detect_index_variations
  - draw
  - draw_incident_field
  - draw_profiles_interactive
  - draw_refractive_index
  - duplicate
  - fast_propagation
  - final_field
  - get
  - incident_field
  - intensity
  - load_data
  - mask_field
  - normalize
  - oversampling
  - profile_longitudinal
  - profile_transversal
  - reduce_to_1
  - refractive_index_from_scalar_mask_XY
  - rmul
  - rotate_field
  - save_data
  - search_focus
  - size
  - smooth_refractive_index
  - surface_detection
  - video

  Internal: _BPM_filters, _RS_single_z, __BPM__, __add__, __init__, __rmul__, __rotate__, __str__, __sub__, _detect_transitions_, _from_reversed, _reversed

Functions: 0, 1 internal


  Internal: __update__

scalar_fields_Z.py
------------------

Class **Scalar_field_Z**: 16 methods, 5 internal

  - DOF
  - FWHM1D
  - average_intensity
  - clear_field
  - conjugate
  - cut_resample
  - draw
  - duplicate
  - get
  - intensity
  - load_data
  - normalize
  - oversampling
  - rmul
  - save_data
  - size

  Internal: __add__, __init__, __rmul__, __str__, __sub__

scalar_masks_X.py
-----------------

Class **Scalar_mask_X**: 29 methods, 1 internal

  - aspheric
  - binary_code
  - binary_code_positions
  - binary_grating
  - biprism_fresnel
  - biprism_fresnel_nh
  - blazed_grating
  - chirped_grating
  - chirped_grating_p
  - chirped_grating_q
  - dots
  - double_slit
  - dust
  - dust_different_sizes
  - filter
  - fourier_grating
  - fresnel_lens
  - gray_scale
  - lens
  - lens_spherical
  - mask_from_array
  - mask_from_function
  - prism
  - ronchi_grating
  - roughness
  - sine_grating
  - slit
  - super_gauss
  - two_levels

  Internal: __init__

scalar_masks_XY.py
------------------

Class **Scalar_mask_XY**: 83 methods, 1 internal

  - angular_aperture
  - angular_grating
  - angular_skeleton
  - archimedes_spiral
  - area
  - arrow
  - arrow_thin
  - aspheric
  - axicon
  - axicon_binary
  - binary_grating
  - biprism_fresnel
  - blazed_grating
  - bullseye
  - circle
  - circle_rough
  - circular_sector
  - cross
  - crossed_slits
  - dots
  - dots_regular
  - double_slit
  - double_slit_rough
  - dxf
  - edge_rough
  - edge_series
  - elliptical_phase
  - extrude_mask_x
  - filter
  - forked_grating
  - fourier_grating
  - fresnel_lens
  - fresnel_lens_rough
  - grating_2D
  - grating_2D_chess
  - gray_scale
  - hammer
  - hermite_gauss_binary
  - hyperbolic_grating
  - image
  - insert_array_masks
  - inverse_amplitude
  - inverse_phase
  - laguerre_gauss_binary
  - laguerre_gauss_spiral
  - lens
  - lens_cylindrical
  - lens_spherical
  - make_edge
  - mask_from_function
  - masks_to_positions
  - one_level
  - photon_sieve
  - polygon
  - prism
  - radial_grating
  - radial_skeleton
  - regular_polygon
  - repeat_structure
  - ring
  - ring_rough
  - rings
  - ronchi_grating
  - roughness
  - set_amplitude
  - set_phase
  - sine_edge_grating
  - sine_grating
  - sinusoidal_slit
  - slit
  - slit_rough
  - slit_series
  - square
  - square_circle
  - squares_nxm
  - star
  - super_ellipse
  - super_gauss_circular
  - super_gauss_square
  - superformula
  - triangle
  - two_levels
  - widen

  Internal: __init__

scalar_masks_XYZ.py
-------------------

Class **Scalar_mask_XYZ**: 11 methods, 1 internal

  - add_thin_mask
  - aspheric_lens
  - cube
  - cylinder
  - extrude_mask_XY
  - extrude_mask_XZ
  - lens
  - mask_from_function
  - object_by_surfaces
  - sphere
  - stl

  Internal: __init__

scalar_masks_XZ.py
------------------

Class **Scalar_mask_XZ**: 35 methods, 1 internal

  - add_surfaces
  - add_thin_mask
  - aspheric_lens
  - aspheric_surface_z
  - biprism
  - blazed_grating
  - cylinder
  - discretize_refractive_index
  - dots
  - dxf
  - extrude_mask
  - image
  - insert_array_masks
  - layer
  - lens
  - mask_from_array
  - mask_from_function
  - multilevel_grating
  - object_by_surfaces
  - polygon
  - prism
  - probe
  - repeat_structure
  - ronchi_grating
  - rough_sheet
  - semi_cylinder
  - semi_plane
  - shaped_slit
  - sine_grating
  - slit
  - slit_vertex
  - square
  - square_circle
  - super_ellipse
  - wedge

  Internal: __init__

scalar_sources_X.py
-------------------

Class **Scalar_source_X**: 10 methods, 1 internal

  - gauss_beam
  - gauss_beams_several_inclined
  - gauss_beams_several_parallel
  - partial_coherence
  - plane_wave
  - plane_waves_dict
  - plane_waves_several_inclined
  - spherical_wave
  - super_gauss_beam
  - wavelets

  Internal: __init__

scalar_sources_XY.py
--------------------

Class **Scalar_source_XY**: 15 methods, 1 internal

  - bessel_beam
  - gauss_beam
  - gauss_beams_several_inclined
  - gauss_beams_several_parallel
  - hermite_gauss_beam
  - laguerre_beam
  - partial_coherence
  - plane_wave
  - plane_waves_dict
  - plane_waves_several_inclined
  - spherical_wave
  - super_gauss_beam
  - vortex_beam
  - wavelets
  - zernike_beam

  Internal: __init__

utils_common.py
---------------

Functions: 19, 0 internal

  - add
  - check_none
  - clear_all
  - computer_parameters
  - date_in_name
  - get_date
  - get_instance_size_MB
  - get_scalar
  - get_vector
  - import_optional
  - is_empty
  - load_data_common
  - oversampling
  - print_axis_info
  - rmul
  - save_data_common
  - several_propagations
  - sub
  - vector_to_scalar_fields

utils_drawing.py
----------------

Functions: 12, 0 internal

  - change_image_size
  - concatenate_drawings
  - draw2D
  - draw_edges
  - draw_several_fields
  - extract_image_from_video
  - make_video_from_file
  - normalize_draw
  - prepare_drawing
  - prepare_video
  - reduce_matrix_size
  - view_image

utils_drawing3D.py
------------------

Functions: 7, 5 internal

  - draw
  - load_stl
  - pyvista_grid
  - save_html
  - show_stl
  - video_isovalue
  - voxelize_volume_diffractio

  Internal: _add_title_3d, _display_scale, _isovalue_gif, _mask_surface, _view_isometric

utils_dxf.py
------------

Functions: 4, 0 internal

  - binarize
  - load_dxf
  - set_pixel_density
  - set_pixel_size

utils_math.py
-------------

Functions: 39, 1 internal

  - Bluestein_dft_x
  - Bluestein_dft_xy
  - amplitude2phase
  - binarize
  - cart2pol
  - curl
  - cut_function
  - delta_kronecker
  - discretize
  - distance
  - divergence
  - dot_product
  - fZernike
  - fft_convolution1d
  - fft_convolution2d
  - fft_correlation1d
  - fft_correlation2d
  - fft_filter
  - filter_edge_1D
  - filter_edge_2D
  - find_extrema
  - find_local_extrema
  - get_amplitude
  - get_edges
  - get_k
  - get_phase
  - laguerre_polynomial_nk
  - make_edge
  - nearest
  - nearest2
  - nextpow2
  - normalize
  - num_refractive_indexes
  - phase2amplitude
  - pol2cart
  - reduce_to_1
  - rotate_image
  - vector_product
  - warn_WPM_cost

  Internal: _stacklevel_outside_diffractio

utils_multiprocessing.py
------------------------

Class **auxiliar_multiprocessing**: 2 methods, 1 internal

  - execute_multiprocessing
  - method_single_proc

  Internal: __init__

Functions: 2, 1 internal

  - execute_multiprocessing
  - separate_from_iterable

  Internal: _get_context

utils_optics.py
---------------

Functions: 29, 0 internal

  - DOF
  - FWHM1D
  - FWHM2D
  - MTF_ideal
  - MTF_parameters
  - beam_width_1D
  - beam_width_2D
  - convert_amplitude2heigths
  - convert_phase2heigths
  - detect_intensity_range
  - determine_extrema
  - envelopes
  - field_parameters
  - fresnel_equations
  - fresnel_equations_kx
  - gauss_spectrum
  - get_MTF_frequency
  - get_cut_frequency
  - lines_mm_2_cycles_degree
  - lorentz_spectrum
  - normalize_field
  - refractive_index
  - roughness_1D
  - roughness_2D
  - size_from_diffraction_minima
  - transmitances_reflectances
  - transmitances_reflectances_kx
  - uniform_spectrum
  - width_percentage

utils_tests.py
--------------

Functions: 7, 1 internal

  - benchmark_num_pixels
  - benchmark_processors_n_pixels
  - comparison
  - ejecute_multiprocessing
  - run_benchmark
  - save_data_test
  - save_figure_test

  Internal: _test_slit_RS_XY

vector_fields_X.py
------------------

Class **Vector_field_X**: 11 methods, 10 internal

  - VCZT
  - apply_mask
  - clear_field
  - draw
  - duplicate
  - get
  - intensity
  - load_data
  - normalize
  - save_data
  - size

  Internal: __add__, __draw1__, __draw_fields__, __draw_intensities__, __draw_intensity__, __draw_param_ellipse__, __draw_phases__, __draw_stokes__, __init__, __str__

vector_fields_XY.py
-------------------

Class **Vector_field_XY**: 19 methods, 15 internal

  - IVFFT
  - VCZT
  - VFFT
  - VRS
  - apply_mask
  - clear
  - cut_resample
  - draw
  - duplicate
  - get
  - intensity
  - load_data
  - normalize
  - pupil
  - refractive_index_from_scalarXY
  - save_data
  - size
  - surface_detection
  - to_py_pol

  Internal: __add__, __draw1__, __draw_E2H2__, __draw_EH__, __draw_ellipses__, __draw_fields__, __draw_intensities__, __draw_intensities_rz__, __draw_intensity__, __draw_param_ellipse__, __draw_phases__, __draw_stokes__, __init__, __rotate__, __str__

Functions: 1, 1 internal

  - draw2D_XY

  Internal: _compute1Elipse__

vector_fields_XYZ.py
--------------------

Class **Vector_field_XYZ**: 18 methods, 3 internal

  - FP_WPM
  - clear_field
  - draw_XY
  - draw_XZ
  - draw_YZ
  - duplicate
  - get
  - incident_field
  - intensity
  - load_data
  - normalize
  - refractive_index_from_scalarXYZ
  - save_data
  - size
  - to_Vector_field_XY
  - to_Vector_field_XZ
  - to_Vector_field_YZ
  - to_Vector_field_Z

  Internal: __add__, __init__, __str__

Functions: 2, 1 internal

  - FP_PWD_kernel_simple
  - FP_WPM_schmidt_kernel

  Internal: _compute1Elipse__

vector_fields_XZ.py
-------------------

Class **Vector_field_XZ**: 19 methods, 23 internal

  - BWPM
  - FP_WPM
  - apply_mask
  - bwpm_kernel
  - check_energy
  - clear_field
  - cut_resample
  - draw
  - duplicate
  - final_field
  - get
  - incident_field
  - intensity
  - load_data
  - normalize
  - refractive_index_from_scalarXZ
  - save_data
  - size
  - surface_detection

  Internal: __add__, __draw1__, __draw_E2H2__, __draw_EH__, __draw_E__, __draw_all__, __draw_arrows__, __draw_directions__, __draw_ellipses__, __draw_energy_density__, __draw_fields__, __draw_intensities__, __draw_intensity__, __draw_irradiance__, __draw_param_ellipse__, __draw_phases__, __draw_poynting_total__, __draw_poynting_vector__, __draw_poynting_vector_averaged__, __draw_refractive_index__, __draw_stokes__, __init__, __str__

Functions: 6, 0 internal

  - BWPM_kernel_simple
  - BWPM_schmidt_kernel
  - FP_PWD_kernel_simple
  - FP_PWD_kernel_simple_proposal
  - FP_WPM_schmidt_kernel
  - draw2D_xz

vector_fields_Z.py
------------------

Class **Vector_field_Z**: 9 methods, 10 internal

  - clear_field
  - draw
  - duplicate
  - get
  - intensity
  - load_data
  - normalize
  - save_data
  - size

  Internal: __add__, __draw1__, __draw_fields__, __draw_intensities__, __draw_intensity__, __draw_param_ellipse__, __draw_phases__, __draw_stokes__, __init__, __str__

vector_masks_XY.py
------------------

Class **Vector_mask_XY**: 21 methods, 5 internal

  - LCP
  - LCP2RCP
  - RCP
  - RCP2LCP
  - SLM
  - apply_circle
  - azimuthal_polarizer
  - complementary_masks
  - draw
  - duplicate
  - from_py_pol
  - half_waveplate
  - multilevel_mask
  - polarizer_linear
  - polarizer_retarder
  - pupil
  - q_plate
  - quarter_waveplate
  - radial_polarizer
  - scalar_to_vector_mask
  - vacuum

  Internal: __add__, __init__, __mul__, __rmul__, __str__

Functions: 1, 0 internal

  - rotation_matrix_Jones

vector_sources_XY.py
--------------------

Class **Vector_source_XY**: 9 methods, 1 internal

  - azimuthal_inverse_wave
  - azimuthal_wave
  - constant_polarization
  - local_polarized_vector_wave
  - local_polarized_vector_wave_hybrid
  - local_polarized_vector_wave_radial
  - radial_inverse_wave
  - radial_wave
  - spiral_polarized_beam

  Internal: __init__

Functions: 1, 0 internal

  - define_initial_field

Summary
-------

========================  ========  ========  =========
Module                     Classes   Methods  Functions
========================  ========  ========  =========
__init__.py                      0         0          1
diffractio.py                    1        21          0
scalar_fields_X.py               1        42         11
scalar_fields_XY.py              1        60          8
scalar_fields_XYZ.py             1        49          0
scalar_fields_XZ.py              1        54          1
scalar_fields_Z.py               1        21          0
scalar_masks_X.py                1        30          0
scalar_masks_XY.py               1        84          0
scalar_masks_XYZ.py              1        12          0
scalar_masks_XZ.py               1        36          0
scalar_sources_X.py              1        11          0
scalar_sources_XY.py             1        16          0
utils_common.py                  0         0         19
utils_drawing.py                 0         0         12
utils_drawing3D.py               0         0         12
utils_dxf.py                     0         0          4
utils_math.py                    0         0         40
utils_multiprocessing.py         1         3          3
utils_optics.py                  0         0         29
utils_tests.py                   0         0          8
vector_fields_X.py               1        21          0
vector_fields_XY.py              1        34          2
vector_fields_XYZ.py             1        21          3
vector_fields_XZ.py              1        42          6
vector_fields_Z.py               1        19          0
vector_masks_XY.py               1        26          1
vector_sources_XY.py             1        10          1
**Total**                       20       612        161
========================  ========  ========  =========
