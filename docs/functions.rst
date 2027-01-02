Functions
=========

__init__.py
-----------

Functions: 0, 1 internal


  Internal: __getattr__

backend.py
----------

Class **Backend**: 16 methods, 2 internal

  - asarray
  - available_memory
  - complex
  - compute_in_groups
  - fft
  - fft2
  - fftshift
  - free_memory
  - group_size
  - ifft
  - ifft2
  - ifftshift
  - memory_info
  - real
  - synchronize
  - to_numpy

  Internal: __init__, __repr__

Functions: 13, 3 internal

  - complex_dtype
  - fast_len
  - get_backend
  - get_default_device
  - get_default_precision
  - gpu_available
  - hankel1
  - is_single
  - precision
  - real_dtype
  - set_default_device
  - set_default_precision
  - set_num_threads

  Internal: _import_cupy, _load_cuda_libraries_from_pip, _name_and_number

diffractio.py
-------------

Class **Diffractio**: 1 methods, 25 internal

  - load

  Internal: __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__, __new__

quarantine.py
-------------

Functions: 16, 1 internal

  - benchmark_num_pixels
  - change_image_size
  - computer_parameters
  - convert_amplitude2heigths
  - date_in_name
  - detect_intensity_range
  - extract_image_from_video
  - get_cut_frequency
  - lines_mm_2_cycles_degree
  - lorentz_spectrum
  - make_video_from_file
  - print_axis_info
  - several_propagations
  - size_from_diffraction_minima
  - view_image
  - width_percentage

  Internal: _warn_quarantine

rigorous.py
-----------

Functions: 7, 8 internal

  - cylinder
  - cylinder_efficiencies
  - layers_from_profile
  - multilayer
  - rcwa_1d
  - sphere
  - sphere_efficiencies

  Internal: _check_polarization, _cylinder_coefficients, _fourier_matrix, _mie_coefficients, _mie_field, _radial_interpolation, _regions, _spherical

scalar_fields_R.py
------------------

Class **Hankel_transform**: 9 methods, 1 internal

  - T
  - apply_T
  - arrays
  - field_at
  - forward
  - inverse
  - propagate_planes
  - propagator
  - spectrum

  Internal: __init__

Class **Scalar_field_R**: 20 methods, 8 internal

  - PWD
  - RS
  - WPM
  - axial_field
  - clear_field
  - conjugate
  - draw
  - duplicate
  - encircled_energy
  - field_at
  - get
  - hankel
  - intensity
  - load_data
  - normalize
  - power
  - radius_encircled_energy
  - save_data
  - spectrum
  - to_XY

  Internal: __add__, __init__, __mul__, __rmul__, __str__, __sub__, _check_same_grid, _new

Functions: 2, 5 internal

  - hankel_WPM_step
  - hankel_positions

  Internal: _bessel_zeros, _kernel_RS_R, _rows_times_symmetric, _transform_matrix, _transform_matrix_in

scalar_fields_RZ.py
-------------------

Class **Scalar_field_RZ**: 19 methods, 5 internal

  - PWD
  - WPM
  - axial_field
  - clear_field
  - clear_refractive_index
  - draw
  - draw_refractive_index
  - duplicate
  - final_field
  - hankel
  - incident_field
  - intensity
  - load_data
  - power
  - profile_longitudinal
  - profile_transversal
  - save_data
  - search_focus
  - to_XZ

  Internal: __init__, __str__, _draw_borders, _field_R, _image

scalar_fields_X.py
------------------

Class **Scalar_field_X**: 40 methods, 9 internal

  - CZT
  - CZT_angular
  - CZT_points
  - MTF
  - PWD
  - RS
  - RS_fft_size
  - WPM
  - add
  - average_intensity
  - clear_field
  - conjugate
  - cut_resample
  - degree_of_paraxiality
  - draw
  - duplicate
  - encircled_energy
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
  - radius_encircled_energy
  - reduce_to_1
  - repeat_structure
  - rmul
  - save_data
  - size
  - to_far_field

  Internal: _PWD, _PWD_quality, _RS_, __add__, __init__, __mul__, __rmul__, __str__, __sub__

Functions: 20, 4 internal

  - CZT_error
  - CZT_planes
  - PWD_kernel
  - PWD_transfer_function
  - RS_minimum_z
  - RS_planes
  - RS_quality
  - WPM_schmidt_kernel
  - WPM_step
  - delta_kernel
  - extended_polychromatic_source
  - extended_source_multiprocessing
  - fft_axis
  - fft_focal
  - get_RS_minimum_z
  - kernelFresnel
  - kernelRS
  - kernelRSinverse
  - polychromatic_multiprocessing
  - quality_factor

  Internal: _is_near, _kernel_RS, _sum_RS, _sum_directions

scalar_fields_XY.py
-------------------

Class **Scalar_field_XY**: 51 methods, 16 internal

  - CZT
  - MTF
  - MTF_profile
  - MTF_profiles
  - MTF_radial
  - PWD
  - RS
  - RS_fft_shape
  - WPM
  - add
  - apodization
  - average_intensity
  - beam_width_4s
  - binarize
  - clear_field
  - conjugate
  - cut_resample
  - degree_of_paraxiality
  - discretize
  - draw
  - draw_profile
  - duplicate
  - encircled_energy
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
  - radius_encircled_energy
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

  Internal: _PWD, _PWD_quality, _RS_, __add__, __draw_amplitude__, __draw_field__, __draw_intensity__, __draw_phase__, __draw_real_field__, __draw_refractive_index__, __init__, __mul__, __rmul__, __rotate__, __str__, __sub__

Functions: 10, 7 internal

  - CZT_error
  - CZT_planes
  - PWD_kernel
  - RS_planes
  - WPM_schmidt_kernel
  - get_RS_minimum_z
  - kernelFresnel
  - kernelRS
  - kernelRSinverse
  - quality_factor

  Internal: _bilinear_interpolate, _is_near, _kernel_RS, _kernel_RS_single, _rs_single_gpu_kernel, _sum_RS, _sum_directions

scalar_fields_XYZ.py
--------------------

Class **Scalar_field_XYZ**: 42 methods, 12 internal

  - BPM
  - PWD
  - RS
  - WPM
  - add
  - average_intensity
  - beam_widths
  - check_intensity
  - clear_field
  - clear_refractive_index
  - conjugate
  - cut_resample
  - draw
  - draw_XY
  - draw_XYZ
  - draw_XZ
  - draw_YZ
  - duplicate
  - encircled_energy
  - final_field
  - get
  - incident_field
  - intensity
  - load_data
  - normalize
  - oversampling
  - radius_encircled_energy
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
  - video_slices
  - xy_2_xyz

  Internal: _RS_groups_of_planes, _RS_single_z, __XYZ_rotate__, __XYZ_rotate_axis__, __XYZ_rotate_point__, __add__, __init__, __rmul__, __str__, __sub__, _propagate_outside, _restart_from_sources

Functions: 0, 2 internal


  Internal: _duplicate_XYZ, _rotated_coordinates

scalar_fields_XZ.py
-------------------

Class **Scalar_field_XZ**: 44 methods, 14 internal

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
  - encircled_energy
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
  - radius_encircled_energy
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

  Internal: _BPM_filters, __BPM__, __add__, __init__, __rmul__, __rotate__, __str__, __sub__, _borders_for_drawing, _detect_transitions_, _from_reversed, _propagate_outside, _restart_from_sources, _reversed

Functions: 1, 3 internal

  - step_by_step

  Internal: __update__, _fingerprint, _polychromatic_intensity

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

scalar_masks_R.py
-----------------

Class **Scalar_mask_R**: 9 methods, 2 internal

  - axicon
  - circle
  - diffractive_lens
  - fresnel_lens
  - lens
  - one_level
  - ring
  - rings
  - thin_element

  Internal: __init__, _aperture

Functions: 1, 0 internal

  - lens_optical_path

scalar_masks_RZ.py
------------------

Class **Scalar_mask_RZ**: 8 methods, 1 internal

  - aspheric_lens
  - cylinder
  - diffractive_lens
  - layer
  - lens
  - object_between_surfaces
  - semi_plane
  - sphere

  Internal: __init__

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

Class **Scalar_mask_XY**: 85 methods, 1 internal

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
  - gdsii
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
  - save_gdsii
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

Class **Scalar_mask_XYZ**: 12 methods, 1 internal

  - add_thin_mask
  - aspheric_lens
  - cad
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

Functions: 0, 1 internal


  Internal: _rotation_matrix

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

Functions: 0, 1 internal


  Internal: _angle_and_rotation_point

scalar_sources_R.py
-------------------

Class **Scalar_source_R**: 5 methods, 2 internal

  - bessel_beam
  - gauss_beam
  - laguerre_beam
  - plane_wave
  - spherical_wave

  Internal: __init__, _k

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

Functions: 1, 0 internal

  - gauss_beam_parameters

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

utils_benchmark.py
------------------

Functions: 1, 10 internal

  - benchmark_threads

  Internal: _BPM_XZ, _CZT_XY, _RS_XY, _RS_XYZ, _RS_XZ, _WPM_XYZ, _WPM_XZ, _WPM_polychromatic_XZ, _lens_XZ, _points

utils_common.py
---------------

Functions: 14, 0 internal

  - add
  - check_none
  - get_date
  - get_instance_size_MB
  - get_scalar
  - get_vector
  - import_optional
  - is_empty
  - oversampling
  - print_progress
  - rmul
  - sub
  - vector_to_scalar_fields
  - warn_user

utils_drawing.py
----------------

Class **Draw_vector_1D**: 0 methods, 8 internal


  Internal: __draw1__, __draw_fields__, __draw_intensities__, __draw_intensity__, __draw_param_ellipse__, __draw_phases__, __draw_stokes__, _draw_panels

Functions: 26, 6 internal

  - add_colorbar
  - colorbar_label
  - colorbar_option
  - colorbar_setting
  - draw2D
  - draw2D_axes
  - draw_components
  - draw_edges
  - draw_several_fields
  - draw_streamlines
  - ellipse_color
  - log_scale
  - normalize_draw
  - normalize_draw_group
  - panels_layout
  - phase_colormap
  - phase_with_light
  - planes_of_video
  - prepare_drawing
  - reduce_matrix_size
  - row_of_field
  - set_scale
  - streamline_seeds
  - subplots_adjust
  - tight_layout
  - video_writer

  Internal: _height_width, _is_compressed, _number_of_cells, _reduce_image, _set_compressed_layout, _without_layout_engine

utils_drawing3D.py
------------------

Functions: 18, 27 internal

  - draw
  - draw_ellipses
  - draw_panels
  - draw_vectors
  - html_path
  - inside_mesh
  - load_stl
  - panels_data
  - polarization_ellipses
  - pyvista_grid
  - read_cad
  - save_html
  - shape_to_mesh
  - vector_arrows
  - vector_streamlines
  - video_isovalue
  - video_slices
  - voxelize_volume_diffractio

  Internal: _add_box, _add_contours, _add_lines, _add_panel_sliders, _add_title_3d, _allow_empty_mesh, _default_planes, _dilate, _display_scale, _fit_view, _isovalue_gif, _light_planes, _mask_surface, _plane_contours, _plane_edges, _plane_intersections, _prop_corners, _reserved_margins, _save_and_show, _shared_margins, _slice_center, _slider_widgets, _sliders_after_titles, _vector_grid, _video_positions, _view_isometric, _with_other_neighbour

utils_dxf.py
------------

Functions: 5, 0 internal

  - binarize
  - load_dxf
  - pixel_borders
  - set_pixel_size
  - units_to_um

utils_gdsii.py
--------------

Functions: 7, 0 internal

  - contour_to_polygons
  - phase_function
  - phase_layers
  - pixels_to_polygons
  - polygons_to_pixels
  - read_gdsii
  - write_gdsii

utils_math.py
-------------

Class **ExactAxis**: 1 methods, 1 internal

  - positions

  Internal: __init__

Functions: 65, 4 internal

  - PWD_quality
  - WPM_damping
  - absorbing_edges_option
  - amplitude2phase
  - aspheric_sag
  - binarize
  - cart2pol
  - chirp_z_sum
  - curl
  - cut_function
  - cut_resample_arrays
  - czt_phase_error
  - delta_kronecker
  - discretize
  - distance
  - divergence
  - dot_product
  - evaluate
  - exp_i
  - extend_field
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
  - gray_levels
  - grid_XYZ
  - index_on_plane
  - is_grazing
  - laguerre_polynomial_nk
  - make_edge
  - nearest
  - nearest2
  - nextpow2
  - normalize
  - num_refractive_indexes
  - outside_padding
  - padded_coordinates
  - phase2amplitude
  - planes_with_edges
  - pol2cart
  - reduce_to_1
  - rotate_image
  - spline_degree
  - surface_from_function
  - thick_lens
  - thick_lens_focal
  - undersampling_weight
  - uniform_step
  - vector_product
  - warn_BPM_reference
  - warn_PWD_quality
  - warn_RS_quality
  - warn_WPM_cost
  - warn_WPM_power
  - warn_WPM_sampling

  Internal: _array_module, _extend_last_axis, _neighbours, _stacklevel_outside_diffractio

utils_multiprocessing.py
------------------------

Class **auxiliary_multiprocessing**: 2 methods, 1 internal

  - execute_multiprocessing
  - method_single_proc

  Internal: __init__

Functions: 1, 1 internal

  - execute_multiprocessing

  Internal: _get_context

utils_optics.py
---------------

Functions: 29, 3 internal

  - DOF
  - FWHM1D
  - FWHM2D
  - FWHM2D_ellipse
  - MTF_ideal
  - MTF_parameters
  - beam_width_1D
  - beam_width_2D
  - convert_phase2heigths
  - degree_of_paraxiality
  - detect_surfaces
  - determine_extrema
  - encircled_energy
  - envelopes
  - field_parameters
  - fresnel_equations
  - fresnel_equations_kx
  - gauss_spectrum
  - get_MTF_frequency
  - normalize_field
  - radius_encircled_energy
  - refractive_index
  - roughness_1D
  - roughness_2D
  - roughness_from_coherence
  - thin_mask_index
  - transmitances_reflectances
  - transmitances_reflectances_kx
  - uniform_spectrum

  Internal: _cumulative_energy, _total_power, _upper_envelope

utils_rays.py
-------------

Class **Rays**: 13 methods, 5 internal

  - E
  - H
  - area
  - axes
  - draw
  - load
  - phase
  - propagate
  - reflect
  - refract
  - save_data
  - to_field
  - to_table

  Internal: __getitem__, __len__, __str__, _advance, _interact

Class **Plane**: 2 methods, 0 internal

  - distance
  - normal_and_curvature

Class **Sphere**: 3 methods, 1 internal

  - distance
  - from_vertex
  - normal_and_curvature

  Internal: __post_init__

Class **Cylinder**: 0 methods, 0 internal


Functions: 2, 2 internal

  - ray_axes
  - rays_from_plane

  Internal: _local_fit, _ray_pixels

utils_save.py
-------------

Functions: 5, 20 internal

  - load_into
  - load_object
  - new_object
  - read_file
  - save_object

  Internal: _check_extension, _convert_XYZ_axes, _decode_attributes, _decode_value, _diffractio_classes, _diffractio_version, _encode_object, _encode_value, _grids, _import_h5py, _is_gpu_array, _meshgrid_names, _print_info, _read_h5, _read_mat, _read_npz, _read_old_npz, _write_h5, _write_mat, _write_npz

utils_tests.py
--------------

Functions: 6, 1 internal

  - benchmark_processors_n_pixels
  - comparison
  - ejecute_multiprocessing
  - results_folder
  - run_benchmark
  - save_figure_test

  Internal: _test_slit_RS_XY

vector_fields_X.py
------------------

Class **Vector_field_X**: 14 methods, 3 internal

  - VCZT
  - apply_mask
  - clear_field
  - degree_of_paraxiality
  - draw
  - duplicate
  - encircled_energy
  - get
  - intensity
  - load_data
  - normalize
  - radius_encircled_energy
  - save_data
  - size

  Internal: __add__, __init__, __str__

vector_fields_XY.py
-------------------

Class **FPWPM_output**: 0 methods, 0 internal


Class **Vector_field_XY**: 24 methods, 17 internal

  - FPWPM
  - IVFFT
  - VCZT
  - VFFT
  - VRS
  - apply_mask
  - clear
  - cut_resample
  - degree_of_paraxiality
  - draw
  - duplicate
  - encircled_energy
  - get
  - intensity
  - load_data
  - normalize
  - pupil
  - radius_encircled_energy
  - refractive_index_from_scalarXY
  - save_data
  - size
  - surface_detection
  - to_py_pol
  - to_rays

  Internal: __add__, __draw1__, __draw_E2H2__, __draw_EH__, __draw_ellipses__, __draw_fields__, __draw_intensities__, __draw_intensities_rz__, __draw_intensity__, __draw_param_ellipse__, __draw_phases__, __draw_stokes__, __init__, __rotate__, __str__, _draw_panels, _panel_of_phase

Functions: 1, 1 internal

  - draw2D_XY

  Internal: _aplanatic_lens

vector_fields_XYZ.py
--------------------

Class **Vector_field_XYZ**: 29 methods, 9 internal

  - BWPM
  - FPWPM
  - FP_WPM
  - clear_field
  - degree_of_paraxiality
  - draw
  - draw_XY
  - draw_XZ
  - draw_YZ
  - draw_ellipses
  - draw_poynting
  - duplicate
  - encircled_energy
  - get
  - incident_field
  - intensity
  - load_data
  - normalize
  - radius_encircled_energy
  - refractive_index_from_scalarXYZ
  - save_data
  - save_html
  - size
  - to_Vector_field_XY
  - to_Vector_field_XZ
  - to_Vector_field_YZ
  - to_Vector_field_Z
  - to_rays
  - video_slices

  Internal: __add__, __init__, __str__, _edge_filters, _incident_planes, _magnitude_as_scalar_field, _propagate_outside, _restart_from_sources, _wpm_pass

Functions: 4, 3 internal

  - BWPM_kernel_simple
  - BWPM_schmidt_kernel
  - FPWPM_schmidt_kernel
  - FP_PWD_kernel_simple

  Internal: _BWPM_spectra, _FP_PWD_spectra, _propagate_in_layer

vector_fields_XZ.py
-------------------

Class **Vector_field_XZ**: 23 methods, 36 internal

  - BWPM
  - FPWPM
  - FP_WPM
  - apply_mask
  - check_energy
  - clear_field
  - cut_resample
  - degree_of_paraxiality
  - draw
  - duplicate
  - encircled_energy
  - final_field
  - get
  - incident_field
  - intensity
  - load_data
  - normalize
  - radius_encircled_energy
  - refractive_index_from_scalarXZ
  - save_data
  - size
  - surface_detection
  - to_rays

  Internal: __add__, __draw1__, __draw_E2H2__, __draw_EH__, __draw_E__, __draw_H__, __draw_S_background__, __draw_absorption__, __draw_all__, __draw_arrows__, __draw_current__, __draw_current_total__, __draw_directions__, __draw_ellipses__, __draw_energy_density__, __draw_fields__, __draw_intensities__, __draw_intensity__, __draw_irradiance__, __draw_param_ellipse__, __draw_phases__, __draw_poynting_total__, __draw_poynting_vector__, __draw_poynting_vector_averaged__, __draw_refractive_index__, __draw_stokes__, __draw_streamlines__, __init__, __str__, _draw_poynting_components, _draw_row, _draw_scalar_map, _edge_filters, _propagate_outside, _restart_from_sources, _wpm_pass

Functions: 6, 8 internal

  - BWPM_kernel_simple
  - BWPM_schmidt_kernel
  - FPWPM_schmidt_kernel
  - FP_PWD_kernel_simple
  - schmidt_kernel
  - wpm_planes

  Internal: _BWPM_spectra, _FP_PWD_spectra, _fits_in_cache, _gmres_of_reflections, _poynting_flux, _propagate_in_layer, _series_of_reflections, _warn_WPM_flux

vector_fields_Z.py
------------------

Class **Vector_field_Z**: 9 methods, 3 internal

  - clear_field
  - draw
  - duplicate
  - get
  - intensity
  - load_data
  - normalize
  - save_data
  - size

  Internal: __add__, __init__, __str__

vector_masks_XY.py
------------------

Class **Vector_mask_XY**: 21 methods, 6 internal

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

  Internal: __add__, __init__, __mul__, __rmul__, __str__, _draw_four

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
backend.py                       1        18         16
diffractio.py                    1        26          0
quarantine.py                    0         0         17
rigorous.py                      0         0         15
scalar_fields_R.py               2        38          7
scalar_fields_RZ.py              1        24          0
scalar_fields_X.py               1        49         24
scalar_fields_XY.py              1        67         17
scalar_fields_XYZ.py             1        54          2
scalar_fields_XZ.py              1        58          4
scalar_fields_Z.py               1        21          0
scalar_masks_R.py                1        11          1
scalar_masks_RZ.py               1         9          0
scalar_masks_X.py                1        30          0
scalar_masks_XY.py               1        86          0
scalar_masks_XYZ.py              1        13          1
scalar_masks_XZ.py               1        36          1
scalar_sources_R.py              1         7          0
scalar_sources_X.py              1        11          1
scalar_sources_XY.py             1        16          0
utils_benchmark.py               0         0         11
utils_common.py                  0         0         14
utils_drawing.py                 1         8         32
utils_drawing3D.py               0         0         45
utils_dxf.py                     0         0          5
utils_gdsii.py                   0         0          7
utils_math.py                    1         2         69
utils_multiprocessing.py         1         3          2
utils_optics.py                  0         0         32
utils_rays.py                    4        24          4
utils_save.py                    0         0         25
utils_tests.py                   0         0          7
vector_fields_X.py               1        17          0
vector_fields_XY.py              2        41          2
vector_fields_XYZ.py             1        38          7
vector_fields_XZ.py              1        59         14
vector_fields_Z.py               1        12          0
vector_masks_XY.py               1        27          1
vector_sources_XY.py             1        10          1
**Total**                       34       815        385
========================  ========  ========  =========
