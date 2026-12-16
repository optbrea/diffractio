Interactive simulations
=======================================

Ways of interacting with the simulations of diffractio. The figures in this documentation are static:
run the notebooks to use the sliders and windows.

* **ipywidgets** (``interact``): the cell is executed again each time a control changes.
* **ipympl** (``%matplotlib widget``): the figure is updated in place inside the notebook, with matplotlib sliders.
* **External windows** (``%matplotlib qt``): the same matplotlib sliders in a Qt (PySide6) window.
* **3D** (pyvista, trame): see :doc:`source/interactive/sliders_xyz` and :doc:`source/interactive/drawing_xyz_interactive`.

.. toctree::
   :maxdepth: 2
   :glob:

   source/interactive/use_interact_visualize_profiles.ipynb
   source/interactive/interactive_in_diffractio.ipynb
   source/interactive/external_qt.ipynb
   source/interactive/far_field_sliders.ipynb
   source/interactive/sliders_xyz.ipynb
   source/interactive/drawing_xyz_interactive.ipynb
