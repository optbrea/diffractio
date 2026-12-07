.. highlight:: shell

============
Installation
============


Stable release
--------------

To install Python diffraction and interference, run this command in your terminal:

.. code-block:: console

	# Linux:
	$ pip3 install diffractio

	# Windows:
	$ pip install diffractio


This is the preferred method to install Python diffraction and interference, as it will always install the most recent stable release.

If you don't have `pip`_ installed, this `Python installation guide`_ can guide
you through the process.

.. _pip: https://pip.pypa.io
.. _Python installation guide: http://docs.python-guide.org/en/latest/starting/installation/


Optional packages
-----------------

``pip install diffractio`` installs only what is needed for scalar and vector fields, masks and propagation
(numpy, scipy, matplotlib, numexpr, Pillow, psutil, py-pol). Some functions need more packages, grouped as
optional extras. They are imported only when those functions are used, so diffractio loads faster.

.. code-block:: console

	$ pip install "diffractio[3d]"         # pyvista: draw_XYZ, save_html, video_isovalue, Scalar_mask_XYZ.stl
	$ pip install "diffractio[dxf]"        # ezdxf: Scalar_mask_XY.dxf, Scalar_mask_XZ.dxf
	$ pip install "diffractio[excel]"      # pandas, openpyxl: utils_optics.refractive_index
	$ pip install "diffractio[slm]"        # opencv-python, screeninfo: Scalar_field_XY.send_image_screen
	$ pip install "diffractio[notebooks]"  # ipykernel, ipywidgets, ipympl, PySide6 (%matplotlib widget / qt)
	$ pip install "diffractio[all]"        # everything

If a function needs a package that is not installed, the error says which extra to install.

Diffractio requires Python 3.10 or later.


From sources
------------

The sources for Python diffraction and interference can be downloaded from the `Github repo`_.

You can either clone the public repository:

.. code-block:: console

	$ git clone https://github.com/optbrea/diffractio.git
	$ git clone git@github.com:optbrea/diffractio.git



Once you have a copy of the source, you can install it with:

.. code-block:: console

	# Linux:
	$ python3 setup.py install

	# Windows:
	$ python setup.py install



.. _Github repo: https://github.com/optbrea/diffractio
