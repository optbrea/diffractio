.. highlight:: shell

============
Installation
============

Diffractio requires Python 3.10 or later.


Stable release
--------------

It is recommended to install diffractio in a virtual environment:

.. code-block:: console

   $ python -m venv .venv
   $ source .venv/bin/activate      # Linux and macOS
   $ .venv\Scripts\activate         # Windows
   $ pip install diffractio

This installs the most recent stable release from PyPI. If you don't have `pip`_ installed, the
`Python installation guide`_ can guide you through the process.

.. _pip: https://pip.pypa.io
.. _Python installation guide: https://docs.python-guide.org/starting/installation/


Optional packages
-----------------

``pip install diffractio`` installs only what is needed for scalar and vector fields, masks and propagation
(numpy, scipy, matplotlib, numexpr, Pillow, psutil and py-pol). Some functions need more packages, grouped as
optional extras (from version 2.0). They are imported only when those functions are used, so diffractio loads faster.

.. code-block:: console

   $ pip install "diffractio[3d]"         # pyvista: draw_XYZ, save_html, video_isovalue, Scalar_mask_XYZ.stl
   $ pip install "diffractio[dxf]"        # ezdxf: Scalar_mask_XY.dxf, Scalar_mask_XZ.dxf
   $ pip install "diffractio[excel]"      # pandas, openpyxl: utils_optics.refractive_index
   $ pip install "diffractio[slm]"        # opencv-python, screeninfo: Scalar_field_XY.send_image_screen
   $ pip install "diffractio[notebooks]"  # ipykernel, ipywidgets, ipympl, PySide6 (%matplotlib widget / qt)
   $ pip install "diffractio[all]"        # all of them

Several extras can be combined, for example ``pip install "diffractio[3d,notebooks]"``. If a function needs a
package that is not installed, the error says which extra to install.

Videos (``video`` and ``video_isovalue``) are written with `ffmpeg`_, a program that is not installed with pip:

.. code-block:: console

   $ sudo apt install ffmpeg        # Debian and Ubuntu
   $ brew install ffmpeg            # macOS
   $ winget install ffmpeg          # Windows

.. _ffmpeg: https://ffmpeg.org


From sources
------------

The sources of diffractio can be downloaded from the `Github repo`_, with HTTPS or SSH:

.. code-block:: console

   $ git clone https://github.com/optbrea/diffractio.git
   $ git clone git@github.com:optbrea/diffractio.git

Once you have a copy of the source, install it from its folder:

.. code-block:: console

   $ cd diffractio
   $ pip install ".[all]"

To develop diffractio, install it in editable mode with the tools for tests, code style and documentation:

.. code-block:: console

   $ pip install -r requirements_dev.txt     # includes pip install -e ".[all]"
   $ pytest                                  # run the tests

.. _Github repo: https://github.com/optbrea/diffractio
