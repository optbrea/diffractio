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

``pip install diffractio`` installs only what is needed for scalar and vector fields, masks and propagation:
numpy, scipy, matplotlib, numexpr (2.11 or later), Pillow and py-pol. Some functions need more packages,
grouped as optional extras (from version 2.0). They are imported only when those functions are used, so diffractio
loads faster.

==============  ======================================  =========================================================
extra           packages                                used by
==============  ======================================  =========================================================
``3d``          pyvista                                 3D drawings (``draw`` of XYZ fields), ``save_html``,
                                                        ``video_isovalue``, ``Scalar_mask_XYZ.stl`` and ``cad``
``cad``         build123d, pyvista                      ``Scalar_mask_XYZ.cad`` with solids of build123d and .step
                                                        files (build123d needs numpy 2 or later)
``dxf``         ezdxf                                   ``Scalar_mask_XY.dxf``, ``Scalar_mask_XZ.dxf``
``gdsii``       gdstk                                   ``Scalar_mask_XY.gdsii``, ``Scalar_mask_XY.save_gdsii``
``excel``       pandas, openpyxl                        ``utils_optics.refractive_index``
``h5``          h5py                                    ``save_data`` and ``load_data`` in .h5 (HDF5) files
``slm``         opencv-python, screeninfo               ``Scalar_field_XY.send_image_screen``
``notebooks``   ipykernel, ipywidgets, ipympl, PySide6  Jupyter notebooks (``%matplotlib widget`` and ``qt``)
``all``         all of the above
==============  ======================================  =========================================================

.. code-block:: console

   $ pip install "diffractio[3d]"
   $ pip install "diffractio[3d,notebooks]"     # several extras
   $ pip install "diffractio[all]"

If a function needs a package that is not installed, the error says which extra to install.

Videos (``video`` and ``video_isovalue``) are written with `ffmpeg`_, a program that is not installed with pip:

.. code-block:: console

   $ sudo apt install ffmpeg        # Debian and Ubuntu
   $ brew install ffmpeg            # macOS
   $ winget install ffmpeg          # Windows

.. _ffmpeg: https://ffmpeg.org


Updating diffractio
-------------------

To see which version is installed:

.. code-block:: console

   $ pip show diffractio
   $ python -c "import diffractio; print(diffractio.__version__)"

To update to the most recent release, in the same virtual environment where it was installed:

.. code-block:: console

   $ pip install --upgrade diffractio
   $ pip install --upgrade "diffractio[3d,notebooks]"     # with the extras that you use

``--upgrade`` updates diffractio, and the packages that it needs only when the installed version is too old.
To update also those packages to their most recent versions:

.. code-block:: console

   $ pip install --upgrade --upgrade-strategy eager diffractio

A given version can be installed, for example to go back to the previous one:

.. code-block:: console

   $ pip install "diffractio==2.0.0"

Version 2.0 changes some names and behaviours (for example, objects are created with
``Diffractio("scalar", "source", x=..., ...)``): see the list of changes in :doc:`history`. Code written for
1.x may need small changes; keeping each project in its own virtual environment allows having both versions.

If diffractio was installed from the sources (see below), it is updated from its folder:

.. code-block:: console

   $ git pull
   $ pip install ".[all]"          # not needed if it was installed in editable mode (pip install -e)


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
