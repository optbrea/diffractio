# !/usr/bin/env python3

# ----------------------------------------------------------------------
# Name:        diffractio_init.py
# Purpose:     Initialization for diffractio package
#
# Author:      Luis Miguel Sanchez Brea
#
# Created:     2024
# Licence:     GPLv3
# ----------------------------------------------------------------------


"""Diffractio: scalar and vector diffraction and interference in Python.

The package gives the class ``Diffractio``, which creates all the sources, masks and fields, and the units::

    from diffractio import Diffractio, degrees, mm, nm, um

Lengths are in micrometers (``um = 1``): ``nm``, ``um``, ``mm``, ``m`` and ``km``. Angles are in radians:
``degrees`` converts from degrees (``45 * degrees``).
"""

import datetime
import multiprocessing
import os
import sys
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
from matplotlib import cm, rcParams

if TYPE_CHECKING:  # only for editors and type checkers: at run time Diffractio is loaded by __getattr__
    from .diffractio import Diffractio

__author__ = """Luis Miguel Sanchez Brea"""
__email__ = "optbrea@ucm.es"
__version__ = "2.0.0"
name = "diffractio"

um = 1.0
nm = um / 1000.0
mm = 1000.0 * um
m = 1000.0 * mm
km = 1000.0 * m

degrees = np.pi / 180.0
s = 1.0
seconds = 1.0

eps = 1e-6
num_decimals = 4

no_date = False  # for test

now = datetime.datetime.now()
date_test = now.strftime("%Y-%m-%d_%H")

num_max_processors = multiprocessing.cpu_count()
# default number of threads of Scalar_field_XZ.RS: with all the logical cores the threads compete for the memory
# and RS is slower (24 threads: 0.067 s, 8 threads: 0.034 s; notebook functioning/performance/parallel_RS_threads)
num_threads_default = min(8, num_max_processors)

rcParams["figure.dpi"] = 75


# Security/Stability configuration for Qt backend on Linux (prevents freezes/crashes in Jupyter/VS Code)
os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "0"


def __getattr__(name: str):
    """Loads Diffractio only when it is used: `from diffractio import Diffractio`.

    Importing it here directly would load every class when only units are imported
    (`from diffractio import um, mm`), and the modules of the classes import this file.
    """
    if name == "Diffractio":
        from .diffractio import Diffractio

        return Diffractio
    raise AttributeError(f"module 'diffractio' has no attribute {name!r}")
