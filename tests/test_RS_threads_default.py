"""Default number of threads of Scalar_field_XZ.RS: at most 8, not all the logical cores.

In a laptop with 24 logical cores, RS of XZ (4096 x 256) takes 0.034 s with 8 threads and 0.067 s with 24: the
threads compete for the memory (notebook functioning/performance/parallel_RS_threads)."""

import inspect
import multiprocessing

import numpy as np

from diffractio import num_threads_default, um
from diffractio.diffractio import Diffractio
from diffractio.scalar_fields_XZ import Scalar_field_XZ


def test_default_number_of_threads():
    assert num_threads_default == min(8, multiprocessing.cpu_count())
    for method in (Scalar_field_XZ.RS, Scalar_field_XZ.RS_polychromatic):
        assert inspect.signature(method).parameters["num_processors"].default == num_threads_default


def test_RS_default_same_as_sequential():
    x = np.linspace(-50 * um, 50 * um, 256)
    u0 = Diffractio("scalar", "source", x=x, wavelength=0.6328 * um)
    u0.gauss_beam(x0=0, w0=10 * um, z0=0)
    fields = []
    for kwargs in ({}, {"num_processors": 1}):
        u = Diffractio("scalar", "field", x=x, z=np.linspace(20 * um, 200 * um, 64), wavelength=0.6328 * um)
        u.incident_field(u0)
        u.RS(**kwargs)
        fields.append(u.u)
    np.testing.assert_allclose(fields[0], fields[1], rtol=0, atol=1e-12 * np.abs(fields[1]).max())
