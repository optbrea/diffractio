# !/usr/bin/env python3

"""Counter of the propagations with verbose: it overwrites its line and ends it at the last step, so that the
next message starts in a new line (WPM printed '1023/1023Time = ...')."""

import numpy as np

from diffractio import um
from diffractio.diffractio import Diffractio
from diffractio.utils_common import print_progress


def test_print_progress(capsys):
    for step in range(1, 4):
        print_progress(step, 3, "WPM: ")
    assert capsys.readouterr().out == "WPM: 1/3\rWPM: 2/3\rWPM: 3/3\n"


def test_WPM_X_time_in_a_new_line(capsys):
    x = np.linspace(-20 * um, 20 * um, 128)
    u0 = Diffractio("scalar", "source", x=x, wavelength=0.6328 * um)
    u0.plane_wave()
    u0.WPM(lambda x, z, wavelength: np.ones_like(x), np.linspace(0, 10 * um, 11), verbose=True)
    lines = capsys.readouterr().out.split("\n")
    assert any(line.startswith("Time = ") for line in lines)
