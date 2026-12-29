"""B240: the polar drawing of CZT_angular is log10(I / I_max), and its labels said -2, -4 and -6 dB. They are
-20, -40 and -60 dB. In the cartesian drawings the axis is I / I_max in logarithmic scale, and not log10(I / I_max)."""

import matplotlib.pyplot as plt
import numpy as np

from diffractio import degrees, mm, um
from diffractio.scalar_masks_X import Scalar_mask_X


def test_labels_in_dB():
    t = Scalar_mask_X(np.linspace(-10 * um, 10 * um, 256), 0.5 * um)
    t.slit(x0=0, size=2.5 * um)
    t.CZT_angular(theta=np.linspace(-60, 60, 65) * degrees, radius_obs=20 * mm, has_draw=2)
    ax = plt.gca()
    labels = [label.get_text() for label in ax.get_yticklabels()]
    # the radial coordinate is log10(I), and 1 dB = 10 log10(I)
    assert labels == [f"{10 * r:.0f} dB" for r in ax.get_yticks()]
    plt.close("all")


def test_label_of_the_cartesian_drawings():
    t = Scalar_mask_X(np.linspace(-10 * um, 10 * um, 256), 0.5 * um)
    t.slit(x0=0, size=2.5 * um)
    theta = np.linspace(-60, 60, 65) * degrees
    t.CZT_angular(theta=theta, radius_obs=20 * mm, has_draw=1)
    assert plt.gca().get_ylabel() == r"$I/I_{max}$"
    t.CZT_points(z=20 * mm * np.cos(theta), x=20 * mm * np.sin(theta), has_draw=True)
    assert plt.gca().get_ylabel() == r"$I/I_{max}$"
    plt.close("all")
