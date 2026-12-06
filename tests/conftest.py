"""Shared pytest configuration.

Tests never open windows: matplotlib draws with Agg and Qt renders offscreen.
This avoids blocking windows and crashes of the Qt GTK theme on some desktops.
Both can be overridden by setting the variables before running pytest.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
