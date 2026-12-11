"""Shared pytest configuration.

Tests never open windows: matplotlib draws with Agg and Qt renders offscreen.
This avoids blocking windows and crashes of the Qt GTK theme on some desktops.
Both can be overridden by setting the variables before running pytest.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_collection_modifyitems(config, items):
    """The tests marked with pytest.mark.skip are never run (manual clicks, videos): they are not shown.
    The tests with skipif (no GPU, no ffmpeg) are still reported as skipped."""
    items[:] = [item for item in items if item.get_closest_marker("skip") is None]
