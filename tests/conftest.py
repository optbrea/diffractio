"""Shared pytest configuration.

Tests never open windows: matplotlib draws with Agg and Qt renders offscreen.
This avoids blocking windows and crashes of the Qt GTK theme on some desktops.
Both can be overridden by setting the variables before running pytest.
"""

import os
import re
import shutil

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_collection_modifyitems(config, items):
    """The tests marked with pytest.mark.skip are never run (manual clicks, videos): they are not shown.
    The tests with skipif (no GPU, no ffmpeg) are still reported as skipped."""
    items[:] = [item for item in items if item.get_closest_marker("skip") is None]


def pytest_addoption(parser):
    parser.addoption(
        "--results",
        default="last",
        metavar="NAME",
        help="folder of tests_results/ for the figures and data of this run. The default one, last, is emptied "
        "at the start of each run; the others are kept.",
    )


def pytest_configure(config):
    """The modules of tests find the folder with diffractio.utils_tests.results_folder."""
    if hasattr(config, "workerinput"):  # pytest -n: only the main process empties it; the workers inherit the variable
        return
    name = config.getoption("--results")
    if not re.fullmatch(r"\w[\w.-]*", name):
        raise pytest.UsageError(f"--results={name}: it must be a name, not a path")
    folder = config.rootpath / "tests_results" / name
    os.environ["DIFFRACTIO_TESTS_RESULTS"] = folder.as_posix()
    if name == "last" and not config.option.collectonly:
        shutil.rmtree(folder, ignore_errors=True)


def pytest_collection_finish(session):
    """Creates the folders of the modules that are going to run."""
    if not session.config.option.collectonly:
        modules = {item.module for item in session.items if hasattr(item, "module")}
        for module in modules:
            if hasattr(module, "newpath"):
                os.makedirs(module.newpath, exist_ok=True)
