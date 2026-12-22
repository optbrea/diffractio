"""Source distribution (sdist) of diffractio: it must build the wheel and be accepted by PyPI (B193).

The sdist did not include requirements.txt, which setup.py reads, so pip could not install diffractio from it,
and it included docs/_build (the local html of the documentation): 154 MB, more than the 100 MB of PyPI.
"""

import importlib.util
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("build") is None or not (ROOT / "setup.py").exists(),
    reason="needs the package build and the source tree",
)


@pytest.fixture(scope="module")
def sdist(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dist")
    # without isolation: setuptools of the environment, no download
    subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    (path,) = out.glob("diffractio-*.tar.gz")
    return path


def test_sdist_contents(sdist):
    with tarfile.open(sdist) as tar:
        names = [name.split("/", 1)[1] for name in tar.getnames() if "/" in name]
    assert "requirements.txt" in names
    assert not [name for name in names if name.startswith("docs/_build")]
    assert not [name for name in names if ".pytest_cache" in name or "__pycache__" in name]
    assert sdist.stat().st_size < 100e6  # limit of PyPI for a file


def test_wheel_from_sdist(sdist, tmp_path):
    with tarfile.open(sdist) as tar:
        tar.extractall(tmp_path, filter="data")
    (source,) = tmp_path.glob("diffractio-*")
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(tmp_path / "wheel")],
        cwd=source,
        check=True,
        capture_output=True,
    )
    assert list((tmp_path / "wheel").glob("diffractio-*-py3-none-any.whl"))
