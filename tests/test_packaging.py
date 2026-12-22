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

# without isolation, build uses setuptools of the environment (not installed by default since Python 3.12)
pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("build", "setuptools")) or not (ROOT / "setup.py").exists(),
    reason="needs the packages build and setuptools, and the source tree",
)


def _build(arguments: list, folder: Path):
    """python -m build without isolation; if it fails, the error shows its output."""
    result = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", *arguments], cwd=folder, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.fixture(scope="module")
def sdist(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dist")
    # without isolation: setuptools of the environment, no download
    _build(["--sdist", "--outdir", str(out)], ROOT)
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
    _build(["--wheel", "--outdir", str(tmp_path / "wheel")], source)
    assert list((tmp_path / "wheel").glob("diffractio-*-py3-none-any.whl"))
