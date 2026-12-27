"""Each module of diffractio has its page in docs/api and its entry in docs/modules.rst."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted(path.stem for path in (ROOT / "diffractio").glob("*.py") if not path.stem.startswith("_"))

# they are not in the wheel
pytestmark = pytest.mark.skipif(not (ROOT / "docs" / "modules.rst").exists(), reason="needs the source tree")


@pytest.mark.parametrize("module", MODULES)
def test_module_is_in_the_documentation(module):
    page = ROOT / "docs" / "api" / f"diffractio.{module}.rst"
    assert page.exists(), "make docs generates it"
    assert f".. automodule:: diffractio.{module}\n" in page.read_text(encoding="utf8")
    index = (ROOT / "docs" / "modules.rst").read_text(encoding="utf8").split()
    assert f"api/diffractio.{module}" in index
