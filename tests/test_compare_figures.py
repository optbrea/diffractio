"""Comparison of the figures of the tests with a base: pytest --compare and --accept."""

import numpy as np
from PIL import Image

from tests import compare_figures


def save(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8)).save(path)


def test_compare_and_accept(tmp_path):
    last, base, report = tmp_path / "last", tmp_path / "base", tmp_path / "comparison"
    image = np.full((100, 100, 3), 200)
    changed, noise = image.copy(), image.copy()
    changed[:10] = 0
    noise[:50] += 3  # it is not seen
    for name in ("equal", "noise", "changed", "size", "not_run"):
        save(base / "module" / f"{name}.png", image)
    save(last / "module" / "equal.png", image)
    save(last / "module" / "noise.png", noise)
    save(last / "module" / "changed.png", changed)
    save(last / "module" / "size.png", image[:50])
    save(last / "module" / "new.png", image)
    save(last / "utils_multiprocessing" / "times.png", image)

    output = compare_figures.compare(last, base, report)
    assert output["equal"] == ["module/equal.png", "module/noise.png"]
    assert output["changed"] == ["module/size.png", "module/changed.png"]
    assert output["new"] == ["module/new.png"]
    assert output["unstable"] == ["utils_multiprocessing/times.png"]
    page = (report / "index.html").read_text()
    assert "10.00 %" in page and "module/changed.difference.png" in page and "The sizes are different" in page
    assert (report / "module" / "changed.before.png").exists()

    assert compare_figures.accept(last, base) == 6
    output = compare_figures.compare(last, base, report)
    assert output["changed"] == output["new"] == []
    assert (base / "module" / "not_run.png").exists()
