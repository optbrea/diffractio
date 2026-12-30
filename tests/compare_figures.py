"""Comparison of the figures of the tests with those of a base (pytest --compare and --accept, see conftest.py).

The folders are inside tests_results/, which is not in git: last (figures of the last run), base (accepted figures) and
comparison (page with the figures that have changed: before, now and difference).
"""

import html
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

LEVEL = 12  # difference of a pixel that is seen, from 0 to 255
FRACTION = 1e-4  # fraction of different pixels to consider that a figure has changed
UNSTABLE = ("multiprocessing",)  # figures with computing times: they always change

STYLE = """body {font-family: sans-serif; margin: 2em; color: #222; background: #fff}
table {border-collapse: collapse; width: 100%} td {width: 33%; vertical-align: top; padding: 4px}
img {width: 100%; border: 1px solid #ccc} h2 {font-size: 1.05em; margin: 2em 0 .3em} p {margin: .3em 0}
code {background: #f0f0f0; padding: 2px 4px}"""


def difference(before: Path, now: Path):
    """Fraction of pixels that are different, and image with them in red over the present figure in light gray."""
    old, new = (np.asarray(Image.open(path).convert("RGB"), dtype=int) for path in (before, now))
    if old.shape != new.shape:
        return 1.0, None
    changed = np.abs(old - new).max(axis=2) > LEVEL
    image = np.repeat((180 + new.mean(axis=2) * 75 / 255)[:, :, None], 3, axis=2)
    image[changed] = (220, 0, 0)
    return changed.mean(), Image.fromarray(image.astype(np.uint8))


def compare(results: Path, base: Path, report: Path) -> dict:
    """Compares the figures .png of results with those of base, and writes report/index.html.

    Returns:
        dict: names of the figures 'equal', 'changed' (from the largest to the smallest change), 'new' and 'unstable'.
    """
    shutil.rmtree(report, ignore_errors=True)
    report.mkdir(parents=True)
    output = {"equal": [], "changed": [], "new": [], "unstable": []}
    fractions = {}
    for path in sorted(results.rglob("*.png")):
        name = path.relative_to(results).as_posix()
        if any(word in name for word in UNSTABLE):
            output["unstable"].append(name)
        elif not (base / name).exists():
            output["new"].append(name)
        else:
            fraction, image = difference(base / name, path)
            if fraction <= FRACTION:
                output["equal"].append(name)
                continue
            output["changed"].append(name)
            fractions[name] = fraction
            target = report / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(base / name, target.with_suffix(".before.png"))
            shutil.copy(path, target.with_suffix(".now.png"))
            if image is not None:
                image.save(target.with_suffix(".difference.png"))
    output["changed"].sort(key=lambda name: -fractions[name])

    page = [
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Figures of the tests</title><style>{STYLE}"
    ]
    page.append(f"</style></head><body><h1>Figures of the tests</h1><p>{summary(output)}</p>")
    page.append("<p>If the changes are right: <code>pytest --accept</code>. The present figures are the new base.</p>")
    for name in output["changed"]:
        stem = html.escape(name[: -len(".png")])
        page.append(f"<h2>{html.escape(name)} &ndash; {100 * fractions[name]:.2f} % of the pixels</h2><table><tr>")
        for kind in ("before", "now", "difference"):
            exists = (report / name).with_suffix(f".{kind}.png").exists()
            image = f"<img src='{stem}.{kind}.png' alt='{kind}'>" if exists else "The sizes are different"
            page.append(f"<td><p>{kind}</p>{image}</td>")
        page.append("</tr></table>")
    if output["new"]:
        page.append("<h2>New figures, not in the base</h2><ul>")
        page.extend(f"<li>{html.escape(name)}</li>" for name in output["new"])
        page.append("</ul>")
    page.append("</body></html>")
    (report / "index.html").write_text("\n".join(page), encoding="utf-8")
    return output


def summary(output: dict) -> str:
    text = f"{len(output['changed'])} changed, {len(output['new'])} new, {len(output['equal'])} equal"
    if output["unstable"]:
        text += f", {len(output['unstable'])} not compared (computing times)"
    return text


def accept(results: Path, base: Path) -> int:
    """Copies the figures of results to base. Those of the tests that have not been run are kept. Returns how many."""
    paths = list(results.rglob("*.png"))
    for path in paths:
        target = base / path.relative_to(results)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)
    return len(paths)
