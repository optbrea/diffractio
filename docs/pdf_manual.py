"""Sphinx extension for the manual in PDF: a selection of the documentation, given in pdf_manual.rst.

It only changes the PDF, not the web:

    * The figures are smaller (FIGURE_SCALE) and compressed (MAX_DPI, JPEG_QUALITY).
    * GIF images are replaced by one of their frames, and the badges of the README are removed.
    * The links to pages that are not in the PDF go to the web.
    * The two chapters 'Tutorials' have different titles.
    * The control characters of the outputs of the notebooks, which LaTeX does not accept, are removed.
"""

import hashlib
import io
import os
import re

from docutils import nodes
from PIL import Image
from sphinx import addnodes
from sphinx.transforms.post_transforms import SphinxPostTransform
from sphinx.util import docname_join

MANUAL = "pdf_manual"
WEB = "https://diffractio.readthedocs.io/en/latest/"
RAW_IMAGES = "https://raw.githubusercontent.com/optbrea/diffractio/main/docs/"
TITLES = {"tutorials_scalar": "Scalar tutorials", "tutorials_vector": "Vector tutorials"}

FIGURE_SCALE = 0.65  # size of the figures with respect to their original size
TEXT_WIDTH = 6.3  # inches
MAX_HEIGHT = 4.5  # inches
MAX_DPI = 150  # figures with more resolution, at their size in the PDF, are reduced
JPEG_QUALITY = 90
CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def pixels(value: str | None) -> float | None:
    """Number of pixels of the option width or height of an image. None if it is not given in pixels."""
    match = re.fullmatch(r"\s*([\d.]+)\s*(px)?\s*", str(value or ""))
    return float(match.group(1)) if match else None


def compress(image: Image.Image, width: float) -> tuple[bytes, str]:
    """Compresses an image which is drawn with a width in inches.

    PNG without losses, or JPEG when it is smaller. PNG with a palette is only used if the image has 256 colors or
    less: with more colors, the gradients of the colorbars have steps.

    Returns:
        content of the file, and its extension.
    """
    if image.mode != "RGB":  # white below the transparent pixels
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
    if image.width > MAX_DPI * width:
        size = round(MAX_DPI * width), round(MAX_DPI * width * image.height / image.width)
        image = image.resize(size, Image.Resampling.LANCZOS)
    png, jpeg = io.BytesIO(), io.BytesIO()
    if image.getcolors(256):
        image.quantize(256, dither=Image.Dither.NONE).save(png, "PNG", optimize=True)
    else:
        image.save(png, "PNG", optimize=True)
    image.save(jpeg, "JPEG", quality=JPEG_QUALITY, subsampling=0, optimize=True)
    if jpeg.tell() < png.tell():
        return jpeg.getvalue(), ".jpg"
    return png.getvalue(), ".png"


class PdfManual(SphinxPostTransform):
    """Changes of the document for the PDF."""

    default_priority = 5  # before the links are resolved (10) and the remote images are downloaded (100)
    formats = ("latex",)

    def run(self, **kwargs):
        for node in list(self.document.findall(nodes.image)):
            self.image(node)
        for node in list(self.document.findall(addnodes.pending_xref)):
            self.link(node)
        for node in self.document.findall(addnodes.start_of_file):
            if node["docname"] in TITLES:
                title = next(node.findall(nodes.title))
                title.children = []
                title += nodes.Text(TITLES[node["docname"]])
        for node in list(self.document.findall(nodes.Text)):
            if CONTROL_CHARACTERS.search(node):
                parent = node.parent
                parent.replace(node, nodes.Text(CONTROL_CHARACTERS.sub("", node)))
                parent.rawsource = CONTROL_CHARACTERS.sub("", parent.rawsource)

    def image(self, node: nodes.image):
        uri = node["uri"]
        if uri.startswith(RAW_IMAGES):
            uri = uri.removeprefix(RAW_IMAGES)
        elif "://" in uri:  # badges
            parent = node.parent
            parent.remove(node)
            if isinstance(parent, nodes.reference) and not parent.children:
                parent.parent.remove(parent)
            return

        filename = os.path.join(self.app.srcdir, uri)
        if not os.path.isfile(filename) or uri.lower().endswith((".svg", ".pdf")):
            return
        with Image.open(filename) as image:
            if image.format == "GIF":
                image.seek(getattr(image, "n_frames", 1) // 2)
            dpi = image.info.get("dpi", (96, 96))[0] or 96
            ratio = image.width / image.height
            width, height = pixels(node.get("width")), pixels(node.get("height"))
            if width:
                inches = width / 96
            elif height:
                inches = height / 96 * ratio
            else:
                inches = image.width / dpi
            inches = min(FIGURE_SCALE * inches, TEXT_WIDTH, MAX_HEIGHT * ratio)
            content, extension = compress(image, inches)

        folder = os.path.join(self.app.doctreedir, "pdf_images")
        os.makedirs(folder, exist_ok=True)
        uri = os.path.join(folder, hashlib.sha1(content).hexdigest()[:16] + extension)
        with open(uri, "wb") as file:
            file.write(content)

        node["uri"] = uri
        node["candidates"] = {"*": uri}
        self.env.images.add_file(self.env.docname, uri)
        node.attributes.pop("height", None)
        node.attributes.pop("scale", None)
        node["width"] = f"{inches:.2f}in"

    def link(self, node: addnodes.pending_xref):
        """Links to pages that are in the web but not in the PDF."""
        anchor = ""
        target = node.get("reftarget", "")
        if node.get("reftype") == "doc":
            docname = docname_join(node.get("refdoc", self.env.docname), target)
        elif node.get("reftype") == "ref":
            labels = self.env.get_domain("std").anonlabels
            docname, anchor = labels.get(target.lower(), labels.get(target, ("", "")))
        else:
            return
        if docname not in self.env.found_docs or docname in self.pages():
            return
        text = node.astext()
        if not node.get("refexplicit") and docname in self.env.titles:
            text = self.env.titles[docname].astext()
        uri = WEB + docname + ".html" + (f"#{anchor}" if anchor else "")
        node.replace_self(nodes.reference("", text, refuri=uri, internal=False))

    def pages(self) -> set[str]:
        """Pages of the PDF."""
        pages, pending = set(), [MANUAL]
        while pending:
            page = pending.pop()
            if page not in pages:
                pages.add(page)
                pending.extend(self.env.toctree_includes.get(page, []))
        return pages


def only_in_pdf(app):
    """pdf_manual.rst is not a page of the web."""
    if app.builder.format != "latex":
        app.config.exclude_patterns.append(MANUAL + ".rst")


def setup(app):
    app.connect("builder-inited", only_in_pdf)
    app.add_post_transform(PdfManual)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
