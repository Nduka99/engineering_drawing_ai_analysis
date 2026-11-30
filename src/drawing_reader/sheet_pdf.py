"""Draw a synthetic sheet as a PDF in one of three storage modes, as drawings arrive in
practice:

- "characters": text as font characters, so the PDF has a text layer;
- "strokes": the same text artists drawn as filled outlines, so the PDF has no text layer
  (as from a plotter driver or a PostScript print);
- a scan: the characters sheet rendered at 200 dpi, then degraded and thresholded to black and
  white, stored as an image-only PDF of the same page size.

Engineering drawings are exchanged as bitonal rasters at 200 or 300 pels per inch (MIL-R-28002A,
described in NIST report NISTIR 4970, 1992). The scan's defects follow Baird's document image
defect model (US patent 5,796,410, filed 1990, expired). Skew ~ N(0, 0.7) degrees, as the
patent measured on real pages; then its preferred ranges for test images: Gaussian blur sigma
~ N(0.7, 0.3) output pixels, per-pixel sensitivity noise sigma ~ N(0.125, 0.04) on a 0-1 ink
scale, and a threshold ~ N(0.25, 0.04) applied last. The model adds its noise within each
symbol's image, so here it is added only where the blurred ink reaches, and blank paper stays
white. Baird's jitter, which the patent calls subtle, is left out; so are dust and paper
texture, for which no measured model was found.
"""

import io
import math

import matplotlib

matplotlib.use("agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pypdfium2 as pdfium  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import IdentityTransform  # noqa: E402

from drawing_reader.drafting import Box, Mark, Run, Sheet  # noqa: E402

DPI = 200
FONT = "DejaVu Sans"
# Measured boxes are widened by this much on every side: pdfium's character boxes reach up to
# 0.8 pt past matplotlib's text extent.
PAD = 1.5
# Without these, matplotlib writes the time and its version into every file.
METADATA = {"CreationDate": None, "Creator": None, "Producer": None}
DASHES = {"solid": None, "hidden": (3.0, 1.5), "centre": (8.0, 1.5, 1.5, 1.5)}


def draw(sheet: Sheet, mode: str) -> tuple[bytes, list[list[Box]]]:
    """The sheet as PDF bytes, and each item's runs' boxes in page points (y up)."""
    if mode not in ("characters", "strokes"):
        raise ValueError(f"unknown mode: {mode}")
    width, height = sheet["page"]
    figure = plt.figure(figsize=(width / 72, height / 72), dpi=72)
    try:
        figure.patch.set_visible(False)
        for mark in sheet["marks"]:
            figure.add_artist(mark_artist(mark))
        for label in sheet["labels"]:
            figure.add_artist(text_artist(label, mode))
        texts = []
        for item in sheet["items"]:
            artists = [text_artist(r, mode) for r in item["runs"]]
            for artist in artists:
                figure.add_artist(artist)
            texts.append(artists)
        with matplotlib.rc_context(
            None if measured_hinted(sheet) else {"text.hinting": "no_hinting"}
        ):
            figure.canvas.draw()
            boxes = [[measured(a) for a in artists] for artists in texts]
        out = io.BytesIO()
        with matplotlib.rc_context({"pdf.fonttype": 42}):
            figure.savefig(out, format="pdf", metadata=METADATA)
    finally:
        plt.close(figure)
    return out.getvalue(), boxes


def measured_hinted(sheet: Sheet) -> bool:
    """Whether the sheet's text is measured hinted. Hinted at 72 dpi, matplotlib's default, a
    long line can measure shorter than the PDF prints it (10 pt short on an 88-character line at
    7 pt) or longer (16 pt at 6.5 pt); unhinted, it reached the PDF's characters on every line
    tried, erring wide by 0.3 to 4 pt. Layouts A and B keep the default, as their registered keys
    were measured with it; later layouts measure unhinted. The PDF itself is the same either
    way."""
    return sheet["layout"] in ("A", "B")


def mark_artist(mark: Mark) -> Line2D | Polygon:
    xs = [p[0] for p in mark["points"]]
    ys = [p[1] for p in mark["points"]]
    if mark["fill"]:
        return Polygon(
            list(zip(xs, ys, strict=True)),
            closed=True,
            facecolor="black",
            edgecolor="none",
            transform=IdentityTransform(),
        )
    line = Line2D(
        xs,
        ys,
        linewidth=mark["width"],
        color="black",
        transform=IdentityTransform(),
        solid_capstyle="butt",
        solid_joinstyle="miter",
    )
    dashes = DASHES[mark["style"]]
    if dashes is not None:
        line.set_dashes(dashes)
    return line


def text_artist(text: Run, mode: str) -> Text:
    artist = Text(
        text["x"],
        text["y"],
        text["text"],
        fontsize=text["size"],
        family=FONT,
        ha=text["ha"],
        va=text["va"],
        rotation=text["rotation"],
        rotation_mode="anchor",
        color="black",
        transform=IdentityTransform(),
    )
    if mode == "strokes":
        # A path effect makes every backend draw the glyph outlines as paths, laid out exactly
        # as the characters would be.
        artist.set_path_effects([patheffects.Normal()])
    return artist


def measured(artist: Text) -> Box:
    left, bottom, right, top = artist.get_window_extent().extents
    return (float(left) - PAD, float(bottom) - PAD, float(right) + PAD, float(top) + PAD)


# ---- scan -------------------------------------------------------------------------------------


def scan_params(rng: np.random.Generator) -> dict[str, float]:
    """One page's defects, drawn from the patent's distributions (clipped to stay sane)."""
    return {
        "dpi": float(DPI),
        "skew_degrees": round(float(np.clip(rng.normal(0.0, 0.7), -2.0, 2.0)), 3),
        "blur": round(float(np.clip(rng.normal(0.7, 0.3), 0.2, 1.5)), 3),
        "sensitivity": round(float(np.clip(rng.normal(0.125, 0.04), 0.0, 0.3)), 3),
        "threshold": round(float(np.clip(rng.normal(0.25, 0.04), 0.1, 0.4)), 3),
    }


def scan(characters: bytes, params: dict[str, float], rng: np.random.Generator) -> bytes:
    """An image-only PDF of the characters sheet as a black-and-white scan; `rng` gives the
    per-pixel noise (pass the generator that drew `params`)."""
    ink = 1.0 - render(characters, DPI).astype(np.float64) / 255.0
    black = degraded(ink, params, rng)
    return image_pdf(np.where(black, 0, 255).astype(np.uint8))


def degraded(ink: np.ndarray, params: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """Baird's defects on an ink image (0 paper, 1 ink): skew, blur, sensitivity noise, then
    the threshold; True where the scan is black. The noise goes only where the blurred ink
    reaches (the blur kernel stops at a tenth of its peak), as the model adds it within each
    symbol's image."""
    ink = blurred(skewed(ink, params["skew_degrees"]), params["blur"])
    noise = rng.normal(0.0, params["sensitivity"], ink.shape)
    noise[ink <= 0.0] = 0.0
    black: np.ndarray = ink + noise >= params["threshold"]
    return black


def render(pdf: bytes, dpi: int) -> np.ndarray:
    """Page 1 rendered in grey, 0 black to 255 white; one row per pixel row, top first.
    pdfium keeps page sizes as 32-bit floats, so 1190.52 pt at 200 dpi can come out one pixel
    wider (3308); the render is cut to the page's whole-pixel size."""
    page = pdfium.PdfDocument(pdf)[0]
    bitmap = page.render(scale=dpi / 72, grayscale=True)
    pixels = np.array(bitmap.to_numpy()).reshape(bitmap.height, bitmap.width)
    width, height = page.get_size()
    return pixels[: round(height * dpi / 72), : round(width * dpi / 72)].copy()


def scan_point(
    x: float, y: float, page: tuple[float, float], degrees: float
) -> tuple[float, float]:
    """Where a point of the page (points, y up) lies on its scan: turned anticlockwise by
    `degrees` about the page's centre."""
    cx, cy = page[0] / 2, page[1] / 2
    a = math.radians(degrees)
    dx, dy = x - cx, y - cy
    return (cx + dx * math.cos(a) - dy * math.sin(a), cy + dx * math.sin(a) + dy * math.cos(a))


def scan_box(box: Box, page: tuple[float, float], degrees: float) -> Box:
    """The box on the scan that holds a page box: the bounds of its four turned corners."""
    corners = [scan_point(x, y, page, degrees) for x in (box[0], box[2]) for y in (box[1], box[3])]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def skewed(ink: np.ndarray, degrees: float) -> np.ndarray:
    """The image turned anticlockwise by `degrees` about its centre, as `scan_point` turns the
    page: each output pixel takes the nearest source pixel; outside the page is blank."""
    rows, cols = ink.shape
    a = math.radians(degrees)
    # Pixel centres in page-like coordinates (x right, y up), relative to the centre.
    ys, xs = np.mgrid[0:rows, 0:cols]
    dx = xs + 0.5 - cols / 2
    dy = rows / 2 - (ys + 0.5)
    # Turn back by the angle to find each output pixel's source.
    sx = dx * math.cos(a) + dy * math.sin(a)
    sy = -dx * math.sin(a) + dy * math.cos(a)
    col = np.floor(sx + cols / 2).astype(int)
    row = np.floor(rows / 2 - sy).astype(int)
    inside = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
    out = np.zeros_like(ink)
    out[inside] = ink[row[inside], col[inside]]
    return out


def blurred(ink: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian blur, applied along each axis; the kernel stops at 2.12 sigma, where it falls
    below a tenth of its peak (Baird's truncation)."""
    radius = max(1, math.ceil(2.12 * sigma))
    weights = [math.exp(-(k * k) / (2 * sigma * sigma)) for k in range(-radius, radius + 1)]
    total = sum(weights)
    out = ink
    for axis in (0, 1):
        padded = np.pad(out, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)])
        summed = np.zeros_like(out)
        for k, weight in enumerate(weights):
            if axis == 0:
                summed += weight * padded[k : k + out.shape[0], :]
            else:
                summed += weight * padded[:, k : k + out.shape[1]]
        out = summed / total
    return out


def image_pdf(pixels: np.ndarray) -> bytes:
    """A one-page PDF holding only the image, one pixel per 1/200 inch."""
    rows, cols = pixels.shape
    figure = plt.figure(figsize=(cols / DPI, rows / DPI), dpi=DPI)
    try:
        figure.patch.set_visible(False)
        figure.figimage(pixels, cmap="gray", vmin=0, vmax=255)
        out = io.BytesIO()
        figure.savefig(out, format="pdf", dpi=DPI, metadata=METADATA)
    finally:
        plt.close(figure)
    return out.getvalue()
