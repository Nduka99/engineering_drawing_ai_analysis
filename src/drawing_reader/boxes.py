"""Text boxes on a page drawn as strokes or held in a scan: PP-OCRv6 medium's text detector
(ONNX, CPU), post-processed as PaddleOCR's DBPostProcess does it.

- The page is rendered grey at 200 dpi with its rotation set to 0, padded to a multiple of 32
  pixels and normalised as the model's `inference.yml` says (ImageNet mean and deviation).
- The detector gives each pixel a probability of lying in text. Pixels above 0.2 are joined into
  8-connected components (from row runs, so no image library is needed).
- Each component becomes its minimum-area rectangle, in any direction, kept when its pixels'
  mean probability is at least 0.45 and both sides are at least 3 pixels. The rectangle is
  widened on every side by area × 1.4 / perimeter: DBPostProcess offsets the polygon by that
  distance, and for a rectangle the offset's minimum-area rectangle is the rectangle widened so.

Boxes are four corners in image pixels (y down), in rectangle order. A page with more
components than the detector's own candidate limit is refused (`limits.check_boxes`).

Measured on development sheets: every text object on the synthetic stroke sheets lies
at least 90% inside one box. A box holds one typeset line: a note's number with its note, a
symbol with its value, a value with its stacked tolerances.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from drawing_reader import limits

DPI = 200
THRESHOLD = 0.2  # DBPostProcess "thresh"
BOX_THRESHOLD = 0.45  # DBPostProcess "box_thresh"
UNCLIP_RATIO = 1.4  # DBPostProcess "unclip_ratio"
MIN_SIDE = 3.0  # pixels
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DEVIATION = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL = Path("models/pp-ocrv6-medium-det/inference.onnx")

Point = tuple[float, float]
Quad = list[Point]
Run = tuple[int, int, int]  # row, first column, column after the last


def session(model: Path = MODEL) -> Any:
    return ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])


def render(page: Any) -> np.ndarray:
    """The page grey at DPI with its rotation set to 0, so pixels map straight to page points
    (x right, y down from the top), refused first if the render breaks the pixel limit."""
    page.set_rotation(0)
    width, height = page.get_size()
    limits.check_render(width, height, DPI)
    pixels: np.ndarray = page.render(scale=DPI / 72, grayscale=True).to_numpy()
    grey = pixels[:, :, 0] if pixels.ndim == 3 else pixels
    # pdfium keeps page sizes as 32-bit floats: cut to the page's whole-pixel size.
    return grey[: round(height * DPI / 72), : round(width * DPI / 72)].copy()


def probability(detector: Any, grey: np.ndarray) -> np.ndarray:
    """The detector's text probability for each pixel of a grey image (0 black, 255 white)."""
    height, width = grey.shape
    padded = np.full((-(-height // 32) * 32, -(-width // 32) * 32), 255, dtype=np.uint8)
    padded[:height, :width] = grey
    colour = np.repeat(padded[:, :, None], 3, axis=2).astype(np.float32) / 255.0
    tensor = ((colour - MEAN) / DEVIATION).transpose(2, 0, 1)[None]
    name = detector.get_inputs()[0].name
    found: np.ndarray = detector.run(None, {name: tensor})[0][0, 0, :height, :width]
    return found


def runs_of(row: np.ndarray) -> list[tuple[int, int]]:
    """The (start, end) column spans where a boolean row is true."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2], strict=True)]


def components(mask: np.ndarray, diagonal: bool = True) -> list[list[Run]]:
    """The 8-connected components of a boolean image, each as its row runs. Runs on adjacent
    rows join when their spans touch, diagonals included (union-find over run indices). Both
    rows' runs are sorted and disjoint, so one pass with a moving start finds every touching
    pair. With `diagonal` false the components are 4-connected (runs join only where their spans
    overlap): the paper round 8-connected ink, which a thin slanted stroke still closes."""
    reach = 0 if diagonal else 1
    parent: list[int] = []

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    every: list[Run] = []
    above: list[tuple[int, int, int]] = []
    for row in range(mask.shape[0]):
        here = []
        first_open = 0
        for start, end in runs_of(mask[row]):
            index = len(parent)
            parent.append(index)
            # A run above that ends before this one starts touches no later run either.
            while first_open < len(above) and above[first_open][1] < start + reach:
                first_open += 1
            scan = first_open
            while scan < len(above) and above[scan][0] <= end - reach:
                one, other = root(index), root(above[scan][2])
                if one != other:
                    parent[other] = one
                scan += 1
            here.append((start, end, index))
            every.append((row, start, end))
        above = here
    grouped: dict[int, list[Run]] = {}
    for index, run in enumerate(every):
        grouped.setdefault(root(index), []).append(run)
    return list(grouped.values())


def hull(points: list[Point]) -> list[Point]:
    """The convex hull, anticlockwise in y-up terms (Andrew's monotone chain)."""
    ordered = sorted(set(points))
    if len(ordered) < 3:
        return ordered

    def turn(o: Point, a: Point, b: Point) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point] = []
    for point in ordered:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[Point] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def rectangle(points: list[Point]) -> tuple[Point, float, float, float]:
    """The minimum-area rectangle around the points: centre, width along its angle, height, and
    angle in radians. One side of it lies along a hull edge, so each edge is tried."""
    shape = hull(points)
    best: tuple[float, Point, float, float, float] | None = None
    for index, (x0, y0) in enumerate(shape):
        x1, y1 = shape[(index + 1) % len(shape)]
        angle = math.atan2(y1 - y0, x1 - x0)
        cos, sin = math.cos(-angle), math.sin(-angle)
        along = [x * cos - y * sin for x, y in shape]
        across = [x * sin + y * cos for x, y in shape]
        width, height = max(along) - min(along), max(across) - min(across)
        if best is None or width * height < best[0]:
            u, v = (max(along) + min(along)) / 2, (max(across) + min(across)) / 2
            centre = (
                u * math.cos(angle) - v * math.sin(angle),
                u * math.sin(angle) + v * math.cos(angle),
            )
            best = (width * height, centre, width, height, angle)
    if best is None:  # fewer than two points: no component reaches here (MIN_SIDE)
        raise ValueError("a rectangle needs at least two points")
    return best[1], best[2], best[3], best[4]


def corners(centre: Point, width: float, height: float, angle: float) -> Quad:
    cos, sin = math.cos(angle), math.sin(angle)
    found = []
    for du, dv in ((-width, -height), (width, -height), (width, height), (-width, height)):
        du, dv = du / 2, dv / 2
        found.append((centre[0] + du * cos - dv * sin, centre[1] + du * sin + dv * cos))
    return found


def box_of(runs: list[Run], chance: np.ndarray) -> Quad | None:
    """A component's widened rectangle, or None when it is too faint or too small."""
    points: list[Point] = []
    total = 0.0
    count = 0
    for row, start, end in runs:
        points += [(start, row), (end, row), (start, row + 1), (end, row + 1)]
        total += float(chance[row, start:end].sum())
        count += end - start
    if total / count < BOX_THRESHOLD:
        return None
    centre, width, height, angle = rectangle(points)
    if min(width, height) < MIN_SIDE:
        return None
    grow = width * height * UNCLIP_RATIO / (2 * (width + height))
    return corners(centre, width + 2 * grow, height + 2 * grow, angle)


def find(detector: Any, grey: np.ndarray) -> list[Quad]:
    """The page's text boxes, in image pixels."""
    chance = probability(detector, grey)
    found = components(chance > THRESHOLD)
    limits.check_boxes(len(found))
    boxes = []
    for runs in found:
        box = box_of(runs, chance)
        if box is not None:
            boxes.append(box)
    return boxes
