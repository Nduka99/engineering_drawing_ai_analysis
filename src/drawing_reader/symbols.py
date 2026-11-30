"""The pixel reader of drafting symbols: a region's ink matched against the library's templates.

Each library symbol (`symbol_library.LIBRARY`) is sampled into points along its strokes. Template
and ink are each moved so that their bounding box is centred on the origin and scaled so that the
box's larger side is 1: a symbol is read from its own ink, at any size and wherever it sits in its
compartment (drawings place and size symbols differently; NIST's are about 0.6 of their
compartment, ISO 7083's 0.75).

The score is the symmetric chamfer distance (Barrow et al. 1977): the mean distance from each
template point to the nearest ink and from each ink pixel to the nearest template point, each
truncated at TRUNCATE so a stray mark weighs little (Shotton et al.), divided by TRUNCATE to lie in
0..1. One direction alone cannot tell a symbol from a larger one that contains it (a circle inside
a position symbol). Measured on dev and not kept: Shotton et al.'s orientation term and a ranked
(partial Hausdorff) distance in place of the mean each read more symbols wrong.

Each lookup goes through a distance array computed once on a fine grid: the ink's for each
region, each template's when the module loads. A small search over scale, aspect and offset
absorbs the drawing's own proportions. The nearest template is taken only when its score is at
most MAX_SCORE and the next template's is at least MARGIN higher; otherwise the region stays
unread, for the person.
"""

import math
from itertools import product
from typing import TypedDict

import numpy as np

from drawing_reader.symbol_library import LIBRARY, Shape

STEP = 0.25  # grid units between a template's sampled points
GRID = 0.02  # normalised units per cell of the lookup arrays (finer than a symbol's pixel)
EXTENT = 0.75  # the arrays cover -EXTENT..EXTENT in normalised units
TRUNCATE = 0.15  # normalised units: the most one point's distance may count
SCALES = (0.9, 1.0, 1.1)
ASPECTS = (0.65, 0.8, 1.0, 1.25, 1.55)  # height against width, the larger side kept
OFFSETS = (-0.04, 0.0, 0.04)
SHIFTS = np.array(list(product(OFFSETS, repeat=2)))[:, None, :]
MAX_SCORE = 0.5  # no effect on dev from 0.3 to 0.5; to be checked by the letter attack
# Used where the pixel reader reads alone (scans): refitted on rendered dev scans (layout E seeds
# 400-419), the least margin with no wrong reading; the largest wrong one was 0.086.
MARGIN = 0.09
MAX_INK = 4000  # ink pixels a region may hold: a symbol region holds a few hundred

Point = tuple[float, float]


class Reading(TypedDict):
    """A region's reading: the symbol taken (None when unread), its score and the margin to the
    next template, and every template's score, nearest first, as evidence."""

    character: str | None
    score: float
    margin: float
    ranked: list[tuple[str, float]]


class Template(TypedDict):
    character: str
    points: np.ndarray  # (x, y) normalised
    distances: np.ndarray  # nearest point's distance per grid cell, truncated


# ---- templates ----------------------------------------------------------------------------


def shape_points(shape: Shape) -> list[Point]:
    """Points every STEP grid units along a shape's strokes."""
    kind, values = shape
    points: list[Point] = []
    if kind == "line":
        x0, y0, x1, y1 = values
        points.extend(along((x0, y0), (x1, y1)))
    elif kind in ("circle", "arc"):
        cx, cy, r = values[:3]
        start, end = (values[3], values[4]) if kind == "arc" else (0.0, 360.0)
        count = max(8, int(math.radians(end - start) * r / STEP))
        for i in range(count + 1):
            t = math.radians(start + (end - start) * i / count)
            points.append((cx + r * math.cos(t), cy - r * math.sin(t)))
    else:
        # A filled shape (an arrowhead) is sampled by its outline: sampled inside too, ISO 7083's
        # long solid heads outweighed a total runout's strokes, and drawings draw heads short or
        # open (measured on dev).
        corners = list(zip(values[::2], values[1::2], strict=True))
        for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
            points.extend(along(a, b))
    return points


def along(a: Point, b: Point) -> list[Point]:
    (x0, y0), (x1, y1) = a, b
    count = max(1, int(math.hypot(x1 - x0, y1 - y0) / STEP))
    return [(x0 + (x1 - x0) * i / count, y0 + (y1 - y0) * i / count) for i in range(count + 1)]


def normalised(points: np.ndarray) -> np.ndarray:
    """Points moved so their bounding box is centred on the origin, its larger side 1."""
    low, high = points.min(axis=0), points.max(axis=0)
    size = float(max(high - low)) or 1.0
    moved: np.ndarray = (points - (low + high) / 2) / size
    return moved


def distance_array(points: np.ndarray) -> np.ndarray:
    """For each cell centre of the normalised grid, the exact distance to the nearest point,
    truncated at TRUNCATE. Rows are y, columns x."""
    axis = np.arange(-EXTENT, EXTENT + GRID / 2, GRID)
    xs, ys = np.meshgrid(axis, axis)
    cells = np.stack([xs.ravel(), ys.ravel()], axis=1)
    best = np.full(len(cells), TRUNCATE)
    for start in range(0, len(points), 256):
        chunk = points[start : start + 256]
        d = np.sqrt(((cells[:, None, :] - chunk[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        best = np.minimum(best, d)
    return best.reshape(len(axis), len(axis))


def template(shapes: list[Shape], character: str) -> Template:
    found = np.array([p for shape in shapes for p in shape_points(shape)], dtype=float)
    points = normalised(found)
    return {"character": character, "points": points, "distances": distance_array(points)}


TEMPLATES: list[Template] = [template(s["shapes"], s["character"]) for s in LIBRARY]


# ---- ink ----------------------------------------------------------------------------------


def ink_points(region: np.ndarray) -> np.ndarray:
    """The (x, y) pixel centres of a boolean region's ink, y down."""
    rows, columns = np.nonzero(region)
    return np.stack([columns, rows], axis=1).astype(float)


# ---- matching -----------------------------------------------------------------------------


def looked_up(array: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Look up each point in each placement, using TRUNCATE outside the grid."""
    columns = np.rint((points[..., 0] + EXTENT) / GRID).astype(int)
    rows = np.rint((points[..., 1] + EXTENT) / GRID).astype(int)
    size = array.shape[0]
    on = (columns >= 0) & (columns < size) & (rows >= 0) & (rows < size)
    values = np.full(rows.shape, TRUNCATE)
    values[on] = array[rows[on], columns[on]]
    return values


def score(ink: np.ndarray, ink_distances: np.ndarray, candidate: Template) -> float:
    """The least symmetric chamfer score over the search's placements of the template."""
    best = math.inf
    for scale in SCALES:
        for aspect in ASPECTS:
            # The aspect shrinks one side only, so the larger side stays at `scale`: both shapes
            # are already normalised to a larger side of 1.
            stretch = scale * np.array([min(1.0, 1 / aspect), min(1.0, aspect)])
            placed = candidate["points"] * stretch + SHIFTS
            back = (ink - SHIFTS) / stretch
            # The last axis holds one placement's points in their original order.
            to_ink = looked_up(ink_distances, placed).mean(axis=-1)
            to_template = looked_up(candidate["distances"], back).mean(axis=-1)
            scores = (to_ink + to_template) / (2 * TRUNCATE)
            best = min(best, float(scores.min()))
    return best


def read(region: np.ndarray, templates: list[Template] | None = None) -> Reading:
    """The symbol a boolean ink region shows, from `templates` (the library's by default)."""
    points = ink_points(region)
    if len(points) > MAX_INK:
        raise ValueError(f"a symbol region holds {len(points)} ink pixels, over {MAX_INK}")
    if len(points) < 3:
        return {"character": None, "score": math.inf, "margin": 0.0, "ranked": []}
    ink = normalised(points)
    ink_distances = distance_array(ink)
    ranked = []
    for candidate in templates or TEMPLATES:
        ranked.append((candidate["character"], score(ink, ink_distances, candidate)))
    ranked.sort(key=lambda pair: pair[1])
    best, value = ranked[0]
    margin = ranked[1][1] - value if len(ranked) > 1 else math.inf
    taken = best if value <= MAX_SCORE and margin >= MARGIN else None
    return {"character": taken, "score": value, "margin": margin, "ranked": ranked}
