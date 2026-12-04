"""Drafting symbols drawn as lines on a page that stores its line work, read where a drafting rule
puts them by both symbol readers, and kept only when the two agree.

- `line_work`: every subpath of the page's undashed paths, stroked or filled, curves flattened,
  as the page is displayed. A filled subpath (text drawn as outlines, an arrowhead) stays marked
  filled.
- A region is a box in a frame's own pair of axes (`drawn.framed`'s basis); its line work is
  every subpath lying wholly inside it, moved into those axes, so a frame on a sheared
  isometric plane is read unsheared.
- `read`: the region read by the line-work reader (`symbol_shapes`) from its subpaths, and by
  the pixel reader (`symbols`) from the page's render sampled in the frame's axes at the
  render's resolution, over the subpaths' box widened by a pixel. Where the line work encloses
  a character (a circled modifier's letter), what lies inside its outline is cleared first:
  characters are the character reader's, never a symbol's. A character's own box cannot be
  cleared instead: on a sheared plane pdfium boxes a glyph upright, and that box covers its
  circle (NIST FTC 07). A symbol is kept only when both readers name it (the project's rule
  that two readings must agree); otherwise the region stays unread and both readings go to the
  person. The pixel reader votes its nearest template here, without the margin it needs when it
  reads alone: on rendered development sheets agreement kept no wrong symbol at any margin, and
  the nearest vote read 211 of 220 frames whole against 163 with the margin.
- `clusters`: a compartment's stroked subpaths, grouped where their boxes meet. Filled outlines
  there are characters drawn as strokes; a symbol in a frame's value or datum compartment is
  stroked line work on every development drawing (NIST's ⌀ and Ⓜ in frames are stroked).

The page's render is taken at the drawn-text reader's 200 dpi, the resolution scans are read at.
Regions per page and points per region are bounded (`limits`).
"""

import ctypes
import math
from typing import Any, TypedDict

import numpy as np
import pypdfium2.raw as pdfium_c

from drawing_reader import (
    boxes,
    drawn,
    limits,
    raster_cells,
    symbol_net,
    symbol_shapes,
    symbol_trace,
    symbols,
)
from drawing_reader.characters import Box, Point, TextObject
from drawing_reader.characters import Page as CharPage
from drawing_reader.symbol_shapes import Subpath

DPI = 200
INK = 192  # grey below which a pixel is ink: 0.25 ink, the scan model's mean threshold
CURVE_STEPS = 8  # line segments a cubic Bézier curve is flattened into
# Pixels: how far in from an enclosing outline a character's ink is cleared. Development lines
# are 0.3 to 0.5 pt wide (0.8 to 1.4 px); a circled letter lies 2 pt or more inside its circle.
GAP = 1.5
Basis = tuple[float, float]


class Reading(TypedDict):
    """A region's two readings and the symbol kept: None unless both name it, and for a circle
    round a modifier's letter in a frame, the circled letter (`sheet_graph`)."""

    page: int
    box: Box  # page space, as entries' boxes
    nearest: str | None  # the pixel reader's nearest template, with its score and its margin
    score: float
    margin: float
    pixels: str | None  # the pixel reader's vote: the nearest, when its score allows
    lines: str | None  # the line-work reader's; on a scan, from the ink traced into strokes
    net: str | None  # the trained classifier's, on a scan only (`symbol_net`)
    kept: str | None


# ---- line work ---------------------------------------------------------------------------


def line_work(pdf_page: Any, view: drawn.View) -> list[Subpath]:
    """The page's undashed paths' subpaths, stroked or filled, as the page is displayed."""
    found: list[Subpath] = []
    for obj in pdf_page.get_objects(max_depth=0):
        if obj.type != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        handle = obj.raw
        if pdfium_c.FPDFPageObj_GetDashCount(handle) > 0:
            continue
        fill = ctypes.c_int()
        stroke = ctypes.c_int()
        pdfium_c.FPDFPath_GetDrawMode(handle, ctypes.byref(fill), ctypes.byref(stroke))
        if not fill.value and not stroke.value:
            continue
        matrix = obj.get_matrix()
        for points in flattened(handle, matrix):
            shown = [drawn.turned_point(p, view) for p in points]
            found.append({"points": shown, "filled": bool(fill.value)})
    return found


def flattened(handle: Any, matrix: Any) -> list[list[Point]]:
    """A path's subpaths as point lists, each cubic curve cut into CURVE_STEPS lines and a closed
    subpath ending at its start."""
    subpaths: list[list[Point]] = []
    controls: list[Point] = []
    for index in range(pdfium_c.FPDFPath_CountSegments(handle)):
        segment = pdfium_c.FPDFPath_GetPathSegment(handle, index)
        x = ctypes.c_float()
        y = ctypes.c_float()
        pdfium_c.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y))
        point = matrix.on_point(x.value, y.value)
        kind = pdfium_c.FPDFPathSegment_GetType(segment)
        if kind == pdfium_c.FPDF_SEGMENT_MOVETO:
            subpaths.append([point])
            controls = []
        elif subpaths and kind == pdfium_c.FPDF_SEGMENT_LINETO:
            subpaths[-1].append(point)
        elif subpaths and kind == pdfium_c.FPDF_SEGMENT_BEZIERTO:
            controls.append(point)
            if len(controls) == 3:
                subpaths[-1].extend(curve(subpaths[-1][-1], *controls))
                controls = []
        if subpaths and pdfium_c.FPDFPathSegment_GetClose(segment):
            subpaths[-1].append(subpaths[-1][0])
    return [points for points in subpaths if len(points) >= 2]


def curve(start: Point, first: Point, second: Point, end: Point) -> list[Point]:
    """The points after `start` along a cubic Bézier curve, CURVE_STEPS of them."""
    points = []
    for step in range(1, CURVE_STEPS + 1):
        t = step / CURVE_STEPS
        a, b, c, d = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3
        x = a * start[0] + b * first[0] + c * second[0] + d * end[0]
        y = a * start[1] + b * first[1] + c * second[1] + d * end[1]
        points.append((x, y))
    return points


def in_basis(points: list[Point], basis: Basis) -> list[Point]:
    along, across = drawn.unit(basis[0]), drawn.unit(basis[1])
    return [drawn.in_basis(p, along, across) for p in points]


def inside(subpaths: list[Subpath], box: Box, basis: Basis, page: int) -> list[Subpath]:
    """The subpaths lying wholly inside the box (given in the basis's axes), moved into them; a
    region holding more stroked points than the limit is refused."""
    held = wholly_inside(subpaths, box, basis)
    # Only stroked points are bounded: the line-work reader compares every stroked line with every
    # other, and only walks a filled outline round once (a glyph's flattened outline holds 150 to
    # 350 points on NIST FTC 07, whose text is also drawn as outlines).
    stroked = sum(len(s["points"]) for s in held if not s["filled"])
    limits.check_region_points(stroked, page)
    return held


def wholly_inside(subpaths: list[Subpath], box: Box, basis: Basis) -> list[Subpath]:
    """The subpaths lying wholly inside the box (given in the basis's axes), moved into them."""
    held: list[Subpath] = []
    reach = page_extent(box, basis)
    for subpath in subpaths:
        xs = [x for x, _ in subpath["points"]]
        ys = [y for _, y in subpath["points"]]
        if min(xs) < reach[0] or max(xs) > reach[2] or min(ys) < reach[1] or max(ys) > reach[3]:
            continue
        moved = in_basis(subpath["points"], basis)
        if all(box[0] < u < box[2] and box[1] < v < box[3] for u, v in moved):
            held.append({"points": moved, "filled": subpath["filled"]})
    return held


def page_extent(box: Box, basis: Basis) -> Box:
    """The displayed page's box holding a box given in the basis's axes."""
    along, across = drawn.unit(basis[0]), drawn.unit(basis[1])
    corners = []
    for u in (box[0], box[2]):
        for v in (box[1], box[3]):
            corners.append((u * along[0] + v * across[0], u * along[1] + v * across[1]))
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def extent(subpaths: list[Subpath]) -> Box:
    xs = [x for s in subpaths for x, _ in s["points"]]
    ys = [y for s in subpaths for _, y in s["points"]]
    return (min(xs), min(ys), max(xs), max(ys))


def clusters(subpaths: list[Subpath]) -> list[list[Subpath]]:
    """The stroked subpaths grouped where their boxes meet, directly or through others, left to
    right. Each pair is compared once (the region's stroked points are bounded)."""
    stroked = [s for s in subpaths if not s["filled"]]
    boxes = [extent([s]) for s in stroked]
    group_of = list(range(len(stroked)))

    def root(index: int) -> int:
        while group_of[index] != index:
            index = group_of[index]
        return index

    for i in range(len(stroked)):
        for j in range(i + 1, len(stroked)):
            if meets(boxes[i], boxes[j]):
                group_of[root(j)] = root(i)
    groups: dict[int, list[Subpath]] = {}
    for index, subpath in enumerate(stroked):
        groups.setdefault(root(index), []).append(subpath)
    return sorted(groups.values(), key=lambda group: extent(group)[0])


def meets(first: Box, second: Box) -> bool:
    apart_x = first[2] < second[0] or second[2] < first[0]
    apart_y = first[3] < second[1] or second[3] < first[1]
    return not (apart_x or apart_y)


# ---- pixels ------------------------------------------------------------------------------


class Render(TypedDict):
    grey: np.ndarray  # the displayed page, top row first
    left: float  # the displayed page's left and top, in points
    top: float


def render(pdf_page: Any, view: drawn.View) -> Render:
    """The page as displayed, grey at DPI, refused first if the render breaks the pixel limit."""
    width, height = pdf_page.get_size()
    limits.check_render(width, height, DPI)
    pixels = pdf_page.render(scale=DPI / 72, grayscale=True).to_numpy()
    grey = pixels[:, :, 0] if pixels.ndim == 3 else pixels
    shown = drawn.turned(pdf_page.get_cropbox(), view)
    return {"grey": grey, "left": shown[0], "top": shown[3]}


def ink(found: Render, box: Box, basis: Basis, cleared: list[list[Point]]) -> np.ndarray:
    """The render sampled over a box given in the basis's axes, one sample per pixel step, top
    row first: True where it is ink, except inside a `cleared` outline (given in the same axes)
    more than GAP pixels in from it."""
    step = 72 / DPI
    columns = max(1, math.ceil((box[2] - box[0]) / step))
    rows = max(1, math.ceil((box[3] - box[1]) / step))
    along, across = drawn.unit(basis[0]), drawn.unit(basis[1])
    u = box[0] + (np.arange(columns) + 0.5) * step
    v = box[3] - (np.arange(rows) + 0.5) * step
    us, vs = np.meshgrid(u, v)
    keep = np.ones(us.shape, dtype=bool)
    for outline in cleared:
        keep &= ~well_inside(us, vs, outline, GAP * step)
    xs = us * along[0] + vs * across[0]
    ys = us * along[1] + vs * across[1]
    grey = found["grey"]
    pixel_columns = np.clip(((xs - found["left"]) * DPI / 72).astype(int), 0, grey.shape[1] - 1)
    pixel_rows = np.clip(((found["top"] - ys) * DPI / 72).astype(int), 0, grey.shape[0] - 1)
    dark: np.ndarray = (grey[pixel_rows, pixel_columns] < INK) & keep
    return dark


def well_inside(us: np.ndarray, vs: np.ndarray, outline: list[Point], gap: float) -> np.ndarray:
    """Which sample points lie inside the closed outline (crossings of a ray to the right) and
    more than `gap` from every one of its sides."""
    inside = np.zeros(us.shape, dtype=bool)
    near = np.zeros(us.shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1], strict=True):
        if y1 != y0:
            crosses = ((y0 > vs) != (y1 > vs)) & (us < (x1 - x0) * (vs - y0) / (y1 - y0) + x0)
            inside ^= crosses
        length_squared = (x1 - x0) ** 2 + (y1 - y0) ** 2
        if length_squared == 0:
            t = np.zeros(us.shape)
        else:
            t = np.clip(((us - x0) * (x1 - x0) + (vs - y0) * (y1 - y0)) / length_squared, 0, 1)
        near |= np.hypot(us - (x0 + t * (x1 - x0)), vs - (y0 + t * (y1 - y0))) <= gap
    held: np.ndarray = inside & ~near
    return held


def closed_outlines(subpaths: list[Subpath]) -> list[list[Point]]:
    """The stroked subpaths that end where they start."""
    found = []
    for subpath in subpaths:
        points = subpath["points"]
        if not subpath["filled"] and len(points) > 3 and math.dist(points[0], points[-1]) <= 0.5:
            found.append(points)
    return found


# ---- reading -----------------------------------------------------------------------------


def read(
    subpaths: list[Subpath],
    found: Render,
    basis: Basis,
    enclosing: bool,
    page: int,
    view: drawn.View,
) -> Reading:
    """The two readings of a region's line work (in the basis's axes), the symbol kept only when
    they agree. When the line work encloses a character (a circle round a modifier's letter),
    the pixel reader sees its outline's ink only: what lies inside the outline is the character
    reader's."""
    lines = line_reading(subpaths)
    left, bottom, right, top = extent(subpaths)
    pad = 72 / DPI
    box = (left - pad, bottom - pad, right + pad, top + pad)
    region = ink(found, box, basis, closed_outlines(subpaths) if enclosing else [])
    # More ink than any symbol holds: no pixel reading, so nothing is kept.
    pixel: symbols.Reading = {"character": None, "score": math.inf, "margin": 0.0, "ranked": []}
    if int(region.sum()) <= symbols.MAX_INK:
        pixel = symbols.read(region)
    nearest = pixel["ranked"][0][0] if pixel["ranked"] else None
    # The pixel reader votes its nearest template, within its score bound: a second reader must
    # agree, so its margin, which kept it from guessing when it read alone, is not asked.
    pixels = nearest if pixel["score"] <= symbols.MAX_SCORE else None
    kept = pixels if pixels is not None and pixels == lines else None
    shown = page_extent(box, basis)
    return {
        "page": page,
        "box": drawn.unturned(shown, view),
        "nearest": nearest,
        "score": pixel["score"],
        "margin": pixel["margin"],
        "pixels": pixels,
        "lines": lines,
        "net": None,
        "kept": kept,
    }


def line_reading(subpaths: list[Subpath]) -> str | None:
    """The line-work reader's reading: from the strokes, or, where every subpath is filled, as a
    symbol set as a glyph."""
    lines = symbol_shapes.read(subpaths)
    if lines is None and all(s["filled"] for s in subpaths):
        lines = symbol_shapes.read_glyph(subpaths)
    return lines


# ---- symbols leading a text --------------------------------------------------------------

# Dimension symbols (ASME Y14.5's, drawn as the library has them): each leads the value it
# qualifies on its line ("⌴⌀11", "↧6.4"), so a symbol drawn as lines just before a text is read
# as part of that text.
DIMENSION = ("⌀", "⌴", "⌵", "↧", "□", "⌲", "⌳")
LEAD = 1.4  # ems: the farthest left of its text a symbol may start (a symbol is about an em)
TOUCH = 0.5  # ems: the widest gap between a symbol and the text it leads (`elements.GAP`)
BELOW, ABOVE = 0.35, 1.05  # ems from the text's baseline: where a leading symbol may lie
LEADING_SYMBOLS = 3  # the most symbols one text is read to lead with


class Plane(TypedDict):
    """A text object as displayed: its axes (degrees), where it starts along its baseline, its
    baseline across, and its size."""

    basis: Basis
    start: float
    baseline: float
    size: float


def leading_symbols(
    page: CharPage, pdf_page: Any, view: drawn.View
) -> tuple[CharPage, list[Reading]]:
    """The page (`characters.Page`) with each dimension symbol drawn as lines just before one of
    its texts added as a text object and a character, and every region read. A region is the
    stroked line work wholly inside the space before a text on its baseline, ending within TOUCH
    of it and holding no character; it is read by both readers, and kept only as a dimension
    symbol they agree on. A symbol added is itself a text, so the space before it is read too."""
    objects = list(page["objects"])
    chars = list(page["chars"])
    centres = [drawn.turned_point(centre_of(c["box"]), view) for c in chars if c["visible"]]
    readings: list[Reading] = []
    work: list[Subpath] | None = None
    rendered: Render | None = None
    for index in range(len(objects)):
        obj = objects[index]
        if not obj["visible"] or obj["symbol"] or not obj["text"].strip():
            continue
        plane = plane_of(obj, view)
        for _ in range(LEADING_SYMBOLS):
            if work is None:
                work = line_work(pdf_page, view)
            group = leading_group(plane, work, centres, page["number"])
            if group is None:
                break
            if rendered is None:
                rendered = render(pdf_page, view)
            limits.check_symbol_regions(len(readings) + 1, page["number"])
            reading = read(group, rendered, plane["basis"], False, page["number"], view)
            readings.append(reading)
            kept = reading["kept"]
            if kept is None or kept not in DIMENSION:
                # Only a dimension symbol leads a value: anything else both readers name here (a
                # dimension line's stroke reads as straightness) is no symbol.
                reading["kept"] = None
                break
            symbol = symbol_object(obj, kept, group, plane, view)
            chars.append(
                {"text": symbol["text"], "box": symbol["box"], "visible": True, "obj": len(objects)}
            )
            objects.append(symbol)
            left = extent(group)[0]
            plane = {**plane, "start": left}
    return {**page, "objects": objects, "chars": chars}, readings


def along_symbols(
    page: CharPage, pdf_page: Any, view: drawn.View, drawn_boxes: list[Box], before: list[Reading]
) -> list[Reading]:
    """Dimension symbols drawn as lines along a drawn text, from its start to its end, kept by
    both readers. On a drawn page the text readers can read a line across a symbol drawn in it
    ("11 ↧6.4" read again as "11,6.4" once its line work is set aside; "⌵⌀16" as "∨ ∅ 16"),
    and a drawn line's extent comes from its ink, so a symbol at its start lies inside it:
    `leading_symbols`, which reads the space before a text, never sees these. A cluster of
    stroked line work at most LEAD ems along, wholly on the text's band, not read before
    (`before`), is read by both readers; a dimension symbol they agree on is kept, for the
    person beside the text. It is never joined to the text, so no digit moves; any other
    cluster is left to the frame reader and the person. `drawn_boxes` are the drawn texts'
    boxes: a character text's symbols are where its characters put them."""
    found: list[Reading] = []
    work: list[Subpath] | None = None
    rendered: Render | None = None
    taken = [r["box"] for r in before]
    for obj in page["objects"]:
        if obj["symbol"] or obj["box"] not in drawn_boxes or not obj["text"].strip():
            continue
        plane = plane_of(obj, view)
        size = plane["size"]
        corners = in_basis([drawn.turned_point(p, view) for p in obj["corners"]], plane["basis"])
        end = max(u for u, _ in corners)
        region = (
            plane["start"] - TOUCH * size,
            plane["baseline"] - BELOW * size,
            end + TOUCH * size,
            plane["baseline"] + ABOVE * size,
        )
        if work is None:
            work = line_work(pdf_page, view)
        held = wholly_inside(work, region, plane["basis"])
        for group in clusters(held):
            left, bottom, right, top = extent(group)
            shown = drawn.unturned(page_extent((left, bottom, right, top), plane["basis"]), view)
            if right - left > LEAD * size or any(holds_centre(t, shown) for t in taken):
                continue
            stroked = sum(len(s["points"]) for s in group)
            limits.check_region_points(stroked, page["number"])
            limits.check_symbol_regions(len(before) + len(found) + 1, page["number"])
            if rendered is None:
                rendered = render(pdf_page, view)
            # A filled outline meeting the strokes is the symbol's own arrowhead (a depth symbol's).
            heads = [
                s for s in held if s["filled"] and meets(extent([s]), (left, bottom, right, top))
            ]
            reading = read(group + heads, rendered, plane["basis"], False, page["number"], view)
            taken.append(reading["box"])
            if reading["kept"] in DIMENSION:
                found.append(reading)
    return found


def holds_centre(outer: Box, box: Box) -> bool:
    x, y = centre_of(box)
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def centre_of(box: Box) -> Point:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def shown_vector(vector: Point, view: drawn.View) -> Point:
    origin = drawn.turned_point((0.0, 0.0), view)
    end = drawn.turned_point(vector, view)
    return (end[0] - origin[0], end[1] - origin[1])


def plane_of(obj: TextObject, view: drawn.View) -> Plane:
    along = shown_vector(obj["direction"], view)
    up = shown_vector(obj["up"], view)
    basis = (math.degrees(math.atan2(along[1], along[0])), math.degrees(math.atan2(up[1], up[0])))
    corners = in_basis([drawn.turned_point(p, view) for p in obj["corners"]], basis)
    origin = in_basis([drawn.turned_point(obj["origin"], view)], basis)[0]
    start = min(u for u, _ in corners)
    return {"basis": basis, "start": start, "baseline": origin[1], "size": obj["size"]}


def leading_group(
    plane: Plane, work: list[Subpath], centres: list[Point], page: int
) -> list[Subpath] | None:
    """The cluster of stroked line work nearest before the text, ending within TOUCH of it and
    holding no character's centre, with the filled outlines that meet it; None when there is
    none."""
    size = plane["size"]
    region = (
        plane["start"] - LEAD * size,
        plane["baseline"] - BELOW * size,
        plane["start"],
        plane["baseline"] + ABOVE * size,
    )
    held = inside(work, region, plane["basis"], page)
    groups = clusters(held)
    if not groups:
        return None
    group = groups[-1]
    left, bottom, right, top = extent(group)
    if right < plane["start"] - TOUCH * size:
        return None
    for centre in in_basis(centres, plane["basis"]):
        if left <= centre[0] <= right and bottom <= centre[1] <= top:
            return None
    # A filled outline meeting the strokes is the symbol's own arrowhead (a depth symbol's).
    heads = [s for s in held if s["filled"] and meets(extent([s]), (left, bottom, right, top))]
    return group + heads


def symbol_object(
    obj: TextObject, text: str, group: list[Subpath], plane: Plane, view: drawn.View
) -> TextObject:
    """A read symbol as a text object (`characters.TextObject`) of the text's size, plane and
    baseline, spanning its line work along the line."""
    left, _, right, _ = extent(group)
    return symbol_at(obj, text, left, right, plane, view)


# ---- symbols leading a text on a scan ------------------------------------------------------

# Ems: the widest space between two pieces of one symbol's ink on a scan (a depth symbol's head
# and stem, a broken stroke), below the space between a symbol and its text (`TOUCH`).
PIECES = 0.2
PAD = 3  # samples of margin round a scan symbol's ink


def scan_leading_symbols(
    page: CharPage, pdf_page: Any, view: drawn.View
) -> tuple[CharPage, list[Reading]]:
    """`leading_symbols` on a page with no line work (a scan): the ink nearest before each text,
    in the same region and ending within TOUCH of it, is read by both readers from the scan's
    pixels and a symbol kept as `scan_read` keeps it. Ink inside another text's box is that
    text's."""
    objects = list(page["objects"])
    chars = list(page["chars"])
    centres = [drawn.turned_point(centre_of(c["box"]), view) for c in chars if c["visible"]]
    readings: list[Reading] = []
    rendered: Render | None = None
    for index in range(len(objects)):
        obj = objects[index]
        if not obj["visible"] or obj["symbol"] or not obj["text"].strip():
            continue
        plane = plane_of(obj, view)
        for _ in range(LEADING_SYMBOLS):
            if rendered is None:
                rendered = render(pdf_page, view)
            box = scan_group(rendered, plane, objects, centres, view)
            if box is None:
                break
            limits.check_symbol_regions(len(readings) + 1, page["number"])
            reading = scan_read(rendered, box, plane["basis"], page["number"], view)
            readings.append(reading)
            kept = reading["kept"]
            if kept is None or kept not in DIMENSION:
                reading["kept"] = None
                break
            symbol = symbol_at(obj, kept, box[0], box[2], plane, view)
            chars.append(
                {"text": symbol["text"], "box": symbol["box"], "visible": True, "obj": len(objects)}
            )
            objects.append(symbol)
            # Advance `start` to the symbol's own left ink edge (undoing PAD), not PAD samples
            # further left, so a preceding symbol (such as ⌴ right before ⌀) keeps its right margin.
            plane = {**plane, "start": min(plane["start"], box[0] + PAD * (72 / DPI))}
    return {**page, "objects": objects, "chars": chars}, readings


def scan_group(
    rendered: Render,
    plane: Plane,
    objects: list[TextObject],
    centres: list[Point],
    view: drawn.View,
) -> Box | None:
    """The box (in the plane's axes) of the ink nearest before the text: its pieces within
    PIECES ems of one another, the nearest ending within TOUCH of the text; None when there is
    none, or when it holds a character's centre."""
    size = plane["size"]
    region = (
        plane["start"] - LEAD * size,
        plane["baseline"] - BELOW * size,
        plane["start"],
        plane["baseline"] + ABOVE * size,
    )
    dark = ink(rendered, region, plane["basis"], [])
    step = 72 / DPI
    us = region[0] + (np.arange(dark.shape[1]) + 0.5) * step
    vs = region[3] - (np.arange(dark.shape[0]) + 0.5) * step
    for other in objects:
        corners = in_basis([drawn.turned_point(p, view) for p in other["corners"]], plane["basis"])
        left, right = min(u for u, _ in corners), max(u for u, _ in corners)
        bottom, top = min(v for _, v in corners), max(v for _, v in corners)
        dark[np.ix_((vs >= bottom) & (vs <= top), (us >= left) & (us <= right))] = False
    pieces = []
    for component in boxes.components(dark):
        if sum(end - start for _, start, end in component) < raster_cells.SPECK:
            continue
        rows = [row for row, _, _ in component]
        pieces.append(
            (
                region[0] + min(start for _, start, _ in component) * step,
                region[3] - (max(rows) + 1) * step,
                region[0] + max(end for _, _, end in component) * step,
                region[3] - min(rows) * step,
            )
        )
    # Ink across the whole band is a ruled line (a cell's side): what lies beyond it is another
    # cell's, as a frame's first compartment is, so only ink between it and the text counts.
    rules = [p for p in pieces if p[1] <= region[1] + step and p[3] >= region[3] - step]
    if rules:
        wall = max(rule[2] for rule in rules)
        pieces = [p for p in pieces if p not in rules and p[0] >= wall]
    # Ink cut by the far left edge continues beyond the window; on the near right edge, drop
    # only thin slivers (< 0.25 em wide) clipped off the following text's thickened left edge,
    # keeping wide symbols (such as ⌲ or ⌳) whose tip comes close to the text.
    pieces = [
        p
        for p in pieces
        if p[0] > region[0] + step
        and not (p[2] >= plane["start"] - step and p[2] - p[0] < 0.25 * size)
    ]
    if not pieces:
        return None
    nearest = max(pieces, key=lambda piece: piece[2])
    if nearest[2] < plane["start"] - TOUCH * size:
        return None
    group = [nearest]
    for piece in sorted(pieces, key=lambda p: -p[2]):
        if piece is not nearest and piece[2] >= min(p[0] for p in group) - PIECES * size:
            group.append(piece)
    # A margin of PAD samples round the ink, so that resampling it (`scan_read`) leaves none of
    # it on the crop's edge, where the cleaning takes it for a cell's side; never into the text.
    box = (
        min(p[0] for p in group) - PAD * step,
        min(p[1] for p in group) - PAD * step,
        min(max(p[2] for p in group) + PAD * step, plane["start"] - step),
        max(p[3] for p in group) + PAD * step,
    )
    if box[2] <= box[0]:
        return None
    for centre in in_basis(centres, plane["basis"]):
        if box[0] <= centre[0] <= box[2] and box[1] <= centre[1] <= box[3]:
            return None
    return box


def scan_read(rendered: Render, box: Box, basis: Basis, page: int, view: drawn.View) -> Reading:
    """The readings of a scan's ink in the box (in the basis's axes): the pixel reader's, the
    trained classifier's (`symbol_net`) and, recorded for review, the line-work reader's from the
    ink traced into strokes (`symbol_trace`). A symbol is kept only when the pixel reader, voting
    its nearest template within its score bound, and the classifier name it. The pixel reader
    alone keeps nothing: on 439 keyed development crops it kept 2 wrong symbols (○ and ⟂ read as
    □) where agreement kept none. The classifier replaced the traced strokes as its partner: on 48
    fresh scans with symbols on 16 planes it kept 118 right and none wrong,
    where the traced strokes kept 45 right and 3 wrong."""
    region = raster_cells.cleared(ink(rendered, box, basis, []))
    # If the symbol's right margin was clamped against the following character, allow one-pixel
    # right padding so cleared() does not erase the symbol itself as a cell border.
    if int(region.sum()) == 0:
        raw = ink(rendered, box, basis, [])
        if int(raw.sum()) > 0:
            padded = np.pad(raw, ((0, 0), (0, 2)), constant_values=False)
            region = raster_cells.cleared(padded)[:, :-2]
    pixel: symbols.Reading = {"character": None, "score": math.inf, "margin": 0.0, "ranked": []}
    lines = None
    net = None
    if 0 < int(region.sum()) <= symbols.MAX_INK:
        pixel = symbols.read(region)
        lines = symbol_shapes.read(symbol_trace.subpaths(region, box, 72 / DPI))
        net = symbol_net.read(region)
    nearest = pixel["ranked"][0][0] if pixel["ranked"] else None
    pixels = nearest if pixel["score"] <= symbols.MAX_SCORE else None
    return {
        "page": page,
        "box": drawn.unturned(page_extent(box, basis), view),
        "nearest": nearest,
        "score": pixel["score"],
        "margin": pixel["margin"],
        "pixels": pixels,
        "lines": lines,
        "net": net,
        "kept": kept_on_scan(pixels, net),
    }


def kept_on_scan(pixels: str | None, net: str | None) -> str | None:
    """The symbol kept on a scan: the one the pixel reader and the classifier both name, never
    one reader's alone."""
    return pixels if pixels is not None and pixels == net else None


def symbol_at(
    obj: TextObject, text: str, left: float, right: float, plane: Plane, view: drawn.View
) -> TextObject:
    """A read symbol as a text object of the text's size, plane and baseline, from `left` to
    `right` along the line (in the plane's axes)."""
    along, across = drawn.unit(plane["basis"][0]), drawn.unit(plane["basis"][1])
    corners = []
    for u, v in (
        (left, plane["baseline"]),
        (right, plane["baseline"]),
        (right, plane["baseline"] + plane["size"]),
        (left, plane["baseline"] + plane["size"]),
    ):
        shown = (u * along[0] + v * across[0], u * along[1] + v * across[1])
        point = drawn.unturned((shown[0], shown[1], shown[0], shown[1]), view)
        corners.append((point[0], point[1]))
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    return {
        "text": text,
        "symbol": False,
        "size": obj["size"],
        "direction": obj["direction"],
        "up": obj["up"],
        "origin": corners[0],
        "corners": corners,
        "box": (min(xs), min(ys), max(xs), max(ys)),
        "visible": True,
    }


def glyphs(subpaths: list[Subpath]) -> list[list[Subpath]]:
    """The filled outlines grouped into glyphs: each outline with the outlines whose boxes lie
    inside its box (its holes)."""
    filled = [s for s in subpaths if s["filled"]]
    filled.sort(key=lambda s: -area_of(extent([s])))
    found: list[tuple[Box, list[Subpath]]] = []
    for subpath in filled:
        box = extent([subpath])
        for outer, group in found:
            if (
                outer[0] <= box[0]
                and outer[1] <= box[1]
                and box[2] <= outer[2]
                and box[3] <= outer[3]
            ):
                group.append(subpath)
                break
        else:
            found.append((box, [subpath]))
    return [group for _, group in found]


def area_of(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])
