"""Cells on a scanned page, from its pixels: a scan stores no line work, so a frame's or a table's
cells are found from long runs of ink, then by the same cell method as line work (`drawn.cells`).

- A horizontal line is a run of ink at least RUN text heights long along a band of BAND pixel
  rows (any of them inked), so a scan turned by up to two degrees keeps its lines whole over a
  cell's side; vertical lines likewise. OpenCV's morphological line extraction (an opening by a
  long thin element) finds the same runs; its element's length is set here from the text size,
  not the page: a page-relative length erases a frame's cells.
- RUN is 1.8 text heights: a frame's cells are at least two text heights on a side (ISO 7083:
  H = 2h) and the symbols drawn in them at most about 1.6 (0.8 of the cell on development
  sheets), so a symbol's own strokes are not taken as cell sides.
- Lines become edges in points (y up, the page's own axes), and `drawn.cells` finds the cells.

A whole scanned page's line work (`scan_lines`), for the same cell, field and frame rules as a
page that stores its line work (`page_cells`, `page_frames`):
- The scanner turns the page. Its skew is the angle at which the ink's rows, sheared by it, are
  most uneven (the projection-profile method, from general knowledge: no source was read), sought
  within SKEW degrees either way by tenths, then hundredths. The ink is turned back by it.
- A scan's speckle breaks a ruled line into long pieces one or two pixels apart (measured on
  development scans: pieces of 13 to 130 pixels, gaps of 1 to 3), while a letter's strokes are
  short pieces and a box's side crosses a row as one to three pixels. So pieces at least PIECE
  text heights long are joined across gaps of at most GAP pixels, and so is any piece beside a
  run already long enough to be a line; joining any short pieces split basic-dimension boxes
  through their digits.
- The text height is 2.5 mm, a nominal lettering height of ISO 3098-0 (the series is public; the
  standard itself was not read): a frame drawn for smaller lettering is not found.
- Cells and segments found on the levelled ink are turned back onto the page; a cell's box on the
  page holds its four turned corners.
"""

import math
from collections.abc import Callable
from typing import Any, TypedDict

import numpy as np

from drawing_reader import boxes, drawn, limits
from drawing_reader.characters import Box, Point
from drawing_reader.elements import Element

RUN = 1.8  # text heights: the least length of a cell side's run of ink
BAND = 3  # pixel rows (or columns) a run may wander across: two degrees over 85 pixels


def runs(ink: np.ndarray, least: int) -> list[tuple[int, int, int]]:
    """The runs of True along each row at least `least` long: (row, first, after the last)."""
    found = []
    for row in range(ink.shape[0]):
        line = ink[row]
        padded = np.concatenate(([False], line, [False]))
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        for start, end in zip(changes[::2], changes[1::2], strict=True):
            if end - start >= least:
                found.append((row, int(start), int(end)))
    return found


def banded(ink: np.ndarray) -> np.ndarray:
    """Each row inked where any of the BAND rows centred on it is."""
    out = ink.copy()
    half = BAND // 2
    for shift in range(1, half + 1):
        out[shift:] |= ink[:-shift]
        out[:-shift] |= ink[shift:]
    return out


def edges(ink: np.ndarray, size_px: float, dpi: float) -> list[drawn.Edge]:
    """The page's horizontal and vertical lines as edges in points (y up). `ink` is True where
    the scan is black, top row first; `size_px` the text height in pixels."""
    least = max(2, round(RUN * size_px))
    scale = 72 / dpi
    height = ink.shape[0]
    found: list[drawn.Edge] = []
    for row, start, end in merged_runs(runs(banded(ink), least)):
        found.append(drawn.edge(False, (height - row) * scale, start * scale, end * scale))
    for column, start, end in merged_runs(runs(banded(ink.T), least)):
        found.append(
            drawn.edge(True, column * scale, (height - end) * scale, (height - start) * scale)
        )
    return found


def merged_runs(found: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Runs on neighbouring rows that overlap, as one run on their middle row: a line two or
    three pixels thick (and banded) is one line."""
    out: list[list[int]] = []
    for row, start, end in sorted(found):
        for group in out:
            if row - group[3] <= 1 and start < group[2] and end > group[1]:
                group[1], group[2], group[3] = min(group[1], start), max(group[2], end), row
                break
        else:
            out.append([row, start, end, row])
    return [((g[0] + g[3]) // 2, g[1], g[2]) for g in out]


def cells(ink: np.ndarray, size_px: float, dpi: float, page: int) -> list[Box]:
    """The page's cells in points (y up), refused first if its lines exceed the edge limit."""
    found = edges(ink, size_px, dpi)
    limits.check_edges(len(found), page)
    return drawn.cells(found)


SPECK = 4  # pixels: a component smaller than this is the scan's noise, not a stroke


def cleared(region: np.ndarray) -> np.ndarray:
    """A compartment's ink without its components that touch the region's edge (the cell's own
    sides, which a turned scan brings inside a compartment found square to the page) and those
    under SPECK pixels. A symbol drawn in a compartment touches none of its sides."""
    out = np.zeros_like(region)
    rows, columns = region.shape
    for component in boxes.components(region):
        size = sum(end - start for _, start, end in component)
        touches = False
        for row, start, end in component:
            if row in (0, rows - 1) or start == 0 or end == columns:
                touches = True
        if size >= SPECK and not touches:
            for row, start, end in component:
                out[row, start:end] = True
    return out


# ---- a scanned page's line work -------------------------------------------------------------

LETTERING = 2.5 * 72 / 25.4  # points: the text height a scan's lines are measured against
SKEW = 2.5  # degrees either way a scan's skew is sought within
GAP = 2  # pixels: the widest gap joined between two pieces of one ruled line
PIECE = 0.5  # text heights: the least length of a piece joined across a gap
INK = 192  # grey below which a scan's pixel is ink (`drawn_symbols.INK`)


class ScanLines(TypedDict):
    """A scanned page's cells, line segments and closed symbol outlines, in page space (points,
    y up), together with the cells in the levelled frame, the skew angle in degrees and the
    centre of rotation."""

    cells: list[Box]
    segments: list[drawn.Segment]
    outlines: list[list[Point]]
    level_cells: list[Box]
    degrees: float
    centre: Point


class CellFrame(TypedDict):
    """Cells on an upright displayed page, with the skew turn that levels page-space elements
    into the same frame (`degrees == 0.0` for pages that store vector line work)."""

    cells: list[Box]
    degrees: float
    centre: Point


def skew(ink: np.ndarray) -> float:
    """The angle in degrees (anticlockwise) the ink's lines are turned by: the one at which its
    rows, sheared by it, hold their ink most unevenly."""
    rows, columns = np.nonzero(ink)
    if len(rows) == 0:
        return 0.0

    def unevenness(degrees: float) -> float:
        sheared = np.round(rows + columns * math.tan(math.radians(degrees))).astype(np.int64)
        counts = np.bincount(sheared - sheared.min()).astype(np.float64)
        return float(np.sum(counts * counts))

    best = max(np.arange(-SKEW, SKEW + 0.001, 0.1), key=unevenness)
    return float(max(np.arange(best - 0.1, best + 0.101, 0.01), key=unevenness))


def turned(ink: np.ndarray, degrees: float) -> np.ndarray:
    """The image turned anticlockwise by `degrees` about its centre: each pixel takes the nearest
    source pixel; outside the image is blank. The scan generator turns its pages the same way
    (`sheet_pdf.skewed`); the reader does not import the generator."""
    rows, columns = ink.shape
    a = math.radians(degrees)
    ys, xs = np.mgrid[0:rows, 0:columns]
    dx = xs + 0.5 - columns / 2
    dy = rows / 2 - (ys + 0.5)
    sx = dx * math.cos(a) + dy * math.sin(a)
    sy = -dx * math.sin(a) + dy * math.cos(a)
    column = np.floor(sx + columns / 2).astype(int)
    row = np.floor(rows / 2 - sy).astype(int)
    inside = (column >= 0) & (column < columns) & (row >= 0) & (row < rows)
    out = np.zeros_like(ink)
    out[inside] = ink[row[inside], column[inside]]
    return out


def joined_runs(ink: np.ndarray, least: int, piece: float) -> list[tuple[int, int, int]]:
    """The runs along each row at least `least` long: (row, first, after the last). A run's
    pieces are joined across gaps of at most GAP where both pieces are at least `piece` long;
    then runs are joined across such gaps where either is already `least` long (a dropout can cut
    a short end off a ruled line)."""
    found = []
    for row in range(ink.shape[0]):
        padded = np.concatenate(([False], ink[row], [False]))
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        pieces = [(int(s), int(e)) for s, e in zip(changes[::2], changes[1::2], strict=True)]
        runs = joined(pieces, lambda a, b: min(a[1] - a[0], b[1] - b[0]) >= piece)
        lines = joined(runs, lambda a, b: max(a[1] - a[0], b[1] - b[0]) >= least)
        found += [(row, first, last) for first, last in lines if last - first >= least]
    return found


def joined(
    spans: list[tuple[int, int]], allowed: Callable[[tuple[int, int], tuple[int, int]], bool]
) -> list[tuple[int, int]]:
    """Neighbouring spans along a row joined across gaps of at most GAP where `allowed` holds for
    the two (the one before as joined so far)."""
    out: list[tuple[int, int]] = []
    for span in spans:
        if out and span[0] - out[-1][1] <= GAP and allowed(out[-1], span):
            out[-1] = (out[-1][0], span[1])
        else:
            out.append(span)
    return out


def scan_lines(page: Any, number: int) -> ScanLines:
    """A scanned page's cells and segments in page space, from its pixels rendered as stored
    (its rotation set to 0 only while rendering)."""
    rotation = page.get_rotation()
    grey = boxes.render(page)
    page.set_rotation(rotation)
    return lines_of(grey < INK, number)


def lines_of(ink: np.ndarray, number: int) -> ScanLines:
    """The cells and segments of page `number`'s ink (True where black, top row first, at
    `boxes.DPI`), in points (y up), its skew taken out and put back."""
    degrees = skew(ink)
    level = turned(ink, -degrees)
    size_px = LETTERING * boxes.DPI / 72
    least = max(2, round(RUN * size_px))
    piece = PIECE * size_px
    scale = 72 / boxes.DPI
    height = level.shape[0]
    found: list[drawn.Edge] = []
    for row, start, end in merged_runs(joined_runs(banded(level), least, piece)):
        found.append(drawn.edge(False, (height - row) * scale, start * scale, end * scale))
    for column, start, end in merged_runs(joined_runs(banded(level.T), least, piece)):
        found.append(
            drawn.edge(True, column * scale, (height - end) * scale, (height - start) * scale)
        )
    limits.check_edges(len(found), number)
    centre = (level.shape[1] * scale / 2, height * scale / 2)

    def onto_page(point: Point) -> Point:
        a = math.radians(degrees)
        dx, dy = point[0] - centre[0], point[1] - centre[1]
        return (
            centre[0] + dx * math.cos(a) - dy * math.sin(a),
            centre[1] + dx * math.sin(a) + dy * math.cos(a),
        )

    level_cells = drawn.cells(found)
    cells = []
    for left, bottom, right, top in level_cells:
        corners = [onto_page((x, y)) for x in (left, right) for y in (bottom, top)]
        xs = [x for x, _ in corners]
        ys = [y for _, y in corners]
        cells.append((min(xs), min(ys), max(xs), max(ys)))
    segments: list[drawn.Segment] = []
    for edge in found:
        if edge["vertical"]:
            ends = ((edge["at"], edge["start"]), (edge["at"], edge["end"]))
        else:
            ends = ((edge["start"], edge["at"]), (edge["end"], edge["at"]))
        segments.append((onto_page(ends[0]), onto_page(ends[1])))
    level_outlines = outlines_of(level, level_cells, number)
    outlines = [[onto_page(point) for point in outline] for outline in level_outlines]
    return {
        "cells": cells,
        "segments": segments,
        "outlines": outlines,
        "level_cells": level_cells,
        "degrees": degrees,
        "centre": centre,
    }


def rotate_point(point: Point, centre: Point, degrees: float) -> Point:
    """Rotate `point` anticlockwise by `degrees` about `centre`."""
    if degrees == 0.0:
        return point
    angle = math.radians(degrees)
    dx, dy = point[0] - centre[0], point[1] - centre[1]
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return (centre[0] + dx * cos_a - dy * sin_a, centre[1] + dx * sin_a + dy * cos_a)


def level_box(box: Box, frame: CellFrame) -> Box:
    """Shift `box` so its centre lies in `frame`'s levelled coordinates and undo vertical
    bounding-box inflation caused by page skew (`width * |sin(degrees)|`)."""
    if frame["degrees"] == 0.0:
        return box
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    lx, ly = rotate_point((cx, cy), frame["centre"], -frame["degrees"])
    dx, dy = lx - cx, ly - cy
    w = box[2] - box[0]
    h = box[3] - box[1]
    inflate = w * abs(math.sin(math.radians(frame["degrees"])))
    shrink = min(inflate / 2, max(0.0, h - 4.0) / 2)
    return (box[0] + dx, box[1] + dy + shrink, box[2] + dx, box[3] + dy - shrink)


def level_element(element: Element, frame: CellFrame) -> Element:
    """An element shifted into `frame`'s levelled coordinates, keeping its other fields."""
    return {
        "page": element["page"],
        "text": element["text"],
        "box": level_box(element["box"], frame),
        "size": element["size"],
        "callout": element["callout"],
    }


def unlevel_box(box: Box, frame: CellFrame) -> Box:
    """The bounding box in upright page space of a levelled box turned back by `frame`'s skew."""
    if frame["degrees"] == 0.0:
        return box
    left, bottom, right, top = box
    corners = [
        rotate_point((x, y), frame["centre"], frame["degrees"])
        for x in (left, right)
        for y in (bottom, top)
    ]
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def page_cell_frame(page: Any, number: int, view: drawn.View) -> CellFrame:
    """The page's upright cells in their own levelled frame, with the skew parameters needed to
    compare upright elements against them."""
    if drawn.has_line_work(page):
        cells = [drawn.turned(c, view) for c in drawn.cells(drawn.page_edges(page, number))]
        return {"cells": cells, "degrees": 0.0, "centre": (0.0, 0.0)}
    scan = scan_lines(page, number)
    return {
        "cells": [drawn.turned(c, view) for c in scan["level_cells"]],
        "degrees": scan["degrees"],
        "centre": drawn.turned_point(scan["centre"], view),
    }


def page_cells(page: Any, number: int) -> list[Box]:
    """The page's cells in page space: from its line work, or on a scan from its pixels."""
    if drawn.has_line_work(page):
        return drawn.cells(drawn.page_edges(page, number))
    return scan_lines(page, number)["cells"]


def page_frames(page: Any, number: int, view: drawn.View) -> drawn.Frames:
    """The page's segments and outlines for framing (`drawn.page_frames`); a scan's segments
    and closed symbol outlines come from its pixels (`scan_lines`)."""
    if drawn.has_line_work(page):
        return drawn.page_frames(page, number, view)
    scan = scan_lines(page, number)
    segments = [
        (drawn.turned_point(a, view), drawn.turned_point(b, view)) for a, b in scan["segments"]
    ]
    outlines = [[drawn.turned_point(p, view) for p in outline] for outline in scan["outlines"]]
    return {"page": number, "segments": segments, "outlines": outlines, "cells": {}, "work": 0}


# ---- a scanned page's closed symbol outlines ------------------------------------------------

OUTLINE_MIN = 1.3  # lettering heights: excludes letter counters and taper/slope symbols (⌲, ⌳)
OUTLINE_MAX = 6.0  # lettering heights: larger regions are drawing views or borders, not symbols
OUTLINE_CONVEXITY = 0.50  # minimum paper-to-hull ratio (excludes L-shaped borders and merged cells)
OUTLINE_SHRINK = 0.60  # inward hull scale used to test for interior digit/letter ink
OUTLINE_MIN_INK = 15  # minimum interior ink pixels (distinguishes held text from empty counters)
SIMPLIFY_WIDTH = 0.14  # fraction of least width (< 0.1464 circle octagon sagitta)
LEAST_STRAY = 1.5  # pixels: minimum chord distance to retain a hull vertex
BLUNT_CORNER = 0.30  # fraction of least width below which a 4-/5-sided blunt scan tip collapses


def outlines_of(level: np.ndarray, level_cells: list[Box], number: int) -> list[list[Point]]:
    """Closed symbol outlines (flags, pennants, balloons) on a levelled scanned page, in points
    (y up). Size-bounded, convex 4-connected paper regions not already enclosed by a rectangular
    cell and holding interior ink (even if thickened ink touches the border) are simplified by
    width-relative Douglas-Peucker."""
    rows, columns = level.shape
    enclosed = []
    for region in boxes.components(~level, diagonal=False):
        first, last = region[0][0], region[-1][0]
        left = min(start for _, start, _ in region)
        right = max(end for _, _, end in region)
        if first > 0 and last < rows - 1 and left > 0 and right < columns:
            enclosed.append((region, first, last, left, right))
    limits.check_enclosed_regions(len(enclosed), number)
    scale = 72 / boxes.DPI
    size_px = LETTERING * boxes.DPI / 72
    min_dim = OUTLINE_MIN * size_px
    max_dim = OUTLINE_MAX * size_px
    small_cells = [
        cell
        for cell in level_cells
        if min(cell[2] - cell[0], cell[3] - cell[1]) <= OUTLINE_MAX * LETTERING
    ]
    found: list[list[Point]] = []
    for region, r0, r1, c0, c1 in enclosed:
        h, w = r1 - r0 + 1, c1 - c0 + 1
        if min(h, w) < min_dim or max(h, w) > max_dim:
            continue
        cx_pt = (c0 + c1) / 2 * scale
        cy_pt = (rows - (r0 + r1 + 1) / 2) * scale
        if any(cell[0] <= cx_pt <= cell[2] and cell[1] <= cy_pt <= cell[3] for cell in small_cells):
            continue
        pix_area = sum(end - start for _, start, end in region)
        corners: list[Point] = []
        for row, start, end in region:
            corners += [(start, row), (end, row), (start, row + 1), (end, row + 1)]
        hull = boxes.hull(corners)
        hull_area = drawn.polygon_area(hull)
        if hull_area <= 0 or pix_area / hull_area < OUTLINE_CONVEXITY:
            continue
        if not has_interior_ink(level, hull, r0, r1, c0, c1):
            continue
        outline = simplified(hull)
        found.append([(x * scale, (rows - y) * scale) for x, y in outline])
    return found


def has_interior_ink(
    level: np.ndarray, hull: list[Point], r0: int, r1: int, c0: int, c1: int
) -> bool:
    """Whether the hull shrunk towards its centroid holds at least OUTLINE_MIN_INK ink pixels."""
    cx = sum(p[0] for p in hull) / len(hull)
    cy = sum(p[1] for p in hull) / len(hull)
    shrunk = [(cx + OUTLINE_SHRINK * (p[0] - cx), cy + OUTLINE_SHRINK * (p[1] - cy)) for p in hull]
    xs = [int(p[0]) for p in shrunk]
    ys = [int(p[1]) for p in shrunk]
    sr0, sr1 = max(r0, min(ys)), min(r1, max(ys))
    sc0, sc1 = max(c0, min(xs)), min(c1 - 1, max(xs))
    count = 0
    for row in range(sr0, sr1 + 1):
        for col in range(sc0, sc1 + 1):
            if level[row, col] and drawn.inside((col + 0.5, row + 0.5), shrunk):
                count += 1
                if count >= OUTLINE_MIN_INK:
                    return True
    return False


def simplified(outline: list[Point]) -> list[Point]:
    """Simplify a closed convex hull using width-relative Douglas-Peucker and collapse blunt
    scanned tips on 4-/5-sided hulls so triangles keep 3 sides, pennants 5 and circles > 5."""
    if len(outline) < 4:
        return outline
    best = (0.0, 0, 0)
    for i, a in enumerate(outline):
        for j in range(i + 1, len(outline)):
            dist = math.dist(a, outline[j])
            if dist > best[0]:
                best = (dist, i, j)
    least_w = drawn.least_width(outline)
    tolerance = max(LEAST_STRAY, SIMPLIFY_WIDTH * least_w)
    _, i, j = best
    one = douglas_peucker(outline[i : j + 1], tolerance)
    other = douglas_peucker(outline[j:] + outline[: i + 1], tolerance)
    result = one[:-1] + other[:-1]
    changed = True
    while changed and len(result) > 3:
        changed = False
        for k in range(len(result)):
            prev_p, curr_p, next_p = result[k - 1], result[k], result[(k + 1) % len(result)]
            length = math.dist(prev_p, next_p) or 1.0
            off = (
                abs(
                    (next_p[0] - prev_p[0]) * (curr_p[1] - prev_p[1])
                    - (next_p[1] - prev_p[1]) * (curr_p[0] - prev_p[0])
                )
                / length
            )
            if off <= tolerance:
                result.pop(k)
                changed = True
                break
    while len(result) in (4, 5):
        lengths = [math.dist(result[k], result[(k + 1) % len(result)]) for k in range(len(result))]
        k = min(range(len(lengths)), key=lambda idx: lengths[idx])
        if lengths[k] >= BLUNT_CORNER * least_w:
            break
        nxt = (k + 1) % len(result)
        mid = ((result[k][0] + result[nxt][0]) / 2, (result[k][1] + result[nxt][1]) / 2)
        result[k] = mid
        result.pop(nxt)
    return result


def douglas_peucker(points: list[Point], tolerance: float) -> list[Point]:
    """The open line's points that stray more than `tolerance` from the chord, kept recursively."""
    a, b = points[0], points[-1]
    farthest, at = 0.0, 0
    length = math.dist(a, b) or 1.0
    for k in range(1, len(points) - 1):
        p = points[k]
        off = abs((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / length
        if off > farthest:
            farthest, at = off, k
    if farthest <= tolerance:
        return [a, b]
    return douglas_peucker(points[: at + 1], tolerance)[:-1] + douglas_peucker(
        points[at:], tolerance
    )
