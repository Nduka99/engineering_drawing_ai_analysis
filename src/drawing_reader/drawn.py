"""Title-block fields from drawn cells: a cell that holds a label in smaller type above or left
of a value gives that value under that label.

- `page_edges`: the straight, axis-aligned segments of a page's stroked, undashed paths, at least
  3 pt long, in page space. Filled-only paths are left out: text drawn as outlines is filled,
  never stroked. Dashed paths are hidden or centre lines, never cell borders. Paths inside form
  objects are not read (none occur on the development drawings).
- `cells`: the smallest closed rectangles the edges make. The method is pdfplumber's table finder
  (`pdfplumber/table.py`, version 0.11.10, MIT), reimplemented here: snap edges within 3 pt of one
  another to their mean, join collinear edges whose ends lie within 3 pt, find where edges meet
  within 3 pt, and take each corner's smallest rectangle whose four sides lie on edges. It finds
  the same cells whether a block is drawn as rectangles or as separate ruled lines.
- `fields`: in each cell, the elements whose centres lie inside it. When one is in smaller type
  than another (below the character path's size ratio) and above it or to its left, the
  smallest is the cell's label and every other element is a value under it. A cell with one
  element, or with elements of one size, is not a field cell.
- `page_frames` and `framing`: what frames a piece of text. Frames drawn on isometric planes
  are parallelograms, sometimes a degree off the lines of their own view, so cells are found
  from the line work around each text. The directions of the segments within 5 ems of it are
  found as the cell method would take them: two segments share a direction only when one leans
  at most 0.5 pt along the other's. At most six directions are kept; they are taken in pairs at
  least 10 degrees apart, and in each pair's axes the same cell method runs unchanged (an affine
  map keeps straight lines, where they meet and which are parallel). A symbol's closed outline
  that is no cell (a flag's triangle, a balloon's circle) frames text too. Only a cell or
  outline at most 5 ems across the text frames it. Cells and outlines holding text on the
  development sheets measure 1.1 to 3.1 ems; the views and borders around other text, 40 to 80.
"""

import ctypes
import math
import re
from bisect import bisect_left, bisect_right
from typing import Any, TypedDict

import pypdfium2.raw as pdfium_c

from drawing_reader import limits
from drawing_reader.characters import Box, Point
from drawing_reader.elements import SIZE_RATIO, Element

STRAIGHT = 0.5  # pt: how far a segment may lean and still be horizontal or vertical
MIN_EDGE = 3.0  # pt
SNAP = 3.0  # pt
JOIN = 3.0  # pt
MEET = 3.0  # pt
TOUCH = 1.0  # pt: how close two cells' sides must be to share one
MIN_NEIGHBOUR = 0.6  # ems: a sliver thinner than this is a crossing line, not a sibling cell
FLAG_SIDES = (3, 5)  # a flag's outline: a triangle or a pennant (KSC-GP-435 2.6 k)
FRAME_ACROSS = 5.0  # ems: the most a framing cell or outline may measure across its text
DIRECTIONS = 6  # the most line directions taken around a text, so at most 15 pairs
APART = 10.0  # degrees: the least angle between a pair's two directions

Segment = tuple[Point, Point]


class Edge(TypedDict):
    """A horizontal or vertical line: its position across, and its extent along."""

    vertical: bool
    at: float
    start: float
    end: float


class Field(TypedDict):
    page: int
    label: Element
    value: Element
    cell: Box


class Frames(TypedDict):
    """A page's straight segments and closed outlines (points in order), in the same space as
    the elements they are compared with; its number, for refusals; the cells found so far, by
    pair of directions; and the framing work done on it so far, for the page's budget."""

    page: int
    segments: list[Segment]
    outlines: list[list[Point]]
    cells: dict[tuple[float, float], list[Box]]
    work: int


def read(data: bytes, elements: list[Element]) -> list[Field]:
    """Every field on the file's pages, from its line work and the character path's elements,
    judged as each page is displayed. The file is opened only within the reader's limits."""
    document = limits.open_pdf(data)
    found: list[Field] = []
    for number, page in enumerate(document, start=1):
        view = page_view(page)
        shown = [upright(e, view) for e in elements if e["page"] == number]
        boxes = [turned(c, view) for c in cells(page_edges(page, number))]
        for field in fields(number, boxes, shown):
            label = original(field["label"], shown, elements, number)
            value = original(field["value"], shown, elements, number)
            found.append({"page": number, "label": label, "value": value, "cell": field["cell"]})
    return found


# ---- reading frame -----------------------------------------------------------------------

# A page's rotation (0, 90, 180 or 270 degrees clockwise, as displayed) and its media box.
View = tuple[int, Box]


def page_view(page: Any) -> View:
    left, bottom, right, top = page.get_mediabox()
    return (page.get_rotation() % 360, (left, bottom, right, top))


def turned(box: Box, view: View) -> Box:
    """A page-space box as it lies on the page displayed upright (y still up). Rules that read
    "above", "left of" or "aligned" are judged here: NIST's sheets are stored turned 270
    degrees, so on the stored page their text runs up the sheet."""
    left, bottom, right, top = box
    if view[0] not in (90, 180, 270):
        return box
    moved = [turned_point((x, y), view) for x in (left, right) for y in (bottom, top)]
    xs = [p[0] for p in moved]
    ys = [p[1] for p in moved]
    return (min(xs), min(ys), max(xs), max(ys))


def turned_point(point: Point, view: View) -> Point:
    """A page-space point as it lies on the page displayed upright."""
    rotation, (x0, y0, x1, y1) = view
    x, y = point
    if rotation == 90:
        return (y - y0, x1 - x)
    if rotation == 180:
        return (x1 - x, y1 - y)
    if rotation == 270:
        return (y1 - y, x - x0)
    return point


def unturned(box: Box, view: View) -> Box:
    """The page-space box of a box on the upright page: `turned` undone."""
    left, bottom, right, top = box
    if view[0] not in (90, 180, 270):
        return box
    moved = [unturned_point((u, v), view) for u in (left, right) for v in (bottom, top)]
    xs = [p[0] for p in moved]
    ys = [p[1] for p in moved]
    return (min(xs), min(ys), max(xs), max(ys))


def unturned_point(point: Point, view: View) -> Point:
    """The page-space point of a point on the upright page: `turned_point` undone."""
    rotation, (x0, y0, x1, y1) = view
    u, v = point
    if rotation == 90:
        return (x1 - v, u + y0)
    if rotation == 180:
        return (x1 - u, y1 - v)
    if rotation == 270:
        return (v + x0, y1 - u)
    return point


def upright(element: Element, view: View) -> Element:
    return {
        "page": element["page"],
        "text": element["text"],
        "box": turned(element["box"], view),
        "size": element["size"],
        "callout": element["callout"],
    }


def original(
    shown: Element, uprights: list[Element], elements: list[Element], page: int
) -> Element:
    """The page-space element whose upright copy is `shown`."""
    on_page = [e for e in elements if e["page"] == page]
    index = next(i for i, u in enumerate(uprights) if u is shown)
    return on_page[index]


# ---- edges -------------------------------------------------------------------------------


def page_edges(page: Any, number: int) -> list[Edge]:
    """The page's straight edges, from every top-level stroked, undashed path."""
    edges = []
    for obj in page.get_objects(max_depth=0):
        if obj.type == pdfium_c.FPDF_PAGEOBJ_PATH and is_line_work(obj.raw):
            edges.extend(path_edges(obj.raw, obj.get_matrix()))
    limits.check_edges(len(edges), number)
    return edges


def has_line_work(page: Any) -> bool:
    """Whether the page draws any top-level stroked, undashed path: the line work every cell,
    field and frame is found from. A scanned sheet has none."""
    for obj in page.get_objects(max_depth=0):
        if obj.type == pdfium_c.FPDF_PAGEOBJ_PATH and is_line_work(obj.raw):
            return True
    return False


def is_line_work(handle: Any) -> bool:
    fill = ctypes.c_int()
    stroke = ctypes.c_int()
    pdfium_c.FPDFPath_GetDrawMode(handle, ctypes.byref(fill), ctypes.byref(stroke))
    return bool(stroke.value) and pdfium_c.FPDFPageObj_GetDashCount(handle) <= 0


def path_edges(handle: Any, matrix: Any) -> list[Edge]:
    """The straight edges among a path's line segments, a closed subpath's closing one included."""
    edges = []
    for a, b in path_pieces(handle, matrix)[0]:
        edges.extend(straight(a, b))
    return edges


def path_pieces(handle: Any, matrix: Any) -> tuple[list[Segment], list[list[Point]]]:
    """A path's line segments, each closed subpath's closing one included, and its closed
    subpaths' points in order (a curve's control points among them), in page space. A subpath is
    closed when it says so or ends where it starts."""
    segments: list[Segment] = []
    subpaths: list[tuple[list[Point], bool]] = []
    previous = None
    for index in range(pdfium_c.FPDFPath_CountSegments(handle)):
        segment = pdfium_c.FPDFPath_GetPathSegment(handle, index)
        x = ctypes.c_float()
        y = ctypes.c_float()
        pdfium_c.FPDFPathSegment_GetPoint(segment, ctypes.byref(x), ctypes.byref(y))
        point = matrix.on_point(x.value, y.value)
        kind = pdfium_c.FPDFPathSegment_GetType(segment)
        if kind == pdfium_c.FPDF_SEGMENT_MOVETO:
            subpaths.append(([point], False))
        elif subpaths:
            if kind == pdfium_c.FPDF_SEGMENT_LINETO and previous is not None:
                segments.append((previous, point))
            subpaths[-1][0].append(point)
        if pdfium_c.FPDFPathSegment_GetClose(segment) and subpaths:
            segments.append((point, subpaths[-1][0][0]))
            subpaths[-1] = (subpaths[-1][0], True)
        previous = point
    outlines = []
    for points, closed in subpaths:
        if closed or (len(points) > 3 and math.dist(points[0], points[-1]) <= STRAIGHT):
            outlines.append(points)
    return segments, outlines


def edge(vertical: bool, at: float, start: float, end: float) -> Edge:
    return {"vertical": vertical, "at": at, "start": start, "end": end}


def straight(a: tuple[float, float], b: tuple[float, float], scale: float = 1.0) -> list[Edge]:
    """The segment from a to b as an edge, if it is horizontal or vertical and long enough.
    `scale` is the sine of the angle between oblique basis axes, so STRAIGHT always measures
    perpendicular stray in page points."""
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    if dx * scale <= STRAIGHT and dy >= MIN_EDGE:
        return [edge(True, (a[0] + b[0]) / 2, min(a[1], b[1]), max(a[1], b[1]))]
    if dy * scale <= STRAIGHT and dx >= MIN_EDGE:
        return [edge(False, (a[1] + b[1]) / 2, min(a[0], b[0]), max(a[0], b[0]))]
    return []


# ---- cells -------------------------------------------------------------------------------

# A meeting point (x, y) -> the indexes of the vertical and horizontal edges through it.
Points = dict[tuple[float, float], tuple[set[int], set[int]]]


def merged(edges: list[Edge]) -> list[Edge]:
    """Edges snapped to shared lines and joined where they meet or nearly meet."""
    found = []
    for vertical in (True, False):
        group = sorted((e for e in edges if e["vertical"] == vertical), key=lambda e: e["at"])
        for line in snapped(group):
            found.extend(joined(line))
    return found


def snapped(edges: list[Edge]) -> list[list[Edge]]:
    """Pieces of one line: edges (sorted by position) within SNAP of a piece's first edge across,
    and overlapping it or within JOIN of it along, each piece moved to its mean position.
    pdfplumber snaps every edge within the tolerance across the whole page; on a drawing that
    pulls a cell's side towards an unrelated line elsewhere (a dimension line 2 pt higher at the
    other side of the sheet), so here only edges that could be one line are snapped together."""
    pieces: list[list[Edge]] = []
    for item in edges:
        home = None
        # Pieces start in position order, so only the latest ones can lie within SNAP.
        for piece in reversed(pieces):
            if item["at"] - piece[0]["at"] > SNAP:
                break
            if any(touches(item, other) for other in piece):
                home = piece
                break
        if home is None:
            pieces.append([item])
        else:
            home.append(item)
    lines = []
    for piece in pieces:
        mean = sum(item["at"] for item in piece) / len(piece)
        lines.append([edge(item["vertical"], mean, item["start"], item["end"]) for item in piece])
    return lines


def touches(first: Edge, second: Edge) -> bool:
    """Whether two edges overlap along their line or come within JOIN of each other."""
    return first["start"] <= second["end"] + JOIN and second["start"] <= first["end"] + JOIN


def joined(line: list[Edge]) -> list[Edge]:
    """The edges on one line, joined where one starts within JOIN of where the last ends."""
    found: list[Edge] = []
    for item in sorted(line, key=lambda e: e["start"]):
        if found and item["start"] <= found[-1]["end"] + JOIN:
            last = found[-1]
            found[-1] = edge(
                last["vertical"], last["at"], last["start"], max(last["end"], item["end"])
            )
        else:
            found.append(edge(item["vertical"], item["at"], item["start"], item["end"]))
    return found


def meets(vertical: Edge, horizontal: Edge) -> bool:
    return (
        vertical["start"] - MEET <= horizontal["at"] <= vertical["end"] + MEET
        and horizontal["start"] - MEET <= vertical["at"] <= horizontal["end"] + MEET
    )


def meeting_points(verticals: list[Edge], horizontals: list[Edge]) -> Points:
    """Find crossings within the same tolerance used to check the rest of a cell."""
    by_height = sorted(enumerate(horizontals), key=lambda item: item[1]["at"])
    heights = [h["at"] for _, h in by_height]
    points: Points = {}
    for i, v in enumerate(verticals):
        # The height bounds rule out rows that the vertical cannot reach.
        first = bisect_left(heights, v["start"] - MEET)
        last = bisect_right(heights, v["end"] + MEET)
        for j, h in by_height[first:last]:
            if meets(v, h):
                through = points.setdefault((v["at"], h["at"]), (set(), set()))
                through[0].add(i)
                through[1].add(j)
                limits.check_meetings(len(points))  # as they grow, so memory stays bounded
    return points


def cells(edges: list[Edge]) -> list[Box]:
    """Each meeting point's smallest rectangle, with the point at its bottom left, whose four
    sides lie on edges; as (left, bottom, right, top)."""
    lines = merged(edges)
    verticals = [e for e in lines if e["vertical"]]
    horizontals = [e for e in lines if not e["vertical"]]
    points = meeting_points(verticals, horizontals)
    columns: dict[float, list[float]] = {}
    rows: dict[float, list[float]] = {}
    for x, y in sorted(points):  # so every column and row lists its points in order
        columns.setdefault(x, []).append(y)
        rows.setdefault(y, []).append(x)
    xs = sorted(columns)
    found = []
    for corner in sorted(points):
        cell = smallest_cell(corner, points, columns[corner[0]], rows[corner[1]])
        if cell is not None and not met_inside(cell, xs, columns):
            found.append(cell)
    return found


def met_inside(cell: Box, xs: list[float], columns: dict[float, list[float]]) -> bool:
    """Whether lines meet strictly inside the cell (beyond MEET of its sides): then it is a
    frame or a grid round other cells, such as the sheet's border, not one cell. `xs` are the
    columns' positions, sorted; each column lists its points' y, sorted."""
    left, bottom, right, top = cell
    for x in xs[bisect_right(xs, left + MEET) : bisect_left(xs, right - MEET)]:
        ys = columns[x]
        if bisect_right(ys, bottom + MEET) < bisect_left(ys, top - MEET):
            return True
    return False


def smallest_cell(
    corner: tuple[float, float], points: Points, column: list[float], row: list[float]
) -> Box | None:
    """The smallest rectangle with `corner` at its bottom left whose sides lie on edges.
    `column` and `row` are the meeting points' y and x on the corner's column and row, sorted."""
    x, y = corner
    up, across = points[corner]
    for top in (t for t in column if t > y):
        top_left = points[(x, top)]
        if not top_left[0] & up:
            continue
        for right in (r for r in row if r > x):
            bottom_right = points[(right, y)]
            top_right = points.get((right, top))
            if not bottom_right[1] & across or top_right is None:
                continue
            if top_right[1] & top_left[1] and top_right[0] & bottom_right[0]:
                return (x, y, right, top)
    return None


# ---- frames ------------------------------------------------------------------------------


def page_frames(page: Any, number: int, view: View) -> Frames:
    """The page's straight segments and closed outlines as the page is displayed (its rotation
    applied), for `framing`."""
    segments: list[Segment] = []
    outlines: list[list[Point]] = []
    for obj in page.get_objects(max_depth=0):
        if obj.type != pdfium_c.FPDF_PAGEOBJ_PATH or not is_line_work(obj.raw):
            continue
        found, closed = path_pieces(obj.raw, obj.get_matrix())
        for a, b in found:
            if math.dist(a, b) >= MIN_EDGE:
                segments.append((turned_point(a, view), turned_point(b, view)))
        for points in closed:
            outlines.append([turned_point(p, view) for p in points])
    return {"page": number, "segments": segments, "outlines": outlines, "cells": {}, "work": 0}


def angle_of(segment: Segment) -> float:
    """The segment's direction in degrees, from 0 up to 180."""
    (x0, y0), (x1, y1) = segment
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0


def turn_between(first: float, second: float) -> float:
    """The angle between two directions given in degrees, from 0 to 90."""
    apart = abs(first - second) % 180.0
    return min(apart, 180.0 - apart)


def lean(segment: Segment, degrees: float) -> float:
    """How far the segment strays, end to end, across a line in the given direction."""
    (x0, y0), (x1, y1) = segment
    dx, dy = unit(degrees)
    return abs((x1 - x0) * dy - (y1 - y0) * dx)


def nearby(box: Box, reach: float, segments: list[Segment]) -> list[Segment]:
    """The segments whose extents come within `reach` of the box."""
    left, bottom, right, top = box[0] - reach, box[1] - reach, box[2] + reach, box[3] + reach
    found = []
    for segment in segments:
        (x0, y0), (x1, y1) = segment
        if min(x0, x1) <= right and max(x0, x1) >= left:
            if min(y0, y1) <= top and max(y0, y1) >= bottom:
                found.append(segment)
    return found


def local_directions(segments: list[Segment]) -> list[float]:
    """The directions, in degrees, of the segments around a text. Longest first, each segment
    joins the first direction along which it leans at most STRAIGHT, as the cell method would
    take it, or starts a direction of its own at its exact angle. A direction needs two
    segments (a cell's two sides); at most DIRECTIONS are kept, those with most segments first."""
    angles: list[float] = []
    counts: list[int] = []
    for segment in sorted(segments, key=lambda s: -math.dist(*s)):
        for index, angle in enumerate(angles):
            if lean(segment, angle) <= STRAIGHT:
                counts[index] += 1
                break
        else:
            angles.append(angle_of(segment))
            counts.append(1)
    kept = [index for index in range(len(angles)) if counts[index] >= 2]
    kept.sort(key=lambda index: -counts[index])
    return [angles[index] for index in kept[:DIRECTIONS]]


def pairs(directions: list[float]) -> list[tuple[float, float]]:
    """Each pair of directions at least APART degrees apart, the smaller angle first, so one
    pair is always written one way."""
    found = []
    for index, first in enumerate(directions):
        for second in directions[index + 1 :]:
            if turn_between(first, second) >= APART:
                found.append((min(first, second), max(first, second)))
    return found


def basis_cells(frames: Frames, first: float, second: float) -> list[Box]:
    """The page's cells in the axes of two directions (in degrees), each as (start, start, end,
    end) along them. Found once per pair, to a hundredth of a degree, and kept on `frames`."""
    key = (round(first, 2), round(second, 2))
    if key not in frames["cells"]:
        along, across = unit(first), unit(second)
        sine = abs(along[0] * across[1] - along[1] * across[0])
        edges = []
        for a, b in frames["segments"]:
            edges.extend(straight(in_basis(a, along, across), in_basis(b, along, across), sine))
        limits.check_edges(len(edges), frames["page"])
        frames["work"] += len(edges) * len(edges)
        limits.check_framing(frames["work"], frames["page"])
        frames["cells"][key] = cells(edges)
    return frames["cells"][key]


def unit(degrees: float) -> Point:
    return (math.cos(math.radians(degrees)), math.sin(math.radians(degrees)))


def in_basis(point: Point, along: Point, across: Point) -> Point:
    """The point's coordinates in the basis: how far along `along` and along `across`."""
    det = along[0] * across[1] - along[1] * across[0]
    x, y = point
    return ((x * across[1] - y * across[0]) / det, (along[0] * y - along[1] * x) / det)


def lone(cell: Box, cells: list[Box], min_side: float = 0.0, sine: float = 1.0) -> bool:
    """Whether no sibling cell shares a side with this one. A sliver thinner than `min_side`
    cannot hold text or a symbol (a crossing extension line), and a single strictly larger cell
    extending past the shared side beyond SNAP is an adjacent cavity (e.g. between dimension
    lines), not a sibling compartment of a tolerance frame or table."""
    siblings = []
    for other in cells:
        if other == cell or not share_side(cell, other):
            continue
        width = (other[2] - other[0]) * sine
        height = (other[3] - other[1]) * sine
        if min(width, height) < min_side:
            continue
        siblings.append(other)
    if not siblings:
        return True
    if len(siblings) >= 2:
        return False
    other = siblings[0]
    side_x = abs(cell[2] - other[0]) <= TOUCH or abs(other[2] - cell[0]) <= TOUCH
    side_y = abs(cell[3] - other[1]) <= TOUCH or abs(other[3] - cell[1]) <= TOUCH
    fits_y = other[1] >= cell[1] - SNAP and other[3] <= cell[3] + SNAP
    fits_x = other[0] >= cell[0] - SNAP and other[2] <= cell[2] + SNAP
    return not ((side_x and fits_y) or (side_y and fits_x))


def share_side(cell: Box, other: Box) -> bool:
    """Whether two cells share part of a side."""
    overlap_x = min(cell[2], other[2]) - max(cell[0], other[0]) > TOUCH
    overlap_y = min(cell[3], other[3]) - max(cell[1], other[1]) > TOUCH
    side_x = abs(cell[2] - other[0]) <= TOUCH or abs(other[2] - cell[0]) <= TOUCH
    side_y = abs(cell[3] - other[1]) <= TOUCH or abs(other[3] - cell[1]) <= TOUCH
    return (side_x and overlap_y) or (side_y and overlap_x)


class Framed(TypedDict):
    """What frames a text: its kind, and for a cell the pair of directions whose axes it was
    found in (`basis_cells`' key) and the cell in those axes; for an outline, its points."""

    kind: str  # "box", "group" or "symbol"
    basis: tuple[float, float] | None
    cell: Box | None
    outline: list[Point] | None


def framing(box: Box, size: float, frames: Frames) -> str | None:
    """What frames the text in `box`, set `size` points high (`framed`): "box", "group",
    "symbol", or None when nothing frames it."""
    found = framed(box, size, frames)
    return found["kind"] if found is not None else None


def framed(box: Box, size: float, frames: Frames) -> Framed | None:
    """The smallest cell or outline that holds the box's centre and measures at most
    FRAME_ACROSS ems across. The directions are those of the segments within that reach; the
    cells are the page's, in the axes of each pair of them. Kind "box" for a cell sharing no
    side with another (a basic dimension's box), "group" for a cell of a group (a frame, a title
    block, a table), "symbol" for an outline that is no cell (a flag's triangle, a balloon's
    circle). The work is counted on `frames`, so a page that would take too long is refused."""
    centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    reach = FRAME_ACROSS * size
    around = nearby(box, reach, frames["segments"])
    frames["work"] += len(around) * len(around)
    limits.check_framing(frames["work"], frames["page"])
    best: tuple[float, Framed] | None = None
    for first, second in pairs(local_directions(around)):
        found = basis_cells(frames, first, second)
        frames["work"] += len(found)
        limits.check_framing(frames["work"], frames["page"])
        along, across = unit(first), unit(second)
        sine = abs(along[0] * across[1] - along[1] * across[0])
        x, y = in_basis(centre, along, across)
        for cell in found:
            if not (cell[0] < x < cell[2] and cell[1] < y < cell[3]):
                continue
            wide = (cell[2] - cell[0]) * sine
            high = (cell[3] - cell[1]) * sine
            if min(wide, high) > reach:
                continue
            area = (cell[2] - cell[0]) * high
            if best is None or area < best[0]:
                kind = "box" if lone(cell, found, MIN_NEIGHBOUR * size, sine) else "group"
                basis = (round(first, 2), round(second, 2))
                best = (area, {"kind": kind, "basis": basis, "cell": cell, "outline": None})
    for outline in frames["outlines"]:
        if sides(outline) == 4 or not inside(centre, outline) or least_width(outline) > reach:
            continue
        area = polygon_area(outline)
        if best is None or area < best[0]:
            best = (area, {"kind": "symbol", "basis": None, "cell": None, "outline": outline})
    return best[1] if best is not None else None


def sides(outline: list[Point]) -> int:
    """How many points an outline turns at, its closing point not counted twice."""
    if len(outline) > 1 and math.dist(outline[0], outline[-1]) <= STRAIGHT:
        return len(outline) - 1
    return len(outline)


def inside(point: Point, outline: list[Point]) -> bool:
    """Whether the point lies inside the closed outline (crossings of a ray to its right)."""
    x, y = point
    hit = False
    for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1], strict=True):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            hit = not hit
    return hit


def polygon_area(outline: list[Point]) -> float:
    total = 0.0
    for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1], strict=True):
        total += x0 * y1 - x1 * y0
    return abs(total) / 2


def least_width(outline: list[Point]) -> float:
    """The outline's least width: for each side, how far its farthest point lies from that
    side's line; the smallest of these."""
    least = math.inf
    for a, b in zip(outline, outline[1:] + outline[:1], strict=True):
        length = math.dist(a, b)
        if length <= STRAIGHT:
            continue
        far = 0.0
        for p in outline:
            far = max(far, abs((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])))
        least = min(least, far / length)
    return least


# ---- fields ------------------------------------------------------------------------------


def centre_inside(box: Box, cell: Box) -> bool:
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return cell[0] < x < cell[2] and cell[1] < y < cell[3]


def labels(first: Element, second: Element) -> bool:
    """Whether `first` reads as `second`'s label: in smaller type, above it or to its left."""
    if first["size"] >= SIZE_RATIO * second["size"]:
        return False
    above = first["box"][1] >= (second["box"][1] + second["box"][3]) / 2
    left = first["box"][2] <= second["box"][0]
    return above or left


# A title block's field names are words (ISO 7200's, as its preview lists them; DWG NO., REV):
# a label holds a run of at least two letters. A value, a symbol or a lone modifier or datum
# letter is never one, as in a tolerance frame's value compartment.
NAME = re.compile(r"[A-Za-z]{2}")


def fields(page: int, cell_boxes: list[Box], elements: list[Element]) -> list[Field]:
    """The fields of the page's cells: each value with its cell's label, a name."""
    found: list[Field] = []
    for cell in cell_boxes:
        held = [e for e in elements if e["page"] == page and centre_inside(e["box"], cell)]
        candidates = []
        for a in held:
            if NAME.search(a["text"]) and any(labels(a, b) for b in held if b is not a):
                candidates.append(a)
        if not candidates:
            continue
        label = min(candidates, key=lambda e: (e["size"], -e["box"][3], e["box"][0]))
        for value in held:
            if value is not label:
                found.append({"page": page, "label": label, "value": value, "cell": cell})
    return found
