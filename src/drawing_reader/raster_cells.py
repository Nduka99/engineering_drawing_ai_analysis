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
    """A scanned page's cells and line segments, in page space (points, y up)."""

    cells: list[Box]
    segments: list[drawn.Segment]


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

    cells = []
    for left, bottom, right, top in drawn.cells(found):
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
    return {"cells": cells, "segments": segments}


def page_cells(page: Any, number: int) -> list[Box]:
    """The page's cells in page space: from its line work, or on a scan from its pixels."""
    if drawn.has_line_work(page):
        return drawn.cells(drawn.page_edges(page, number))
    return scan_lines(page, number)["cells"]


def page_frames(page: Any, number: int, view: drawn.View) -> drawn.Frames:
    """The page's segments and outlines for framing (`drawn.page_frames`); a scan's segments
    come from its pixels and it has no outlines."""
    if drawn.has_line_work(page):
        return drawn.page_frames(page, number, view)
    segments = []
    for a, b in scan_lines(page, number)["segments"]:
        segments.append((drawn.turned_point(a, view), drawn.turned_point(b, view)))
    return {"page": number, "segments": segments, "outlines": [], "cells": {}, "work": 0}
