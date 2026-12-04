"""Dimension symbols drawn inside a drawn line's own box, set into both text readings at their
places before the readings are compared.

On a page that stores its line work, a drawn line's ink is the page's own subpaths: its glyphs
(filled outlines, or strokes) and any symbol drawn as lines or set in its font. Along the line's
reading direction they fall into columns, one per character: subpaths whose extents overlap along
the line belong to one character (a colon's two dots, a plus-minus sign's two parts, a depth
symbol's stem and arrowhead). A column that both symbol readers name (`drawn_symbols.read`) as a
dimension symbol is that symbol.

The text readers misread such a symbol ("⌀" as "0", "↧" as ",", "⌲" as ">") or leave it out. A
reading with one character per column has each symbol set at its column; a reading short by
exactly the symbols has them inserted there; a reading of any other length cannot be placed and
stays as read. A symbol is set only where it leads a value, as dimension symbols do (ASME Y14.5;
ISO 129-1): the next column holds another symbol, or a digit or decimal point.

Only columns the line-work reader reads as a dimension symbol are read by pixels, so a line's
other characters cost no rendering. Regions per page and points per region are bounded
(`limits`), as for every symbol read.
"""

from typing import Any, TypedDict

import numpy as np

from drawing_reader import boxes, drawn, drawn_symbols, limits, raster_cells, symbol_net, symbols
from drawing_reader.characters import Point
from drawing_reader.symbol_shapes import Subpath

OVERLAP = 0.05  # points: subpaths overlapping further than this along a line are one character
VALUE = frozenset("0123456789.")  # what a dimension symbol leads: a number (".5" too)
Basis = drawn_symbols.Basis


class Ink(TypedDict):
    """A page's line work (`drawn_symbols.line_work`) with each subpath's box, its render and
    view, and the symbol regions read on it so far."""

    subpaths: list[Subpath]
    boxes: np.ndarray  # one row per subpath: left, bottom, right, top
    render: drawn_symbols.Render
    view: drawn.View
    page: int
    regions: int


def page_ink(pdf_page: Any, grey: np.ndarray, number: int) -> Ink:
    """Page `number`'s line work, with `grey`, the page rendered as displayed at
    `drawn_symbols.DPI`."""
    view = drawn.page_view(pdf_page)
    subpaths = drawn_symbols.line_work(pdf_page, view)
    boxes = np.array([drawn_symbols.extent([s]) for s in subpaths], dtype=float).reshape(-1, 4)
    shown = drawn.turned(pdf_page.get_cropbox(), view)
    render: drawn_symbols.Render = {"grey": grey, "left": shown[0], "top": shown[3]}
    return {
        "subpaths": subpaths,
        "boxes": boxes,
        "render": render,
        "view": view,
        "page": number,
        "regions": 0,
    }


def columns(subpaths: list[Subpath]) -> list[list[Subpath]]:
    """The subpaths (in the line's axes, x along it) grouped into characters, left to right:
    those whose extents overlap along the line by more than OVERLAP, directly or through
    others."""
    ordered = sorted(subpaths, key=lambda s: min(x for x, _ in s["points"]))
    found: list[list[Subpath]] = []
    reach = 0.0
    for subpath in ordered:
        xs = [x for x, _ in subpath["points"]]
        if found and min(xs) < reach - OVERLAP:
            found[-1].append(subpath)
            reach = max(reach, max(xs))
        else:
            found.append([subpath])
            reach = max(xs)
    return found


def line_columns(ink: Ink, corners: list[Point], basis: Basis) -> list[list[Subpath]]:
    """The characters of the line work lying wholly inside a line's box (`corners`, on the page
    as displayed), in the line's axes (`basis`: its reading direction and its up)."""
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    boxes = ink["boxes"]
    near = (
        (boxes[:, 0] >= min(xs))
        & (boxes[:, 2] <= max(xs))
        & (boxes[:, 1] >= min(ys))
        & (boxes[:, 3] <= max(ys))
    )
    candidates = [ink["subpaths"][index] for index in np.flatnonzero(near)]
    if not candidates:
        return []
    along, across = drawn.unit(basis[0]), drawn.unit(basis[1])
    moved = [drawn.in_basis(point, along, across) for point in corners]
    us = [u for u, _ in moved]
    vs = [v for _, v in moved]
    region = (min(us), min(vs), max(us), max(vs))
    return columns(drawn_symbols.wholly_inside(candidates, region, basis))


def symbols_in(ink: Ink, found: list[list[Subpath]], basis: Basis) -> dict[int, str]:
    """The columns both symbol readers read as one dimension symbol, by column."""
    symbols: dict[int, str] = {}
    for index, column in enumerate(found):
        if drawn_symbols.line_reading(column) not in drawn_symbols.DIMENSION:
            continue
        stroked = sum(len(s["points"]) for s in column if not s["filled"])
        limits.check_region_points(stroked, ink["page"])
        ink["regions"] += 1
        limits.check_symbol_regions(ink["regions"], ink["page"])
        reading = drawn_symbols.read(column, ink["render"], basis, False, ink["page"], ink["view"])
        if reading["kept"] in drawn_symbols.DIMENSION:
            symbols[index] = reading["kept"]
    return symbols


def set_into(text: str, symbols: dict[int, str], total: int) -> str | None:
    """A reading with each symbol set at its column, of `total` columns: in place of the
    character read there when the reading has one character per column, inserted when it has
    exactly the symbols' number fewer; None for a reading of any other length."""
    letters = [index for index, character in enumerate(text) if not character.isspace()]
    if len(letters) == total:
        written = list(text)
        for column, symbol in symbols.items():
            written[letters[column]] = symbol
        return "".join(written)
    if len(letters) != total - len(symbols):
        return None
    written = []
    column = 0
    for character in text:
        if not character.isspace():
            while column in symbols:
                written.append(symbols[column])
                column += 1
            column += 1
        written.append(character)
    if column in symbols:
        return None  # a symbol after the last character leads nothing
    return "".join(written)


def leads_values(text: str, symbols: dict[int, str]) -> bool:
    """Whether each symbol in a reading set by `set_into` leads a value: its next column is
    another symbol, or a digit or a decimal point."""
    letters = [character for character in text if not character.isspace()]
    for column in symbols:
        following = column + 1
        if following in symbols:
            continue
        if following >= len(letters) or letters[following] not in VALUE:
            return False
    return True


def scan_columns(crop: np.ndarray) -> list[np.ndarray]:
    """Group non-speck ink components inside an upright scan crop into left-to-right character
    columns (overlapping along x by at least one pixel), returning each column's boolean mask."""
    dark = raster_cells.cleared(crop < raster_cells.INK)
    if int(dark.sum()) == 0:
        return []
    parts: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    for component in boxes.components(dark):
        if sum(end - start for _, start, end in component) < raster_cells.SPECK:
            continue
        left = min(start for _, start, _ in component)
        right = max(end for _, _, end in component)
        parts.append((left, right, component))
    if not parts:
        return []
    parts.sort(key=lambda item: item[0])
    groups: list[list[list[tuple[int, int, int]]]] = []
    reach = -1
    for left, right, component in parts:
        if groups and left < reach:
            groups[-1].append(component)
            reach = max(reach, right)
        else:
            groups.append([component])
            reach = right
    masks: list[np.ndarray] = []
    for group in groups:
        c0 = min(start for comp in group for _, start, _ in comp)
        c1 = max(end for comp in group for _, _, end in comp)
        r0 = min(row for comp in group for row, _, _ in comp)
        r1 = max(row for comp in group for row, _, _ in comp)
        mask = np.zeros((r1 - r0 + 1, c1 - c0), dtype=bool)
        for comp in group:
            for row, start, end in comp:
                mask[row - r0, start - c0 : end - c0] = True
        masks.append(mask)
    return masks


def scan_symbols_in(crop: np.ndarray, page: int, regions: list[int]) -> tuple[dict[int, str], int]:
    """Identify dimension symbols among a scan line's ink columns: run the fast classifier first
    and confirm each candidate with the pixel template reader (agreement only, bounded by the
    page's symbol-region limit)."""
    cols = scan_columns(crop)
    found: dict[int, str] = {}
    for index, mask in enumerate(cols):
        net = symbol_net.read(mask)
        if net not in drawn_symbols.DIMENSION:
            continue
        regions[0] += 1
        limits.check_symbol_regions(regions[0], page)
        pixel = symbols.read(mask)
        nearest = pixel["ranked"][0][0] if pixel["ranked"] else None
        pixels = nearest if pixel["score"] <= symbols.MAX_SCORE else None
        kept = drawn_symbols.kept_on_scan(pixels, net)
        if kept in drawn_symbols.DIMENSION:
            found[index] = kept
    return found, len(cols)
