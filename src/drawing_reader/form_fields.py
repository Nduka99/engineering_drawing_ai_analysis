"""Recognise static ruled option panels and confirm visible checkbox marks."""

import ctypes
import math
from itertools import pairwise
from typing import Any, TypedDict

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from drawing_reader import characters, checklist, drawn, limits, structure
from drawing_reader import general_tolerances as gt
from drawing_reader.characters import Box, Char, Page, Point
from drawing_reader.tolerance_columns import covers, glyph_text, overlap, source

MIN_SIDE = 4.0
MAX_SIDE = 12.0
INSET = 0.8  # exclude the printed square's own stroke from its interior


class Panel(TypedDict):
    box: Box
    page: int
    text: list[gt.Source]
    selection: checklist.FormEvidence | None


class Paths(TypedDict):
    strokes: list[list[drawn.Segment]]
    other: list[Box]
    squares: dict[int, Box]


def bounds(points: list[Point]) -> Box:
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    return (min(xs), min(ys), max(xs), max(ys))


def square_outline(
    segments: list[drawn.Segment], closed: list[list[Point]], fill: int
) -> Box | None:
    if fill or len(closed) != 1 or len(segments) != 4 or drawn.sides(closed[0]) != 4:
        return None
    left, bottom, right, top = box = bounds(closed[0])
    width, height = right - left, top - bottom
    if not MIN_SIDE <= min(width, height) <= max(width, height) <= MAX_SIDE:
        return None
    if abs(width - height) > drawn.STRAIGHT or not all(drawn.straight(a, b) for a, b in segments):
        return None
    return box


def paths(page: pdfium.PdfPage) -> Paths:
    found: Paths = {"strokes": [], "other": [], "squares": {}}
    for obj in page.get_objects(max_depth=0):
        if obj.type == pdfium_c.FPDF_PAGEOBJ_TEXT:
            continue
        if obj.type != pdfium_c.FPDF_PAGEOBJ_PATH or not drawn.is_line_work(obj.raw):
            found["other"].append(tuple(obj.get_bounds()))
            continue
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        pdfium_c.FPDFPath_GetDrawMode(obj.raw, ctypes.byref(fill), ctypes.byref(stroke))
        curved = any(
            pdfium_c.FPDFPathSegment_GetType(pdfium_c.FPDFPath_GetPathSegment(obj.raw, index))
            == pdfium_c.FPDF_SEGMENT_BEZIERTO
            for index in range(pdfium_c.FPDFPath_CountSegments(obj.raw))
        )
        if fill.value or curved:
            found["other"].append(tuple(obj.get_bounds()))
        segments, closed = drawn.path_pieces(obj.raw, obj.get_matrix())
        square = None if curved else square_outline(segments, closed, fill.value)
        if square is not None:
            found["squares"][len(found["strokes"])] = square
        found["strokes"].append(segments)
    return found


def close_rows(squares: list[Box]) -> bool:
    lefts = [box[0] for box in squares]
    lengths = [box[2] - box[0] for box in squares]
    return (
        len(squares) >= 2
        and max(lefts) - min(lefts) <= drawn.STRAIGHT
        and max(lengths) - min(lengths) <= drawn.STRAIGHT
        and all(upper[1] > lower[3] for upper, lower in pairwise(squares))
    )


def touches(segment: drawn.Segment, box: Box) -> bool:
    left, bottom, right, top = bounds(list(segment))
    return box[0] < right and box[1] < top and left < box[2] and bottom < box[3]


def dark(grey: np.ndarray, page_box: Box, x: float, y: float) -> bool:
    col = round((x - page_box[0]) * characters.SCALE)
    row = round((page_box[3] - y) * characters.SCALE)
    height, width = grey.shape
    if col < 0 or col >= width or row < 0 or row >= height:
        return False
    # A one-pixel margin allows for PDFium's pixel centres and antialiasing.
    nearby = grey[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2]
    return bool((nearby < characters.INK).any())


def segment_visible(segment: drawn.Segment, grey: np.ndarray, page_box: Box) -> bool:
    (x0, y0), (x1, y1) = segment
    return all(
        dark(grey, page_box, x0 + share * (x1 - x0), y0 + share * (y1 - y0))
        for share in (0.2, 0.4, 0.6, 0.8)
    )


def interior_ink(box: Box, grey: np.ndarray, page_box: Box) -> bool:
    left, bottom, right, top = box
    scale = characters.SCALE
    x0 = math.ceil((left - page_box[0]) * scale)
    x1 = math.floor((right - page_box[0]) * scale)
    y0 = math.ceil((page_box[3] - top) * scale)
    y1 = math.floor((page_box[3] - bottom) * scale)
    return bool((grey[max(0, y0) : y1, max(0, x0) : x1] < characters.INK).any())


def mark_shape(segments: list[drawn.Segment], view: drawn.View) -> str | None:
    if len(segments) != 2:
        return None
    lines: list[drawn.Segment] = []
    for start, end in segments:
        a, b = sorted((drawn.turned_point(start, view), drawn.turned_point(end, view)))
        if b[0] - a[0] <= drawn.STRAIGHT or abs(a[1] - b[1]) <= drawn.STRAIGHT:
            return None
        lines.append((a, b))
    (a, b), (c, d) = sorted(lines)
    if a[1] > b[1] and d[1] > a[1] and math.dist(b, c) <= drawn.STRAIGHT:
        return "✓"
    if (b[1] - a[1]) * (d[1] - c[1]) >= 0 or min(b[0], d[0]) <= c[0]:
        return None

    def at(line: drawn.Segment, x: float) -> float:
        (x0, y0), (x1, y1) = line
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    end_x = min(b[0], d[0])
    before = at((a, b), c[0]) - c[1]
    after = at((a, b), end_x) - at((c, d), end_x)
    return "X" if before * after < 0 else None


def read_mark(
    index: int,
    paths: Paths,
    page: Page,
    grey: np.ndarray,
    page_box: Box,
    view: drawn.View,
) -> tuple[bool, gt.Source | None]:
    """Return whether the square is resolved, and its mark if selected."""
    square = paths["squares"][index]
    left, bottom, right, top = square
    inner = (left + INSET, bottom + INSET, right - INSET, top - INSET)
    segments = [
        segment
        for i, path in enumerate(paths["strokes"])
        if i != index
        for segment in path
        if touches(segment, inner)
    ]
    if any(overlap(inner, box) for box in paths["other"]):
        return False, None
    if any(char["visible"] and overlap(inner, char["box"]) for char in page["chars"]):
        return False, None
    if not all(segment_visible(edge, grey, page_box) for edge in paths["strokes"][index]):
        return False, None
    ink = interior_ink(inner, grey, page_box)
    if not segments:
        return not ink, None
    shape = mark_shape(segments, view)
    mark_box = bounds([point for segment in segments for point in segment])
    if shape is None or not ink or not covers(inner, mark_box):
        return False, None
    if not all(segment_visible(segment, grey, page_box) for segment in segments):
        return False, None
    return True, {"page": page["number"], "printed": shape, "box": mark_box}


def read_panels(pdf_page: pdfium.PdfPage, page: Page, view: drawn.View) -> list[Panel]:
    if not page["objects"] or not drawn.has_line_work(pdf_page):
        return []
    marks = paths(pdf_page)
    if len(marks["squares"]) < 2:
        return []
    edges: list[drawn.Edge] = []
    for index, pieces in enumerate(marks["strokes"]):
        if index not in marks["squares"]:
            for a, b in pieces:
                edges.extend(drawn.straight(a, b))
        limits.check_edges(len(edges), page["number"])
    glyphs: dict[int, list[Char]] = {}
    for char in page["chars"]:
        if char["visible"]:
            glyphs.setdefault(char["obj"], []).append(char)
    grey = None
    annotated = pdfium_c.FPDFPage_GetAnnotCount(pdf_page.raw) != 0
    found: list[Panel] = []
    for cell in drawn.cells(edges):
        rows = sorted(
            [
                (i, drawn.turned(box, view))
                for i, box in marks["squares"].items()
                if covers(cell, box)
            ],
            key=lambda item: -item[1][3],
        )
        if not close_rows([box for _, box in rows]):
            continue
        content = {
            i: drawn.turned(obj["box"], view)
            for i, obj in enumerate(page["objects"])
            if obj["visible"] and covers(cell, obj["box"])
        }
        heading = [i for i, box in content.items() if box[1] > rows[0][1][3]]
        choices = []
        for _, (left, bottom, right, top) in rows:
            choices.append(
                [
                    i
                    for i, box in content.items()
                    if 0 <= box[0] - right <= 1.5 * (right - left)
                    and bottom < (box[1] + box[3]) / 2 < top
                ]
            )
        if not heading or sum(bool(choice) for choice in choices) < 2:
            continue
        verified = {}
        for index in content:
            text, boxes = glyph_text(page["objects"][index], glyphs.get(index, []))
            if text.strip():
                verified[index] = source(page["number"], text, boxes)
        panel: Panel = {
            "box": cell,
            "page": page["number"],
            "text": list(verified.values()),
            "selection": None,
        }
        found.append(panel)
        if annotated or len(heading) != 1 or any(len(choice) != 1 for choice in choices):
            continue
        if any(
            i not in content and obj["visible"] and overlap(cell, obj["box"])
            for i, obj in enumerate(page["objects"])
        ):
            continue
        option_ids = [choice[0] for choice in choices]
        expected_ids = {*heading, *option_ids}
        if (
            len(expected_ids) != 1 + len(choices)
            or content.keys() != expected_ids
            or verified.keys() != expected_ids
        ):
            continue
        if grey is None:
            limits.check_render(*page["size"], 72 * characters.SCALE)
            grey = characters.rendered(pdf_page)
        page_box = tuple(pdf_page.get_bbox())
        checks = [read_mark(index, marks, page, grey, page_box, view) for index, _ in rows]
        selected = [
            (option, mark)
            for option, (ok, mark) in zip(option_ids, checks, strict=True)
            if ok and mark is not None
        ]
        if len(selected) == 1 and all(ok for ok, _ in checks):
            option, mark = selected[0]
            panel["selection"] = {
                "heading": verified[heading[0]],
                "option": verified[option],
                "mark": mark,
            }
    return found


def without_panels(page: Page, panels: list[Panel]) -> Page:
    if not panels:
        return page
    hidden = {
        index
        for index, obj in enumerate(page["objects"])
        if obj["visible"] and any(overlap(block["box"], obj["box"]) for block in panels)
    }
    return {
        **page,
        "objects": [
            {**obj, "visible": False} if index in hidden else obj
            for index, obj in enumerate(page["objects"])
        ],
        "chars": [
            {**char, "visible": False} if char["obj"] in hidden else char for char in page["chars"]
        ],
    }


def add_entries(result: checklist.Checklist, panels: list[Panel], index: dict[str, Any]) -> None:
    defaults = gt.defaults([])
    for panel in panels:
        selection = panel["selection"]
        for text in panel["text"]:
            if selection is not None and text == selection["option"]:
                item = structure.item(
                    "form selection",
                    selection["heading"]["printed"],
                    text["printed"],
                    text["page"],
                    text["box"],
                )
                entry = checklist.entry_of(item, index, defaults)
                entry["form_evidence"] = selection
                result["lists"]["items"].append(entry)
            else:
                item = structure.item("form text", "", text["printed"], text["page"], text["box"])
                result["lists"]["sheet_text"].append(checklist.entry_of(item, index, defaults))
