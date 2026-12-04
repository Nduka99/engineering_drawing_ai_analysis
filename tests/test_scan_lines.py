"""A scanned page's line work from its pixels: its skew measured and taken out, its ruled lines
joined across the scan's dropouts but never through lettering, its cells put back where the page
has them, and its drawn lines kinded by the same rules as a page that stores its line work."""

from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pytest

from drawing_reader import (
    boxes,
    characters,
    checklist,
    drawn,
    drawn_page,
    limits,
    raster_cells,
    sheet_pdf,
)
from drawing_reader.characters import Box
from pdf_pages import Drawn, add_text, blank_pdf, paths_pdf, saved

K = boxes.DPI / 72  # pixels per point
WIDTH, HEIGHT = 400.0, 300.0
INDEX: dict[str, Any] = {"airbus": {}, "jsc": {}}
CATALOGUE: dict[str, Any] = {"eccn_headings": [], "uk_dual_use_entries": []}
GRID = [(100.0, 100.0, 160.0, 130.0), (160.0, 100.0, 220.0, 130.0)]
GRID += [(100.0, 130.0, 160.0, 160.0), (160.0, 130.0, 220.0, 160.0)]


def blank() -> np.ndarray:
    return np.zeros((round(HEIGHT * K), round(WIDTH * K)), dtype=bool)


def row(y: float) -> int:
    return round((HEIGHT - y) * K)


def column(x: float) -> int:
    return round(x * K)


def ruled(ink: np.ndarray, dropouts: bool) -> np.ndarray:
    """A 2 x 2 grid of 60 x 30 point cells at (100, 100), lines two pixels thick; with
    `dropouts`, a one-pixel gap every 15 pixels along every line, as a scan's speckle leaves."""
    for y in (100.0, 130.0, 160.0):
        ink[row(y) : row(y) + 2, column(100) : column(220) + 2] = True
    for x in (100.0, 160.0, 220.0):
        ink[row(160) : row(100) + 2, column(x) : column(x) + 2] = True
    if dropouts:
        ink[:, 7::15] = False
        ink[7::15, :] = False
    return ink


def turned_box(box: Box, degrees: float) -> Box:
    """Where a page box lies once the page is turned anticlockwise about its centre."""
    a = np.radians(degrees)
    cx, cy = WIDTH / 2, HEIGHT / 2
    xs, ys = [], []
    for x in (box[0], box[2]):
        for y in (box[1], box[3]):
            dx, dy = x - cx, y - cy
            xs.append(cx + dx * np.cos(a) - dy * np.sin(a))
            ys.append(cy + dx * np.sin(a) + dy * np.cos(a))
    return (min(xs), min(ys), max(xs), max(ys))


def found_near(cells: list[Box], wanted: list[Box], tolerance: float = 2.0) -> bool:
    if len(cells) != len(wanted):
        return False
    for box in wanted:
        if not any(
            all(abs(a - b) <= tolerance for a, b in zip(box, c, strict=True)) for c in cells
        ):
            return False
    return True


def bordered(ink: np.ndarray) -> np.ndarray:
    """The sheet's border, 20 points in from its edges, as every drawing has one."""
    ink[row(280) : row(280) + 2, column(20) : column(380)] = True
    ink[row(20) : row(20) + 2, column(20) : column(380)] = True
    ink[row(280) : row(20), column(20) : column(20) + 2] = True
    ink[row(280) : row(20), column(380) : column(380) + 2] = True
    return ink


def test_the_skew_is_measured_within_a_pixel_over_the_sheets_width() -> None:
    for degrees in (-1.5, -0.3, 0.0, 0.8, 2.0):
        ink = raster_cells.turned(bordered(ruled(blank(), False)), degrees)
        assert abs(raster_cells.skew(ink) - degrees) <= 0.05  # 0.05 degrees: 1 pixel in 1,146


def test_a_skewed_scans_cells_are_found_where_the_page_has_them() -> None:
    for degrees in (-1.4, 0.6):
        ink = raster_cells.turned(ruled(blank(), True), degrees)
        found = raster_cells.lines_of(ink, 1)
        assert found_near(found["cells"], [turned_box(box, degrees) for box in GRID])
        straight = raster_cells.edges(ink, raster_cells.LETTERING * K, boxes.DPI)
        assert not found_near(drawn.cells(straight), [turned_box(b, degrees) for b in GRID])


def test_a_wide_table_on_a_skewed_scan_keeps_its_cells() -> None:
    """A title block's rows run hundreds of pixels: at 1.5 degrees a row drifts across many pixel
    rows, so its lines are found only once the skew is taken out."""
    ink = blank()
    wide = [(40.0, 40.0, 200.0, 70.0), (200.0, 40.0, 360.0, 70.0)]
    for y in (40.0, 70.0):
        ink[row(y) : row(y) + 2, column(40) : column(360) + 2] = True
    for x in (40.0, 200.0, 360.0):
        ink[row(70) : row(40) + 2, column(x) : column(x) + 2] = True
    ink = raster_cells.turned(ink, 1.5)
    found = raster_cells.lines_of(ink, 1)["cells"]
    assert found_near(found, [turned_box(box, 1.5) for box in wide])


def test_pieces_are_joined_across_a_dropout_but_not_through_a_box_side() -> None:
    line = np.zeros((1, 120), dtype=bool)
    line[0, 0:30] = True
    line[0, 31:60] = True  # a one-pixel dropout between two long pieces
    assert raster_cells.joined_runs(line, 50, 10.0) == [(0, 0, 60)]
    stroke = np.zeros((1, 120), dtype=bool)
    stroke[0, 0:2] = True  # a box's side crossing the row
    stroke[0, 3:30] = True  # a letter's stroke beside it
    assert raster_cells.joined_runs(stroke, 28, 10.0) == []
    end = np.zeros((1, 120), dtype=bool)
    end[0, 0:4] = True  # a ruled line's end, cut off by a dropout
    end[0, 5:60] = True
    assert raster_cells.joined_runs(end, 50, 10.0) == [(0, 0, 60)]
    apart = np.zeros((1, 120), dtype=bool)
    apart[0, 0:30] = True
    apart[0, 33:60] = True  # three pixels apart: two lines, or two letters
    assert raster_cells.joined_runs(apart, 50, 10.0) == []


def test_a_letter_stroke_beside_a_boxs_side_does_not_split_its_cell() -> None:
    ink = ruled(blank(), False)
    middle = row(115)
    ink[middle : middle + 2, column(100) + 3 : column(100) + 40] = True  # one pixel from the side
    assert found_near(raster_cells.lines_of(ink, 1)["cells"], GRID)


def test_a_page_that_stores_its_line_work_keeps_its_own_cells_and_frames() -> None:
    paths: list[Drawn] = []
    for left, bottom, right, top in GRID:
        corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
        paths.append({"points": corners, "closed": True})
    document = limits.open_pdf(paths_pdf(paths, WIDTH, HEIGHT))
    page = document[0]
    view = drawn.page_view(page)
    assert raster_cells.page_cells(page, 1) == drawn.cells(drawn.page_edges(page, 1))
    assert raster_cells.page_frames(page, 1, view) == drawn.page_frames(page, 1, view)


def drawn_object(text: str, box: Box) -> Any:
    x0, y0, x1, y1 = box
    return {
        "text": text,
        "symbol": False,
        "size": 10.0,
        "direction": (1.0, 0.0),
        "up": (0.0, 1.0),
        "origin": (x0, y0),
        "corners": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        "box": box,
        "visible": True,
    }


def listed(data: bytes, texts: list[str]) -> list[tuple[str, str, str]]:
    objects = [
        drawn_object(t, (50.0, 250.0 - 40 * i, 150.0, 260.0 - 40 * i)) for i, t in enumerate(texts)
    ]
    found: drawn_page.Drawn = {"page": 1, "objects": objects, "unread": []}
    result = checklist.from_pages(data, characters.read(data), [found], INDEX, CATALOGUE)
    return sorted((name, e["text"], e["kind"]) for name, es in result["lists"].items() for e in es)


def test_a_scanned_pages_drawn_lines_are_kinded_by_the_same_rules() -> None:
    texts = ["25 ±0.1", "ALUMINIUM ALLOY 6061-T6", "SCALE"]
    far_line: list[Drawn] = [{"points": [(350.0, 20.0), (390.0, 20.0)]}]
    scan = listed(blank_pdf(1, WIDTH, HEIGHT), texts)
    assert scan == listed(paths_pdf(far_line, WIDTH, HEIGHT), texts)
    assert ("items", "25 ±0.1", "dimension") in scan


def turned_point(x: float, y: float, degrees: float) -> tuple[float, float]:
    """Where a page point lies once the page is turned anticlockwise about its centre."""
    a = np.radians(degrees)
    dx, dy = x - WIDTH / 2, y - HEIGHT / 2
    return (
        WIDTH / 2 + dx * np.cos(a) - dy * np.sin(a),
        HEIGHT / 2 + dx * np.sin(a) + dy * np.cos(a),
    )


def turned_object(obj: Any, degrees: float) -> Any:
    """A text object as it lies on the page turned by `degrees`, as a scan's drawn text does."""
    corners = [turned_point(x, y, degrees) for x, y in obj["corners"]]
    a = np.radians(degrees)
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    return {
        **obj,
        "text": obj["text"].strip(),
        "corners": corners,
        "origin": turned_point(obj["origin"][0], obj["origin"][1], degrees),
        "direction": (float(np.cos(a)), float(np.sin(a))),
        "up": (float(-np.sin(a)), float(np.cos(a))),
        "box": (min(xs), min(ys), max(xs), max(ys)),
    }


def rectangle_of(box: Box) -> Drawn:
    left, bottom, right, top = box
    corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
    return {"points": corners, "closed": True, "stroke": True}


@pytest.mark.parametrize("degrees", [-1.5, 1.5])
def test_on_a_skewed_scan_each_value_pairs_with_its_own_label(degrees: float) -> None:
    fields = [
        ("TITLE", "BASE PLATE"),
        ("OWNER", "SYNTHETIC SAMPLE LTD"),
        ("MATERIAL", "BRASS CZ121"),
        ("FINISH", "NONE"),
    ]
    rows = [(50.0, 172.0 - 28.0 * (i + 1), 350.0, 172.0 - 28.0 * i) for i in range(4)]
    document = pdfium.PdfDocument(paths_pdf([rectangle_of(box) for box in rows], WIDTH, HEIGHT))
    page = document[0]
    for (label, value), (left, bottom, _, top) in zip(fields, rows, strict=True):
        add_text(document, page, {"text": label, "x": left + 3, "y": top - 8, "size": 6.0})
        add_text(document, page, {"text": value, "x": left + 40, "y": bottom + 6, "size": 10.0})
    page.gen_content()
    vector = saved(document)
    with pdfium.PdfDocument(vector) as drawn_document:
        ink = boxes.render(drawn_document[0]) < 128
    scan = sheet_pdf.image_pdf(np.where(raster_cells.turned(ink, degrees), 0, 255).astype(np.uint8))
    objects = [turned_object(o, degrees) for o in characters.read(vector)[0]["objects"]]
    found: drawn_page.Drawn = {"page": 1, "objects": objects, "unread": []}
    result = checklist.from_pages(scan, characters.read(scan), [found], INDEX, CATALOGUE)
    pairs = sorted(
        (e["field"], e["text"]) for e in result["lists"]["items"] if e["kind"] == "title block"
    )
    assert pairs == sorted(fields)
