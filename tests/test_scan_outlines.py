"""A scanned page's closed outlines, found from its levelled pixels: a size-bounded, convex
region of paper enclosed by ink that holds a letter or number becomes an outline with its true
side count (triangle 3, pennant 5, circle > 5), while rectangular cells, drawing borders and a
digit's own counters frame nothing."""

import math
from typing import Any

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
    symbol_net,
)
from pdf_pages import Drawn, add_text, paths_pdf, saved

INDEX: dict[str, Any] = {"airbus": {}, "jsc": {}}
CATALOGUE: dict[str, Any] = {"eccn_headings": [], "uk_dual_use_entries": []}
WIDTH, HEIGHT = 500.0, 400.0


def closed(points: list[tuple[float, float]]) -> Drawn:
    return {"points": points, "closed": True, "stroke": True}


def triangle(cx: float, cy: float) -> Drawn:
    return closed([(cx - 10.0, cy - 7.0), (cx + 10.0, cy - 7.0), (cx, cy + 11.0)])


def pennant(cx: float, cy: float) -> Drawn:
    left, right, low, high = cx - 9.0, cx + 7.0, cy - 7.0, cy + 7.0
    return closed([(left, low), (right, low), (right + 7.0, cy), (right, high), (left, high)])


def circle(cx: float, cy: float, radius: float = 10.0) -> Drawn:
    points = []
    for step in range(36):
        angle = 2 * math.pi * step / 36
        points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return closed(points)


def box(cx: float, cy: float) -> Drawn:
    return closed(
        [(cx - 9.0, cy - 7.0), (cx + 9.0, cy - 7.0), (cx + 9.0, cy + 7.0), (cx - 9.0, cy + 7.0)]
    )


def scanned(paths: list[Drawn], texts: list[tuple[str, float, float]]) -> tuple[bytes, bytes]:
    document = pdfium.PdfDocument(paths_pdf(paths, WIDTH, HEIGHT))
    page = document[0]
    for text, x, y in texts:
        add_text(document, page, {"text": text, "x": x, "y": y, "size": 10.0})
    page.gen_content()
    vector = saved(document)
    with pdfium.PdfDocument(vector) as drawn_document:
        scan = sheet_pdf.image_pdf(boxes.render(drawn_document[0]))
    return vector, scan


def outlines_of(scan: bytes) -> list[list[Any]]:
    with pdfium.PdfDocument(scan) as document:
        page = document[0]
        return raster_cells.page_frames(page, 1, drawn.page_view(page))["outlines"]


def centre_of_text(vector: bytes, text: str) -> tuple[float, float]:
    (obj,) = [o for o in characters.read(vector)[0]["objects"] if o["text"].strip() == text]
    left, bottom, right, top = obj["box"]
    return ((left + right) / 2, (bottom + top) / 2)


def sides_round(scan: bytes, centre: tuple[float, float]) -> list[int]:
    return [drawn.sides(o) for o in outlines_of(scan) if drawn.inside(centre, o)]


def test_a_flag_a_pennant_and_a_balloon_round_a_number_are_outlines_with_their_sides() -> None:
    # Include an outer L-shaped drawing border around a title block to ensure it never becomes a
    # false 5-sided outline.
    border = closed(
        [
            (10.0, 10.0),
            (320.0, 10.0),
            (320.0, 90.0),
            (490.0, 90.0),
            (490.0, 390.0),
            (10.0, 390.0),
        ]
    )
    paths = [border, triangle(100, 300), pennant(200, 300), circle(300, 300), box(400, 300)]
    texts: list[tuple[str, float, float]] = [
        ("3", 97.0, 295.0),
        ("4", 196.0, 296.0),
        ("12", 294.0, 296.0),
        ("7", 397.0, 296.0),
    ]
    vector, scan = scanned(paths, texts)
    assert sides_round(scan, centre_of_text(vector, "3")) == [3]
    assert sides_round(scan, centre_of_text(vector, "4")) == [5]
    (balloon,) = sides_round(scan, centre_of_text(vector, "12"))
    assert balloon > 5
    assert sides_round(scan, centre_of_text(vector, "7")) in ([], [4])


def test_a_lone_number_frames_nothing_by_its_own_counters() -> None:
    vector, scan = scanned([], [("60", 100, 300), ("6.5", 200, 300), ("0", 300, 300)])
    for text in ("60", "6.5", "0"):
        assert sides_round(scan, centre_of_text(vector, text)) == []


def test_on_a_scan_a_flags_number_beside_a_feature_is_no_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(symbol_net, "read", lambda _region: None)
    feature: Drawn = {"points": [(60.0, 200.0), (160.0, 200.0)], "stroke": True}
    vector, scan = scanned([feature, triangle(180, 205)], [("3", 177, 200), ("25", 300, 200)])
    objects = characters.read(vector)[0]["objects"]
    found: drawn_page.Drawn = {"page": 1, "objects": objects, "unread": []}
    result = checklist.from_pages(scan, characters.read(scan), [found], INDEX, CATALOGUE)
    items = [(e["text"], e["kind"]) for e in result["lists"]["items"]]
    assert ("25", "dimension") in items
    assert ("3", "dimension") not in items


def test_a_page_with_more_enclosed_regions_than_the_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = [circle(60.0 + 70 * i, 300.0) for i in range(5)]
    texts = [(str(i), 57.0 + 70 * i, 296.0) for i in range(5)]
    _, scan = scanned(paths, texts)
    monkeypatch.setattr(limits, "MAX_ENCLOSED_REGIONS", 3)
    with pytest.raises(limits.Refused):
        outlines_of(scan)
