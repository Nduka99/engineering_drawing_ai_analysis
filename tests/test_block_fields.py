"""A label set closer to its value than a wide space is split from it only where another cell of
the same ruled block holds a label beside its value: the block lays out its fields one way. Run
through the reader's own page path, with the text detector and readers replaced by fixed
readings of the exact text."""

from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pytest

from drawing_reader import boxes, characters, drawn_page, drawn_text, sheet_pdf, symbol_net
from drawing_reader.characters import Box, TextObject
from drawing_reader.drafting import Sheet, rectangle, run
from drawing_reader.drawn_text import Line
from drawing_reader.elements import SPACE

LEFT_CELL = (20.0, 65.0, 140.0, 95.0)
RIGHT_CELL = (140.0, 65.0, 260.0, 95.0)
BASE = 75.0


def sheet(runs: list[Any], cells: list[Box]) -> tuple[bytes, list[TextObject]]:
    """A strokes page with the cells ruled and the runs drawn, and the runs' text objects from
    the same page drawn as characters (their exact boxes)."""
    page: Sheet = {
        "name": "SYNTHETIC FIELD CHECK",
        "seed": 0,
        "layout": "field check",
        "convention": "UK",
        "scale": "1:1",
        "page": (288.0, 144.0),
        "marks": [rectangle(cell) for cell in cells],
        "labels": [run(text, x, BASE, size) for text, x, size in runs],
        "items": [],
    }
    strokes, _ = sheet_pdf.draw(page, "strokes")
    selectable, _ = sheet_pdf.draw(page, "characters")
    (readable,) = characters.read(selectable)
    objects: list[TextObject] = []
    for obj in readable["objects"]:
        objects.append({**obj, "text": " ".join(obj["text"].split())})
    return strokes, objects


def quad(box: Box, height: float) -> boxes.Quad:
    k = boxes.DPI / 72
    left, bottom, right, top = box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2
    return [
        (left * k, (height - top) * k),
        (right * k, (height - top) * k),
        (right * k, (height - bottom) * k),
        (left * k, (height - bottom) * k),
    ]


def reading(box: boxes.Quad, text: str) -> Line:
    return {
        "box": box,
        "turns": [0, 2],
        "first": [text, ""],
        "unsteered": [text, ""],
        "candidates": [[], []],
        "confidence": [1.0, 0.0],
        "second": [text, None],
        "way": 0,
    }


def shipped_texts(
    runs: list[Any],
    cells: list[Box],
    joined: list[int],
    patch: pytest.MonkeyPatch,
    scanned: bool = False,
) -> list[str]:
    """The drawn texts the reader ships when the detector boxes the runs numbered in `joined`
    as one line and every other run alone; `scanned` stores the page as an image, so its cells
    come from its pixels."""
    pdf, objects = sheet(runs, cells)
    if scanned:
        with pdfium.PdfDocument(pdf) as drawn_document:
            pdf = sheet_pdf.image_pdf(boxes.render(drawn_document[0]))
    (page,) = characters.read(pdf)
    height = page["size"][1]
    together = [objects[i] for i in joined]
    merged = (
        min(o["box"][0] for o in together),
        min(o["box"][1] for o in together),
        max(o["box"][2] for o in together),
        max(o["box"][3] for o in together),
    )
    lines = [reading(quad(merged, height), " ".join(o["text"] for o in together))]
    for index, obj in enumerate(objects):
        if index not in joined:
            lines.append(reading(quad(obj["box"], height), obj["text"]))

    def confirm(areas: list[boxes.Quad], *_args: object) -> list[Line]:
        found = []
        for area in areas:
            low, _, high, _ = drawn_page.bounds(area)
            k = boxes.DPI / 72
            held = [o for o in together if low < (o["box"][0] + o["box"][2]) / 2 * k < high]
            found.append(reading(area, " ".join(o["text"] for o in held)))
        return found

    with pdfium.PdfDocument(pdf) as document:
        grey = boxes.render(document[0])
        patch.setattr(drawn_page, "page_lines", lambda *_args: (lines, grey))
        patch.setattr(drawn_text, "lines", confirm)
        patch.setattr(drawn_page, "reread", lambda *_args: None)
        patch.setattr(symbol_net, "read", lambda _region: None)
        passes = drawn_page.page_passes(document, page, (None, None, []), lambda _png: None, None)
        shipped = drawn_page.shipped(1, height, passes)
    return sorted(obj["text"] for obj in shipped["objects"])


def tight(label: str, value: str, x: float) -> list[Any]:
    """A 7-point label with a 10-point value 3.5 points after its box: an ink gap of 10 to 11
    pixels at 200 dpi, within the 9 to 15 measured on layout B's unsplit lines and under a wide
    space (half the value's em, 13.9 pixels)."""
    _, (obj,) = sheet([(label, x, 7.0)], [])
    return [(label, x, 7.0), (value, obj["box"][2] + 3.5, 10.0)]


TIGHT = tight("DRAWN", "VF", 144.0)


def test_a_tight_label_splits_where_its_block_holds_a_label_beside_its_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = [("TITLE", 24.0, 7.0), ("BASE PLATE", 60.0, 10.0)] + TIGHT
    texts = shipped_texts(runs, [LEFT_CELL, RIGHT_CELL], [2, 3], monkeypatch)
    assert texts == ["BASE PLATE", "DRAWN", "TITLE", "VF"]


def test_on_a_scan_a_tight_label_splits_by_the_cells_found_in_its_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A scan stores no line work: the block's cells come from its pixels, and the same rule and
    # confirmation split the label from its value (on scans the detector boxes them as one line).
    runs = [("TITLE", 24.0, 7.0), ("BASE PLATE", 60.0, 10.0)] + TIGHT
    texts = shipped_texts(runs, [LEFT_CELL, RIGHT_CELL], [2, 3], monkeypatch, scanned=True)
    assert texts == ["BASE PLATE", "DRAWN", "TITLE", "VF"]
    alone = shipped_texts(TIGHT, [RIGHT_CELL], [0, 1], monkeypatch, scanned=True)
    assert alone == ["DRAWN VF"]


def test_a_tight_label_stays_whole_without_a_labelled_cell_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alone = shipped_texts(TIGHT, [RIGHT_CELL], [0, 1], monkeypatch)
    assert alone == ["DRAWN VF"]
    values_only = [("BASE PLATE", 60.0, 10.0)] + TIGHT
    beside_values = shipped_texts(values_only, [LEFT_CELL, RIGHT_CELL], [1, 2], monkeypatch)
    assert beside_values == ["BASE PLATE", "DRAWN VF"]


def test_words_of_one_size_stay_whole_in_a_labelled_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = [("TITLE", 24.0, 7.0), ("BASE PLATE", 60.0, 10.0)]
    runs += [("LOWER", 144.0, 10.0), ("RIGHT", 182.0, 10.0)]
    texts = shipped_texts(runs, [LEFT_CELL, RIGHT_CELL], [2, 3], monkeypatch)
    assert texts == ["BASE PLATE", "LOWER RIGHT", "TITLE"]


def test_the_gap_is_tight_against_the_wide_space_rule() -> None:
    pdf, objects = sheet(TIGHT, [RIGHT_CELL])
    with pdfium.PdfDocument(pdf) as document:
        grey = boxes.render(document[0])
    height = 144.0
    box = (objects[0]["box"][0], BASE - 2, objects[1]["box"][2], BASE + 9)
    line = reading(quad(box, height), "DRAWN VF")
    assert drawn_page.field_crops(line, grey, 0) is None
    assert drawn_page.field_crops(line, grey, 0, SPACE) is not None
    assert np.isfinite(objects[1]["box"][0] - objects[0]["box"][2])
