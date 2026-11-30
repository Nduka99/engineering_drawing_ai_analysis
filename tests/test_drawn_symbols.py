"""Symbols drawn as lines in feature control frames (`drawing_reader.drawn_symbols` and the sheet
graph's frames): read by both symbol readers in the frame's own axes, kept only when they agree,
and a frame read whole becomes a tolerance item. Each attack test passes only when the attack
fails."""

import math
from typing import Any

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest

from drawing_reader import (
    boxes,
    characters,
    checklist,
    drafting,
    drawn,
    drawn_page,
    drawn_symbols,
    limits,
    location,
    models,
    raster_cells,
    sheet_pdf,
    symbol_net,
    symbol_shapes,
    symbols,
)
from pdf_pages import Drawn, Placed, add_text, paths_pdf, saved

# The trained symbol classifier's files are not in the public repository; these tests need them.
CLASSIFIER_HERE = all(
    (models.FOLDER / models.entry(name)["file"]).is_file()
    for name in (symbol_net.WEIGHTS, symbol_net.CLASSES)
)
needs_classifier = pytest.mark.skipif(
    not CLASSIFIER_HERE, reason="the trained symbol classifier's files are not here"
)

INDEX: dict[str, Any] = {"airbus": {}, "jsc": {}}
CATALOGUE: dict[str, Any] = {"eccn_headings": [], "uk_dual_use_entries": []}
STYLE: drafting.Style = {
    "scale": 0.7,
    "aspect": 1.0,
    "slant": 68.0,
    "opening": 38.0,
    "ratio": 0.5,
    "tilt": 55.0,
    "width": 0.4,
    "head": "filled",
}
# An isometric plane: its rows run at 30 degrees, its uprights stay upright.
ISOMETRIC = (math.cos(math.radians(30)), math.sin(math.radians(30)), 0.0, 1.0)


def mapped(point: tuple[float, float], plane: tuple[float, float, float, float]) -> Any:
    a, b, c, d = plane
    return (a * point[0] + c * point[1], b * point[0] + d * point[1])


def rectangle(box: tuple[float, float, float, float], plane: Any) -> Drawn:
    left, bottom, right, top = box
    corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
    return {"points": [mapped(p, plane) for p in corners], "closed": True}


def symbol_paths(character: str, cx: float, cy: float, plane: Any) -> list[Drawn]:
    paths: list[Drawn] = []
    for mark in drafting.symbol_marks(character, cx, cy, 7.0, STYLE):
        points = [mapped(p, plane) for p in mark["points"]]
        paths.append({"points": points, "fill": mark["fill"], "stroke": not mark["fill"]})
    return paths


def frame_sheet(
    character: str | None,
    cells: list[str],
    plane: Any = (1.0, 0.0, 0.0, 1.0),
    extra: list[Drawn] | None = None,
    more_texts: list[Placed] | None = None,
) -> bytes:
    """A 600 x 500 point page with one frame at (100, 300): a symbol compartment 20 points
    square (the symbol drawn as lines, if any), then a cell per entry, all on `plane`."""
    left, bottom = 100.0, 300.0
    paths = [rectangle((left, bottom, left + 20, bottom + 20), plane)]
    if character is not None:
        paths += symbol_paths(character, left + 10, bottom + 10, plane)
    texts: list[Placed] = []
    x = left + 20
    for cell in cells:
        width = 40.0 if cell[0].isdigit() else 20.0
        paths.append(rectangle((x, bottom, x + width, bottom + 20), plane))
        origin = mapped((x + 4, bottom + 5), plane)
        texts.append({"text": cell, "x": origin[0], "y": origin[1], "matrix": plane})
        x += width
    document = pdfium.PdfDocument(paths_pdf(paths + (extra or []), 600.0, 500.0))
    page = document[0]
    for placed in texts + (more_texts or []):
        add_text(document, page, placed)
    page.gen_content()
    return saved(document)


def tolerances(data: bytes) -> list[str]:
    found = checklist.read(data, INDEX, CATALOGUE)
    return [e["text"] for e in found["lists"]["items"] if e["kind"] == "tolerance"]


def test_curves_are_flattened_onto_their_circle() -> None:
    document = pdfium.PdfDocument.new()
    page = document.new_page(200.0, 200.0)
    k = 0.5523 * 20  # the four-curve circle of radius 20 about (100, 100)
    path = pdfium_c.FPDFPageObj_CreateNewPath(120.0, 100.0)
    for c1, c2, end in (
        ((120.0, 100 + k), (100 + k, 120.0), (100.0, 120.0)),
        ((100 - k, 120.0), (80.0, 100 + k), (80.0, 100.0)),
        ((80.0, 100 - k), (100 - k, 80.0), (100.0, 80.0)),
        ((100 + k, 80.0), (120.0, 100 - k), (120.0, 100.0)),
    ):
        pdfium_c.FPDFPath_BezierTo(path, *c1, *c2, *end)
    pdfium_c.FPDFPath_SetDrawMode(path, 0, True)
    pdfium_c.FPDFPage_InsertObject(page.raw, path)
    page.gen_content()
    loaded = pdfium.PdfDocument(saved(document))[0]
    found = drawn_symbols.line_work(loaded, drawn.page_view(loaded))
    points = found[0]["points"]
    assert len(points) == 1 + 4 * drawn_symbols.CURVE_STEPS
    assert all(abs(math.dist(p, (100.0, 100.0)) - 20.0) < 0.1 for p in points)


def test_line_work_is_grouped_where_it_meets_directly_or_through_other_strokes() -> None:
    def stroke(x0: float, x1: float, y: float = 0.0) -> Any:
        return {"points": [(x0, y), (x1, y + 1.0)], "filled": False}

    chain = [stroke(0, 2), stroke(10, 12), stroke(1.5, 10.5)]  # the last joins the first two
    apart = [stroke(20, 22), {"points": [(30.0, 0.0), (31.0, 1.0)], "filled": True}]
    groups = drawn_symbols.clusters(chain + apart)
    assert [len(group) for group in groups] == [3, 1]  # a filled outline is no stroke


def test_a_frame_whose_symbol_is_drawn_as_lines_becomes_a_tolerance_item() -> None:
    found = checklist.read(frame_sheet("⟂", ["0.1", "A"]), INDEX, CATALOGUE)
    items = [e for e in found["lists"]["items"] if e["kind"] == "tolerance"]
    assert [e["text"] for e in items] == ["⟂ 0.1|A"]
    assert items[0]["parts"] == {"characteristic": "⟂", "tolerance": "0.1", "datums": "A"}
    readings = items[0]["readings"]["symbols"]
    assert [(r["pixels"], r["lines"], r["kept"]) for r in readings] == [("⟂", "⟂", "⟂")]
    # The frame's cells are the item's parts, listed nowhere else.
    texts = [e["text"] for name, es in found["lists"].items() if name != "items" for e in es]
    assert "0.1" not in texts and "A" not in texts


def test_a_frame_on_an_isometric_plane_is_read_in_its_own_axes() -> None:
    assert tolerances(frame_sheet("⟂", ["0.1", "A"], ISOMETRIC)) == ["⟂ 0.1|A"]


def test_a_text_beside_a_sheared_frame_stays_listed_though_the_frames_page_box_covers_it() -> None:
    # Below the frame's lower right end: inside the upright box round the sheared frame, outside
    # its cells (as a leader-directed note beside a frame on NIST FTC 07).
    note: Placed = {"text": "F1.2", "x": 138.0, "y": 355.0, "size": 7.0}
    data = frame_sheet("⟂", ["0.1", "A"], ISOMETRIC, more_texts=[note])
    found = checklist.read(data, INDEX, CATALOGUE)
    items = [e for e in found["lists"]["items"] if e["kind"] == "tolerance"]
    assert [e["text"] for e in items] == ["⟂ 0.1|A"]
    listed = [e for name, es in found["lists"].items() if name != "items" for e in es]
    held = [e for e in listed if e["text"] == "F1.2"]
    assert len(held) == 1
    # The attack is real: the frame's page box holds the note's centre.
    assert location.inside(held[0]["box"], items[0]["box"])


def test_a_circle_round_a_modifier_letter_reads_as_the_circled_letter() -> None:
    circle: Drawn = {"points": drafting.arc(150.0, 309.3, 7.5, 0, 360, 48), "stroke": True}
    letter: Placed = {"text": "M", "x": 145.0, "y": 305.0}
    data = frame_sheet("⟂", ["0.1", "A"], extra=[circle], more_texts=[letter])
    assert tolerances(data) == ["⟂ 0.1Ⓜ|A"]


def unread_value_sheet(later: list[str]) -> bytes:
    """A frame at (100, 300) whose value compartment holds no characters (its value not read,
    as a drawn line the text readers did not agree on), then a compartment for each of `later`."""
    plane = (1.0, 0.0, 0.0, 1.0)
    paths = [rectangle((100.0, 300.0, 120.0, 320.0), plane)]
    paths += symbol_paths("⟂", 110.0, 310.0, plane)
    paths.append(rectangle((120.0, 300.0, 160.0, 320.0), plane))
    for index in range(len(later)):
        left = 160.0 + 50.0 * index
        paths.append(rectangle((left, 300.0, left + 50.0, 320.0), plane))
    document = pdfium.PdfDocument(paths_pdf(paths, 600.0, 500.0))
    page = document[0]
    for index, text in enumerate(later):
        add_text(document, page, {"text": text, "x": 164.0 + 50.0 * index, "y": 305.0})
    page.gen_content()
    return saved(document)


def test_a_frame_whose_value_was_not_read_has_its_characteristic_read_and_is_no_tolerance() -> None:
    found = checklist.read(unread_value_sheet(["A"]), INDEX, CATALOGUE)
    assert [r["kept"] for r in found["symbols"]] == ["⟂"]
    assert [e for e in found["lists"]["items"] if e["kind"] == "tolerance"] == []
    assert found["sheet"]["findings"] == []
    assert found["links"] == []


def test_a_row_whose_later_compartment_holds_words_is_read_for_no_symbol() -> None:
    # The datum letter finds the row, as in the frame above; the word after it makes it no frame.
    found = checklist.read(unread_value_sheet(["A", "STEEL"]), INDEX, CATALOGUE)
    assert found["symbols"] == []


def test_the_datum_rule_applies_to_a_characteristic_read_from_lines() -> None:
    found = checklist.read(frame_sheet("⟂", ["0.1"]), INDEX, CATALOGUE)
    assert found["sheet"]["findings"] == [
        "A perpendicularity frame on page 1 cites no datum; ISO 1101 needs one for this "
        "characteristic."
    ]


# ---- attacks ------------------------------------------------------------------------------


def test_a_filled_glyph_in_the_symbol_compartment_is_never_a_symbol() -> None:
    glyph: Drawn = {
        "points": [(104.0, 304.0), (116.0, 304.0), (116.0, 307.0), (107.0, 307.0), (107.0, 316.0)],
        "closed": True,
        "fill": True,
        "stroke": False,
    }
    found = checklist.read(frame_sheet(None, ["0.1", "A"], extra=[glyph]), INDEX, CATALOGUE)
    assert [e for e in found["lists"]["items"] if e["kind"] == "tolerance"] == []
    assert [r["kept"] for r in found["symbols"]] == [None]


def test_readers_that_disagree_keep_nothing_and_both_readings_go_to_the_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = symbols.read

    def other(region: Any, templates: Any = None) -> symbols.Reading:
        reading = original(region, templates)
        nearest, score = reading["ranked"][0]
        reading["ranked"][0] = ("⏥" if nearest != "⏥" else "∥", score)
        return reading

    monkeypatch.setattr(symbols, "read", other)
    # No datum cited: a perpendicularity kept would raise ISO 1101's datum finding.
    found = checklist.read(frame_sheet("⟂", ["0.1"]), INDEX, CATALOGUE)
    assert [e for e in found["lists"]["items"] if e["kind"] == "tolerance"] == []
    assert [(r["pixels"], r["lines"], r["kept"]) for r in found["symbols"]] == [("⏥", "⟂", None)]
    assert found["sheet"]["findings"] == []


def test_a_letter_is_circled_only_where_both_readers_read_its_circle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = symbol_shapes.read

    def no_circle(subpaths: Any) -> str | None:
        found = original(subpaths)
        return "⌀" if found == "○" else found

    monkeypatch.setattr(symbol_shapes, "read", no_circle)
    circle: Drawn = {"points": drafting.arc(150.0, 309.3, 7.5, 0, 360, 48), "stroke": True}
    letter: Placed = {"text": "M", "x": 145.0, "y": 305.0}
    data = frame_sheet("⟂", ["0.1", "A"], extra=[circle], more_texts=[letter])
    assert tolerances(data) == []


def test_a_page_with_more_symbol_regions_than_the_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(limits, "MAX_SYMBOL_REGIONS", 0)
    with pytest.raises(limits.Refused, match="places where symbols are drawn"):
        checklist.read(frame_sheet("⟂", ["0.1", "A"]), INDEX, CATALOGUE)


def test_a_symbol_region_with_more_line_work_than_the_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(limits, "MAX_REGION_POINTS", 3)
    with pytest.raises(limits.Refused, match="points of line work"):
        checklist.read(frame_sheet("⟂", ["0.1", "A"]), INDEX, CATALOGUE)


# ---- symbols leading a text ----------------------------------------------------------------


def callout_sheet(character: str, text: str, inside_text: str | None = None) -> bytes:
    """A page with `text` at (200, 300) in 12 pt and `character` drawn as lines just before it,
    with `inside_text` set over the symbol, if any."""
    paths = symbol_paths(character, 193.0, 304.0, (1.0, 0.0, 0.0, 1.0))
    for path in paths:
        path["points"] = [
            (195.0 + (x - 195.0) * 0.6, 304.0 + (y - 304.0) * 0.6) for x, y in path["points"]
        ]
    texts: list[Placed] = [{"text": text, "x": 200.0, "y": 300.0}]
    if inside_text is not None:
        texts.append({"text": inside_text, "x": 192.0, "y": 301.0, "size": 4.0})
    document = pdfium.PdfDocument(paths_pdf(paths, 600.0, 500.0))
    page = document[0]
    for placed in texts:
        add_text(document, page, placed)
    page.gen_content()
    return saved(document)


def entries(data: bytes) -> list[tuple[str, str]]:
    found = checklist.read(data, INDEX, CATALOGUE)
    return sorted((e["kind"], e["text"]) for es in found["lists"].values() for e in es)


def test_a_diameter_sign_drawn_before_a_value_joins_its_dimension() -> None:
    assert entries(callout_sheet("⌀", "6.6")) == [("dimension", "⌀ 6.6")]


def test_a_characteristic_drawn_before_a_text_is_not_joined_to_it_nor_kept() -> None:
    data = callout_sheet("⌖", "6.6")
    assert entries(data) == [("dimension", "6.6")]
    # Only a dimension symbol leads a value: both readers may name a position symbol (or a
    # dimension line's stroke, straightness) there, and it is still no symbol.
    found = checklist.read(data, INDEX, CATALOGUE)
    assert [r["lines"] for r in found["symbols"]] == ["⌖"]
    assert [r["kept"] for r in found["symbols"]] == [None]


def test_line_work_holding_a_character_is_never_read_as_a_leading_symbol() -> None:
    found = checklist.read(callout_sheet("⌀", "6.6", inside_text="x"), INDEX, CATALOGUE)
    assert found["symbols"] == []


def along_sheet(paths: list[Drawn], text_box: tuple[float, float, float, float]) -> Any:
    """The checklist of a page holding only `paths` and one drawn text "11,6.4" in `text_box`,
    as the text readers give a line read across a symbol drawn in it."""
    data = paths_pdf(paths, 600.0, 500.0)
    pages = characters.read(data)
    x0, y0, x1, y1 = text_box
    obj: Any = {
        "text": "11,6.4",
        "symbol": False,
        "size": 10.0,
        "direction": (1.0, 0.0),
        "up": (0.0, 1.0),
        "origin": (x0, y0),
        "corners": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        "box": text_box,
        "visible": True,
    }
    found: drawn_page.Drawn = {"page": 1, "objects": [obj], "unread": []}
    return checklist.from_pages(data, pages, [found], INDEX, CATALOGUE)


def depth_symbol() -> list[Drawn]:
    paths = symbol_paths("↧", 193.0, 304.0, (1.0, 0.0, 0.0, 1.0))
    for path in paths:
        path["points"] = [
            (195.0 + (x - 195.0) * 0.6, 304.0 + (y - 304.0) * 0.6) for x, y in path["points"]
        ]
    return paths


def test_a_symbol_drawn_inside_a_drawn_line_is_read_and_never_changes_its_text() -> None:
    found = along_sheet(depth_symbol(), (180.0, 300.0, 220.0, 309.0))
    assert [r["kept"] for r in found["symbols"]] == ["↧"]
    assert [e["text"] for es in found["lists"].values() for e in es] == ["11,6.4"]


def test_a_symbol_away_from_every_drawn_line_is_not_read_along_one() -> None:
    assert along_sheet(depth_symbol(), (300.0, 300.0, 340.0, 309.0))["symbols"] == []


def test_a_letter_drawn_as_lines_inside_a_drawn_line_is_never_a_symbol() -> None:
    letter: Drawn = {"points": [(190.0, 308.0), (190.0, 300.0), (196.0, 300.0)], "stroke": True}
    assert along_sheet([letter], (180.0, 300.0, 220.0, 309.0))["symbols"] == []


# ---- composite frames ----------------------------------------------------------------------


def composite_sheet(lower: list[str]) -> bytes:
    """Two stacked rows sharing one symbol compartment 20 points wide and 40 high, a
    perpendicularity symbol drawn in it; the upper row reads 0.1|A, the lower `lower`."""
    plane = (1.0, 0.0, 0.0, 1.0)
    paths = [rectangle((100.0, 300.0, 120.0, 340.0), plane)]
    paths += symbol_paths("⟂", 110.0, 320.0, plane)
    texts: list[Placed] = []
    for bottom, cells in ((320.0, ["0.1", "A"]), (300.0, lower)):
        x = 120.0
        for cell in cells:
            width = 40.0 if cell[0].isdigit() else 20.0
            paths.append(rectangle((x, bottom, x + width, bottom + 20), plane))
            texts.append({"text": cell, "x": x + 4, "y": bottom + 5})
            x += width
    document = pdfium.PdfDocument(paths_pdf(paths, 600.0, 500.0))
    page = document[0]
    for placed in texts:
        add_text(document, page, placed)
    page.gen_content()
    return saved(document)


def test_a_composite_frames_rows_read_as_one_tolerance_upper_row_first() -> None:
    assert tolerances(composite_sheet(["0.05", "A"])) == ["⟂ 0.1|A / ⟂ 0.05|A"]


def test_a_composite_frame_with_a_row_not_read_whole_is_no_item() -> None:
    assert tolerances(composite_sheet(["0.05", "A", "?"])) == []


def test_a_row_that_stops_before_its_frames_end_is_no_item() -> None:
    # The frame's lines run on past the last cell found: a datum cell the finder missed.
    extra: list[Drawn] = [
        {"points": [(180.0, 300.0), (230.0, 300.0)]},
        {"points": [(180.0, 320.0), (230.0, 320.0)]},
    ]
    assert tolerances(frame_sheet("⟂", ["0.1", "A"], extra=extra)) == []
    assert tolerances(frame_sheet("⟂", ["0.1", "A"])) == ["⟂ 0.1|A"]


def test_a_symbol_that_is_no_characteristic_leaves_its_frame_unread() -> None:
    data = frame_sheet("⌀", ["0.1", "A"])
    assert tolerances(data) == []
    found = checklist.read(data, INDEX, CATALOGUE)
    assert [r["kept"] for r in found["symbols"] if r["lines"] == "⌀"] == [None]


@needs_classifier
def test_on_a_scan_a_dimension_symbol_first_in_a_frame_is_not_kept() -> None:
    # Only a geometric characteristic stands first in a frame (ISO 1101 Table 1): the pixel
    # reader, alone on a scan, may name a counterbore there, and it is still no symbol.
    plane = (1.0, 0.0, 0.0, 1.0)
    edges = [(100.0, 120.0), (120.0, 160.0), (160.0, 180.0)]
    paths = [rectangle((left, 300.0, right, 320.0), plane) for left, right in edges]
    paths += symbol_paths("⌴", 110.0, 310.0, plane)
    document = pdfium.PdfDocument(paths_pdf(paths, 600.0, 500.0))
    page = document[0]
    # Text half the frame's height, as drawings set it, so the scan's line finder finds its cells.
    for text, x in (("0.1", 124.0), ("A", 165.0)):
        add_text(document, page, {"text": text, "x": x, "y": 305.0, "size": 10.0})
    page.gen_content()
    vector = saved(document)
    scan = sheet_pdf.image_pdf(boxes.render(pdfium.PdfDocument(vector)[0]))
    objects = characters.read(vector)[0]["objects"]
    found_drawn: list[drawn_page.Drawn] = [{"page": 1, "objects": objects, "unread": []}]
    found = checklist.from_pages(scan, characters.read(scan), found_drawn, INDEX, CATALOGUE)
    assert [r["pixels"] for r in found["symbols"]] == ["⌴"]
    assert [r["kept"] for r in found["symbols"]] == [None]


def test_on_a_scan_two_symbols_set_tight_before_a_text_are_each_given_their_own_ink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Measured on a development scan ("⌴⌀15"): the search window before the text cut through the
    # counterbore, the cut piece joined the diameter's region, and the counterbore's own region
    # was then cut through it, so its ink touched the edge and was cleared: no reader saw any.
    # Proportions as measured there, in ems of the text: the counterbore 0.93 wide, the diameter
    # 0.71, 0.23 between them and 0.24 before the text.
    plane = (1.0, 0.0, 0.0, 1.0)
    paths = symbol_paths("⌴", 97.45, 308.5, plane) + symbol_paths("⌀", 113.15, 308.5, plane)
    document = pdfium.PdfDocument(paths_pdf(paths, 600.0, 500.0))
    page = document[0]
    add_text(document, page, {"text": "15", "x": 122.0, "y": 304.0, "size": 15.0})
    page.gen_content()
    vector = saved(document)
    scan = sheet_pdf.image_pdf(boxes.render(pdfium.PdfDocument(vector)[0]))
    objects = characters.read(vector)[0]["objects"]
    found_drawn: list[drawn_page.Drawn] = [{"page": 1, "objects": objects, "unread": []}]
    given: list[tuple[Any, int]] = []
    original = drawn_symbols.scan_read

    def spy(rendered: Any, box: Any, basis: Any, number: int, view: Any) -> Any:
        region = raster_cells.cleared(drawn_symbols.ink(rendered, box, basis, []))
        given.append((box, int(region.sum())))
        return original(rendered, box, basis, number, view)

    def diameter(region: Any, templates: Any = None) -> symbols.Reading:
        return {"character": "⌀", "score": 0.1, "margin": 0.2, "ranked": [("⌀", 0.1)]}

    monkeypatch.setattr(drawn_symbols, "scan_read", spy)
    monkeypatch.setattr(symbols, "read", diameter)
    monkeypatch.setattr(symbol_net, "read", lambda region: "⌀")
    checklist.from_pages(scan, characters.read(scan), found_drawn, INDEX, CATALOGUE)
    (first, _), (second, ink) = given[:2]
    assert first[0] > 105.3  # the diameter's region stops short of the counterbore's ink
    assert ink > 0 and second[0] < 90.4 and second[2] > 104.5  # the counterbore whole


@needs_classifier
def test_on_a_scan_a_dimension_symbol_drawn_before_a_text_is_read_from_its_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A scan has no line work to read a symbol from: the ink just before a text is
    # read by the pixel reader and by the trained classifier, and a symbol both name joins the
    # text. The pixel reader stands in here, naming ⌀, so the test is of the step and of the
    # classifier: on a clean scan the real pixel reader names this ⌀ with a margin of about
    # 0.065, which agreement does not ask for.
    plane = (1.0, 0.0, 0.0, 1.0)
    document = pdfium.PdfDocument(paths_pdf(symbol_paths("⌀", 115.0, 308.5, plane), 600.0, 500.0))
    page = document[0]
    add_text(document, page, {"text": "6.6 THRU", "x": 122.0, "y": 305.0, "size": 10.0})
    page.gen_content()
    vector = saved(document)
    scan = sheet_pdf.image_pdf(boxes.render(pdfium.PdfDocument(vector)[0]))
    objects = characters.read(vector)[0]["objects"]
    found_drawn: list[drawn_page.Drawn] = [{"page": 1, "objects": objects, "unread": []}]
    shown: list[int] = []

    def confident(region: Any, templates: Any = None) -> symbols.Reading:
        shown.append(int(region.sum()))
        return {"character": "⌀", "score": 0.1, "margin": 0.2, "ranked": [("⌀", 0.1)]}

    monkeypatch.setattr(symbols, "read", confident)
    found = checklist.from_pages(scan, characters.read(scan), found_drawn, INDEX, CATALOGUE)
    assert shown and all(count > 0 for count in shown)
    assert "⌀" in [r["kept"] for r in found["symbols"]]
    assert "⌀6.6 THRU" in [entry["text"] for entry in found["lists"]["items"]]
