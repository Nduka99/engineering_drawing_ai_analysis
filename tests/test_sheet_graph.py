"""The sheet graph: links from drafting rules and line work, findings when a rule finds no other
end, roles only where a link decides, and text never changed. Each attack test passes only when
the attack fails."""

import math
from typing import Any

import pypdfium2 as pdfium
import pytest

from drawing_reader import characters, checklist, limits, sheet_graph, structure
from drawing_reader.elements import page_elements
from pdf_pages import Drawn, Placed, add_text, paths_pdf, saved

INDEX: dict[str, Any] = {"airbus": {}, "jsc": {}}
CATALOGUE: dict[str, Any] = {"eccn_headings": [], "uk_dual_use_entries": []}


def rectangle(left: float, bottom: float, right: float, top: float) -> Drawn:
    corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
    return {"points": corners, "closed": True}


def polygon(points: list[tuple[float, float]]) -> Drawn:
    return {"points": points, "closed": True}


def sheet(paths: list[Drawn], texts: list[Placed]) -> bytes:
    """A 600 x 500 point page with the paths and the texts. No border: with nothing inside it,
    a border would be one cell holding every text."""
    document = pdfium.PdfDocument(paths_pdf(paths, 600.0, 500.0))
    page = document[0]
    for placed in texts:
        add_text(document, page, placed)
    page.gen_content()
    return saved(document)


def frame(left: float, bottom: float, cells: list[str]) -> tuple[list[Drawn], list[Placed]]:
    """A frame row: an empty symbol cell (its symbol drawn as lines), then a cell per entry."""
    paths = [rectangle(left, bottom, left + 20, bottom + 20)]
    texts: list[Placed] = []
    x = left + 20
    for cell in cells:
        width = 40.0 if cell[0].isdigit() or cell[0] in "⌀." else 20.0
        paths.append(rectangle(x, bottom, x + width, bottom + 20))
        texts.append({"text": cell, "x": x + 4, "y": bottom + 5})
        x += width
    return paths, texts


def datum_feature(letter: str, left: float, bottom: float) -> tuple[list[Drawn], list[Placed]]:
    return [rectangle(left, bottom, left + 20, bottom + 20)], [
        {"text": letter, "x": left + 5, "y": bottom + 5}
    ]


def read(paths: list[Drawn], texts: list[Placed]) -> checklist.Checklist:
    return checklist.read(sheet(paths, texts), INDEX, CATALOGUE)


def where(found: checklist.Checklist) -> list[tuple[str, str, str]]:
    return sorted((name, e["kind"], e["text"]) for name, es in found["lists"].items() for e in es)


def links(found: checklist.Checklist) -> list[tuple[str, str, str]]:
    return sorted((k["kind"], k["source"]["text"], k["target"]["text"]) for k in found["links"])


def test_a_frames_datum_letters_link_to_the_datum_features_with_their_letters() -> None:
    paths, texts = frame(100, 300, ["0.1", "A", "B"])
    for letter, bottom in (("A", 100.0), ("B", 150.0)):
        more_paths, more_texts = datum_feature(letter, 400, bottom)
        paths += more_paths
        texts += more_texts
    found = read(paths, texts)
    assert links(found) == [("datum", "A", "A"), ("datum", "B", "B")]
    items = [(e["kind"], e["text"]) for e in found["lists"]["items"]]
    assert sorted(items) == [("datum feature", "A"), ("datum feature", "B")]
    assert found["sheet"]["findings"] == []


def test_a_symbol_drawn_with_crossing_lines_keeps_its_compartment() -> None:
    """A position symbol's cross meets inside the first compartment, so the cell finder does not
    give it as a cell; the frame must still read with its symbol compartment first."""
    paths, texts = frame(100, 300, ["0.1", "A"])
    paths += [
        {"points": [(104.0, 310.0), (116.0, 310.0)]},  # the cross, centred in the symbol cell
        {"points": [(110.0, 304.0), (110.0, 316.0)]},
    ]
    more_paths, more_texts = datum_feature("A", 400, 100)
    found = read(paths + more_paths, texts + more_texts)
    assert links(found) == [("datum", "A", "A")]


def test_a_cited_datum_with_no_datum_feature_is_a_finding_and_a_free_letter_is_none() -> None:
    """Attack: the letter A printed on the sheet, but in no box, cannot stand in for datum A's
    feature; nor can a note naming it."""
    paths, texts = frame(100, 300, ["0.1", "A"])
    texts += [
        {"text": "A", "x": 400.0, "y": 100.0},
        {"text": "DATUM A IS THE BOTTOM FACE", "x": 50.0, "y": 50.0},
    ]
    found = read(paths, texts)
    assert links(found) == []
    assert found["sheet"]["findings"] == [
        "Datum A, cited in a frame on page 1, has no datum feature on the drawing."
    ]
    assert ("waits", "waits", "A") in where(found)


def test_a_revision_rows_date_is_no_tolerance_value() -> None:
    """Approvers' initials after a date in a ruled row are no datum reference."""
    paths = [rectangle(100, 300, 120, 320), rectangle(120, 300, 200, 320)]
    paths.append(rectangle(200, 300, 230, 320))
    texts: list[Placed] = [
        {"text": "E", "x": 105.0, "y": 305.0},
        {"text": "26-01-15", "x": 125.0, "y": 305.0},
        {"text": "EL", "x": 205.0, "y": 305.0},
    ]
    found = read(paths, texts)
    assert links(found) == []
    assert found["sheet"]["findings"] == []


def test_a_frame_reads_by_its_compartments_as_iso_1101_orders_them() -> None:
    assert sheet_graph.frame_of(["", "0.1", "A", "B"]) == {
        "characteristic": None,
        "value": 1,
        "datum": [2, 3],
    }
    assert sheet_graph.frame_of(["⏥", "0.1"]) == {"characteristic": 0, "value": 1, "datum": []}
    assert sheet_graph.frame_of(["", "", "Ø.023P.150", "D", "B", "C"]) == {
        "characteristic": None,
        "value": 2,
        "datum": [3, 4, 5],
    }
    assert sheet_graph.frame_of(["E", "26-01-15", "EL"]) is None  # a revision row
    assert sheet_graph.frame_of(["", "26-01-15", "EL"]) is None  # a date is no tolerance value
    assert sheet_graph.frame_of(["", "1:2", "A"]) is None  # nor is a scale
    assert sheet_graph.frame_of(["2", "A"]) is None  # a table row: no symbol compartment
    assert sheet_graph.frame_of(["SCALE", "2", "A"]) is None  # a word before the value


def test_iso_1101s_datum_rule_is_checked_where_the_characteristic_is_a_character() -> None:
    cell: sheet_graph.End = {"text": "", "page": 1, "box": (0.0, 0.0, 1.0, 1.0)}
    marks: sheet_graph.Marks = {
        "references": [],
        "features": {},
        "frames": [("⏥", ["A"], cell), ("⊥", [], cell), ("⌖", [], cell)],
        "crosses": [],
        "labels": {},
        "field_flags": [],
        "list_flags": [],
        "notes": {},
        "tolerances": [],
        "composites": [],
        "symbols": [],
    }
    assert sheet_graph.linked(marks)["findings"] == [
        "A flatness frame on page 1 cites datum A; ISO 1101 gives this characteristic no datum.",
        "A perpendicularity frame on page 1 cites no datum; ISO 1101 needs one for this "
        "characteristic.",
    ]


def test_a_cross_reference_links_to_its_view_and_both_become_sheet_text() -> None:
    texts: list[Placed] = [
        {"text": "SEE DETAIL D", "x": 100.0, "y": 300.0},
        {"text": "DETAIL D", "x": 400.0, "y": 100.0},
        {"text": "SEE DETAIL K", "x": 100.0, "y": 200.0},
    ]
    found = read([], texts)
    assert links(found) == [("view", "SEE DETAIL D", "DETAIL D")]
    assert ("sheet_text", "cross-reference", "SEE DETAIL D") in where(found)
    assert ("sheet_text", "view label", "DETAIL D") in where(found)
    assert ("to_classify", "for role", "SEE DETAIL K") in where(found)
    assert found["sheet"]["findings"] == [
        '"SEE DETAIL K" on page 1 points to no view K on the drawing.'
    ]


@pytest.mark.parametrize("alternate", [False, True], ids=["first-placement", "second-placement"])
@pytest.mark.parametrize(
    ("reference", "captions", "target"),
    [
        ("REFER TO DETAIL R", ("R (3 : 2)",), "R (3 : 2)"),
        ("REFER TO SECTION MN-MN", ("SECTION MN-MN SCALE 1:2",), "SECTION MN-MN SCALE 1:2"),
        ("SEE DETAIL P", ("DETAIL P SCALE .500",), "DETAIL P SCALE .500"),
        ("SEE VIEW T", ("VIEW T",), "VIEW T"),
        ("SEE VIEW V", ("DETAIL V",), None),
        ("SEE DETAIL W", ("DETAIL W", "W (2:1)"), None),
        ("SEE DETAIL C", ("DETAIL C", "VIEW C"), None),
        ("SEE SECTION E-F", ("SECTION E-G",), None),
        ("SEE DETAIL G", ("DETAIL G SHALL BE DEBURRED",), None),
        ("SEE VIEW H", ("MACHINED FACE",), None),
    ],
)
def test_view_identity_uses_the_full_printed_identifier_and_unique_caption(
    alternate: bool, reference: str, captions: tuple[str, ...], target: str | None
) -> None:
    source_x, source_y = (310.0, 125.0) if alternate else (85.0, 380.0)
    target_x, target_y = (45.0, 415.0) if alternate else (325.0, 140.0)
    texts: list[Placed] = [{"text": reference, "x": source_x, "y": source_y}]
    for index, caption in enumerate(captions):
        texts.append(
            {"text": caption, "x": target_x, "y": target_y - 45.0 * index, "size": 10 + index}
        )
    found = read([], texts)
    if target is None:
        assert links(found) == []
        assert ("to_classify", "for role", reference) in where(found)
        assert len(found["sheet"]["findings"]) == 1
        return
    assert links(found) == [("view", reference, target)]
    link = found["links"][0]
    for end, x, y in ((link["source"], source_x, source_y), (link["target"], target_x, target_y)):
        assert end["page"] == 1
        left, bottom, right, top = end["box"]
        assert x - 1 < left < x + 2 < right
        assert y - 4 < bottom < y + 3 < top
    assert not found["sheet"]["findings"]
    assert ("sheet_text", "cross-reference", reference) in where(found)
    assert ("sheet_text", "view label", target) in where(found)


@pytest.mark.parametrize("duplicate", [False, True], ids=["unique", "duplicate-on-other-page"])
def test_view_identity_applies_to_the_whole_drawing(duplicate: bool) -> None:
    first: list[Placed] = [{"text": "SEE VIEW AA", "x": 60.0, "y": 320.0}]
    if duplicate:
        first.append({"text": "VIEW AA", "x": 370.0, "y": 180.0})
    second: list[Placed] = [{"text": "VIEW AA SCALE 1:2", "x": 325.0, "y": 170.0}]
    document = pdfium.PdfDocument.new()
    document.import_pages(pdfium.PdfDocument(sheet([], first)))
    document.import_pages(pdfium.PdfDocument(sheet([], second)))
    found = checklist.read(saved(document), INDEX, CATALOGUE)
    if duplicate:
        assert links(found) == []
        assert found["sheet"]["findings"] == ["The letter AA names 2 views."]
        assert ("to_classify", "for role", "SEE VIEW AA") in where(found)
        return
    assert links(found) == [("view", "SEE VIEW AA", "VIEW AA SCALE 1:2")]
    link = found["links"][0]
    assert link["source"]["page"] == 1
    assert link["target"]["page"] == 2


def triangle(cx: float, cy: float) -> Drawn:
    return polygon([(cx - 10, cy - 7), (cx + 10, cy - 7), (cx, cy + 12)])


def circle(cx: float, cy: float) -> Drawn:
    return polygon([(cx + 10 * math.cos(a / 4), cy + 10 * math.sin(a / 4)) for a in range(25)])


def test_a_flag_links_its_note_and_its_callout_and_a_balloon_is_no_flag() -> None:
    texts: list[Placed] = [
        {"text": "NOTES:", "x": 50.0, "y": 230.0},
        {"text": "1.", "x": 50.0, "y": 200.0},
        {"text": "BREAK SHARP EDGES", "x": 66.0, "y": 200.0},
        {"text": "2.", "x": 50.0, "y": 170.0},
        {"text": "NO BURRS ON THIS FEATURE", "x": 66.0, "y": 170.0},
        {"text": "25 ±0.1", "x": 300.0, "y": 400.0, "size": 10.0},
        {"text": "2", "x": 345.0, "y": 400.0, "size": 8.0},
        {"text": "7", "x": 485.0, "y": 300.0, "size": 8.0},
    ]
    paths = [triangle(347.0, 403.0), circle(487.0, 303.0)]
    found = read(paths, texts)
    assert links(found) == [
        ("flag callout", "2", "25 ±0.1"),
        ("flag note", "2", "NO BURRS ON THIS FEATURE"),
    ]
    assert ("sheet_text", "flag", "2") in where(found)
    assert found["sheet"]["findings"] == []


def test_a_flag_with_no_note_is_a_finding() -> None:
    texts: list[Placed] = [
        {"text": "25 ±0.1", "x": 300.0, "y": 400.0, "size": 10.0},
        {"text": "4", "x": 365.0, "y": 400.0, "size": 8.0},
    ]
    found = read([triangle(367.0, 403.0)], texts)
    assert links(found) == []
    assert found["sheet"]["findings"] == ["Flag 4 on page 1 refers to no note 4."]


def test_links_never_change_an_entrys_text(monkeypatch: pytest.MonkeyPatch) -> None:
    paths, texts = frame(100, 300, ["0.1", "A"])
    more_paths, more_texts = datum_feature("A", 400, 100)
    texts.append({"text": "SEE DETAIL D", "x": 100.0, "y": 200.0})
    texts.append({"text": "DETAIL D", "x": 400.0, "y": 250.0})
    data = sheet(paths + more_paths, texts + more_texts)
    linked = checklist.read(data, INDEX, CATALOGUE)
    empty: sheet_graph.Graph = {
        "links": [],
        "findings": [],
        "roles": [],
        "tolerances": [],
        "symbols": [],
    }
    monkeypatch.setattr(sheet_graph, "read", lambda *args: empty)
    unlinked = checklist.read(data, INDEX, CATALOGUE)
    assert linked["links"] and not unlinked["links"]

    def texts_of(found: checklist.Checklist) -> list[tuple[str, int, Any]]:
        return sorted(
            (e["text"], e["page"], e["box"]) for es in found["lists"].values() for e in es
        )

    assert texts_of(linked) == texts_of(unlinked)


def test_the_graphs_work_counts_toward_the_pages_framing_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, texts = frame(100, 300, ["0.1", "A", "B", "C"])
    data = sheet(paths, texts)
    pages = characters.read(data)
    elements = [e for page in pages for e in page_elements(page)]
    items = structure.read(data, elements)
    chars = {page["number"]: page["chars"] for page in pages}
    assert sheet_graph.read(data, elements, chars, items)["findings"]  # A, B, C have no feature
    # The work finding the frames takes alone, with the graph's own counting switched off.
    seen: list[int] = []
    check = limits.check_framing

    def watched(work: int, number: int) -> None:
        seen.append(work)
        check(work, number)

    monkeypatch.setattr(limits, "check_framing", watched)
    monkeypatch.setattr(sheet_graph, "count", lambda page, work: None)
    sheet_graph.read(data, elements, chars, items)
    framing_alone = max(seen)
    monkeypatch.undo()
    # At exactly that limit, finding the frames passes; the graph's own work must refuse it.
    monkeypatch.setattr(limits, "MAX_FRAMING_WORK", framing_alone)
    with pytest.raises(limits.Refused):
        sheet_graph.read(data, elements, chars, items)


def test_a_scans_text_size_is_its_letters_not_its_specks() -> None:
    def text(content: str, size: float) -> Any:
        return {"text": content, "size": size, "visible": True}

    # Specks read as one character outnumber the lines, as on a noisy scan: a median over texts
    # falls to a speck's size, and the line finder would take every stroke for a line.
    specks = [text(".", 2.0) for _ in range(20)]
    lines = [text("ALL HOLES THRU UNLESS", 10.0) for _ in range(3)]
    sizes = sorted(t["size"] for t in specks + lines)
    assert sizes[len(sizes) // 2] == 2.0
    assert sheet_graph.letters_size(specks + lines) == 10.0
    assert sheet_graph.letters_size([]) is None


def test_a_scans_row_of_cells_ends_where_two_specks_lie_at_each_others_side() -> None:
    # Measured on a scanned NIST CTC 01 page: two cells 1.62 pt wide, one above the other, each
    # within the touch distance of the other's right side, after a cell of a row.
    start = (270.54, 421.38, 273.96, 423.72)
    lower = (273.96, 421.38, 275.58, 423.72)
    upper = (273.96, 423.72, 275.58, 425.16)
    rows = sheet_graph.scan_rows([start, lower, upper])
    assert rows == [[start, lower, upper]]
    for row in rows:
        assert len(row) == len(set(row))
