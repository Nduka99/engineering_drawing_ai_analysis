"""A dimension symbol drawn inside a drawn line's box is set into both readings at its place
before they are compared: only where both symbol readers read it, only where it leads a value,
and only when each reading can be placed by its characters."""

from typing import Any

import pypdfium2 as pdfium
import pytest

from drawing_reader import boxes, drafting, drawn_page, drawn_text, limits, symbol_slots
from pdf_pages import Drawn, add_white_box, paths_pdf, saved

HEIGHT = 200.0  # points: the test page's height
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
BASELINE = 100.0


def glyph(left: float, width: float = 4.0, high: float = 7.0) -> Drawn:
    """A character set as a filled outline: a rectangle standing on the baseline."""
    corners = [(left, BASELINE), (left + width, BASELINE), (left + width, BASELINE + high)]
    return {"points": corners + [(left, BASELINE + high)], "closed": True, "fill": True}


def symbol(character: str, cx: float) -> list[Drawn]:
    paths: list[Drawn] = []
    for mark in drafting.symbol_marks(character, cx, BASELINE + 3.5, 3.5, STYLE):
        paths.append({"points": mark["points"], "fill": mark["fill"], "stroke": not mark["fill"]})
    return paths


# "11↧6.4": two digits, the depth symbol drawn as lines, then "6", "." and "4".
DEPTH_LINE = [glyph(100), glyph(106)] + symbol("↧", 115.0) + [glyph(121), glyph(127, 1.5, 1.5)]
DEPTH_LINE += [glyph(130)]


def page_of(paths: list[Drawn], cover: tuple[float, float, float, float] | None = None) -> Any:
    document = pdfium.PdfDocument(paths_pdf(paths, 300.0, HEIGHT))
    if cover is not None:
        page = document[0]
        add_white_box(page, cover)
        page.gen_content()
        document = pdfium.PdfDocument(saved(document))
    return document


def ink_of(document: Any) -> symbol_slots.Ink:
    page = document[0]
    return symbol_slots.page_ink(page, boxes.render(page), 1)


def box_px(left: float, bottom: float, right: float, top: float) -> Any:
    """A line's box in image pixels (y down), its first side along the top, left to right."""
    k = boxes.DPI / 72
    x0, x1 = left * k, right * k
    y0, y1 = (HEIGHT - top) * k, (HEIGHT - bottom) * k
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def line(first: str, second: str, way: int | None, box: Any = None) -> drawn_text.Line:
    return {
        "box": box or box_px(97.0, 97.0, 137.0, 110.0),
        "turns": [0, 2],
        "first": [first, ""],
        "unsteered": [first, ""],
        "candidates": [[], []],
        "confidence": [0.9, 0.5],
        "second": [second, None],
        "way": way,
    }


def settled(read: drawn_text.Line, paths: list[Drawn], cover: Any = None) -> drawn_text.Line:
    return drawn_page.with_symbols(read, ink_of(page_of(paths, cover)), HEIGHT)


def test_a_reading_is_placed_by_its_characters_or_not_at_all() -> None:
    symbols = {2: "↧"}
    assert symbol_slots.set_into("11,6.4", symbols, 6) == "11↧6.4"
    assert symbol_slots.set_into("11 6.4", symbols, 6) == "11 ↧6.4"
    assert symbol_slots.set_into("11,,6.4", symbols, 6) is None
    assert symbol_slots.set_into("116", symbols, 6) is None
    assert symbol_slots.set_into("4× 11 THRU", {2: "⌀"}, 9) == "4× ⌀11 THRU"
    assert symbol_slots.set_into("11", {2: "↧"}, 3) is None  # a last symbol leads nothing
    assert symbol_slots.leads_values("⌴⌀11", {0: "⌴", 1: "⌀"})
    assert symbol_slots.leads_values("⌀.5", {0: "⌀"})
    assert not symbol_slots.leads_values("⌵A", {0: "⌵"})


def test_characters_whose_parts_overlap_along_the_line_are_one_column() -> None:
    colon: list[Drawn] = [glyph(100, 1.5, 1.5), glyph(100, 1.5, 1.5)]
    colon[1]["points"] = [(x, y + 4.0) for x, y in colon[1]["points"]]
    paths = [glyph(95)] + colon + [glyph(104)] + symbol("↧", 112.0)
    found = symbol_slots.columns(ink_of(page_of(paths))["subpaths"])
    assert len(found) == 4  # "1", ":", "5", and the depth symbol's stem, bar and head as one


def test_a_symbol_read_as_a_character_is_set_in_its_place() -> None:
    kept = settled(line("11,6.4", "11,6.4", 0), DEPTH_LINE)
    assert drawn_text.text_of(kept) == "11↧6.4"
    assert kept["first"] == ["11,6.4", ""]  # the readings themselves stay as read


def test_a_line_the_readers_disagreed_on_only_at_the_symbol_is_kept_with_it() -> None:
    kept = settled(line("11,6.4", "11 6.4", None), DEPTH_LINE)
    assert kept["way"] == 0
    assert drawn_text.text_of(kept) == "11↧6.4"  # the first reader's, the symbol set


def test_readings_that_still_disagree_elsewhere_stay_unread() -> None:
    assert settled(line("11,6.4", "17 6.4", None), DEPTH_LINE)["way"] is None


def test_without_a_symbol_drawn_nothing_is_set_and_a_disagreement_stays() -> None:
    no_symbol = [p for p in DEPTH_LINE if p.get("fill", False) and len(p["points"]) == 4]
    assert settled(line("11,6.4", "11 6.4", None), no_symbol)["way"] is None
    kept = settled(line("11,6.4", "11,6.4", 0), no_symbol)
    assert "with_symbols" not in kept and drawn_text.text_of(kept) == "11,6.4"


def test_a_symbol_only_the_line_work_reader_reads_is_not_set() -> None:
    # A white box over the symbol, reaching past the line's box (so it is no column): the line
    # work is still there, but the page shows no ink, so the pixel reader cannot agree.
    hidden = settled(line("11,6.4", "11 6.4", None), DEPTH_LINE, (112.0, 90.0, 118.0, 115.0))
    assert hidden["way"] is None


def test_a_symbol_that_leads_no_value_is_not_set() -> None:
    letters = [glyph(100), glyph(106)] + symbol("⌵", 115.0) + [glyph(121)]
    kept = settled(line("11VA", "11VA", 0), letters)
    assert drawn_text.text_of(kept) == "11VA"


def test_a_reading_of_another_length_is_not_placed() -> None:
    kept = settled(line("11,,6.4", "11,,6.4", 0), DEPTH_LINE)
    assert drawn_text.text_of(kept) == "11,,6.4"


def test_a_page_with_more_symbol_regions_than_the_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(limits, "MAX_SYMBOL_REGIONS", 0)
    with pytest.raises(limits.Refused):
        settled(line("11,6.4", "11,6.4", 0), DEPTH_LINE)
