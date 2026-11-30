"""Three drawn-text rules: two readings agree whatever the case of their words, a line read alike
in each way up as different writings takes the drafting convention's way, and a kept reading
starting with a dash is replaced by its reading on the page without stroked lines."""

from typing import Any

import numpy as np
import pytest

from drawing_reader import drawn_page, drawn_text
from drawing_reader.matcher import same

WIDE = [(0.0, 0.0), (40.0, 0.0), (40.0, 10.0), (0.0, 10.0)]  # pixels: first side left to right


def line(first: list[str], second: list[str | None], way: int | None, box: Any = WIDE) -> Any:
    return {
        "box": box,
        "turns": [0, 2],
        "first": first,
        "unsteered": first,
        "candidates": [[], []],
        "confidence": [0.9, 0.8],
        "second": second,
        "way": way,
    }


def test_words_agree_in_any_case_and_values_keep_theirs() -> None:
    assert not same("DWG No. 9157935", "DWG NO. 9157935")  # the matcher keeps case
    assert drawn_text.agreed("DWG No. 9157935", "DWG NO. 9157935")
    assert not drawn_text.agreed("⌀20 H7", "⌀20 h7")
    assert not drawn_text.agreed("B", "b")


# NIST SP 811 Table 5's prefix symbols (with none), on the units drawings print, and the inch.
PREFIXES = ["", "Y", "Z", "E", "P", "T", "G", "M", "k", "h", "da", "d", "c", "m", "µ", "n", "p"]
PREFIXES += ["f", "a", "z", "y"]
UNITS = ["m", "g", "s", "N", "Pa", "J", "W", "V", "A", "Hz"]


def test_a_unit_after_a_number_agrees_only_in_its_own_case() -> None:
    # SP 811 6.1.2 and 6.2.2: unit and prefix symbols keep their case (M mega, m milli); 7.2:
    # the unit follows the number, a space between.
    symbols = [prefix + unit for prefix in PREFIXES for unit in UNITS] + ["in", "µin"]
    for symbol in symbols:
        assert drawn_text.agreed(f"3 {symbol}", f"3 {symbol}"), symbol
        swapped = symbol[0].swapcase() + symbol[1:]
        assert not drawn_text.agreed(f"3 {swapped}", f"3 {symbol}"), symbol
    assert not drawn_text.agreed("IN 3 mM CHARACTERS", "IN 3 mm CHARACTERS")
    # A word after a number keeps its case too: the cost of the rule.
    assert not drawn_text.agreed("2 places", "2 PLACES")


def test_a_decimal_placeholder_agrees_only_with_its_point_as_written() -> None:
    for placeholder in [".X", ".XX", ".XXX", ".XXXX", "X.XX", "0.XX"]:
        row = f"{placeholder} ±.01"
        assert drawn_text.agreed(row, row), placeholder
        assert not drawn_text.agreed(row.replace(".", "", 1), row), placeholder
        assert not drawn_text.agreed(row.lower(), row), placeholder


def test_only_a_regular_case_is_folded() -> None:
    assert drawn_text.agreed("dwg no. 9157935", "DWG NO. 9157935")
    assert drawn_text.agreed("Drawing", "DRAWING")
    for irregular in ["DRAWiNG", "isSUE", "APprovaL", "DwG"]:
        assert not drawn_text.agreed(irregular, irregular.upper()), irregular


def test_a_line_read_alike_each_way_as_different_writings_takes_the_drafting_way() -> None:
    ambiguous = line(["90", "06"], ["90", "06"], None)
    assert drawn_page.settled(ambiguous, 0)["way"] == 0  # turn 0 reads left to right
    assert drawn_page.settled(ambiguous, 180)["way"] == 1  # the page is displayed turned
    disagreeing = line(["90", "06"], ["90", "60"], None)
    assert drawn_page.settled(disagreeing, 0)["way"] is None
    square = line(["90", "06"], ["90", "06"], None, [(0.0, 0.0), (10, 0), (10, 9), (0, 9)])
    assert drawn_page.settled(square, 0)["way"] is None


def test_a_dashed_reading_is_replaced_only_by_a_kept_reading_again_inside_it() -> None:
    dashed = line(["-.625 ±.010", ""], ["-.625 ±.010", None], 0)
    plain = line([".625 ±.010", ""], [".625 ±.010", None], 0)
    inside = line([".625 ±.010", ""], [".625 ±.010", None], 0, [(5, 2), (35, 2), (35, 8), (5, 8)])
    assert drawn_page.dashed(dashed) and not drawn_page.dashed(plain)

    def passes(first: Any, again: list[Any]) -> Any:
        grey = np.zeros((10, 10))
        return {"first": [first], "grey": grey, "again": again, "bare": grey, "rotation": 0}

    assert drawn_page.first_shipped(passes(dashed, [inside])) == [False]
    assert drawn_page.first_shipped(passes(dashed, [])) == [True]
    assert drawn_page.first_shipped(passes(plain, [inside])) == [True]


def test_the_projection_method_is_a_requirement_and_a_mention_of_it_is_not() -> None:
    from drawing_reader import checklist
    from pdf_pages import Placed, text_pdf

    texts = ["FIRST ANGLE PROJECTION", "VIEWS SHOWN IN PROJECTION AS DRAWN"]
    placed: list[Placed] = [
        {"text": t, "x": 20.0, "y": 250.0 - 40 * i} for i, t in enumerate(texts)
    ]
    catalogue: dict[str, Any] = {"eccn_headings": [], "uk_dual_use_entries": []}
    found = checklist.read(text_pdf(placed), {"airbus": {}, "jsc": {}}, catalogue)
    where = {e["text"]: (name, e["kind"]) for name, es in found["lists"].items() for e in es}
    assert where["FIRST ANGLE PROJECTION"] == ("items", "projection")
    assert where["VIEWS SHOWN IN PROJECTION AS DRAWN"][0] != "items"


def test_a_hole_callouts_pieces_on_one_line_join_and_other_dimensions_do_not() -> None:
    from drawing_reader import structure

    def dimension(text: str, left: float, right: float, bottom: float = 474.0) -> Any:
        box = (left, bottom, right, bottom + 10.0)
        return {
            "kind": "dimension",
            "field": "",
            "text": text,
            "page": 1,
            "box": box,
            "basic": False,
            "parts": structure.parts_of(text),
        }

    pieces = [
        dimension("2×", 77, 90),
        dimension("⌀ 6.6", 96, 121),
        dimension("⌴ ⌀ 11 ↧ 6.4", 128, 187),
    ]
    (callout,) = structure.joined_callouts(pieces)
    assert callout["text"] == "2× ⌀ 6.6 ⌴ ⌀ 11 ↧ 6.4" and callout["parts"]["count"] == "2"
    ordinary = [dimension("25", 77, 90), dimension("40", 96, 110)]
    assert [i["text"] for i in structure.joined_callouts(ordinary)] == ["25", "40"]
    apart = [dimension("2×", 77, 90), dimension("⌀ 6.6", 96, 121, bottom=440.0)]
    assert len(structure.joined_callouts(apart)) == 2


# ---- one character read in its turn most nearly left to right -------------------------------

STANDING = [(50.0, 0.0), (58.0, 0.0), (58.0, 12.0), (50.0, 12.0)]  # a letter's box on end
SQUARE = [(50.0, 0.0), (60.0, 0.0), (60.0, 10.0), (50.0, 10.0)]
LOADED: Any = (None, None, [])


def lone(lines: list[Any], rotation: int = 0) -> list[Any]:
    return drawn_page.lone_characters(lines, np.zeros((1, 1)), LOADED, str, None, rotation)


def never_read(*_args: object) -> Any:
    raise AssertionError("no line is read again")


def test_a_letter_read_a_quarter_turn_round_is_read_again_left_to_right(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sideways = {**line(["m", "w"], ["m", "w"], 0, STANDING), "turns": [1, 3]}
    asked: list[Any] = []

    def reread(boxes: Any, *args: Any) -> Any:
        asked.append(args[-1])
        return [{**line(["E", "Ǝ"], ["E", None], None, boxes[0]), "turns": [0, 2]}]

    monkeypatch.setattr(drawn_text, "lines", reread)
    (found,) = lone([sideways])
    assert asked == [(0, 2)]
    assert found["way"] == 0 and drawn_text.text_of(found) == "E"
    assert drawn_page.upright_turn(found, 0) == 0


def test_a_lone_digit_alike_both_ways_is_read_left_to_right(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(drawn_text, "lines", never_read)
    (nine,) = lone([line(["9", "6"], ["9", "6"], None, SQUARE)])
    assert nine["way"] == 0 and drawn_text.text_of(nine) == "9"
    (turned,) = lone([line(["9", "6"], ["9", "6"], None, SQUARE)], rotation=180)
    assert drawn_text.text_of(turned) == "6"  # the page is displayed turned half round
    (disagreeing,) = lone([line(["B", "8"], ["8", "8"], 1, SQUARE)])
    assert disagreeing["way"] is None  # kept the other way up before, by confidence alone
    words = line(["NOTE", "ƎTON"], ["NOTE", None], 0)
    assert lone([words]) == [words]
