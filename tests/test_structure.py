"""Numbered notes and dimensions kinded in code: a notes column with a heading, a flag's bare
number, a gap and an indented continuation; a joined number; dimensions outside cells, in a lone
box and in a group of cells; a dimension's numbers where its notation puts them; parts kept as
printed; thread callouts; and pages judged as displayed."""

import pytest

from drawing_reader import drawn, structure
from drawing_reader.elements import Element


def no_frames() -> drawn.Frames:
    return {"page": 1, "segments": [], "outlines": [], "cells": {}, "work": 0}


def element(
    text: str,
    left: float,
    top: float,
    size: float = 10.0,
    width: float = 150.0,
    callout: bool = False,
) -> Element:
    box = (left, top - size, left + width, top)
    return {"page": 1, "text": text, "box": box, "size": size, "callout": callout}


NOTES = [
    element("NOTES:", 50, 520, width=40),
    element("1.", 50, 500, width=10),
    element("BREAK ALL SHARP EDGES.", 70, 500),
    element("2.", 50, 480, width=10),
    element("RESTRAIN THE PART AS FOLLOWS.", 70, 480),
    element("PLACE DATUM A ON ITS SIMULATOR.", 84, 465),  # hangs 1.4 em right
    element("3", 52, 445, size=7.0, width=5),  # a flag's number: bare, in smaller type
    element("INSPECT THIS FEATURE.", 70, 445),
    element("5.", 50, 425, width=10),  # number 4 is not seen: a gap
    element("UNITS: INCHES", 70, 425),
]


def kinds(items: list[structure.Item], kind: str) -> list[str]:
    return [i["text"] for i in items if i["kind"] == kind]


def test_a_notes_column_with_heading_flag_gap_and_continuation() -> None:
    items = structure.page_items(1, [], no_frames(), NOTES)
    assert kinds(items, "note") == [
        "BREAK ALL SHARP EDGES.",
        "RESTRAIN THE PART AS FOLLOWS. PLACE DATUM A ON ITS SIMULATOR.",
        "INSPECT THIS FEATURE.",
        "UNITS: INCHES",
    ]
    assert kinds(items, "number") == ["1.", "2.", "3", "5."]
    assert kinds(items, "heading") == ["NOTES:"]
    assert len(items) == len(NOTES) - 1  # every element is one item; the continuation joined


def test_a_joined_number_is_removed_from_its_note() -> None:
    items = structure.page_items(1, [], no_frames(), [element("1. UNITS: INCHES", 50, 500)])
    assert kinds(items, "note") == ["UNITS: INCHES"]


def test_numbers_with_no_column_are_not_notes() -> None:
    items = structure.page_items(
        1, [], no_frames(), [element("2.", 50, 500, width=10), element("A NOTE", 70, 500)]
    )
    assert kinds(items, "note") == []


BOX = (300.0, 300.0, 340.0, 320.0)
GROUP = [(400.0, 300.0, 440.0, 320.0), (440.0, 300.0, 480.0, 320.0)]


def test_dimensions_outside_cells_and_in_a_lone_box_but_not_in_a_group() -> None:
    outside = element("4× ⌀6.6 THRU", 100, 200, width=60)
    basic = element("175", 305, 315, width=20)
    in_group = element("⌀0.2", 405, 315, width=20)
    words = element("DO NOT SCALE", 100, 150, width=60)
    frames = no_frames()
    for left, bottom, right, top in [BOX, *GROUP]:
        corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
        for index, corner in enumerate(corners):
            frames["segments"].append((corner, corners[(index + 1) % 4]))
    items = structure.page_items(1, [BOX, *GROUP], frames, [outside, basic, in_group, words])
    by_text = {i["text"]: i for i in items}
    assert by_text["4× ⌀6.6 THRU"]["kind"] == "dimension" and not by_text["4× ⌀6.6 THRU"]["basic"]
    assert by_text["175"]["kind"] == "dimension" and by_text["175"]["basic"]
    assert by_text["⌀0.2"]["kind"] == "waits"
    assert by_text["DO NOT SCALE"]["kind"] == "for role"


@pytest.mark.parametrize(
    "text",
    [
        "⌀8 ↧ 15",  # a hole and its depth
        "4X ⌀10.5 THRU, ⌀20 SF",  # a count, a hole, a spotface
        ".03 X 45°",  # a chamfer
        "30°",
        "(2.50)",  # a reference dimension
        "SR 5",
        "S⌀ 20",
        "CR .25",
        ".500 MAX",
        "⌀20 H8",
        "R.012 - .022",  # limits
        "3X ⌀ .875 ±.020 ⟨ST⟩",  # a statistical tolerance
        "2X ⌀ .594 +.012/-.002",  # a stacked tolerance written on one line
        "⌴⌀ .438 ± .010",
    ],
)
def test_a_dimensions_numbers_stand_where_its_notation_puts_them(text: str) -> None:
    assert structure.anchored(text)


@pytest.mark.parametrize(
    "text",
    [
        "2 SURFACES F1.1 AND F1.2",  # numbers in identifiers
        "DETAIL E SCALE 2:1",  # a view label
        "D (2:1)",
        "1 OF 1",  # a sheet count
        "Ø.045 MAX A",  # a frame's cells: a datum letter after the value
        "PMI Complex Test Case 1 Includes Atomic Test Cases - 1, 2, 3",
        "Ra 1.6",
        "ISO 2768-m",
    ],
)
def test_text_whose_numbers_stand_elsewhere_is_no_dimension(text: str) -> None:
    assert not structure.anchored(text)


def test_a_view_label_is_never_a_dimension() -> None:
    items = structure.page_items(1, [], no_frames(), [element("DETAIL E SCALE 2:1", 100, 200)])
    assert [i["kind"] for i in items] == ["for role"]


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ("4× ⌀6.6 THRU", {"count": "4", "symbol": "⌀", "value": "6.6", "words": "THRU"}),
        ("⌀25 H7", {"symbol": "⌀", "value": "25", "fit": "H7"}),
        ("10 ±0.1", {"value": "10", "tolerance": "±0.1"}),
        (
            "2X Ø.594 +.012 -.002",
            {"count": "2", "symbol": "Ø", "value": ".594", "tolerance": "+.012 -.002"},
        ),
        ("4X R.12", {"count": "4", "symbol": "R", "value": ".12"}),
    ],
)
def test_parts_are_kept_as_printed(text: str, parts: dict[str, str]) -> None:
    assert structure.parts_of(text) == parts


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_turning_a_box_upright_and_back_gives_it_again(rotation: int) -> None:
    view = (rotation, (0.0, 0.0, 612.0, 792.0))
    box = (10.0, 20.0, 50.0, 30.0)
    assert drawn.unturned(drawn.turned(box, view), view) == box


def test_a_page_stored_turned_270_degrees_reads_upright() -> None:
    # Stored with /Rotate 270, the page's stored top-left corner shows at the bottom left.
    view = (270, (0.0, 0.0, 612.0, 792.0))
    assert drawn.turned((0.0, 782.0, 10.0, 792.0), view) == (0.0, 0.0, 10.0, 10.0)


def test_a_word_element_beside_a_callout_is_a_local_note_unless_a_group_cell_holds_it() -> None:
    under_frame = element("4 COPLANAR SURFACES", 100, 200, width=80, callout=True)
    heading = element("DATE", 405, 315, width=20, callout=True)
    free = element("SECTION A-A", 100, 100, width=60)
    frames = no_frames()
    for left, bottom, right, top in GROUP:
        corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
        for index, corner in enumerate(corners):
            frames["segments"].append((corner, corners[(index + 1) % 4]))
    items = structure.page_items(1, GROUP, frames, [under_frame, heading, free])
    by_text = {i["text"]: i for i in items}
    assert (by_text["4 COPLANAR SURFACES"]["kind"], by_text["4 COPLANAR SURFACES"]["field"]) == (
        "note",
        "local note",
    )
    assert by_text["DATE"]["kind"] == "for role"
    assert by_text["SECTION A-A"]["kind"] == "for role"


def test_a_thread_callout_is_kinded_with_its_parts_and_leaves_role_and_waits() -> None:
    metric = element("4X M6x1-6H ↧ 12", 100, 200, width=80)
    inch = element(".250-28 UNF-3B HELICAL COIL INSERT THD THRU", 100, 150, width=200)
    mention = element("INSTALL INSERT .250-28 UNF-3B", 100, 100, width=150)
    items = structure.page_items(1, [], no_frames(), [metric, inch, mention])
    by_text = {i["text"]: i for i in items}
    assert by_text["4X M6x1-6H ↧ 12"]["kind"] == "thread"
    assert by_text["4X M6x1-6H ↧ 12"]["parts"] == {
        "system": "M",
        "size": "6",
        "pitch": "1",
        "tolerance": "6H",
        "count": "4",
        "rest": "↧ 12",
    }
    assert by_text[".250-28 UNF-3B HELICAL COIL INSERT THD THRU"]["kind"] == "thread"
    assert by_text[".250-28 UNF-3B HELICAL COIL INSERT THD THRU"]["parts"]["rest"] == (
        "HELICAL COIL INSERT THD THRU"
    )
    assert by_text["INSTALL INSERT .250-28 UNF-3B"]["kind"] == "for role"


def test_a_hardness_value_is_kinded_hardness_and_never_a_dimension() -> None:
    value_first = element("59 HRC", 100, 200, width=40)
    symbol_first = element("HRC 46 (220 ksi)", 100, 150, width=90)
    mention = element("HEAT TREAT TO Rc 40-45", 100, 100, width=120)
    items = structure.page_items(1, [], no_frames(), [value_first, symbol_first, mention])
    by_text = {i["text"]: i for i in items}
    assert by_text["59 HRC"]["kind"] == "hardness"
    assert by_text["59 HRC"]["parts"] == {"family": "Rockwell", "scale": "HRC", "value": "59"}
    assert by_text["HRC 46 (220 ksi)"]["kind"] == "hardness"
    assert by_text["HRC 46 (220 ksi)"]["parts"]["rest"] == "(220 ksi)"
    assert by_text["HEAT TREAT TO Rc 40-45"]["kind"] == "for role"
    assert kinds(items, "dimension") == []


def test_a_surface_texture_value_is_kinded_and_never_a_dimension() -> None:
    rated = element("63 RMS", 100, 200, width=40)
    iso = element("Ra 0,8 ALL OVER", 100, 150, width=90)
    grade = element("N7", 100, 100, width=15)
    items = structure.page_items(1, [], no_frames(), [rated, iso, grade])
    by_text = {i["text"]: i for i in items}
    assert by_text["63 RMS"]["kind"] == "surface texture"
    assert by_text["63 RMS"]["parts"] == {"value": "63", "name": "RMS"}
    assert by_text["Ra 0,8 ALL OVER"]["parts"] == {
        "parameter": "Ra",
        "value": "0,8",
        "rest": "ALL OVER",
    }
    assert by_text["N7"]["kind"] == "surface texture"
    assert kinds(items, "dimension") == []


def test_a_title_block_value_carries_its_designations_parts() -> None:
    assert structure.value_parts("Ra 125 µin") == {"parameter": "Ra", "value": "125", "unit": "µin"}
    assert structure.value_parts("HRC 36-40") == {
        "family": "Rockwell",
        "scale": "HRC",
        "value": "36",
        "high": "40",
    }
    assert structure.value_parts("ALUMINIUM 6082-T6") == {}


def test_a_line_beside_a_flag_whose_number_was_not_read_is_a_flag_note_of_its_own() -> None:
    # On a drawn page the two text readers can split on a flag's lone digit, so no number is
    # read there; the flag itself starts the note (KSC-GP-435 2.6 k), not the note above.
    frames = no_frames()
    frames["outlines"] = [[(48.0, 471.0), (62.0, 471.0), (55.0, 483.0), (48.0, 471.0)]]
    elements = [
        element("1.", 50, 500, width=10),
        element("BREAK ALL SHARP EDGES.", 70, 500),
        element("NO EDGE BREAK ON THIS FEATURE.", 70, 480),
        element("3.", 50, 460, width=10),
        element("MASK BORE DURING FINISHING.", 70, 460),
    ]
    found = structure.page_items(1, [], frames, elements)
    notes = [(i["field"], i["text"]) for i in found if i["kind"] == "note"]
    assert notes == [
        ("general note", "BREAK ALL SHARP EDGES."),
        ("general note", "MASK BORE DURING FINISHING."),
        ("flag note", "NO EDGE BREAK ON THIS FEATURE."),
    ]


def test_a_note_ends_at_the_next_numbers_own_line_when_that_number_measures_smaller() -> None:
    # Measured on a scan read with true text for the readers: "2." measured 8.89 points against its
    # line's 9.45, so its top sat 2.4 points below the line's and the line ran into note 1.
    found: list[Element] = [
        {
            "page": 1,
            "text": "1.",
            "box": (53.5, 163.4, 60.4, 170.3),
            "size": 9.45,
            "callout": False,
        },
        {
            "page": 1,
            "text": "INTERPRET DIMENSIONS PER ASME Y14.5-2018.",
            "box": (73.4, 164.0, 372.5, 173.8),
            "size": 8.89,
            "callout": False,
        },
        {
            "page": 1,
            "text": "2.",
            "box": (53.5, 145.5, 60.4, 152.0),
            "size": 8.89,
            "callout": False,
        },
        {
            "page": 1,
            "text": "BREAK ALL SHARP EDGES .010-.020.",
            "box": (73.0, 145.8, 237.2, 154.4),
            "size": 9.45,
            "callout": False,
        },
    ]
    items, _ = structure.numbered_notes(1, found, [])
    assert kinds(items, "note") == [
        "INTERPRET DIMENSIONS PER ASME Y14.5-2018.",
        "BREAK ALL SHARP EDGES .010-.020.",
    ]
