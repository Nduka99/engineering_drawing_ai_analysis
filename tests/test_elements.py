"""Each grouping rule, on text objects placed by hand: what joins into one element and what stays
apart. Positions are in points; sizes are 10 pt unless a test says otherwise, so an em is 10."""

import random

import pytest

from drawing_reader.characters import Char, Page, Point, TextObject
from drawing_reader.elements import Spot, box_corners, extent, gaps_holding, page_elements, placed

ACROSS = (1.0, 0.0)
UP = (0.0, 1.0)


def obj(
    text: str,
    s: float,
    t: float,
    size: float = 10.0,
    width: float | None = None,
    symbol: bool = False,
    direction: Point = ACROSS,
    up: Point = UP,
    visible: bool = True,
) -> TextObject:
    """A text object whose baseline starts `s` along and `t` up its plane, from the origin."""
    width = 0.6 * size * len(text) if width is None else width

    def at(along: float, height: float) -> Point:
        return (along * direction[0] + height * up[0], along * direction[1] + height * up[1])

    origin = at(s, t)
    low, high = t - 0.2 * size, t + 0.8 * size
    corners = [at(s, low), at(s + width, low), at(s + width, high), at(s, high)]
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]
    return {
        "text": text,
        "symbol": symbol,
        "size": size,
        "direction": direction,
        "up": up,
        "origin": origin,
        "corners": corners,
        "box": (min(xs), min(ys), max(xs), max(ys)),
        "visible": visible,
    }


def texts(*objects: TextObject) -> set[str]:
    page: Page = {"number": 1, "size": (600.0, 600.0), "objects": list(objects), "chars": []}
    return {element["text"] for element in page_elements(page)}


def test_a_stacked_tolerance_reads_value_then_upper_then_lower() -> None:
    value = obj("4X ⌀.250", 0, 0, width=45)
    upper = obj("+.003", 46, 3.7, width=21)
    lower = obj("-.001", 46, -3.9, width=21)
    assert texts(lower, value, upper) == {"4X ⌀.250 +.003 -.001"}


def test_a_stacked_pair_with_words_is_not_a_tolerance() -> None:
    letter = obj("A", 0, 4.6, width=7)
    first = obj("2 SURFACES", 10, 9.3, width=60)
    second = obj("F1.1 AND F1.2", 10, 0, width=70)
    assert texts(letter, first, second) == {"A", "2 SURFACES F1.1 AND F1.2"}


def test_a_letter_on_the_baseline_more_than_half_an_em_before_a_word_stays_apart() -> None:
    assert texts(obj("D", 0, 0, width=8), obj("SURFACES", 14.9, 0)) == {"D", "SURFACES"}


def test_objects_within_half_an_em_join_one_line() -> None:
    assert texts(obj("4X", 0, 0, width=12), obj("⌀.250", 16, 0)) == {"4X ⌀.250"}


def test_a_symbol_font_joins_its_text_whatever_its_size() -> None:
    depth = obj("↧", 0, 0, size=13, width=10, symbol=True)
    value = obj(".30 ±.02", 8, 0, width=40)
    assert texts(depth, value) == {"↧.30 ±.02"}


def test_a_smaller_caption_beside_its_value_stays_apart() -> None:
    caption = obj("TITLE", 0, 0, size=7, width=20)
    value = obj("ADAPTER PLATE", 25.7, 0)
    assert texts(caption, value) == {"TITLE", "ADAPTER PLATE"}


def test_a_hole_callout_line_stands_alone() -> None:
    diameter = obj("4X ⌀.281", 0, 0, width=45)
    counterbore = obj("⌴⌀.438 ±.010", 0, -12, width=60)
    assert texts(diameter, counterbore) == {"4X ⌀.281", "⌴⌀.438 ±.010"}


def test_the_lines_of_a_note_join_top_to_bottom() -> None:
    second = obj("OF ENTIRE GROOVE", 0, -12)
    first = obj("INNER AND OUTER RADII", 0, 0)
    assert texts(second, first) == {"INNER AND OUTER RADII OF ENTIRE GROOVE"}


def test_notes_further_apart_than_the_leading_stay_apart() -> None:
    first = obj("DO NOT SCALE DRAWING.", 0, 0)
    second = obj("REMOVE ALL BURRS.", 0, -20)
    assert texts(first, second) == {"DO NOT SCALE DRAWING.", "REMOVE ALL BURRS."}


def test_text_on_different_planes_stays_apart() -> None:
    along = obj("AB", 0, 0, width=12)
    upright = obj("CD", 0, -12.5, width=12, direction=(0.0, 1.0), up=(-1.0, 0.0))
    assert texts(along, upright) == {"AB", "CD"}


def test_a_sheared_isometric_plane_reads_along_its_own_baseline() -> None:
    slant = (0.866, -0.5)
    value = obj("4X ⌀.250", 0, 0, width=45, direction=slant)
    upper = obj("+.003", 46, 3.7, width=21, direction=slant)
    lower = obj("-.001", 46, -3.9, width=21, direction=slant)
    assert texts(upper, lower, value) == {"4X ⌀.250 +.003 -.001"}


def test_a_space_is_written_only_where_the_gap_is_a_space_wide() -> None:
    assert texts(obj("⌀", 0, 0, width=5), obj("9 THRU", 6, 0)) == {"⌀9 THRU"}
    assert texts(obj("1", 0, 0, width=6), obj(".5", 6, 0)) == {"1.5"}
    assert texts(obj("ALL", 0, 0, width=18), obj("HOLES", 21, 0)) == {"ALL HOLES"}


def glyphs(index: int, letters: str, starts: list[float], t: float = 0.0) -> list[Char]:
    """Characters of object `index`, one per letter, each 6 pt wide on the baseline `t`."""
    return [
        {"text": letter, "box": (s, t - 2.0, s + 6.0, t + 8.0), "visible": True, "obj": index}
        for letter, s in zip(letters, starts, strict=True)
    ]


def elements_of(objects: list[TextObject], chars: list[Char]) -> set[str]:
    page: Page = {"number": 1, "size": (600.0, 600.0), "objects": objects, "chars": chars}
    return {element["text"] for element in page_elements(page)}


# A note's text object leaving a gap for an inline frame, as NIST's "4. [frame] APPLIES TO ALL":
# its characters "4." then "APPLIES", the frame's cells drawn as separate objects in the gap.
NOTE_STARTS = [0.0, 6.0] + [100.0 + 6.0 * n for n in range(7)]


@pytest.mark.parametrize("offset", [0.0, 1.4, 3.1])
def test_text_held_in_a_gap_reads_in_place_whatever_its_baseline(offset: float) -> None:
    holder = obj("4. APPLIES", 0, 0, width=142)
    cell = obj(".06", 30, offset, width=18)
    letter = obj("A", 60, offset, width=6)
    chars = glyphs(0, "4.APPLIES", NOTE_STARTS)
    chars += glyphs(1, ".06", [30.0, 36.0, 42.0], offset) + glyphs(2, "A", [60.0], offset)
    assert elements_of([holder, cell, letter], chars) == {"4. .06 A APPLIES"}


def test_a_gap_holding_nothing_leaves_the_object_whole() -> None:
    holder = obj("1. OBTAIN", 0, 0, width=48)
    chars = glyphs(0, "1.OBTAIN", [0.0, 6.0, 15.0, 21.0, 27.0, 33.0, 39.0, 45.0])
    assert elements_of([holder], chars) == {"1. OBTAIN"}


def test_a_symbol_font_object_never_holds_others() -> None:
    holder = obj("4. APPLIES", 0, 0, width=142, symbol=True)
    cell = obj(".06", 30, 0, width=18)
    chars = glyphs(0, "4.APPLIES", NOTE_STARTS) + glyphs(1, ".06", [30.0, 36.0, 42.0])
    assert "4. .06 APPLIES" not in elements_of([holder, cell], chars)


def test_an_object_whose_characters_disagree_with_its_text_is_not_cut() -> None:
    holder = obj("4. APPLIES", 0, 0, width=142)
    cell = obj(".06", 30, 0, width=18)
    chars = glyphs(0, "4.APPLIE", NOTE_STARTS[:-1]) + glyphs(1, ".06", [30.0, 36.0, 42.0])
    assert "4. .06 APPLIES" not in elements_of([holder, cell], chars)


def every_spot_cuts(
    reference: TextObject,
    plane: list[tuple[TextObject, list[Char]]],
    spots: list[Spot],
    position: int,
    glyphs: list[Char],
) -> tuple[list[int], set[int]]:
    """The holding rule by looking at every spot for every gap: the reference the search by start
    must agree with. Gives the cuts and the spots held."""
    across = extent(reference, plane[position][0]["corners"], 1)
    reaches = [extent(reference, box_corners(c["box"]), 0) for c in glyphs]
    cuts = []
    held = set()
    for count in range(1, len(reaches)):
        low, high = reaches[count - 1][1], reaches[count][0]
        inside = set()
        for other, spot in enumerate(spots):
            other_across = extent(reference, plane[other][0]["corners"], 1)
            if (
                other != position
                and low <= spot["start"] <= spot["end"] <= high
                and min(across[1], other_across[1]) > max(across[0], other_across[0])
            ):
                inside.add(other)
        if inside:
            cuts.append(count)
            held |= inside
    return cuts, held


def test_the_search_by_start_finds_exactly_the_spots_every_gap_holds() -> None:
    draw = random.Random(2026)
    for _ in range(300):
        plane = []
        for index in range(25):
            s = draw.uniform(0, 300)
            letters = draw.randint(1, 6)
            starts = [s]
            for _ in range(letters - 1):
                starts.append(starts[-1] + 6.0 + draw.choice([0.0, 0.5, 30.0, 60.0]))
            t = draw.uniform(-6, 6)
            text = "X" * letters
            plane.append(
                (obj(text, s, t, width=starts[-1] + 6.0 - s), glyphs(index, text, starts, t))
            )
        reference = plane[0][0]
        spots = [placed(reference, o) for o, _ in plane]
        starts_in_order = sorted((spot["start"], index) for index, spot in enumerate(spots))
        for position, (_, chars) in enumerate(plane):
            expected, held = every_spot_cuts(reference, plane, spots, position, chars)
            for spot in spots:
                spot["run"] = -1
            found = gaps_holding(reference, plane, spots, starts_in_order, position, chars)
            assert found == expected
            assert {index for index, spot in enumerate(spots) if spot["run"] == position} == held


def test_hidden_text_never_becomes_an_element() -> None:
    assert texts(obj("10 ±0.1", 0, 0), obj("±1", 0, -40, visible=False)) == {"10 ±0.1"}


def callouts(*objects: TextObject) -> dict[str, bool]:
    page: Page = {"number": 1, "size": (600.0, 600.0), "objects": list(objects), "chars": []}
    return {element["text"]: element["callout"] for element in page_elements(page)}


def test_a_note_under_a_frames_cells_in_larger_type_is_beside_a_callout() -> None:
    # As on NIST's sheets: the frame's cells at 13.5 pt, the note under them at 12 pt.
    frame = obj(".04 A", 0, 0, size=13.5, width=40)
    note = obj("4 COPLANAR SURFACES", 0, -15, size=12.0, width=120)
    assert callouts(frame, note) == {".04 A": False, "4 COPLANAR SURFACES": True}


def test_a_note_beside_a_dimension_on_a_sheared_plane_is_beside_a_callout() -> None:
    direction, up = (0.866, 0.5), (0.0, 1.0)
    dimension = obj("R.012 - .022", 0, 0, width=60, direction=direction, up=up)
    note = obj("INNER AND OUTER RADII", 0, -14, width=110, direction=direction, up=up)
    assert callouts(dimension, note)["INNER AND OUTER RADII"]


def test_a_note_on_another_plane_is_not_beside_a_callout() -> None:
    dimension = obj("R.012 - .022", 0, 0, width=60)
    note = obj("INNER AND OUTER RADII", 0, -14, width=110, direction=(0.0, 1.0), up=(-1.0, 0.0))
    assert not callouts(dimension, note)["INNER AND OUTER RADII"]


def test_a_note_beyond_the_leading_or_along_the_line_is_not_beside_a_callout() -> None:
    dimension = obj("4X ⌀.250", 0, 0, width=45)
    below = obj("SEE DETAIL B", 0, -18, width=70)  # 1.8 em below
    along = obj("VIEW LABEL", 51, 0, width=60)  # 0.6 em along the line
    found = callouts(dimension, below, along)
    assert not found["SEE DETAIL B"] and not found["VIEW LABEL"]


def test_the_lines_of_a_note_are_no_callout() -> None:
    first = obj("BREAK ALL", 0, 0, width=55)
    second = obj("SHARP EDGES", 0, -14, width=65)
    assert callouts(first, second) == {"BREAK ALL SHARP EDGES": False}


def test_a_larger_standalone_diameter_symbol_joins_its_dimension_value() -> None:
    # A drafter sets lowercase "ø" larger and shifted down so its circle aligns with digits.
    sym = obj("ø ", 101.9, 258.34, size=5.99, width=3.8)
    val = obj(".218 ", 109.5, 259.66, size=4.09, width=8.8)
    far = obj("ø", 300.0, 258.34, size=5.99, width=3.8)
    page: Page = {"number": 1, "size": (600.0, 600.0), "objects": [sym, val, far], "chars": []}
    found = {e["text"]: e["size"] for e in page_elements(page)}
    assert "ø .218" in found
    assert found["ø .218"] == pytest.approx(4.09)
    assert "ø" in found  # unrelated diameter symbol stays apart


def test_numbered_notes_measured_large_stay_apart_by_their_numbers() -> None:
    size = 11.6
    lines = [
        obj("NOTES:", 1, 20, size),
        obj("1.", 0, 0, size),
        obj("MATERIAL: BRASS CZ121.", 22, 0, size),
        obj("2.", 0, -20, size),
        obj("STRESS RELIEVE AFTER MACHINING.", 22, -20, size),
    ]
    assert texts(*lines) == {
        "NOTES:",
        "1.",
        "MATERIAL: BRASS CZ121.",
        "2.",
        "STRESS RELIEVE AFTER MACHINING.",
    }


def test_a_numbered_notes_continuation_still_joins_it() -> None:
    lines = [
        obj("1.", 0, 0),
        obj("IDENTIFY WITH DRAWING NUMBER", 22, 0),
        obj("AND REVISION.", 22, -14),
    ]
    assert texts(*lines) == {"1.", "IDENTIFY WITH DRAWING NUMBER AND REVISION."}


def test_a_number_joined_to_its_note_starts_the_note() -> None:
    size = 11.6
    first = obj("1. MATERIAL: BRASS CZ121.", 0, 0, size)
    second = obj("2. DEBURR ALL EDGES.", 0, -20, size)
    assert texts(first, second) == {"1. MATERIAL: BRASS CZ121.", "2. DEBURR ALL EDGES."}
