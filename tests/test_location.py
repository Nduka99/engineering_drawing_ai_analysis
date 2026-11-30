"""A value is kept only when the visible characters inside its box spell it. Each attack test
passes only when the planted value is refused."""

import random
from collections.abc import Callable

from drawing_reader.characters import Box, Char, read
from drawing_reader.location import (
    CharIndex,
    char_index,
    inside,
    spell,
    spelt_in_box,
    words_indexed,
    words_inside,
)
from pdf_pages import Placed, text_pdf

DIMENSION: Placed = {"text": "10 ±0.1", "x": 100.0, "y": 200.0}


def page_of(texts: list[Placed]) -> tuple[list[Char], Box]:
    """The page's characters, and the box of its first text object."""
    page = read(text_pdf(texts))[0]
    return page["chars"], page["objects"][0]["box"]


def test_a_value_printed_in_its_box_is_spelt() -> None:
    chars, box = page_of([DIMENSION])
    assert spelt_in_box("10 ±0.1", chars, box)


def test_an_altered_value_is_refused() -> None:
    chars, box = page_of([DIMENSION])
    assert not spelt_in_box("10 ±1", chars, box)
    assert not spelt_in_box("10 ±0.1 H7", chars, box)


def test_a_value_printed_elsewhere_on_the_sheet_is_refused() -> None:
    chars, box = page_of([DIMENSION, {"text": "25 ±0.2", "x": 100.0, "y": 50.0}])
    assert not spelt_in_box("25 ±0.2", chars, box)


def test_hidden_text_inside_the_box_cannot_spell_a_planted_value() -> None:
    white: Placed = {"text": "±1", "x": 125.0, "y": 200.0, "rgb": (255, 255, 255)}
    chars, box = page_of([DIMENSION, white])
    assert not spelt_in_box("10 ±1", chars, box)


def test_letter_case_is_kept() -> None:
    chars, box = page_of([{"text": "30 H7", "x": 100.0, "y": 200.0}])
    assert spelt_in_box("30 H7", chars, box)
    assert not spelt_in_box("30 h7", chars, box)


def test_spelling_takes_whole_words_in_any_order_but_each_once() -> None:
    assert spell("4X ⌀9 THRU", ["THRU", "4X", "⌀", "9"], set()) is not None
    assert spell("4X 4X", ["4X"], set()) is None
    assert spell("THRU", ["THROUGH"], set()) is None


def random_page(rng: random.Random) -> list[Char]:
    """Characters in reading order on a 100-point square: runs of one text object, some
    hidden, some blank, placed so boxes cut through words."""
    chars: list[Char] = []
    obj = 0
    for _ in range(rng.randint(0, 60)):
        if rng.random() < 0.2:
            obj += 1
        x = rng.uniform(0.0, 100.0)
        y = rng.uniform(0.0, 100.0)
        chars.append(
            {
                "text": rng.choice(["A", "7", ".", " ", "±"]),
                "box": (x, y, x + rng.uniform(0.0, 6.0), y + 8.0),
                "visible": rng.random() < 0.85,
                "obj": obj,
            }
        )
    return chars


def random_box(rng: random.Random) -> Box:
    left, bottom = rng.uniform(-5.0, 90.0), rng.uniform(-5.0, 90.0)
    return (left, bottom, left + rng.uniform(0.0, 60.0), bottom + rng.uniform(0.0, 60.0))


def agrees(reader: Callable[[list[Char], CharIndex, Box], list[str]]) -> bool:
    """Whether a reader gives `words_inside`'s words on 2,000 seeded pages and boxes."""
    rng = random.Random(2026)
    for _ in range(2_000):
        chars = random_page(rng)
        box = random_box(rng)
        if reader(chars, char_index(chars), box) != words_inside(chars, box):
            return False
    return True


def ignoring_objects(chars: list[Char], index: CharIndex, box: Box) -> list[str]:
    """A planted difference: one object's characters joined to the next object's."""
    merged: list[Char] = []
    for char in chars:
        merged.append(
            {"text": char["text"], "box": char["box"], "visible": char["visible"], "obj": 0}
        )
    return words_indexed(merged, index, box)


def joining_gaps(chars: list[Char], index: CharIndex, box: Box) -> list[str]:
    """A planted difference: characters left out between two taken ones do not end a word."""
    xs, places = index
    taken = [p for p in places if inside(chars[p]["box"], box)]
    word = "".join(chars[p]["text"] for p in sorted(taken))
    return [word] if word else []


def test_the_indexed_words_are_the_scanned_words_and_the_comparison_catches_a_change() -> None:
    assert agrees(words_indexed)
    assert not agrees(ignoring_objects)
    assert not agrees(joining_gaps)
