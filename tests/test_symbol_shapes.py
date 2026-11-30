"""The line-work reader of drafting symbols (`drawing_reader.symbol_shapes`). The library's
shapes and the generator's own drawings are two styles the rules were not written from."""

import math
import random

import pytest

from drawing_reader import drafting, symbol_shapes, symbols, synthetic
from drawing_reader.symbol_library import LIBRARY, Symbol
from drawing_reader.symbol_shapes import Subpath

CHARACTERS = [c for c, *_ in synthetic.SYMBOL_FRAMES] + ["⌀", "⌴", "⌵", "↧", "□", "⌲", "⌳"]


def library_subpaths(symbol: Symbol) -> list[Subpath]:
    """The library symbol's shapes as subpaths with y up, closed shapes closed."""
    subpaths: list[Subpath] = []
    for shape in symbol["shapes"]:
        points = [(x, -y) for x, y in symbols.shape_points(shape)]
        if shape[0] in ("polygon", "filled"):
            points.append(points[0])
        subpaths.append({"points": points, "filled": shape[0] == "filled"})
    return subpaths


@pytest.mark.parametrize("symbol", LIBRARY, ids=[s["name"] for s in LIBRARY])
def test_every_library_symbol_is_read_from_its_shapes(symbol: Symbol) -> None:
    assert symbol_shapes.read(library_subpaths(symbol)) == symbol["character"]


def test_every_symbol_in_every_dev_style_of_the_generator_is_read() -> None:
    for seed in range(400, 420):
        style = synthetic.symbol_style(random.Random(seed))
        for character in CHARACTERS:
            marks = drafting.symbol_marks(character, 50.0, 80.0, 7.0, style)
            subpaths: list[Subpath] = [{"points": m["points"], "filled": m["fill"]} for m in marks]
            assert symbol_shapes.read(subpaths) == character, (seed, character)


def test_a_filled_glyph_leaves_the_region_unread() -> None:
    ring: Subpath = {"points": drafting.arc(0, 0, 5, 0, 360, 36), "filled": False}
    glyph: Subpath = {"points": drafting.arc(0, 0, 2, 0, 360, 36), "filled": True}
    assert symbol_shapes.read([ring]) == "○"
    assert symbol_shapes.read([ring, glyph]) is None


def test_letters_l_and_t_are_not_perpendicularity() -> None:
    upright: Subpath = {"points": [(0.0, 0.0), (0.0, 10.0)], "filled": False}
    foot: Subpath = {"points": [(0.0, 0.0), (8.0, 0.0)], "filled": False}
    top: Subpath = {"points": [(-5.0, 10.0), (5.0, 10.0)], "filled": False}
    centred_foot: Subpath = {"points": [(-5.0, 0.0), (5.0, 0.0)], "filled": False}
    assert symbol_shapes.read([upright, foot]) is None  # L
    assert symbol_shapes.read([upright, top]) is None  # T
    assert symbol_shapes.read([upright, centred_foot]) == "⟂"


def test_a_region_two_rules_hold_for_is_left_unread(monkeypatch: pytest.MonkeyPatch) -> None:
    line: Subpath = {"points": [(-5.0, 0.0), (5.0, 0.0)], "filled": False}
    doubled = symbol_shapes.RULES + (("?", symbol_shapes.straightness),)
    monkeypatch.setattr(symbol_shapes, "RULES", doubled)
    assert symbol_shapes.read([line]) is None


def contour(cx: float, cy: float, rx: float, ry: float, turning: int) -> Subpath:
    """An ellipse as a filled outline, counter-clockwise for `turning` 1, clockwise for -1."""
    points = [
        (
            cx + rx * math.cos(turning * k * math.pi / 16),
            cy + ry * math.sin(turning * k * math.pi / 16),
        )
        for k in range(32)
    ]
    return {"points": points, "filled": True}


def test_a_diameter_sign_set_as_a_glyph_is_read_by_its_two_diagonal_holes() -> None:
    ring = contour(0, 0, 5, 5, -1)
    holes = [contour(-1.5, 1.5, 1.2, 1.2, 1), contour(1.5, -1.5, 1.2, 1.2, 1)]
    assert symbol_shapes.read_glyph([ring, *holes]) == "⌀"
    eight = [contour(0, 0, 3, 5, -1), contour(0, 2, 1.2, 1.2, 1), contour(0, -2, 1.2, 1.2, 1)]
    assert symbol_shapes.read_glyph(eight) is None  # an "8": tall, holes one above the other
    zero = [contour(0, 0, 3, 5, -1), contour(0, 0, 1.5, 3, 1)]
    assert symbol_shapes.read_glyph(zero) is None
