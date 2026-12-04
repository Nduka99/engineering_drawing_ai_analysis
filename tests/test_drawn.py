"""Title-block fields from drawn cells: only solid stroked line work makes edges, cells come out
the same whether a block is drawn as rectangles or as ruled lines, a frame round other cells is
not a cell, a field needs a label in smaller type above or left of its value, and line work too
large to search is refused."""

import random

import pytest

from drawing_reader import drawn, limits
from drawing_reader.drawn import Edge
from drawing_reader.elements import Element
from pdf_pages import Drawn, paths_pdf


def rectangle(left: float, bottom: float, right: float, top: float, **style: bool) -> Drawn:
    corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
    return {"points": corners, "closed": True, **style}  # type: ignore[typeddict-item]


def edges_of(paths: list[Drawn]) -> list[Edge]:
    document = limits.open_pdf(paths_pdf(paths))
    return drawn.page_edges(document[0], 1)


def element(text: str, box: tuple[float, float, float, float], size: float) -> Element:
    return {"page": 1, "text": text, "box": box, "size": size, "callout": False}


# Two cells side by side, 100 x 40 pt each, from (100, 100) to (300, 140).
TWO_CELLS = [(100.0, 100.0, 200.0, 140.0), (200.0, 100.0, 300.0, 140.0)]


def test_a_closed_stroked_rectangle_gives_its_four_sides() -> None:
    edges = edges_of([rectangle(100, 100, 200, 140)])
    assert sorted((e["vertical"], e["at"]) for e in edges) == [
        (False, 100.0),
        (False, 140.0),
        (True, 100.0),
        (True, 200.0),
    ]


def test_filled_only_and_dashed_paths_are_not_line_work() -> None:
    assert edges_of([rectangle(100, 100, 200, 140, stroke=False, fill=True)]) == []
    assert edges_of([rectangle(100, 100, 200, 140, dashed=True)]) == []
    assert len(edges_of([rectangle(100, 100, 200, 140, fill=True)])) == 4


def test_cells_are_the_same_from_rectangles_and_from_ruled_lines() -> None:
    boxes = drawn.cells(edges_of([rectangle(*cell) for cell in TWO_CELLS]))
    ruled: list[Drawn] = [{"points": [(x, 100.0), (x, 140.0)]} for x in (100.0, 200.0, 300.0)]
    ruled += [{"points": [(100.0, y), (300.0, y)]} for y in (100.0, 140.0)]
    assert sorted(boxes) == sorted(drawn.cells(edges_of(ruled))) == TWO_CELLS


def broken_right_side(offset: float) -> list[Drawn]:
    """A cell whose right side is drawn in two pieces, the upper one `offset` pt further right."""
    return [
        {"points": [(100.0, 100.0), (100.0, 140.0)]},
        {"points": [(200.0, 100.0), (200.0, 120.0)]},
        {"points": [(200.0 + offset, 120.0), (200.0 + offset, 140.0)]},
        {"points": [(100.0, 100.0), (200.0, 100.0)]},
        {"points": [(100.0, 140.0), (200.0, 140.0)]},
    ]


def test_a_side_drawn_in_two_pieces_a_little_apart_still_closes_the_cell() -> None:
    assert len(drawn.cells(edges_of(broken_right_side(1.5)))) == 1
    assert drawn.cells(edges_of(broken_right_side(4.5))) == []


def test_an_unrelated_line_nearby_across_does_not_move_a_cell_side() -> None:
    # A line 2 pt above the cell's top, far away along the sheet (a dimension line elsewhere).
    elsewhere: Drawn = {"points": [(400.0, 142.0), (500.0, 142.0)]}
    boxes = drawn.cells(edges_of([rectangle(*TWO_CELLS[0]), elsewhere]))
    assert boxes == [TWO_CELLS[0]]


def test_a_frame_round_other_cells_is_not_a_cell() -> None:
    frame = rectangle(50, 50, 400, 300)
    boxes = drawn.cells(edges_of([frame] + [rectangle(*cell) for cell in TWO_CELLS]))
    assert sorted(boxes) == TWO_CELLS


LABEL = element("MATERIAL", (102.0, 130.0, 140.0, 137.0), 7.0)
VALUE = element("ALUMINIUM 6082-T6", (102.0, 104.0, 190.0, 114.0), 10.0)


def test_a_label_above_its_value_gives_a_field_and_only_in_its_cell() -> None:
    other = element("DR-10234", (202.0, 104.0, 260.0, 114.0), 10.0)
    found = drawn.fields(1, TWO_CELLS, [LABEL, VALUE, other])
    assert [(f["label"]["text"], f["value"]["text"]) for f in found] == [
        ("MATERIAL", "ALUMINIUM 6082-T6")
    ]


def test_a_label_left_of_its_value_gives_a_field() -> None:
    label = element("REV", (102.0, 115.0, 115.0, 122.0), 7.0)
    value = element("C", (120.0, 113.0, 128.0, 123.0), 10.0)
    assert len(drawn.fields(1, TWO_CELLS[:1], [label, value])) == 1


def test_a_tolerance_frames_value_and_modifier_letter_make_no_field() -> None:
    # A frame's value compartment holds its value and a modifier's letter in smaller type, on
    # either side; neither is a title block's field name, so no field forms there.
    for first, second in (
        (
            element(".002", (102.0, 112.0, 120.0, 119.0), 7.0),
            element("M", (124.0, 110.0, 131.0, 120.0), 10.0),
        ),
        (
            element("U", (102.0, 112.0, 107.0, 119.0), 7.0),
            element(".010", (110.0, 110.0, 130.0, 120.0), 10.0),
        ),
        (
            element("⌀ .002", (102.0, 112.0, 122.0, 119.0), 7.0),
            element("M", (126.0, 110.0, 133.0, 120.0), 10.0),
        ),
    ):
        assert drawn.fields(1, TWO_CELLS[:1], [first, second]) == []


def test_no_field_without_a_smaller_label_above_or_left() -> None:
    same_size = element("MATERIAL", LABEL["box"], 10.0)
    below = element("MATERIAL", (102.0, 102.0, 140.0, 109.0), 7.0)
    value_above = element("ALUMINIUM", (102.0, 120.0, 190.0, 130.0), 10.0)
    assert drawn.fields(1, TWO_CELLS[:1], [same_size, VALUE]) == []
    assert drawn.fields(1, TWO_CELLS[:1], [below, value_above]) == []
    assert drawn.fields(1, TWO_CELLS[:1], [VALUE]) == []


def test_line_work_with_too_many_straight_lines_is_refused() -> None:
    count = limits.MAX_EDGES + 1
    lines: list[Drawn] = [
        {"points": [(10.0 + 0.25 * i, 10.0), (10.0 + 0.25 * i, 20.0)]} for i in range(count)
    ]
    with pytest.raises(limits.Refused, match="straight lines"):
        edges_of(lines)


def test_lines_meeting_at_too_many_points_are_refused() -> None:
    side = 150  # 150 x 150 = 22,500 meeting points, above the limit
    span = 10.0 * (side - 1)
    edges = [drawn.edge(True, 10.0 * i, 0.0, span) for i in range(side)]
    edges += [drawn.edge(False, 10.0 * i, 0.0, span) for i in range(side)]
    assert side * side > limits.MAX_MEETINGS
    with pytest.raises(limits.Refused, match="meet at"):
        drawn.cells(edges)


def test_cell_search_skips_horizontal_rows_that_cannot_meet_the_vertical_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = TWO_CELLS[0]
    edges = edges_of([rectangle(*expected)])
    edges.extend(drawn.edge(False, 180.0 + 7 * i, 95.0, 205.0) for i in range(100))
    original = drawn.meets
    checked = 0

    def count(vertical: Edge, horizontal: Edge) -> bool:
        nonlocal checked
        checked += 1
        return original(vertical, horizontal)

    monkeypatch.setattr(drawn, "meets", count)
    assert drawn.cells(edges) == [expected]
    assert checked == 4


@pytest.mark.parametrize("seed", [410, 587, 923])
def test_meeting_points_match_exhaustive_pairs(seed: int) -> None:
    randomizer = random.Random(seed)
    verticals = []
    horizontals = []
    for _ in range(30):
        start = float(randomizer.randrange(-35, 21))
        at = float(randomizer.randrange(-28, 29))
        end = start + randomizer.randrange(3, 33)
        verticals.append(drawn.edge(True, at, start, end))
        horizontals.append(drawn.edge(False, -at, start, end))
    verticals.append(drawn.edge(True, 50.0, -5.0, 5.0))
    horizontals.extend(drawn.edge(False, y, 53.0, 65.0) for y in (8.0, -8.0, 8.001, -8.001))
    randomizer.shuffle(verticals)
    randomizer.shuffle(horizontals)
    expected: drawn.Points = {}
    for i, vertical in enumerate(verticals):
        for j, horizontal in enumerate(horizontals):
            x, y = vertical["at"], horizontal["at"]
            if not (vertical["start"] - 3 <= y <= vertical["end"] + 3):
                continue
            if horizontal["start"] - 3 <= x <= horizontal["end"] + 3:
                columns, rows = expected.setdefault((x, y), (set(), set()))
                columns.add(i)
                rows.add(j)
    assert (50.0, 8.0) in expected and (50.0, -8.0) in expected
    assert (50.0, 8.001) not in expected and (50.0, -8.001) not in expected
    assert drawn.meeting_points(verticals, horizontals) == expected


# ---- framing: cells in any plane, and symbol outlines --------------------------------------

ALONG = (0.8660254, 0.5)  # an isometric plane's text runs at 30 degrees; its frames' sides at 90


def oblique(origin: tuple[float, float], a: float, b: float) -> tuple[float, float]:
    """The point `a` along the plane's text direction and `b` up its frames' sides."""
    return (origin[0] + a * ALONG[0], origin[1] + a * ALONG[1] + b)


def parallelogram(origin: tuple[float, float], a0: float, b0: float, a1: float, b1: float) -> Drawn:
    points = [oblique(origin, a, b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
    return {"points": points, "closed": True}


def line(
    origin: tuple[float, float], start: tuple[float, float], end: tuple[float, float]
) -> Drawn:
    return {"points": [oblique(origin, *start), oblique(origin, *end)]}


CLOSED_FRAME = (100.0, 300.0)  # a closed outline with two dividers: three cells of 40 by 20
RULED_FRAME = (100.0, 500.0)  # the same frame drawn as separate ruled lines
LONE_BOX = (350.0, 300.0)
FACES = (300.0, 400.0)  # two faces of a part, 100 by 100 each, sharing a side
TRIANGLE = [(520.0, 700.0), (544.0, 700.0), (532.0, 720.8)]

FRAMED_PAGE: list[Drawn] = [
    parallelogram(CLOSED_FRAME, 0, 0, 120, 20),
    line(CLOSED_FRAME, (40, 0), (40, 20)),
    line(CLOSED_FRAME, (80, 0), (80, 20)),
    line(RULED_FRAME, (0, 0), (120, 0)),
    line(RULED_FRAME, (0, 20), (120, 20)),
    *(line(RULED_FRAME, (a, 0), (a, 20)) for a in (0, 40, 80, 120)),
    parallelogram(LONE_BOX, 0, 0, 50, 20),
    parallelogram(FACES, 0, 0, 100, 100),
    parallelogram(FACES, 100, 0, 200, 100),
    {"points": TRIANGLE, "closed": True},
]


def frame_at(centre: tuple[float, float], frames: drawn.Frames) -> str | None:
    box = (centre[0] - 5.0, centre[1] - 3.0, centre[0] + 5.0, centre[1] + 3.0)
    return drawn.framing(box, 10.0, frames)


def frames_of(paths: list[Drawn]) -> drawn.Frames:
    page = limits.open_pdf(paths_pdf(paths))[0]
    return drawn.page_frames(page, 1, drawn.page_view(page))


def test_text_in_an_oblique_frame_is_framed_by_a_group_however_the_frame_is_drawn() -> None:
    frames = frames_of(FRAMED_PAGE)
    assert frame_at(oblique(CLOSED_FRAME, 60, 10), frames) == "group"
    assert frame_at(oblique(RULED_FRAME, 60, 10), frames) == "group"


def test_text_in_an_oblique_lone_box_is_framed_by_a_box() -> None:
    assert frame_at(oblique(LONE_BOX, 25, 10), frames_of(FRAMED_PAGE)) == "box"


def test_text_in_a_flags_triangle_is_framed_by_a_symbol() -> None:
    assert frame_at((532.0, 706.9), frames_of(FRAMED_PAGE)) == "symbol"


def test_text_on_a_large_face_or_in_the_open_is_not_framed() -> None:
    frames = frames_of(FRAMED_PAGE)
    assert frame_at(oblique(FACES, 50, 50), frames) is None
    assert frame_at((50.0, 50.0), frames) is None


def test_line_work_round_a_text_in_many_directions_gives_at_most_six() -> None:
    # 180 directions, each drawn twice round one text: only the most drawn are kept.
    segments = []
    for degree in range(180):
        dx, dy = drawn.unit(degree)
        for copy in range(2):
            start = (100.0 + 0.1 * degree, 100.0 + 3.0 * copy)
            segments.append((start, (start[0] + 20.0 * dx, start[1] + 20.0 * dy)))
    assert len(drawn.local_directions(segments)) <= 6


def test_a_frame_drawn_a_degree_off_its_views_lines_is_found() -> None:
    # A view's long lines at 150 degrees pass by a frame drawn at 149.16 degrees, as on NIST's
    # FTC 07: the frame's lines lean 1.45 pt along the view's, beyond the cell method's 0.5 pt.
    frame_along = drawn.unit(149.16)
    view_along = drawn.unit(150.0)
    origin = (400.0, 200.0)

    def point(a: float, b: float) -> tuple[float, float]:
        return (origin[0] + a * frame_along[0], origin[1] + a * frame_along[1] + b)

    paths: list[Drawn] = [
        {"points": [point(0, 0), point(100, 0)]},
        {"points": [point(0, 15), point(100, 15)]},
    ]
    for a in (0, 20, 60, 100):
        paths.append({"points": [point(a, 0), point(a, 15)]})
    for offset in (-6.0, 21.0):  # the view's edges, one below the frame and one above it
        start = (origin[0] + 40.0, origin[1] + offset)
        end = (start[0] + 300.0 * view_along[0], start[1] + 300.0 * view_along[1])
        paths.append({"points": [start, end]})
        paths.append(
            {
                "points": [
                    start,
                    (start[0] - 120.0 * view_along[0], start[1] - 120.0 * view_along[1]),
                ]
            }
        )
    centre = point(40, 7.5)
    assert frame_at(centre, frames_of(paths)) == "group"


def test_a_page_whose_framing_would_take_too_long_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(limits, "MAX_FRAMING_WORK", 1)
    frames = frames_of(FRAMED_PAGE)
    with pytest.raises(limits.Refused, match="frames its text"):
        frame_at(oblique(CLOSED_FRAME, 60, 10), frames)


def test_only_a_stroked_undashed_path_is_line_work() -> None:
    def has(paths: list[Drawn]) -> bool:
        return drawn.has_line_work(limits.open_pdf(paths_pdf(paths))[0])

    assert has([rectangle(10, 10, 90, 90)])
    assert not has([])
    assert not has([rectangle(10, 10, 90, 90, stroke=False, fill=True)])  # text as outlines
    assert not has([rectangle(10, 10, 90, 90, dashed=True)])  # hidden and centre lines


def test_a_basic_box_beside_parallel_dimension_lines_stays_a_box() -> None:
    # A basic dimension box set 2 pt left of its parallel vertical dimension line, with an
    # adjacent witness line meeting another dimension line below it: snapping must not turn
    # the empty gap between the dimension lines into a sibling cell of a group.
    paths: list[Drawn] = [
        rectangle(103.3, 157.1, 117.8, 175.3),  # basic box ("42")
        rectangle(80.6, 124.8, 95.2, 139.6),  # basic box ("18")
        {"points": [(78.7, 157.7), (102.8, 157.7)]},  # witness line
        {"points": [(97.1, 106.7), (97.1, 157.7)]},  # inner dimension line (2 pt right of 18)
        {"points": [(119.8, 106.7), (119.8, 225.7)]},  # outer dimension line (2 pt right of 42)
        {"points": [(78.7, 106.7), (125.0, 106.7)]},  # bottom reference line
    ]
    frames = frames_of(paths)
    assert frame_at((110.5, 166.0), frames) == "box"
    assert frame_at((88.0, 132.0), frames) == "box"


def test_a_basic_box_crossed_by_an_extension_line_leaving_a_sliver_stays_a_box() -> None:
    # An unrelated horizontal extension line crosses 4 pt inside the top of a 15 pt basic box,
    # leaving a sliver too narrow to hold text or a symbol (< 0.6 em).
    paths: list[Drawn] = [
        rectangle(100.0, 100.0, 115.0, 115.0),
        {"points": [(95.0, 111.0), (160.0, 111.0)]},
    ]
    assert frame_at((107.5, 105.0), frames_of(paths)) == "box"


def test_an_oblique_frame_near_a_slightly_turned_long_line_is_found() -> None:
    # A long line at 91.74 degrees sets a local direction; a 15 pt frame side at 90.0 degrees
    # joins it (0.46 pt lean) and must remain a valid edge in oblique axes (91.74, 149.15)
    # because its perpendicular stray is unchanged by the basis angle.
    frame_along = drawn.unit(149.15)
    origin = (300.0, 200.0)

    def point(a: float, b: float) -> tuple[float, float]:
        return (origin[0] + a * frame_along[0], origin[1] + a * frame_along[1] + b)

    paths: list[Drawn] = [
        {"points": [point(0, 0), point(80, 0)]},
        {"points": [point(0, 15), point(80, 15)]},
    ]
    for a in (0, 20, 60, 80):
        paths.append({"points": [point(a, 0), point(a, 15)]})
    # Long lines at 91.74 degrees passing nearby (longer than the 15 pt vertical frame dividers).
    turn = drawn.unit(91.74)
    for offset in (-20.0, -16.0):
        start = (origin[0] + offset, origin[1] - 100.0)
        end = (start[0] + 440.0 * turn[0], start[1] + 440.0 * turn[1])
        paths.append({"points": [start, end]})
    assert frame_at(point(40, 7.5), frames_of(paths)) == "group"
