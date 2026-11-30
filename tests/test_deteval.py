"""DetEval's matches, each with a case that must fail: a box swallowing the page, a box missing
most of a text, and boxes too large for the piece of text they hold."""

from drawing_reader import deteval


def rect(x0: float, y0: float, x1: float, y1: float) -> deteval.Polygon:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_overlap_of_turned_and_upright_squares() -> None:
    diamond = [(5.0, 0.0), (10.0, 5.0), (5.0, 10.0), (0.0, 5.0)]
    assert deteval.area(diamond) == 50.0
    assert abs(deteval.overlap(diamond, rect(0, 0, 5, 10)) - 25.0) < 1e-9
    assert deteval.overlap(rect(0, 0, 1, 1), rect(2, 2, 3, 3)) == 0.0


def test_one_to_one_needs_the_text_mostly_inside_a_box_not_much_larger() -> None:
    text = rect(0, 0, 100, 10)
    assert deteval.found([text], [rect(-2, -2, 102, 12)]) == [True]
    assert deteval.found([text], [rect(0, 0, 60, 10)]) == [False]  # area recall 0.6
    assert deteval.found([text], [rect(-100, -100, 200, 200)]) == [False]  # area precision 0.01


def test_a_line_box_holding_a_number_and_its_note_finds_both() -> None:
    number, note = rect(0, 0, 10, 10), rect(15, 0, 100, 10)
    assert deteval.found([number, note], [rect(-1, -1, 101, 11)]) == [True, True]


def test_a_text_cut_over_two_boxes_is_found_but_not_by_boxes_twice_its_size() -> None:
    text = rect(0, 0, 100, 10)
    assert deteval.found([text], [rect(0, 0, 50, 10), rect(50, 0, 100, 10)]) == [True]
    assert deteval.found([text], [rect(0, -40, 50, 50), rect(50, -40, 100, 50)]) == [False]


def test_a_box_touching_no_text_is_stray() -> None:
    assert deteval.stray([rect(0, 0, 10, 10)], [rect(5, 5, 20, 20), rect(50, 50, 60, 60)]) == [
        False,
        True,
    ]


def text(x0: float, x1: float, baseline: float, count: int, size: float = 10.0) -> deteval.Text:
    corners = [(x0, baseline - 2), (x1, baseline - 2), (x1, baseline + 8), (x0, baseline + 8)]
    points = deteval.pseudo_characters(corners, (1.0, 0.0), (0.0, 1.0), count)
    return {"points": points, "direction": (1.0, 0.0), "offset": baseline, "size": size}


def test_pseudo_characters_follow_a_sheared_plane() -> None:
    corners = [(0.0, 0.0), (40.0, 0.0), (45.0, 10.0), (5.0, 10.0)]  # up leans by 26.6 degrees
    up = (0.4472135955, 0.894427191)
    points = deteval.pseudo_characters(corners, (1.0, 0.0), up, 4)
    assert [round(x, 6) for x, _ in points] == [7.5, 17.5, 27.5, 37.5]
    assert all(abs(y - 5.0) < 1e-6 for _, y in points)


def test_a_letter_inside_a_widened_box_is_found_by_its_characters() -> None:
    letter = text(0, 8, 0, 1)
    wide = rect(-6, -8, 14, 14)  # more than 2.5 times the letter: DetEval's area precision fails
    assert deteval.found([[(0, -2), (8, -2), (8, 8), (0, 8)]], [wide]) == [False]
    assert deteval.found_by_characters([letter], [wide]) == [True]


def test_a_box_over_two_note_lines_or_the_whole_page_finds_neither() -> None:
    first, second = text(0, 100, 0, 20), text(0, 100, -14, 20)  # 1.4 ems apart
    assert deteval.found_by_characters([first, second], [rect(-2, -20, 102, 12)]) == [False, False]
    assert deteval.found_by_characters([first, second], [rect(-500, -500, 500, 500)]) == [
        False,
        False,
    ]
    assert deteval.found_by_characters([first, second], [rect(-2, -4, 102, 10)]) == [True, False]


def test_stacked_tolerances_are_on_their_values_line() -> None:
    value, upper, lower = text(0, 30, 0, 4), text(32, 50, 3.8, 4), text(32, 50, -3.8, 4)
    assert deteval.found_by_characters([value, upper, lower], [rect(-2, -8, 52, 14)]) == [True] * 3
