"""The revision check: DOD-STD-100D(AR)'s letter sequence and X series, the date forms, the
revision block read as a ruled table without heading words, and each finding, with planted
errors caught and a bounded run at the cell limit."""

import time
from datetime import date

import pytest

from drawing_reader import revisions
from drawing_reader.characters import Box
from drawing_reader.drawn import Field
from drawing_reader.elements import Element

# Letters 503.2 allows, in order: no I, O, Q, S or Z, and X only in the appendix's X series.
ALPHABET = "ABCDEFGHJKLMNPRTUVWY"


def test_the_sequence_has_twenty_letters_then_two_letter_revisions() -> None:
    assert revisions.SEQUENCE[:20] == list(ALPHABET)
    assert revisions.SEQUENCE[20:23] == ["AA", "AB", "AC"]
    assert len(revisions.SEQUENCE) == 20 + 20 * 20


@pytest.mark.parametrize("revision", ["A", "H", "J", "Y", "AA", "AY", "BA", "YY", "-", "X0", "XA"])
def test_allowed_revisions(revision: str) -> None:
    assert revisions.valid(revision)


@pytest.mark.parametrize(
    "revision", ["I", "O", "Q", "S", "Z", "X", "AI", "AZ", "XX", "AAA", "a", "", "A1"]
)
def test_excluded_or_malformed_revisions(revision: str) -> None:
    assert not revisions.valid(revision)


@pytest.mark.parametrize(
    ("revision", "next_ones"),
    [
        ("A", ["B"]),
        ("H", ["J"]),
        ("N", ["P"]),
        ("R", ["T"]),
        ("Y", ["AA"]),
        ("AY", ["BA"]),
        ("YY", []),
        ("-", ["A"]),
        ("X0", ["XA", "-"]),
        ("XA", ["XB", "-"]),
        ("XY", ["-"]),
        ("I", []),
    ],
)
def test_the_revision_that_may_follow(revision: str, next_ones: list[str]) -> None:
    assert revisions.following(revision) == next_ones


@pytest.mark.parametrize(
    ("text", "when"),
    [
        ("77-06-01", date(1977, 6, 1)),  # DOD-STD-100D's YR-MO-DA
        ("05-11-30", date(2005, 11, 30)),  # two-digit years below 69 are in the 2000s (POSIX)
        ("2024-03-05", date(2024, 3, 5)),  # ISO 8601
        ("03/05/2024", date(2024, 3, 5)),  # US month/day/year
    ],
)
def test_date_forms(text: str, when: date) -> None:
    assert revisions.parsed_date(text) == when


@pytest.mark.parametrize("text", ["2024-02-30", "13/01/2024", "2024-3-5", "MAR 2024", "A", ""])
def test_not_dates(text: str) -> None:
    assert revisions.parsed_date(text) is None


def element(text: str, cell: Box) -> Element:
    left, bottom, right, top = cell
    middle = (bottom + top) / 2
    return {
        "page": 1,
        "text": text,
        "box": (left + 1, middle - 3, right - 1, middle + 3),
        "size": 7.0,
        "callout": False,
    }


def block(rows: list[list[str]], headings: list[str]) -> tuple[list[Box], list[Element]]:
    """A ruled revision block as cells and elements: a title cell over a heading row over one
    row per revision, columns 30, 200, 60 and 40 points wide."""
    widths = [30.0, 200.0, 60.0, 40.0]
    top = 500.0
    cells: list[Box] = [(100.0, top - 15, 100.0 + sum(widths), top)]
    elements = [element("REVISIONS", cells[0])]
    y = top - 15
    for texts in [headings, *rows]:
        x = 100.0
        for width, text in zip(widths, texts, strict=True):
            cell = (x, y - 20, x + width, y)
            cells.append(cell)
            if text:
                elements.append(element(text, cell))
            x += width
        y -= 20
    return cells, elements


HEADINGS = ["LTR", "DESCRIPTION", "DATE", "APPROVED"]
ROWS = [
    ["A", "INITIAL RELEASE", "2024-01-02", "JS"],
    ["B", "BORE WAS 12.0", "2024-02-10", "KM"],
    ["C", "ADDED NOTE 3", "2024-03-01", "JS"],
]


def test_a_ruled_block_is_read_by_its_columns_without_heading_words() -> None:
    cells, elements = block(ROWS, ["W", "X", "Y", "Z"])
    found = revisions.histories(1, cells, elements)
    assert len(found) == 1
    assert found[0]["rows"] == ROWS
    assert found[0]["letter_column"] == 0
    assert found[0]["date_column"] == 2
    assert found[0]["headings"] == ["W", "X", "Y", "Z"]
    # The heading row's top to the last row's bottom; the title cell above spans no column.
    assert found[0]["box"] == (100.0, 405.0, 430.0, 485.0)
    # The full block outline extends up over the spanning title banner cell ("REVISIONS").
    assert revisions.block_box(found[0], cells) == (100.0, 405.0, 430.0, 500.0)


def test_initials_right_of_the_date_are_not_taken_for_the_letter() -> None:
    rows = [[r[3], r[1], r[2], r[0]] for r in ROWS]  # initials first, letters last
    cells, elements = block(rows, HEADINGS)
    found = revisions.histories(1, cells, elements)
    assert found[0]["letter_column"] == 0
    rows = [[r[1], r[0], r[2], r[3]] for r in ROWS]  # letters, then the date, then initials
    cells, elements = block(rows, HEADINGS)
    assert revisions.histories(1, cells, elements)[0]["letter_column"] == 1


def test_no_history_without_a_date_column_or_a_letter_column() -> None:
    undated = [[r[0], r[1], "SEE NOTE", r[3]] for r in ROWS]
    assert revisions.histories(1, *block(undated, HEADINGS)) == []
    unlettered = [["ONE", r[1], r[2], "LONG NAME"] for r in ROWS]
    assert revisions.histories(1, *block(unlettered, HEADINGS)) == []


def test_a_block_with_a_wrong_letter_is_still_read_so_the_finding_can_be_made() -> None:
    rows = [ROWS[0], ROWS[1], ["I", "ADDED NOTE 3", "2024-03-01", "JS"]]
    found = revisions.histories(1, *block(rows, HEADINGS))
    assert [f["kind"] for f in revisions.findings(found[0], "")] == ["letter not allowed"]


def kinds(rows: list[list[str]], title: str = "") -> list[str]:
    history = revisions.histories(1, *block(rows, HEADINGS))[0]
    return [f["kind"] for f in revisions.findings(history, title)]


def test_a_clean_block_has_no_finding() -> None:
    assert kinds(ROWS, "C") == []


def test_a_skipped_letter_is_found() -> None:
    rows = [ROWS[0], ROWS[1], ["D", "ADDED NOTE 3", "2024-03-01", "JS"]]
    assert kinds(rows) == ["letter out of sequence"]


def test_a_date_earlier_than_the_row_before_is_found() -> None:
    rows = [ROWS[0], ["B", "BORE WAS 12.0", "2024-03-01", "KM"], ["C", "X", "2024-02-10", "JS"]]
    assert kinds(rows) == ["date earlier than the row before"]


def test_a_title_block_revision_that_is_not_the_last_row_is_found() -> None:
    assert kinds(ROWS, "B") == ["title block revision differs"]


def test_the_x_series_then_the_dash_then_a() -> None:
    rows = [
        ["X0", "PREPARED", "86-01-05", "JS"],
        ["XA", "NOR 1234", "86-03-01", "JS"],
        ["-", "PRODUCT BASELINE", "86-06-01", "KM"],
        ["A", "BORE WAS 12.0", "87-01-02", "KM"],
    ]
    assert kinds(rows, "A") == []


def test_the_title_block_revision_is_read_from_its_field() -> None:
    cell = (0.0, 0.0, 30.0, 20.0)
    value = element("G", cell)
    field: Field = {"page": 1, "label": element("REV", cell), "value": value, "cell": cell}
    other: Field = {"page": 1, "label": element("SCALE", cell), "value": value, "cell": cell}
    assert revisions.title_revision([other, field]) == "G"
    assert revisions.title_revision([other]) == ""


def test_attack_a_grid_at_the_meeting_limit_is_read_in_bounded_time() -> None:
    side = 140  # 141 lines each way meet at 19,881 points, within the 20,000 limit
    cells: list[Box] = []
    elements: list[Element] = []
    for i in range(side):
        for j in range(side):
            cell = (i * 10.0, j * 10.0, i * 10.0 + 10, j * 10.0 + 10)
            cells.append(cell)
            elements.append(element("A" if i % 2 else "2024-01-02", cell))
    started = time.perf_counter()
    revisions.histories(1, cells, elements)
    assert time.perf_counter() - started < 2.0
