"""The revision check: a drawing's revision block read as a ruled table, and its letters, dates
and title-block revision checked against the rules of DOD-STD-100D(AR), Engineering Drawing
Practices (US Army, 1987, approved for public release). Nothing is corrected: each finding is
shown to the person checking the drawing.

- Letters (503.2): upper-case letters in alphabetical order, never I, O, Q, S or Z; after Y
  comes AA, then AB, and after AY comes BA; at most two characters. X is used only in the
  standard's appendix E series: X0 (written with a zero, often slashed) when the drawing is
  prepared, then XA, XB and so on up to production release, which is a dash ("-"); the first
  revision after that is A. The X series takes the same letters as 503.2, and "XX" is not used
  (the appendix does not say; this reading is the narrowest).
- Dates: the standard's YR-MO-DA (504.1.5; a two-digit year below 69 is in the 2000s, the POSIX
  strptime rule), ISO 8601's YYYY-MM-DD, and the US numeric MM/DD/YYYY.
- The block (504.1, figures 500-1 and 500-2): a ruled table of heading cells over one row of
  cells per revision, listed downward. A column is a run of cells with the same sides, each
  directly below the one before; its top cell is its heading. A table is a revision history
  when one column's values all parse as dates and a column left of it holds values shaped like
  revision letters (one or two capitals, a dash, or X0). No heading words are read. The
  approver's initials, right of the date in the standard's figures, have a letter's shape too,
  so the letter column is the nearest letter-shaped column left of the date column.
- Findings: a letter the rules do not allow; a letter that does not follow the one in the row
  above; a date earlier than the row above's; and a title-block revision (a field labelled REV
  or REVISION) that is not the last row's letter. DOD-STD-100D's own title block has no
  revision cell, so the last finding follows common practice, not the standard.

Deferred: drawings drawn as strokes or scans, multi-sheet revision status (505), and a revision
spanning rows with its letter printed once (503.3).
"""

import re
from bisect import bisect_left, bisect_right
from datetime import date
from typing import TypedDict

from drawing_reader import characters, drawn, limits, raster_cells
from drawing_reader.characters import Box
from drawing_reader.elements import Element, page_elements

LETTERS = "ABCDEFGHJKLMNPRTUVWY"
INITIAL = "-"
X_FIRST = ("X0", "XØ")


def two_letter_sequence(letters: str) -> list[str]:
    """The single letters, then every two-letter revision in order: AA to AY, BA to BY..."""
    found = list(letters)
    for first in letters:
        for second in letters:
            found.append(first + second)
    return found


SEQUENCE = two_letter_sequence(LETTERS)
X_SERIES = ["X" + letter for letter in LETTERS]
LETTER_SHAPE = re.compile(r"[A-Z]{1,2}|-|X[0Ø]")
TITLE_LABELS = ("REV", "REVISION")
ROUND = 1  # decimal places: cells from the same snapped lines share their sides exactly


class History(TypedDict):
    """A revision block: its outline (in the coordinates of the cells it was read from), each
    column's heading, the rows of cell texts in column order (top row first), and which columns
    hold the letter and the date."""

    page: int
    box: Box
    headings: list[str]
    rows: list[list[str]]
    letter_column: int
    date_column: int


class Finding(TypedDict):
    kind: str
    row: int  # the row the finding is about, from 0 at the top; the last row for the title
    printed: str


class Check(TypedDict):
    page: int
    history: History
    title_revision: str  # "" when the title block gives none
    findings: list[Finding]


# ---- letters and dates -------------------------------------------------------------------


def valid(revision: str) -> bool:
    return (
        revision == INITIAL or revision in SEQUENCE or revision in X_FIRST or revision in X_SERIES
    )


def following(revision: str) -> list[str]:
    """The revisions that may come next; none for a revision the rules do not allow."""
    if revision == INITIAL:
        return [SEQUENCE[0]]
    if revision in X_FIRST:
        return [X_SERIES[0], INITIAL]
    if revision in X_SERIES:
        index = X_SERIES.index(revision)
        return X_SERIES[index + 1 : index + 2] + [INITIAL]
    if revision in SEQUENCE:
        index = SEQUENCE.index(revision)
        return SEQUENCE[index + 1 : index + 2]
    return []


def parsed_date(text: str) -> date | None:
    text = text.strip()
    iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text)
    short = re.fullmatch(r"(\d{2})-(\d{2})-(\d{2})", text)
    us = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", text)
    if iso:
        year, month, day = (int(g) for g in iso.groups())
    elif short:
        year, month, day = (int(g) for g in short.groups())
        year += 1900 if year >= 69 else 2000
    elif us:
        month, day, year = (int(g) for g in us.groups())
    else:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


# ---- the block as a table ----------------------------------------------------------------


class Column(TypedDict):
    left: float
    right: float
    bands: list[tuple[float, float]]  # each cell's (bottom, top), top cell first
    texts: list[str]


def cell_texts(cells: list[Box], elements: list[Element]) -> list[str]:
    """Each cell's text: the elements whose centres lie inside it, top line first, joined by
    spaces. Elements are sorted by their centre's x, so each cell looks only at its own strip."""
    centres = []
    for e in elements:
        left, bottom, right, top = e["box"]
        centres.append(((left + right) / 2, (bottom + top) / 2, e["text"]))
    centres.sort()
    xs = [c[0] for c in centres]
    texts = []
    for left, bottom, right, top in cells:
        strip = centres[bisect_left(xs, left) : bisect_right(xs, right)]
        inside = [c for c in strip if bottom <= c[1] <= top]
        inside.sort(key=lambda c: (-c[1], c[0]))
        texts.append(" ".join(c[2] for c in inside))
    return texts


def columns(cells: list[Box], texts: list[str]) -> list[Column]:
    """Runs of two or more cells with the same sides, each directly below the one before."""
    by_sides: dict[tuple[float, float], list[tuple[Box, str]]] = {}
    for cell, text in zip(cells, texts, strict=True):
        sides = (round(cell[0], ROUND), round(cell[2], ROUND))
        by_sides.setdefault(sides, []).append((cell, text))
    found: list[Column] = []
    for (left, right), stacked in by_sides.items():
        stacked.sort(key=lambda c: -c[0][3])
        run: list[tuple[Box, str]] = []
        for cell, text in stacked:
            if run and abs(run[-1][0][1] - cell[3]) > drawn.TOUCH:
                found += column_of(left, right, run)
                run = []
            run.append((cell, text))
        found += column_of(left, right, run)
    return found


def column_of(left: float, right: float, run: list[tuple[Box, str]]) -> list[Column]:
    if len(run) < 2:
        return []
    bands = [(round(cell[1], ROUND), round(cell[3], ROUND)) for cell, _ in run]
    return [{"left": left, "right": right, "bands": bands, "texts": [t for _, t in run]}]


def table_of(found: list[Column], centre: Column) -> list[Column]:
    """The columns with the same rows as `centre` that join it side by side, left to right."""
    same = sorted((c for c in found if c["bands"] == centre["bands"]), key=lambda c: c["left"])
    at = same.index(centre)
    start = at
    while start > 0 and abs(same[start - 1]["right"] - same[start]["left"]) <= drawn.TOUCH:
        start -= 1
    end = at
    while end + 1 < len(same) and abs(same[end]["right"] - same[end + 1]["left"]) <= drawn.TOUCH:
        end += 1
    return same[start : end + 1]


def histories(page: int, cells: list[Box], elements: list[Element]) -> list[History]:
    """Every revision block among the page's cells."""
    found = columns(cells, cell_texts(cells, elements))
    by_bands: dict[tuple[tuple[float, float], ...], list[Column]] = {}
    for column in found:
        by_bands.setdefault(tuple(column["bands"]), []).append(column)
    read: list[History] = []
    for column in found:
        if not all(parsed_date(text) for text in column["texts"][1:]):
            continue
        table = table_of(by_bands[tuple(column["bands"])], column)
        date_column = table.index(column)
        letter_column = next(
            (
                i
                for i in range(date_column - 1, -1, -1)
                if all(LETTER_SHAPE.fullmatch(t) for t in table[i]["texts"][1:])
            ),
            None,
        )
        if letter_column is None:
            continue
        rows = []
        for index in range(1, len(column["texts"])):
            rows.append([c["texts"][index] for c in table])
        bottom, top = column["bands"][-1][0], column["bands"][0][1]
        read.append(
            {
                "page": page,
                "box": (table[0]["left"], bottom, table[-1]["right"], top),
                "headings": [c["texts"][0] for c in table],
                "rows": rows,
                "letter_column": letter_column,
                "date_column": date_column,
            }
        )
    return read


# ---- findings ----------------------------------------------------------------------------


def title_revision(fields: list[drawn.Field]) -> str:
    """The value of the title-block field labelled REV or REVISION, or "" if there is none."""
    for field in fields:
        if field["label"]["text"].strip().rstrip(".").upper() in TITLE_LABELS:
            return field["value"]["text"].strip()
    return ""


def findings(history: History, title: str) -> list[Finding]:
    letters = [row[history["letter_column"]] for row in history["rows"]]
    dates = [parsed_date(row[history["date_column"]]) for row in history["rows"]]
    found: list[Finding] = []
    for index, letter in enumerate(letters):
        if not valid(letter):
            found.append({"kind": "letter not allowed", "row": index, "printed": letter})
        elif (
            index > 0 and valid(letters[index - 1]) and letter not in following(letters[index - 1])
        ):
            found.append({"kind": "letter out of sequence", "row": index, "printed": letter})
        earlier = dates[index - 1] if index > 0 else None
        now = dates[index]
        if earlier is not None and now is not None and now < earlier:
            printed = history["rows"][index][history["date_column"]]
            found.append(
                {"kind": "date earlier than the row before", "row": index, "printed": printed}
            )
    if title and letters and title != letters[-1]:
        found.append(
            {"kind": "title block revision differs", "row": len(letters) - 1, "printed": title}
        )
    return found


def block_box(history: History, cells: list[Box]) -> Box:
    """The revision block's full outline, including a spanning title banner cell (such as
    'REVISIONS' or 'ISSUE RECORD') sitting directly above its heading row."""
    left, bottom, right, top = history["box"]
    for cell in cells:
        if (
            abs(cell[1] - top) <= drawn.TOUCH
            and abs(cell[0] - left) <= drawn.TOUCH
            and abs(cell[2] - right) <= drawn.TOUCH
            and cell[3] > top
        ):
            top = max(top, cell[3])
    return (left, bottom, right, top)


def check(data: bytes, elements: list[Element] | None = None) -> list[Check]:
    """Every revision block in the file, with its findings, judged on each page as displayed.
    `elements` are the file's elements when the caller has them (drawn text among them);
    otherwise they are read from its characters. The file is opened only within the reader's
    limits."""
    if elements is None:
        elements = []
        for read_page in characters.read(data):
            elements += page_elements(read_page)
    document = limits.open_pdf(data)
    found: list[Check] = []
    for number, page in enumerate(document, start=1):
        view = drawn.page_view(page)
        shown = [drawn.upright(e, view) for e in elements if e["page"] == number]
        cell_frame = raster_cells.page_cell_frame(page, number, view)
        if cell_frame["degrees"] != 0.0:
            compared: list[Element] = [raster_cells.level_element(e, cell_frame) for e in shown]
        else:
            compared = shown
        title = title_revision(drawn.fields(number, cell_frame["cells"], compared))
        for history in histories(number, cell_frame["cells"], compared):
            found.append(
                {
                    "page": number,
                    "history": history,
                    "title_revision": title,
                    "findings": findings(history, title),
                }
            )
    return found
