"""The sheet graph: links between a drawing's entries, each drawn by a drafting rule from the
entries' text and the sheet's line work, never by a model. A link never changes an entry's text
and never adds an entry. It is evidence for the person; it is a check, as a rule that finds no
other end gives a finding; and where it decides, it gives an entry its role.

Links, each from a published rule:
- "datum": a datum reference in a feature control frame to the datum feature with the same
  letter anywhere in the file. ISO 1101:2004, 6.1: a frame's compartments hold, from left to
  right, the characteristic's symbol, the tolerance value (preceded by a diameter sign for a
  circular or cylindrical zone) and, if applicable, the letters identifying the datum. A frame's
  row is a run of cells of one group, side by side with equal heights in one pair of axes, so a
  frame on an isometric plane is read in its own axes. A datum reference is a cell's letters (or
  a common datum such as "A-B") after the row's tolerance value, with only datum cells between.
  A datum feature is a letter alone in a lone box: every development sheet draws the datum
  feature symbol so (ISO 1101's clause 9 and ISO 5459, which define it, were not read).
- "view": a cross-reference ("SEE DETAIL D" or "REFER TO DETAIL D") to the only view label with
  the same identifier and compatible kind. The label may be typed ("DETAIL D" over its scale,
  as KSC-GP-435 Vol I Rev H Figure A4 shows it) or bare with a scale ("D (2:1)"). KSC-GP-435 2.7
  f and h: a cross-reference points to its view, and one identifying letter names one view.
- "flag note": a note number inside a flag on the field of the drawing to the numbered note
  with that number. KSC-GP-435 2.6 k: "Specific drawing notes may be referenced by placing a
  note number within a flag located on the field of the drawing where the specific note
  applies." A flag is a triangle or KSC-GP-435's pointed box (Figure A2): a closed outline of
  three or five sides that is no cell. A circle round a number is a find number, not a flag. A
  note number may carry a letter ("1A", 2.6 j).
- "flag callout": the same flag to the callout it stands after on its line.

Findings: a datum reference with no datum feature; a frame whose characteristic, where it is
printed as a character, breaks ISO 1101:2004 Table 1 ("datum needed"); a flag with no note; a
note flagged in its list with no flag on the field; a cross-reference to no view; one letter
naming two views.

Roles, only where a link decides: a linked datum feature is an item; a linked cross-reference,
view label and flag on the field are sheet text.

The work on each page is counted with its framing work (`limits.check_framing`), so a page that
would take too long is refused.
"""

import math
import re
from collections.abc import Sequence
from typing import Any, TypedDict

from drawing_reader import drawn, drawn_symbols, limits, raster_cells, symbol_shapes
from drawing_reader.characters import Box, Char, Point, TextObject
from drawing_reader.characters import Page as CharacterPage
from drawing_reader.elements import Element
from drawing_reader.symbol_shapes import Subpath

DATUM_CELL = re.compile(r"[A-Z]{1,2}(?:-[A-Z]{1,2})*")
FEATURE = re.compile(r"[A-Z]{1,2}")
# ISO 1101:2004 6.1: the tolerance value, after a diameter sign for a circular or cylindrical
# zone (S before it for a spherical one). Only modifiers may follow it: the circled letters
# (projected zone, maximum and least material, free state, envelope; tangent plane and unequal
# zone as NIST's sheets print them), ISO 1101's lettered ones (common zone, minor, major and
# pitch diameter, any cross-section, not convex), statistical tolerance, and a projected zone's
# height. A circled letter drawn as a letter inside a drawn circle reads as the plain letter.
# A date ("26-01-15") or a scale ("1:2") is no tolerance value.
NUMBER = r"\d*[.,]?\d+"
LETTER_MODIFIER = r"(?:[ⓂⓁⓅⒻⒺⓉⓊ]|[MLPFETU]|ST|CZ|LD|MD|PD|ACS|NC|⟨ST⟩)"
# Numbers written one after another without a space form one run, read as a whole. Matching each
# number of such a run apart split a run of digits every possible way: 22 digits that did not
# match took two minutes, and one NASA GSFC sheet ten. The language is the same: a value, then
# a number after a space or a modifier, which a number may follow directly.
NUMBER_RUN = r"[.,]?\d+(?:[.,]\d+)*"
TOLERANCE = re.compile(
    rf"(?:S?[⌀Ø∅] ?)?{NUMBER_RUN}(?: {NUMBER_RUN}| ?{LETTER_MODIFIER}(?:{NUMBER_RUN})?)*"
)
VIEW_KIND = r"DETAIL|VIEW|SECTION"
VIEW_IDENTIFIER = r"[A-Z]{1,2}(?:-[A-Z]{1,2})?"
VIEW_RATIO = rf"{NUMBER} ?: ?{NUMBER}"
CROSS_REFERENCE = re.compile(rf"(?:SEE|REFER TO) ({VIEW_KIND}) ({VIEW_IDENTIFIER})")
VIEW_LABEL = re.compile(
    rf"({VIEW_KIND}) ({VIEW_IDENTIFIER})(?: SCALE (?:{VIEW_RATIO}|{NUMBER}))?"
    rf"|({VIEW_IDENTIFIER}) ?\({VIEW_RATIO}\)"
)
FLAG_NUMBER = re.compile(r"\d{1,2}[A-Z]?")
JOINED_NUMBER = re.compile(r"(\d{1,2})\. +.*")
# ISO 1101:2004 Table 1, "Datum needed", by the characteristic's character (Unicode's names:
# STRAIGHTNESS, FLATNESS, WHITE CIRCLE, CYLINDRICITY, ARC, SEGMENT, PARALLEL TO, UP TACK,
# PERPENDICULAR, ANGLE, POSITION INDICATOR, BULLSEYE, SYMMETRY, NORTH EAST ARROW, TOTAL RUNOUT).
# The profiles need none as form tolerances and one as orientation or location tolerances, and
# position needs "yes or no", so those three are "either". Concentricity and coaxiality share
# their symbol.
DATUM_NEEDED = {
    "⏤": ("straightness", "no"),
    "⏥": ("flatness", "no"),
    "○": ("roundness", "no"),
    "⌭": ("cylindricity", "no"),
    "⌒": ("profile any line", "either"),
    "⌓": ("profile any surface", "either"),
    "∥": ("parallelism", "yes"),
    "⊥": ("perpendicularity", "yes"),
    "⟂": ("perpendicularity", "yes"),
    "∠": ("angularity", "yes"),
    "⌖": ("position", "either"),
    "◎": ("concentricity or coaxiality", "yes"),
    "⌯": ("symmetry", "yes"),
    "↗": ("circular run-out", "yes"),
    "⌰": ("total run-out", "yes"),
}
LETTER_KINDS = ("waits", "for role")  # the kinds unread letters, numbers and captions are left
CALLOUT_KINDS = ("dimension", "thread", "hardness", "surface texture", "note")
LEVEL = 0.6  # ems: how far apart two tops may be for texts to stand on one line
BESIDE = 6.0  # ems: how far right of its number a note may start (as `structure.BESIDE`)
FLAG_REACH = 3.0  # ems: how far right of its callout's end a flag may stand
PLACES = 3  # decimals a box is rounded to when entries are looked up by box
# The circled letters a frame's modifiers are (ISO 1101:2004 and NIST's sheets, as LETTER_MODIFIER).
CIRCLED = {"M": "Ⓜ", "L": "Ⓛ", "P": "Ⓟ", "F": "Ⓕ", "E": "Ⓔ", "T": "Ⓣ", "U": "Ⓤ"}
DIAMETERS = ("⌀", "Ø", "ø", "∅")  # how texts write a diameter sign
INSET = 0.5  # pt: how far inside its compartment's sides a symbol's line work must lie
SAME_FRAME = 0.5  # the least share of the smaller box two rows overlap by to be one frame


class End(TypedDict):
    text: str
    page: int
    box: Box  # page space, as the entry's


class Link(TypedDict):
    kind: str  # "datum", "view", "flag note" or "flag callout"
    source: End
    target: End


class Role(TypedDict):
    end: End
    kind: str
    field: str


class Tolerance(TypedDict):
    """A feature control frame read whole: its characteristic, then its compartments from the
    tolerance value on, joined by bars as keys write them ("⌖ ⌀0.1Ⓜ|A|B|C")."""

    text: str
    page: int
    box: Box  # page space, the row's
    # Each of its cells' four corners in page space: on a sheared plane the upright box round a
    # frame covers its neighbours, so what lies in the frame is told by its cells.
    cells: list[list[Point]]
    parts: dict[str, str]  # characteristic, tolerance (the value's compartment), datums
    symbols: list[drawn_symbols.Reading]  # the readings of its symbols drawn as lines


class Graph(TypedDict):
    links: list[Link]
    findings: list[str]
    roles: list[Role]
    tolerances: list[Tolerance]
    symbols: list[drawn_symbols.Reading]  # every region read, kept or not, for the person


class Entryish(TypedDict):
    """What the graph reads of a checklist entry."""

    kind: str
    field: str
    text: str
    page: int
    box: Box


class Marks(TypedDict):
    """The file's ends, by what they are."""

    references: list[tuple[str, End]]  # each letter a frame cites, with its cell's text
    features: dict[str, list[End]]
    frames: list[tuple[str, list[str], End]]  # characteristic character, letters, its cell
    crosses: list[tuple[str, str, End]]  # identifier, kind, source
    labels: dict[str, list[tuple[str | None, End]]]  # by identifier, None for a bare caption
    field_flags: list[tuple[str, End, End | None]]  # number, flag, the callout it follows
    list_flags: list[str]
    notes: dict[str, End]  # note number to its note
    tolerances: list[Tolerance]
    composites: list[tuple[Box, float, Tolerance]]  # shared compartment, row's top, the row
    symbols: list[drawn_symbols.Reading]


class Page(TypedDict):
    """One page as the graph reads it: its number, frames, displayed elements and entries."""

    number: int
    view: drawn.View
    frames: drawn.Frames
    shown: list[Element]
    chars: list[tuple[str, Point]]  # each visible character and its centre, as displayed
    entries: list[Entryish]
    uprights: list[Entryish]
    by_box: dict[Box, Entryish]
    rows: set[tuple[Any, ...]]  # the frame rows read so far
    frame_rows: list[tuple[Point, float]]  # each frame row read so far: its centre, half height
    pdf: Any  # the page, for its line work and render, taken only when a frame needs them
    line_work: list[Subpath] | None
    # The most recent frame axes and the page's line work merged in them, reused while rows
    # share one plane; one entry only, so the extra memory stays bounded and no page reuses
    # another's.
    basis_lines: tuple[tuple[float, float], list[drawn.Edge]] | None
    render: drawn_symbols.Render | None
    regions: int  # symbol regions read on the page so far
    symbols_read: bool  # whether symbols drawn as lines are read (off for comparisons)
    region_readings: dict[tuple[Any, ...], drawn_symbols.Reading]  # by axes and region


def read(
    data: bytes,
    elements: list[Element],
    chars: dict[int, list[Char]],
    entries: Sequence[Entryish],
    drawn_symbols_read: bool = True,
) -> Graph:
    """The file's links, findings and roles. `elements` are the file's elements and `chars` its
    characters by page (page space); `entries` the checklist entries that passed the location
    check, the only ones a link can end at or a role can change."""
    marks: Marks = {
        "references": [],
        "features": {},
        "frames": [],
        "crosses": [],
        "labels": {},
        "field_flags": [],
        "list_flags": [],
        "notes": {},
        "tolerances": [],
        "composites": [],
        "symbols": [],
    }
    document = limits.open_pdf(data)
    for number, pdf_page in enumerate(document, start=1):
        on_page = [e for e in elements if e["page"] == number]
        kept = [e for e in entries if e["page"] == number]
        if on_page and kept:
            page = page_of(number, pdf_page, on_page, chars.get(number, []), kept)
            page["symbols_read"] = drawn_symbols_read
            for element, shown in zip(on_page, page["shown"], strict=True):
                element_marks(element, shown, page, marks)
    return linked(marks)


def page_of(
    number: int,
    pdf_page: Any,
    elements: list[Element],
    chars: list[Char],
    entries: list[Entryish],
) -> Page:
    view = drawn.page_view(pdf_page)
    shown_chars = []
    for char in chars:
        if char["visible"] and char["text"].strip():
            box = drawn.turned(char["box"], view)
            shown_chars.append((char["text"], ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)))
    return {
        "number": number,
        "view": view,
        "frames": raster_cells.page_frames(pdf_page, number, view),
        "shown": [drawn.upright(e, view) for e in elements],
        "chars": shown_chars,
        "entries": entries,
        "uprights": [{**e, "box": drawn.turned(e["box"], view)} for e in entries],
        "by_box": {rounded(e["box"]): e for e in entries},
        "rows": set(),
        "frame_rows": [],
        "pdf": pdf_page,
        "line_work": None,
        "basis_lines": None,
        "render": None,
        "regions": 0,
        "symbols_read": True,
        "region_readings": {},
    }


def rounded(box: Box) -> Box:
    return (
        round(box[0], PLACES),
        round(box[1], PLACES),
        round(box[2], PLACES),
        round(box[3], PLACES),
    )


def count(page: Page, work: int) -> None:
    page["frames"]["work"] += work
    limits.check_framing(page["frames"]["work"], page["number"])


def element_marks(element: Element, shown: Element, page: Page, marks: Marks) -> None:
    """Adds what the element is to `marks`, if it is an end of any link."""
    text = " ".join(element["text"].split())
    end: End = {"text": element["text"], "page": page["number"], "box": element["box"]}
    joined = JOINED_NUMBER.fullmatch(text)
    if joined:
        note = note_holding(element, page)
        if note is not None:
            marks["notes"].setdefault(joined.group(1), end_of(note))
    entry = page["by_box"].get(rounded(element["box"]))
    if entry is None:
        return
    if entry["kind"] == "number":
        note = note_beside(shown, page)
        if note is not None:
            marks["notes"].setdefault(entry["text"].rstrip("."), end_of(note))
    elif entry["kind"] not in LETTER_KINDS:
        return
    cross = CROSS_REFERENCE.fullmatch(text)
    if cross and entry["kind"] in LETTER_KINDS:
        kind, identifier = cross.groups()
        marks["crosses"].append((identifier, kind, end))
        return
    label = VIEW_LABEL.fullmatch(text)
    if label and entry["kind"] in LETTER_KINDS:
        kind, typed_identifier, bare_identifier = label.groups()
        marks["labels"].setdefault(typed_identifier or bare_identifier, []).append((kind, end))
        return
    framing_marks(text, end, entry, shown, page, marks)


def framing_marks(
    text: str, end: End, entry: Entryish, shown: Element, page: Page, marks: Marks
) -> None:
    """The ends that need what frames the text: flags, datum features, and the frames whose
    compartments hold a letter, a tolerance value or a characteristic."""
    letters = DATUM_CELL.fullmatch(text) is not None
    flag = FLAG_NUMBER.fullmatch(text) is not None
    value = TOLERANCE.fullmatch(text.replace(" ", "")) is not None
    if not (letters or flag or value or text in DATUM_NEEDED):
        return
    found = drawn.framed(shown["box"], shown["size"], page["frames"])
    if found is None:
        return
    if found["kind"] == "symbol":
        outline = found["outline"]
        if flag and outline is not None and drawn.sides(outline) in drawn.FLAG_SIDES:
            if entry["kind"] == "number":
                marks["list_flags"].append(text)
            else:
                marks["field_flags"].append((text, end, callout_before(shown, page)))
        return
    if entry["kind"] not in LETTER_KINDS:
        return
    if found["kind"] == "box":
        if FEATURE.fullmatch(text):
            marks["features"].setdefault(text, []).append(end)
        return
    frame_marks(found, page, marks)


# ---- frames ------------------------------------------------------------------------------


class Frame(TypedDict):
    characteristic: int | None  # the compartment holding its characteristic as a character
    value: int  # the compartment holding the tolerance value
    datum: list[int]  # the compartments holding datum letters


def frame_marks(found: drawn.Framed, page: Page, marks: Marks) -> None:
    """Reads the found cell's row once, as a frame if its compartments read as one. The first
    time a frame is read on the page (the same frame can be found in two near pairs of axes),
    the symbols drawn as lines in it are read too (`drawn_marks`)."""
    cells = row(found, page)
    key = (found["basis"], tuple(cells))
    if key in page["rows"]:
        return
    page["rows"].add(key)
    texts = [compartment(cell, found, page) for cell in cells]
    frame = frame_of(texts)
    if frame is None:
        if page["symbols_read"]:
            unread_frame(texts, cells, found, page, marks)
        return
    letters: list[str] = []
    for index in frame["datum"]:
        box = page_box(cells[index], found, page)
        end: End = {"text": texts[index], "page": page["number"], "box": box}
        for letter in texts[index].split("-"):
            marks["references"].append((letter, end))
            letters.append(letter)
    at = frame["characteristic"]
    if at is not None:
        box = page_box(cells[at], found, page)
        end = {"text": texts[at], "page": page["number"], "box": box}
        marks["frames"].append((texts[at], letters, end))
    # The row's own bottom and top: a composite frame's symbol compartment spans its rows.
    whole_box = page_box((cells[0][0], cells[-1][1], cells[-1][2], cells[-1][3]), found, page)
    if not new_row(cells, found, page):
        return
    if page["symbols_read"]:
        drawn_marks(frame, texts, cells, found, page, marks, letters, whole_box)


def new_row(cells: list[Box], found: drawn.Framed, page: Page) -> bool:
    """Whether the row is read here for the first time on the page, recording it. The same row
    found again in a near pair of axes has the same centre on the page; a page box cannot tell,
    as upright boxes round stacked rows on a sheared plane overlap."""
    along, across = drawn.unit(basis_of(found)[0]), drawn.unit(basis_of(found)[1])
    u = (cells[0][0] + cells[-1][2]) / 2
    v = (cells[-1][1] + cells[-1][3]) / 2
    centre = (u * along[0] + v * across[0], u * along[1] + v * across[1])
    half = (cells[-1][3] - cells[-1][1]) / 2
    for other, other_half in page["frame_rows"]:
        if math.dist(centre, other) < min(half, other_half):
            return False
    page["frame_rows"].append((centre, half))
    return True


def unread_frame(
    texts: list[str], cells: list[Box], found: drawn.Framed, page: Page, marks: Marks
) -> None:
    """A row that reads as no frame because its tolerance value was not read (on drawn pages, a
    line the text readers did not agree on, often for the symbols drawn in it), read from its
    line work. ISO 1101:2004 6.1 puts the symbol's compartment first and the value's second,
    and ISO 7083:1983 draws the first square, its side the frame's height, so the value's
    compartment is the first starting that far along (measured on dev frames: 1.00-1.08 heights
    on layout E, 1.01-1.5 on NIST FTC 07; a symbol drawn as lines can split the first into
    several cells). The symbol's compartment holds no characters, every compartment after the
    value's holds datum letters or nothing, and both symbol readers name one of the fourteen
    characteristics there. Its symbols are read for the person. With its value unread it is no
    tolerance, and neither the datum rule nor a link comes from it."""
    height = cells[-1][3] - cells[-1][1]
    value = None
    for index in range(1, len(cells)):
        if cells[index][0] >= cells[0][0] + height - drawn.SNAP:
            value = index
            break
    if value is None or any(texts[:value]):
        return
    for text in texts[value + 1 :]:
        if text and not DATUM_CELL.fullmatch(text):
            return
    frame: Frame = {"characteristic": None, "value": value, "datum": []}
    reading = symbol_region(frame, cells, found, page)
    if reading is None or reading["kept"] not in DATUM_NEEDED:
        return
    if not new_row(cells, found, page):
        return
    readings = [reading]
    for cell in cells[value:]:
        drawn_compartment(cell, found, page, readings)
    marks["symbols"] += [r for r in readings if all(r is not s for s in marks["symbols"])]


def drawn_marks(
    frame: Frame,
    texts: list[str],
    cells: list[Box],
    found: drawn.Framed,
    page: Page,
    marks: Marks,
    letters: list[str],
    whole_box: Box,
) -> None:
    """The symbols drawn as lines in a frame: its characteristic, when its compartment holds no
    characters, and any in the compartments from the tolerance value on. A characteristic both
    readers agree on is the frame's, so ISO 1101's datum rule applies to it. A frame whose every
    compartment is read, characteristic included, is a tolerance."""
    readings: list[drawn_symbols.Reading] = []
    characteristic = None
    at = frame["characteristic"]
    # A row that stops before the frame's end (a cell the finder missed) is read in part only:
    # its datums would be short, so neither the datum rule nor a tolerance may come from it.
    ended = row_ends(cells, found, page)
    # Every compartment from the value on holds text, or the frame is read in part: an empty
    # datum compartment would make its datums short.
    ended = ended and all(texts[i] for i in range(frame["value"], len(cells)))
    if at is not None:
        characteristic = texts[at]
    else:
        reading = symbol_region(frame, cells, found, page)
        if reading is not None:
            readings.append(reading)
            # Only a geometric characteristic is a frame's (ISO 1101 Table 1): any other symbol
            # read there is no symbol, and leaves the frame unread.
            if reading["kept"] in DATUM_NEEDED:
                characteristic = reading["kept"]
            else:
                reading["kept"] = None
        if characteristic is not None and reading is not None and ended:
            end: End = {"text": characteristic, "page": page["number"], "box": reading["box"]}
            marks["frames"].append((characteristic, letters, end))
    read_texts = list(texts)
    whole = True
    for index in range(frame["value"], len(cells)):
        read_texts[index], read_whole = drawn_compartment(cells[index], found, page, readings)
        whole = whole and read_whole
    marks["symbols"] += [r for r in readings if all(r is not s for s in marks["symbols"])]
    read_frame = frame_of(read_texts)
    if characteristic is None or not whole or read_frame is None or not ended:
        return
    last = read_frame["datum"][-1] if read_frame["datum"] else read_frame["value"]
    if last != len(cells) - 1:
        return
    value = read_frame["value"]
    tolerance: Tolerance = {
        "text": f"{characteristic} {'|'.join(read_texts[value:])}",
        "page": page["number"],
        "box": whole_box,
        "cells": [page_outline(cell, found, page) for cell in cells],
        "parts": {
            "characteristic": characteristic,
            "tolerance": read_texts[value],
            "datums": "|".join(read_texts[value + 1 :]),
        },
        "symbols": readings,
    }
    first = cells[0]
    if abs(first[1] - cells[-1][1]) > drawn.SNAP or abs(first[3] - cells[-1][3]) > drawn.SNAP:
        # Its symbol compartment spans more than the row: one row of a composite frame.
        shared = page_box(first, found, page)
        marks["composites"].append((shared, drawn.turned(whole_box, page["view"])[3], tolerance))
        return
    marks["tolerances"].append(tolerance)


def composites(marks: Marks) -> list[Tolerance]:
    """Each composite frame whose rows were all read whole, as one tolerance, upper row first,
    as keys write it ("⌓ .04|A|B|C / ⌓ .01|A"). Rows group by the compartment they share; a
    row read alone is no frame's whole reading, so it is left out (its cells wait)."""
    groups: list[list[tuple[Box, float, Tolerance]]] = []
    for row_mark in marks["composites"]:
        for group in groups:
            if group[0][2]["page"] == row_mark[2]["page"] and same_frame(group[0][0], row_mark[0]):
                group.append(row_mark)
                break
        else:
            groups.append([row_mark])
    found: list[Tolerance] = []
    for group in groups:
        if len(group) < 2:
            continue
        rows = [tolerance for _, _, tolerance in sorted(group, key=lambda r: -r[1])]
        symbols: list[drawn_symbols.Reading] = []
        for row_tolerance in rows:
            symbols += [r for r in row_tolerance["symbols"] if all(r is not s for s in symbols)]
        found.append(
            {
                "text": " / ".join(r["text"] for r in rows),
                "page": rows[0]["page"],
                "box": (
                    min(r["box"][0] for r in rows),
                    min(r["box"][1] for r in rows),
                    max(r["box"][2] for r in rows),
                    max(r["box"][3] for r in rows),
                ),
                "cells": [cell for r in rows for cell in r["cells"]],
                "parts": {**rows[0]["parts"], "lower": " / ".join(r["text"] for r in rows[1:])},
                "symbols": symbols,
            }
        )
    return found


def row_ends(cells: list[Box], found: drawn.Framed, page: Page) -> bool:
    """Whether the row's last cell ends where the frame ends: not both of the lines at the row's
    bottom and top run on past it (a cell the finder missed). One may: the line a composite
    frame's rows share runs on to the longer row's end."""
    basis = basis_of(found)
    along, across = drawn.unit(basis[0]), drawn.unit(basis[1])
    edges = []
    for a, b in page["frames"]["segments"]:
        edges.extend(
            drawn.straight(drawn.in_basis(a, along, across), drawn.in_basis(b, along, across))
        )
    lines = drawn.merged(edges)
    count(page, len(lines))
    last = cells[-1]
    past = 0
    for edge in lines:
        level = abs(edge["at"] - last[1]) <= drawn.SNAP or abs(edge["at"] - last[3]) <= drawn.SNAP
        under = edge["start"] <= last[0] + drawn.MEET and edge["end"] >= last[2] - drawn.MEET
        if not edge["vertical"] and level and under and edge["end"] > last[2] + drawn.MEET:
            past += 1
    return past < 2


def symbol_region(
    frame: Frame, cells: list[Box], found: drawn.Framed, page: Page
) -> drawn_symbols.Reading | None:
    """The reading of the line work in the compartments before the tolerance value, which hold
    no characters: the characteristic's compartment (ISO 1101:2004 6.1), which a symbol drawn
    as lines can split into several cells where its strokes come near the frame's sides. None
    when no line work lies there."""
    first = cells[0]
    region = (
        first[0] + INSET,
        first[1] + INSET,
        cells[frame["value"]][0] - INSET,
        first[3] - INSET,
    )
    key = (basis_of(found), rounded(region))
    if key in page["region_readings"]:  # a compartment the rows of a composite frame share
        return page["region_readings"][key]
    subpaths = drawn_symbols.inside(page_line_work(page), region, basis_of(found), page["number"])
    if not subpaths:
        return None
    reading = read_symbol(subpaths, False, found, page)
    page["region_readings"][key] = reading
    return reading


def drawn_compartment(
    cell: Box, found: drawn.Framed, page: Page, readings: list[drawn_symbols.Reading]
) -> tuple[str, bool]:
    """A compartment's characters with the symbols drawn in it as lines, read along the row, and
    whether all its line work was read. A cluster of line work round one character is a circled
    modifier when both readers read its circle and the character is a modifier's letter; a
    cluster round no character is the symbol both readers name; any other stays unread."""
    basis = basis_of(found)
    along, across = drawn.unit(basis[0]), drawn.unit(basis[1])
    count(page, len(page["chars"]))
    held: list[Point] = []  # each character's centre, in the cell's axes
    read: list[str] = []
    for text, centre in page["chars"]:
        x, y = drawn.in_basis(centre, along, across)
        if cell[0] < x < cell[2] and cell[1] < y < cell[3]:
            held.append((x, y))
            read.append(text)
    pieces: list[tuple[float, str]] = []
    whole = True
    region = (cell[0] + INSET, cell[1] + INSET, cell[2] - INSET, cell[3] - INSET)
    subpaths = drawn_symbols.inside(page_line_work(page), region, basis, page["number"])
    for group in drawn_symbols.clusters(subpaths):
        left, bottom, right, top = drawn_symbols.extent(group)
        enclosed = []
        for index, (x, y) in enumerate(held):
            if left < x < right and bottom < y < top:
                enclosed.append(index)
        if enclosed and all(read[i] in drawn_symbols.DIMENSION for i in enclosed):
            continue  # a symbol already read as the text it leads (`drawn_symbols`)
        reading = read_symbol(group, bool(enclosed), found, page)
        readings.append(reading)
        if len(enclosed) == 1 and reading["kept"] == "○" and read[enclosed[0]] in CIRCLED:
            read[enclosed[0]] = CIRCLED[read[enclosed[0]]]
            reading["kept"] = read[enclosed[0]]
        elif not enclosed and reading["kept"] == "⌀":
            pieces.append(((left + right) / 2, reading["kept"]))
        else:
            # ISO 1101:2004 6.1: from the value on, a compartment holds a diameter sign before
            # the value and circled modifiers; any other symbol there is no notation, so it is
            # not kept (a circle whose letter was not found inside it is no circularity).
            reading["kept"] = None
            whole = False
    # A diameter sign set as a filled glyph (text drawn as outlines) that both symbol readers read,
    # where the drawn text holds none: the text's readers disagree with them, so the frame goes to
    # the person; no digit is changed.
    for glyph in drawn_symbols.glyphs(subpaths):
        if symbol_shapes.read_glyph(glyph) is None:
            continue
        reading = read_symbol(glyph, False, found, page)
        readings.append(reading)
        if reading["kept"] == "⌀" and not any(text in DIAMETERS for text in read):
            whole = False
    for (x, _), text in zip(held, read, strict=True):
        pieces.append((x, text))
    pieces.sort()
    return "".join(text for _, text in pieces), whole


def basis_of(found: drawn.Framed) -> tuple[float, float]:
    assert found["basis"] is not None
    return found["basis"]


def page_line_work(page: Page) -> list[Subpath]:
    found = page["line_work"]
    if found is None:
        found = drawn_symbols.line_work(page["pdf"], page["view"])
        page["line_work"] = found
    return found


def read_symbol(
    subpaths: list[Subpath], enclosing: bool, found: drawn.Framed, page: Page
) -> drawn_symbols.Reading:
    """One region read by both symbol readers, counted against the page's limit; `enclosing`
    when its line work encloses a character."""
    page["regions"] += 1
    limits.check_symbol_regions(page["regions"], page["number"])
    rendered = page["render"]
    if rendered is None:
        rendered = drawn_symbols.render(page["pdf"], page["view"])
        page["render"] = rendered
    return drawn_symbols.read(
        subpaths, rendered, basis_of(found), enclosing, page["number"], page["view"]
    )


def same_frame(first: Box, second: Box) -> bool:
    """Whether two rows' page boxes overlap by at least SAME_FRAME of the smaller one."""
    wide = min(first[2], second[2]) - max(first[0], second[0])
    high = min(first[3], second[3]) - max(first[1], second[1])
    if wide <= 0 or high <= 0:
        return False
    smaller = min(
        (first[2] - first[0]) * (first[3] - first[1]),
        (second[2] - second[0]) * (second[3] - second[1]),
    )
    return wide * high >= SAME_FRAME * smaller


def frame_of(texts: list[str]) -> Frame | None:
    """The compartments of a frame (ISO 1101:2004 6.1) in a row's texts: the first tolerance
    value, before it at least one compartment, the symbol's (6.1 puts it first), each empty (a
    symbol drawn as lines) or one characteristic character; after it the datum compartments up
    to the first that holds no datum letters. None when the row reads as no frame: a table row
    starting with a number ("2 | A") has no symbol compartment."""
    value = None
    for index, text in enumerate(texts):
        if TOLERANCE.fullmatch(text):
            value = index
            break
    if value is None or value == 0:
        return None
    characteristic = None
    for index in range(value):
        if not texts[index]:
            continue
        if texts[index] not in DATUM_NEEDED or characteristic is not None:
            return None
        characteristic = index
    datum = []
    for index in range(value + 1, len(texts)):
        if not DATUM_CELL.fullmatch(texts[index]):
            break
        datum.append(index)
    return {"characteristic": characteristic, "value": value, "datum": datum}


def row(found: drawn.Framed, page: Page) -> list[Box]:
    """The cells of the found cell's row, left to right: the cells of the same pair of axes with
    the same bottom and top, each sharing a side with the next."""
    assert found["basis"] is not None and found["cell"] is not None
    cells = page["frames"]["cells"][found["basis"]]
    count(page, len(cells))
    cell = found["cell"]
    level = []
    for other in cells:
        if abs(other[1] - cell[1]) <= drawn.SNAP and abs(other[3] - cell[3]) <= drawn.SNAP:
            level.append(other)
    found_row = [cell]
    while True:
        first = found_row[0]
        left = [c for c in level if abs(c[2] - first[0]) <= drawn.TOUCH and c[0] < first[0]]
        if not left:
            break
        found_row.insert(0, left[0])
    while True:
        last = found_row[-1]
        right = [c for c in level if abs(c[0] - last[2]) <= drawn.TOUCH and c[2] > last[2]]
        if not right:
            break
        found_row.append(right[0])
    count(page, len(level) * len(found_row))
    symbol = symbol_compartment(found, found_row[0], page)
    if symbol is not None:
        found_row.insert(0, symbol)
    return found_row


def symbol_compartment(found: drawn.Framed, first: Box, page: Page) -> Box | None:
    """The compartment left of a row's first cell that the cell finder leaves out because a
    symbol drawn as lines meets inside it (a position symbol's cross, a perpendicularity
    symbol's foot): a rectangle whose sides lie on the line work, with its right side on the
    first cell's left side and its bottom and top on the first cell's. Its left side is the one
    where the row's bottom and top lines end, the frame's own end: a symbol's stroke that comes
    near both lines (a position symbol's upright) closes a rectangle too, inside the
    compartment. Failing that, the nearest. None when the line work closes no such
    rectangle."""
    lines = basis_lines(found, page)
    left, bottom, _, top = first
    # The conditions the pair search tests, applied first, in line order: candidate left
    # sides spanning the row, and lines at the row's bottom or top.
    sides = [
        side
        for side in lines
        if side["vertical"] and side["at"] < left - drawn.MEET and spans(side, bottom, top)
    ]
    levels = [edge for edge in lines if not edge["vertical"] and at_level(edge, bottom, top)]
    count(page, len(sides) * len(levels))
    nearest: float | None = None
    ending: float | None = None
    for side in sides:
        closed = 0
        ended = 0
        for edge in levels:
            if spans(edge, side["at"], left):
                closed += 1
                if abs(edge["start"] - side["at"]) <= drawn.MEET:
                    ended += 1
        if closed >= 2 and (nearest is None or side["at"] > nearest):
            nearest = side["at"]
        if ended >= 2 and (ending is None or side["at"] > ending):
            ending = side["at"]
    found_side = ending if ending is not None else nearest
    if found_side is not None:
        return (found_side, bottom, left, top)
    return shared_compartment(lines, left, bottom, top, page)


def basis_lines(found: drawn.Framed, page: Page) -> list[drawn.Edge]:
    """The page's line work in the found cell's axes, merged as the cell finder merges it. The
    last axes used on the page are kept, so rows drawn in one plane share the work; making them
    is charged (one unit per segment) before it is done."""
    basis = basis_of(found)
    kept = page["basis_lines"]
    if kept is not None and kept[0] == basis:
        return kept[1]
    segments = page["frames"]["segments"]
    count(page, len(segments))
    along, across = drawn.unit(basis[0]), drawn.unit(basis[1])
    edges = []
    for a, b in segments:
        edges.extend(
            drawn.straight(drawn.in_basis(a, along, across), drawn.in_basis(b, along, across))
        )
    lines = drawn.merged(edges)
    page["basis_lines"] = (basis, lines)
    return lines


def spans(edge: drawn.Edge, start: float, end: float) -> bool:
    return edge["start"] <= start + drawn.MEET and edge["end"] >= end - drawn.MEET


def at_level(edge: drawn.Edge, low: float, high: float) -> bool:
    return abs(edge["at"] - low) <= drawn.SNAP or abs(edge["at"] - high) <= drawn.SNAP


def shared_compartment(
    lines: list[drawn.Edge], left: float, bottom: float, top: float, page: Page
) -> Box | None:
    """The symbol compartment a composite frame's stacked rows share: the line at the row's
    first cell's left side runs past the row, and the compartment runs from where that line
    starts to where it ends, its left side the nearest where the bottom and top lines there
    end (the frame's end). None when the line runs along the row only. The comparisons left
    after each divider's conditions are charged to the page."""
    found: Box | None = None
    left_of = [side for side in lines if side["vertical"] and side["at"] < left - drawn.MEET]
    for divider in lines:
        if not divider["vertical"] or abs(divider["at"] - left) > drawn.MEET:
            continue
        low, high = divider["start"], divider["end"]
        if low > bottom + drawn.MEET or high < top - drawn.MEET:
            continue
        if high - low <= top - bottom + 2 * drawn.MEET:
            continue
        sides = [
            s for s in left_of if s["start"] <= low + drawn.MEET and s["end"] >= high - drawn.MEET
        ]
        levels = [
            edge
            for edge in lines
            if not edge["vertical"]
            and at_level(edge, low, high)
            and edge["end"] >= left - drawn.MEET
        ]
        count(page, len(sides) * len(levels))
        for side in sides:
            ends = 0
            for edge in levels:
                if abs(edge["start"] - side["at"]) <= drawn.MEET:
                    ends += 1
            if ends >= 2 and (found is None or side["at"] > found[0]):
                found = (side["at"], low, left, high)
    return found


def compartment(cell: Box, found: drawn.Framed, page: Page) -> str:
    """The characters whose centres lie in the cell, in its pair of axes, read along the row
    without spaces: a frame's compartment is read from its own characters, so text the
    character path grouped across a cell's side is split where the line work splits it."""
    assert found["basis"] is not None
    along, across = drawn.unit(found["basis"][0]), drawn.unit(found["basis"][1])
    count(page, len(page["chars"]))
    held = []
    for text, centre in page["chars"]:
        x, y = drawn.in_basis(centre, along, across)
        if cell[0] < x < cell[2] and cell[1] < y < cell[3]:
            held.append((x, text))
    held.sort()
    return "".join(text for _, text in held)


def page_box(cell: Box, found: drawn.Framed, page: Page) -> Box:
    """A cell given in its pair of axes, as a box in page space."""
    outline = page_outline(cell, found, page)
    xs = [x for x, _ in outline]
    ys = [y for _, y in outline]
    return (min(xs), min(ys), max(xs), max(ys))


def page_outline(cell: Box, found: drawn.Framed, page: Page) -> list[Point]:
    """A cell given in its pair of axes, as its four corners in page space, in order round it."""
    assert found["basis"] is not None
    along, across = drawn.unit(found["basis"][0]), drawn.unit(found["basis"][1])
    corners = [(cell[0], cell[1]), (cell[2], cell[1]), (cell[2], cell[3]), (cell[0], cell[3])]
    outline = []
    for u, v in corners:
        shown = (u * along[0] + v * across[0], u * along[1] + v * across[1])
        outline.append(drawn.unturned_point(shown, page["view"]))
    return outline


# ---- notes and callouts ------------------------------------------------------------------


def end_of(entry: Entryish) -> End:
    return {"text": entry["text"], "page": entry["page"], "box": entry["box"]}


def note_holding(element: Element, page: Page) -> Entryish | None:
    """The general note whose box holds the element (a note number joined to its note)."""
    count(page, len(page["entries"]))
    box = element["box"]
    for entry in page["entries"]:
        held_box = entry["box"]
        if entry["field"] != "general note":
            continue
        if held_box[0] <= box[0] and held_box[1] <= box[1]:
            if box[2] <= held_box[2] and box[3] <= held_box[3]:
                return entry
    return None


def note_beside(number: Element, page: Page) -> Entryish | None:
    """The general note a set-aside note number heads: the note starting right of it, within
    BESIDE ems, with its top level with the number's."""
    count(page, len(page["entries"]))
    size = number["size"]
    best: tuple[float, Entryish] | None = None
    for entry, shown in zip(page["entries"], page["uprights"], strict=True):
        if entry["field"] != "general note":
            continue
        across = shown["box"][0] - number["box"][2]
        level = abs(shown["box"][3] - number["box"][3]) <= LEVEL * size
        if level and 0 <= across <= BESIDE * size and (best is None or across < best[0]):
            best = (across, entry)
    return best[1] if best is not None else None


def callout_before(flag: Element, page: Page) -> End | None:
    """The callout a flag stands after: the nearest item of a callout's kind ending left of the
    flag, within FLAG_REACH ems, on its line (their vertical spans overlap)."""
    count(page, len(page["entries"]))
    size = flag["size"]
    best: tuple[float, Entryish] | None = None
    for entry, shown in zip(page["entries"], page["uprights"], strict=True):
        if entry["kind"] not in CALLOUT_KINDS:
            continue
        gap = flag["box"][0] - shown["box"][2]
        overlap = min(flag["box"][3], shown["box"][3]) - max(flag["box"][1], shown["box"][1])
        if overlap > 0 and 0 <= gap <= FLAG_REACH * size and (best is None or gap < best[0]):
            best = (gap, entry)
    return end_of(best[1]) if best is not None else None


# ---- links -------------------------------------------------------------------------------


def linked(marks: Marks) -> Graph:
    graph: Graph = {
        "links": [],
        "findings": [],
        "roles": [],
        "tolerances": marks["tolerances"] + composites(marks),
        "symbols": marks["symbols"],
    }
    datum_links(marks, graph)
    datum_rule(marks, graph)
    view_links(marks, graph)
    flag_links(marks, graph)
    return graph


def datum_links(marks: Marks, graph: Graph) -> None:
    linked_features: list[End] = []
    for letter, reference in marks["references"]:
        targets = marks["features"].get(letter, [])
        if not targets:
            graph["findings"].append(
                f"Datum {letter}, cited in a frame on page {reference['page']}, has no datum "
                "feature on the drawing."
            )
        for target in targets:
            graph["links"].append({"kind": "datum", "source": reference, "target": target})
            if not any(target is f for f in linked_features):
                linked_features.append(target)
    for feature in linked_features:
        graph["roles"].append({"end": feature, "kind": "datum feature", "field": "datum"})


def datum_rule(marks: Marks, graph: Graph) -> None:
    """ISO 1101:2004 Table 1 on frames whose characteristic is printed as a character."""
    for character, letters, cell in marks["frames"]:
        name, needed = DATUM_NEEDED[character]
        if needed == "no" and letters:
            graph["findings"].append(
                f"A {name} frame on page {cell['page']} cites datum {', '.join(letters)}; "
                "ISO 1101 gives this characteristic no datum."
            )
        if needed == "yes" and not letters:
            graph["findings"].append(
                f"A {name} frame on page {cell['page']} cites no datum; ISO 1101 needs one for "
                "this characteristic."
            )


def view_links(marks: Marks, graph: Graph) -> None:
    for identifier, labels in marks["labels"].items():
        if len(labels) > 1:
            graph["findings"].append(f"The letter {identifier} names {len(labels)} views.")
    linked_labels: dict[str, End] = {}
    for identifier, kind, cross in marks["crosses"]:
        labels = marks["labels"].get(identifier, [])
        if len(labels) > 1:
            continue
        if not labels or labels[0][0] not in (None, kind):
            graph["findings"].append(
                f'"{cross["text"]}" on page {cross["page"]} points to no view {identifier} on the '
                "drawing."
            )
            continue
        _, label = labels[0]
        graph["roles"].append({"end": cross, "kind": "cross-reference", "field": "cross-reference"})
        graph["links"].append({"kind": "view", "source": cross, "target": label})
        linked_labels[identifier] = label
    for label in linked_labels.values():
        graph["roles"].append({"end": label, "kind": "view label", "field": "view label"})


def flag_links(marks: Marks, graph: Graph) -> None:
    on_field = set()
    for number, flag, callout in marks["field_flags"]:
        on_field.add(number)
        note = marks["notes"].get(number)
        if note is None:
            graph["findings"].append(
                f"Flag {number} on page {flag['page']} refers to no note {number}."
            )
            continue
        graph["links"].append({"kind": "flag note", "source": flag, "target": note})
        graph["roles"].append({"end": flag, "kind": "flag", "field": "flag"})
        if callout is not None:
            graph["links"].append({"kind": "flag callout", "source": flag, "target": callout})
    for number in marks["list_flags"]:
        if number not in on_field:
            graph["findings"].append(
                f"Note {number} is flagged, but no flag {number} is on the field."
            )


def apply(graph: Graph, entries: Sequence[Entryish]) -> None:
    """Gives each decided entry its kind and field."""
    decided = {(r["end"]["page"], rounded(r["end"]["box"])): r for r in graph["roles"]}
    for entry in entries:
        role = decided.get((entry["page"], rounded(entry["box"])))
        if role is not None:
            entry["kind"] = role["kind"]
            entry["field"] = role["field"]


# ---- scans -------------------------------------------------------------------------------

SCAN_INSET = 2  # pixels: a compartment's ink is taken this far inside its found sides


def scan_symbols(pdf_page: Any, page: CharacterPage) -> list[drawn_symbols.Reading]:
    """The characteristics drawn in the frames of a page with no line work (a scan). Cells come
    from its pixels (`raster_cells`); a row of cells is read by the frame rule (`frame_of`) on
    the drawn text whose characters lie in its cells; a frame's compartments before its value,
    holding no character, are read by both readers from the scan's pixels, and a symbol is kept
    as `drawn_symbols.scan_read` keeps it."""
    size = letters_size(page["objects"])
    if size is None:
        return []
    view = drawn.page_view(pdf_page)
    rendered = drawn_symbols.render(pdf_page, view)
    grey = rendered["grey"]
    dpi = drawn_symbols.DPI
    size_px = size * dpi / 72
    bottom = rendered["top"] - grey.shape[0] * 72 / dpi
    found_cells = raster_cells.cells(grey < drawn_symbols.INK, size_px, dpi, page["number"])
    shifted = [
        (c[0] + rendered["left"], c[1] + bottom, c[2] + rendered["left"], c[3] + bottom)
        for c in found_cells
    ]
    centres = []
    for char in page["chars"]:
        if char["visible"] and char["text"].strip():
            box = drawn.turned(char["box"], view)
            centres.append((char["text"], ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)))
    readings: list[drawn_symbols.Reading] = []
    for cells in scan_rows(shifted):
        texts = []
        for cell in cells:
            held = sorted(
                (x, t) for t, (x, y) in centres if cell[0] < x < cell[2] and cell[1] < y < cell[3]
            )
            texts.append("".join(t for _, t in held))
        frame = frame_of(texts)
        if frame is None or frame["characteristic"] is not None:
            continue
        inset = SCAN_INSET * 72 / dpi
        region = (
            cells[0][0] + inset,
            cells[0][1] + inset,
            cells[frame["value"]][0] - inset,
            cells[0][3] - inset,
        )
        limits.check_symbol_regions(len(readings) + 1, page["number"])
        reading = drawn_symbols.scan_read(rendered, region, (0.0, 90.0), page["number"], view)
        # Only a geometric characteristic stands first in a frame (ISO 1101 Table 1).
        if reading["kept"] not in DATUM_NEEDED:
            reading["kept"] = None
        readings.append(reading)
    return readings


def letters_size(objects: list[TextObject]) -> float | None:
    """The page's text size: the median over its visible letters, each letter counting its
    text's size once. A scan's drawn readings include specks read as one character, so a median
    over texts falls to a speck's size where they outnumber the lines (up to 14 of about 50 texts
    on development scans), and the line finder, whose least run is a text size long, then takes
    every stroke for a line; a note's forty letters outweigh them. None with no letter."""
    sizes = []
    for obj in objects:
        if obj["visible"]:
            sizes += [obj["size"]] * len("".join(obj["text"].split()))
    if not sizes:
        return None
    sizes.sort()
    return sizes[len(sizes) // 2]


def scan_rows(found: list[Box]) -> list[list[Box]]:
    """Rows of two or more cells side by side with one bottom and top, left to right, each once.
    A cell already in the row is never taken again: two cells narrower than the touch distance,
    one above the other (scan specks), each lie at the other's right side, and the row would
    alternate between them for ever (a scanned NIST CTC 01 page)."""
    rows: list[list[Box]] = []
    used: set[Box] = set()
    for cell in sorted(found):
        if cell in used:
            continue
        line = [cell]
        while True:
            last = line[-1]
            nxt = [
                c
                for c in found
                if abs(c[0] - last[2]) <= drawn.TOUCH * 2
                and abs(c[1] - last[1]) <= drawn.SNAP
                and abs(c[3] - last[3]) <= drawn.SNAP
                and c not in used
                and c not in line
            ]
            if not nxt:
                break
            line.append(min(nxt))
        used.update(line)
        if len(line) >= 2:
            rows.append(line)
    return rows
