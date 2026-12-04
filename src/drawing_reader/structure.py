"""Kinds in code: every element of a page becomes one item, decided by rules, never by a model.

In order:
1. Title-block fields from drawn cells (`drawing_reader.drawn`): each value is kind "title
   block" under its label's text; the label is set aside.
2. Numbered notes: number elements (1 to 99 with a stop, alone or starting an element, or a bare
   number in smaller type than the element beside it, as in a flag's triangle) whose left edges
   align within one em and read 1, 2, 3 ... from the top. Each number's note is the element on
   its line to its right (or, for a joined number, the element itself without the number) and
   every element below aligned with it, down to the next number's line, or, for the last note,
   while each lies within two ems of the one above. Each note is kind "note", field "general
   note"; numbers and the heading above the column are set aside.
3. Thread callouts: an element that starts with a screw thread's designation, after an optional
   count ("4X M6x1-6H ↧ 12"), is kind "thread", field "thread callout", with the thread's parts
   (`drawing_reader.threads`), the count and the rest of the text. Then hardness: an element
   that starts with a hardness designation ("59 HRC", "HRC 46 (220 ksi)") is kind "hardness"
   with its parts (`drawing_reader.hardness`) and the rest, so a hardness value is never taken
   for a dimension; then one that starts with a surface texture requirement ("Ra 1.6", "63 RMS")
   is kind "surface texture" (`drawing_reader.surface_texture`). A title-block value that starts
   with either carries the same parts.
4. Dimensions: an element with a number, no more words (two or more letters) than numbers, and
   every number where a dimension's notation puts one (`anchored`), parsed into its parts. It is
   a dimension when nothing frames it, and a basic dimension when a lone box does (a cell
   sharing no side with another, in any plane: `drawn.framing`). Framed by a cell of a group (a
   frame, a title block, a revision row) or by a symbol's outline (a flag's triangle), it is
   never a dimension.
5. Local notes: a word element set beside a callout (`Element["callout"]`: its line borders a
   dimension's or a frame's on its plane) is kind "note", field "local note", unless a cell of
   a group frames it, as a table's heading stands over its column's values. A note under a
   frame, such as "4 COPLANAR SURFACES", belongs to it (ISO 1101:2017, clause 8.4).
6. The rest: word elements are left for the role model; others wait for the reader of drawn
   symbols.

Nothing is dropped: set-aside labels, numbers and headings are items too, listed for the person.
"""

import re
from typing import TypedDict

from drawing_reader import drawn, hardness, limits, raster_cells, surface_texture, threads
from drawing_reader.characters import Box, Point
from drawing_reader.elements import SIZE_RATIO, Element
from drawing_reader.matcher import TOKEN, is_number, tokens

STOPPED = re.compile(r"(\d{1,2})\.")
JOINED = re.compile(r"(\d{1,2})\. +(.*)")
BARE = re.compile(r"\d{1,2}")
BESIDE = 6.0  # ems: how far right of its number a note may start
# DOD-STD-100D(AR) para 115: the application block's columns, headed "NEXT ASSY" (the drawing
# numbers of the assemblies the item goes into) and "USED ON" (the system it serves), hold
# cross references: where the part is used, not what it must be. Only the standard's headings.
APPLICATION_HEADINGS: tuple[str, ...] = ("NEXT ASSY", "USED ON")
INDENT = 3.0  # ems: how far right of a note's first element its continuations may start
# Dimensioning symbols that lead a value: those in NIST's map of its GD&T font
# (`nist_index.GLYPHS`: diameter, counterbore, depth, conical taper, slope, square) with the
# other diameter forms, and ASME Y14.5's letter symbols R, SR, S (as in S⌀) and CR, countersink
# and arc length (from secondary sources; ASME's text could not be read here).
SYMBOLS = {"⌀", "Ø", "ø", "∅", "R", "S", "SR", "CR", "□", "⌴", "⌵", "↧", "⌲", "⌳", "⌒"}
SIGNS = {"±", "+", "-", "−"}
TIMES = {"X", "x", "×"}
# A conical taper or a slope: its symbol before a ratio ("⌲ 1:50"), the ratio's second number
# following its first. Taken from the dimension symbols' use; ASME Y14.5's own figure was not
# read (unresearched).
RATIO = re.compile(r"[⌲⌳] ?\d*\.?\d+ ?: ?\d*\.?\d+")
# ISO 286-1's fundamental deviations (upper case for holes, lower for shafts) and its standard
# tolerance grades, which a fit such as "H7" joins.
FIT_LETTERS = {
    letter
    for name in "A B C CD D E EF F FG G H J JS K M N P R S T U V X Y Z ZA ZB ZC".split()
    for letter in (name, name.lower())
}
GRADES = {"01", "0"} | {str(grade) for grade in range(1, 19)}


class Item(TypedDict):
    """One element's outcome: kind (title block, note, dimension, thread, hardness, surface
    texture, label, number, heading, for role, waits), field, text as it goes on the checklist,
    page, box, whether a dimension is basic, and the parts of a dimension, a thread, a hardness
    or surface texture designation, or a title-block value that starts with one."""

    kind: str
    field: str
    text: str
    page: int
    box: Box
    basic: bool
    parts: dict[str, str]


def item(kind: str, field: str, text: str, page: int, box: Box) -> Item:
    return {
        "kind": kind,
        "field": field,
        "text": text,
        "page": page,
        "box": box,
        "basic": False,
        "parts": {},
    }


def read(data: bytes, elements: list[Element], numbering: bool = True) -> list[Item]:
    """Every element of the file as an item, judged as each page is displayed (its rotation
    applied); item boxes are given back in page space. The file is opened only within the
    limits. `numbering=False` leaves out the numbered-notes step, for the evaluation's control
    that must then fail."""
    document = limits.open_pdf(data)
    found = []
    for number, page in enumerate(document, start=1):
        view = drawn.page_view(page)
        cell_frame = raster_cells.page_cell_frame(page, number, view)
        frames = raster_cells.page_frames(page, number, view)
        shown = [drawn.upright(e, view) for e in elements if e["page"] == number]
        for result in joined_callouts(
            page_items(number, cell_frame["cells"], frames, shown, numbering, cell_frame)
        ):
            result["box"] = drawn.unturned(result["box"], view)
            found.append(result)
    return found


# ASME Y14.5 writes a hole's count before it ("2X") and its counterbore, countersink and depth
# after it (⌴, ⌵, ↧). Drawn as lines, those symbols leave wider gaps than words, so a callout on
# one line can reach here in pieces ("2×", "⌀ 6.6", "⌴ ⌀ 11 ↧ 6.4").
COUNT_ONLY = re.compile(r"\d+ ?[×Xx]")
CONTINUING = ("⌴", "⌵", "↧")


def joins(left: Item, right: Item) -> bool:
    """Whether `right` continues the hole callout `left` on one line: one of them is only a count
    before the other, or `right` starts with a counterbore, countersink or depth symbol; on one
    baseline, `right` starting within one text height after `left` ends (displayed boxes)."""
    if left["kind"] != "dimension" or right["kind"] != "dimension":
        return False
    if not (COUNT_ONLY.fullmatch(left["text"].strip()) or right["text"].lstrip()[:1] in CONTINUING):
        return False
    height = max(left["box"][3] - left["box"][1], right["box"][3] - right["box"][1])
    gap = right["box"][0] - left["box"][2]
    return abs(left["box"][1] - right["box"][1]) <= 0.25 * height and 0 <= gap <= height


def joined_callouts(items: list[Item]) -> list[Item]:
    """The items with each hole callout's pieces on one line joined into one dimension, read
    left to right; the joined item takes the place of its first piece."""
    pieces = sorted(
        (index for index, item in enumerate(items) if item["kind"] == "dimension"),
        key=lambda index: items[index]["box"][0],
    )
    joined: dict[int, Item] = {}
    absorbed: set[int] = set()
    for index in pieces:
        right = items[index]
        for first, left in joined.items():
            if joins(left, right):
                text = f"{left['text']} {right['text']}"
                box = (
                    min(left["box"][0], right["box"][0]),
                    min(left["box"][1], right["box"][1]),
                    max(left["box"][2], right["box"][2]),
                    max(left["box"][3], right["box"][3]),
                )
                joined[first] = {**left, "text": text, "box": box, "parts": parts_of(text)}
                absorbed.add(index)
                break
        else:
            joined[index] = right
    return [joined.get(index, item) for index, item in enumerate(items) if index not in absorbed]


def page_items(
    page: int,
    cells: list[Box],
    frames: drawn.Frames,
    elements: list[Element],
    numbering: bool = True,
    cell_frame: raster_cells.CellFrame | None = None,
) -> list[Item]:
    found: list[Item] = []
    taken: list[Element] = []
    if cell_frame is not None and cell_frame["degrees"] != 0.0:
        compared: list[Element] = [raster_cells.level_element(e, cell_frame) for e in elements]
        origin = {id(comp): orig for comp, orig in zip(compared, elements, strict=True)}
        field_cells = cell_frame["cells"]
    else:
        compared = elements
        origin = {id(e): e for e in elements}
        field_cells = cells
    for field in drawn.fields(page, field_cells, compared):
        label, value = origin[id(field["label"])], origin[id(field["value"])]
        heading = " ".join(label["text"].upper().split())
        kind = "application" if heading in APPLICATION_HEADINGS else "title block"
        held = item(kind, label["text"], value["text"], page, value["box"])
        held["parts"] = value_parts(value["text"])
        found.append(held)
        taken.append(value)
        if not any(label is t for t in taken):  # a label serves every value in its cell
            found.append(item("label", "", label["text"], page, label["box"]))
            taken.append(label)
    left = [e for e in elements if not any(e is t for t in taken)]
    if numbering:
        flags = [o for o in frames["outlines"] if drawn.sides(o) in drawn.FLAG_SIDES]
        if cell_frame is not None and cell_frame["degrees"] != 0.0:
            left_cmp: list[Element] = [raster_cells.level_element(e, cell_frame) for e in left]
            left_orig = {id(c): o for c, o in zip(left_cmp, left, strict=True)}
            lvl_flags = [
                [
                    raster_cells.rotate_point(p, cell_frame["centre"], -cell_frame["degrees"])
                    for p in o
                ]
                for o in flags
            ]
            notes, used_cmp = numbered_notes(page, left_cmp, lvl_flags)
            for note_item in notes:
                note_item["box"] = raster_cells.unlevel_box(note_item["box"], cell_frame)
            used = [left_orig[id(u)] for u in used_cmp]
        else:
            notes, used = numbered_notes(page, left, flags)
        found.extend(notes)
        left = [e for e in left if not any(e is u for u in used)]
    for element in left:
        found.append(kind_of(page, element, frames))
    return found


# ---- numbered notes ----------------------------------------------------------------------


def number_of(element: Element, elements: list[Element]) -> int | None:
    """The note number an element is, or starts with; None if it is no note number."""
    text = element["text"]
    stopped = STOPPED.fullmatch(text)
    if stopped:
        return int(stopped.group(1))
    joined = JOINED.fullmatch(text)
    if joined and re.search(r"[A-Za-z]{2}", joined.group(2)):
        return int(joined.group(1))
    if BARE.fullmatch(text) and any(
        on_its_line(element, other) and smaller(element, other) for other in elements
    ):
        return int(text)
    return None


def smaller(first: Element, second: Element) -> bool:
    return first["size"] < SIZE_RATIO * second["size"]


def em(element: Element) -> float:
    return element["size"]


def on_its_line(number: Element, other: Element) -> bool:
    """Whether `other` starts right of `number`, within BESIDE ems, with its top level with it."""
    size = max(em(number), em(other))
    across = other["box"][0] - number["box"][2]
    level = abs(other["box"][3] - number["box"][3]) <= 0.6 * size
    return 0 <= across <= BESIDE * size and level


def columns(numbered: list[tuple[int, Element]]) -> list[list[tuple[int, Element]]]:
    """Runs among numbers whose left edges align within one em: from a 1, each number below
    larger than the one above. A gap is allowed, so one number the reader cannot see does not
    cut off the notes after it."""
    groups: list[list[tuple[int, Element]]] = []
    for entry in sorted(numbered, key=lambda e: e[1]["box"][0]):
        for group in groups:
            if abs(entry[1]["box"][0] - group[0][1]["box"][0]) <= max(
                em(entry[1]), em(group[0][1])
            ):
                group.append(entry)
                break
        else:
            groups.append([entry])
    runs = []
    for group in groups:
        run: list[tuple[int, Element]] = []
        for entry in sorted(group, key=lambda e: -e[1]["box"][3]):
            if entry[0] == 1:
                if run:
                    runs.append(run)
                run = [entry]
            elif run and entry[0] > run[-1][0]:
                run.append(entry)
        if run:
            runs.append(run)
    return runs


def numbered_notes(
    page: int, elements: list[Element], flags: list[list[Point]]
) -> tuple[list[Item], list[Element]]:
    """The page's numbered notes, numbers and headings as items, and the elements they used.
    `flags` are the page's flag outlines: a line beside one in the note list is a flag note of
    its own, whatever its number reads (`flag_notes`)."""
    numbered = []
    for element in elements:
        value = number_of(element, elements)
        if value is not None:
            numbered.append((value, element))
    found: list[Item] = []
    used: list[Element] = []
    for run in columns(numbered):
        numbers = [element for _, element in run]
        for index, (_, number) in enumerate(run):
            following = numbers[index + 1] if index + 1 < len(run) else None
            parts = note_parts(number, following, elements, numbers, used, flags)
            if not parts:
                continue
            text = " ".join(note_text(part, number) for part in parts)
            box = joined_box([p["box"] for p in parts])
            found.append(item("note", "general note", text, page, box))
            used.extend(p for p in parts if not any(p is u for u in used))
            if not any(part is number for part in parts):
                found.append(item("number", "", number["text"], page, number["box"]))
                used.append(number)
        heading = heading_of(numbers[0], elements, used)
        if heading is not None:
            found.append(item("heading", "", heading["text"], page, heading["box"]))
            used.append(heading)
    for element in flag_notes(elements, used, flags, found):
        found.append(item("note", "flag note", element["text"], page, element["box"]))
        used.append(element)
    return found, used


def flag_notes(
    elements: list[Element], used: list[Element], flags: list[list[Point]], notes: list[Item]
) -> list[Element]:
    """The lines a note list numbers by a flag whose number was not read (on a drawn page, a
    lone digit in a flag the two text readers split on): each line starting beside a flag
    (`beside_flag`), level with the list's notes, not used by a numbered note. KSC-GP-435 2.6 k
    numbers flag notes inside a flag, so the flag itself says the line starts a note."""
    margins = [n["box"][0] for n in notes if n["field"] == "general note"]
    found = []
    for element in elements:
        if any(element is u for u in used) or not beside_flag(element, flags):
            continue
        size = em(element)
        if any(abs(element["box"][0] - margin) <= INDENT * size for margin in margins):
            found.append(element)
    return found


def beside_flag(element: Element, flags: list[list[Point]]) -> bool:
    """Whether the element starts just right of a flag (within BESIDE ems), level with it."""
    size = em(element)
    left, bottom, _, top = element["box"]
    for outline in flags:
        xs = [x for x, _ in outline]
        ys = [y for _, y in outline]
        level = min(top, max(ys)) - max(bottom, min(ys)) > 0
        if level and 0 <= left - max(xs) <= BESIDE * size:
            return True
    return False


def in_flag(element: Element, flags: list[list[Point]]) -> bool:
    left, bottom, right, top = element["box"]
    centre = ((left + right) / 2, (bottom + top) / 2)
    return any(drawn.inside(centre, outline) for outline in flags)


def note_text(part: Element, number: Element) -> str:
    joined = JOINED.fullmatch(part["text"]) if part is number else None
    return joined.group(2) if joined else part["text"]


def note_parts(
    number: Element,
    following: Element | None,
    elements: list[Element],
    numbers: list[Element],
    used: list[Element],
    flags: list[list[Point]],
) -> list[Element]:
    """The elements of one number's note: its first element, then its continuations below. A
    line beside a flag starts a note of its own and ends this one; what lies in a flag (its
    number, however it reads) is no part of a note."""
    free = [
        e for e in elements if not any(e is u for u in used) and not any(e is n for n in numbers)
    ]
    if JOINED.fullmatch(number["text"]) and number_of(number, elements) is not None:
        first = number
    else:
        beside = [e for e in free if on_its_line(number, e)]
        if not beside:
            return []
        first = min(beside, key=lambda e: e["box"][0])
    parts = [first]
    margin = first["box"][0]
    below = sorted(
        (e for e in free if e is not first and e["box"][3] < first["box"][3]),
        key=lambda e: -e["box"][3],
    )
    for element in below:
        if in_flag(element, flags):
            continue
        if beside_flag(element, flags):
            break
        size = max(em(element), em(first))
        # A continuation starts within one em left of the note's first element or up to INDENT
        # ems right of it: paragraphs under a joined number hang past the number (1.4 em on
        # FTC 08's note 5).
        if not -size <= element["box"][0] - margin <= INDENT * size:
            continue
        if following is not None:
            # The next number's own line ends this note, found as that note's first line is
            # (`on_its_line`): a drawn number can measure smaller than its line, so its top
            # alone can sit below the line's.
            if element["box"][3] <= following["box"][3] + 0.25 * size:
                break
            if on_its_line(following, element):
                break
        elif parts[-1]["box"][1] - element["box"][3] > 2 * size:
            break
        parts.append(element)
    return parts


def heading_of(first: Element, elements: list[Element], used: list[Element]) -> Element | None:
    """The word element nearest above the column's first number, within three ems above it and
    two ems of its left edge."""
    size = em(first)
    above = [
        e
        for e in elements
        if not any(e is u for u in used)
        and re.search(r"[A-Za-z]{2}", e["text"])
        and 0 <= e["box"][1] - first["box"][3] <= 3 * size
        and abs(e["box"][0] - first["box"][0]) <= 2 * size
    ]
    return min(above, key=lambda e: e["box"][1]) if above else None


def joined_box(boxes: list[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


# ---- dimensions and the rest ---------------------------------------------------------------


def counts(text: str) -> tuple[int, int]:
    """Numbers and words (two or more letters) among the text's tokens."""
    found = tokens(text)
    numbers = sum(1 for t in found if is_number(t))
    words = sum(1 for t in found if t.isalpha() and len(t) >= 2)
    return numbers, words


def kind_of(page: int, element: Element, frames: drawn.Frames) -> Item:
    called = threads.callout(element["text"])
    if called is not None:
        return thread_item(page, element, *called)
    hard = hardness.leading(element["text"])
    if hard is not None:
        return designation_item("hardness", page, element, hard["parts"], hard["end"])
    texture = surface_texture.leading(element["text"])
    if texture is not None:
        return designation_item("surface texture", page, element, texture["parts"], texture["end"])
    numbers, words = counts(element["text"])
    shaped = numbers >= 1 and words <= numbers and anchored(element["text"])
    # Only a dimension's shape needs its frame, so only such text is searched for one.
    frame = drawn.framing(element["box"], element["size"], frames) if shaped else None
    if shaped and frame in (None, "box"):
        found = item("dimension", "", element["text"], page, element["box"])
        found["basic"] = frame == "box"
        found["parts"] = parts_of(element["text"])
        return found
    if words and element["callout"]:
        if drawn.framing(element["box"], element["size"], frames) != "group":
            return item("note", "local note", element["text"], page, element["box"])
    if words:
        return item("for role", "", element["text"], page, element["box"])
    return item("waits", "", element["text"], page, element["box"])


def thread_item(page: int, element: Element, count: str, called: threads.Thread) -> Item:
    """A thread callout: its count, the thread's parts and the rest of the text (a depth, THRU,
    an insert's words), each as printed."""
    found = item("thread", "thread callout", element["text"], page, element["box"])
    parts = {name: value for name, value in called["parts"].items() if value}
    if count:
        parts["count"] = count
    rest = element["text"][called["end"] :].strip()
    if rest:
        parts["rest"] = rest
    found["parts"] = parts
    return found


def designation_item(
    kind: str, page: int, element: Element, parts: dict[str, str], end: int
) -> Item:
    """An element that starts with a designation: its kind (also its field), the designation's
    parts that are printed, and the rest of the text after it, as printed."""
    found = item(kind, kind, element["text"], page, element["box"])
    found["parts"] = designation_parts(element["text"], parts, end)
    return found


def designation_parts(text: str, parts: dict[str, str], end: int) -> dict[str, str]:
    """A designation's printed parts, and the rest of the text after it."""
    kept = {name: value for name, value in parts.items() if value}
    rest = text[end:].strip()
    if rest:
        kept["rest"] = rest
    return kept


def value_parts(text: str) -> dict[str, str]:
    """The parts of a title-block value that starts with a hardness or surface texture
    designation; none for any other value."""
    hard = hardness.leading(text)
    if hard is not None:
        return designation_parts(text, hard["parts"], hard["end"])
    texture = surface_texture.leading(text)
    if texture is not None:
        return designation_parts(text, texture["parts"], texture["end"])
    return {}


def is_mark(token: str) -> bool:
    """A token that only punctuates a dimension: a slash, bracket, comma or degree sign."""
    if token.isalnum() or is_number(token):
        return False
    return token not in SYMBOLS and token not in SIGNS and token not in TIMES


def anchored(text: str) -> bool:
    """Whether every number in the text stands where a dimension's notation puts one. The text
    starts with a value or a dimensioning symbol; each number follows the start, a symbol, a
    sign, a times mark (a count, or a chamfer's angle) or a fit's letter as its grade; a lone
    letter is a symbol, a times mark or a fit's letter. Marks are passed over. So "⌀8 ↧ 15",
    ".03 X 45°" and "⌀20 H8" are anchored; "SCALE 2:1", "2 SURFACES F1.1" and ".045 MAX A" are
    not. A taper or slope's ratio is anchored by its symbol ("⌲ 1:50")."""
    if RATIO.fullmatch(text):
        return True
    found = [token for token in TOKEN.findall(text) if not is_mark(token)]
    if not found or not (is_number(found[0]) or found[0] in SYMBOLS):
        return False
    for index, token in enumerate(found):
        before = found[index - 1] if index else None
        after = found[index + 1] if index + 1 < len(found) else None
        if is_number(token) and not anchors(before, token):
            return False
        lone_letter = token.isalpha() and len(token) == 1
        if lone_letter and token not in SYMBOLS and token not in TIMES:
            if not (token in FIT_LETTERS and after in GRADES):
                return False
    return True


def anchors(before: str | None, number: str) -> bool:
    """Whether a number may follow the token before it in a dimension."""
    if before is None or before in SYMBOLS or before in SIGNS or before in TIMES:
        return True
    return before in FIT_LETTERS and number in GRADES


def parts_of(text: str) -> dict[str, str]:
    """A dimension's parts: count, symbol, value, tolerance, fit and words, each exactly as
    printed. Split with the matcher's token pattern on the text itself, not its folded tokens,
    which would write "0.1" as ".1"."""
    found = TOKEN.findall(text)
    parts: dict[str, str] = {}
    index = 0
    if len(found) > 1 and is_number(found[0]) and found[1] in ("×", "X", "x"):
        parts["count"] = found[0]
        index = 2
    symbol = ""
    while index < len(found) and found[index] in SYMBOLS:
        symbol += found[index]
        index += 1
    if symbol:
        parts["symbol"] = symbol
    if index < len(found) and is_number(found[index]):
        parts["value"] = found[index]
        index += 1
    rest = found[index:]
    tolerance = []
    words = []
    position = 0
    while position < len(rest):
        token = rest[position]
        if token in ("±", "+", "-") and position + 1 < len(rest) and is_number(rest[position + 1]):
            tolerance.append(token + rest[position + 1])
            position += 2
            continue
        if token.isalpha() and len(token) <= 2 and token.isupper() and position + 1 < len(rest):
            if is_number(rest[position + 1]) and "." not in rest[position + 1]:
                parts["fit"] = token + rest[position + 1]
                position += 2
                continue
        words.append(token)
        position += 1
    if tolerance:
        parts["tolerance"] = " ".join(tolerance)
    if words:
        parts["words"] = " ".join(words)
    return parts
