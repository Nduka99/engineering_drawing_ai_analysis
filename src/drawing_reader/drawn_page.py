"""Drawn text as text objects, so the character path's grouping (`drawing_reader.elements`),
kinding (`drawing_reader.structure`) and location check (`drawing_reader.location`) apply to it
unchanged.

Each line the two readers kept (`drawing_reader.drawn_text`) becomes one text object on the
page, in page points (y up). A line inside a ruled cell can become two objects when its ink
shows a small run beside a larger one and both crops independently confirm the original text.
For each object:
- its direction and up come from its box and the way up it was read in (a box is cut along its
  first side, `crops.cut`, then turned a quarter turn at a time). One character, or a box whose
  sides are nearly equal, gives no reading direction, and the readers read such a letter turned
  either way, so it is taken upright on the page. A line both readers read alike both ways up
  ("NOTES:", "0.1") gives none either, and is taken in the way drawings letter text: left to
  right, or up the sheet (NASA GSFC X-673-64-1F, 3.3);
- its type size, baseline, start and extent come from its letters' ink in the upright crop
  (`ink_extent`), not from the detector's box, which adds a margin: the letters' height is the
  capitals' height, its lower edge the baseline. Type size is that height times 1.389, measured
  on development stroke sheets (synthetic layouts A and C, every other sheet, 1,162 boxes
  each holding one text object, at 7, 10 and 14 points; 24 Nov 2026; 5-95%: 1.296-1.389;
  baselines within 0.02 em). The grouping rules compare sizes with one another, so the factor
  only sets the scale;
- its characters are pseudo-characters spaced evenly along the box's midline, one per letter,
  as CLEval places them (`deteval.pseudo_characters`), so the location check can spell it.

A line the readers did not agree on is listed for the person with both readings, never
repaired. A box holding the centre of a visible character is left to the character path.
"""

import ctypes
import math
import re
from typing import Any, NotRequired, TypedDict

import numpy as np
import pypdfium2.raw as pdfium_c

from drawing_reader import (
    boxes,
    crops,
    deteval,
    drawn_symbols,
    drawn_text,
    limits,
    raster_cells,
    symbol_slots,
)
from drawing_reader.boxes import DPI, Quad
from drawing_reader.characters import Box, Char, Page, Point, TextObject
from drawing_reader.drawn import FRAME_ACROSS, has_line_work, share_side
from drawing_reader.drawn_text import Ask, Line, text_of
from drawing_reader.elements import BASELINE, GAP, PARALLEL, SPACE
from drawing_reader.llm import ModelServerError

INK_SHARE = 1.389  # type size over the height of the capitals' ink band
LETTER = 0.5  # a shape at least this share of the tallest one's height is a letter
# A shape inside another's extent makes that one an outline (a circle or flag round a letter) only
# when it is at least this share of the outline's height: such a letter is about half. A scan's
# speckle, a pixel or two (Baird's defect model), is noise within a letter.
HELD = 0.25
# Lettering's line thickness as a share of its capital height: a tenth for ISO 3098-0's type B,
# its preferred type (a fourteenth for type A; read at secondary sources, not the standard).
LETTERING_STROKE = 0.1
SPREAD_LETTERS = 4  # letters a line needs for its strokes to measure a scan's thickening
SQUARE = 1.25  # a box whose long side is under this many times its short side gives no direction
DOT = 0.1  # points: half the side of a pseudo-character's box
LABEL_INK_RATIO = 0.8  # let small differences in glyph shape stay within one run


class Unread(TypedDict):
    """A drawn line the two readers did not agree on, with both readings in each way up."""

    page: int
    box: Box
    first: list[str]
    second: list[str | None]


class Drawn(TypedDict):
    page: int
    objects: list[TextObject]
    unread: list[Unread]


def frame(box: Quad, turn: int) -> tuple[Point, Point, Point]:
    """The box's lower start corner, reading direction and up, in image pixels (y down), when
    read `turn` quarter turns (anticlockwise) from its cut along its first side."""
    first, second, third, fourth = box
    start, along, up = {
        0: (fourth, (first, second), (fourth, first)),
        1: (first, (first, fourth), (first, second)),
        2: (second, (second, first), (first, fourth)),
        3: (third, (fourth, first), (second, first)),
    }[turn]
    return start, unit(along[0], along[1]), unit(up[0], up[1])


def unit(start: Point, end: Point) -> Point:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    return (dx / length, dy / length)


def to_page(point: Point, height: float) -> Point:
    """An image point (pixels at `boxes.DPI`, y down) in page points (y up)."""
    k = DPI / 72
    return (point[0] / k, height - point[1] / k)


def bounds(points: list[Point]) -> Box:
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    return (min(xs), min(ys), max(xs), max(ys))


def upright_turn(line: Line, rotation: int) -> int:
    """The quarter turns that bring the line upright: the way up it was kept in, unless it is one
    character or its box is nearly square, when the box shows no reading direction and the turn
    reading most nearly left to right on the sheet is taken. A line both readers read as the
    same writing both ways up shows none either: of its two ways, the one nearer the drafting
    manual's reading positions (`LETTERING`) is taken. Both are judged on the sheet as it is
    displayed: `rotation` is the page's own (NIST's sheets are stored turned 270 degrees). A line
    of one character is read in that turn too (`lone_characters`)."""
    assert line["way"] is not None
    first, second, _, fourth = line["box"]
    short, long = sorted((math.dist(first, second), math.dist(first, fourth)))
    letters = "".join(text_of(line).split())

    def sheet_direction(turn: int) -> Point:
        return on_sheet(frame(line["box"], turn)[1], rotation)

    if len(letters) > 1 and long >= SQUARE * short:
        if not read_alike(line):
            return line["turns"][line["way"]]
        return max(line["turns"], key=lambda turn: lettering_score(sheet_direction(turn)))
    return level_turn(line["box"], rotation)


def level_turn(box: Quad, rotation: int) -> int:
    """The quarter turn reading most nearly left to right across the box on the sheet as
    displayed."""
    best, rightward = 0, -math.inf
    for turn in range(4):
        x = on_sheet(frame(box, turn)[1], rotation)[0]
        if x > rightward:
            best, rightward = turn, x
    return best


def on_sheet(direction: Point, rotation: int) -> Point:
    """A direction in image pixels (y down) of the page as stored, as it lies on the sheet
    displayed upright (y up); a page's rotation turns it clockwise for display."""
    x, y = direction[0], -direction[1]
    if rotation == 90:
        return (y, -x)
    if rotation == 180:
        return (-x, -y)
    if rotation == 270:
        return (-y, x)
    return (x, y)


# NASA GSFC X-673-64-1F, 3.3: lettering is placed "in a horizontal reading position as far as
# practicable. Other than this, lettering shall be in a horizontal reading position when the
# drawing is rotated 90° clockwise": read left to right, or up the sheet. Halfway between those
# two directions, on the sheet displayed upright (y up).
LETTERING = (math.sqrt(0.5), math.sqrt(0.5))


def lettering_score(direction: Point) -> float:
    return direction[0] * LETTERING[0] + direction[1] * LETTERING[1]


def read_alike(line: Line) -> bool:
    """Whether both readers agree in both ways up on one writing ("NOTES:" read so upside down
    too): the reading then shows no way up."""
    first, second = line["first"], line["second"]
    both = drawn_text.agreed(first[0], second[0]) and drawn_text.agreed(first[1], second[1])
    return both and drawn_text.agreed(first[0], first[1])


def ink_extent(strip: np.ndarray) -> tuple[int, int, int, int]:
    """In an upright crop: the letters' top and bottom rows (the middle of their tops and of
    their bottoms, so a descender or one raised mark moves neither), and the first inked column
    and the column after the last; the whole crop when it holds no letters.

    Letters are the shapes at least half as tall as the tallest, which leaves out stops, colons
    and hyphens. A shape touching the crop's border is left out: the detector leaves a margin
    round its text, so such ink passes through (a ruled line, an outline, a leader, a
    neighbour). So is a shape whose extent holds another's (a flag's triangle, a circle round a
    letter, a frame drawn round it): letters hold none."""
    kept = ink_shapes(strip)
    if not kept:
        return 0, strip.shape[0] - 1, 0, strip.shape[1]
    tallest = max(bottom - top + 1 for top, bottom, _, _ in kept)
    letters = [shape for shape in kept if shape[1] - shape[0] + 1 >= LETTER * tallest]
    top = int(np.median([shape[0] for shape in letters]))
    bottom = int(np.median([shape[1] for shape in letters]))
    return top, bottom, min(shape[2] for shape in kept), max(shape[3] for shape in kept)


def ink_shapes(strip: np.ndarray) -> list[tuple[int, int, int, int]]:
    extents = [extent(runs) for runs in boxes.components(strip < 128)]
    kept = []
    for outer in extents:
        if touches(outer, strip.shape):
            continue
        if any(encloses(outer, inner) for inner in extents if inner is not outer):
            continue
        kept.append(outer)
    return kept


def encloses(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    """Whether `outer` is an outline round `inner`: it holds it, and `inner` is no speck."""
    return holds(outer, inner) and inner[1] - inner[0] + 1 >= HELD * (outer[1] - outer[0] + 1)


def extent(runs: list[tuple[int, int, int]]) -> tuple[int, int, int, int]:
    """A shape's top and bottom rows, and its first and last columns (end exclusive)."""
    rows = [row for row, _, _ in runs]
    return min(rows), max(rows), min(s for _, s, _ in runs), max(e for _, _, e in runs)


def touches(shape: tuple[int, int, int, int], size: tuple[int, ...]) -> bool:
    return shape[0] == 0 or shape[1] == size[0] - 1 or shape[2] == 0 or shape[3] == size[1]


def holds(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    return (
        outer[0] < inner[0] and inner[1] < outer[1] and outer[2] < inner[2] and inner[3] < outer[3]
    )


def text_object(
    line: Line, grey: np.ndarray, height: float, rotation: int, spread: float | None = None
) -> TextObject:
    """A kept line as a text object on a page `height` points high, rendered as `grey`, which
    is turned `rotation` degrees for display. On a scanned page (`spread` given) the ink's
    extent is first taken in by the scan's thickening, half on each side: the line's own
    (`thickening`) when it has the letters to measure it, else the page's (`page_spread`)."""
    turn = upright_turn(line, rotation)
    start, along, up = frame(line["box"], turn)
    strip = crops.cut(grey, line["box"], turn)
    measured = ink_extent(strip)
    half = 0.0
    if spread is not None:
        own = len(letters_of(ink_shapes(strip))) >= SPREAD_LETTERS
        half = (thickening(strip, measured) if own else spread) / 2
    top, bottom = measured[0] + half, measured[1] - half
    first, last = measured[2] + half, measured[3] - half

    def placed(column: float, rise: float) -> Point:
        """A crop point, `column` along and `rise` above its lower side, in the image."""
        return (
            start[0] + along[0] * column + up[0] * rise,
            start[1] + along[1] * column + up[1] * rise,
        )

    low = strip.shape[0] - 1 - bottom  # the baseline's height above the crop's lower side
    high = strip.shape[0] - top
    origin = placed(first, low)
    ink = [placed(first, low), placed(last, low), placed(last, high), placed(first, high)]
    corners = [to_page(point, height) for point in ink]
    return {
        "text": text_of(line),
        "symbol": False,
        "size": INK_SHARE * (bottom - top + 1) * 72 / DPI,
        "direction": (along[0], -along[1]),
        "up": (up[0], -up[1]),
        "origin": to_page(origin, height),
        "corners": corners,
        "box": bounds(corners),
        "visible": True,
    }


def thickening(strip: np.ndarray, extent_px: tuple[float, float, float, float]) -> float:
    """How far a scan has thickened a line's letters, in pixels: a scan's blur and threshold move
    every edge of the ink out alike (Baird's defect model, the scan model here), so
    the letters' height and their strokes' width grow by the same amount. Their difference does
    not, and lettering's strokes are a known share of its height (`LETTERING_STROKE`), so
    height = (measured height - measured stroke) / (1 - share). The stroke is the median run of
    ink across the letters' rows. None is taken where the ink is thinner than lettering's."""
    letters = letters_of(ink_shapes(strip))
    runs = []
    for top, bottom, left, right in letters:
        for row in strip[top : bottom + 1, left:right] < 128:
            runs += [end - start for start, end in boxes.runs_of(row)]
    if not runs:
        return 0.0
    measured = extent_px[1] - extent_px[0] + 1
    true = (measured - float(np.median(runs))) / (1 - LETTERING_STROKE)
    return max(0.0, measured - true)


def page_spread(lines: list[Line], grey: np.ndarray, rotation: int) -> float:
    """A scanned page's thickening, in pixels: the median of its kept lines' (`thickening`), over
    lines of at least SPREAD_LETTERS letters. A scan's blur and threshold are the same over the
    whole page, and a short line ("4×", "⌀") holds too few strokes to measure it."""
    found = []
    for line in lines:
        if line["way"] is None:
            continue
        strip = crops.cut(grey, line["box"], upright_turn(line, rotation))
        if len(letters_of(ink_shapes(strip))) >= SPREAD_LETTERS:
            found.append(thickening(strip, ink_extent(strip)))
    return float(np.median(found)) if found else 0.0


def symbols_only(text: str) -> bool:
    """Whether a drawn line holds dimension symbols alone ("⌀"). Its ink is a symbol's height, not
    a type size, so it is a symbol object: it joins its line whatever its measured size, as an
    object in a symbol font does (`elements.same_line`)."""
    marks = "".join(text.split())
    return bool(marks) and all(mark in drawn_symbols.DIMENSION for mark in marks)


def drawn(
    number: int,
    height: float,
    lines: list[Line],
    grey: np.ndarray,
    rotation: int,
    scanned: bool = False,
) -> Drawn:
    """Page `number`'s drawn lines, read from its render `grey` (the page turned `rotation`
    degrees for display): the kept ones as text objects, the rest unread."""
    objects = []
    unread: list[Unread] = []
    spread = page_spread(lines, grey, rotation) if scanned else None
    for line in lines:
        if line["way"] is not None:
            objects.append(text_object(line, grey, height, rotation, spread))
        else:
            box = bounds([to_page(point, height) for point in line["box"]])
            unread.append(
                {"page": number, "box": box, "first": line["first"], "second": line["second"]}
            )
    return {"page": number, "objects": objects, "unread": unread}


def pseudo_chars(obj: TextObject, index: int) -> list[Char]:
    letters = [c for c in obj["text"] if not c.isspace()]
    points = deteval.pseudo_characters(obj["corners"], obj["direction"], obj["up"], len(letters))
    return [
        {"text": letter, "box": (x - DOT, y - DOT, x + DOT, y + DOT), "visible": True, "obj": index}
        for letter, (x, y) in zip(letters, points, strict=True)
    ]


def holds_characters(box: Box, chars: list[Char]) -> bool:
    for char in chars:
        if not char["visible"] or not char["text"].strip():
            continue
        x = (char["box"][0] + char["box"][2]) / 2
        y = (char["box"][1] + char["box"][3]) / 2
        if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            return True
    return False


def merged(page: Page, found: Drawn) -> tuple[Page, list[Unread]]:
    """The page with the drawn objects added after its own, and the unread lines, each left out
    where its box holds a visible character's centre (the character path reads it). A drawn
    object of dimension symbols alone is a symbol object (`symbols_only`)."""
    objects = list(page["objects"])
    chars = list(page["chars"])
    for obj in found["objects"]:
        if holds_characters(obj["box"], page["chars"]):
            continue
        chars += pseudo_chars(obj, len(objects))
        objects.append({**obj, "symbol": obj["symbol"] or symbols_only(obj["text"])})
    unread = [u for u in found["unread"] if not holds_characters(u["box"], page["chars"])]
    return {**page, "objects": objects, "chars": chars}, unread


# The text detector, the first reader and its classes (`boxes.session`, `crops.session`,
# `crops.characters`).
Sessions = tuple[Any, Any, list[str]]


def sessions() -> Sessions:
    return boxes.session(), crops.session(), crops.characters()


def page_lines(
    document: Any, page: Page, loaded: Sessions, second: Ask, bias: float | None = None
) -> tuple[list[Line], np.ndarray]:
    """One page rendered at `boxes.DPI` with its rotation set to 0, boxed by the text detector,
    and read by both readers (`drawn_text.lines`), with its render; a box over visible characters
    is left to the character path before any reading."""
    detector, reader, classes = loaded
    grey = boxes.render(document[page["number"] - 1])
    height = page["size"][1]
    quads = []
    for quad in boxes.find(detector, grey):
        box = bounds([to_page(point, height) for point in quad])
        if not holds_characters(box, page["chars"]):
            quads.append(quad)
    return drawn_text.lines(quads, reader, classes, grey, second, bias), grey


def read(data: bytes, pages: list[Page], second: Ask, bias: float | None = None) -> list[Drawn]:
    """Each page's drawn text (`page_passes`, `shipped`). `pages` are the same file's character
    pages; `second` is the vision model's answer for a crop; `bias` steers the first reader."""
    loaded = sessions()
    document = limits.open_pdf(data)
    found = []
    for page in pages:
        passes = page_passes(document, page, loaded, second, bias)
        found.append(shipped(page["number"], page["size"][1], passes))
    return found


class Passes(TypedDict):
    """A page's drawn lines as both passes read them, each with the render it was read from."""

    first: list[Line]
    grey: np.ndarray
    again: list[Line]  # the lines read again (`reread`); empty when there were none
    bare: np.ndarray | None  # the render without stroked-only paths; None when not read again
    rotation: int  # the page's own, read before rendering (which sets it to 0)
    scanned: NotRequired[bool]  # a page with no line work: its ink is a scan's (`thickening`)


def page_passes(
    document: Any, page: Page, loaded: Sessions, second: Ask, bias: float | None
) -> Passes:
    """One page read as the reader reads it: the first pass (`page_lines`), then the lines it
    did not agree on read again (`reread`). The evaluations read pages through this too, so
    they score the lines the reader ships."""
    pdf_page = document[page["number"] - 1]
    rotation = pdf_page.get_rotation()
    lines, grey = page_lines(document, page, loaded, second, bias)
    lines = split_fields(pdf_page, page, lines, grey, rotation, loaded, second, bias)
    lines = [settled(line, rotation) for line in lines]
    lines = lone_characters(lines, grey, loaded, second, bias, rotation)
    # Taken before reading again, which removes the stroked line work from the page. The page's
    # rotation is 0 now (`boxes.render`), so its line work lies in the render's own frame.
    ink = None
    scan_regions = [0]
    if has_line_work(pdf_page):
        ink = symbol_slots.page_ink(pdf_page, grey, page["number"])
        lines = [with_symbols(line, ink, page["size"][1]) for line in lines]
    else:
        lines = [with_scan_symbols(line, grey, page["number"], scan_regions) for line in lines]
    again = reread(document, page, loaded, second, bias, lines)
    scanned = not has_line_work(pdf_page)
    if again is None:
        return {
            "first": lines,
            "grey": grey,
            "again": [],
            "bare": None,
            "rotation": rotation,
            "scanned": scanned,
        }
    more, bare = again
    more = [settled(line, rotation) for line in more]
    more = lone_characters(more, bare, loaded, second, bias, rotation)
    if ink is not None:
        more = [with_symbols(line, ink, page["size"][1]) for line in more]
    return {
        "first": lines,
        "grey": grey,
        "again": more,
        "bare": bare,
        "rotation": rotation,
        "scanned": scanned,
    }


def with_symbols(line: Line, ink: symbol_slots.Ink, height: float) -> Line:
    """The line with the dimension symbols drawn in its box set into both readings in its way
    up (`symbol_slots`): its kept way, or for a line not kept the first reader's more confident
    way, as `drawn_text.kept_way` takes. The readings so set must agree; a line not kept before
    is then kept by `drawn_text.kept_way`'s own rule. A kept line whose readings cannot be set
    alike stays as it was read."""
    way = line["way"] if line["way"] is not None else int(np.argmax(line["confidence"]))
    second = line["second"][way]
    if second is None:
        return line
    _, along, up = frame(line["box"], line["turns"][way])
    # Image directions (y down) as page directions (y up).
    basis = (
        math.degrees(math.atan2(-along[1], along[0])),
        math.degrees(math.atan2(-up[1], up[0])),
    )
    corners = [to_page(point, height) for point in line["box"]]
    found = symbol_slots.line_columns(ink, corners, basis)
    symbols = symbol_slots.symbols_in(ink, found, basis)
    if not symbols:
        return line
    first_set = symbol_slots.set_into(line["first"][way], symbols, len(found))
    second_set = symbol_slots.set_into(second, symbols, len(found))
    if first_set is None or second_set is None:
        return line
    if not symbol_slots.leads_values(first_set, symbols):
        return line
    if not drawn_text.agreed(first_set, second_set):
        return line
    if line["way"] is None:
        firsts = list(line["first"])
        seconds = list(line["second"])
        firsts[way], seconds[way] = first_set, second_set
        if drawn_text.kept_way(firsts, line["confidence"], seconds) != way:
            return line
    elif first_set == line["first"][way]:
        return line
    return {**line, "way": way, "with_symbols": [first_set, second_set]}


def with_scan_symbols(line: Line, grey: np.ndarray, page: int, regions: list[int]) -> Line:
    """`with_symbols` for a scanned page: segment ink columns inside the line's upright crop and
    insert or replace dimension symbols where both `symbol_net` and `symbols` agree."""
    way = line["way"] if line["way"] is not None else int(np.argmax(line["confidence"]))
    second = line["second"][way]
    if second is None:
        return line
    crop = crops.cut(grey, line["box"], line["turns"][way])
    found, total = symbol_slots.scan_symbols_in(crop, page, regions)
    if not found:
        return line
    first_set = symbol_slots.set_into(line["first"][way], found, total)
    second_set = symbol_slots.set_into(second, found, total)
    if first_set is None or second_set is None:
        return line
    if not symbol_slots.leads_values(first_set, found):
        return line
    if not drawn_text.agreed(first_set, second_set):
        return line
    if line["way"] is None:
        firsts = list(line["first"])
        seconds = list(line["second"])
        firsts[way], seconds[way] = first_set, second_set
        if drawn_text.kept_way(firsts, line["confidence"], seconds) != way:
            return line
    elif first_set == line["first"][way]:
        return line
    return {**line, "way": way, "with_symbols": [first_set, second_set]}


def settled(line: Line, rotation: int) -> Line:
    """A line both readers read alike in each way up, as a different writing in each ("90" and
    "06"), takes the way the drafting convention gives (`LETTERING`: text reads left to right or
    up the sheet, GSFC X-673-64-1F 3.3), when its box shows a reading direction. Any other line
    is left as it was."""
    if line["way"] is not None:
        return line
    first, second = line["first"], line["second"]
    if not (drawn_text.agreed(first[0], second[0]) and drawn_text.agreed(first[1], second[1])):
        return line
    corner, along, _, across = line["box"]
    short, long = sorted((math.dist(corner, along), math.dist(corner, across)))
    letters = "".join(first[0].split())
    if len(letters) < 2 or long < SQUARE * short:
        return line

    def score(way: int) -> float:
        return lettering_score(on_sheet(frame(line["box"], line["turns"][way])[1], rotation))

    return {**line, "way": max((0, 1), key=score)}


def one_character(line: Line) -> bool:
    """Whether the first reader reads the line as at most one character in each way up."""
    return all(len("".join(text.split())) <= 1 for text in line["first"])


def lone_characters(
    lines: list[Line],
    grey: np.ndarray,
    loaded: Sessions,
    second: Ask,
    bias: float | None,
    rotation: int,
) -> list[Line]:
    """Each line the first reader reads as at most one character in both ways up is read in the
    turn of its box most nearly left to right on the sheet, and in its half turn (read again when
    those are not the turns it was read in), and kept in that turn only when both readers agree
    there. One letter's box shows no reading direction: a box standing on end is read a quarter
    turn round, where both readers take a letter for another ("E" for "m"), and a "9" reads "6"
    the other way up, so the reader's confidence cannot choose. Lettering is placed in a
    horizontal reading position as far as practicable (NASA GSFC X-673-64-1F, 3.3); the nearest
    longer line is no guide, as dimensions lettered up the sheet stand beside upright datum
    letters. `upright_turn` places such a line in the same turn."""
    _, reader, classes = loaded
    result = []
    for line in lines:
        if not one_character(line):
            result.append(line)
            continue
        turn = level_turn(line["box"], rotation)
        if turn not in line["turns"]:
            ways = (turn, (turn + 2) % 4)
            line = drawn_text.lines([line["box"]], reader, classes, grey, second, bias, ways)[0]
        index = line["turns"].index(turn)
        agreed = drawn_text.agreed(line["first"][index], line["second"][index])
        result.append({**line, "way": index if agreed else None})
    return result


# A kept reading that starts with a dash before a number: on a drawn page that dash can be the
# dimension line beside the value, inside the crop.
DASHED = re.compile(r"\s*[-–—−]\s*[\d.]")


def dashed(line: Line) -> bool:
    return line["way"] is not None and DASHED.match(drawn_text.text_of(line)) is not None


def field_boundary(strip: np.ndarray, least_gap: float = GAP) -> tuple[float, float] | None:
    """Find a single space at least `least_gap` ems wide before a larger run, in an upright
    crop."""
    shapes = ink_shapes(strip)
    if not shapes:
        return None
    width = strip.shape[1]
    occupied = np.zeros(width, dtype=bool)
    tallest = max(bottom - top + 1 for top, bottom, _, _ in shapes)
    for _, _, left, right in shapes:
        occupied[left:right] = True
    spaces = [
        (start, end)
        for start, end in boxes.runs_of(~occupied)
        if start != 0 and end != width and end - start >= least_gap * INK_SHARE * LETTER * tallest
    ]
    found = None
    for index, (start, end) in enumerate(spaces):
        before = letters_of([shape for shape in shapes if shape[3] <= start])
        after = letters_of([shape for shape in shapes if shape[2] >= end])
        # The words either side of the space, up to the spaces beside it: a label's last letter
        # is compared with the next word's first, not with a larger word further on.
        previous = spaces[index - 1][1] if index > 0 else 0
        following_space = spaces[index + 1][0] if index + 1 < len(spaces) else width
        last_word = letters_of([s for s in shapes if previous <= s[2] and s[3] <= start])
        next_word = letters_of([s for s in shapes if end <= s[2] and s[3] <= following_space])
        if not before or not after or not last_word or not next_word:
            continue
        last = max(last_word, key=lambda shape: shape[3])
        following = min(next_word, key=lambda shape: shape[2])
        if last[1] - last[0] + 1 > LABEL_INK_RATIO * (following[1] - following[0] + 1):
            continue
        small = float(np.median([bottom - top + 1 for top, bottom, _, _ in before]))
        large = float(np.median([bottom - top + 1 for top, bottom, _, _ in after]))
        em = INK_SHARE * large
        if small <= LABEL_INK_RATIO * large and end - start >= least_gap * em:
            if found is not None:
                return None
            found = ((start + end) / (2 * width), em * 72 / DPI)
    return found


def letters_of(shapes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """The letters among one side's shapes: those at least half as tall as its tallest, which
    leaves out stops, colons and hyphens. Judged on each side of a gap apart, since a label can be
    set at half its value's size or less ("DRAWING No." over "DR-95407" at 7 and 14 points)."""
    if not shapes:
        return []
    tallest = max(bottom - top + 1 for top, bottom, _, _ in shapes)
    return [shape for shape in shapes if shape[1] - shape[0] + 1 >= LETTER * tallest]


def field_crops(
    line: Line, grey: np.ndarray, rotation: int, least_gap: float = GAP
) -> tuple[list[Quad], float] | None:
    if line["way"] is None or len(text_of(line).split()) < 2:
        return None
    turn = upright_turn(line, rotation)
    _, direction, _ = frame(line["box"], turn)
    if on_sheet(direction, rotation)[0] < PARALLEL:
        return None
    boundary = field_boundary(crops.cut(grey, line["box"], turn), least_gap)
    if boundary is None:
        return None
    share, em = boundary
    box = line["box"]
    a, b, c, d = box[turn:] + box[:turn]
    top = (a[0] + share * (b[0] - a[0]), a[1] + share * (b[1] - a[1]))
    bottom = (d[0] + share * (c[0] - d[0]), d[1] + share * (c[1] - d[1]))
    return [[a, top, bottom, d], [top, b, c, bottom]], em


def inside_field(box: Box, cell: Box, em: float, rotation: int) -> bool:
    left, bottom, right, top = cell
    across = right - left if rotation in (90, 270) else top - bottom
    return (
        across <= FRAME_ACROSS * em
        and left <= box[0] < box[2] <= right
        and bottom <= box[1] < box[3] <= top
    )


def split_fields(
    pdf_page: Any,
    page: Page,
    lines: list[Line],
    grey: np.ndarray,
    rotation: int,
    loaded: Sessions,
    second: Ask,
    bias: float | None,
) -> list[Line]:
    """Refine a first-pass line only when its ruled cell and both new readings support it. A
    label set closer to its value than a wide space (`GAP`) is split at a word space only when
    another cell of its ruled block holds a label beside its value (`labelled_cells`). A scan's
    cells come from its pixels (`raster_cells.page_cells`): there the detector boxes a label
    and its value as one line."""
    if not lines:
        return lines
    detected_cells: list[Box] | None = None
    labelled: list[Box] | None = None
    height = page["size"][1]
    result = []
    for index, line in enumerate(lines):
        split = field_crops(line, grey, rotation)
        tight = False
        if split is None:
            split = field_crops(line, grey, rotation, SPACE)
            tight = split is not None
        if split is None:
            result.append(line)
            continue
        if detected_cells is None:
            try:
                detected_cells = raster_cells.page_cells(pdf_page, page["number"])
            except limits.Refused:
                return lines  # the optional refinement cannot refuse an existing reading
            if not detected_cells:
                return lines
        quads, em = split
        box = bounds([to_page(point, height) for point in line["box"]])
        held = [cell for cell in detected_cells if inside_field(box, cell, em, rotation)]
        if held and tight:
            if labelled is None:
                labelled = labelled_cells(lines, detected_cells, grey, height, rotation)
            if not in_labelled_block(held[0], detected_cells, labelled, em, rotation):
                held = []
        if held:
            _, reader, classes = loaded
            try:
                parts = drawn_text.lines(quads, reader, classes, grey, second, bias)
                # A part of one character ("A" after "REV") is read upright on the sheet, as any
                # lone character is: its box can stand on end and be read only sideways.
                parts = lone_characters(parts, grey, loaded, second, bias, rotation)
            except ModelServerError:
                return result + lines[index:]  # keep the readings already confirmed on this page
            if len(parts) == 2 and all(part["way"] is not None for part in parts):
                original = text_of(line).split()
                if " ".join(text_of(part) for part in parts).split() == original:
                    result.extend(parts)
                    continue
        result.append(line)
    return result


def labelled_cells(
    lines: list[Line], found: list[Box], grey: np.ndarray, height: float, rotation: int
) -> list[Box]:
    """The cells holding a label beside its value: two kept lines on one baseline, the first in
    smaller type (`LABEL_INK_RATIO`), or one kept line with a wide space before a larger run
    (`field_crops`)."""
    labelled = []
    objects = []
    for line in lines:
        if line["way"] is None:
            continue
        obj = text_object(line, grey, height, rotation)
        objects.append(obj)
        if field_crops(line, grey, rotation) is not None:
            labelled += [cell for cell in found if centre_in(obj["box"], cell)]
    for cell in found:
        inside = [obj for obj in objects if centre_in(obj["box"], cell)]
        if any(beside(a, b) for a in inside for b in inside if a is not b):
            labelled.append(cell)
    return labelled


def centre_in(box: Box, cell: Box) -> bool:
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return cell[0] < x < cell[2] and cell[1] < y < cell[3]


def beside(label: TextObject, value: TextObject) -> bool:
    """Whether `label` is a label beside `value`: on its baseline, before it, in smaller type."""
    size = value["size"]
    level = abs(label["origin"][1] - value["origin"][1]) <= BASELINE * size
    return level and label["box"][2] < value["box"][0] and label["size"] <= LABEL_INK_RATIO * size


def in_labelled_block(
    cell: Box, found: list[Box], labelled: list[Box], em: float, rotation: int
) -> bool:
    """Whether another cell of the cell's ruled block (field-sized cells sharing sides, sized as
    `inside_field` sizes them) holds a label beside its value: a block lays out its fields one
    way, so there a smaller run before a larger one is a label and its value."""
    sized = []
    for box in found:
        across = box[2] - box[0] if rotation in (90, 270) else box[3] - box[1]
        if across <= FRAME_ACROSS * em:
            sized.append(box)
    block = [cell]
    index = 0
    while index < len(block):
        for other in sized:
            if other not in block and share_side(block[index], other):
                block.append(other)
        index += 1
    return any(other != cell and other in labelled for other in block)


def first_shipped(passes: Passes) -> list[bool]:
    """Which first-pass lines the reader ships: every kept one, and every one not kept unless a
    line read again and kept lies in it (the new reading replaces it). A kept reading starting
    with a dash before a number is replaced the same way when its reading again is kept."""
    kept_boxes = [bounds(line["box"]) for line in passes["again"] if line["way"] is not None]
    shipped = []
    for line in passes["first"]:
        replaceable = line["way"] is None or dashed(line)
        shipped.append(not (replaceable and holds_any(line, kept_boxes)))
    return shipped


def again_shipped(passes: Passes) -> list[bool]:
    """Which lines read again the reader ships: every kept one, and every one not kept that lies
    in a first-pass line they replace (`first_shipped`). One lying in a line still shipped as
    not read would list the same text for the person twice."""
    keep = first_shipped(passes)
    replaced = [line for line, kept in zip(passes["first"], keep, strict=True) if not kept]
    found = []
    for line in passes["again"]:
        inside = [bounds(line["box"])]
        found.append(line["way"] is not None or any(holds_any(r, inside) for r in replaced))
    return found


def shipped(number: int, height: float, passes: Passes) -> Drawn:
    """Page `number`'s drawn text from both passes: the first-pass lines shipped
    (`first_shipped`), then the lines read again that are shipped (`again_shipped`)."""
    keep = first_shipped(passes)
    first = [line for line, kept in zip(passes["first"], keep, strict=True) if kept]
    rotation = passes["rotation"]
    scanned = passes.get("scanned", False)
    record = drawn(number, height, first, passes["grey"], rotation, scanned)
    keep_again = again_shipped(passes)
    again = [line for line, kept in zip(passes["again"], keep_again, strict=True) if kept]
    if not again:
        return record
    assert passes["bare"] is not None
    extra = drawn(number, height, again, passes["bare"], rotation, scanned)
    return {
        "page": number,
        "objects": record["objects"] + extra["objects"],
        "unread": record["unread"] + extra["unread"],
    }


def holds_any(line: Line, boxes_px: list[Box]) -> bool:
    """Whether the line's box (pixels) holds the centre of any of the boxes."""
    left, top, right, bottom = bounds(line["box"])
    for box in boxes_px:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if left <= x <= right and top <= y <= bottom:
            return True
    return False


def reread(
    document: Any, page: Page, loaded: Sessions, second: Ask, bias: float | None, lines: list[Line]
) -> tuple[list[Line], np.ndarray] | None:
    """The lines the two readers did not agree on, found and read again on the page rendered
    without its stroked-only paths (`without_line_work`); None on a page with none to read
    again. Lines kept before are kept as they were."""
    # Also read again: a kept reading starting with a dash before a number. Without the stroked
    # lines a dimension line beside the value is gone, while a printed minus, part of the
    # text's own filled glyphs, stays.
    unread = [bounds(line["box"]) for line in lines if line["way"] is None or dashed(line)]
    pdf_page = document[page["number"] - 1]
    if not unread or not has_line_work(pdf_page):
        return None
    detector, reader, classes = loaded
    bare = boxes.render(without_line_work(pdf_page))
    height = page["size"][1]
    quads = []
    for quad in boxes.find(detector, bare):
        box = bounds([to_page(point, height) for point in quad])
        if holds_characters(box, page["chars"]):
            continue
        # A line read again lies within the line not read: on the page without its lines, the
        # detector can join a frame's cells into one line, and their characters would then fall
        # into the wrong cells.
        left, top, right, bottom = bounds(quad)
        for u in unread:
            if u[0] - REREAD_PAD <= left and right <= u[2] + REREAD_PAD:
                if u[1] - REREAD_PAD <= top and bottom <= u[3] + REREAD_PAD:
                    quads.append(quad)
                    break
    return drawn_text.lines(quads, reader, classes, bare, second, bias), bare


REREAD_PAD = 3.0  # pixels a line read again may reach past the line not read


def without_line_work(pdf_page: Any) -> Any:
    """The page with its stroked-only paths removed, for reading again the lines the readers did
    not agree on. On a page drawn as strokes the text is filled outlines (NIST's with a thin
    stroked edge too), while frame lines, leaders and symbols drawn as lines are stroked only:
    read with them, a line holding a symbol drawn as lines was read by neither reader alike on
    development sheets. The symbols themselves are read from the page as it is (`drawn_symbols`)."""
    for obj in list(pdf_page.get_objects(max_depth=0)):
        if obj.type != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        fill = ctypes.c_int()
        stroke = ctypes.c_int()
        pdfium_c.FPDFPath_GetDrawMode(obj.raw, ctypes.byref(fill), ctypes.byref(stroke))
        if stroke.value and not fill.value:
            pdf_page.remove_obj(obj)
    pdf_page.gen_content()
    return pdf_page
