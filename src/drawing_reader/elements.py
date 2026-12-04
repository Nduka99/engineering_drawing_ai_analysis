"""Group a page's visible text objects into elements: an element is one typeset unit of text,
such as a dimension with its stacked tolerance, a note's lines, or a title-block value.

Drawings set text on many planes (rotated, or sheared in isometric views), so every measure is
taken along and across each text object's own baseline, in ems (the type size in points).
The rules come from measuring NIST's test drawings and synthetic sheets:

- Objects join a line when they lie on one plane (baseline and upright directions within 2
  degrees), are set in one type size (within 5%), stand on one baseline (within 0.2 em) and
  leave gaps of at most half an em, a wide word space: parts of one text were measured at most
  0.35 em apart, separate texts on one baseline (frame cells, note numbers, a datum letter
  beside its note) at least 0.41 em. Type size separates captions from the values beside them
  and the letters drawn inside circles from their frames. An object in a GD&T symbol font joins
  whatever its size, because such fonts set a symbol larger than the text it leads.
- A stacked tolerance joins its value: two lines of the value's size, one above the other (at
  most an em apart, overlapping along the line), centred on the value's baseline (within 0.2 em)
  and starting within half an em after it, none of the three holding a word. A lone letter
  beside a line, such as a datum feature's letter next to its note, stays apart even when it
  sits between two baselines.
- A line holding a word of two or more letters joins such a line of the same size above or
  below it, up to 1.75 em apart (more than the widest usual leading, 1.5 em, less than a
  paragraph break, 2 em), when the two overlap or lie within half an em along the line: the
  lines of one note. Any other line, a dimension or a tolerance, stands alone, because hole
  callouts are written one characteristic per line.
- An element whose word line lies that close to a line holding no word (a dimension, a frame's
  cells) on its plane, whatever their type sizes, is marked as set beside a callout: a note
  such as "4 COPLANAR SURFACES" under a frame belongs to it (ISO 1101:2017, clause 8.4,
  indications adjacent to the tolerance indicator). The sizes are not compared because NIST sets
  a frame's cells 12.5% larger than the note beneath them. The element stays apart; the mark
  only records the neighbour.
- Reading order: objects stacked one above another (overlapping along the line by more than
  half the shorter) read top to bottom, as a stacked tolerance reads upper then lower; otherwise
  along the line. A note's lines read top to bottom.
- A text object can leave a gap between two of its characters that holds other text, as NIST's
  general note "4. [frame] APPLIES TO ALL" holds its inline frame's cells. Such an object is
  cut at that gap, by its characters' positions, and its pieces and the objects in the gap form
  one line read in place, whatever their baselines. Text extractors order characters by
  position for the same reason (pdfplumber's `use_text_flow` is off by default). An object in a
  symbol font never holds others.

Frames and datum feature symbols are drawn as lines, which this module does not read, so their
cells and letters come out as separate elements.
"""

import math
import re
from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from typing import TypedDict

from drawing_reader.characters import Box, Char, Page, Point, TextObject
from drawing_reader.matcher import tokens

PARALLEL = math.cos(math.radians(2.0))
SIZE_RATIO = 0.95
BASELINE = 0.2  # em
GAP = 0.5  # em: a wide word space; a space is 0.28-0.32 em in common drawing fonts
LEADING = 1.75  # em
SPACE = 0.2  # em: a gap at least this wide between two objects is a space
STACKED = 0.5  # of the shorter object's length
STACK = 1.0  # em: how far apart the two lines of a stacked tolerance may stand
DIAMETER_SYMBOLS = {"⌀", "Ø", "ø", "∅"}
LEADING_NUMBER = re.compile(r"\.?\d")
SYMBOL_GAP = 0.8  # em of the larger object: space between a standalone diameter sign and its value
# A note list numbers each note where it starts: a stopped number ("2.") just before the note's
# first line, or joined to it ("2. DEBURR"). A bare number is left out: beside a line it is as
# often a flag's or a dimension's.
NOTE_NUMBER = re.compile(r"\d{1,2}\.")
NUMBERED = re.compile(r"\d{1,2}\. +\S")
BESIDE = 6.0  # ems: how far before its note a number may end (as `structure.BESIDE`)


class Element(TypedDict):
    page: int
    text: str
    box: Box
    size: float  # type size in points: the largest of its lines' sizes
    callout: bool  # one of its word lines borders a line holding no word, on its plane


class Spot(TypedDict):
    """A text object placed on its plane: its extent along the baseline and its baseline's
    height, both in points from the plane's reference object. The pieces of an object that holds
    others in a gap, and the objects it holds, share a run number; any other spot's is -1."""

    obj: TextObject
    start: float
    end: float
    baseline: float
    run: int


class Line(TypedDict):
    """A line of objects in reading order, with what the grouping rules ask of it."""

    spots: list[Spot]
    text: str
    words: bool  # holds a word of two or more letters
    size: float
    start: float
    end: float
    baseline: float  # its first object's


def page_elements(page: Page) -> list[Element]:
    """The page's elements, top of the page first."""
    found = []
    objects = page["objects"]
    shown = [index for index, obj in enumerate(objects) if obj["visible"] and obj["text"].strip()]
    letters: dict[int, list[Char]] = {}
    for char in page["chars"]:
        if char["text"].strip():
            letters.setdefault(char["obj"], []).append(char)
    for plane in planes([objects[index] for index in shown]):
        members = [shown[position] for position in plane]
        spots = held_in_gaps([(objects[index], letters.get(index, [])) for index in members])
        reach = max(BASELINE * max(spot["obj"]["size"] for spot in spots), run_spread(spots))
        groups = clusters(spots, reach, same_line_or_run)
        lines = with_leading_symbols([line_of(group) for group in groups], objects[members[0]])
        lines = with_stacked_tolerances(lines)
        reach = LEADING * max(line["size"] for line in lines)
        bordering: list[Line] = []
        for first, second in near_pairs(lines, reach):
            if borders(lines[first], lines[second]):
                bordering.extend((lines[first], lines[second]))
        starts = [line for line in lines if line["words"] and numbered(line, lines)]
        for block in clusters(lines, reach, partial(same_note, starts=starts)):
            callout = any(line["words"] and any(line is b for b in bordering) for line in block)
            found.append(element(page["number"], block, callout))
    found.sort(key=lambda e: (-e["box"][3], e["box"][0]))
    return found


def dot(first: Point, second: Point) -> float:
    return first[0] * second[0] + first[1] * second[1]


def same_plane(first: TextObject, second: TextObject) -> bool:
    return (
        dot(first["direction"], second["direction"]) >= PARALLEL
        and dot(first["up"], second["up"]) >= PARALLEL
    )


def planes(objects: list[TextObject]) -> list[list[int]]:
    """The objects split by plane, as positions in `objects`, each plane in page order."""
    found: list[list[int]] = []
    for position, obj in enumerate(objects):
        for plane in found:
            if same_plane(objects[plane[0]], obj):
                plane.append(position)
                break
        else:
            found.append([position])
    return found


def plane_point(reference: TextObject, point: Point) -> Point:
    """The point in the reference's plane: how far along its baseline and how far up."""
    ux, uy = reference["direction"]
    vx, vy = reference["up"]
    det = ux * vy - uy * vx
    x, y = point
    return ((x * vy - y * vx) / det, (ux * y - uy * x) / det)


def placed(reference: TextObject, obj: TextObject) -> Spot:
    along = [plane_point(reference, corner)[0] for corner in obj["corners"]]
    return {
        "obj": obj,
        "start": min(along),
        "end": max(along),
        "baseline": plane_point(reference, obj["origin"])[1],
        "run": -1,
    }


def box_corners(box: Box) -> list[Point]:
    left, bottom, right, top = box
    return [(left, bottom), (right, bottom), (right, top), (left, top)]


def extent(reference: TextObject, corners: list[Point], axis: int) -> tuple[float, float]:
    """How far the corners reach along (axis 0) or across (axis 1) the reference's plane."""
    values = [plane_point(reference, corner)[axis] for corner in corners]
    return min(values), max(values)


def held_in_gaps(plane: list[tuple[TextObject, list[Char]]]) -> list[Spot]:
    """The plane's objects as spots. An object whose characters leave a gap holding another
    object of the plane (inside the gap along the line, overlapping it across) is cut at each
    such gap; its pieces and the objects they hold share a run, numbered by its position."""
    reference = plane[0][0]
    spots = [placed(reference, obj) for obj, _ in plane]
    starts = sorted((spot["start"], index) for index, spot in enumerate(spots))
    found: list[Spot] = []
    for position, (obj, chars) in enumerate(plane):
        glyphs = sorted(chars, key=lambda c: extent(reference, box_corners(c["box"]), 0))
        cuts = (
            [] if obj["symbol"] else gaps_holding(reference, plane, spots, starts, position, glyphs)
        )
        pieces = cut_text(obj["text"], cuts, len(glyphs)) if cuts else None
        if pieces is None:
            found.append(spots[position])
            continue
        bounds = [0, *cuts, len(glyphs)]
        for text, first, last in zip(pieces, bounds, bounds[1:], strict=False):
            spot = placed(reference, piece(obj, text, glyphs[first:last]))
            spot["run"] = position
            found.append(spot)
    return found


def gaps_holding(
    reference: TextObject,
    plane: list[tuple[TextObject, list[Char]]],
    spots: list[Spot],
    starts: list[tuple[float, int]],
    position: int,
    glyphs: list[Char],
) -> list[int]:
    """Where the object at `position` holds others: for each gap between two of its characters
    (in order along the line) that holds another spot, the number of characters before it. Each
    spot held is given the holder's run. `starts` lists the spots' starts in order, so only the
    spots starting inside a gap are looked at."""
    across = extent(reference, plane[position][0]["corners"], 1)
    reaches = [extent(reference, box_corners(c["box"]), 0) for c in glyphs]
    cuts = []
    for count in range(1, len(reaches)):
        gap = (reaches[count - 1][1], reaches[count][0])
        held = False
        index = bisect_left(starts, (gap[0], -1))
        while index < len(starts) and starts[index][0] <= gap[1]:
            other = starts[index][1]
            index += 1
            spot = spots[other]
            if other == position or spot["end"] > gap[1]:
                continue
            other_across = extent(reference, plane[other][0]["corners"], 1)
            if min(across[1], other_across[1]) > max(across[0], other_across[0]):
                spot["run"] = position
                held = True
        if held:
            cuts.append(count)
    return cuts


def cut_text(text: str, cuts: list[int], count: int) -> list[str] | None:
    """The text cut after each number of non-space characters in `cuts`, each piece stripped; None
    when the text does not hold `count` non-space characters, as its characters do."""
    if sum(1 for char in text if not char.isspace()) != count:
        return None
    pieces = []
    current = ""
    seen = 0
    remaining = list(cuts)
    for char in text:
        if not char.isspace():
            if remaining and seen == remaining[0]:
                pieces.append(current.strip())
                current = ""
                remaining.pop(0)
            seen += 1
        current += char
    pieces.append(current.strip())
    return pieces


def piece(obj: TextObject, text: str, chars: list[Char]) -> TextObject:
    """The part of a text object drawn by `chars`: its text and their box, the rest the
    object's own."""
    boxes = [c["box"] for c in chars]
    box = (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )
    return {
        "text": text,
        "symbol": obj["symbol"],
        "size": obj["size"],
        "direction": obj["direction"],
        "up": obj["up"],
        "origin": obj["origin"],
        "corners": box_corners(box),
        "box": box,
        "visible": obj["visible"],
    }


def same_line_or_run(first: Spot, second: Spot) -> bool:
    """Whether two spots join one line: by the line rule, or as one run of a holding object."""
    if first["run"] != -1 and first["run"] == second["run"]:
        return True
    return same_line(first, second)


def run_spread(spots: list[Spot]) -> float:
    """The largest baseline difference within any run, so that clustering compares its members."""
    spread = 0.0
    for spot in spots:
        if spot["run"] == -1:
            continue
        members = [other["baseline"] for other in spots if other["run"] == spot["run"]]
        spread = max(spread, max(members) - min(members))
    return spread


def is_symbol_spot(spot: Spot) -> bool:
    """Whether a spot is a GD&T symbol font object or a standalone diameter symbol."""
    return spot["obj"]["symbol"] or spot["obj"]["text"].strip() in DIAMETER_SYMBOLS


def em(spots: list[Spot]) -> float:
    """The type size of text set together: its largest size not in a symbol font or lone symbol."""
    sizes = [spot["obj"]["size"] for spot in spots if not is_symbol_spot(spot)]
    return max(sizes or [spot["obj"]["size"] for spot in spots])


def sizes_agree(first: float, second: float) -> bool:
    return min(first, second) >= SIZE_RATIO * max(first, second)


def gap(first: tuple[float, float], second: tuple[float, float]) -> float:
    """The space between two extents along a line; negative when they overlap."""
    return max(first[0], second[0]) - min(first[1], second[1])


def same_line(first: Spot, second: Spot) -> bool:
    a, b = first["obj"], second["obj"]
    if not (a["symbol"] or b["symbol"] or sizes_agree(a["size"], b["size"])):
        return False
    size = em([first, second])
    if abs(first["baseline"] - second["baseline"]) > BASELINE * size:
        return False
    extents = (first["start"], first["end"]), (second["start"], second["end"])
    return gap(*extents) <= GAP * size


def stacked(first: Spot, second: Spot) -> bool:
    overlap = min(first["end"], second["end"]) - max(first["start"], second["start"])
    shorter = min(first["end"] - first["start"], second["end"] - second["start"])
    return overlap > STACKED * shorter


def reading_order(spots: list[Spot]) -> list[Spot]:
    """Along the line; objects stacked one above another top to bottom."""
    columns: list[list[Spot]] = []
    for spot in sorted(spots, key=lambda s: s["start"]):
        if columns and any(stacked(member, spot) for member in columns[-1]):
            columns[-1].append(spot)
        else:
            columns.append([spot])
    ordered = []
    for column in columns:
        ordered.extend(sorted(column, key=lambda s: -s["baseline"]))
    return ordered


def line_of(spots: list[Spot]) -> Line:
    """A line of objects with its facts worked out once."""
    ordered = reading_order(spots)
    text = line_text(ordered)
    return {
        "spots": ordered,
        "text": text,
        "words": any(len(token) >= 2 and token.isalpha() for token in tokens(text)),
        "size": em(ordered),
        "start": min(spot["start"] for spot in ordered),
        "end": max(spot["end"] for spot in ordered),
        "baseline": ordered[0]["baseline"],
    }


def line_text(line: list[Spot]) -> str:
    """The line's text: objects joined with a space where the PDF has one, where the next
    stands on another baseline (a stacked tolerance), or where a gap a space wide or more
    separates them."""
    size = em(line)
    text = line[0]["obj"]["text"]
    for previous, spot in zip(line, line[1:], strict=False):
        between = spot["start"] - previous["end"]
        rise = abs(spot["baseline"] - previous["baseline"])
        if rise > BASELINE * size or between >= SPACE * size:
            text += " "
        text += spot["obj"]["text"]
    return " ".join(text.split())


def stacked_pair(upper: Line, lower: Line) -> bool:
    """Whether two lines stand one above the other as a tolerance's upper and lower limits."""
    if upper["words"] or lower["words"] or not sizes_agree(upper["size"], lower["size"]):
        return False
    if not 0 < upper["baseline"] - lower["baseline"] <= STACK * upper["size"]:
        return False
    overlap = min(upper["end"], lower["end"]) - max(upper["start"], lower["start"])
    shorter = min(upper["end"] - upper["start"], lower["end"] - lower["start"])
    return overlap > STACKED * shorter


def follows(value: Line, upper: Line, lower: Line) -> bool:
    """Whether a stacked pair is the value's tolerance: centred on its baseline, right after it."""
    size = value["size"]
    if value["words"] or not sizes_agree(size, upper["size"]):
        return False
    middle = (upper["baseline"] + lower["baseline"]) / 2
    if abs(middle - value["baseline"]) > BASELINE * size:
        return False
    pair = (min(upper["start"], lower["start"]), max(upper["end"], lower["end"]))
    return pair[0] > value["start"] and gap((value["start"], value["end"]), pair) <= GAP * size


def line_mid_across(line: Line, reference: TextObject) -> float:
    """The line's midpoint across the plane, from its spots' corners."""
    lows, highs = [], []
    for spot in line["spots"]:
        low, high = extent(reference, spot["obj"]["corners"], 1)
        lows.append(low)
        highs.append(high)
    return (min(lows) + max(highs)) / 2


def with_leading_symbols(lines: list[Line], reference: TextObject) -> list[Line]:
    """Join a standalone diameter symbol set larger/lower (e.g. lowercase ø sized up to match
    digits) to the number-leading line immediately to its right on the same plane."""
    mids = [line_mid_across(line, reference) for line in lines]
    taken: set[int] = set()
    joined: dict[int, Line] = {}
    for index, sym in enumerate(lines):
        if sym["text"].strip() not in DIAMETER_SYMBOLS:
            continue
        best: tuple[float, int] | None = None
        for other_index, other in enumerate(lines):
            if other_index == index or other_index in taken or other_index in joined:
                continue
            if not LEADING_NUMBER.match(other["text"].lstrip()):
                continue
            size = max(sym["size"], other["size"])
            dx = other["start"] - sym["end"]
            if not (-0.2 * size <= dx <= SYMBOL_GAP * size):
                continue
            if abs(mids[index] - mids[other_index]) > 0.5 * size:
                continue
            if best is None or dx < best[0]:
                best = (dx, other_index)
        if best is not None:
            target = best[1]
            joined[target] = line_of(sym["spots"] + lines[target]["spots"])
            taken.add(index)
    return [joined.get(index, line) for index, line in enumerate(lines) if index not in taken]


def with_stacked_tolerances(lines: list[Line]) -> list[Line]:
    """The lines, each stacked tolerance joined to the value it follows. Only lines holding no
    word take part, and only lines near each other's baseline are compared."""
    bare = [index for index, line in enumerate(lines) if not line["words"]]
    reach = STACK * max((lines[index]["size"] for index in bare), default=0.0)
    pairs = []
    for first, second in near_pairs([lines[index] for index in bare], reach):
        upper, lower = sorted((bare[first], bare[second]), key=lambda i: -lines[i]["baseline"])
        if stacked_pair(lines[upper], lines[lower]):
            pairs.append((upper, lower))
    taken: set[int] = set()
    joined: dict[int, Line] = {}
    for upper, lower in pairs:
        if upper in taken or lower in taken:
            continue
        for index in bare:
            if index in taken or index in (upper, lower):
                continue
            if follows(lines[index], lines[upper], lines[lower]):
                spots = joined.get(index, lines[index])["spots"]
                joined[index] = line_of(spots + lines[upper]["spots"] + lines[lower]["spots"])
                taken.update((upper, lower))
                break
    return [joined.get(index, line) for index, line in enumerate(lines) if index not in taken]


def same_block(first: Line, second: Line) -> bool:
    if not (first["words"] and second["words"]):
        return False
    if not sizes_agree(first["size"], second["size"]):
        return False
    size = max(first["size"], second["size"])
    if abs(first["baseline"] - second["baseline"]) > LEADING * size:
        return False
    return gap((first["start"], first["end"]), (second["start"], second["end"])) <= GAP * size


def numbered(line: Line, lines: list[Line]) -> bool:
    """Whether a word line starts a numbered note: its text opens with a stopped note number, or
    a line holding no word reads as one and ends at most BESIDE ems before it, level with it."""
    if NUMBERED.match(line["text"]):
        return True
    size = line["size"]
    for other in lines:
        if other["words"] or not NOTE_NUMBER.fullmatch(other["text"].strip()):
            continue
        before = line["start"] - other["end"]
        if 0 <= before <= BESIDE * size and abs(other["baseline"] - line["baseline"]) <= size:
            return True
    return False


def same_note(first: Line, second: Line, starts: list[Line]) -> bool:
    """`same_block`, except that a line starting a numbered note joins no line above it: on a
    scan a line's type size is measured from its ink, up to 12% large, so notes set two ems
    apart would otherwise fall within the 1.75-em leading."""
    lower = first if first["baseline"] < second["baseline"] else second
    return same_block(first, second) and not any(lower is start for start in starts)


def borders(first: Line, second: Line) -> bool:
    """A word line and a line holding no word that lie as close as two lines of one note
    (`same_block`'s distances), whatever their type sizes."""
    if first["words"] == second["words"]:
        return False
    size = max(first["size"], second["size"])
    if abs(first["baseline"] - second["baseline"]) > LEADING * size:
        return False
    return gap((first["start"], first["end"]), (second["start"], second["end"])) <= GAP * size


def near_pairs(items: Sequence[Line | Spot], reach: float) -> Iterator[tuple[int, int]]:
    """Every pair of items, by index, whose baselines differ by at most `reach`. Items are
    sorted by baseline first, so items far apart are never compared."""
    order = sorted(range(len(items)), key=lambda index: items[index]["baseline"])
    for position, first in enumerate(order):
        for second in order[position + 1 :]:
            if items[second]["baseline"] - items[first]["baseline"] > reach:
                break
            yield first, second


def root(group: list[int], index: int) -> int:
    """The index naming the group the item at `index` belongs to."""
    while group[index] != index:
        group[index] = group[group[index]]  # halve the path, so later look-ups are short
        index = group[index]
    return index


def clusters[T: (Line, Spot)](
    items: list[T], reach: float, linked: Callable[[T, T], bool]
) -> list[list[T]]:
    """The items in groups joined by `linked`, directly or through other items; each group
    keeps the items' order. Items whose baselines differ by more than `reach` are never
    linked, so they are not compared."""
    group = list(range(len(items)))
    for first, second in near_pairs(items, reach):
        if linked(items[first], items[second]):
            group[root(group, first)] = root(group, second)
    members: dict[int, list[T]] = {}
    for index, item in enumerate(items):
        members.setdefault(root(group, index), []).append(item)
    return list(members.values())


def element(page: int, block: list[Line], callout: bool) -> Element:
    lines = sorted(block, key=lambda line: -line["baseline"])
    text = " ".join(line["text"] for line in lines)
    boxes = [spot["obj"]["box"] for line in lines for spot in line["spots"]]
    box = (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )
    size = max(line["size"] for line in lines)
    return {"page": page, "text": text, "box": box, "size": size, "callout": callout}
