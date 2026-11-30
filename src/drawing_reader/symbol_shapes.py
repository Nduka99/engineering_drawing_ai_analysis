"""The line-work reader of drafting symbols, for pages that store their line work: a region's
strokes read by shape rules, independently of the pixel reader's templates (`symbols`), so the
two readers can be required to agree.

The rules describe each symbol as ISO 1101:2004 Table 1 and ISO 7083:1983 draw it, in words: a
straightness symbol is one horizontal line; a position symbol a circle crossed by a horizontal
and a vertical line longer than its diameter; a parallelism symbol two parallel slanted lines;
and so on. They use counts, directions, closure and where pieces meet, never a symbol's exact
proportions, which differ between drawings.

Input: the region's subpaths as point lists in the frame's own axes (x right, y up), each marked
stroked or filled. Each stroked subpath is cut where it turns by more than CORNER degrees; a piece
whose points all lie within STRAIGHT of its chord is a line, any other an arc fitted by least
squares (a circle when it turns most of the way round). A small filled triangle is an arrowhead.
Any other filled outline is a glyph (a letter, or a symbol set in a font), which this reader does
not read: the region gets no reading, and a disagreement goes to the person.
"""

import math
from itertools import combinations
from typing import TypedDict

CORNER = 35.0  # degrees: a turn sharper than this between two segments cuts a subpath
STRAIGHT = 0.04  # of the chord's length: the most a line's points may stray from its chord
FULL = 300.0  # degrees: an arc turning further round is a circle
LEVEL = 12.0  # degrees: the most a horizontal or vertical line may lean
NEAR = 0.1  # of the region's larger side: how close two ends must be to meet
# Concentricity's inner circle against its outer: ISO 7083 figure 11 draws 0.53, development styles
# up to 0.6; a letter O or 0 drawn as stroked outlines holds its two edges at 0.75 (measured), so
# it is no concentricity symbol.
INNER = 0.68
HEAD = (
    0.55  # of the region's larger side: the longest an arrowhead may be (ISO 7083 figure 13: 0.47)
)


class Subpath(TypedDict):
    points: list[tuple[float, float]]
    filled: bool


class Line(TypedDict):
    start: tuple[float, float]
    end: tuple[float, float]
    angle: float  # degrees from +x, 0 up to 180
    length: float


class Arc(TypedDict):
    centre: tuple[float, float]
    radius: float
    span: float  # degrees turned
    middle: tuple[float, float]  # the point halfway along
    ends: tuple[tuple[float, float], tuple[float, float]]


class Head(TypedDict):
    tip: tuple[float, float]
    size: float


class Pieces(TypedDict):
    lines: list[Line]
    arcs: list[Arc]
    circles: list[Arc]
    heads: list[Head]
    glyphs: int


# ---- pieces -------------------------------------------------------------------------------


def turn(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    """The angle in degrees by which the path a-b-c turns at b."""
    first = math.atan2(b[1] - a[1], b[0] - a[0])
    second = math.atan2(c[1] - b[1], c[0] - b[0])
    turned = abs(math.degrees(second - first)) % 360.0
    return min(turned, 360.0 - turned)


def cut(points: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """A subpath cut at its sharp corners, repeated points dropped."""
    kept = [points[0]]
    for point in points[1:]:
        if math.dist(point, kept[-1]) > 1e-6:
            kept.append(point)
    pieces = [[kept[0]]]
    for index in range(1, len(kept)):
        pieces[-1].append(kept[index])
        if index + 1 < len(kept) and turn(kept[index - 1], kept[index], kept[index + 1]) > CORNER:
            pieces.append([kept[index]])
    return [piece for piece in pieces if len(piece) >= 2]


def as_line(piece: list[tuple[float, float]]) -> Line | None:
    """The piece as a line, when every point lies within STRAIGHT of its chord."""
    start, end = piece[0], piece[-1]
    length = math.dist(start, end)
    if length == 0:
        return None
    dx, dy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    for x, y in piece:
        if abs((x - start[0]) * dy - (y - start[1]) * dx) > STRAIGHT * length:
            return None
    angle = math.degrees(math.atan2(dy, dx)) % 180.0
    return {"start": start, "end": end, "angle": angle, "length": length}


def as_arc(piece: list[tuple[float, float]]) -> Arc | None:
    """The circle through the piece's points by least squares (Kasa's fit), and how far round
    the piece turns about its centre."""
    n = len(piece)
    if n < 3:
        return None
    mx = sum(x for x, _ in piece) / n
    my = sum(y for _, y in piece) / n
    u = [x - mx for x, _ in piece]
    v = [y - my for _, y in piece]
    suu = sum(a * a for a in u)
    svv = sum(b * b for b in v)
    suv = sum(a * b for a, b in zip(u, v, strict=True))
    suuu = sum(a**3 for a in u)
    svvv = sum(b**3 for b in v)
    suvv = sum(a * b * b for a, b in zip(u, v, strict=True))
    svuu = sum(b * a * a for a, b in zip(u, v, strict=True))
    det = suu * svv - suv * suv
    if abs(det) < 1e-12:
        return None
    rhs_u = (suuu + suvv) / 2
    rhs_v = (svvv + svuu) / 2
    uc = (rhs_u * svv - rhs_v * suv) / det
    vc = (suu * rhs_v - suv * rhs_u) / det
    centre = (mx + uc, my + vc)
    radius = sum(math.dist(p, centre) for p in piece) / n
    span = 0.0
    for a, b in zip(piece, piece[1:], strict=False):
        t0 = math.atan2(a[1] - centre[1], a[0] - centre[0])
        t1 = math.atan2(b[1] - centre[1], b[0] - centre[0])
        step = (t1 - t0 + math.pi) % (2 * math.pi) - math.pi
        span += step
    return {
        "centre": centre,
        "radius": radius,
        "span": abs(math.degrees(span)),
        "middle": piece[n // 2],
        "ends": (piece[0], piece[-1]),
    }


def pieces_of(subpaths: list[Subpath]) -> Pieces:
    """Every subpath's lines, arcs, circles and arrowheads, normalised so the line work's box
    is centred on the origin with its larger side 1."""
    every = [p for s in subpaths for p in s["points"]]
    found: Pieces = {"lines": [], "arcs": [], "circles": [], "heads": [], "glyphs": 0}
    if len(every) < 2:
        return found
    xs, ys = [x for x, _ in every], [y for _, y in every]
    size = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def moved(point: tuple[float, float]) -> tuple[float, float]:
        return ((point[0] - cx) / size, (point[1] - cy) / size)

    for subpath in subpaths:
        points = [moved(p) for p in subpath["points"]]
        if subpath["filled"]:
            head = as_head(points)
            if head is None:
                found["glyphs"] += 1
            else:
                found["heads"].append(head)
            continue
        for piece in cut(points):
            line = as_line(piece)
            if line is not None:
                found["lines"].append(line)
                continue
            arc = as_arc(piece)
            if arc is None:
                continue
            if arc["span"] >= FULL:
                found["circles"].append(arc)
            else:
                found["arcs"].append(arc)
    found["lines"] = joined(found["lines"])
    return found


def as_head(points: list[tuple[float, float]]) -> Head | None:
    """A small filled triangle, as an arrowhead with its tip at its sharpest corner."""
    corners = [piece[0] for piece in cut(points + points[:1])]
    unique: list[tuple[float, float]] = []
    for corner in corners:
        if all(math.dist(corner, other) > 1e-6 for other in unique):
            unique.append(corner)
    if len(unique) != 3:
        return None
    size = max(math.dist(a, b) for a in unique for b in unique)
    if size > HEAD:
        return None
    sharpest = min(
        range(3), key=lambda i: angle_at(unique[i], unique[(i + 1) % 3], unique[(i + 2) % 3])
    )
    return {"tip": unique[sharpest], "size": size}


def angle_at(apex: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    first = math.atan2(a[1] - apex[1], a[0] - apex[0])
    second = math.atan2(b[1] - apex[1], b[0] - apex[0])
    between = abs(math.degrees(first - second)) % 360.0
    return min(between, 360.0 - between)


def joined(lines: list[Line]) -> list[Line]:
    """Lines that continue one another (same direction, an end meeting an end) as one line."""
    merged = list(lines)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                together = continued(merged[i], merged[j])
                if together is not None:
                    merged[i] = together
                    del merged[j]
                    changed = True
                    break
            if changed:
                break
    return merged


def continued(first: Line, second: Line) -> Line | None:
    if apart_degrees(first["angle"], second["angle"]) > LEVEL / 2:
        return None
    ends = [first["start"], first["end"], second["start"], second["end"]]
    touching = min(
        math.dist(a, b)
        for a in (first["start"], first["end"])
        for b in (second["start"], second["end"])
    )
    if touching > NEAR / 2:
        return None
    a, b = max(((p, q) for p in ends for q in ends), key=lambda pair: math.dist(*pair))
    return as_line([a, b])


def apart_degrees(first: float, second: float) -> float:
    """The angle between two directions given modulo 180, from 0 to 90."""
    between = abs(first - second) % 180.0
    return min(between, 180.0 - between)


# ---- rules --------------------------------------------------------------------------------


def horizontal(line: Line) -> bool:
    return apart_degrees(line["angle"], 0.0) <= LEVEL


def vertical(line: Line) -> bool:
    return apart_degrees(line["angle"], 90.0) <= LEVEL


def slanted(line: Line) -> bool:
    """Leaning between the horizontal and the vertical, either way."""
    return not horizontal(line) and not vertical(line)


def parallel(first: Line, second: Line) -> bool:
    return apart_degrees(first["angle"], second["angle"]) <= LEVEL


def meet(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return math.dist(a, b) <= NEAR


def ends(line: Line) -> tuple[tuple[float, float], tuple[float, float]]:
    return line["start"], line["end"]


def low_end(line: Line) -> tuple[float, float]:
    return min(ends(line), key=lambda p: p[1])


def high_end(line: Line) -> tuple[float, float]:
    return max(ends(line), key=lambda p: p[1])


def line_distance(point: tuple[float, float], line: Line) -> float:
    """The distance from a point to the infinite line through `line`."""
    (x0, y0), (x1, y1) = ends(line)
    dx, dy = (x1 - x0) / line["length"], (y1 - y0) / line["length"]
    return abs((point[0] - x0) * dy - (point[1] - y0) * dx)


def closed_loop(lines: list[Line]) -> bool:
    """Every end of every line meets an end of another line."""
    for index, line in enumerate(lines):
        for end in ends(line):
            others = [p for j, other in enumerate(lines) if j != index for p in ends(other)]
            if not any(meet(end, p) for p in others):
                return False
    return True


def only(found: Pieces, lines: int = 0, arcs: int = 0, circles: int = 0, heads: int = 0) -> bool:
    counts = (len(found["lines"]), len(found["arcs"]), len(found["circles"]), len(found["heads"]))
    return counts == (lines, arcs, circles, heads)


def straightness(found: Pieces) -> bool:
    return only(found, lines=1) and horizontal(found["lines"][0])


def flatness(found: Pieces) -> bool:
    if not only(found, lines=4) or not closed_loop(found["lines"]):
        return False
    level = [line for line in found["lines"] if horizontal(line)]
    leaning = [line for line in found["lines"] if slanted(line)]
    return len(level) == 2 and len(leaning) == 2 and parallel(*leaning)


def circularity(found: Pieces) -> bool:
    return only(found, circles=1)


def cylindricity(found: Pieces) -> bool:
    if not only(found, lines=2, circles=1):
        return False
    first, second = found["lines"]
    circle = found["circles"][0]
    touching = all(
        0.6 * circle["radius"] <= line_distance(circle["centre"], line) <= 1.6 * circle["radius"]
        for line in (first, second)
    )
    return slanted(first) and parallel(first, second) and touching


def arc_over(arc: Arc) -> bool:
    """A half circle or so whose middle lies above its ends."""
    return 120.0 <= arc["span"] <= 240.0 and arc["middle"][1] > max(p[1] for p in arc["ends"])


def profile_of_a_line(found: Pieces) -> bool:
    return only(found, arcs=1) and arc_over(found["arcs"][0])


def profile_of_a_surface(found: Pieces) -> bool:
    if not only(found, lines=1, arcs=1) or not arc_over(found["arcs"][0]):
        return False
    chord = found["lines"][0]
    arc_ends = found["arcs"][0]["ends"]
    return horizontal(chord) and all(any(meet(a, e) for e in ends(chord)) for a in arc_ends)


def parallelism(found: Pieces) -> bool:
    if not only(found, lines=2):
        return False
    first, second = found["lines"]
    apart = not any(meet(a, b) for a in ends(first) for b in ends(second))
    return slanted(first) and parallel(first, second) and apart


def perpendicularity(found: Pieces) -> bool:
    if not only(found, lines=2):
        return False
    upright = [line for line in found["lines"] if vertical(line)]
    level = [line for line in found["lines"] if horizontal(line)]
    if len(upright) != 1 or len(level) != 1:
        return False
    foot = low_end(upright[0])
    left, right = sorted(p[0] for p in ends(level[0]))
    middle = left + 0.2 * (right - left) <= foot[0] <= right - 0.2 * (right - left)
    return middle and line_distance(foot, level[0]) <= NEAR


def angularity(found: Pieces) -> bool:
    if not only(found, lines=2):
        return False
    level = [line for line in found["lines"] if horizontal(line)]
    leaning = [line for line in found["lines"] if slanted(line)]
    if len(level) != 1 or len(leaning) != 1:
        return False
    return any(meet(a, b) for a in ends(level[0]) for b in ends(leaning[0]))


def position(found: Pieces) -> bool:
    if not only(found, lines=2, circles=1):
        return False
    circle = found["circles"][0]
    upright = [line for line in found["lines"] if vertical(line)]
    level = [line for line in found["lines"] if horizontal(line)]
    if len(upright) != 1 or len(level) != 1:
        return False
    longer = all(line["length"] >= 2.2 * circle["radius"] for line in found["lines"])
    through = all(line_distance(circle["centre"], line) <= NEAR for line in found["lines"])
    return longer and through


def concentricity(found: Pieces) -> bool:
    if not only(found, circles=2):
        return False
    outer, inner = sorted(found["circles"], key=lambda c: -c["radius"])
    same_centre = math.dist(outer["centre"], inner["centre"]) <= NEAR
    return same_centre and inner["radius"] <= INNER * outer["radius"]


def symmetry(found: Pieces) -> bool:
    if not only(found, lines=3) or not all(horizontal(line) for line in found["lines"]):
        return False
    stacked = sorted(found["lines"], key=lambda line: line["start"][1])
    middle = stacked[1]["length"] > max(stacked[0]["length"], stacked[2]["length"])
    spaced = all(abs(stacked[i + 1]["start"][1] - stacked[i]["start"][1]) >= NEAR for i in range(2))
    return middle and spaced


def headed(shaft: Line, found: Pieces) -> bool:
    """Whether an arrowhead sits at the shaft's upper end: a filled head's tip there, or two
    short lines meeting there on either side of the shaft."""
    top = high_end(shaft)
    if any(meet(head["tip"], top) for head in found["heads"]):
        return True
    barbs = [
        line
        for line in found["lines"]
        if line is not shaft
        and line["length"] <= HEAD
        and any(meet(end, top) for end in ends(line))
    ]
    return len(barbs) >= 2


def shafts(found: Pieces) -> list[Line]:
    """The slanted lines longer than an arrowhead's barb."""
    return [line for line in found["lines"] if slanted(line) and line["length"] > HEAD]


def circular_runout(found: Pieces) -> bool:
    long = shafts(found)
    if len(long) != 1 or found["arcs"] or found["circles"] or not headed(long[0], found):
        return False
    rest = len(found["lines"]) - 1
    return (rest == 2 and not found["heads"]) or (rest == 0 and len(found["heads"]) == 1)


def total_runout(found: Pieces) -> bool:
    long = shafts(found)
    if len(long) != 2 or found["arcs"] or found["circles"] or not parallel(*long):
        return False
    if not all(headed(shaft, found) for shaft in long):
        return False
    bases = [line for line in found["lines"] if horizontal(line)]
    return any(
        all(any(meet(low_end(shaft), end) for end in ends(base)) for shaft in long)
        for base in bases
    )


def diameter(found: Pieces) -> bool:
    if not only(found, lines=1, circles=1):
        return False
    stroke, circle = found["lines"][0], found["circles"][0]
    return (
        slanted(stroke)
        and line_distance(circle["centre"], stroke) <= NEAR
        and stroke["length"] >= 2.05 * circle["radius"]
    )


def counterbore(found: Pieces) -> bool:
    if not only(found, lines=3):
        return False
    upright = [line for line in found["lines"] if vertical(line)]
    level = [line for line in found["lines"] if horizontal(line)]
    if len(upright) != 2 or len(level) != 1:
        return False
    feet = [low_end(line) for line in upright]
    tops = [high_end(line) for line in upright]
    joined_feet = all(any(meet(foot, end) for end in ends(level[0])) for foot in feet)
    return joined_feet and not meet(*tops)


def countersink(found: Pieces) -> bool:
    if not only(found, lines=2) or not all(slanted(line) for line in found["lines"]):
        return False
    first, second = found["lines"]
    mirrored = (first["angle"] - 90.0) * (second["angle"] - 90.0) < 0
    return mirrored and meet(low_end(first), low_end(second))


def depth(found: Pieces) -> bool:
    upright = [line for line in found["lines"] if vertical(line) and line["length"] > HEAD]
    if len(upright) != 1 or found["arcs"] or found["circles"]:
        return False
    stem = upright[0]
    bars = [line for line in found["lines"] if horizontal(line)]
    topped = any(line_distance(high_end(stem), bar) <= NEAR for bar in bars)
    foot = low_end(stem)
    pointed = any(meet(head["tip"], foot) for head in found["heads"]) or (
        sum(
            1
            for line in found["lines"]
            if line is not stem and slanted(line) and any(meet(e, foot) for e in ends(line))
        )
        >= 2
    )
    return len(bars) == 1 and topped and pointed


def square(found: Pieces) -> bool:
    if not only(found, lines=4) or not closed_loop(found["lines"]):
        return False
    level = [line for line in found["lines"] if horizontal(line)]
    upright = [line for line in found["lines"] if vertical(line)]
    if len(level) != 2 or len(upright) != 2:
        return False
    ratio = level[0]["length"] / upright[0]["length"]
    return 0.75 <= ratio <= 1.33


def conical_taper(found: Pieces) -> bool:
    """A closed triangle with one upright side and its apex to the right of it, level with the
    side's middle half (a slope's right triangle has its far corner level with an end), and at
    most a horizontal axis besides. Its other two sides lean only a little (about 13 degrees in
    Unicode's glyph), so they are not required to read as slanted."""
    lines = found["lines"]
    if found["arcs"] or found["circles"] or found["heads"] or len(lines) not in (3, 4):
        return False
    for sides in combinations(lines, 3):
        rest = [line for line in lines if all(line is not side for side in sides)]
        if rest and not horizontal(rest[0]):
            continue
        upright = [line for line in sides if vertical(line)]
        if len(upright) != 1 or not closed_loop(list(sides)):
            continue
        base = max(q[0] for q in ends(upright[0]))
        low, high = low_end(upright[0])[1], high_end(upright[0])[1]
        middle = (low + 0.25 * (high - low), high - 0.25 * (high - low))
        others = [p for line in sides if line is not upright[0] for p in ends(line)]
        apex = [p for p in others if not any(meet(p, q) for q in ends(upright[0]))]
        if apex and all(p[0] > base and middle[0] <= p[1] <= middle[1] for p in apex):
            return True
    return False


def slope(found: Pieces) -> bool:
    if not only(found, lines=3) or not closed_loop(found["lines"]):
        return False
    upright = [line for line in found["lines"] if vertical(line)]
    level = [line for line in found["lines"] if horizontal(line)]
    leaning = [line for line in found["lines"] if slanted(line)]
    if len(upright) != 1 or len(level) != 1 or len(leaning) != 1:
        return False
    return meet(low_end(upright[0]), min(ends(level[0]), key=lambda p: p[0]))


RULES = (
    ("⏤", straightness),
    ("⏥", flatness),
    ("○", circularity),
    ("⌭", cylindricity),
    ("⌒", profile_of_a_line),
    ("⌓", profile_of_a_surface),
    ("∥", parallelism),
    ("⟂", perpendicularity),
    ("∠", angularity),
    ("⌖", position),
    ("◎", concentricity),
    ("⌯", symmetry),
    ("↗", circular_runout),
    ("⌰", total_runout),
    ("⌀", diameter),
    ("⌴", counterbore),
    ("⌵", countersink),
    ("↧", depth),
    ("□", square),
    ("⌲", conical_taper),
    ("⌳", slope),
)


def read(subpaths: list[Subpath]) -> str | None:
    """The symbol the region's line work draws, when exactly one rule holds and no glyph is
    present; else None."""
    found = pieces_of(subpaths)
    if found["glyphs"]:
        return None
    held = [character for character, rule in RULES if rule(found)]
    return held[0] if len(held) == 1 else None


# ---- symbols set as filled glyphs ---------------------------------------------------------

HOLES_ALIKE = 0.5  # the least area of the smaller hole against the larger
DIAGONAL = (20.0, 70.0)  # degrees from the row: how the two holes of a diameter sign lie apart
ROUND = (0.75, 1.33)  # a diameter sign's outline, height against width


def signed_area(points: list[tuple[float, float]]) -> float:
    total = 0.0
    for a, b in zip(points, points[1:] + points[:1], strict=True):
        total += a[0] * b[1] - b[0] * a[1]
    return total / 2


def read_glyph(subpaths: list[Subpath]) -> str | None:
    """A symbol set as a filled glyph (text drawn as outlines), read by its outline's holes: a
    diameter sign is one outline about as high as wide holding exactly two holes of like size,
    the ring's inside cut in two by the slash, so they lie apart along a diagonal. Digits and
    letters with two holes ("8", "B") are taller and hold them one above the other. None for any
    other glyph."""
    contours = [s["points"] for s in subpaths if s["filled"] and len(s["points"]) >= 3]
    if len(contours) != 3 or len(contours) != len(subpaths):
        return None
    contours.sort(key=lambda c: -abs(signed_area(c)))
    outer, holes = contours[0], contours[1:]
    xs, ys = [x for x, _ in outer], [y for _, y in outer]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    if width <= 0 or not ROUND[0] <= height / width <= ROUND[1]:
        return None
    areas = [abs(signed_area(h)) for h in holes]
    if min(areas) < HOLES_ALIKE * max(areas):
        return None
    for hole in holes:
        if signed_area(hole) * signed_area(outer) > 0:
            return None
        hx, hy = [x for x, _ in hole], [y for _, y in hole]
        if min(hx) < min(xs) or max(hx) > max(xs) or min(hy) < min(ys) or max(hy) > max(ys):
            return None
    centres = [(sum(x for x, _ in h) / len(h), sum(y for _, y in h) / len(h)) for h in holes]
    dx, dy = abs(centres[1][0] - centres[0][0]), abs(centres[1][1] - centres[0][1])
    lean = math.degrees(math.atan2(dy, dx))
    return "⌀" if DIAGONAL[0] <= lean <= DIAGONAL[1] else None
