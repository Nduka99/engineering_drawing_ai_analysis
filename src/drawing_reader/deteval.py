"""Text detection scored as DetEval scores it (Wolf and Jolion, "Object count/Area Graphs for the
Evaluation of Object Detection and Segmentation Algorithms"; the defaults of its published
tool): a true text and a detected box match by area, not by intersection over union, so a box
holding a whole line of several texts (a merge) or a text cut over several boxes (a split) is
still a match.

For a true text t and a box g: area recall r = |t ∩ g| / |t|, area precision p = |t ∩ g| / |g|.
A true text is found when any of these holds:
- one-to-one: r ≥ 0.8 and p ≥ 0.4 for one box;
- merge: the texts with r ≥ 0.8 in one box together cover at least 0.4 of it;
- split: the boxes with p ≥ 0.4 on it together cover at least 0.8 of it.

Polygons are convex (rectangles and text quadrilaterals), so their overlap is found by clipping
one with the other (Sutherland and Hodgman).

The second measure (`found_by_characters`) follows CLEval (Baek et al., CVPRW 2020): each true
text gets pseudo-characters, one per character, evenly spaced along its midline. It is found
when all of them lie inside one box, and that box is one line: every true text with a
pseudo-character inside it runs in the same direction, and their baselines spread at most 0.84
of the larger type size. It does not depend on how wide a detector draws its margin, which
DetEval's area precision does: a one-letter box widened by DBPostProcess fails it.
"""

from typing import TypedDict

Point = tuple[float, float]
Polygon = list[Point]

AREA_RECALL = 0.8
AREA_PRECISION = 0.4


def area(polygon: Polygon) -> float:
    """The shoelace area, whichever way round the corners run."""
    total = 0.0
    for index, (x, y) in enumerate(polygon):
        x0, y0 = polygon[index - 1]
        total += x0 * y - x * y0
    return abs(total) / 2


def winding(polygon: Polygon) -> float:
    total = 0.0
    for index, (x, y) in enumerate(polygon):
        x0, y0 = polygon[index - 1]
        total += x0 * y - x * y0
    return 1.0 if total > 0 else -1.0


def clip(subject: Polygon, window: Polygon) -> Polygon:
    """The part of `subject` inside the convex `window`."""
    side = winding(window)
    output = subject
    for index, end in enumerate(window):
        start = window[index - 1]
        given, output = output, []
        for at, point in enumerate(given):
            before = given[at - 1]
            point_in = inside(point, start, end, side)
            before_in = inside(before, start, end, side)
            if point_in and not before_in:
                output.append(crossing(before, point, start, end))
            if point_in:
                output.append(point)
            elif before_in:
                output.append(crossing(before, point, start, end))
        if not output:
            break
    return output


def inside(point: Point, start: Point, end: Point, side: float) -> bool:
    cross = (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (
        point[0] - start[0]
    )
    return side * cross >= 0


def crossing(p: Point, q: Point, start: Point, end: Point) -> Point:
    """Where the segment p-q crosses the line through start and end."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    ex, ey = end[0] - start[0], end[1] - start[1]
    denominator = dx * ey - dy * ex
    if denominator == 0:
        return q
    t = ((start[0] - p[0]) * ey - (start[1] - p[1]) * ex) / denominator
    return (p[0] + t * dx, p[1] + t * dy)


def overlap(first: Polygon, second: Polygon) -> float:
    piece = clip(first, second)
    return area(piece) if len(piece) >= 3 else 0.0


def bounds(polygon: Polygon) -> tuple[float, float, float, float]:
    xs = [x for x, _ in polygon]
    ys = [y for _, y in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def overlaps(truths: list[Polygon], boxes: list[Polygon]) -> list[list[float]]:
    """|t ∩ g| for each truth and box, computed only where their bounds meet."""
    truth_bounds = [bounds(t) for t in truths]
    box_bounds = [bounds(g) for g in boxes]
    table = []
    for t, (tx0, ty0, tx1, ty1) in zip(truths, truth_bounds, strict=True):
        row = []
        for g, (gx0, gy0, gx1, gy1) in zip(boxes, box_bounds, strict=True):
            near = tx0 <= gx1 and gx0 <= tx1 and ty0 <= gy1 and gy0 <= ty1
            row.append(overlap(t, g) if near else 0.0)
        table.append(row)
    return table


def found(truths: list[Polygon], boxes: list[Polygon]) -> list[bool]:
    """Whether DetEval finds each true text among the boxes."""
    table = overlaps(truths, boxes)
    truth_areas = [area(t) for t in truths]
    box_areas = [area(g) for g in boxes]
    hits = [False] * len(truths)
    for j, box_area in enumerate(box_areas):
        if box_area == 0:
            continue
        held = [i for i, a in enumerate(truth_areas) if a and table[i][j] / a >= AREA_RECALL]
        for i in held:
            if table[i][j] / box_area >= AREA_PRECISION:
                hits[i] = True  # one-to-one
        if sum(table[i][j] for i in held) / box_area >= AREA_PRECISION:
            for i in held:
                hits[i] = True  # merge
    for i, truth_area in enumerate(truth_areas):
        if hits[i] or truth_area == 0:
            continue
        parts = [j for j, b in enumerate(box_areas) if b and table[i][j] / b >= AREA_PRECISION]
        if sum(table[i][j] for j in parts) / truth_area >= AREA_RECALL:
            hits[i] = True  # split
    return hits


def stray(truths: list[Polygon], boxes: list[Polygon]) -> list[bool]:
    """Whether each box touches no true text at all."""
    table = overlaps(truths, boxes)
    return [all(row[j] == 0 for row in table) for j in range(len(boxes))]


class Text(TypedDict):
    """A true text for the character measure: its pseudo-characters, its direction (a unit
    vector), its baseline's offset across that direction and its type size, all in one frame."""

    points: list[Point]
    direction: Point
    offset: float
    size: float


PARALLEL = 0.999  # cosine above which two directions are one
# The baselines in one line spread at most this share of the larger type size: midway between
# a value's stacked tolerances, 0.74-0.78 em apart, and separate lines, at least 0.92 em apart
# (both measured on the development sheets for the character path).
ONE_LINE = 0.84


def pseudo_characters(corners: Polygon, direction: Point, up: Point, count: int) -> list[Point]:
    """`count` points evenly spaced along the text's midline. The corners are written in the
    text's own (direction, up) basis, which also holds for a sheared plane."""
    det = direction[0] * up[1] - direction[1] * up[0]
    along, across = [], []
    for x, y in corners:
        along.append((x * up[1] - y * up[0]) / det)
        across.append((direction[0] * y - direction[1] * x) / det)
    start, end = min(along), max(along)
    middle = (min(across) + max(across)) / 2
    points = []
    for index in range(count):
        s = start + (end - start) * (index + 0.5) / count
        points.append((s * direction[0] + middle * up[0], s * direction[1] + middle * up[1]))
    return points


def inside_polygon(point: Point, polygon: Polygon) -> bool:
    side = winding(polygon)
    return all(inside(point, polygon[i - 1], polygon[i], side) for i in range(len(polygon)))


def one_line(texts: list[Text]) -> bool:
    if not texts:
        return True
    first = texts[0]
    for other in texts[1:]:
        cosine = (
            first["direction"][0] * other["direction"][0]
            + first["direction"][1] * other["direction"][1]
        )
        if cosine < PARALLEL:
            return False
    offsets = [text["offset"] for text in texts]
    size = max(text["size"] for text in texts)
    return max(offsets) - min(offsets) <= ONE_LINE * size


def held_texts(texts: list[Text], box: Polygon) -> tuple[list[int], list[int]]:
    """The texts wholly inside the box (every pseudo-character), and those touching it (any)."""
    whole, touching = [], []
    for index, text in enumerate(texts):
        inside_points = [inside_polygon(point, box) for point in text["points"]]
        if all(inside_points):
            whole.append(index)
        if any(inside_points):
            touching.append(index)
    return whole, touching


def found_by_characters(texts: list[Text], boxes: list[Polygon]) -> list[bool]:
    """Whether each true text lies wholly inside one box that is one line."""
    hits = [False] * len(texts)
    for box in boxes:
        whole, touching = held_texts(texts, box)
        if whole and one_line([texts[i] for i in touching]):
            for index in whole:
                hits[index] = True
    return hits
