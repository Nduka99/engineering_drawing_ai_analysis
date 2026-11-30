"""A drafting symbol's ink on a scan traced into strokes, so that the line-work reader
(`symbol_shapes`) can read a page that stores no line work and two independent readers can be
required to agree on a scan, as they are on a page that stores its line work.

The steps follow the vectorization of scanned line drawings:

1. Specks of fewer than SPECK pixels are removed. Baird's defect model, which the synthetic scans
   use, leaves them beside strokes.
2. The ink is thinned by Zhang and Suen's two-subiteration method (Communications of the ACM
   27(3), 1984). Pixels whose neighbours stay connected without them are then removed one at a
   time, so that a staircase on a slanted stroke does not read as a junction.
3. A graph is built: end and junction pixels are its nodes (junction pixels that touch are one
   node), and the pixel chains between them are its branches. A branch from an end to a junction
   shorter than SPUR stroke widths is a barb of the thinning and is removed. Tombre and Tabbone
   (ICPR 2000) prune barbs by a threshold on a branch's significance.
4. Strokes are rebuilt through junctions by good continuation. At each junction the ends that
   continue each other most nearly straight are joined, and at a crossing the two pairs that do so
   together, so a circle crossed by a line is one closed stroke. A skeleton displaces junctions
   from where the draftsman put them (Tombre and Tabbone; Hilaire and Tombre, IEEE PAMI 28(6),
   2006), so points within MASK stroke widths of a junction are not judged when fitting, and the
   directions there are measured from just beyond it.
5. Each stroke is split into lines and arcs. It is a line when its points lie within TOLERANCE
   pixels of a fitted line. It is an arc when they lie within TOLERANCE of an ellipse with its
   axes along the region's (a circle drawn stretched: the development sheets draw symbols at an
   aspect of 0.85 to 1.15) and it turns at least MIN_SPAN degrees round. Otherwise it is split at
   the point farthest from its chord. A closed stroke first starts at its sharpest turn, by
   Rosenfeld and Johnston's k-cosine (IEEE Transactions on Computers C-22(9), 1973), so a polygon
   splits at its corners.
6. Lines that continue one another are joined, and so are arcs of one ellipse that meet. The
   thinning shortens a stroke's ends and cuts its corners, so each line's ends are then moved out
   over the ink that continues it, and lines shorter than DROP stroke widths are dropped.
7. Arrowheads are found from the ink's width across a line at its free ends.

The output is subpaths in the region's own axes, in points: lines as two points, arcs as points
along the ellipse and arrowheads as filled triangles. `symbol_shapes.read` reads them as it reads
a page's line work. Every rule and constant was set on development crops of layout E's keyed
symbols.
"""

import math
from typing import TypedDict

import numpy as np

from drawing_reader.symbol_shapes import HEAD, ROUND, Subpath

Pixel = tuple[int, int]  # row, column
Point = tuple[float, float]  # x right, y up, in pixels until the output
Segment = tuple[Point, Point]

SPECK = 8  # pixels: the least 8-connected component kept
SPUR = 2.0  # stroke widths: the longest barb pruned from a junction
MASK = 1.5  # stroke widths round a junction whose points are not judged when fitting
SKIP = 0.5  # stroke widths: where a direction leaving a junction is first measured from
REACH = 2.0  # stroke widths: how far along a direction leaving a junction is measured
TURN = 45.0  # degrees: the most a stroke may turn through a junction of three or more ends
CROSS = 90.0  # degrees: the most each pair of a crossing may turn
TOLERANCE = 1.2  # pixels: the most a fitted line's or ellipse's points may stray from it
MIN_SPAN = 90.0  # degrees: every curve in the symbol set is a circle or a half circle
JOIN = 2.5  # pixels, beyond the junction mask: how near two pieces must be to join
PARALLEL = 6.0  # degrees: how far apart two lines' directions may be to join
EXTEND = 3.0  # stroke widths: the shortest line whose ends are moved out over its ink
GAP = 1.5  # pixels: the widest gap in the ink a line end is moved out across
DROP = 2.0  # stroke widths: the shortest line kept
ARC_STEP = 10.0  # degrees between the points put out along an arc

EIGHT = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))  # N clockwise


class Branch(TypedDict):
    pixels: list[Pixel]
    ends: tuple[int | None, int | None]  # the nodes at its two ends; None for a loop
    loop: bool


class Stroke(TypedDict):
    points: list[Point]
    masked: list[bool]
    loop: bool


class Ellipse(TypedDict):
    centre: Point
    a: float  # semi-axis along x
    b: float  # semi-axis along y
    start: float  # parametric angles, radians, from start to end in drawing order
    end: float


class Pieces(TypedDict):
    lines: list[Segment]
    arcs: list[Ellipse]


def subpaths(ink: np.ndarray, box: tuple[float, float, float, float], step: float) -> list[Subpath]:
    """The region's strokes as the line-work reader takes them. `ink` is the region sampled as
    `drawn_symbols.ink` samples it: from `box` (its own axes, points), top row first, the sample
    in row j and column i at (box[0] + (i + 0.5) step, box[3] - (j + 0.5) step)."""
    ink = despeckled(ink)
    on = minimal({(int(r), int(c)) for r, c in zip(*np.nonzero(thinned(ink)), strict=True)})
    if not on:
        return []
    nodes, branches = graph(on)
    width = max(1.0, float(ink.sum()) / max(1.0, sum(length(b["pixels"]) for b in branches)))
    branches = pruned(branches, SPUR * width)
    found: Pieces = {"lines": [], "arcs": []}
    for stroke in strokes(nodes, branches, width):
        pieces = segments(stroke["points"], stroke["masked"], stroke["loop"], width)
        found["lines"] += pieces["lines"]
        found["arcs"] += pieces["arcs"]
    reach = MASK * width + JOIN
    rows, cols = np.nonzero(ink)
    dots = np.column_stack([cols, -rows]).astype(float)
    lines = joined_lines(found["lines"], reach)
    lines = [extended(s, dots, width) if dist(s) >= EXTEND * width else s for s in lines]
    lines = [s for s in joined_lines(lines, reach) if dist(s) >= DROP * width]
    arcs = joined_arcs(found["arcs"], reach)

    def moved(points: list[Point]) -> list[Point]:
        return [(box[0] + (x + 0.5) * step, box[3] + (y - 0.5) * step) for x, y in points]

    out: list[Subpath] = [{"points": moved([s[0], s[1]]), "filled": False} for s in lines]
    out += [{"points": moved(arc_points(e)), "filled": False} for e in arcs]
    for head in arrowheads(lines, arcs, dots, width):
        out.append({"points": moved(head + head[:1]), "filled": True})
    return out


# ---- pixels -------------------------------------------------------------------------------


def neighbours(pixel: Pixel, on: set[Pixel]) -> list[Pixel]:
    r, c = pixel
    return [(r + dr, c + dc) for dr, dc in EIGHT if (r + dr, c + dc) in on]


def despeckled(ink: np.ndarray) -> np.ndarray:
    """The ink without its 8-connected components of fewer than SPECK pixels."""
    on = {(int(r), int(c)) for r, c in zip(*np.nonzero(ink), strict=True)}
    out = np.zeros(ink.shape, dtype=bool)
    seen: set[Pixel] = set()
    for start in sorted(on):
        if start in seen:
            continue
        group = [start]
        seen.add(start)
        index = 0
        while index < len(group):
            for n in neighbours(group[index], on):
                if n not in seen:
                    seen.add(n)
                    group.append(n)
            index += 1
        if len(group) >= SPECK:
            for r, c in group:
                out[r, c] = True
    return out


def thinned(ink: np.ndarray) -> np.ndarray:
    """Zhang and Suen's thinning: two subiterations, each deleting the boundary pixels with two
    to six neighbours, one 0-to-1 transition round them, and the subiteration's own pair of
    products zero, until nothing changes."""
    img = np.pad(ink.astype(np.uint8), 1)
    changed = True
    while changed:
        changed = False
        for first in (True, False):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            count = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = sum(
                ((ring[i] == 0) & (ring[i + 1] == 1)).astype(np.uint8) for i in range(8)
            )
            core = img[1:-1, 1:-1]
            delete = (core == 1) & (count >= 2) & (count <= 6) & (transitions == 1)
            if first:
                delete &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                delete &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if delete.any():
                img[1:-1, 1:-1] = core & ~delete
                changed = True
    thin: np.ndarray = img[1:-1, 1:-1].astype(bool)
    return thin


def connected(pixels: list[Pixel]) -> bool:
    """Whether the pixels form one 8-connected group."""
    seen = {pixels[0]}
    todo = [pixels[0]]
    while todo:
        r, c = todo.pop()
        for q in pixels:
            if q not in seen and abs(q[0] - r) <= 1 and abs(q[1] - c) <= 1:
                seen.add(q)
                todo.append(q)
    return len(seen) == len(pixels)


def minimal(on: set[Pixel]) -> set[Pixel]:
    """The skeleton without pixels whose two or more neighbours stay connected without them,
    removed one at a time in a fixed order."""
    changed = True
    while changed:
        changed = False
        for pixel in sorted(on):
            around = neighbours(pixel, on)
            if len(around) >= 2 and connected(around):
                on.discard(pixel)
                changed = True
    return on


# ---- the graph ----------------------------------------------------------------------------


def graph(on: set[Pixel]) -> tuple[list[set[Pixel]], list[Branch]]:
    """The skeleton's nodes (an end pixel, or touching junction pixels) and its branches."""
    degree = {p: len(neighbours(p, on)) for p in on}
    node_of: dict[Pixel, int] = {}
    nodes: list[set[Pixel]] = []
    for pixel in sorted(p for p in on if degree[p] != 2):
        if pixel in node_of:
            continue
        cluster = {pixel}
        todo = [pixel]
        while todo:
            q = todo.pop()
            if degree[q] < 3:
                continue
            for n in neighbours(q, on):
                if degree[n] >= 3 and n not in cluster:
                    cluster.add(n)
                    todo.append(n)
        for q in cluster:
            node_of[q] = len(nodes)
        nodes.append(cluster)
    branches: list[Branch] = []
    used: set[tuple[Pixel, Pixel]] = set()
    for index, cluster in enumerate(nodes):
        for pixel in sorted(cluster):
            for n in neighbours(pixel, on):
                if n in cluster or (pixel, n) in used:
                    continue
                path = walk(pixel, n, on, node_of, used)
                branches.append(
                    {"pixels": path, "ends": (index, node_of.get(path[-1])), "loop": False}
                )
    walked = {p for b in branches for p in b["pixels"]}
    rest = {p for p in on if p not in walked}
    while rest:
        loop = closed_walk(min(rest), rest, on)
        rest -= set(loop)
        branches.append({"pixels": loop, "ends": (None, None), "loop": True})
    return nodes, branches


def walk(
    start: Pixel,
    first: Pixel,
    on: set[Pixel],
    node_of: dict[Pixel, int],
    used: set[tuple[Pixel, Pixel]],
) -> list[Pixel]:
    """The chain from a node pixel through `first` to the next node pixel (or a dead end)."""
    path = [start, first]
    used.add((start, first))
    previous, current = start, first
    while current not in node_of:
        onward = [q for q in neighbours(current, on) if q != previous and (current, q) not in used]
        if not onward:
            break
        used.add((current, onward[0]))
        previous, current = current, onward[0]
        path.append(current)
    used.add((path[-1], path[-2]))
    return path


def closed_walk(start: Pixel, rest: set[Pixel], on: set[Pixel]) -> list[Pixel]:
    """A loop with no node, from `start` round to it again."""
    path = [start]
    previous: Pixel | None = None
    current = start
    while True:
        onward = [
            q for q in neighbours(current, on) if q != previous and q in rest and q not in path[1:]
        ]
        if not onward:
            break
        previous, current = current, onward[0]
        if current == start:
            break
        path.append(current)
    return path + [start]


def length(pixels: list[Pixel]) -> float:
    return sum(math.dist(a, b) for a, b in zip(pixels, pixels[1:], strict=False))


def pruned(branches: list[Branch], spur: float) -> list[Branch]:
    """The branches without those running from a free end to a junction shorter than `spur`."""
    count: dict[int, int] = {}
    for branch in branches:
        for node in branch["ends"]:
            if node is not None:
                count[node] = count.get(node, 0) + 1
    kept = []
    for branch in branches:
        a, z = branch["ends"]
        if a is not None and z is not None:
            one_free = (count[a] == 1) != (count[z] == 1)
            if one_free and length(branch["pixels"]) < spur:
                continue
        kept.append(branch)
    return kept


# ---- strokes ------------------------------------------------------------------------------


End = tuple[int, int]  # a branch and its side (0 its first pixel, 1 its last)


def strokes(nodes: list[set[Pixel]], branches: list[Branch], width: float) -> list[Stroke]:
    """The branches joined through their junctions by good continuation."""
    ends_at: dict[int, list[End]] = {}
    for index, branch in enumerate(branches):
        for side, node in enumerate(branch["ends"]):
            if node is not None:
                ends_at.setdefault(node, []).append((index, side))
    partner: dict[End, End] = {}
    for ends in ends_at.values():
        directions = {e: leaving(chain(branches[e[0]], e[1]), width) for e in ends}
        for first, second in paired(ends, directions):
            partner[first] = second
            partner[second] = first
    centres = [(sum(r for r, _ in n) / len(n), sum(c for _, c in n) / len(n)) for n in nodes]
    junctions = [centres[n] for n, ends in ends_at.items() if len(ends) >= 3]
    done: set[int] = set()
    found: list[Stroke] = []
    starts = [(i, s) for i in range(len(branches)) for s in (0, 1) if (i, s) not in partner]
    starts += [(i, 0) for i in range(len(branches))]
    for start in starts:
        if start[0] in done:
            continue
        pixels: list[Pixel] = []
        index, side = start
        loop = branches[index]["loop"]
        while True:
            done.add(index)
            pixels += chain(branches[index], side)[1 if pixels else 0 :]
            other = (index, 1 - side)
            if loop or other not in partner:
                break
            onward = partner[other]
            if onward[0] in done:
                loop = onward[0] == start[0]
                break
            index, side = onward
        masked = [any(math.dist(p, j) <= MASK * width for j in junctions) for p in pixels]
        points = [(float(c), float(-r)) for r, c in pixels]
        found.append({"points": points, "masked": masked, "loop": loop})
    return found


def chain(branch: Branch, side: int) -> list[Pixel]:
    """The branch's pixels from the given side."""
    return branch["pixels"] if side == 0 else branch["pixels"][::-1]


def leaving(pixels: list[Pixel], width: float) -> tuple[float, float]:
    """The direction a chain leaves its first pixel, measured from SKIP widths along it to REACH
    further, or over its first REACH widths when it is shorter."""
    skip, reach = SKIP * width, REACH * width
    total = length(pixels)
    if total < skip + reach:
        first, last = 0, at_length(pixels, min(reach, total))
    else:
        first, last = at_length(pixels, skip), at_length(pixels, skip + reach)
    dr, dc = pixels[last][0] - pixels[first][0], pixels[last][1] - pixels[first][1]
    norm = math.hypot(dr, dc) or 1.0
    return (dr / norm, dc / norm)


def at_length(pixels: list[Pixel], amount: float) -> int:
    run = 0.0
    for index in range(1, len(pixels)):
        run += math.dist(pixels[index - 1], pixels[index])
        if run >= amount:
            return index
    return len(pixels) - 1


def paired(ends: list[End], directions: dict[End, tuple[float, float]]) -> list[tuple[End, End]]:
    """The ends at one node that continue each other. Two ends always do (a node of two is a
    pruned barb's root). A crossing of four branches pairs its ends into the two pairs that
    together run most nearly straight, while each turns by at most CROSS. Otherwise pairs are taken
    straightest first while they turn by at most TURN; the rest end there."""

    def cos(x: End, y: End) -> float:
        return directions[x][0] * directions[y][0] + directions[x][1] * directions[y][1]

    if len(ends) == 2:
        return [(ends[0], ends[1])]
    if len(ends) == 4 and len({e[0] for e in ends}) == 4:
        a, b, c, d = ends
        choices = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]
        best = min(choices, key=lambda pairs: cos(*pairs[0]) + cos(*pairs[1]))
        if all(cos(*pair) <= -math.cos(math.radians(CROSS)) for pair in best):
            return list(best)
    found = []
    free = list(ends)
    while len(free) >= 2:
        options = [(cos(x, y), x, y) for x in free for y in free if x < y and x[0] != y[0]]
        if not options:
            break
        value, x, y = min(options)
        if value > -math.cos(math.radians(TURN)):
            break
        found.append((x, y))
        free = [e for e in free if e not in (x, y)]
    return found


# ---- lines and arcs -----------------------------------------------------------------------


def segments(points: list[Point], masked: list[bool], closed: bool, width: float) -> Pieces:
    """A stroke split into lines and arcs; a closed one starts at its sharpest turn."""
    if closed:
        points, masked = from_corner(points, masked, width)
    return split(points, masked, closed)


def split(points: list[Point], masked: list[bool], closed: bool) -> Pieces:
    if len(points) < 2:
        return {"lines": [], "arcs": []}
    if not closed:
        deviation, line = fit_line(points, masked)
        if deviation <= TOLERANCE:
            return {"lines": [line], "arcs": []}
    deviation, arc = fit_ellipse(points, masked)
    if arc is not None and deviation <= TOLERANCE and min(arc["a"], arc["b"]) > 2 * TOLERANCE:
        if math.degrees(abs(arc["end"] - arc["start"])) >= MIN_SPAN:
            return {"lines": [], "arcs": [arc]}
    if len(points) < 4:
        return {"lines": [fit_line(points, masked)[1]], "arcs": []}
    far = farthest(points, closed)
    first = split(points[: far + 1], masked[: far + 1], False)
    second = split(points[far:], masked[far:], False)
    return {"lines": first["lines"] + second["lines"], "arcs": first["arcs"] + second["arcs"]}


def farthest(points: list[Point], closed: bool) -> int:
    """Where to split: the point farthest from the chord, or from the start when it closes."""
    pts = np.array(points)
    a, z = pts[0], pts[-1]
    if closed or np.allclose(a, z):
        index = int(np.argmax(np.hypot(*(pts - a).T)))
    else:
        d = (z - a) / np.linalg.norm(z - a)
        index = int(np.argmax(np.abs((pts - a) @ np.array([-d[1], d[0]]))))
    return min(max(index, 1), len(points) - 2)


def judged(points: list[Point], masked: list[bool], least: int) -> np.ndarray:
    """The points a fit is judged on: those outside a junction's mask, while enough remain."""
    pts = np.array(points)
    keep = [not m for m in masked]
    return pts[keep] if sum(keep) >= least else pts


def fit_line(points: list[Point], masked: list[bool]) -> tuple[float, Segment]:
    """The total least squares line: its points' largest distance from it, and its ends where
    the first and last points project onto it."""
    use = judged(points, masked, 3)
    centre = use.mean(axis=0)
    direction = np.linalg.svd(use - centre)[2][0]
    normal = np.array([-direction[1], direction[0]])
    deviation = float(np.max(np.abs((use - centre) @ normal)))
    t = (np.array(points) - centre) @ direction
    start = centre + direction * t[0]
    end = centre + direction * t[-1]
    return deviation, ((float(start[0]), float(start[1])), (float(end[0]), float(end[1])))


def fit_ellipse(points: list[Point], masked: list[bool]) -> tuple[float, Ellipse | None]:
    """The ellipse with axes along x and y fitted by least squares (A x² + C y² + D x + E y = 1
    about the points' mean), or a circle when that ellipse is invalid or more stretched than
    ROUND allows; its points' largest distance from it, approximately."""
    use = judged(points, masked, 5)
    if len(use) < 5:
        return math.inf, None
    mx, my = float(use[:, 0].mean()), float(use[:, 1].mean())
    x, y = use[:, 0] - mx, use[:, 1] - my
    axes = ellipse_axes(x, y)
    if axes is None:
        axes = circle_axes(x, y)
    if axes is None:
        return math.inf, None
    x0, y0, a, b = axes
    deviation = float(np.max(np.abs(np.hypot((x - x0) / a, (y - y0) / b) - 1))) * math.sqrt(a * b)
    pts = np.array(points)
    angles = np.unwrap(np.arctan2((pts[:, 1] - my - y0) / b, (pts[:, 0] - mx - x0) / a))
    arc: Ellipse = {
        "centre": (x0 + mx, y0 + my),
        "a": a,
        "b": b,
        "start": float(angles[0]),
        "end": float(angles[-1]),
    }
    return deviation, arc


def ellipse_axes(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float] | None:
    design = np.column_stack([x * x, y * y, x, y])
    big_a, big_c, d, e = np.linalg.lstsq(design, np.ones(len(x)), rcond=None)[0]
    if big_a <= 0 or big_c <= 0:
        return None
    x0, y0 = -d / (2 * big_a), -e / (2 * big_c)
    g = 1 + big_a * x0 * x0 + big_c * y0 * y0
    if g <= 0:
        return None
    a, b = math.sqrt(g / big_a), math.sqrt(g / big_c)
    if not ROUND[0] <= b / a <= ROUND[1]:
        return None
    return float(x0), float(y0), a, b


def circle_axes(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float] | None:
    """Kasa's circle fit."""
    design = np.column_stack([x, y, np.ones(len(x))])
    solution = np.linalg.lstsq(design, x * x + y * y, rcond=None)[0]
    x0, y0 = solution[0] / 2, solution[1] / 2
    squared = solution[2] + x0 * x0 + y0 * y0
    if squared <= 0:
        return None
    r = math.sqrt(squared)
    return float(x0), float(y0), r, r


def from_corner(
    points: list[Point], masked: list[bool], width: float
) -> tuple[list[Point], list[bool]]:
    """A closed chain started at its sharpest turn, measured over k points either side, k two
    stroke widths (at least 2): Rosenfeld and Johnston's k-cosine."""
    ring, marks = points[:-1], masked[:-1]
    count = len(ring)
    k = max(2, round(2 * width))
    if count < 2 * k + 1:
        return points, masked
    best = max(range(count), key=lambda i: turn(ring[i - k], ring[i], ring[(i + k) % count]))
    turned = ring[best:] + ring[:best]
    marked = marks[best:] + marks[:best]
    return turned + turned[:1], marked + marked[:1]


def turn(a: Point, b: Point, c: Point) -> float:
    """The angle in degrees by which the path a-b-c turns at b."""
    first = math.atan2(b[1] - a[1], b[0] - a[0])
    second = math.atan2(c[1] - b[1], c[0] - b[0])
    turned = abs(math.degrees(second - first)) % 360.0
    return min(turned, 360.0 - turned)


# ---- joining, extending and heads ---------------------------------------------------------


def dist(segment: Segment) -> float:
    return math.dist(segment[0], segment[1])


def joined_lines(lines: list[Segment], reach: float) -> list[Segment]:
    """Lines continuing one another (directions within PARALLEL, an end within `reach` of an end,
    every end within 1.5 TOLERANCE of the joined line) as one line."""
    lines = list(lines)
    index = 0
    while index < len(lines):
        for other in range(index + 1, len(lines)):
            together = continued(lines[index], lines[other], reach)
            if together is not None:
                lines[index] = together
                del lines[other]
                index = -1
                break
        index += 1
    return lines


def continued(first: Segment, second: Segment, reach: float) -> Segment | None:
    if apart(direction_of(first), direction_of(second)) > PARALLEL:
        return None
    if min(math.dist(p, q) for p in first for q in second) > reach:
        return None
    ends = [first[0], first[1], second[0], second[1]]
    a, b = max(((p, q) for p in ends for q in ends), key=lambda pair: math.dist(*pair))
    d = np.subtract(b, a) / math.dist(a, b)
    if max(abs(float(np.subtract(p, a) @ np.array([-d[1], d[0]]))) for p in ends) > 1.5 * TOLERANCE:
        return None
    return (a, b)


def direction_of(segment: Segment) -> float:
    (x0, y0), (x1, y1) = segment
    return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0


def apart(first: float, second: float) -> float:
    between = abs(first - second) % 180.0
    return min(between, 180.0 - between)


def joined_arcs(arcs: list[Ellipse], reach: float) -> list[Ellipse]:
    """Arcs of one ellipse (centres and semi-axes within `reach`) whose ends meet, as one arc
    from the end of the widest gap between them; round when that gap is under 30 degrees."""
    arcs = list(arcs)
    index = 0
    while index < len(arcs):
        for other in range(index + 1, len(arcs)):
            together = same_ellipse(arcs[index], arcs[other], reach)
            if together is not None:
                arcs[index] = together
                del arcs[other]
                index = -1
                break
        index += 1
    return arcs


def same_ellipse(first: Ellipse, second: Ellipse, reach: float) -> Ellipse | None:
    if math.dist(first["centre"], second["centre"]) > reach:
        return None
    if abs(first["a"] - second["a"]) > reach or abs(first["b"] - second["b"]) > reach:
        return None
    ends_first = [arc_point(first, first["start"]), arc_point(first, first["end"])]
    ends_second = [arc_point(second, second["start"]), arc_point(second, second["end"])]
    if min(math.dist(p, q) for p in ends_first for q in ends_second) > reach:
        return None
    cx = (first["centre"][0] + second["centre"][0]) / 2
    cy = (first["centre"][1] + second["centre"][1]) / 2
    a, b = (first["a"] + second["a"]) / 2, (first["b"] + second["b"]) / 2
    angles = sorted(
        math.atan2((y - cy) / b, (x - cx) / a) % (2 * math.pi)
        for x, y in arc_points(first, 9) + arc_points(second, 9)
    )
    gaps = [(angles[(i + 1) % len(angles)] - angles[i]) % (2 * math.pi) for i in range(len(angles))]
    widest = max(range(len(gaps)), key=lambda i: gaps[i])
    start = angles[(widest + 1) % len(angles)]
    span = 2 * math.pi if gaps[widest] < math.radians(30) else 2 * math.pi - gaps[widest]
    return {"centre": (cx, cy), "a": a, "b": b, "start": start, "end": start + span}


def arc_point(arc: Ellipse, angle: float) -> Point:
    return (
        arc["centre"][0] + arc["a"] * math.cos(angle),
        arc["centre"][1] + arc["b"] * math.sin(angle),
    )


def arc_points(arc: Ellipse, count: int = 0) -> list[Point]:
    """Points along the arc from its start to its end, ARC_STEP degrees apart unless counted."""
    span = arc["end"] - arc["start"]
    if count == 0:
        count = max(3, int(abs(math.degrees(span)) / ARC_STEP) + 1)
    return [arc_point(arc, arc["start"] + span * i / (count - 1)) for i in range(count)]


def extended(segment: Segment, dots: np.ndarray, width: float) -> Segment:
    """The line's ends moved out along it over the ink that continues it: ink within half a
    stroke width (and half a pixel) of the line, with no gap wider than GAP."""
    a, b = np.array(segment[0]), np.array(segment[1])
    span = float(np.linalg.norm(b - a))
    d = (b - a) / span
    along = (dots - a) @ d
    across = np.abs((dots - a) @ np.array([-d[1], d[0]]))
    band = np.sort(along[across <= max(1.0, width / 2 + 0.5)])
    high, low = span, 0.0
    for t in band[band > span]:
        if t - high > GAP:
            break
        high = float(t)
    for t in band[band < 0][::-1]:
        if low - t > GAP:
            break
        low = float(t)
    start, end = a + d * low, b + d * (high - span)
    return ((float(start[0]), float(start[1])), (float(end[0]), float(end[1])))


def arrowheads(
    lines: list[Segment], arcs: list[Ellipse], dots: np.ndarray, width: float
) -> list[list[Point]]:
    """Arrowheads as triangles (tip first) at free line ends, from the ink's extent across the
    line: within HEAD of the region's size from the end it widens to at least twice the line's
    own width, and by two pixels more, and narrows again at the end itself. A filled head and an
    open one (two barbs) both widen so; at 200 dpi a small head is too narrow for the thinning to
    keep as branches of its own. Ink nearer another piece than this line is that piece's."""
    if len(dots) == 0:
        return []
    size = max(float(np.ptp(dots[:, 0])), float(np.ptp(dots[:, 1]))) + 1
    reach = HEAD * size
    found = []
    for index, line in enumerate(lines):
        span = dist(line)
        if span < 4 * width:
            continue
        others = [p for j, s in enumerate(lines) if j != index for p in along_points(s)]
        others += [p for arc in arcs for p in arc_points(arc, 36)]
        widths = extents(line, dots, np.array(others) if others else np.zeros((0, 2)), reach, width)
        middle = [w for t, w in widths.items() if 0.25 * span <= t <= 0.75 * span]
        if not middle:
            continue
        body = float(np.median(middle))
        for end, from_start in ((line[0], True), (line[1], False)):
            if any(math.dist(end, p) <= 2 * width for p in others):
                continue
            zone = [
                (t, w)
                for t, w in widths.items()
                if (t <= reach if from_start else t >= span - reach)
            ]
            if not zone:
                continue
            t_wide, widest = max(zone, key=lambda tw: tw[1])
            t_end = min(widths) if from_start else max(widths)
            if widest >= 2 * body and widest >= body + 2 and widths[t_end] <= widest - 2:
                found.append(
                    triangle(line, t_end + (0.0 if from_start else 1.0), t_wide + 0.5, widest / 2)
                )
    return found


def along_points(segment: Segment) -> list[Point]:
    """Points along a line about half a pixel apart."""
    count = max(2, int(dist(segment) * 2) + 1)
    (x0, y0), (x1, y1) = segment
    return [
        (x0 + (x1 - x0) * i / (count - 1), y0 + (y1 - y0) * i / (count - 1)) for i in range(count)
    ]


def extents(
    segment: Segment, dots: np.ndarray, others: np.ndarray, reach: float, width: float
) -> dict[int, float]:
    """The ink's extent across the line in each one-pixel step along it, from ink within
    `reach` / 2 of the line, within a stroke width of its ends, and nearer it than any other
    piece."""
    a = np.array(segment[0])
    d = np.subtract(segment[1], segment[0]) / dist(segment)
    along = (dots - a) @ d
    across = (dots - a) @ np.array([-d[1], d[0]])
    span = dist(segment)
    near = (np.abs(across) <= reach / 2) & (along >= -width) & (along <= span + width)
    if len(others):
        nearest = np.min(
            np.hypot(dots[:, None, 0] - others[None, :, 0], dots[:, None, 1] - others[None, :, 1]),
            axis=1,
        )
        near &= np.abs(across) <= nearest
    spread: dict[int, tuple[float, float]] = {}
    for t, c in zip(np.floor(along[near]).astype(int), across[near], strict=True):
        low, high = spread.get(int(t), (float(c), float(c)))
        spread[int(t)] = (min(low, float(c)), max(high, float(c)))
    return {t: high - low + 1 for t, (low, high) in spread.items()}


def triangle(segment: Segment, t_tip: float, t_base: float, half_width: float) -> list[Point]:
    a = np.array(segment[0])
    d = np.subtract(segment[1], segment[0]) / dist(segment)
    n = np.array([-d[1], d[0]])
    tip, base = a + d * t_tip, a + d * t_base
    corners = [tip, base + n * half_width, base - n * half_width]
    return [(float(p[0]), float(p[1])) for p in corners]
