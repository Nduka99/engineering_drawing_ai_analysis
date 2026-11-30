"""Drafting pieces for drawing a sheet as plain data: line work (marks), text runs, and key
items with the runs that print them. Dimensions, leaders, feature control frames and datum
feature symbols follow general drafting practice for ISO (aligned text) and ASME
(unidirectional text) drawings. Positions are in points with y growing upwards, as in PDF.

Nothing here draws pixels: `drawing_reader.sheet_pdf` draws a sheet, and
`drawing_reader.synthetic` decides what goes on it.
"""

import math
from typing import NotRequired, TypedDict

MM = 72 / 25.4
THICK = 1.0
THIN = 0.5
# Geometric characteristics whose symbols are drawn as lines, so a key names them in words.
CHARACTERISTICS = ("Flatness", "Perpendicularity", "Position")

Point = tuple[float, float]
# left, bottom, right, top in points, y growing upwards as in PDF.
Box = tuple[float, float, float, float]


class Run(TypedDict):
    """One line of text: its anchor, size in points, alignment and rotation in degrees."""

    text: str
    x: float
    y: float
    size: float
    ha: str
    va: str
    rotation: float


class Mark(TypedDict):
    """Line work: an open or closed polyline, or a filled polygon (arrowheads, datum feet)."""

    points: list[Point]
    width: float
    style: str  # "solid", "hidden" (dashed) or "centre" (chain)
    fill: bool


class Item(TypedDict):
    """One key entry: what it is, its value as printed, the runs that print it, and any
    rectangle drawn with it (a frame or a basic-dimension box) that belongs to its place."""

    kind: str
    field: str
    printed: str
    runs: list[Run]
    frames: list[Box]
    # The note's or title-block value's subjects (material, finish, heat treatment, inspection),
    # given only on sheets whose key records them.
    topics: NotRequired[list[str]]


class DrawnSymbol(TypedDict):
    """A drafting symbol drawn as lines: its character and the box its line work covers."""

    character: str
    box: Box


class Sheet(TypedDict):
    name: str
    seed: int
    layout: str
    convention: str
    scale: str
    page: tuple[float, float]
    marks: list[Mark]
    labels: list[Run]
    items: list[Item]
    # Symbols drawn as lines, keyed one by one (layout E only).
    symbols: NotRequired[list[DrawnSymbol]]


def run(
    text: str,
    x: float,
    y: float,
    size: float,
    ha: str = "left",
    va: str = "baseline",
    rotation: float = 0.0,
) -> Run:
    return {"text": text, "x": x, "y": y, "size": size, "ha": ha, "va": va, "rotation": rotation}


def polyline(points: list[Point], width: float = THIN, style: str = "solid") -> Mark:
    return {"points": points, "width": width, "style": style, "fill": False}


def polygon(points: list[Point]) -> Mark:
    return {"points": points, "width": 0.0, "style": "solid", "fill": True}


def rectangle(box: Box, width: float = THIN) -> Mark:
    left, bottom, right, top = box
    return polyline(
        [(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)], width
    )


def arc(cx: float, cy: float, r: float, start: float, end: float, steps: int = 24) -> list[Point]:
    points = []
    for i in range(steps + 1):
        a = math.radians(start + (end - start) * i / steps)
        points.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return points


def arrow(tip: Point, toward: Point) -> Mark:
    """A filled arrowhead 3 mm long with its tip at `tip`, pointing away from `toward`."""
    dx, dy = tip[0] - toward[0], tip[1] - toward[1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    back = (tip[0] - 3 * MM * ux, tip[1] - 3 * MM * uy)
    half = 0.5 * MM
    return polygon(
        [
            tip,
            (back[0] - half * uy, back[1] + half * ux),
            (back[0] + half * uy, back[1] - half * ux),
        ]
    )


def text_width(text: str, size: float) -> float:
    """Rough width of capitals and digits in DejaVu Sans, erring wide; used only to size
    frames and cells. Boxes in the key are measured from the drawing itself."""
    narrow = sum(1 for ch in text if ch in " .,:;|1I")
    return size * (0.68 * (len(text) - narrow) + 0.35 * narrow)


def text_box(text: Run) -> Box:
    """The estimated box of a run, from its anchor, alignment and rotation (0 or 90)."""
    width = text_width(text["text"], text["size"])
    height = text["size"]
    along = {"left": 0.0, "center": -width / 2, "right": -width}[text["ha"]]
    across = {"bottom": 0.0, "center": -height / 2, "top": -height, "baseline": -0.2 * height}[
        text["va"]
    ]
    if text["rotation"] == 90.0:
        left = text["x"] - across - height
        bottom = text["y"] + along
        return (left, bottom, left + height, bottom + width)
    left = text["x"] + along
    bottom = text["y"] + across
    return (left, bottom, left + width, bottom + height)


def single(
    kind: str,
    field: str,
    text: str,
    x: float,
    y: float,
    size: float,
    ha: str = "left",
    va: str = "center",
    rotation: float = 0.0,
) -> Item:
    return {
        "kind": kind,
        "field": field,
        "printed": text,
        "runs": [run(text, x, y, size, ha, va, rotation)],
        "frames": [],
    }


def lines_item(
    kind: str,
    field: str,
    lines: list[str],
    x: float,
    y: float,
    size: float,
    va: str,
    ha: str = "left",
) -> Item:
    """An item printed as lines one under another, 1.5 times the type size apart."""
    runs = [run(line, x, y - i * 1.5 * size, size, ha, va) for i, line in enumerate(lines)]
    return {"kind": kind, "field": field, "printed": " ".join(lines), "runs": runs, "frames": []}


def note_item(field: str, lines: list[str], x: float, y: float, size: float, va: str) -> Item:
    return lines_item("note", field, lines, x, y, size, va)


def add_centre_lines(sheet: Sheet, cx: float, cy: float, radius: float) -> None:
    reach = radius + 2 * MM
    sheet["marks"].append(polyline([(cx - reach, cy), (cx + reach, cy)], THIN, "centre"))
    sheet["marks"].append(polyline([(cx, cy - reach), (cx, cy + reach)], THIN, "centre"))


def horizontal(
    sheet: Sheet,
    x1: float,
    x2: float,
    feature_y: float,
    dim_y: float,
    text: str,
    field: str,
    size: float,
    aligned: bool,
    basic: bool = False,
) -> None:
    """A horizontal dimension between x1 and x2, its line at dim_y. Aligned (ISO) text sits
    above the line; unidirectional (ASME) text sits in a gap in the line when it fits, above
    it otherwise. When the span is too short for arrows inside, they point in from outside
    and the text follows the right arrow's tail."""
    down = dim_y < feature_y
    for x in (x1, x2):
        start = feature_y - 1.5 * MM if down else feature_y + 1.5 * MM
        end = dim_y - 2 * MM if down else dim_y + 2 * MM
        sheet["marks"].append(polyline([(x, start), (x, end)]))
    middle = (x1 + x2) / 2
    width = text_width(text, size) + (2 * MM if basic else 0)
    # Too short for arrows inside (12 mm) or for the text between the extension lines.
    short = x2 - x1 < max(12 * MM, width + 4 * MM)
    gap = not aligned and not short and x2 - x1 >= width + 8 * MM
    if short:  # arrows outside, pointing in
        sheet["marks"].append(polyline([(x1 - 6 * MM, dim_y), (x2 + 6 * MM, dim_y)]))
        sheet["marks"].append(arrow((x1, dim_y), (x1 - 6 * MM, dim_y)))
        sheet["marks"].append(arrow((x2, dim_y), (x2 + 6 * MM, dim_y)))
    elif gap:
        half = width / 2 + 1.5 * MM
        sheet["marks"].append(polyline([(x1, dim_y), (middle - half, dim_y)]))
        sheet["marks"].append(polyline([(middle + half, dim_y), (x2, dim_y)]))
    else:
        sheet["marks"].append(polyline([(x1, dim_y), (x2, dim_y)]))
    if not short:
        sheet["marks"].append(arrow((x1, dim_y), (middle, dim_y)))
        sheet["marks"].append(arrow((x2, dim_y), (middle, dim_y)))
    lift = 1.5 * MM if basic else 1 * MM
    if short and aligned:
        item = single("dimension", field, text, x2 + 7 * MM, dim_y + lift, size, "left", "bottom")
    elif short:
        item = single("dimension", field, text, x2 + 7 * MM, dim_y, size, "left", "center")
    elif gap:
        item = single("dimension", field, text, middle, dim_y, size, "center", "center")
    else:
        item = single("dimension", field, text, middle, dim_y + lift, size, "center", "bottom")
    add_dimension(sheet, item, basic)


def vertical(
    sheet: Sheet,
    y1: float,
    y2: float,
    feature_x: float,
    dim_x: float,
    text: str,
    field: str,
    size: float,
    aligned: bool,
    basic: bool = False,
) -> None:
    """A vertical dimension between y1 and y2, its line at dim_x. Aligned (ISO) text is
    rotated to read from the right and sits left of the line, past the top arrow's tail
    when the span is too short for arrows inside; unidirectional (ASME) text stays
    horizontal, in a gap in the line, or past the bottom arrow's tail when the span is
    short."""
    leftward = dim_x < feature_x
    for y in (y1, y2):
        start = feature_x - 1.5 * MM if leftward else feature_x + 1.5 * MM
        end = dim_x - 2 * MM if leftward else dim_x + 2 * MM
        sheet["marks"].append(polyline([(start, y), (end, y)]))
    middle = (y1 + y2) / 2
    width = text_width(text, size) + (2 * MM if basic else 0)
    # Rotated text runs along the span, so it must fit there too.
    short = y2 - y1 < max(12 * MM, width + 4 * MM if aligned else 0.0)
    gap = not aligned and not short
    if short:
        sheet["marks"].append(polyline([(dim_x, y1 - 6 * MM), (dim_x, y2 + 6 * MM)]))
        sheet["marks"].append(arrow((dim_x, y1), (dim_x, y1 - 6 * MM)))
        sheet["marks"].append(arrow((dim_x, y2), (dim_x, y2 + 6 * MM)))
    elif gap:
        half = size / 2 + 2 * MM
        sheet["marks"].append(polyline([(dim_x, y1), (dim_x, middle - half)]))
        sheet["marks"].append(polyline([(dim_x, middle + half), (dim_x, y2)]))
    else:
        sheet["marks"].append(polyline([(dim_x, y1), (dim_x, y2)]))
    if not short:
        sheet["marks"].append(arrow((dim_x, y1), (dim_x, middle)))
        sheet["marks"].append(arrow((dim_x, y2), (dim_x, middle)))
    lift = 1.5 * MM if basic else 1 * MM
    if aligned and short:
        item = single(
            "dimension", field, text, dim_x - lift, y2 + 7 * MM, size, "left", "bottom", 90.0
        )
    elif aligned:
        item = single(
            "dimension", field, text, dim_x - lift, middle, size, "center", "bottom", 90.0
        )
    elif gap:
        item = single("dimension", field, text, dim_x, middle, size, "center", "center")
    else:
        item = single("dimension", field, text, dim_x, y1 - 7 * MM, size, "center", "top")
    add_dimension(sheet, item, basic)


def add_dimension(sheet: Sheet, item: Item, basic: bool) -> None:
    """Add a dimension's item; a basic dimension's value gets a box drawn round it."""
    if basic:
        text = item["runs"][0]
        box = text_box(text)
        pad = 0.8 * MM
        framed = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
        sheet["marks"].append(rectangle(framed))
        item["frames"].append(framed)
    sheet["items"].append(item)


def callout(
    sheet: Sheet,
    at: Point,
    end: Point,
    text: str,
    field: str,
    name: str,
    cells: list[str],
    size: float,
) -> None:
    """A leader from a feature to its note, and a feature control frame under the note."""
    shoulder = (end[0] + 3 * MM, end[1])
    sheet["marks"].append(polyline([at, end, shoulder]))
    sheet["marks"].append(arrow(at, end))
    x = shoulder[0] + 1 * MM
    sheet["items"].append(single("dimension", field, text, x, end[1], size))
    frame(sheet, name, cells, x, end[1] - size / 2 - 2 * MM, size)


def frame_size(cells: list[str], size: float) -> tuple[float, list[float]]:
    height = 2 * size
    widths = [height] + [max(height, text_width(c, size) + 0.8 * size) for c in cells]
    return sum(widths), widths


def frame(sheet: Sheet, name: str, cells: list[str], left: float, top: float, size: float) -> Item:
    """A feature control frame: a symbol cell drawn as lines, then one cell per entry."""
    total, widths = frame_size(cells, size)
    height = 2 * size
    bottom = top - height
    box = (left, bottom, left + total, top)
    sheet["marks"].append(rectangle(box))
    sheet["marks"].extend(symbol(name, left + height / 2, bottom + height / 2, height))
    runs = []
    x = left
    for width, cell in zip(widths, [""] + cells, strict=True):
        if x > left:
            sheet["marks"].append(polyline([(x, bottom), (x, top)]))
        if cell:
            runs.append(run(cell, x + width / 2, bottom + height / 2, size, "center", "center"))
        x += width
    item: Item = {
        "kind": "tolerance",
        "field": name.lower(),
        "printed": f"{name} {'|'.join(cells)}",
        "runs": runs,
        "frames": [box],
    }
    sheet["items"].append(item)
    return item


def symbol(name: str, cx: float, cy: float, cell: float) -> list[Mark]:
    """A geometric characteristic's symbol, drawn as lines in a cell `cell` points square."""
    s = cell * 0.3
    if name == "Flatness":
        return [
            polyline(
                [
                    (cx - s, cy - s / 2),
                    (cx + s * 0.6, cy - s / 2),
                    (cx + s, cy + s / 2),
                    (cx - s * 0.6, cy + s / 2),
                    (cx - s, cy - s / 2),
                ]
            )
        ]
    if name == "Perpendicularity":
        return [
            polyline([(cx, cy - s), (cx, cy + s)]),
            polyline([(cx - s, cy - s), (cx + s, cy - s)]),
        ]
    return [
        polyline(arc(cx, cy, s * 0.7, 0, 360, 32)),
        polyline([(cx - s, cy), (cx + s, cy)]),
        polyline([(cx, cy - s), (cx, cy + s)]),
    ]


def datum(sheet: Sheet, letter: str, at: Point, outward: tuple[int, int], size: float) -> None:
    """A datum feature symbol: a filled triangle on the feature, a stem, a boxed letter."""
    ox, oy = outward
    side = 1.8 * size
    foot = 1.2 * MM
    px, py = -oy, ox  # along the feature
    sheet["marks"].append(
        polygon(
            [
                (at[0] - foot * px, at[1] - foot * py),
                (at[0] + foot * px, at[1] + foot * py),
                (at[0] + ox * 2 * foot, at[1] + oy * 2 * foot),
            ]
        )
    )
    stem_end = (at[0] + ox * 4 * MM, at[1] + oy * 4 * MM)
    sheet["marks"].append(polyline([at, stem_end]))
    cx = stem_end[0] + ox * side / 2
    cy = stem_end[1] + oy * side / 2
    box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    sheet["marks"].append(rectangle(box))
    sheet["items"].append(
        {
            "kind": "datum feature",
            "field": "datum",
            "printed": letter,
            "runs": [run(letter, cx, cy, size, "center", "center")],
            "frames": [box],
        }
    )


# ---- symbols drawn as lines, in a drawing's own style (layout E) ---------------------------


class Style(TypedDict):
    """How one drawing draws its symbols. The proportions are the generator's own, varied from
    sheet to sheet, so a reader is never tested on the templates it matches against."""

    scale: float  # a frame symbol's half extent as a fraction of half the cell (0.5 to 0.8)
    aspect: float  # height against width (0.85 to 1.15)
    slant: float  # degrees from the horizontal of slanted strokes (60 to 75)
    opening: float  # angularity's opening in degrees (30 to 45)
    ratio: float  # an inner circle's radius against the outer (0.4 to 0.6)
    tilt: float  # degrees from the horizontal of the diameter sign's stroke (45 to 65)
    width: float  # line width in points
    head: str  # arrowheads "filled" or "open"


# A text line's pieces: ("text", "0.05"), ("symbol", "⌀"), ("modifier", "M") for a circled
# letter, or ("space", "") for a word space.
Piece = tuple[str, str]
TEXT_SYMBOL = 0.45  # a symbol's half extent in a line of text, in ems: about a capital's height
MODIFIER_RADIUS = 0.6  # ems: 0.8 of a capital's height (0.73 em in DejaVu Sans)
PIECE_GAP = 0.15  # ems after a drawn symbol or circle
SPACE = 0.5  # ems: a word space between pieces
CIRCLED = {"M": "Ⓜ", "L": "Ⓛ", "P": "Ⓟ", "F": "Ⓕ", "T": "Ⓣ", "U": "Ⓤ"}


def symbol_marks(character: str, cx: float, cy: float, half: float, style: Style) -> list[Mark]:
    """The line work of one symbol centred at (cx, cy), `half` points from its centre to its
    left and right ends. Shapes are given on a unit square, y up, then stretched by the style's
    aspect."""
    width = style["width"]

    def at(x: float, y: float) -> Point:
        return (cx + x * half, cy + y * half * style["aspect"])

    def line(x0: float, y0: float, x1: float, y1: float) -> Mark:
        return polyline([at(x0, y0), at(x1, y1)], width)

    def ring(x: float, y: float, r: float, start: float = 0.0, end: float = 360.0) -> Mark:
        steps = max(8, int(abs(end - start) / 7.5))
        points = []
        for i in range(steps + 1):
            a = math.radians(start + (end - start) * i / steps)
            points.append(at(x + r * math.cos(a), y + r * math.sin(a)))
        return polyline(points, width)

    def closed(points: list[Point]) -> Mark:
        return polyline([at(x, y) for x, y in points + points[:1]], width)

    def head(tip: Point, back: Point) -> list[Mark]:
        """An arrowhead 0.6 long at `tip`, pointing away from `back`."""
        dx, dy = tip[0] - back[0], tip[1] - back[1]
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        bx, by = tip[0] - 0.6 * ux, tip[1] - 0.6 * uy
        left, right = (bx - 0.2 * uy, by + 0.2 * ux), (bx + 0.2 * uy, by - 0.2 * ux)
        if style["head"] == "filled":
            return [polygon([at(*tip), at(*left), at(*right)])]
        return [polyline([at(*left), at(*tip), at(*right)], width)]

    run_x = 1 / math.tan(math.radians(style["slant"]))  # across per unit up a slanted stroke
    r = style["ratio"]
    if character == "⏤":
        return [line(-1, 0, 1, 0)]
    if character == "⏥":
        h = 0.55
        shift = 2 * h * run_x
        return [closed([(-1, -h), (1 - shift, -h), (1, h), (-1 + shift, h)])]
    if character == "○":
        return [ring(0, 0, 1)]
    if character == "⌭":
        radius = 0.9 * r
        # Lines along the slant touching the circle: offset by the radius across the slant.
        nx = math.sin(math.radians(style["slant"]))
        ny = -math.cos(math.radians(style["slant"]))
        marks = [ring(0, 0, radius)]
        for sign in (-1, 1):
            ox, oy = sign * radius * nx, sign * radius * ny
            marks.append(line(ox + (-1 - oy) * run_x, -1, ox + (1 - oy) * run_x, 1))
        return marks
    if character == "⌒":
        return [ring(0, -0.5, 1, 0, 180)]
    if character == "⌓":
        return [ring(0, -0.5, 1, 0, 180), line(-1, -0.5, 1, -0.5)]
    if character == "∥":
        return [line(x - run_x, -1, x + run_x, 1) for x in (-0.4, 0.4)]
    if character == "⟂":
        return [line(0, -1, 0, 1), line(-1, -1, 1, -1)]
    if character == "∠":
        a = math.radians(style["opening"])
        end = (-1 + 2.1 * math.cos(a), -0.8 + 2.1 * math.sin(a))
        return [line(-1, -0.8, 1, -0.8), line(-1, -0.8, *end)]
    if character == "⌖":
        return [ring(0, 0, r), line(-1, 0, 1, 0), line(0, -1, 0, 1)]
    if character == "◎":
        return [ring(0, 0, 1), ring(0, 0, r)]
    if character == "⌯":
        return [line(-1, 0, 1, 0), line(-0.6, 0.55, 0.6, 0.55), line(-0.6, -0.55, 0.6, -0.55)]
    if character in ("↗", "⌰"):
        shafts = [0.0] if character == "↗" else [-0.45, 0.45]
        marks = []
        for x in shafts:
            bottom, tip = (x - run_x * 0.9, -1.0), (x + run_x * 0.9, 1.0)
            marks.append(line(*bottom, *tip))
            marks.extend(head(tip, bottom))
        if character == "⌰":
            marks.append(line(-0.45 - run_x * 0.9, -1, 0.45 - run_x * 0.9, -1))
        return marks
    if character == "⌀":
        a = math.radians(style["tilt"])
        return [ring(0, 0, 0.75), line(-math.cos(a), -math.sin(a), math.cos(a), math.sin(a))]
    if character == "⌴":
        return [polyline([at(-1, 0.5), at(-1, -0.5), at(1, -0.5), at(1, 0.5)], width)]
    if character == "⌵":
        return [polyline([at(-1, 0.5), at(0, -0.5), at(1, 0.5)], width)]
    if character == "↧":
        return [line(-0.5, 1, 0.5, 1), line(0, 1, 0, -1)] + head((0.0, -1.0), (0.0, 1.0))
    if character == "□":
        return [closed([(-0.8, -0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, 0.8)])]
    if character == "⌲":
        return [closed([(-1, 0.45), (1, 0), (-1, -0.45)]), line(-1, 0, 1, 0)]
    if character == "⌳":
        return [closed([(-1, 0.45), (-1, -0.45), (1, -0.45)])]
    raise ValueError(f"no drawing for symbol {character!r}")


def marks_box(marks: list[Mark]) -> Box:
    """The box the marks' line work covers, half a line width beyond their points."""
    xs = [x for mark in marks for x, _ in mark["points"]]
    ys = [y for mark in marks for _, y in mark["points"]]
    pad = max(mark["width"] for mark in marks) / 2
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def add_symbol(
    sheet: Sheet, character: str, cx: float, cy: float, half: float, style: Style
) -> None:
    """Draws a symbol and keys it on the sheet."""
    marks = symbol_marks(character, cx, cy, half, style)
    sheet["marks"].extend(marks)
    sheet.setdefault("symbols", []).append({"character": character, "box": marks_box(marks)})


def pieces_width(pieces: list[Piece], size: float) -> float:
    width = 0.0
    for kind, text in pieces:
        if kind == "text":
            width += text_width(text, size)
        elif kind == "space":
            width += SPACE * size
        elif kind == "symbol":
            width += (2 * TEXT_SYMBOL + PIECE_GAP) * size
        else:
            width += (2 * MODIFIER_RADIUS + PIECE_GAP) * size
    return width


def printed_pieces(pieces: list[Piece]) -> str:
    """The pieces as a key writes them: a symbol as its character, a circled letter as the
    circled character."""
    printed = []
    for kind, text in pieces:
        if kind == "modifier":
            printed.append(CIRCLED[text])
        elif kind == "space":
            printed.append(" ")
        else:
            printed.append(text)
    return "".join(printed)


def lay_out(
    sheet: Sheet, pieces: list[Piece], x: float, y: float, size: float, style: Style
) -> list[Run]:
    """Draws a line of text and symbols left to right from x, centred on y; returns its text
    runs (a circled letter's letter among them)."""
    runs = []
    for kind, text in pieces:
        if kind == "text":
            runs.append(run(text, x, y, size, "left", "center"))
            x += text_width(text, size)
        elif kind == "space":
            x += SPACE * size
        elif kind == "symbol":
            half = TEXT_SYMBOL * size
            add_symbol(sheet, text, x + half, y, half, style)
            x += 2 * half + PIECE_GAP * size
        else:
            radius = MODIFIER_RADIUS * size
            circle = polyline(arc(x + radius, y, radius, 0, 360, 48), style["width"])
            sheet["marks"].append(circle)
            keyed: DrawnSymbol = {"character": CIRCLED[text], "box": marks_box([circle])}
            sheet.setdefault("symbols", []).append(keyed)
            runs.append(run(text, x + radius, y, size, "center", "center"))
            x += 2 * radius + PIECE_GAP * size
    return runs


def symbol_frame(
    sheet: Sheet,
    character: str,
    name: str,
    field: str,
    tolerance: list[Piece],
    datums: list[str],
    top_left: Point,
    size: float,
    style: Style,
) -> Item:
    """A feature control frame whose symbol, diameter sign and modifiers are drawn as lines in
    the drawing's style: the symbol's cell, the tolerance cell, one cell per datum letter."""
    left, top = top_left
    height = 2 * size
    widths = [height, max(height, pieces_width(tolerance, size) + 0.8 * size)]
    widths += [max(height, text_width(letter, size) + 0.8 * size) for letter in datums]
    bottom = top - height
    middle = bottom + height / 2
    box = (left, bottom, left + sum(widths), top)
    sheet["marks"].append(rectangle(box))
    add_symbol(sheet, character, left + height / 2, middle, style["scale"] * size, style)
    x = left + widths[0]
    sheet["marks"].append(polyline([(x, bottom), (x, top)]))
    runs = lay_out(sheet, tolerance, x + 0.4 * size, middle, size, style)
    x += widths[1]
    for width, letter in zip(widths[2:], datums, strict=True):
        sheet["marks"].append(polyline([(x, bottom), (x, top)]))
        runs.append(run(letter, x + width / 2, middle, size, "center", "center"))
        x += width
    cells = [printed_pieces(tolerance)] + datums
    item: Item = {
        "kind": "tolerance",
        "field": field,
        "printed": f"{name} {'|'.join(cells)}",
        "runs": runs,
        "frames": [box],
    }
    sheet["items"].append(item)
    return item


def symbol_callout(
    sheet: Sheet, field: str, pieces: list[Piece], x: float, y: float, size: float, style: Style
) -> Item:
    """A dimension printed as text and symbols drawn as lines, with no leader."""
    runs = lay_out(sheet, pieces, x, y, size, style)
    item: Item = {
        "kind": "dimension",
        "field": field,
        "printed": printed_pieces(pieces),
        "runs": runs,
        "frames": [],
    }
    sheet["items"].append(item)
    return item
