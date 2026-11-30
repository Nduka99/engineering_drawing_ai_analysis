"""The symbol reader's library: each drafting symbol's strokes as its source draws it.

Coordinates are centre lines in grid units, where one unit is the line thickness d and a
tolerance frame is 20 units high: ISO 7083:1983's tables 1 and 2 give a frame height H = 2h and
a line thickness d = h/10 for every lettering height h. The origin is the centre of the frame's
first compartment; x runs right and y runs down.

Sources:
- The fourteen geometric characteristics and the circled modifiers come from ISO 7083:1983,
  "Technical drawings - Symbols for geometrical tolerancing - Proportions and dimensions", whose
  figures draw each symbol on a grid whose spacing is the line thickness. The figures were
  rendered at 300 dpi from the publisher's free preview and measured on their own grid, to about
  half a unit; where a figure's two halves differ by less than that, the shape is made
  symmetric. The 1983 edition is withdrawn (ISO 7083:2021 replaced it); the shapes are those of
  ISO 1101:2004 Table 1.
- The dimension symbols (diameter, counterbore, countersink, depth, conical taper, slope) follow
  the reference glyphs of the Unicode Standard 18.0 code charts U+2300 and U+2190. Those glyphs
  are informative, not normative: no standard giving these symbols' proportions was read (ASME
  Y14.5, which defines them, is not freely available). The square symbol is a square, as its
  name says, 12 units a side (unresearched).

Shapes are ("line", (x0, y0, x1, y1)), ("circle", (cx, cy, r)), ("arc", (cx, cy, r, start,
end)) with angles in degrees counter-clockwise from +x as the sheet is seen (a point is
(cx + r cos t, cy - r sin t)), and ("polygon", (x0, y0, x1, y1, ...)) or ("filled", ...) for a
closed outline, open or filled.
"""

from typing import TypedDict

Shape = tuple[str, tuple[float, ...]]


class Symbol(TypedDict):
    name: str  # as `matcher.CHARACTERISTICS` names a characteristic
    character: str
    source: str
    shapes: list[Shape]


ISO_7083 = "ISO 7083:1983 figure "
UNICODE = "Unicode 18.0 chart glyph "

LIBRARY: list[Symbol] = [
    {
        "name": "Straightness",
        "character": "⏤",
        "source": ISO_7083 + "1",
        "shapes": [("line", (-7, 0, 7, 0))],
    },
    {
        "name": "Flatness",
        "character": "⏥",
        "source": ISO_7083 + "2",
        "shapes": [("polygon", (-7, 5, 3, 5, 7, -5, -3, -5))],
    },
    {
        "name": "Circularity",
        "character": "○",
        "source": ISO_7083 + "3",
        "shapes": [("circle", (0, 0, 7))],
    },
    {
        "name": "Cylindricity",
        "character": "⌭",
        "source": ISO_7083 + "4",
        "shapes": [
            ("circle", (0, 0, 3.5)),
            ("line", (-6.75, 7, -1.4, -7)),
            ("line", (1.4, 7, 6.75, -7)),
        ],
    },
    {
        "name": "Profile of a Line",
        "character": "⌒",
        "source": ISO_7083 + "5",
        "shapes": [("arc", (0, 3, 7, 0, 180))],
    },
    {
        "name": "Profile of a Surface",
        "character": "⌓",
        "source": ISO_7083 + "6",
        "shapes": [("arc", (0, 3, 7, 0, 180)), ("line", (-7, 3, 7, 3))],
    },
    {
        "name": "Parallelism",
        "character": "∥",
        "source": ISO_7083 + "7",
        "shapes": [("line", (-5.75, 7, -0.25, -7)), ("line", (0.25, 7, 5.75, -7))],
    },
    {
        "name": "Perpendicularity",
        "character": "⟂",
        "source": ISO_7083 + "8",
        "shapes": [("line", (0, -7, 0, 7)), ("line", (-7, 7, 7, 7))],
    },
    {
        "name": "Angularity",
        "character": "∠",
        "source": ISO_7083 + "9",
        "shapes": [("line", (-7, 7, 7, 7)), ("line", (-7, 7, 7, -7))],
    },
    {
        "name": "Position",
        "character": "⌖",
        "source": ISO_7083 + "10",
        "shapes": [("circle", (0, 0, 3.5)), ("line", (-7, 0, 7, 0)), ("line", (0, -7, 0, 7))],
    },
    {
        "name": "Concentricity",
        "character": "◎",
        "source": ISO_7083 + "11",
        "shapes": [("circle", (0, 0, 7)), ("circle", (0, 0, 3.7))],
    },
    {
        "name": "Symmetry",
        "character": "⌯",
        "source": ISO_7083 + "12",
        "shapes": [("line", (-7, 0, 7, 0)), ("line", (-4, -4, 4, -4)), ("line", (-4, 4, 4, 4))],
    },
    {
        "name": "Circular Runout",
        "character": "↗",
        "source": ISO_7083 + "13",
        "shapes": [("line", (-2.8, 7, 2.7, -7)), ("filled", (2.7, -7, 2.0, -0.5, -1.2, -1.8))],
    },
    {
        "name": "Total Runout",
        "character": "⌰",
        "source": ISO_7083 + "14",
        "shapes": [
            ("line", (-6.75, 6.5, 1.5, 6.5)),
            ("line", (-6.75, 6.5, -1.5, -7)),
            ("filled", (-1.5, -7, -2.2, -0.5, -5.4, -1.8)),
            ("line", (1.5, 6.5, 6.75, -7)),
            ("filled", (6.75, -7, 6.05, -0.5, 2.85, -1.8)),
        ],
    },
    {
        "name": "Diameter",
        "character": "⌀",
        "source": UNICODE + "U+2300",
        "shapes": [("circle", (0, 0, 6)), ("line", (-5, 5, 5, -5))],
    },
    {
        "name": "Counterbore",
        "character": "⌴",
        "source": UNICODE + "U+2334",
        "shapes": [("line", (-7, -3, -7, 4)), ("line", (-7, 4, 7, 4)), ("line", (7, 4, 7, -3))],
    },
    {
        "name": "Countersink",
        "character": "⌵",
        "source": UNICODE + "U+2335",
        "shapes": [("line", (-7, -3.5, 0, 3.5)), ("line", (0, 3.5, 7, -3.5))],
    },
    {
        "name": "Depth",
        "character": "↧",
        "source": UNICODE + "U+21A7",
        "shapes": [
            ("line", (-4, -7, 4, -7)),
            ("line", (0, -7, 0, 7)),
            ("line", (-3, 3, 0, 7)),
            ("line", (0, 7, 3, 3)),
        ],
    },
    {
        "name": "Square",
        "character": "□",
        "source": "a square, as the name says (unresearched size)",
        "shapes": [("polygon", (-6, -6, 6, -6, 6, 6, -6, 6))],
    },
    {
        "name": "Conical Taper",
        "character": "⌲",
        "source": UNICODE + "U+2332",
        "shapes": [("polygon", (-7, -3.5, 7, 0, -7, 3.5)), ("line", (-7, 0, 7, 0))],
    },
    {
        "name": "Slope",
        "character": "⌳",
        "source": UNICODE + "U+2333",
        "shapes": [("line", (-7, -3, -7, 3)), ("line", (-7, 3, 7, 3)), ("line", (-7, -3, 7, 3))],
    },
]

# A modifier is a circle of radius 0.8 h round one letter h high (ISO 7083:1983 figures 20 and
# 21 draw P and M so; the other letters take the same circle). The circle is matched as a shape
# and the letter inside is read by the character reader.
MODIFIER_CIRCLE: Shape = ("circle", (0, 0, 8))
MODIFIER_LETTER_HEIGHT = 10
MODIFIERS = {"M": "Ⓜ", "L": "Ⓛ", "P": "Ⓟ", "F": "Ⓕ", "T": "Ⓣ", "U": "Ⓤ"}
