"""Synthetic engineering drawings whose answer key is known by construction.

A sheet is plain data: the page size, its line work (marks), unkeyed labels (title-block
captions, note numbers), and the key items, each holding the text runs it prints. The module
`drawing_reader.sheet_pdf` draws a sheet as a PDF and measures each run's box; `key` then joins
the two into the answer key. Every sheet carries "SYNTHETIC DRAWING - NOT A REAL PART".

Two drafting conventions:

- "UK": millimetres, A3 landscape, first-angle projection, the title-block fields of ISO 7200,
  general tolerances cited as an ISO 2768-1 class ("ISO 2768-m") outside the title block.
- "US": inches with the leading zero dropped (".250"), size B (17 x 11 in), third-angle
  projection, an "unless otherwise specified" tolerance block, drawing numbers of digits only
  (MIL-STD-100G forbids the letters I, O, Q, S, X and Z, blanks and symbols).

Layouts "A" and "B" arrange the title block differently, so a reader built on one can be tested
on the other. The part is a plate with rounded corners, four holes and a bore, drawn in two
views. Geometric tolerance symbols are drawn as lines, as CAD programs often do, so the key names
the characteristic in words ("Position ⌀0.2|A|B|C"), as NIST's test drawings are keyed.

Layouts "C" and "D" keep A's and B's title blocks, part and views, and add the text production
drawings carry, all in capitals: a revision block, notices (proprietary; on US sheets a
distribution statement, the export-control warning or a rights legend), an application block on
US sheets, a detail view with its label and a cross-reference, a flag note, and process notes on
material, heat treatment, finish and inspection. Their keys give the topics of every note and
title-block value. C and D draw their wording from separate pools and place it differently, so
a reader built on C can be tested on D. Layout D's wording and places are held out: they are kept
at the end of this module, below a marked line, and are not to be read while building a reader.

Materials, finishes, part names, note wording, text heights and margins follow general drafting
practice; they are plausible, not checked against a standard. So are the material specification
numbers in process notes (cited from general knowledge, unchecked). The notices' legal wording is
quoted, in capitals, from its sources: Distribution Statement A from MIL-STD-100G's cover; the
export-control warning as MIT Lincoln Laboratory's 2010 summary of DoD directives prints it; the
rights legends' header lines and sentences from DFARS 252.227-7013(g) (August 2025), abridged to
the sentences read at the source. Contract numbers, addresses and companies are invented and
marked SYNTHETIC.
"""

import math
import random
import textwrap
from datetime import date, timedelta
from typing import TypedDict

from drawing_reader.drafting import (
    MM,
    THICK,
    THIN,
    Box,
    Piece,
    Sheet,
    Style,
    add_centre_lines,
    arc,
    arrow,
    callout,
    datum,
    frame,
    frame_size,
    horizontal,
    lines_item,
    marks_box,
    note_item,
    polyline,
    rectangle,
    run,
    single,
    symbol,
    symbol_callout,
    symbol_frame,
    text_width,
    vertical,
)

MARKING = "SYNTHETIC DRAWING - NOT A REAL PART"
SCALES = ((2.0, "2:1"), (1.0, "1:1"), (0.5, "1:2"))
# Bore and hole sizes each convention draws from, in drawing units.
BORES = {"UK": (16, 20, 25, 30, 35, 40), "US": (0.5, 0.625, 0.75, 1.0, 1.25, 1.5)}
HOLES = {"UK": (5.5, 6.6, 9.0, 11.0), "US": (0.201, 0.266, 0.281, 0.344, 0.406)}
INITIALS = "ABCDEFGHJKLMNPRTUVW"


class Convention(TypedDict):
    unit: float  # points per drawing unit at full scale
    page: tuple[float, float]
    margins: tuple[float, float, float, float]  # left, bottom, right, top
    text: float
    label: float
    big: float
    repeat: str


# Page sizes are whole pixels at 200 dpi (0.36 pt per pixel), so a scan has the same page size:
# A3 is 3307 x 2338 pixels, 17 x 11 in is 3400 x 2200.
CONVENTIONS: dict[str, Convention] = {
    "UK": {
        "unit": MM,
        "page": (1190.52, 841.68),
        "margins": (20 * MM, 10 * MM, 10 * MM, 10 * MM),
        "text": 10.0,
        "label": 7.0,
        "big": 14.0,
        "repeat": "4×",
    },
    "US": {
        "unit": 72.0,
        "page": (1224.0, 792.0),
        "margins": (12.7 * MM, 12.7 * MM, 12.7 * MM, 12.7 * MM),
        "text": 9.0,
        "label": 6.5,
        "big": 14.0,
        "repeat": "4X",
    },
}

# Title blocks: rows from top to bottom, each (height in mm, cells); a cell is (field, width in
# mm, label). An empty field is a caption-only cell; an empty label is a statement cell.
Row = tuple[float, list[tuple[str, float, str]]]
BLOCKS: dict[tuple[str, str], tuple[list[Row], list[Row]]] = {
    ("UK", "A"): (
        [
            (12, [("title", 110, "TITLE"), ("drawing number", 70, "DRAWING No.")]),
            (
                10,
                [
                    ("owner", 100, "OWNER"),
                    ("revision", 20, "REV"),
                    ("sheet", 20, "SHEET"),
                    ("scale", 40, "SCALE"),
                ],
            ),
            (
                10,
                [
                    ("material", 90, "MATERIAL"),
                    ("drawn", 30, "DRAWN"),
                    ("approved", 30, "APPROVED"),
                    ("date", 30, "DATE"),
                ],
            ),
            (
                10,
                [
                    ("finish", 70, "FINISH"),
                    ("surface texture", 40, "SURFACE TEXTURE"),
                    ("document type", 70, "DOCUMENT TYPE"),
                ],
            ),
        ],
        [
            (
                10,
                [
                    ("general tolerance", 50, "GENERAL TOLERANCES"),
                    ("units", 70, ""),
                    ("projection", 60, ""),
                ],
            ),
        ],
    ),
    ("US", "A"): (
        [
            (12, [("title", 110, "TITLE"), ("drawing number", 80, "DWG NO.")]),
            (
                10,
                [
                    ("owner", 90, ""),
                    ("size", 20, "SIZE"),
                    ("revision", 20, "REV"),
                    ("scale", 30, "SCALE"),
                    ("sheet", 30, "SHEET"),
                ],
            ),
            (
                10,
                [
                    ("material", 100, "MATERIAL"),
                    ("drawn", 30, "DRAWN"),
                    ("checked", 30, "CHECKED"),
                    ("date", 30, "DATE"),
                ],
            ),
            (
                10,
                [
                    ("finish", 100, "FINISH"),
                    ("surface texture", 40, "SURFACE FINISH"),
                    ("projection", 50, ""),
                ],
            ),
        ],
        [
            (
                12,
                [
                    ("units", 70, "UNLESS OTHERWISE SPECIFIED"),
                    ("tolerance .XX", 40, ""),
                    ("tolerance .XXX", 40, ""),
                    ("tolerance angles", 40, ""),
                ],
            ),
        ],
    ),
    ("UK", "B"): (
        [
            (8, [("owner", 110, "OWNER"), ("sheet", 40, "SHEET")]),
            (8, [("title", 150, "TITLE")]),
            (10, [("drawing number", 110, "DRAWING No."), ("revision", 40, "REV")]),
            (8, [("material", 150, "MATERIAL")]),
            (8, [("finish", 100, "FINISH"), ("surface texture", 50, "SURFACE TEXTURE")]),
            (8, [("drawn", 50, "DRAWN"), ("approved", 50, "APPROVED"), ("date", 50, "DATE")]),
            (8, [("scale", 50, "SCALE"), ("document type", 100, "DOCUMENT TYPE")]),
        ],
        [
            (8, [("general tolerance", 75, "GENERAL TOLERANCES")]),
            (8, [("units", 75, "")]),
            (8, [("projection", 75, "")]),
        ],
    ),
    ("US", "B"): (
        [
            (8, [("owner", 120, ""), ("size", 40, "SIZE")]),
            (8, [("title", 160, "TITLE")]),
            (10, [("drawing number", 110, "DWG NO."), ("revision", 50, "REV")]),
            (8, [("material", 160, "MATERIAL")]),
            (8, [("finish", 160, "FINISH")]),
            (8, [("drawn", 55, "DRAWN"), ("checked", 55, "CHECKED"), ("date", 50, "DATE")]),
            (
                8,
                [
                    ("scale", 55, "SCALE"),
                    ("sheet", 55, "SHEET"),
                    ("surface texture", 50, "SURFACE FINISH"),
                ],
            ),
        ],
        [
            (8, [("", 85, "UNLESS OTHERWISE SPECIFIED:")]),
            (8, [("units", 85, "")]),
            (8, [("tolerance .XX", 42.5, ""), ("tolerance .XXX", 42.5, "")]),
            (8, [("tolerance angles", 85, "")]),
            (8, [("projection", 85, "")]),
        ],
    ),
}

TITLES = (
    "MOUNTING PLATE",
    "ADAPTER PLATE",
    "BEARING PLATE",
    "COVER PLATE",
    "MOTOR PLATE",
    "SPACER PLATE",
    "BASE PLATE",
    "CLAMP PLATE",
)
MATERIALS = {
    "UK": (
        ("ALUMINIUM ALLOY 6082-T6", ("ANODISE CLEAR", "ANODISE BLACK", "CHROMATE CONVERSION")),
        ("ALUMINIUM ALLOY 5083-H111", ("ANODISE CLEAR", "NONE")),
        ("STAINLESS STEEL 316L", ("PASSIVATE", "BEAD BLAST")),
        ("MILD STEEL S275JR", ("ZINC PLATE CLEAR PASSIVATE", "BLACK OXIDE")),
        ("BRASS CZ121", ("NONE", "NICKEL PLATE")),
    ),
    "US": (
        (
            "ALUMINUM 6061-T6",
            (
                "ANODIZE PER MIL-A-8625 TYPE II CLASS 1",
                "CHEM FILM PER MIL-DTL-5541 TYPE II CLASS 3",
            ),
        ),
        ("ALUMINUM 7075-T651", ("ANODIZE PER MIL-A-8625 TYPE III CLASS 1",)),
        ("STAINLESS STEEL 303", ("PASSIVATE PER ASTM A967", "NONE")),
        (
            "STEEL 1018",
            ("BLACK OXIDE PER MIL-DTL-13924 CLASS 1", "ZINC PLATE PER ASTM B633 TYPE II"),
        ),
        ("BRASS C360", ("NONE",)),
    ),
}
# Each pool is one note's alternatives; a sheet takes 3 to 5 pools, in this order.
NOTES = {
    "UK": (
        ("REMOVE ALL BURRS AND SHARP EDGES.", "BREAK ALL SHARP EDGES 0.2 MAX."),
        ("DO NOT SCALE DRAWING.",),
        ("TOLERANCING ISO 8015.",),
        ("DIMENSIONS APPLY AFTER FINISH.", "DIMENSIONS APPLY BEFORE FINISH."),
        ("IDENTIFY WITH DRAWING NUMBER AND REVISION IN 3 mm CHARACTERS.",),
        ("ALL HOLES THROUGH UNLESS OTHERWISE STATED.",),
    ),
    "US": (
        ("INTERPRET DIMENSIONS AND TOLERANCES PER ASME Y14.5-2018.",),
        ("BREAK ALL SHARP EDGES .010-.020.", "REMOVE ALL BURRS AND SHARP EDGES."),
        ("DIMENSIONS APPLY AFTER FINISH.",),
        ("MARK PART NUMBER AND REVISION PER MIL-STD-130 USING .12 HIGH CHARACTERS.",),
        ("ALL HOLES THRU UNLESS OTHERWISE SPECIFIED.",),
    ),
}


def make_sheet(seed: int, layout: str) -> Sheet:
    """The sheet for one seed: even seeds UK, odd seeds US."""
    if layout in ("C", "D"):
        return production_sheet(seed, layout)
    if layout == "E":
        return symbol_sheet(seed)
    rng = random.Random(seed)
    convention = "UK" if seed % 2 == 0 else "US"
    conv = CONVENTIONS[convention]
    part = draw_part(rng, convention)
    values = title_values(rng, convention)
    notes = notes_for(rng, convention)
    left, _, right, top = frame_box(conv)
    blocks = block_places(convention, layout)
    band_top = max(top_y for _, _, top_y in blocks)
    block_left = min(left_x for _, left_x, _ in blocks)
    area = (left + 5 * MM, band_top + 8 * MM, right - 5 * MM, top - 12 * MM)
    scale, values["scale"] = choose_scale(part, conv, area)
    sheet = blank_sheet(seed, layout, convention, values["scale"])
    for rows, left_x, top_y in blocks:
        draw_rows(sheet, rows, left_x, top_y, values, layout == "B")
    add_notes(sheet, notes, band_top, block_left)
    add_views(sheet, part, area, scale)
    return sheet


def blank_sheet(seed: int, layout: str, convention: str, scale: str) -> Sheet:
    """A sheet holding only its frame and the SYNTHETIC marking."""
    conv = CONVENTIONS[convention]
    left, bottom, right, top = frame_box(conv)
    return {
        "name": f"s{seed:04d}",
        "seed": seed,
        "layout": layout,
        "convention": convention,
        "scale": scale,
        "page": conv["page"],
        "marks": [rectangle((left, bottom, right, top), THICK)],
        "labels": [],
        "items": [note_item("marking", [MARKING], left + 5 * MM, top - 4 * MM, conv["big"], "top")],
    }


def frame_box(conv: Convention) -> Box:
    width, height = conv["page"]
    left, bottom, right, top = conv["margins"]
    return (left, bottom, width - right, height - top)


# ---- values ------------------------------------------------------------------------------


class Part(TypedDict):
    convention: str
    length: float
    height: float
    thickness: float
    radius: float
    hole: float
    edge: float
    bore: float
    texts: dict[str, str]
    frames: dict[str, list[str]]


def draw_part(rng: random.Random, convention: str) -> Part:
    if convention == "UK":
        return uk_part(rng)
    return us_part(rng)


def uk_part(rng: random.Random) -> Part:
    length = float(rng.choice(range(80, 201, 10)))
    height = float(rng.choice(range(50, 121, 10)))
    radius = float(rng.choice((3, 5, 6, 8)))
    hole = rng.choice(HOLES["UK"])
    edge = float(rng.choice([e for e in (10, 12, 15, 18) if e >= radius + hole / 2 + 2]))
    bore = float(rng.choice(bores(BORES["UK"], length, height, edge, hole, 3.0)))
    thickness = float(rng.choice((6, 8, 10, 12, 15, 20)))
    part: Part = {
        "convention": "UK",
        "length": length,
        "height": height,
        "thickness": thickness,
        "radius": radius,
        "hole": hole,
        "edge": edge,
        "bore": bore,
        "texts": {},
        "frames": {},
    }
    part["texts"] = {
        "length": mm(length),
        "height": mm(height),
        "thickness": f"{mm(thickness)} ±{mm(rng.choice((0.05, 0.1, 0.2)))}",
        "edge": mm(edge),
        "far x": mm(length - edge),
        "far y": mm(height - edge),
        "hole pattern": f"4× ⌀{mm(hole)} THRU",
        "corner radius": f"4× R{mm(radius)}",
        "bore": f"⌀{mm(bore)} {rng.choice(('H7', 'H8'))}",
    }
    part["frames"] = {
        "Flatness": [mm(rng.choice((0.02, 0.05, 0.1)))],
        "Perpendicularity": [f"⌀{mm(rng.choice((0.02, 0.05)))}", "A"],
        "Position": [f"⌀{mm(rng.choice((0.1, 0.2, 0.3)))}", "A", "B", "C"],
    }
    return part


def us_part(rng: random.Random) -> Part:
    length = rng.choice((3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0))
    height = rng.choice((2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0))
    radius = rng.choice((0.12, 0.19, 0.25, 0.38))
    hole = rng.choice(HOLES["US"])
    edge = rng.choice([e for e in (0.38, 0.5, 0.62, 0.75) if e >= radius + hole / 2 + 0.06])
    bore = rng.choice(bores(BORES["US"], length, height, edge, hole, 0.12))
    thickness = rng.choice((0.25, 0.375, 0.5, 0.625, 0.75))
    part: Part = {
        "convention": "US",
        "length": length,
        "height": height,
        "thickness": thickness,
        "radius": radius,
        "hole": hole,
        "edge": edge,
        "bore": bore,
        "texts": {},
        "frames": {},
    }
    part["texts"] = {
        "length": inch(length, 2),
        "height": inch(height, 2),
        "thickness": f"{inch(thickness, 3)} ±{inch(rng.choice((0.002, 0.005, 0.01)), 3)}",
        "edge": inch(edge, 3),
        "far x": inch(length - edge, 3),
        "far y": inch(height - edge, 3),
        "hole pattern": f"4X ⌀{inch(hole, 3)} THRU",
        "corner radius": f"4X R{inch(radius, 2)}",
        "bore": f"⌀{inch(bore, 4)} ±{inch(rng.choice((0.0005, 0.001)), 4)}",
    }
    part["frames"] = {
        "Flatness": [inch(rng.choice((0.001, 0.002, 0.003)), 3)],
        "Perpendicularity": [f"⌀{inch(rng.choice((0.001, 0.002)), 3)}", "A"],
        "Position": [f"⌀{inch(rng.choice((0.005, 0.01, 0.014)), 3)}", "A", "B", "C"],
    }
    return part


def bores(
    sizes: tuple[float, ...],
    length: float,
    height: float,
    edge: float,
    hole: float,
    clearance: float,
) -> list[float]:
    """Bore sizes that fit inside half the plate's height and clear the four holes."""
    reach = math.hypot(length / 2 - edge, height / 2 - edge)
    fits = [d for d in sizes if d <= height / 2 and d / 2 + hole / 2 + clearance <= reach]
    return fits or [sizes[0]]


def mm(value: float) -> str:
    """Millimetres as ISO drawings print them: no trailing zeros ("120", "6.6", "0.05")."""
    return f"{value:g}"


def inch(value: float, places: int) -> str:
    """Inches as ASME drawings print them: fixed places, no leading zero (".250", "6.00")."""
    text = f"{value:.{places}f}"
    return text[1:] if text.startswith("0.") else text


def title_values(rng: random.Random, convention: str) -> dict[str, str]:
    material, finishes = rng.choice(MATERIALS[convention])
    year, month, day = rng.randint(2019, 2025), rng.randint(1, 12), rng.randint(1, 28)
    letters = INITIALS
    values = {
        "title": rng.choice(TITLES),
        "revision": rng.choice("ABCDEFGH"),
        "material": material,
        "finish": rng.choice(finishes),
        "drawn": rng.choice(letters) + rng.choice(letters),
        "scale": "",
    }
    if convention == "UK":
        values.update(
            {
                "drawing number": f"DR-{rng.randint(10000, 99999)}",
                "owner": rng.choice(("SYNTHETIC SAMPLE LTD", "SYNTHETIC TEST WORKS")),
                "sheet": "1/1",
                "date": f"{year}-{month:02d}-{day:02d}",
                "approved": rng.choice(letters) + rng.choice(letters),
                "document type": rng.choice(("DETAIL DRAWING", "PART DRAWING")),
                "surface texture": rng.choice(("Ra 3.2", "Ra 1.6", "Ra 0.8")),
                "general tolerance": f"ISO 2768-{rng.choice('mf')}",
                "units": "DIMENSIONS IN MILLIMETRES",
                "projection": "FIRST ANGLE PROJECTION",
            }
        )
    else:
        values.update(
            {
                "drawing number": str(rng.randint(1000000, 9999999)),
                "owner": rng.choice(("SYNTHETIC SAMPLE INC", "SYNTHETIC TEST WORKS")),
                "size": "B",
                "sheet": "1 OF 1",
                "date": f"{month:02d}/{day:02d}/{year}",
                "checked": rng.choice(letters) + rng.choice(letters),
                "surface texture": rng.choice(("Ra 125 µin", "Ra 63 µin", "Ra 32 µin")),
                "units": "DIMENSIONS ARE IN INCHES",
                "tolerance .XX": f".XX ±{inch(rng.choice((0.01, 0.02, 0.03)), 2)}",
                "tolerance .XXX": f".XXX ±{inch(rng.choice((0.005, 0.01)), 3)}",
                "tolerance angles": f"ANGLES ±{rng.choice(('0.5', '1'))}°",
                "projection": "THIRD ANGLE PROJECTION",
            }
        )
    return values


def notes_for(rng: random.Random, convention: str) -> list[str]:
    pools = NOTES[convention]
    count = rng.randint(3, min(5, len(pools)))
    chosen = sorted(rng.sample(range(len(pools)), count))
    return [rng.choice(pools[i]) for i in chosen]


# ---- title block and notes ---------------------------------------------------------------


def block_places(convention: str, layout: str) -> list[tuple[list[Row], float, float]]:
    """Where the title block and its side block go: (rows, left, top) for each. Both sit on
    the frame's bottom right; layout A stacks the side block on top, layout B puts it left."""
    _, bottom, right, _ = frame_box(CONVENTIONS[convention])
    main, side = BLOCKS[(convention, layout)]
    main_width = max(sum(w for _, w, _ in cells) for _, cells in main) * MM
    main_height = sum(h for h, _ in main) * MM
    side_width = max(sum(w for _, w, _ in cells) for _, cells in side) * MM
    side_height = sum(h for h, _ in side) * MM
    places = [(main, right - main_width, bottom + main_height)]
    if layout == "A":
        places.append((side, right - side_width, bottom + main_height + side_height))
    else:
        places.append((side, right - main_width - side_width, bottom + side_height))
    return places


def draw_rows(
    sheet: Sheet, rows: list[Row], left: float, top: float, values: dict[str, str], beside: bool
) -> None:
    conv = CONVENTIONS[sheet["convention"]]
    y_top = top
    for height, cells in rows:
        y_bottom = y_top - height * MM
        x = left
        for field, width, label in cells:
            box = (x, y_bottom, x + width * MM, y_top)
            sheet["marks"].append(rectangle(box, THIN))
            add_cell(sheet, conv, box, field, label, values, beside)
            x += width * MM
        y_top = y_bottom


def add_cell(
    sheet: Sheet,
    conv: Convention,
    box: Box,
    field: str,
    label: str,
    values: dict[str, str],
    beside: bool,
) -> None:
    left, bottom, _, top = box
    size = conv["big"] if field == "drawing number" else conv["text"]
    value_x = left + 1.5 * MM
    if beside:
        middle = (bottom + top) / 2
        if label:
            sheet["labels"].append(
                run(label, left + 1 * MM, middle, conv["label"], "left", "center")
            )
            value_x = left + 1 * MM + text_width(label, conv["label"]) + 2 * MM
        value_run = run(values.get(field, ""), value_x, middle, size, "left", "center")
    else:
        if label:
            sheet["labels"].append(
                run(label, left + 1 * MM, top - 1 * MM, conv["label"], "left", "top")
            )
        value_run = run(values.get(field, ""), value_x, bottom + 1.5 * MM, size, "left", "bottom")
    if field:
        sheet["items"].append(
            {
                "kind": "title block",
                "field": field,
                "printed": value_run["text"],
                "runs": [value_run],
                "frames": [],
            }
        )


def add_notes(sheet: Sheet, notes: list[str], band_top: float, block_left: float) -> None:
    """Numbered notes at the bottom left, wrapped to the space left of the title block."""
    conv = CONVENTIONS[sheet["convention"]]
    left, _, _, _ = frame_box(conv)
    size = conv["text"]
    x = left + 5 * MM
    y = band_top - 2 * MM
    sheet["labels"].append(run("NOTES:", x, y, size, "left", "top"))
    y -= 2 * size
    columns = int((block_left - 10 * MM - x - 7 * MM) / (0.68 * size))
    for number, note in enumerate(notes, start=1):
        sheet["labels"].append(run(f"{number}.", x, y, size, "left", "top"))
        lines = textwrap.wrap(note, columns)
        sheet["items"].append(note_item("general note", lines, x + 7 * MM, y, size, "top"))
        y -= 1.5 * size * len(lines) + 0.5 * size


# ---- views and dimensions -----------------------------------------------------------------


def choose_scale(
    part: Part,
    conv: Convention,
    area: Box,
    scales: tuple[tuple[float, str], ...] = SCALES,
) -> tuple[float, str]:
    """The largest scale at which both views and their dimensions fit in `area`, else the
    smallest scale."""
    for factor, name in scales:
        if fits(part, conv, area, factor):
            return factor, name
    return scales[-1]


def fits(part: Part, conv: Convention, area: Box, factor: float) -> bool:
    """Whether both views and their dimensions fit in `area` at this scale: they take the part's
    size plus 155 mm across and 58 mm up."""
    across = (part["length"] + part["thickness"]) * factor * conv["unit"] + 155 * MM
    up = part["height"] * factor * conv["unit"] + 58 * MM
    return across <= area[2] - area[0] and up <= area[3] - area[1]


def add_views(sheet: Sheet, part: Part, area: Box, scale: float) -> None:
    """Front view and side view, centred in `area`."""
    conv = CONVENTIONS[sheet["convention"]]
    x0, y0, unit = view_origin(part, conv, area, scale)
    add_front_view(sheet, part, unit, x0, y0)
    add_side_view(sheet, part, unit, x0, y0)


def view_origin(
    part: Part, conv: Convention, area: Box, scale: float
) -> tuple[float, float, float]:
    """Where the front view's bottom left corner lies, and points per drawing unit."""
    width = area[2] - area[0]
    height = area[3] - area[1]
    unit = scale * conv["unit"]
    length, plate_height = part["length"] * unit, part["height"] * unit
    across = length + part["thickness"] * unit + 155 * MM
    up = plate_height + 58 * MM
    # The assembly's left edge lies 80 mm plus the side view left of the front view (UK) or
    # 30 mm left of it (US); its bottom lies 30 mm below.
    lead = 80 * MM + part["thickness"] * unit if part["convention"] == "UK" else 30 * MM
    x0 = area[0] + (width - across) / 2 + lead
    y0 = area[1] + (height - up) / 2 + 30 * MM
    return x0, y0, unit


def add_front_view(sheet: Sheet, part: Part, unit: float, x0: float, y0: float) -> None:
    conv = CONVENTIONS[sheet["convention"]]
    size = conv["text"]
    aligned = part["convention"] == "UK"
    length, height = part["length"] * unit, part["height"] * unit
    r, e = part["radius"] * unit, part["edge"] * unit
    hole, bore = part["hole"] * unit / 2, part["bore"] * unit / 2
    outline = (
        arc(x0 + length - r, y0 + r, r, -90, 0)
        + arc(x0 + length - r, y0 + height - r, r, 0, 90)
        + arc(x0 + r, y0 + height - r, r, 90, 180)
        + arc(x0 + r, y0 + r, r, 180, 270)
    )
    sheet["marks"].append(polyline(outline + [outline[0]], THICK))
    centres = [
        (x0 + e, y0 + e),
        (x0 + length - e, y0 + e),
        (x0 + e, y0 + height - e),
        (x0 + length - e, y0 + height - e),
    ]
    for cx, cy in centres:
        sheet["marks"].append(polyline(arc(cx, cy, hole, 0, 360, 48), THICK))
        add_centre_lines(sheet, cx, cy, hole)
    middle = (x0 + length / 2, y0 + height / 2)
    sheet["marks"].append(polyline(arc(middle[0], middle[1], bore, 0, 360, 72), THICK))
    add_centre_lines(sheet, middle[0], middle[1], bore)
    texts = part["texts"]
    horizontal(sheet, x0, x0 + length, y0, y0 - 18 * MM, texts["length"], "length", size, aligned)
    vertical(sheet, y0, y0 + height, x0, x0 - 18 * MM, texts["height"], "height", size, aligned)
    top = y0 + height
    horizontal(
        sheet,
        x0,
        x0 + e,
        top,
        top + 8 * MM,
        texts["edge"],
        "hole offset x",
        size,
        aligned,
        basic=True,
    )
    horizontal(
        sheet,
        x0,
        x0 + length - e,
        top,
        top + 16 * MM,
        texts["far x"],
        "hole spacing x",
        size,
        aligned,
        basic=True,
    )
    right = x0 + length
    vertical(
        sheet,
        y0,
        y0 + e,
        right,
        right + 8 * MM,
        texts["edge"],
        "hole offset y",
        size,
        aligned,
        basic=True,
    )
    vertical(
        sheet,
        y0,
        y0 + height - e,
        right,
        right + 16 * MM,
        texts["far y"],
        "hole spacing y",
        size,
        aligned,
        basic=True,
    )
    hole_at = (centres[3][0] + hole * 0.7071, centres[3][1] + hole * 0.7071)
    callout(
        sheet,
        hole_at,
        (right + 22 * MM, top + 14 * MM),
        texts["hole pattern"],
        "hole pattern",
        "Position",
        part["frames"]["Position"],
        size,
    )
    end = (right + 22 * MM, y0 - 6 * MM)
    angle = math.atan2(end[1] - middle[1], end[0] - middle[0])
    bore_at = (middle[0] + bore * math.cos(angle), middle[1] + bore * math.sin(angle))
    callout(
        sheet,
        bore_at,
        end,
        texts["bore"],
        "bore",
        "Perpendicularity",
        part["frames"]["Perpendicularity"],
        size,
    )
    corner = (x0 + r - r * 0.7071, top - r + r * 0.7071)
    radius_end = (x0 - 8 * MM, top + 10 * MM)
    sheet["marks"].append(polyline([corner, radius_end, (radius_end[0] - 2 * MM, radius_end[1])]))
    sheet["marks"].append(arrow(corner, radius_end))
    sheet["items"].append(
        single(
            "dimension",
            "corner radius",
            texts["corner radius"],
            radius_end[0] - 3 * MM,
            radius_end[1],
            size,
            "right",
        )
    )
    datum(sheet, "B", (x0 + 0.7 * length, y0), (0, -1), size)
    datum(sheet, "C", (x0, y0 + 0.7 * height), (-1, 0), size)


def add_side_view(sheet: Sheet, part: Part, unit: float, x0: float, y0: float) -> None:
    """The view from the right: left of the front view in first-angle projection (UK), right
    of it in third-angle projection (US)."""
    conv = CONVENTIONS[sheet["convention"]]
    size = conv["text"]
    aligned = part["convention"] == "UK"
    length, height = part["length"] * unit, part["height"] * unit
    t, e = part["thickness"] * unit, part["edge"] * unit
    if part["convention"] == "UK":
        sx = x0 - 30 * MM - t
        outer, side = sx, -1
    else:
        sx = x0 + length + 75 * MM
        outer, side = sx + t, 1
    sheet["marks"].append(rectangle((sx, y0, sx + t, y0 + height), THICK))
    for cy, diameter in (
        (y0 + e, part["hole"]),
        (y0 + height - e, part["hole"]),
        (y0 + height / 2, part["bore"]),
    ):
        half = diameter * unit / 2
        for y in (cy - half, cy + half):
            sheet["marks"].append(polyline([(sx, y), (sx + t, y)], THIN, "hidden"))
        sheet["marks"].append(polyline([(sx - 2 * MM, cy), (sx + t + 2 * MM, cy)], THIN, "centre"))
    horizontal(
        sheet, sx, sx + t, y0, y0 - 18 * MM, part["texts"]["thickness"], "thickness", size, aligned
    )
    datum_y = y0 + 0.7 * height
    datum(sheet, "A", (outer, datum_y), (side, 0), size)
    cells = part["frames"]["Flatness"]
    frame_width = frame_size(cells, size)[0]
    frame_top = datum_y - 2 * size
    frame_left = outer - 4 * MM - frame_width if side < 0 else outer + 4 * MM
    item = frame(sheet, "Flatness", cells, frame_left, frame_top, size)
    near = item["frames"][0][2] if side < 0 else item["frames"][0][0]
    middle = frame_top - size
    sheet["marks"].append(polyline([(near, middle), (outer, middle)]))
    sheet["marks"].append(arrow((outer, middle), (near, middle)))


# ---- production layouts C and D ------------------------------------------------------------


class Production(TypedDict):
    """What a production layout adds, its wording and where it goes. Layout C's is below;
    layout D's is held out, at the end of this module."""

    base: str  # the title-block layout reused, "A" or "B"
    revisions_at: str  # "top right" or "above title block"
    notices_at: str  # "above title block" or "top right"
    application_at: str  # "beside title block" or "above title block"
    strip: str  # the drawing area's side that holds the detail view, "left" or "right"
    corner: str  # the front view's corner the detail view enlarges, "bottom left" or "bottom right"
    flagged: str  # the field of the callout the flag marks, "bore" or "hole pattern"
    process_first: bool  # process notes listed before the general notes
    notes_heading: str
    revision_title: dict[str, str]
    revision_columns: dict[str, tuple[tuple[str, int], ...]]  # heading, width in mm
    first_revision: str
    revision_changes: tuple[str, ...]  # may name {bore_was}, {hole_was} and {note}
    proprietary: dict[str, tuple[str, ...]]  # may name {owner} and {year}
    # US sheets' sets of notices, each of "proprietary", "statement", "export" and "legend"
    us_notices: tuple[tuple[str, ...], ...]
    legends: tuple[tuple[str, ...], ...]  # paragraphs naming {contract}, {owner}, {address}, ...
    used_on: tuple[str, ...]
    detail_letters: str
    detail_label: dict[str, tuple[str, ...]]  # lines naming {letter} and {scale}
    scale_format: str
    cross_references: tuple[str, ...]  # naming {letter}
    flag_notes: tuple[tuple[str, tuple[str, ...]], ...]  # text, topics
    material_note: dict[str, str]  # naming {material} and {spec}
    # By convention: each note's text, topics, and whether it needs a finish other than NONE
    process_notes: dict[str, tuple[tuple[str, tuple[str, ...], bool], ...]]


class Places(TypedDict):
    revisions: tuple[float, float]  # top left
    application: tuple[float, float]  # bottom left
    notices: tuple[float, float]  # top left of the first notice
    notice_lines: list[list[str]]
    notes: tuple[float, float]  # left of the note numbers, top of the notes
    note_columns: int
    area: Box  # the drawing area: the views and the detail view


# A note in the list: text, field and topics.
Listed = tuple[str, str, list[str]]

# Smaller scales than layouts A and B use, as the extra text leaves less room for the views:
# ISO 5455 reduces to 1:5, US drawings to quarter scale.
PRODUCTION_SCALES = {
    "UK": ((2.0, "2:1"), (1.0, "1:1"), (0.5, "1:2"), (0.2, "1:5")),
    "US": ((2.0, "2:1"), (1.0, "1:1"), (0.5, "1:2"), (0.25, "1:4")),
}
# Enlargements for detail views, largest first: ISO 5455's, and those common on US drawings.
DETAIL_SCALES = {"UK": (10, 5, 2), "US": (10, 5, 4, 2)}
DETAIL_BOX = 50 * MM  # the largest side of the enlarged corner on the sheet
STRIP = 60 * MM  # the width of the drawing area the detail view takes
NOTICE_WIDTH = 200 * MM  # notices set in the drawing field
NOTICE_GAP = 2.5  # ems between notices, more than a paragraph break, so each reads apart
APPLICATION = ((30, "NEXT ASSY"), (45, "USED ON"))  # MIL-STD-100G figure 200-1a
APPLICATION_WIDTH = 75 * MM
APPLICATION_HEIGHT = 15 * MM
# Fixed legal wording, the same in both layouts.
STATEMENT_A = "DISTRIBUTION STATEMENT A. APPROVED FOR PUBLIC RELEASE; DISTRIBUTION IS UNLIMITED."
EXPORT_WARNING = (
    "WARNING - THIS DOCUMENT CONTAINS TECHNICAL DATA WHOSE EXPORT IS RESTRICTED BY THE ARMS "
    "EXPORT CONTROL ACT (TITLE 22, USC, SECTION 2751 ET SEQ.) OR EXECUTIVE ORDER 12470. "
    "VIOLATIONS OF THESE EXPORT LAWS ARE SUBJECT TO SEVERE CRIMINAL PENALTIES."
)
REPRODUCTION = (
    "ANY REPRODUCTION OF TECHNICAL DATA OR PORTIONS THEREOF MARKED WITH THIS LEGEND MUST ALSO "
    "REPRODUCE THE MARKINGS."
)
MATERIAL_SPECS = {
    "UK": {
        "ALUMINIUM ALLOY 6082-T6": "BS EN 573-3",
        "ALUMINIUM ALLOY 5083-H111": "BS EN 573-3",
        "STAINLESS STEEL 316L": "BS EN 10088-2",
        "MILD STEEL S275JR": "BS EN 10025-2",
        "BRASS CZ121": "BS EN 12164",
    },
    "US": {
        "ALUMINUM 6061-T6": "AMS 4027",
        "ALUMINUM 7075-T651": "ASTM B209",
        "STAINLESS STEEL 303": "ASTM A582",
        "STEEL 1018": "ASTM A108",
        "BRASS C360": "ASTM B16",
    },
}
# Topics of title-block values, by field, and of general notes, by text (the rubric in the
# structuring decision: material, finish, heat treatment, inspection; none means other). A
# finish cell is about the finish even when it reads NONE; a note that dimensions apply after
# finish names finish as a step.
TITLE_TOPICS = {"material": ("material",), "finish": ("finish",), "surface texture": ("finish",)}
GENERAL_NOTE_TOPICS = {
    "DIMENSIONS APPLY AFTER FINISH.": ("finish",),
    "DIMENSIONS APPLY BEFORE FINISH.": ("finish",),
}

LAYOUT_C: Production = {
    "base": "A",
    "revisions_at": "top right",
    "notices_at": "above title block",
    "application_at": "beside title block",
    "strip": "right",
    "corner": "bottom left",
    "flagged": "bore",
    "process_first": True,
    "notes_heading": "NOTES:",
    "revision_title": {"UK": "REVISIONS", "US": "REVISIONS"},
    "revision_columns": {
        "UK": (("REV", 12), ("DESCRIPTION", 90), ("DATE", 30), ("APPD", 20)),
        "US": (("LTR", 12), ("DESCRIPTION", 90), ("DATE", 28), ("APPROVED", 22)),
    },
    "first_revision": "INITIAL RELEASE",
    "revision_changes": (
        "BORE WAS {bore_was}",
        "HOLES WERE {hole_was}",
        "ADDED NOTE {note}",
        "FINISH CHANGED",
        "REDRAWN, NO CHANGE TO PART",
    ),
    "proprietary": {
        "UK": (
            "THIS DRAWING IS THE PROPERTY OF {owner}. IT MUST NOT BE COPIED OR DISCLOSED "
            "WITHOUT WRITTEN PERMISSION.",
            "COPYRIGHT {owner} {year}. CONFIDENTIAL: NOT TO BE DISCLOSED TO THIRD PARTIES.",
        ),
        "US": (
            "PROPRIETARY: THE INFORMATION ON THIS DRAWING IS THE PROPERTY OF {owner} AND IS "
            "FURNISHED IN CONFIDENCE.",
            "THIS DRAWING CONTAINS PROPRIETARY INFORMATION OF {owner}. DO NOT REPRODUCE OR "
            "DISCLOSE WITHOUT WRITTEN CONSENT.",
        ),
    },
    "us_notices": (("statement",), ("proprietary", "export"), ("legend",)),
    "legends": (
        (
            "GOVERNMENT PURPOSE RIGHTS",
            "CONTRACT NUMBER {contract}",
            "CONTRACTOR NAME {owner}",
            "CONTRACTOR ADDRESS {address}",
            "EXPIRATION DATE {expiry}",
            "NO RESTRICTIONS APPLY AFTER THE EXPIRATION DATE SHOWN ABOVE. " + REPRODUCTION,
        ),
    ),
    "used_on": ("TEST STAND 40", "SAMPLE PUMP 12", "BENCH RIG 7"),
    "detail_letters": "DE",
    "detail_label": {"UK": ("{letter} ({scale})",), "US": ("DETAIL {letter}", "SCALE {scale}")},
    "scale_format": "{}:1",
    "cross_references": ("SEE DETAIL {letter}",),
    "flag_notes": (
        ("100% INSPECT THIS FEATURE.", ("inspection",)),
        ("NO EDGE BREAK ON THIS FEATURE.", ()),
    ),
    "material_note": {
        "UK": "MATERIAL: {material} TO {spec}.",
        "US": "MATERIAL: {material} PER {spec}.",
    },
    "process_notes": {
        "UK": (
            ("STRESS RELIEVE AFTER ROUGH MACHINING.", ("heat treatment",), False),
            ("MASK BORE DURING FINISHING.", ("finish",), True),
            ("SUPPLY MATERIAL CERTIFICATE TO BS EN 10204 TYPE 3.1.", ("inspection",), False),
            ("FIRST ARTICLE INSPECTION REPORT REQUIRED.", ("inspection",), False),
            ("APPLY FINISH AFTER STRESS RELIEVING.", ("finish", "heat treatment"), True),
        ),
        "US": (
            ("STRESS RELIEVE BEFORE FINISH MACHINING.", ("heat treatment",), False),
            ("MASK BORE; NO FINISH PERMITTED IN BORE.", ("finish",), True),
            ("FIRST ARTICLE INSPECTION PER AS9102.", ("inspection",), False),
            ("CERTIFICATE OF CONFORMANCE REQUIRED WITH EACH SHIPMENT.", ("inspection",), False),
            ("APPLY FINISH AFTER STRESS RELIEF.", ("finish", "heat treatment"), True),
        ),
    },
}


def production(layout: str) -> Production:
    return LAYOUT_C if layout == "C" else LAYOUT_D


def production_sheet(seed: int, layout: str) -> Sheet:
    """A sheet in layout C or D: part, views, title block and general notes drawn as in layout
    A (for C) or B (for D), then the text production drawings carry."""
    spec = production(layout)
    rng = random.Random(seed)
    convention = "UK" if seed % 2 == 0 else "US"
    conv = CONVENTIONS[convention]
    part = draw_part(rng, convention)
    values = title_values(rng, convention)
    notes = listed_notes(rng, spec, convention, values, notes_for(rng, convention))
    revisions = revision_rows(rng, spec, convention, part, values, len(notes))
    notices = notices_for(rng, spec, convention, values)
    application = []
    if convention == "US":
        application = [str(rng.randint(1000000, 9999999)), rng.choice(spec["used_on"])]
    letter = rng.choice(spec["detail_letters"])
    cross_reference = rng.choice(spec["cross_references"]).format(letter=letter)
    places = production_places(spec, convention, len(revisions), notices, notes, bool(application))
    views, strip = split_area(places["area"], spec["strip"])
    scale, values["scale"] = choose_scale(part, conv, views, PRODUCTION_SCALES[convention])
    if not fits(part, conv, views, scale):
        raise ValueError(f"s{seed:04d}: the views do not fit the drawing area")
    sheet = blank_sheet(seed, layout, convention, values["scale"])
    sheet["items"][0]["topics"] = []
    for rows, left_x, top_y in block_places(convention, spec["base"]):
        draw_rows(sheet, rows, left_x, top_y, values, spec["base"] == "B")
    for item in sheet["items"]:
        if item["kind"] == "title block":
            item["topics"] = list(TITLE_TOPICS.get(item["field"], ()))
    add_revision_block(sheet, spec, revisions, places["revisions"])
    if application:
        add_application_block(sheet, application, places["application"])
    add_notices(sheet, places["notice_lines"], places["notices"])
    flag = add_listed_notes(
        sheet, spec["notes_heading"], notes, places["notes"], places["note_columns"]
    )
    add_views(sheet, part, views, scale)
    origin = view_origin(part, conv, views, scale)
    corner = add_detail(sheet, part, spec, letter, scale, origin, strip)
    ha = "left" if spec["corner"] == "bottom left" else "right"
    # Below the views' dimensions, in the 30 mm the views keep under the front view.
    y = origin[1] - 25 * MM
    sheet["items"].append(
        single("sheet text", "cross-reference", cross_reference, corner, y, conv["text"], ha)
    )
    flag_feature(sheet, spec["flagged"], flag)
    return sheet


def listed_notes(
    rng: random.Random,
    spec: Production,
    convention: str,
    values: dict[str, str],
    general: list[str],
) -> list[Listed]:
    """The notes list: a material note, one or two more process notes suiting the finish, the
    general notes, and a flag note placed anywhere after the first note."""
    material = values["material"]
    template = spec["material_note"][convention]
    text = template.format(material=material, spec=MATERIAL_SPECS[convention][material])
    process: list[Listed] = [(text, "general note", ["material"])]
    choices: list[Listed] = []
    for note, topics, needs_finish in spec["process_notes"][convention]:
        if values["finish"] != "NONE" or not needs_finish:
            choices.append((note, "general note", list(topics)))
    process.extend(rng.sample(choices, rng.randint(1, 2)))
    plain: list[Listed] = []
    for note in general:
        plain.append((note, "general note", list(GENERAL_NOTE_TOPICS.get(note, ()))))
    listed = process + plain if spec["process_first"] else plain + process
    note, topics = rng.choice(spec["flag_notes"])
    listed.insert(rng.randint(1, len(listed)), (note, "flag note", list(topics)))
    return listed


def parse_date(text: str, convention: str) -> date:
    if convention == "UK":
        return date.fromisoformat(text)
    month, day, year = text.split("/")
    return date(int(year), int(month), int(day))


def format_date(when: date, convention: str) -> str:
    if convention == "UK":
        return when.isoformat()
    return f"{when.month:02d}/{when.day:02d}/{when.year}"


def revision_rows(
    rng: random.Random,
    spec: Production,
    convention: str,
    part: Part,
    values: dict[str, str],
    note_count: int,
) -> list[tuple[str, str, str, str]]:
    """The revision block's rows: letter, description, date and approver for up to the last
    three revisions, ending at the title block's revision; revision A is dated with the title
    block, each later one 7 to 45 days after the one before."""
    letters = "ABCDEFGH"
    current = letters.index(values["revision"])
    when = parse_date(values["date"], convention)
    dates = [when]
    for _ in range(current):
        when += timedelta(days=rng.randint(7, 45))
        dates.append(when)
    shown = list(range(max(0, current - 2), current + 1))
    changes = rng.sample(spec["revision_changes"], len(shown))
    bore = rng.choice([size for size in BORES[convention] if size != part["bore"]])
    hole = rng.choice([size for size in HOLES[convention] if size != part["hole"]])
    if convention == "UK":
        was = {"bore_was": f"⌀{mm(bore)}", "hole_was": f"⌀{mm(hole)}"}
    else:
        was = {"bore_was": f"⌀{inch(bore, 4)}", "hole_was": f"⌀{inch(hole, 3)}"}
    note = str(rng.randint(1, note_count))
    rows = []
    for change, index in zip(changes, shown, strict=True):
        if index == 0:
            text = spec["first_revision"]
        else:
            text = change.format(note=note, **was)
        approver = rng.choice(INITIALS) + rng.choice(INITIALS)
        rows.append((letters[index], text, format_date(dates[index], convention), approver))
    return rows


def notices_for(
    rng: random.Random, spec: Production, convention: str, values: dict[str, str]
) -> list[tuple[str, ...]]:
    """Each notice as its paragraphs: UK sheets carry a proprietary notice; US sheets one of the
    layout's sets of notices. Only Distribution Statement A's wording was read at a source, and
    it releases the drawing to the public, so a sheet restricted by the export warning or a
    rights legend carries no distribution statement."""
    when = parse_date(values["date"], convention)
    owner = values["owner"]
    template = rng.choice(spec["proprietary"][convention])
    proprietary = (template.format(owner=owner, year=when.year),)
    if convention == "UK":
        return [proprietary]
    notices: list[tuple[str, ...]] = []
    for name in rng.choice(spec["us_notices"]):
        if name == "proprietary":
            notices.append(proprietary)
        elif name == "statement":
            notices.append((STATEMENT_A,))
        elif name == "export":
            notices.append((EXPORT_WARNING,))
        else:
            fill = {
                "owner": owner,
                "contract": f"SYN-{when.year % 100:02d}-C-{rng.randint(1000, 9999)}",
                "address": f"{rng.randint(10, 99)} SYNTHETIC WAY, SAMPLETOWN",
                "expiry": format_date(when.replace(year=when.year + 5), convention),
                "license": f"SYN-L-{rng.randint(100, 999)}",
            }
            legend = rng.choice(spec["legends"])
            notices.append(tuple(paragraph.format(**fill) for paragraph in legend))
    return notices


def wrapped(paragraphs: tuple[str, ...], columns: int) -> list[str]:
    lines = []
    for paragraph in paragraphs:
        lines.extend(textwrap.wrap(paragraph, columns))
    return lines


def notices_height(blocks: list[list[str]], size: float) -> float:
    height = NOTICE_GAP * size * (len(blocks) - 1)
    for lines in blocks:
        height += 1.5 * size * (len(lines) - 1) + size
    return height


def notes_height(notes: list[Listed], columns: int, size: float) -> float:
    """How far the notes list reaches below its top, as `add_listed_notes` sets it."""
    height = 2 * MM + 2 * size
    for text, _, _ in notes:
        height += 1.5 * size * len(textwrap.wrap(text, columns)) + 0.5 * size
    return height


def production_places(
    spec: Production,
    convention: str,
    revision_count: int,
    notices: list[tuple[str, ...]],
    notes: list[Listed],
    application: bool,
) -> Places:
    """Where each block goes. Blocks above the title block stack on it; blocks at the top right
    lower the drawing area's top. The notes list, bottom left, rises as far as it needs. The
    two combinations used are layout C's and layout D's."""
    conv = CONVENTIONS[convention]
    left, bottom, right, top = frame_box(conv)
    blocks = block_places(convention, spec["base"])
    main_left = blocks[0][1]
    stack_left = min(left_x for _, left_x, _ in blocks)
    stack_top = max(top_y for _, _, top_y in blocks)
    above = stack_top  # the top of what stands on the title block
    upper = top - 12 * MM  # the drawing area's top
    lefts = [stack_left]
    columns = spec["revision_columns"][convention]
    revision_width = sum(width for _, width in columns) * MM
    revision_height = (12 + 8 * revision_count) * MM
    revision_left = right - revision_width
    if spec["revisions_at"] == "top right":
        revisions = (revision_left, top)
        upper = min(upper, top - revision_height - 6 * MM)
    else:
        revisions = (revision_left, above + revision_height)
        above += revision_height
        lefts.append(revision_left)
    if spec["application_at"] == "beside title block":
        application_place = (main_left - APPLICATION_WIDTH, bottom)
    else:
        beside = revision_left if spec["revisions_at"] == "above title block" else right
        application_place = (beside - APPLICATION_WIDTH, stack_top)
    band_top = above
    if application:
        lefts.append(application_place[0])
        band_top = max(band_top, application_place[1] + APPLICATION_HEIGHT)
    size = conv["text"]
    if spec["notices_at"] == "above title block":
        notice_left, width = stack_left, right - stack_left
    else:
        notice_left, width = right - 4 * MM - NOTICE_WIDTH, NOTICE_WIDTH
    notice_lines = [wrapped(paragraphs, int(width / (0.68 * size))) for paragraphs in notices]
    height = notices_height(notice_lines, size)
    if spec["notices_at"] == "above title block":
        notice_top = above + 4 * MM + height
        band_top = max(band_top, notice_top)
    else:
        notice_top = top - 4 * MM
        upper = min(upper, notice_top - height - 6 * MM)
    x = left + 5 * MM
    note_columns = int((min(lefts) - 10 * MM - x - 7 * MM) / (0.68 * conv["text"]))
    notes_top = max(band_top, bottom + 3 * MM + notes_height(notes, note_columns, conv["text"]))
    return {
        "revisions": revisions,
        "application": application_place,
        "notices": (notice_left, notice_top),
        "notice_lines": notice_lines,
        "notes": (x, notes_top),
        "note_columns": note_columns,
        "area": (left + 5 * MM, notes_top + 8 * MM, right - 5 * MM, upper),
    }


def split_area(area: Box, side: str) -> tuple[Box, Box]:
    """The views' part of the drawing area and the strip on `side` for the detail view."""
    left, bottom, right, top = area
    if side == "right":
        return (left, bottom, right - STRIP, top), (right - STRIP, bottom, right, top)
    return (left + STRIP, bottom, right, top), (left, bottom, left + STRIP, top)


def add_revision_block(
    sheet: Sheet,
    spec: Production,
    rows: list[tuple[str, str, str, str]],
    place: tuple[float, float],
) -> None:
    """A title row, a row of column headings, then one row per revision. Each row's description
    and approver are keyed; its letter and date are printed unkeyed, as note numbers are."""
    conv = CONVENTIONS[sheet["convention"]]
    columns = spec["revision_columns"][sheet["convention"]]
    left, top = place
    width = sum(w for _, w in columns) * MM
    sheet["marks"].append(rectangle((left, top - 6 * MM, left + width, top)))
    title = spec["revision_title"][sheet["convention"]]
    sheet["labels"].append(
        run(title, left + width / 2, top - 3 * MM, conv["label"], "center", "center")
    )
    y = top - 6 * MM
    x = left
    for heading, w in columns:
        sheet["marks"].append(rectangle((x, y - 6 * MM, x + w * MM, y)))
        sheet["labels"].append(
            run(heading, x + w * MM / 2, y - 3 * MM, conv["label"], "center", "center")
        )
        x += w * MM
    y -= 6 * MM
    for row in rows:
        x = left
        for column, ((_, w), text) in enumerate(zip(columns, row, strict=True)):
            sheet["marks"].append(rectangle((x, y - 8 * MM, x + w * MM, y)))
            middle = y - 4 * MM
            if column in (1, 3):
                sheet["items"].append(
                    single(
                        "sheet text", "revision history", text, x + 1.5 * MM, middle, conv["text"]
                    )
                )
            else:
                sheet["labels"].append(
                    run(text, x + 1.5 * MM, middle, conv["text"], "left", "center")
                )
            x += w * MM
        y -= 8 * MM


def add_application_block(sheet: Sheet, application: list[str], place: tuple[float, float]) -> None:
    """The application block: its heading, then the next assembly and what the part is used on."""
    conv = CONVENTIONS[sheet["convention"]]
    left, bottom = place
    heading = (left, bottom + 10 * MM, left + APPLICATION_WIDTH, bottom + APPLICATION_HEIGHT)
    sheet["marks"].append(rectangle(heading))
    middle = (heading[1] + heading[3]) / 2
    sheet["labels"].append(
        run("APPLICATION", left + APPLICATION_WIDTH / 2, middle, conv["label"], "center", "center")
    )
    x = left
    for (width, label), value in zip(APPLICATION, application, strict=True):
        sheet["marks"].append(rectangle((x, bottom, x + width * MM, bottom + 10 * MM)))
        sheet["labels"].append(
            run(label, x + 1 * MM, bottom + 9 * MM, conv["label"], "left", "top")
        )
        sheet["items"].append(
            single(
                "sheet text",
                "application",
                value,
                x + 1.5 * MM,
                bottom + 1.5 * MM,
                conv["text"],
                "left",
                "bottom",
            )
        )
        x += width * MM


def add_notices(sheet: Sheet, blocks: list[list[str]], place: tuple[float, float]) -> None:
    """Each notice as one item of lines in the text type, the notices NOTICE_GAP ems apart. Not
    in the smaller label type: at 6.5 pt the outlines and the characters of identical text
    disagreed beyond the stroke check's threshold, which was measured on 9 to 14 pt text."""
    size = CONVENTIONS[sheet["convention"]]["text"]
    x, y = place
    for lines in blocks:
        sheet["items"].append(lines_item("sheet text", "notice", lines, x, y, size, "top"))
        y -= 1.5 * size * (len(lines) - 1) + size + NOTICE_GAP * size


def add_listed_notes(
    sheet: Sheet,
    heading: str,
    notes: list[Listed],
    place: tuple[float, float],
    columns: int,
) -> int:
    """The notes list under its heading, each note numbered, the flag note's number in a
    triangle. Returns the flag note's number."""
    conv = CONVENTIONS[sheet["convention"]]
    size = conv["text"]
    x, top = place
    y = top - 2 * MM
    sheet["labels"].append(run(heading, x, y, size, "left", "top"))
    y -= 2 * size
    flagged = 0
    for number, (text, field, topics) in enumerate(notes, start=1):
        if field == "flag note":
            add_flag(sheet, number, x + 0.8 * size, y - 0.5 * size)
            flagged = number
        else:
            sheet["labels"].append(run(f"{number}.", x, y, size, "left", "top"))
        lines = textwrap.wrap(text, columns)
        item = note_item(field, lines, x + 7 * MM, y, size, "top")
        item["topics"] = topics
        sheet["items"].append(item)
        y -= 1.5 * size * len(lines) + 0.5 * size
    return flagged


def add_flag(sheet: Sheet, number: int, cx: float, cy: float) -> None:
    """A flag: the note's number, in the label type, inside a triangle centred on (cx, cy)."""
    conv = CONVENTIONS[sheet["convention"]]
    side = 1.6 * conv["text"]
    height = side * math.sqrt(3) / 2
    base = cy - height / 3
    corners = [(cx - side / 2, base), (cx + side / 2, base), (cx, base + height)]
    sheet["marks"].append(polyline(corners + [corners[0]]))
    sheet["labels"].append(
        run(str(number), cx, cy - 0.05 * side, conv["label"], "center", "center")
    )


def flag_feature(sheet: Sheet, field: str, number: int) -> None:
    """The flag at the feature: after the text of the callout keyed under `field`."""
    conv = CONVENTIONS[sheet["convention"]]
    item = next(i for i in sheet["items"] if i["field"] == field)
    text = item["runs"][0]
    side = 1.6 * conv["text"]
    cx = text["x"] + text_width(text["text"], text["size"]) + 3 * MM + side / 2
    add_flag(sheet, number, cx, text["y"])


def detail_scale(part: Part, convention: str, factor: float) -> tuple[int, float]:
    """The detail view's enlargement and the side, in drawing units, of the square of the corner
    it shows: the corner up to just short of its hole, at the largest enlargement over the
    sheet's scale that fits DETAIL_BOX; else less of the corner at the smallest enlargement."""
    conv = CONVENTIONS[convention]
    clear = 0.5 if convention == "UK" else 0.02
    side = part["edge"] - part["hole"] / 2 - clear
    for scale in DETAIL_SCALES[convention]:
        if scale > factor and side * scale * conv["unit"] <= DETAIL_BOX:
            return scale, side
    scale = min(s for s in DETAIL_SCALES[convention] if s > factor)
    return scale, DETAIL_BOX / (scale * conv["unit"])


def add_detail(
    sheet: Sheet,
    part: Part,
    spec: Production,
    letter: str,
    factor: float,
    origin: tuple[float, float, float],
    strip: Box,
) -> float:
    """The detail view: a circle round the front view's corner with the view's letter beside
    it, the corner enlarged near the top of `strip`, and the view's label under it. Returns the
    corner's x on the front view."""
    convention = sheet["convention"]
    conv = CONVENTIONS[convention]
    x0, y0, unit = origin
    scale, side = detail_scale(part, convention, factor)
    direction = 1 if spec["corner"] == "bottom left" else -1
    corner = x0 if direction == 1 else x0 + part["length"] * unit
    # The circle passes through the square's corners, so it meets the plate's edges where the
    # square does, and stays clear of the hole.
    cx = corner + direction * side * unit / 2
    cy = y0 + side * unit / 2
    radius = side * unit / math.sqrt(2)
    sheet["marks"].append(polyline(arc(cx, cy, radius, 0, 360, 48)))
    offset = (radius + 5 * MM) / math.sqrt(2)
    sheet["labels"].append(
        run(letter, cx - direction * offset, cy - offset, conv["text"], "center", "center")
    )
    enlarged = scale * conv["unit"]
    width = side * enlarged
    middle = (strip[0] + strip[2]) / 2
    ox = middle - direction * width / 2
    oy = strip[3] - 5 * MM - width
    r = part["radius"]
    end = 180 if direction == 1 else 360
    outline = [(direction * side, 0.0)] + arc(direction * r, r, r, 270, end) + [(0.0, side)]
    points = [(ox + px * enlarged, oy + py * enlarged) for px, py in outline]
    sheet["marks"].append(polyline(points, THICK))
    name = spec["scale_format"].format(scale)
    lines = [line.format(letter=letter, scale=name) for line in spec["detail_label"][convention]]
    sheet["items"].append(
        lines_item(
            "sheet text", "view label", lines, middle, oy - 5 * MM, conv["text"], "top", "center"
        )
    )
    return corner


# ---- layout E: drafting symbols drawn as lines -----------------------------------------------

# The fourteen characteristics in ISO 1101:2004 Table 1's order: symbol, name as keys write it,
# whether a frame needs datums (Table 1: none for form tolerances, either way for the profiles,
# needed otherwise; position, "yes or no" there, is drawn with datums) and the modifiers that may
# follow its tolerance value. Which modifier goes with which characteristic follows general
# drafting practice, unchecked against a standard.
SYMBOL_FRAMES: tuple[tuple[str, str, str, str], ...] = (
    ("⏤", "Straightness", "none", "F"),
    ("⏥", "Flatness", "none", "F"),
    ("○", "Circularity", "none", "F"),
    ("⌭", "Cylindricity", "none", "F"),
    ("⌒", "Profile of a Line", "either", "U"),
    ("⌓", "Profile of a Surface", "either", "U"),
    ("∥", "Parallelism", "needed", "MTP"),
    ("⟂", "Perpendicularity", "needed", "MTP"),
    ("∠", "Angularity", "needed", "MTP"),
    ("⌖", "Position", "needed", "MLP"),
    ("◎", "Concentricity", "needed", ""),
    ("⌯", "Symmetry", "needed", ""),
    ("↗", "Circular Runout", "needed", ""),
    ("⌰", "Total Runout", "needed", ""),
)
# How often a characteristic's tolerance zone is drawn as a diameter (⌀ before the value).
DIAMETER_ZONE = {"⏤": 0.3, "∥": 0.3, "⟂": 0.3, "∠": 0.3, "⌖": 0.8, "◎": 1.0}
STRIP_FRAMES = 8  # frames in the strip, taking the characteristics in turn by seed
TOLERANCES = {"UK": ("0.02", "0.05", "0.1", "0.2", "0.3"), "US": (".002", ".005", ".010", ".020")}


def symbol_sheet(seed: int) -> Sheet:
    """A sheet in layout E: layout A's title block, notes, part and views, and in a strip left of
    the views a column of frames and dimensions whose symbols, diameter signs and circled
    modifiers are drawn as lines in the sheet's own style, each symbol keyed with its box."""
    rng = random.Random(seed)
    convention = "UK" if seed % 2 == 0 else "US"
    conv = CONVENTIONS[convention]
    part = draw_part(rng, convention)
    values = title_values(rng, convention)
    notes = notes_for(rng, convention)
    style = symbol_style(rng)
    left, _, right, top = frame_box(conv)
    blocks = block_places(convention, "A")
    band_top = max(top_y for _, _, top_y in blocks)
    block_left = min(left_x for _, left_x, _ in blocks)
    area = (left + 5 * MM, band_top + 8 * MM, right - 5 * MM, top - 12 * MM)
    views, strip = split_area(area, "left")
    scale, values["scale"] = choose_scale(part, conv, views, PRODUCTION_SCALES[convention])
    if not fits(part, conv, views, scale):
        raise ValueError(f"s{seed:04d}: the views do not fit the drawing area")
    sheet = blank_sheet(seed, "E", convention, values["scale"])
    sheet["symbols"] = []
    for rows, left_x, top_y in blocks:
        draw_rows(sheet, rows, left_x, top_y, values, False)
    add_notes(sheet, notes, band_top, block_left)
    add_views(sheet, part, views, scale)
    key_view_symbols(sheet)
    add_symbol_strip(sheet, rng, style, strip)
    return sheet


# The characteristics layout A's views draw in their frames, in `drafting.symbol`'s style.
VIEW_SYMBOLS = {"Flatness": "⏥", "Perpendicularity": "⟂", "Position": "⌖"}


def key_view_symbols(sheet: Sheet) -> None:
    """Keys the symbols the views' frames draw as lines, so every symbol on the sheet is keyed."""
    for item in sheet["items"]:
        name = item["printed"].split(" ")[0]
        if item["kind"] != "tolerance" or name not in VIEW_SYMBOLS:
            continue
        left, bottom, _, top = item["frames"][0]
        height = top - bottom
        marks = symbol(name, left + height / 2, bottom + height / 2, height)
        sheet["symbols"].append({"character": VIEW_SYMBOLS[name], "box": marks_box(marks)})


def symbol_style(rng: random.Random) -> Style:
    return {
        "scale": rng.uniform(0.5, 0.8),
        "aspect": rng.uniform(0.85, 1.15),
        "slant": rng.uniform(60.0, 75.0),
        "opening": rng.uniform(30.0, 45.0),
        "ratio": rng.uniform(0.4, 0.6),
        "tilt": rng.uniform(45.0, 65.0),
        "width": rng.choice((0.3, 0.4, 0.5)),
        "head": rng.choice(("filled", "open")),
    }


def add_symbol_strip(sheet: Sheet, rng: random.Random, style: Style, strip: Box) -> None:
    """The strip's frames, then its dimensions, from the top down."""
    conv = CONVENTIONS[sheet["convention"]]
    size = conv["text"]
    x = strip[0] + 2 * MM
    y = strip[3] - 6 * MM
    first = sheet["seed"] * STRIP_FRAMES
    for k in range(STRIP_FRAMES):
        character, name, datum_rule, modifiers = SYMBOL_FRAMES[(first + k) % len(SYMBOL_FRAMES)]
        tolerance = tolerance_pieces(rng, sheet["convention"], character, modifiers)
        datums = datum_letters(rng, datum_rule)
        field = f"strip {name.lower()}"
        symbol_frame(sheet, character, name, field, tolerance, datums, (x, y), size, style)
        y -= 2 * size + 5 * MM
    for field, pieces in strip_dimensions(rng, sheet["convention"]):
        y -= 1.2 * size
        symbol_callout(sheet, field, pieces, x, y, size, style)
        y -= 1.0 * size
    if y < strip[1]:
        raise ValueError(f"{sheet['name']}: the symbol strip runs below the drawing area")


def tolerance_pieces(
    rng: random.Random, convention: str, character: str, modifiers: str
) -> list[Piece]:
    pieces: list[Piece] = []
    if rng.random() < DIAMETER_ZONE.get(character, 0.0):
        pieces.append(("symbol", "⌀"))
    pieces.append(("text", rng.choice(TOLERANCES[convention])))
    if modifiers and rng.random() < 0.5:
        letter = rng.choice(modifiers)
        pieces.append(("modifier", letter))
        if letter == "U":
            # ASME writes the unequally disposed zone's outward share after the circled U.
            pieces.append(("text", rng.choice(TOLERANCES[convention])))
    return pieces


def datum_letters(rng: random.Random, rule: str) -> list[str]:
    if rule == "none" or (rule == "either" and rng.random() < 0.5):
        return []
    return ["A", "B", "C"][: rng.randint(1, 3)]


def strip_dimensions(rng: random.Random, convention: str) -> list[tuple[str, list[Piece]]]:
    """A counterbored hole, a countersink, a square, a taper and a slope, each printed with its
    symbols drawn as lines. Sizes follow general practice, unchecked against a standard."""
    if convention == "UK":
        hole, bore, depth = rng.choice(
            (("6.6", "11", "6.4"), ("9", "15", "9"), ("5.5", "10", "5.4"))
        )
        sink, angle = rng.choice(("10", "12", "16")), "90°"
        square = rng.choice(("12", "16", "20", "25"))
    else:
        hole, bore, depth = rng.choice(((".266", ".438", ".250"), (".344", ".531", ".312")))
        sink, angle = rng.choice((".500", ".625", ".750")), "82°"
        square = rng.choice((".500", ".750", "1.000"))
    return [
        (
            "counterbore",
            [
                ("text", "2X" if convention == "US" else "2×"),
                ("space", ""),
                ("symbol", "⌀"),
                ("text", hole),
                ("space", ""),
                ("symbol", "⌴"),
                ("symbol", "⌀"),
                ("text", bore),
                ("space", ""),
                ("symbol", "↧"),
                ("text", depth),
            ],
        ),
        ("countersink", [("symbol", "⌵"), ("symbol", "⌀"), ("text", f"{sink} × {angle}")]),
        ("square", [("symbol", "□"), ("text", square)]),
        ("taper", [("symbol", "⌲"), ("text", rng.choice(("1:10", "1:20", "1:50")))]),
        ("slope", [("symbol", "⌳"), ("text", rng.choice(("1:20", "1:50", "1:100")))]),
    ]


# ---- the key -------------------------------------------------------------------------------


def key(sheet: Sheet, boxes: list[list[Box]], scan: dict[str, float]) -> dict[str, object]:
    """The answer key: each item with its box (its runs' measured boxes and its frames,
    joined) and its runs with their boxes; `boxes[i][j]` is item i's run j."""
    items = []
    for number, (item, run_boxes) in enumerate(zip(sheet["items"], boxes, strict=True), start=1):
        parts = list(run_boxes) + list(item["frames"])
        joined = (
            min(b[0] for b in parts),
            min(b[1] for b in parts),
            max(b[2] for b in parts),
            max(b[3] for b in parts),
        )
        entry: dict[str, object] = {
            "id": f"{sheet['name']}/{number}",
            "kind": item["kind"],
            "field": item["field"],
            "printed": item["printed"],
        }
        if "topics" in item:
            entry["topics"] = item["topics"]
        entry["box"] = [round(v, 2) for v in joined]
        entry["runs"] = [
            {"text": r["text"], "box": [round(v, 2) for v in b]}
            for r, b in zip(item["runs"], run_boxes, strict=True)
        ]
        items.append(entry)
    found: dict[str, object] = {
        "sheet": sheet["name"],
        "seed": sheet["seed"],
        "layout": sheet["layout"],
        "convention": sheet["convention"],
        "scale": sheet["scale"],
        "page": list(sheet["page"]),
        "scan": scan,
        "source": "SYNTHETIC: drawn by a seeded generator; not a real part or company.",
        "items": items,
    }
    if "symbols" in sheet:
        found["symbols"] = [
            {"character": s["character"], "box": [round(v, 2) for v in s["box"]]}
            for s in sheet["symbols"]
        ]
    return found


# ---- HELD OUT: layout D's wording and places. Do not read below this line while building a
# reader; layout D's sheets test a reader built on layout C. -----------------------------------

LAYOUT_D: Production = {
    "base": "B",
    "revisions_at": "above title block",
    "notices_at": "top right",
    "application_at": "above title block",
    "strip": "left",
    "corner": "bottom right",
    "flagged": "hole pattern",
    "process_first": False,
    "notes_heading": "GENERAL NOTES:",
    "revision_title": {"UK": "ISSUE RECORD", "US": "REVISION HISTORY"},
    "revision_columns": {
        "UK": (("ISSUE", 14), ("CHANGE", 88), ("DATE", 30), ("BY", 18)),
        "US": (("REV", 12), ("DESCRIPTION OF CHANGE", 92), ("DATE", 28), ("APPROVAL", 22)),
    },
    "first_revision": "FIRST ISSUE",
    "revision_changes": (
        "BORE CHANGED FROM {bore_was}",
        "HOLE SIZE AMENDED, WAS {hole_was}",
        "NOTE {note} REVISED",
        "MATERIAL AMENDED",
        "DRAWING REDRAWN",
    ),
    "proprietary": {
        "UK": (
            "CONFIDENTIAL - {owner}. THIS DRAWING IS LENT IN CONFIDENCE AND REMAINS OUR PROPERTY.",
            "{owner} RETAINS ALL RIGHTS IN THIS DRAWING. REPRODUCTION OR USE FOR ANY OTHER "
            "PURPOSE IS FORBIDDEN.",
        ),
        "US": (
            "{owner} PROPRIETARY. USE, DUPLICATION OR DISCLOSURE IS SUBJECT TO THE "
            "RESTRICTIONS ON THIS SHEET.",
            "COMPANY CONFIDENTIAL: THIS DRAWING MAY NOT BE RELEASED OUTSIDE {owner} WITHOUT "
            "APPROVAL.",
        ),
    },
    "us_notices": (("proprietary", "export"), ("legend", "export"), ("legend",)),
    "legends": (
        (
            "LIMITED RIGHTS",
            "CONTRACT NUMBER {contract}",
            "CONTRACTOR NAME {owner}",
            "CONTRACTOR ADDRESS {address}",
            REPRODUCTION,
        ),
        (
            "SPECIAL LICENSE RIGHTS",
            "THE GOVERNMENT'S RIGHTS TO USE, MODIFY, REPRODUCE, RELEASE, PERFORM, DISPLAY, OR "
            "DISCLOSE THESE DATA ARE RESTRICTED BY CONTRACT NO. {contract}, LICENSE NO. "
            "{license}. " + REPRODUCTION,
        ),
    ),
    "used_on": ("TRIAL FIXTURE 3", "DEMO ACTUATOR 9", "MOCK HOUSING 21"),
    "detail_letters": "FGH",
    "detail_label": {"UK": ("{letter} ({scale})",), "US": ("DETAIL {letter} SCALE {scale}",)},
    "scale_format": "{} : 1",
    "cross_references": ("REFER TO DETAIL {letter}",),
    "flag_notes": (
        ("THIS FEATURE TO BE INSPECTED ON EVERY PART.", ("inspection",)),
        ("KEEP THIS EDGE SHARP; DO NOT DEBURR.", ()),
    ),
    "material_note": {
        "UK": "MATERIAL TO CONFORM TO {spec}.",
        "US": "MATERIAL SPECIFICATION: {spec}.",
    },
    "process_notes": {
        "UK": (
            ("STABILISE BY HEAT TREATMENT BEFORE FINISH MACHINING.", ("heat treatment",), False),
            ("BORE TO BE MASKED DURING SURFACE TREATMENT.", ("finish",), True),
            ("DIMENSIONAL REPORT REQUIRED ON FIRST OFF.", ("inspection",), False),
            ("INSPECTION CERTIFICATE TO BS EN 10204 3.1 TO BE SUPPLIED.", ("inspection",), False),
            ("SURFACE TREATMENT TO FOLLOW HEAT TREATMENT.", ("finish", "heat treatment"), True),
        ),
        "US": (
            ("THERMAL STRESS RELIEF REQUIRED BEFORE FINISH MACHINING.", ("heat treatment",), False),
            ("DO NOT APPLY FINISH TO BORE.", ("finish",), True),
            ("PARTS SUBJECT TO 100% DIMENSIONAL INSPECTION.", ("inspection",), False),
            ("FURNISH MATERIAL CERTIFICATION WITH EACH LOT.", ("inspection",), False),
            ("FINISH AFTER THERMAL STRESS RELIEF.", ("finish", "heat treatment"), True),
        ),
    },
}
