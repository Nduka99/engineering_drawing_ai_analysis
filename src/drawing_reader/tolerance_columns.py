"""Find and apply printed decimal columns on the selectable drawing path."""

import re
from typing import TypedDict

import pypdfium2 as pdfium

from drawing_reader import checklist, drawn, structure
from drawing_reader import general_tolerances as gt
from drawing_reader.characters import Box, Char, Page, TextObject
from drawing_reader.elements import LEADING, PARALLEL

TITLE = re.compile(r"GENERAL TOLERANCES?\s*:?", re.IGNORECASE)
COLUMN = re.compile(
    r"(?<!\S)(?:(?:X*|0)\.(?P<places>X{1,4})|ANGLES?"
    rf"|±\s*(?:{gt.ANGLE_VALUE}|(?P<amount>\d*\.\d+|\d+)))(?!\S)",
    re.IGNORECASE,
)
UNIT_DECLARATION = re.compile(r"(?:ALL )?DIMENSIONS(?: ARE)? IN ([A-Z]+)\.?", re.IGNORECASE)
NUMBER = re.compile(r"[+−-]?(?:\d*\.\d+|\d+)")


class Column(TypedDict):
    places: str
    tolerance: str
    default_heading: gt.Source
    default_value: gt.Source


class Table(TypedDict):
    box: Box | None
    title: gt.Source | None
    columns: list[Column]


class Scope(TypedDict):
    defaults: gt.Defaults
    units: gt.Source | None
    blocked_places: set[str]
    competing_class: bool


def source(page: int, printed: str, boxes: list[Box]) -> gt.Source:
    return {"page": page, "printed": printed.strip(), "box": structure.joined_box(boxes)}


def covers(outer: Box, inner: Box) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def overlap(first: Box, second: Box) -> bool:
    return min(first[2], second[2]) > max(first[0], second[0]) and min(first[3], second[3]) > max(
        first[1], second[1]
    )


def horizontal(obj: TextObject, view: drawn.View) -> bool:
    x, _ = drawn.turned_point(obj["direction"], view)
    start, _ = drawn.turned_point((0, 0), view)
    return x - start >= PARALLEL


def glyph_text(obj: TextObject, chars: list[Char]) -> tuple[str, list[Box]]:
    text = "".join(char["text"] for char in chars)
    if text.split() != obj["text"].split():
        return "", []
    return text, [char["box"] for char in chars for _ in char["text"]]


def nearby(upper: Box, lower: Box, size: float) -> bool:
    distance = (upper[1] + upper[3] - lower[1] - lower[3]) / 2
    return lower[3] < upper[1] and distance <= LEADING * size


def one_row(boxes: list[Box]) -> bool:
    return max(box[1] for box in boxes) < min(box[3] for box in boxes)


def paired_columns(
    title: gt.Source, tokens: list[tuple[str, str, gt.Source]], size: float, view: drawn.View
) -> list[Column]:
    headings = [
        (places, item, drawn.turned(item["box"], view)) for places, _, item in tokens if places
    ]
    values = [(value, item, drawn.turned(item["box"], view)) for _, value, item in tokens if value]
    if not headings or len(headings) != len(values):
        return []
    if not one_row([box for _, _, box in headings]) or not one_row([box for _, _, box in values]):
        return []
    title_box = drawn.turned(title["box"], view)
    used = set()
    columns: list[Column] = []
    for places, heading, box in headings:
        if not nearby(title_box, box, size):
            return []
        available = [
            index
            for index, (_, _, lower) in enumerate(values)
            if nearby(box, lower, size) and min(box[2], lower[2]) > max(box[0], lower[0])
        ]
        if len(available) != 1 or available[0] in used:
            return []
        used.add(available[0])
        value, deviation, _ = values[available[0]]
        columns.append(
            {
                "places": places,
                "tolerance": value,
                "default_heading": heading,
                "default_value": deviation,
            }
        )
    return columns


def read_tables(pdf_page: pdfium.PdfPage, page: Page, view: drawn.View) -> list[Table]:
    """Keep even incomplete titled blocks so they cannot be mistaken for a loose note."""
    objects = page["objects"]
    anchors = {
        i
        for i, obj in enumerate(objects)
        if obj["visible"] and TITLE.fullmatch(" ".join(obj["text"].split()))
    }
    if not anchors:
        return []
    glyphs: dict[int, list[Char]] = {}
    for char in page["chars"]:
        if char["visible"]:
            glyphs.setdefault(char["obj"], []).append(char)
    cells = drawn.cells(drawn.page_edges(pdf_page, page["number"]))
    number = page["number"]
    result: list[Table] = []
    titled_cells: dict[Box, Table] = {}
    for index in sorted(anchors):
        obj = objects[index]
        enclosing = [cell for cell in cells if covers(cell, obj["box"])]
        cell = enclosing[0] if len(enclosing) == 1 else None
        if cell is not None and designation_cell(cell, objects, anchors, glyphs):
            continue
        if cell is not None and cell in titled_cells:
            titled_cells[cell]["columns"] = []
            continue
        block: Table = {
            "box": cell,
            "title": None,
            "columns": [],
        }
        result.append(block)
        if cell is not None:
            titled_cells[cell] = block
        title_text, letter_boxes = glyph_text(obj, glyphs.get(index, []))
        if cell is None or not title_text or not horizontal(obj, view):
            continue
        _, bottom, _, top = drawn.turned(cell, view)
        if top - bottom > drawn.FRAME_ACROSS * obj["size"]:
            block["box"] = None
            continue
        title = source(number, title_text, letter_boxes)
        block["title"] = title
        tokens = []
        for other, candidate in enumerate(objects):
            if other in anchors or not candidate["visible"] or not overlap(cell, candidate["box"]):
                continue
            if not covers(cell, candidate["box"]) or not horizontal(candidate, view):
                break
            text, positions = glyph_text(candidate, glyphs.get(other, []))
            if UNIT_DECLARATION.fullmatch(" ".join(text.split())):
                continue
            if not text or COLUMN.sub("", text).strip():
                break  # an unrecognised run can change the meaning of the table's values
            for match in COLUMN.finditer(text):
                deviation = match["amount"]
                places = match["places"]
                if deviation is None and places is None:
                    continue  # angular tokens have no decimal-place interpretation
                item = source(number, match[0], positions[match.start() : match.end()])
                tokens.append(
                    (str(len(places)) if places else "", f"±{deviation}" if deviation else "", item)
                )
        else:
            block["columns"] = paired_columns(title, tokens, obj["size"], view)
    return result


def designation_cell(
    cell: Box, objects: list[TextObject], anchors: set[int], glyphs: dict[int, list[Char]]
) -> bool:
    """Whether a titled cell states a tolerance class the general-tolerance reader reads (ISO
    2768, ISO 22081) and holds no column heading or value: the class is the drawing's default
    itself, a requirement, so the cell is no column table and its text stays where the
    checklist put it. A cell holding both stays a table, and its competing rules go to review."""
    stated = False
    for other, candidate in enumerate(objects):
        if other in anchors or not candidate["visible"] or not covers(cell, candidate["box"]):
            continue
        text = " ".join(glyph_text(candidate, glyphs.get(other, []))[0].split())
        defaults = gt.defaults([text])
        if defaults["iso_2768"] is not None or defaults["iso_22081"]:
            stated = True
        elif any(match["amount"] or match["places"] for match in COLUMN.finditer(text)):
            return False
    return stated


def page_scope(entries: list[checklist.Entry]) -> Scope:
    texts = [entry["text"] for entry in entries]
    defaults = gt.defaults(texts)
    units: dict[str, gt.Source] = {}
    mentioned = set()
    row_values: dict[str, set[str]] = {}
    classes: set[tuple[str, str, bool]] = set()
    for entry in entries:
        text = " ".join(entry["text"].split())
        if "DIMENSION" in text.upper():
            declaration = UNIT_DECLARATION.fullmatch(text)
            for unit, spelling in (("mm", gt.MILLIMETRES), ("in", gt.INCHES)):
                if spelling.search(text):
                    mentioned.add(unit)
                if declaration is not None and spelling.fullmatch(declaration[1]):
                    units.setdefault(
                        unit, {"page": entry["page"], "printed": entry["text"], "box": entry["box"]}
                    )
        for match in gt.DECIMALS.finditer(text):
            row_values.setdefault(str(len(match["places"])), set()).add("±" + match["value"])
        for match in gt.ISO_2768.finditer(text):
            classes.add(
                (
                    match["linear"].lower(),
                    (match["geometric"] or "").upper(),
                    bool(match["envelope"]),
                )
            )
    known_unit = next(iter(mentioned)) if len(mentioned) == 1 else None
    defaults["units"] = known_unit
    blocked = {places for places, readings in row_values.items() if len(readings) != 1}
    defaults["decimals"] = {
        places: value for places, value in defaults["decimals"].items() if places not in blocked
    }
    return {
        "defaults": defaults,
        "units": units.get(known_unit) if known_unit is not None else None,
        "blocked_places": blocked,
        "competing_class": len(classes) > 1 or len(classes) == 1 and bool(defaults["iso_22081"]),
    }


def applied_column(entry: checklist.Entry, blocks: list[Table], scope: Scope) -> gt.Applied:
    missing = gt.applied("decimal columns", None, None, "the default column needs source review")
    units = scope["units"]
    defaults = scope["defaults"]
    value = entry["parts"]["value"]
    if units is None or defaults["iso_2768"] or defaults["iso_22081"]:
        return missing
    if not NUMBER.fullmatch(value) or entry["parts"].keys() - {"value", "symbol", "count"}:
        return missing
    places = str(gt.places(value))
    if places in scope["blocked_places"] or any(not block["columns"] for block in blocks):
        return missing
    matches = [
        (block["title"], column)
        for block in blocks
        for column in block["columns"]
        if column["places"] == places
    ]
    if len({column["tolerance"] for _, column in matches}) != 1:
        return missing
    title, column = matches[0]
    inline = defaults["decimals"].get(places)
    if title is None or (inline is not None and inline != column["tolerance"]):
        return missing
    applied = gt.applied(f"{places}-place column", column["tolerance"], None, "")
    applied["evidence"] = {
        "table": title,
        "default_heading": column["default_heading"],
        "default_value": column["default_value"],
        "units": units,
    }
    return applied


def apply(check: checklist.Checklist, tables: dict[int, list[Table]]) -> None:
    """Use only located declarations with the dimension's page number."""
    entries = check["lists"]
    boxes = {
        page: [box for table in blocks if (box := table["box"]) is not None]
        for page, blocks in tables.items()
    }
    by_page: dict[int, list[checklist.Entry]] = {page: [] for page in tables}
    table_text = []
    for name in ("items", "to_classify", "sheet_text", "waits"):
        outside = []
        for entry in entries[name]:
            page = entry["page"]
            if any(covers(box, entry["box"]) for box in boxes.get(page, [])):
                if "DIMENSION" in entry["text"].upper():
                    by_page[page].append(entry)
                entry["kind"] = "general tolerance"
                entry["general_tolerance"] = None
                if name != "sheet_text":
                    table_text.append(entry)
                    continue
            elif entry["kind"] != "dimension" and name != "waits":
                by_page[page].append(entry)
            outside.append(entry)
        entries[name] = outside
    entries["sheet_text"].extend(table_text)
    for dropped in entries["dropped"]:
        for table in tables[dropped["page"]]:
            if (box := table["box"]) is not None and overlap(box, dropped["box"]):
                table["columns"] = []
    scopes = {page: page_scope(declarations) for page, declarations in by_page.items()}
    for entry in entries["items"]:
        if entry["kind"] != "dimension" or gt.exempt(entry["text"], entry["parts"], entry["basic"]):
            continue
        scope = scopes[entry["page"]]
        page_tables = tables[entry["page"]]
        if page_tables:
            entry["general_tolerance"] = applied_column(entry, page_tables, scope)
        elif scope["defaults"]["units"] is None or scope["competing_class"]:
            entry["general_tolerance"] = gt.applied(
                "page defaults", None, None, "the page defaults need review"
            )
        else:
            entry["general_tolerance"] = gt.general(
                entry["text"], entry["parts"], entry["basic"], scope["defaults"]
            )
    single_sheet = len(scopes) == 1 and not tables[1] and not scopes[1]["competing_class"]
    check["sheet"]["defaults"] = scopes[1]["defaults"] if single_sheet else gt.defaults([])
