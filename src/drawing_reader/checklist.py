"""One drawing, one checklist: every element of the file in exactly one of five lists, with
every reader's readings beside it. Decided by rules in code; no model is used.

- `items`: the requirements a quotation needs. These are title-block values, general and local
  notes, dimensions, thread callouts, and hardness and surface texture designations, as
  `drawing_reader.structure` kinds them. Also on the list is a word element no rule decides,
  when a reader whose notation is a requirement by its own standard reads it:
  - a text the general-tolerance defaults were read from ("general tolerance");
  - a material callout ("material");
  - an NDT class ("inspection");
  - the projection method, first or third angle ("projection").

  Citations and export markings never decide this: a document can be cited in sheet text, and
  an export warning is sheet text.

  A feature control frame read whole by the sheet graph is an item too ("tolerance"): its
  characteristic, its tolerance value and its datums, the symbols drawn as lines in it read by
  both symbol readers (`drawing_reader.drawn_symbols`). Its compartments' elements are that
  item's parts and are not listed again. A dimension symbol drawn as lines just before a text
  (⌀, counterbore, depth and the rest) is read the same way and joins that text as a character.
- `to_classify`: word elements no rule decides, for the person to classify. A page with no line
  work (a scanned sheet) has its lines found from its pixels (`raster_cells.page_cells`), so its
  drawn lines are kinded by the same rules.
- `sheet_text`: field labels, note numbers, headings, and every element inside a revision
  block (`drawing_reader.revisions`), which records the drawing's history, not the part.
- `waits`: elements with neither a number nor a word, and frame cells, for the reader of drawn
  symbols.
- `dropped`: entries whose text the visible characters inside their box do not spell (the
  location check). A dropped entry is listed, never repaired.

Text drawn as strokes on a page with line work reaches the same lists: each line two readers
agreed on comes in as a text object (`drawing_reader.drawn_page`), and the entry records how it
was read ("characters" or "two readers"). Lines the readers did not agree on are listed apart as
not read.

Every entry carries its readings: citations (with the topics their publisher's classification
gives them), materials, NDT designations, export markings, hardness, surface texture and
threads, each exactly as the reader puts it out. A dimension also carries the general tolerance
it takes under the file's defaults. The sheet part holds those defaults, each revision block's
check, and the NDT and export findings.
"""

import importlib
import re
from collections.abc import Callable
from typing import Any, NotRequired, TypedDict

from drawing_reader import (
    citations,
    drawn,
    drawn_page,
    drawn_symbols,
    export_control,
    hardness,
    inspection,
    limits,
    materials,
    raster_cells,
    revisions,
    sheet_graph,
    structure,
    surface_texture,
    threads,
)
from drawing_reader import general_tolerances as gt
from drawing_reader.characters import Box, Char, Page
from drawing_reader.characters import read as read_characters
from drawing_reader.elements import page_elements
from drawing_reader.location import CharIndex, char_index, inside, spell, words_indexed
from drawing_reader.structure import Item

LISTS = ("items", "to_classify", "sheet_text", "waits", "dropped")
ITEM_KINDS = (
    "title block",
    "note",
    "dimension",
    "thread",
    "hardness",
    "surface texture",
    "datum feature",
    "tolerance",
)
SET_ASIDE_KINDS = (
    "label",
    "number",
    "heading",
    "cross-reference",
    "view label",
    "flag",
    "application",
)
READERS: tuple[tuple[str, Callable[[str], list[Any]]], ...] = (
    ("citations", citations.found),
    ("materials", materials.found),
    ("inspection", inspection.found),
    ("export", export_control.found),
    ("hardness", hardness.found),
    ("surface texture", surface_texture.found),
    ("threads", threads.found),
)
# A note number joined to its note's first word, as `structure.JOINED` reads it from an
# element: one or two digits and a stop, then a letter or symbol (never a digit, so "2.5MM"
# keeps its number).
JOINED_NUMBER = re.compile(r"\d{1,2}\.(?=[^\d\s])")
# The projection method a drawing is drawn in, as its title block writes it: ISO 5456-2 defines
# two, the first-angle and the third-angle method. It decides how the views are read, so it is a
# requirement, not sheet text.
PROJECTION = re.compile(r"(?:FIRST|THIRD)[ -]ANGLE PROJECTION", re.IGNORECASE)


class FormEvidence(TypedDict):
    heading: gt.Source
    option: gt.Source
    mark: gt.Source


class Entry(TypedDict):
    kind: str
    field: str
    text: str
    page: int
    box: Box
    basic: bool
    parts: dict[str, str]
    readings: dict[str, list[Any]]
    general_tolerance: gt.Applied | None
    read_by: str  # "characters", or "two readers" for drawn text
    form_evidence: NotRequired[FormEvidence]


class Sheet(TypedDict):
    defaults: gt.Defaults
    revisions: list[revisions.Check]
    findings: list[str]


class Checklist(TypedDict):
    lists: dict[str, list[Entry]]  # each name in LISTS, in that order
    not_read: list[drawn_page.Unread]  # drawn lines the two readers did not agree on
    links: list[sheet_graph.Link]  # between entries, each from a drafting rule
    symbols: list[drawn_symbols.Reading]  # every symbol drawn as lines that was read, kept or not
    sheet: Sheet


def read(
    data: bytes,
    index: dict[str, Any],
    catalogue: dict[str, Any],
    linking: bool = True,
    drawn_symbols_read: bool = True,
) -> Checklist:
    """The file's checklist from its characters. `index` is the publishers' specification index
    (for citation topics), `catalogue` the export catalogue (for its findings). The file is
    refused before any rendering if it breaks a limit. `linking=False` leaves out the sheet
    graph, for the evaluation's comparison and its controls."""
    return from_pages(
        data, read_characters(data), [], index, catalogue, linking, drawn_symbols_read
    )


def from_pages(
    data: bytes,
    pages: list[Page],
    found_drawn: list[drawn_page.Drawn],
    index: dict[str, Any],
    catalogue: dict[str, Any],
    linking: bool = True,
    drawn_symbols_read: bool = True,
) -> Checklist:
    """The checklist of the file's character pages with its drawn text added (one record per
    page read for it). `data` is the same file, for its line work and revision blocks.
    `linking=False` leaves out the sheet graph (`read`); `drawn_symbols_read=False` leaves out
    the symbols drawn as lines, for the evaluation's comparison without them."""
    drawn_by_page = {d["page"]: d for d in found_drawn}
    document = limits.open_pdf(data)
    not_read: list[drawn_page.Unread] = []
    shown = []
    drawn_boxes: dict[int, list[Box]] = {}
    symbol_readings: list[drawn_symbols.Reading] = []
    for page in pages:
        number = page["number"]
        if number in drawn_by_page:
            merged, unread = drawn_page.merged(page, drawn_by_page[number])
            not_read += unread
            added = merged["objects"][len(page["objects"]) :]
            page = merged
            drawn_boxes[number] = [obj["box"] for obj in added]
            if drawn_symbols_read and not drawn.has_line_work(document[number - 1]):
                scanned = document[number - 1]
                page, read_here = drawn_symbols.scan_leading_symbols(
                    page, scanned, drawn.page_view(scanned)
                )
                symbol_readings += read_here
                drawn_boxes[number] += [
                    obj["box"] for obj in page["objects"][len(merged["objects"]) :]
                ]
                symbol_readings += sheet_graph.scan_symbols(scanned, page)
        pdf_page = document[number - 1]
        if drawn_symbols_read and drawn.has_line_work(pdf_page):
            before = len(page["objects"])
            page, read_here = drawn_symbols.leading_symbols(
                page, pdf_page, drawn.page_view(pdf_page)
            )
            symbol_readings += read_here
            drawn_boxes.setdefault(number, [])
            drawn_boxes[number] += [obj["box"] for obj in page["objects"][before:]]
            symbol_readings += drawn_symbols.along_symbols(
                page, pdf_page, drawn.page_view(pdf_page), drawn_boxes[number], read_here
            )
        shown.append(page)
    chars = {page["number"]: page["chars"] for page in shown}
    indexes = {number: char_index(page_chars) for number, page_chars in chars.items()}
    elements = [element for page in shown for element in page_elements(page)]
    found = structure.read(data, elements)
    defaults = gt.defaults([i["text"] for i in found if i["kind"] != "dimension"])
    checks = revisions.check(data, elements)
    blocks = block_boxes(data, checks)
    lists: dict[str, list[Entry]] = {name: [] for name in LISTS}
    located_entries: list[Entry] = []
    for item in found:
        entry = entry_of(item, index, defaults)
        if holds_drawn(entry["box"], drawn_boxes.get(entry["page"], [])):
            entry["read_by"] = "two readers"
        if not located(entry, chars[entry["page"]], indexes[entry["page"]]):
            lists["dropped"].append(entry)
            continue
        located_entries.append(entry)
    graph: sheet_graph.Graph = {
        "links": [],
        "findings": [],
        "roles": [],
        "tolerances": [],
        "symbols": [],
    }
    if linking:
        graph = sheet_graph.read(data, elements, chars, located_entries, drawn_symbols_read)
        sheet_graph.apply(graph, located_entries)
    for entry in located_entries:
        name, entry["kind"], entry["field"] = placed(entry, defaults, blocks)
        if name != "items" and in_frame(entry, graph["tolerances"]):
            continue
        lists[name].append(entry)
    for tolerance in graph["tolerances"]:
        lists["items"].append(tolerance_entry(tolerance, index, defaults))
    sheet: Sheet = {
        "defaults": defaults,
        "revisions": checks,
        "findings": findings(lists, catalogue) + graph["findings"],
    }
    return {
        "lists": lists,
        "not_read": not_read,
        "links": graph["links"],
        "symbols": symbol_readings + graph["symbols"],
        "sheet": sheet,
    }


def in_frame(entry: Entry, tolerances: list[sheet_graph.Tolerance]) -> bool:
    """Whether the entry's centre lies in a cell of a frame read whole on its page. The cells
    are tested, not the frame's page box: on a sheared plane that box covers its neighbours."""
    box = entry["box"]
    centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    for tolerance in tolerances:
        if tolerance["page"] != entry["page"]:
            continue
        for outline in tolerance["cells"]:
            if drawn.inside(centre, outline):
                return True
    return False


def tolerance_entry(
    tolerance: sheet_graph.Tolerance, index: dict[str, Any], defaults: gt.Defaults
) -> Entry:
    """A frame read whole, as an item with its symbols' readings beside it."""
    item: Item = {
        "kind": "tolerance",
        "field": "tolerance",
        "text": tolerance["text"],
        "page": tolerance["page"],
        "box": tolerance["box"],
        "basic": False,
        "parts": tolerance["parts"],
    }
    entry = entry_of(item, index, defaults)
    entry["readings"]["symbols"] = list(tolerance["symbols"])
    entry["read_by"] = "two readers"
    return entry


def holds_drawn(box: Box, drawn_boxes: list[Box]) -> bool:
    """Whether the box holds the centre of a drawn text object."""
    for other in drawn_boxes:
        x, y = (other[0] + other[2]) / 2, (other[1] + other[3]) / 2
        if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            return True
    return False


def located(entry: Entry, chars: list[Char], index: CharIndex) -> bool:
    """The location check: the visible characters inside the entry's box spell its text. A
    general note's text has its number removed (`structure.JOINED`); pdfium writes no blank
    where a note's number and first word share one text object ("5.UNITS:"), so the same rule
    removes it from the box's first word."""
    words = words_indexed(chars, index, entry["box"])
    if entry["field"] == "general note" and words:
        words[0] = JOINED_NUMBER.sub("", words[0], count=1)
    return spell(entry["text"], words, set()) is not None


def block_boxes(data: bytes, checks: list[revisions.Check]) -> list[tuple[int, Box]]:
    """Each revision block's page and its full outline (including any spanning title banner cell
    directly above the columns) in page space, as entries' boxes are given."""
    document = limits.open_pdf(data)
    boxes = []
    frames: dict[int, raster_cells.CellFrame] = {}
    for check in checks:
        number = check["page"]
        page = document[number - 1]
        view = drawn.page_view(page)
        if number not in frames:
            frames[number] = raster_cells.page_cell_frame(page, number, view)
        cell_frame = frames[number]
        full = revisions.block_box(check["history"], cell_frame["cells"])
        full = raster_cells.unlevel_box(full, cell_frame)
        boxes.append((number, drawn.unturned(full, view)))
    return boxes


def entry_of(item: Item, index: dict[str, Any], defaults: gt.Defaults) -> Entry:
    readings: dict[str, list[Any]] = {}
    for name, reader in READERS:
        readings[name] = reader(item["text"])
    readings["citations"] = [
        {**citation, "topics": citations.topics(citation, index)}
        for citation in readings["citations"]
    ]
    general = None
    if item["kind"] == "dimension":
        general = gt.general(item["text"], item["parts"], item["basic"], defaults)
    return {
        "kind": item["kind"],
        "field": item["field"],
        "text": item["text"],
        "page": item["page"],
        "box": item["box"],
        "basic": item["basic"],
        "parts": item["parts"],
        "readings": readings,
        "general_tolerance": general,
        "read_by": "characters",
    }


def placed(
    entry: Entry, defaults: gt.Defaults, blocks: list[tuple[int, Box]]
) -> tuple[str, str, str]:
    """The list an entry belongs on, with its kind and field there. A reader that decides an
    undecided element's role gives it its kind; an entry in a revision block takes the field
    "revision history"."""
    kind, field = entry["kind"], entry["field"]
    for page, box in blocks:
        if page == entry["page"] and inside(entry["box"], box):
            return "sheet_text", kind, "revision history"
    if kind in ITEM_KINDS:
        return "items", kind, field
    if kind in SET_ASIDE_KINDS:
        return "sheet_text", kind, field
    if kind != "for role":
        return "waits", kind, field
    decided = decided_kind(entry, defaults)
    if decided is None:
        return "to_classify", kind, field
    return "items", decided, field


def decided_kind(entry: Entry, defaults: gt.Defaults) -> str | None:
    """The kind a requirement reader gives an undecided element, or None."""
    if entry["text"] in defaults["printed"]:
        return "general tolerance"
    if entry["readings"]["materials"]:
        return "material"
    if entry["readings"]["inspection"]:
        return "inspection"
    if PROJECTION.fullmatch(" ".join(entry["text"].split())):
        return "projection"
    return None


def classify_roles(result: Checklist, url: str) -> list[str]:
    """Opt-in role classification for undecided word elements (`to_classify`).

    Each entry's text is sent alone to a local role model. An entry judged sheet text moves to
    `sheet_text`; a requirement moves to `items` as a note. Any server, import or schema failure
    leaves the entry in `to_classify` and records the error, never hiding an item.
    """
    try:
        labeller = importlib.import_module("drawing_reader.labeller")
    except ImportError:
        return ["local role classifier is unavailable in this release"]
    remaining: list[Entry] = []
    failures: list[str] = []
    for index, entry in enumerate(result["lists"]["to_classify"]):
        judged, _, failure = labeller.role(url, entry["text"])
        if failure:
            failures.append(f"entry {index}: {failure}")
            remaining.append(entry)
            continue
        if judged == "sheet text":
            entry["kind"] = "sheet text"
            entry["field"] = "role model"
            result["lists"]["sheet_text"].append(entry)
        else:
            entry["kind"] = "note"
            entry["field"] = "note"
            result["lists"]["items"].append(entry)
    result["lists"]["to_classify"] = remaining
    return failures


def findings(lists: dict[str, list[Entry]], catalogue: dict[str, Any]) -> list[str]:
    """The NDT and export findings over every entry's readings."""
    ndt = []
    export = []
    for entries in lists.values():
        for entry in entries:
            ndt += entry["readings"]["inspection"]
            export += entry["readings"]["export"]
    return inspection.findings(ndt) + export_control.findings(export, catalogue)
