"""Turn NIST's Feature and Specification Index for a test part into an answer key.

Each index is a spreadsheet printed to PDF, with the columns Feature ID, Feature Description,
Specification, Element ID and Comments, and a full-width rule under every row. A row is the band
between two rules; text belongs to the cell whose column and band hold its centre. The rules,
not the spacing of the text, decide the rows, because a specification can wrap onto a second
line and a symbol can sit a few points above its line. A feature that spans several rows prints
its ID and description only in its first row, so later rows carry them forward.

Only rows naming something printed as text on the drawing are kept: dimensions (D), geometric
tolerances (T), datum feature symbols (DF), datum targets (DT), notes (STR) and leader-directed
notes (LDN). Construction geometry (coordinate systems, represented line elements, supplemental
geometry) is left out.
"""

import re
from pathlib import Path
from typing import TypedDict

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c


class Run(TypedDict):
    """A run of text on the page, in PDF points with the origin at the bottom left."""

    left: float
    bottom: float
    right: float
    top: float
    text: str


# The indexes draw GD&T symbols in AutoCAD's AIGDT font, whose characters reach the text layer as
# private-use code points (0xF000 plus the keyboard character). Each mapping was read off NIST's
# spreadsheet of the same specifications written in Unicode (NIST-FTC-PMI-Definitions.xlsx),
# except the three marked otherwise.
GLYPHS = {
    "\uf06e": "⌀",  # diameter: "4X ⌀.281 ± .008"
    "\uf06d": "Ⓜ",  # maximum material condition: "⌀.025Ⓜ"
    "\uf076": "⌴",  # counterbore: "2X ⌴⌀.625 ± .020"
    "\uf078": "↧",  # depth: "↧.50 ± .02"
    "\uf079": "⌲",  # conical taper
    "\uf07a": "⌳",  # slope (flat taper)
    "\uf06f": "□",  # square: "(□1.100)"
    "\uf03f": "⟨ST⟩",  # statistical tolerance: "3X ⌀.875 ± .020 <ST>"
    "\uf040": "Ⓕ",  # free state: ".03ⒻⓉ"
    "\uf024": "Ⓣ",  # tangent plane
    "\uf023": "↔",  # between: "L1 <---> L2"
    "\uf070": "Ⓟ",  # projected tolerance zone: not in the spreadsheet; a projection height follows
    "\uf060": "±",  # not in the spreadsheet; stands where "±" stands in the same kind of row
    "\uf06c": "Ⓛ",  # least material condition: not in the spreadsheet; the pair of m = Ⓜ
    "∅": "⌀",  # the empty-set sign, used once as a diameter
    "\ufffe": "",  # a hyphenation mark left by the printer
}
UNMAPPED = "⟨?⟩"
KINDS = {
    "D": "dimension",
    "T": "tolerance",
    "DF": "datum feature",
    "DT": "datum target",
    "STR": "note",
    "LDN": "note",
}
ELEMENT_ID = re.compile(r"\b([A-Z]+)\d+(?:-\d+)?\b")
# Rows for symbols describe the symbol ("Datum Feature Symbol A"); the drawing prints only its
# label ("A"). These are the index's own fixed phrases.
LABELLED = {
    "datum feature": re.compile(r"Datum Feature Symbols? (.+)"),
    "datum target": re.compile(r"Datum Target Symbols? (.+)"),
}
LEADER_NOTE = re.compile(r"Leader-Directed Note (.+)")
# NIST shortened the general-notes block to "NOTES…" in every index.
ABRIDGED = "…"
COLUMNS = ["feature", "description", "specification", "element", "comments"]
HEADERS = ["Feature ID", "Feature Description", "Specification", "Element ID", "Comments"]
# A symbol can sit up to 3 points above the text it belongs to.
LINE_TOLERANCE = 3.5
# Border rules are drawn as paths thinner than this, at least this wide.
RULE_HEIGHT = 1.5
RULE_WIDTH = 100.0


def symbols(text: str) -> str:
    """The text with AIGDT private-use characters replaced by their Unicode symbols."""
    out = []
    for char in text:
        if char in GLYPHS:
            out.append(GLYPHS[char])
        elif 0xE000 <= ord(char) <= 0xF8FF:
            out.append(UNMAPPED)
        else:
            out.append(char)
    return "".join(out)


def column_edges(runs: list[Run]) -> list[float]:
    """The left edge of each column, from the header row's labels."""
    edges = []
    for header in HEADERS:
        lefts = [run["left"] for run in runs if run["text"].strip() == header]
        if not lefts:
            raise ValueError(f"no '{header}' column header on the page")
        edges.append(min(lefts) - 3.0)
    return edges


def column_of(x: float, edges: list[float]) -> str:
    """The name of the column a horizontal position falls in."""
    name = COLUMNS[0]
    for column, edge in zip(COLUMNS, edges, strict=True):
        if x >= edge:
            name = column
    return name


def middle(run: Run) -> float:
    """The run's vertical centre."""
    return (run["top"] + run["bottom"]) / 2


def cell_text(runs: list[Run]) -> str:
    """A cell's runs as text: lines top to bottom, runs left to right, a line break as " / "."""
    lines: list[list[Run]] = []
    for run in sorted(runs, key=middle, reverse=True):
        if lines and abs(middle(run) - middle(lines[-1][0])) <= LINE_TOLERANCE:
            lines[-1].append(run)
        else:
            lines.append([run])
    texts = []
    for line in lines:
        words = [run["text"].strip() for run in sorted(line, key=lambda r: r["left"])]
        texts.append(" ".join(word for word in words if word))
    return " / ".join(text for text in texts if text)


def table_rows(runs: list[Run], rule_ys: list[float]) -> list[dict[str, str]]:
    """The table's rows below the header, each a dict of column name to cell text. Rows start
    at the first rule below the middle of the header labels."""
    edges = column_edges(runs)
    header = min(middle(run) for run in runs if run["text"].strip() == HEADERS[3])
    ys = sorted((y for y in rule_ys if y < header), reverse=True)
    rows = []
    for top, bottom in zip(ys, ys[1:], strict=False):
        cells: dict[str, list[Run]] = {name: [] for name in COLUMNS}
        for run in runs:
            if bottom < middle(run) <= top:
                cells[column_of(run["left"], edges)].append(run)
        rows.append({name: symbols(cell_text(cells[name])) for name in COLUMNS})
    return rows


def printed_text(kind: str, element_ids: list[str], specification: str) -> tuple[str, bool]:
    """The text the drawing prints for an item, and whether the index's wording gave it. A
    symbol row yields its label; any other row is printed as specified."""
    pattern = LABELLED.get(kind)
    if pattern is None and any(i.startswith("LDN") for i in element_ids):
        pattern = LEADER_NOTE
    if pattern is None:
        return specification, True
    match = pattern.fullmatch(specification)
    if match is None:
        return specification, False
    return match.group(1), True


class KeyItem(TypedDict):
    """One answer-key entry: what the drawing prints, and where NIST's index says it comes from."""

    part: str
    element_ids: list[str]
    kind: str
    printed: str
    specification: str
    feature: str
    feature_description: str
    comments: str
    label_from_wording: bool
    abridged: bool
    unmapped_symbol: bool


def key_items(rows: list[dict[str, str]], part: str) -> list[KeyItem]:
    """One answer-key item per element (or group of elements) printed as text on the drawing.
    A row repeated because its cells are merged across two rows adds only its feature."""
    items: list[KeyItem] = []
    seen: dict[str, KeyItem] = {}
    feature = ""
    description = ""
    for row in rows:
        if row["feature"]:
            feature, description = row["feature"], row["description"]
        elif row["description"]:
            description = row["description"]
        ids = []
        kinds = set()
        for match in ELEMENT_ID.finditer(row["element"]):
            if match.group(1) in KINDS:
                ids.append(match.group(0))
                kinds.add(KINDS[match.group(1)])
        if not ids:
            continue
        label = ", ".join(ids)
        if label in seen:
            earlier = seen[label]
            earlier["feature"] = f"{earlier['feature']}; {feature}".strip("; ")
            continue
        kind = kinds.pop() if len(kinds) == 1 else "mixed"
        printed, worded = printed_text(kind, ids, row["specification"])
        item: KeyItem = {
            "part": part,
            "element_ids": ids,
            "kind": kind,
            "printed": printed,
            "specification": row["specification"],
            "feature": feature,
            "feature_description": description,
            "comments": row["comments"],
            "label_from_wording": worded,
            "abridged": row["specification"].endswith(ABRIDGED),
            "unmapped_symbol": UNMAPPED in row["specification"],
        }
        seen[label] = item
        items.append(item)
    return items


def page_runs(page: pdfium.PdfPage) -> list[Run]:
    textpage = page.get_textpage()
    runs: list[Run] = []
    for index in range(textpage.count_rects()):
        left, bottom, right, top = textpage.get_rect(index)
        text = textpage.get_text_bounded(left, bottom, right, top)
        runs.append({"left": left, "bottom": bottom, "right": right, "top": top, "text": text})
    return runs


def page_rule_ys(page: pdfium.PdfPage) -> list[float]:
    """The height of every horizontal border rule on the page."""
    ys = set()
    for obj in page.get_objects(max_depth=4):
        if obj.type != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        left, bottom, right, top = obj.get_bounds()
        if top - bottom < RULE_HEIGHT and right - left > RULE_WIDTH:
            ys.add(round((top + bottom) / 2, 1))
    return sorted(ys)


def read_index(path: Path, part: str) -> list[KeyItem]:
    """The answer-key items of one index PDF, page by page. A page without the table's header
    (a revision note at the end) holds no rows."""
    pdf = pdfium.PdfDocument(path)
    items = []
    for number in range(len(pdf)):
        page = pdf[number]
        runs = page_runs(page)
        if not any(run["text"].strip() == HEADERS[3] for run in runs):
            continue
        items.extend(key_items(table_rows(runs, page_rule_ys(page)), part))
    return items
