"""Checks that a synthetic sheet's three PDFs show exactly what its key says, each returning a
list of problems (empty when the sheet passes). The build refuses any sheet with a problem.

- `key_problems`: printed values agree with their runs, item boxes do not overlap, and the
  SYNTHETIC marking is present.
- `character_problems`: for every item, the characters pdfium finds inside its box are the
  item's runs, nothing more or less (whitespace aside).
- `stroke_problems`: the strokes sheet has no text layer, and inside every item's box each
  sheet's strong ink lies within one pixel of the other's faint ink, at 200 dpi.
- `scan_problems`: the scan holds one image and nothing else, on a page of the same size.
"""

from itertools import combinations
from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from drawing_reader.drafting import CHARACTERISTICS, CIRCLED
from drawing_reader.sheet_pdf import DPI, render
from drawing_reader.synthetic import MARKING, SYMBOL_FRAMES

# Share of each sheet's strong ink (grey below 64) that must lie within one pixel of the other
# sheet's faint ink (grey below 192), per item. The two sheets place glyphs up to a pixel apart
# and anti-alias them differently, so one threshold for both flickers at stroke edges. Measured
# on 153 items of four dev sheets: identical text 1.0 every time; one character changed in
# each item, at most 0.9953.
INK_AGREEMENT = 0.999
STRONG = 64
FAINT = 192


def key_problems(
    items: list[dict[str, Any]], symbols: list[dict[str, Any]] | None = None
) -> list[str]:
    """`symbols` are the sheet's symbols drawn as lines (layout E's key lists them): an item
    printing one, as a character no run holds, is checked by `printed_as_runs`."""
    drawn = {s["character"] for s in symbols or []}
    names = [name for _, name, _, _ in SYMBOL_FRAMES] if drawn else CHARACTERISTICS
    problems = []
    for item in items:
        texts = [r["text"] for r in item["runs"]]
        if item["kind"] == "tolerance":
            agree = item["printed"] in [f"{name} {'|'.join(texts)}" for name in names]
        else:
            agree = item["printed"] == " ".join(texts)
        if not agree and drawn & set(item["printed"]):
            agree = squeeze(printed_as_runs(item, drawn)) == squeeze("".join(texts))
        if not agree:
            problems.append(f"{item['id']}: printed {item['printed']!r} is not its runs")
    for first, second in combinations(items, 2):
        if overlap(first["box"], second["box"]):
            problems.append(f"{first['id']} and {second['id']}: boxes overlap")
    if not any(i["field"] == "marking" and i["printed"] == MARKING for i in items):
        problems.append("the SYNTHETIC marking is missing")
    return problems


def printed_as_runs(item: dict[str, Any], drawn: set[str]) -> str:
    """What an item printing symbols drawn as lines shows as text: a frame's characteristic
    name and its cell bars removed, every drawn symbol removed, and a circled letter as the
    letter inside its circle."""
    printed = item["printed"]
    if item["kind"] == "tolerance":
        for _, name, _, _ in SYMBOL_FRAMES:
            if printed.startswith(name + " "):
                printed = printed[len(name) + 1 :].replace("|", "")
                break
    plain = {circled: letter for letter, circled in CIRCLED.items()}
    shown = []
    for ch in printed:
        if ch in plain:
            shown.append(plain[ch])
        elif ch not in drawn:
            shown.append(ch)
    return "".join(shown)


def overlap(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def squeeze(text: str) -> str:
    return "".join(text.split())


def character_problems(pdf: bytes, items: list[dict[str, Any]]) -> list[str]:
    page = pdfium.PdfDocument(pdf)[0]
    textpage = page.get_textpage()
    problems = []
    for item in items:
        found = textpage.get_text_bounded(*item["box"])
        expected = "".join(r["text"] for r in item["runs"])
        if squeeze(found) != squeeze(expected):
            problems.append(
                f"{item['id']}: the text layer holds {found!r} in its box, not {expected!r}"
            )
    return problems


def stroke_problems(
    strokes: bytes,
    characters: bytes,
    items: list[dict[str, Any]],
) -> list[str]:
    page = pdfium.PdfDocument(strokes)[0]
    count = page.get_textpage().count_chars()
    problems = [f"the strokes sheet holds {count} characters"] if count else []
    stroke_grey = render(strokes, DPI)
    character_grey = render(characters, DPI)
    scale = DPI / 72
    for item in items:
        left, bottom, right, top = item["box"]
        window = (
            slice(
                max(0, int((page.get_height() - top) * scale)),
                int((page.get_height() - bottom) * scale) + 1,
            ),
            slice(max(0, int(left * scale)), int(right * scale) + 1),
        )
        a, b = stroke_grey[window], character_grey[window]
        agreement = min(
            within_a_pixel(a < STRONG, b < FAINT), within_a_pixel(b < STRONG, a < FAINT)
        )
        if agreement < INK_AGREEMENT:
            problems.append(
                f"{item['id']}: strokes and characters differ (ink agreement {agreement:.4f})"
            )
    return problems


def within_a_pixel(a: np.ndarray, b: np.ndarray) -> float:
    """Share of a's ink pixels that lie within one pixel (8-neighbourhood) of b's ink."""
    if not a.any():
        return 1.0
    padded = np.pad(b, 1)
    near = np.zeros_like(b)
    for dy in range(3):
        for dx in range(3):
            near |= padded[dy : dy + b.shape[0], dx : dx + b.shape[1]]
    return float((a & near).sum() / a.sum())


def scan_problems(scan: bytes, characters: bytes) -> list[str]:
    document = pdfium.PdfDocument(scan)
    problems = []
    if len(document) != 1:
        problems.append(f"the scan has {len(document)} pages")
    page = document[0]
    kinds = [obj.type for obj in page.get_objects(max_depth=0)]
    if kinds != [pdfium_c.FPDF_PAGEOBJ_IMAGE]:
        problems.append(f"the scan's page holds objects of types {kinds}, not one image")
    expected = pdfium.PdfDocument(characters)[0].get_size()
    size = page.get_size()
    if abs(size[0] - expected[0]) > 0.01 or abs(size[1] - expected[1]) > 0.01:
        problems.append(f"the scan's page is {size}, not {expected}")
    return problems
