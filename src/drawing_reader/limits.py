"""Limits a drawing file must meet before any page is rendered or read, so a crafted file cannot
exhaust the machine: its size in bytes, its page count, each page's size, the pixels a render
would take, and the text objects on a page. A file that breaks a limit, or that pdfium cannot
open (malformed, or locked by a password), is refused with the reason in plain words.

The page limit is the largest standard drawing sheet: A0, 841 x 1189 mm (ISO 216), whose long
side is 3370.4 points; ASME's largest flat sheet, E (34 x 44 in, 3168 points), fits inside it.
The pixel limit lets an A0 sheet render at 200 dpi (62.3 million pixels), the resolution
drawings are exchanged at. Byte, page and text-object limits are generous multiples of the
development drawings (largest 0.72 MB, 4 sheets, 102 text objects on a sheet); they are a
guard, not a measurement. Sheet sizes are quoted from the standards' well-known values, not
re-read at the source.
"""

from typing import BinaryIO

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

MAX_BYTES = 25_000_000
MAX_PAGES = 50
MAX_SIDE = 3370.4  # points
MAX_PIXELS = 64_000_000
MAX_TEXT_OBJECTS = 5_000
# Bound raw edges before joining them, and bound crossings before searching for cells. A dense
# grid can still have a crossing for every pair of vertical and horizontal edges.
MAX_EDGES = 2_000
MAX_MEETINGS = 20_000
# Framing: finding what frames each text sums, per page, the squared count of the segments
# around each text, the squared count of the edges in each new pair of directions, and the cells
# each text looks through. Measured 21 Nov: development pages need at most 5.8 million (NIST FTC
# 07, page 2, 0.1 s); crafted pages take 61-77 s per thousand million, so this bounds a page to
# about 8 s.
MAX_FRAMING_WORK = 100_000_000
# Text boxes on a drawn page: the text detector's own candidate limit (PP-OCRv6's
# DBPostProcess "max_candidates"). Development stroke and scan sheets hold at most about 100.
MAX_BOXES = 3_000
# Symbols drawn as lines: each region is read by both symbol readers, the pixel reader taking
# about 0.2 s, and the line-work reader compares every line in a region with every other.
MAX_SYMBOL_REGIONS = 400  # per page: about 80 s of pixel reading
MAX_REGION_POINTS = 2_000  # stroked line-work points in one region
# Regions of paper a scanned page's ink encloses (letters' counters, cells, outlines).
MAX_ENCLOSED_REGIONS = 20_000


class Refused(ValueError):
    """A file the reader will not open, with the reason."""


def read_input(source: BinaryIO) -> bytes:
    """Read a regular input file with a one-byte sentinel beyond the size limit."""
    data = source.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise Refused(f"the file exceeds the limit of {MAX_BYTES:,} bytes")
    return data


def open_pdf(data: bytes) -> pdfium.PdfDocument:
    """The PDF, opened only when its bytes, page count and page sizes are within the limits."""
    if len(data) > MAX_BYTES:
        raise Refused(f"the file is {len(data):,} bytes; the limit is {MAX_BYTES:,}")
    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        if getattr(error, "err_code", None) == pdfium_c.FPDF_ERR_PASSWORD:
            raise Refused("the file is locked by a password") from error
        raise Refused("the file is not a PDF that can be read") from error
    if len(document) > MAX_PAGES:
        raise Refused(f"the file has {len(document)} pages; the limit is {MAX_PAGES}")
    for number, page in enumerate(document, start=1):
        width, height = page.get_size()
        if max(width, height) > MAX_SIDE:
            raise Refused(
                f"page {number} is {width:.0f} x {height:.0f} points; "
                f"the largest sheet read is A0, {MAX_SIDE} points long"
            )
    return document


def check_render(width: float, height: float, dpi: float) -> None:
    """Refuse a render of a page `width` x `height` points at `dpi` over the pixel limit."""
    pixels = (width * dpi / 72) * (height * dpi / 72)
    if pixels > MAX_PIXELS:
        raise Refused(f"a render at {dpi:.0f} dpi would take {pixels:,.0f} pixels")


def check_text_objects(count: int, number: int) -> None:
    """Refuse a page holding more text objects than the limit."""
    if count > MAX_TEXT_OBJECTS:
        raise Refused(
            f"page {number} holds {count:,} text objects; the limit is {MAX_TEXT_OBJECTS:,}"
        )


def check_edges(count: int, number: int) -> None:
    """Refuse a page whose line work holds more straight edges than the limit."""
    if count > MAX_EDGES:
        raise Refused(f"page {number} holds {count:,} straight lines; the limit is {MAX_EDGES:,}")


def check_framing(work: int, number: int) -> None:
    """Refuse a page whose framing search, summed over its texts, has grown past the limit."""
    if work > MAX_FRAMING_WORK:
        raise Refused(f"page {number} needs too much work to find what frames its text")


def check_boxes(count: int) -> None:
    """Refuse a drawn page on which the text detector finds more candidates than the limit."""
    if count > MAX_BOXES:
        raise Refused(f"the page holds {count:,} text candidates; the limit is {MAX_BOXES:,}")


def check_meetings(count: int) -> None:
    """Refuse line work whose lines meet at more points than the limit."""
    if count > MAX_MEETINGS:
        raise Refused(f"the lines meet at {count:,} points; the limit is {MAX_MEETINGS:,}")


def check_symbol_regions(count: int, number: int) -> None:
    """Refuse a page on which more symbol regions would be read than the limit."""
    if count > MAX_SYMBOL_REGIONS:
        raise Refused(
            f"page {number} holds over {MAX_SYMBOL_REGIONS:,} places where symbols are drawn"
        )


def check_region_points(count: int, number: int) -> None:
    """Refuse a symbol region on page `number` whose line work holds more points than the
    limit."""
    if count > MAX_REGION_POINTS:
        raise Refused(f"a symbol drawn on page {number} holds {count:,} points of line work")


def check_enclosed_regions(count: int, number: int) -> None:
    """Refuse a scanned page whose ink encloses more regions of paper than the limit."""
    if count > MAX_ENCLOSED_REGIONS:
        raise Refused(f"page {number} encloses over {MAX_ENCLOSED_REGIONS:,} regions")
