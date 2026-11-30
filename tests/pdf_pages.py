"""Small PDFs built with pdfium for tests: pages of a chosen size, and text placed, coloured,
hidden or covered exactly as a test needs."""

import ctypes
import io
from typing import TypedDict

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c


class Placed(TypedDict, total=False):
    """One text object: its text and baseline origin, and optionally its size, fill colour,
    render mode and matrix (a, b, c, d) about the origin."""

    text: str
    x: float
    y: float
    size: float
    rgb: tuple[int, int, int]
    mode: int
    matrix: tuple[float, float, float, float]


def saved(document: pdfium.PdfDocument) -> bytes:
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def blank_pdf(pages: int, width: float = 612.0, height: float = 792.0) -> bytes:
    document = pdfium.PdfDocument.new()
    for _ in range(pages):
        document.new_page(width, height)
    return saved(document)


def add_text(document: pdfium.PdfDocument, page: pdfium.PdfPage, placed: Placed) -> None:
    size = placed.get("size", 12.0)
    obj = pdfium_c.FPDFPageObj_NewTextObj(document.raw, b"Helvetica", ctypes.c_float(size))
    buffer = ctypes.create_string_buffer((placed["text"] + "\x00").encode("utf-16-le"))
    pdfium_c.FPDFText_SetText(obj, ctypes.cast(buffer, ctypes.POINTER(pdfium_c.FPDF_WCHAR)))
    a, b, c, d = placed.get("matrix", (1.0, 0.0, 0.0, 1.0))
    pdfium_c.FPDFPageObj_Transform(obj, a, b, c, d, placed["x"], placed["y"])
    red, green, blue = placed.get("rgb", (0, 0, 0))
    pdfium_c.FPDFPageObj_SetFillColor(obj, red, green, blue, 255)
    if "mode" in placed:
        pdfium_c.FPDFTextObj_SetTextRenderMode(obj, placed["mode"])
    pdfium_c.FPDFPage_InsertObject(page.raw, obj)


class Drawn(TypedDict, total=False):
    """One path: its points, and whether it is closed, stroked, filled or dashed."""

    points: list[tuple[float, float]]
    closed: bool
    stroke: bool
    fill: bool
    dashed: bool


def paths_pdf(paths: list[Drawn], width: float = 612.0, height: float = 792.0) -> bytes:
    """A one-page PDF holding only the given paths, black."""
    document = pdfium.PdfDocument.new()
    page = document.new_page(width, height)
    for drawn in paths:
        (x, y), *rest = drawn["points"]
        path = pdfium_c.FPDFPageObj_CreateNewPath(x, y)
        for x, y in rest:
            pdfium_c.FPDFPath_LineTo(path, x, y)
        if drawn.get("closed", False):
            pdfium_c.FPDFPath_Close(path)
        fill = pdfium_c.FPDF_FILLMODE_ALTERNATE if drawn.get("fill", False) else 0
        pdfium_c.FPDFPath_SetDrawMode(path, fill, drawn.get("stroke", True))
        pdfium_c.FPDFPageObj_SetStrokeColor(path, 0, 0, 0, 255)
        pdfium_c.FPDFPageObj_SetFillColor(path, 0, 0, 0, 255)
        if drawn.get("dashed", False):
            dashes = (ctypes.c_float * 2)(3.0, 1.5)
            pdfium_c.FPDFPageObj_SetDashArray(path, dashes, 2, 0.0)
        pdfium_c.FPDFPage_InsertObject(page.raw, path)
    page.gen_content()
    return saved(document)


def add_white_box(page: pdfium.PdfPage, box: tuple[float, float, float, float]) -> None:
    """An opaque white rectangle drawn over whatever is under it."""
    left, bottom, right, top = box
    rect = pdfium_c.FPDFPageObj_CreateNewRect(left, bottom, right - left, top - bottom)
    pdfium_c.FPDFPageObj_SetFillColor(rect, 255, 255, 255, 255)
    pdfium_c.FPDFPath_SetDrawMode(rect, pdfium_c.FPDF_FILLMODE_ALTERNATE, False)
    pdfium_c.FPDFPage_InsertObject(page.raw, rect)


def text_pdf(
    texts: list[Placed],
    width: float = 400.0,
    height: float = 300.0,
    covers: list[tuple[float, float, float, float]] | None = None,
    clip: tuple[float, float, float, float] | None = None,
) -> bytes:
    """One page holding the texts, then white boxes over `covers`, all clipped to `clip`."""
    document = pdfium.PdfDocument.new()
    page = document.new_page(width, height)
    for placed in texts:
        add_text(document, page, placed)
    for box in covers or []:
        add_white_box(page, box)
    pdfium_c.FPDFPage_GenerateContent(page.raw)
    # The clip wraps the content stream already written; generating content after it would drop it.
    if clip is not None:
        path = pdfium_c.FPDF_CreateClipPath(*clip)
        pdfium_c.FPDFPage_InsertClipPath(page.raw, path)
        pdfium_c.FPDF_DestroyClipPath(path)
    return saved(document)


def locked_pdf() -> bytes:
    """A one-page PDF under the standard security handler whose user password is not empty,
    so it cannot be opened without the password. The /U entry is arbitrary bytes, which no
    empty password produces (PDF 32000-1, 7.6.3.4)."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
        b"<< /Filter /Standard /V 1 /R 2 /O <"
        + b"41" * 32
        + b"> /U <"
        + b"42" * 32
        + b"> /P -4 >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R /Encrypt 4 0 R /ID [<00> <00>] >>\n" % (
        len(objects) + 1
    )
    out += b"startxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)
