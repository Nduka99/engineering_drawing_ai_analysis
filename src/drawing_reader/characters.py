"""Read the text a drawing's PDF holds as characters: each text object's text, type size,
direction, place and whether a reader sees it, and each character with its box for the location
check. Pages are read unrotated, so every box is in the page's own points (y up).

Visibility is copied from the author's Lime Green assistant
(github.com/Nduka99/lime_green_ai_assistant, `limespec/visibility.py`, MIT; first written for the
author's PetroKnowledge, github.com/Nduka99/nnpc_ai_assistant): text is visible when its centre lies
on the page and drawing the page's text changes the page inside its box (the page drawn with and
without its text objects). Text that draws nothing itself (invisible render mode, or a Type 3 font)
is a layer over another rendition of it (outlines, a scan) and is visible where the page has ink.
Clipped, covered, white and off-page text is not visible. Changed here: the test is made per text
object rather than per word; pages are drawn unrotated so boxes map straight to pixels; and text
must draw in an ink colour (its fill or stroke, as its render mode uses them), because white text
laid over another text's ink changes the drawn page without showing anything a reader could read.
Its limit is kept for the rest: the test looks inside the object's box, so dark text printed over
other text is taken as visible.

Characters set in AutoCAD's AIGDT font are the font's keyboard codes. They are decoded through
`nist_index.GLYPHS`, the map read from NIST's spreadsheet, which writes the same font as
private-use codes 0xF000 plus the keyboard code.
"""

import ctypes
import math
from typing import Any, TypedDict

import numpy as np
import pypdfium2.raw as pdfium_c

from drawing_reader import limits
from drawing_reader.nist_index import GLYPHS, UNMAPPED, symbols

Point = tuple[float, float]
Box = tuple[float, float, float, float]  # left, bottom, right, top in points, y up

INK = 200  # a grey level (0 black, 255 white) darker than this is ink
SCALE = 2.0  # pages are drawn at 144 dpi for the visibility test
SYMBOL_FONT = "AIGDT"  # AutoCAD's GD&T font, the one symbol font with a known map
PRIVATE_USE = 0xF000


class TextObject(TypedDict):
    """One text object as the page draws it."""

    text: str
    symbol: bool  # set in a GD&T symbol font
    size: float  # type height in points
    direction: Point  # unit vector along the baseline
    up: Point  # unit vector up the letters
    origin: Point  # where the baseline starts
    corners: list[Point]  # the object's own box, its four corners on the page
    box: Box
    visible: bool


class Char(TypedDict):
    """One character as pdfium's text page reads it; spacing pdfium adds is left out."""

    text: str
    box: Box
    visible: bool
    obj: int  # the index of the text object that draws it


class Page(TypedDict):
    number: int
    size: Point
    objects: list[TextObject]
    chars: list[Char]


def read(data: bytes) -> list[Page]:
    """Every page of a PDF, refused before any rendering if the file breaks a limit."""
    document = limits.open_pdf(data)
    return [read_page(page, number) for number, page in enumerate(document, start=1)]


def read_page(page: Any, number: int) -> Page:
    page.set_rotation(0)
    width, height = page.get_size()
    handles = list(page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_TEXT], max_depth=5))
    limits.check_text_objects(len(handles), number)
    textpage = page.get_textpage()
    objects = [described(textpage, handle) for handle in handles]
    layers = [is_layer(handle) for handle in handles]
    inked = [draws_ink(handle) for handle in handles]
    seen = [False] * len(handles)
    if handles:
        limits.check_render(width, height, 72 * SCALE)
        drawn, text_ink = drawings(page, handles)
        for index, obj in enumerate(objects):
            shows = visible(obj["box"], (width, height), drawn, text_ink, layers[index])
            seen[index] = shows and (layers[index] or inked[index])
    for index, obj in enumerate(objects):
        obj["visible"] = seen[index]
    chars = characters(textpage, handles, objects)
    textpage.close()
    return {"number": number, "size": (width, height), "objects": objects, "chars": chars}


def object_text(textpage: Any, handle: Any) -> str:
    length = pdfium_c.FPDFTextObj_GetText(handle.raw, textpage.raw, None, 0)
    buffer = (ctypes.c_ushort * length)()
    pdfium_c.FPDFTextObj_GetText(handle.raw, textpage.raw, buffer, length)
    return bytes(buffer).decode("utf-16-le").split("\x00")[0]


def font_name(handle: Any) -> str:
    font = pdfium_c.FPDFTextObj_GetFont(handle.raw)
    length = pdfium_c.FPDFFont_GetBaseFontName(font, None, 0)
    buffer = ctypes.create_string_buffer(max(length, 1))
    pdfium_c.FPDFFont_GetBaseFontName(font, buffer, length)
    return buffer.value.decode("latin-1")


def is_layer(handle: Any) -> bool:
    """Whether the object's text draws nothing itself: invisible text, or a Type 3 font, the
    only font type with no BaseFont (PDF 32000-1, 9.6.5)."""
    mode = pdfium_c.FPDFTextObj_GetTextRenderMode(handle.raw)
    if mode == pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE:
        return True
    font = pdfium_c.FPDFTextObj_GetFont(handle.raw)
    return bool(pdfium_c.FPDFFont_GetBaseFontName(font, None, 0) <= 1)  # "" and NUL


def is_ink(red: int, green: int, blue: int, alpha: int) -> bool:
    """Whether a colour prints darker than INK on white paper (ITU-R BT.601 luma weights)."""
    return alpha > 0 and 0.299 * red + 0.587 * green + 0.114 * blue < INK


def draws_ink(handle: Any) -> bool:
    """Whether the object's text is painted in an ink colour: its fill colour when its render
    mode fills, its stroke colour when it strokes (PDF 32000-1, table 106)."""
    mode = pdfium_c.FPDFTextObj_GetTextRenderMode(handle.raw)
    channels = [ctypes.c_uint() for _ in range(4)]
    pointers = [ctypes.byref(channel) for channel in channels]
    if mode in (0, 2, 4, 6) and pdfium_c.FPDFPageObj_GetFillColor(handle.raw, *pointers):
        if is_ink(*(channel.value for channel in channels)):
            return True
    if mode in (1, 2, 5, 6) and pdfium_c.FPDFPageObj_GetStrokeColor(handle.raw, *pointers):
        if is_ink(*(channel.value for channel in channels)):
            return True
    return False


def decoded(text: str, symbol: bool) -> str:
    """The text with a symbol font's keyboard codes and any private-use codes read as the
    symbols they draw."""
    if symbol:
        out = []
        for char in text:
            if char.isspace():
                out.append(char)
                continue
            code = char if ord(char) >= PRIVATE_USE else chr(PRIVATE_USE + ord(char))
            out.append(GLYPHS.get(code, UNMAPPED))
        text = "".join(out)
    return symbols(text)


def unit(x: float, y: float) -> Point:
    length = math.hypot(x, y) or 1.0
    return (x / length, y / length)


def described(textpage: Any, handle: Any) -> TextObject:
    a, b, c, d, e, f = handle.get_matrix().get()
    font_size = ctypes.c_float()
    pdfium_c.FPDFTextObj_GetFontSize(handle.raw, ctypes.byref(font_size))
    quad = pdfium_c.FS_QUADPOINTSF()
    pdfium_c.FPDFPageObj_GetRotatedBounds(handle.raw, ctypes.byref(quad))
    corners = [(quad.x1, quad.y1), (quad.x2, quad.y2), (quad.x3, quad.y3), (quad.x4, quad.y4)]
    symbol = SYMBOL_FONT in font_name(handle).upper()
    return {
        "text": decoded(object_text(textpage, handle), symbol),
        "symbol": symbol,
        "size": font_size.value * math.hypot(c, d),
        "direction": unit(a, b),
        "up": unit(c, d),
        "origin": (e, f),
        "corners": corners,
        "box": tuple(handle.get_bounds()),
        "visible": False,
    }


def rendered(page: Any) -> np.ndarray:
    bitmap = page.render(scale=SCALE, grayscale=True)
    pixels: np.ndarray = np.array(bitmap.to_numpy()).reshape(bitmap.height, bitmap.width)
    return pixels.astype(np.int16)


def drawings(page: Any, handles: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """The page drawn in grey at SCALE, and what its text draws on it: the difference from the
    page drawn with every text object temporarily invisible."""
    drawn = rendered(page)
    modes = [pdfium_c.FPDFTextObj_GetTextRenderMode(handle.raw) for handle in handles]
    try:
        for handle in handles:
            pdfium_c.FPDFTextObj_SetTextRenderMode(
                handle.raw, pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE
            )
        bare = rendered(page)
    finally:
        for handle, mode in zip(handles, modes, strict=True):
            pdfium_c.FPDFTextObj_SetTextRenderMode(handle.raw, mode)
    return drawn, np.abs(drawn - bare)


def visible(box: Box, size: Point, drawn: np.ndarray, text_ink: np.ndarray, layer: bool) -> bool:
    """Whether a reader sees text in `box`: its centre lies on the page, and its text changes
    the drawn page inside the box, or (a layer) the page has ink there."""
    left, bottom, right, top = box
    width, height = size
    if not (0 <= (left + right) / 2 <= width and 0 <= (bottom + top) / 2 <= height):
        return False
    rows, cols = drawn.shape
    x0 = max(0, int(left * SCALE))
    x1 = min(cols, int(right * SCALE) + 1)
    y0 = max(0, int((height - top) * SCALE))
    y1 = min(rows, int((height - bottom) * SCALE) + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    if text_ink[y0:y1, x0:x1].max() > 0:
        return True
    return layer and bool(drawn[y0:y1, x0:x1].min() < INK)


def address(pointer: Any) -> int | None:
    value: int | None = ctypes.cast(pointer, ctypes.c_void_p).value
    return value


def characters(textpage: Any, handles: list[Any], objects: list[TextObject]) -> list[Char]:
    """Each character pdfium's text page reads, decoded by its object's font and marked visible
    as its object is. Spacing pdfium generates between objects is left out."""
    owner = {address(handle.raw): index for index, handle in enumerate(handles)}
    chars: list[Char] = []
    for index in range(textpage.count_chars()):
        if pdfium_c.FPDFText_IsGenerated(textpage.raw, index) == 1:
            continue
        found = owner.get(address(pdfium_c.FPDFText_GetTextObject(textpage.raw, index)))
        if found is None:
            continue
        text = chr(pdfium_c.FPDFText_GetUnicode(textpage.raw, index))
        obj = objects[found]
        chars.append(
            {
                "text": decoded(text, obj["symbol"]),
                "box": tuple(textpage.get_charbox(index)),
                "visible": obj["visible"],
                "obj": found,
            }
        )
    return chars
