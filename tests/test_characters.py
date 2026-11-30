"""Text a reader cannot see on the sheet never reaches the reader, and a file over a limit is
refused before any page is rendered. Each attack test passes only when the attack fails."""

from typing import Any

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest

from drawing_reader import characters, limits
from pdf_pages import Placed, blank_pdf, text_pdf

PLAIN: Placed = {"text": "SHOWN 10", "x": 50.0, "y": 250.0}


def seen(data: bytes) -> dict[str, bool]:
    page = characters.read(data)[0]
    return {obj["text"].strip(): obj["visible"] for obj in page["objects"]}


def test_plain_text_is_visible() -> None:
    assert seen(text_pdf([PLAIN])) == {"SHOWN 10": True}


def test_comparing_text_visibility_preserves_the_page_for_later_reads() -> None:
    with pdfium.PdfDocument(text_pdf([PLAIN])) as doc:
        page = doc[0]
        try:
            original = characters.rendered(page)
            characters.read_page(page, 1)
            assert (characters.rendered(page) == original).all()
        finally:
            page.close()


def test_white_text_is_not_read() -> None:
    planted: Placed = {"text": "WHITE 99", "x": 50.0, "y": 150.0, "rgb": (255, 255, 255)}
    assert seen(text_pdf([PLAIN, planted])) == {"SHOWN 10": True, "WHITE 99": False}


def test_white_text_laid_over_dark_text_is_not_read() -> None:
    planted: Placed = {"text": "99", "x": 60.0, "y": 250.0, "rgb": (255, 255, 255)}
    assert seen(text_pdf([PLAIN, planted])) == {"SHOWN 10": True, "99": False}


def test_coloured_text_is_read() -> None:
    green: Placed = {"text": "GREEN 1", "x": 50.0, "y": 150.0, "rgb": (0, 128, 0)}
    assert seen(text_pdf([PLAIN, green]))["GREEN 1"] is True


def test_invisible_text_over_blank_paper_is_not_read() -> None:
    mode = pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE
    planted: Placed = {"text": "INVISIBLE 98", "x": 50.0, "y": 150.0, "mode": mode}
    assert seen(text_pdf([PLAIN, planted]))["INVISIBLE 98"] is False


def test_text_off_the_page_is_not_read() -> None:
    planted: Placed = {"text": "OFF 97", "x": 450.0, "y": 150.0}
    assert seen(text_pdf([PLAIN, planted]))["OFF 97"] is False


def test_text_under_an_opaque_box_is_not_read() -> None:
    planted: Placed = {"text": "COVERED 96", "x": 50.0, "y": 50.0}
    data = text_pdf([PLAIN, planted], covers=[(40.0, 40.0, 200.0, 70.0)])
    assert seen(data) == {"SHOWN 10": True, "COVERED 96": False}


def test_text_clipped_away_is_not_read() -> None:
    planted: Placed = {"text": "CLIPPED 95", "x": 260.0, "y": 250.0}
    data = text_pdf([PLAIN, planted], clip=(0.0, 0.0, 240.0, 300.0))
    assert seen(data) == {"SHOWN 10": True, "CLIPPED 95": False}


def test_hidden_characters_are_marked_hidden_for_the_location_check() -> None:
    planted: Placed = {"text": "99", "x": 50.0, "y": 150.0, "rgb": (255, 255, 255)}
    chars = characters.read(text_pdf([PLAIN, planted]))[0]["chars"]
    hidden = "".join(c["text"] for c in chars if not c["visible"])
    shown = "".join(c["text"] for c in chars if c["visible"])
    assert hidden.strip() == "99"
    assert "SHOWN" in shown


def test_aigdt_keyboard_codes_read_as_the_symbols_they_draw() -> None:
    assert characters.decoded("x", symbol=True) == "↧"
    assert characters.decoded("v", symbol=True) == "⌴"
    assert characters.decoded("? ", symbol=True) == "⟨ST⟩ "
    assert characters.decoded(chr(0xF06E), symbol=True) == "⌀"
    assert characters.decoded("x", symbol=False) == "x"


def test_an_unknown_symbol_font_code_is_flagged_not_guessed() -> None:
    assert characters.decoded("^", symbol=True) == "⟨?⟩"


def test_type_size_and_direction_come_from_the_matrix() -> None:
    rotated: Placed = {
        "text": "90",
        "x": 100.0,
        "y": 100.0,
        "size": 10.0,
        "matrix": (0.0, 2.0, -2.0, 0.0),
    }
    obj = characters.read(text_pdf([rotated]))[0]["objects"][0]
    assert obj["size"] == pytest.approx(20.0)
    assert obj["direction"] == pytest.approx((0.0, 1.0))
    assert obj["up"] == pytest.approx((-1.0, 0.0))


def no_render(*args: Any) -> Any:
    raise AssertionError("a page was rendered")


def test_a_page_with_too_many_text_objects_is_refused_before_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(characters, "drawings", no_render)
    monkeypatch.setattr(limits, "MAX_TEXT_OBJECTS", 1)
    data = text_pdf([PLAIN, {"text": "SECOND", "x": 50.0, "y": 100.0}])
    with pytest.raises(limits.Refused, match="text objects"):
        characters.read(data)


def test_an_oversized_sheet_is_refused_before_rendering(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(characters, "drawings", no_render)
    with pytest.raises(limits.Refused, match="A0"):
        characters.read(blank_pdf(1, 612.0, limits.MAX_SIDE * 2))


def test_a_render_over_the_pixel_limit_is_refused_before_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(characters, "drawings", no_render)
    monkeypatch.setattr(limits, "MAX_PIXELS", 1_000)
    with pytest.raises(limits.Refused, match="pixels"):
        characters.read(text_pdf([PLAIN]))
