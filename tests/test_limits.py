"""Files over a limit, malformed or locked are refused before any page is rendered. Each attack
test passes only when the file is refused."""

import pytest

from drawing_reader import limits
from pdf_pages import blank_pdf, locked_pdf


def test_a_drawing_within_every_limit_opens() -> None:
    document = limits.open_pdf(blank_pdf(2, 1190.52, 841.68))
    assert len(document) == 2


def test_a_file_over_the_byte_limit_is_refused_before_it_is_parsed() -> None:
    with pytest.raises(limits.Refused, match="bytes"):
        limits.open_pdf(b"%PDF-1.7\n" + bytes(limits.MAX_BYTES))


def test_a_file_with_too_many_pages_is_refused() -> None:
    with pytest.raises(limits.Refused, match="pages"):
        limits.open_pdf(blank_pdf(limits.MAX_PAGES + 1))


def test_a_page_larger_than_a0_is_refused() -> None:
    with pytest.raises(limits.Refused, match="A0"):
        limits.open_pdf(blank_pdf(1, 612.0, limits.MAX_SIDE + 10))


def test_an_a0_sheet_either_way_round_opens() -> None:
    limits.open_pdf(blank_pdf(1, 2383.9, 3370.4))
    limits.open_pdf(blank_pdf(1, 3370.4, 2383.9))


def test_a_file_that_is_not_a_pdf_is_refused() -> None:
    with pytest.raises(limits.Refused, match="not a PDF"):
        limits.open_pdf(b"<html>not a drawing</html>")


def test_a_truncated_pdf_is_refused() -> None:
    with pytest.raises(limits.Refused, match="not a PDF"):
        limits.open_pdf(blank_pdf(1)[:40])


def test_a_pdf_locked_by_a_password_is_refused() -> None:
    with pytest.raises(limits.Refused, match="locked by a password"):
        limits.open_pdf(locked_pdf())


def test_a_render_over_the_pixel_limit_is_refused() -> None:
    limits.check_render(3370.4, 2383.9, 200)  # A0 at 200 dpi fits
    with pytest.raises(limits.Refused, match="pixels"):
        limits.check_render(3370.4, 2383.9, 300)


def test_a_page_with_too_many_text_objects_is_refused() -> None:
    limits.check_text_objects(limits.MAX_TEXT_OBJECTS, 1)
    with pytest.raises(limits.Refused, match="text objects"):
        limits.check_text_objects(limits.MAX_TEXT_OBJECTS + 1, 1)
