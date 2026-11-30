"""Contracts for a local drawing review through the normal command."""

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest
from PIL import Image

from drawing_reader import characters, checklist, limits
from drawing_reader.location import CharIndex
from pdf_pages import Placed, add_text, blank_pdf, locked_pdf, saved, text_pdf

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/read_drawing.py"
UNITS: Placed = {"text": "DIMENSIONS IN MILLIMETRES", "x": 20, "y": 20}
INCHES: Placed = {"text": "DIMENSIONS IN INCHES", "x": 20, "y": 45}
DIMENSION: Placed = {"text": "12.50 ±0.10", "x": 20, "y": 180}
NOMINAL: Placed = {**DIMENSION, "text": "12.50"}
LABEL: Placed = {"text": "SYNTHETIC REVIEW SHEET", "x": 20, "y": 270}
CATALOGUE: dict[str, list[str]] = {"eccn_headings": [], "uk_dual_use_entries": []}


def command(path: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path), *options],
        cwd=ROOT,
        env={**os.environ, "LLAMA_SERVER": str(path.with_name("server-not-installed.exe"))},
        capture_output=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )


def test_normal_command_reads_a_selectable_sheet_without_ocr(tmp_path: Path) -> None:
    data = text_pdf([LABEL, DIMENSION, UNITS])
    path = tmp_path / "drawing.pdf"
    path.write_bytes(data)
    result = command(path, "--mode", "selectable")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["schema"] == 1
    assert report["document_sha256"] == hashlib.sha256(data).hexdigest()
    assert report["status"] == "complete"
    assert report["pages"] == [{"page": 1, "status": "complete", "reasons": []}]
    assert report["approval"] == "review-required"
    assert report["review_issues"] == []
    assert report["checklist"]["lists"]["items"][0]["text"] == DIMENSION["text"]
    assert report["checklist"] == json.loads(json.dumps(checklist.read(data, {}, CATALOGUE)))

    from drawing_reader import reader

    assert report == json.loads(json.dumps(reader.read_selectable(data, {}, CATALOGUE)))


def mixed_pdf(content: str) -> bytes:
    with pdfium.PdfDocument.new() as document:
        first = document.new_page(400, 300)
        second = document.new_page(400, 300)
        for entry in (LABEL, DIMENSION, UNITS):
            add_text(document, first, entry)
        if content == "path":
            mark = pdfium_c.FPDFPageObj_CreateNewPath(180, 120)
            pdfium_c.FPDFPath_LineTo(mark, 190, 140)
            pdfium_c.FPDFPath_SetDrawMode(mark, pdfium_c.FPDF_FILLMODE_NONE, True)
            pdfium_c.FPDFPage_InsertObject(first.raw, mark)
        if content == "image":
            image = pdfium.PdfImage.new(document)
            bitmap = pdfium.PdfBitmap.from_pil(Image.new("RGB", (8, 8), "black"))
            image.set_bitmap(bitmap)
            image.set_matrix(pdfium.PdfMatrix(8, 0, 0, 8, 180, 120))
            first.insert_obj(image)
        if content == "note":
            annot = pdfium_c.FPDFPage_CreateAnnot(first.raw, pdfium_c.FPDF_ANNOT_TEXT)
            rect = pdfium_c.FS_RECTF(180, 140, 195, 120)
            pdfium_c.FPDFAnnot_SetRect(annot, rect)
            pdfium_c.FPDFPage_CloseAnnot(annot)
        if content == "opposite-page-units":
            add_text(document, second, INCHES)
        first.gen_content()
        second.gen_content()
        return saved(document)


@pytest.mark.parametrize(
    ("content", "statuses", "reason"),
    [
        ("blank", ["complete", "manual"], "no readable text"),
        ("path", ["partial", "manual"], "non-text content"),
        ("image", ["partial", "manual"], "non-text content"),
        ("note", ["partial", "manual"], "non-text content"),
    ],
)
def test_each_sheet_must_be_accounted_for(
    content: str, statuses: list[str], reason: str, tmp_path: Path
) -> None:
    path = tmp_path / "drawing.pdf"
    output = tmp_path / "result.json"
    path.write_bytes(mixed_pdf(content))
    result = command(path, "--mode", "selectable", "--out", str(output))
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "partial"
    assert [page["page"] for page in report["pages"]] == [1, 2]
    assert [page["status"] for page in report["pages"]] == statuses
    assert reason in {reason for page in report["pages"] for reason in page["reasons"]}
    assert report["checklist"]["lists"]["items"][0]["text"] == DIMENSION["text"]
    assert report["approval"] == "review-required"


def test_a_blank_drawing_is_manual() -> None:
    from drawing_reader import reader

    report = reader.read_selectable(blank_pdf(1, 400, 300), {}, CATALOGUE)
    assert report["status"] == "manual"
    assert report["pages"] == [{"page": 1, "status": "manual", "reasons": ["no readable text"]}]


@pytest.mark.parametrize("data", [b"not a PDF", locked_pdf()], ids=["malformed", "password"])
def test_invalid_input_produces_a_refused_report(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "drawing.pdf"
    path.write_bytes(data)
    result = command(path, "--mode", "selectable")
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "refused"
    assert report["document_sha256"] == hashlib.sha256(data).hexdigest()
    assert report["checklist"] is None
    assert report["approval"] == "review-required"


def test_oversized_input_is_refused_after_only_one_bounded_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ObservedFile(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            assert size == 9
            return super().read(size)

    monkeypatch.setattr(limits, "MAX_BYTES", 8)
    assert limits.read_input(ObservedFile(b"12345678")) == b"12345678"
    with pytest.raises(limits.Refused, match="8"):
        limits.read_input(ObservedFile(b"123456789" * 10))


def test_the_normal_command_refuses_an_oversized_file_before_matching_any_page(
    tmp_path: Path,
) -> None:
    path = tmp_path / "drawing.pdf"
    with path.open("wb") as file:
        file.write(text_pdf([LABEL, DIMENSION, UNITS]))
        file.truncate(limits.MAX_BYTES + 1)
    result = command(path, "--mode", "selectable")
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "refused"
    assert report["document_sha256"] is None
    assert report["checklist"] is None and report["pages"] == []
    assert "bytes" in report["reason"]


def test_a_structure_limit_returns_a_refusal_from_the_same_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from drawing_reader import reader

    def refuse(*_args: object) -> None:
        raise limits.Refused("synthetic structure limit")

    monkeypatch.setattr(checklist, "from_pages", refuse)
    report = reader.read_selectable(text_pdf([LABEL, DIMENSION, UNITS]), {}, CATALOGUE)
    assert report["status"] == "refused"
    assert report["reason"] == "synthetic structure limit"
    assert report["checklist"] is None
    assert [page["status"] for page in report["pages"]] == ["refused"]


def test_unreadable_characters_prevent_complete_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    from drawing_reader import reader

    read_original = characters.read_page

    def substitute_character(page: pdfium.PdfPage, number: int) -> characters.Page:
        result = read_original(page, number)
        result["chars"][0]["text"] = "\ufffd"
        return result

    monkeypatch.setattr(characters, "read_page", substitute_character)
    report = reader.read_selectable(text_pdf([LABEL, DIMENSION, UNITS]), {}, CATALOGUE)
    assert report["status"] == "partial"
    assert "unreadable characters" in report["pages"][0]["reasons"]


def test_a_location_check_drop_prevents_complete_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    from drawing_reader import reader

    located_original = checklist.located

    def mismatch(entry: checklist.Entry, chars: list[characters.Char], index: CharIndex) -> bool:
        return entry["kind"] != "dimension" and located_original(entry, chars, index)

    monkeypatch.setattr(checklist, "located", mismatch)
    report = reader.read_selectable(text_pdf([LABEL, DIMENSION, UNITS]), {}, CATALOGUE)
    assert report["status"] == "partial"
    assert report["pages"][0]["reasons"] == ["text did not match its location"]


@pytest.mark.parametrize(
    ("units", "text", "expected"),
    [
        ([], DIMENSION, "units need review"),
        ([UNITS, INCHES], DIMENSION, "units need review"),
        (
            [{**UNITS, "text": "DIMENSIONS IN MILLIMETRES AND INCHES"}],
            DIMENSION,
            "units need review",
        ),
        ([UNITS], NOMINAL, "default tolerance needs source review"),
    ],
)
def test_unverified_units_or_tolerance_are_flagged_for_review(
    units: list[Placed], text: Placed, expected: str
) -> None:
    from drawing_reader import reader

    report = reader.read_selectable(text_pdf([LABEL, text, *units]), {}, CATALOGUE)
    assert {"page": 1, "reason": expected} in report["review_issues"]
    assert report["approval"] == "review-required"


def test_units_from_another_page_create_no_unit_conflict_here() -> None:
    from drawing_reader import reader

    report = reader.read_selectable(mixed_pdf("opposite-page-units"), {}, CATALOGUE)
    assert report["review_issues"] == []


def test_ocr_command_requires_a_server_pin(tmp_path: Path) -> None:
    path = tmp_path / "drawing.pdf"
    path.write_bytes(text_pdf([LABEL, DIMENSION, UNITS]))
    result = command(path, "--mode", "ocr")
    assert result.returncode == 1
    assert "--server-sha256" in result.stderr


def test_output_cannot_overwrite_the_input_drawing(tmp_path: Path) -> None:
    path = tmp_path / "drawing.pdf"
    data = text_pdf([LABEL, DIMENSION, UNITS])
    path.write_bytes(data)
    result = command(path, "--mode", "selectable", "--out", str(path))
    assert result.returncode != 0
    assert path.read_bytes() == data


def test_a_refusal_cannot_write_a_result_at_the_input_path(tmp_path: Path) -> None:
    path = tmp_path / "missing-drawing.pdf"
    result = command(path, "--mode", "selectable", "--out", str(path))
    assert result.returncode != 0
    assert not path.exists()
