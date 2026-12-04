"""Read selectable PDF text and account for every sheet in the resulting draft."""

import hashlib
from typing import Any, Literal, TypedDict

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from drawing_reader import (
    characters,
    checklist,
    drawn,
    drawn_page,
    form_fields,
    limits,
    tolerance_columns,
)
from drawing_reader import general_tolerances as gt
from drawing_reader.nist_index import UNMAPPED
from drawing_reader.quote_scoring import PageStatus, Status


class PageCoverage(PageStatus):
    reasons: list[str]


class ReviewIssue(TypedDict):
    page: int
    reason: str


class Report(TypedDict):
    schema: Literal[1]
    document_sha256: str | None
    status: Status
    reason: str | None
    pages: list[PageCoverage]
    approval: Literal["review-required"]
    review_issues: list[ReviewIssue]
    checklist: checklist.Checklist | None


def refused(reason: str, digest: str | None = None, page_count: int = 0) -> Report:
    return {
        "schema": 1,
        "document_sha256": digest,
        "status": "refused",
        "reason": reason,
        "pages": [
            {"page": number, "status": "refused", "reasons": [reason]}
            for number in range(1, page_count + 1)
        ],
        "approval": "review-required",
        "review_issues": [],
        "checklist": None,
    }


def coverage(pdf_page: pdfium.PdfPage, page: characters.Page) -> PageCoverage:
    """A page can contain outline or raster lettering alongside selectable text."""
    reasons = []
    visible = [char["text"] for char in page["chars"] if char["visible"] and char["text"].strip()]
    broken = (UNMAPPED, "\ufffd", "\x00")
    readable = [text for text in visible if not any(mark in text for mark in broken)]
    if not readable:
        reasons.append("no readable text")
    if len(readable) != len(visible):
        reasons.append("unreadable characters")
    has_objects = any(
        obj.type != pdfium_c.FPDF_PAGEOBJ_TEXT for obj in pdf_page.get_objects(max_depth=0)
    )
    if has_objects or pdfium_c.FPDFPage_GetAnnotCount(pdf_page.raw) != 0:
        reasons.append("non-text content")
    status: Status = "manual" if not readable else "partial" if reasons else "complete"
    return {"page": page["number"], "status": status, "reasons": reasons}


def review_issues(
    result: checklist.Checklist, panels: list[form_fields.Panel]
) -> list[ReviewIssue]:
    """Find obvious blockers from located entries on their own sheets."""
    units: dict[int, set[str]] = {}
    dimensions: dict[int, list[checklist.Entry]] = {}
    for name in ("items", "sheet_text", "to_classify"):
        for entry in result["lists"][name]:
            if entry["kind"] in ("form text", "form selection"):
                continue
            if entry["kind"] == "dimension" and name == "items":
                dimensions.setdefault(entry["page"], []).append(entry)
            elif "DIMENSION" in entry["text"].upper():
                found = units.setdefault(entry["page"], set())
                if gt.MILLIMETRES.search(entry["text"]):
                    found.add("mm")
                if gt.INCHES.search(entry["text"]):
                    found.add("in")
    issues: list[ReviewIssue] = []
    for page, entries in sorted(dimensions.items()):
        if len(units.get(page, set())) != 1:
            issues.append({"page": page, "reason": "units need review"})
        if any(
            (applied := entry["general_tolerance"]) is not None and "evidence" not in applied
            for entry in entries
        ):
            issues.append({"page": page, "reason": "default tolerance needs source review"})
    issues.extend(
        {"page": page, "reason": "form selection needs review"}
        for page in sorted({panel["page"] for panel in panels if panel["selection"] is None})
    )
    return issues


def read_selectable(
    data: bytes,
    index: dict[str, Any],
    catalogue: dict[str, Any],
    role_url: str | None = None,
) -> Report:
    """Assemble the normal checklist with the character reader and no OCR service. When
    `role_url` is given, undecided word elements (`to_classify`) are classified by the local
    role model (`checklist.classify_roles`)."""
    digest = hashlib.sha256(data).hexdigest() if len(data) <= limits.MAX_BYTES else None
    page_count = 0
    pages: list[characters.Page] = []
    recorded: list[PageCoverage] = []
    tables: dict[int, list[tolerance_columns.Table]] = {}
    panels: list[form_fields.Panel] = []
    try:
        with limits.open_pdf(data) as document:
            page_count = len(document)
            if page_count == 0:
                raise limits.Refused("the drawing has no pages")
            for number in range(1, page_count + 1):
                pdf_page = document[number - 1]
                try:
                    page = characters.read_page(pdf_page, number)
                    recorded.append(coverage(pdf_page, page))
                    page, tables[number], form_panels = form_page(pdf_page, page)
                    panels.extend(form_panels)
                    pages.append(page)
                finally:
                    pdf_page.close()
        result = checklist.from_pages(data, pages, [], index, catalogue)
        finish(result, tables, panels, index)
        if role_url is not None:
            checklist.classify_roles(result, role_url)
    except limits.Refused as error:
        return refused(str(error), digest, page_count)
    except (pdfium.PdfiumError, UnicodeError):
        return refused("some of the drawing could not be read", digest, page_count)

    dropped = {entry["page"] for entry in result["lists"]["dropped"]}
    for state in recorded:
        if state["page"] in dropped:
            state["reasons"].append("text did not match its location")
            if state["status"] == "complete":
                state["status"] = "partial"
    statuses = {state["status"] for state in recorded}
    status: Status = "partial"
    if statuses == {"complete"}:
        status = "complete"
    elif statuses == {"manual"}:
        status = "manual"
    return {
        "schema": 1,
        "document_sha256": digest,
        "status": status,
        "reason": None,
        "pages": recorded,
        "approval": "review-required",
        "review_issues": review_issues(result, panels),
        "checklist": result,
    }


def form_page(
    pdf_page: pdfium.PdfPage, page: characters.Page
) -> tuple[characters.Page, list[tolerance_columns.Table], list[form_fields.Panel]]:
    """A character page with its form's checkbox panels taken out, its column tolerance tables
    (read from the page without the panels) and the panels, as both modes read them."""
    view = drawn.page_view(pdf_page)
    panels = form_fields.read_panels(pdf_page, page, view)
    kept = form_fields.without_panels(page, panels)
    return kept, tolerance_columns.read_tables(pdf_page, kept, view), panels


def finish(
    result: checklist.Checklist,
    tables: dict[int, list[tolerance_columns.Table]],
    panels: list[form_fields.Panel],
    index: dict[str, Any],
) -> None:
    """Apply the printed column tolerances and add the form's visibly selected values."""
    tolerance_columns.apply(result, tables)
    form_fields.add_entries(result, panels, index)


def ocr_checklist(
    data: bytes,
    pages: list[characters.Page],
    found_drawn: list[drawn_page.Drawn],
    index: dict[str, Any],
    catalogue: dict[str, Any],
) -> checklist.Checklist:
    """The OCR mode's checklist: the character pages read as the selectable mode reads them
    (form panels out, column tolerances applied, selected values added), joined with the drawn
    text, which was read with the panels' characters in place so no line is read over them."""
    kept_pages = []
    tables: dict[int, list[tolerance_columns.Table]] = {}
    panels: list[form_fields.Panel] = []
    with limits.open_pdf(data) as document:
        for page in pages:
            pdf_page = document[page["number"] - 1]
            try:
                kept, tables[page["number"]], page_panels = form_page(pdf_page, page)
            finally:
                pdf_page.close()
            kept_pages.append(kept)
            panels.extend(page_panels)
    result = checklist.from_pages(data, kept_pages, found_drawn, index, catalogue)
    finish(result, tables, panels, index)
    return result
