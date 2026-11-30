"""Score quotation proposals against an independent document and evidence key.

A recognised string is only one part of a match. The document, semantic field,
units, scope, qualifiers and each source region must all agree.
"""

import math
import re
from typing import Literal, TypedDict

from drawing_reader.characters import Box

Scope = Literal["printed", "page-default", "document-default"]
Status = Literal["complete", "partial", "manual", "refused", "timed-out"]
PAGE_STATUSES = ("complete", "partial", "manual", "refused", "timed-out")


class Document(TypedDict):
    drawing: str
    revision: str
    sha256: str


class Region(TypedDict):
    page: int
    box: Box


class ReferenceRegion(TypedDict):
    page: int
    printed: str
    required: Box
    allowed: Box


class Claim(TypedDict):
    kind: str
    field: str
    text: str
    unit: str | None
    scope: Scope
    qualifiers: dict[str, str]


class Proposal(Claim):
    evidence: dict[str, Region]


class Requirement(TypedDict):
    id: str
    claim: Claim
    other_spellings: list[str]
    critical: bool
    evidence: dict[str, ReferenceRegion]


class Reference(TypedDict):
    document: Document
    page_boxes: list[Box]
    requirements: list[Requirement]


class PageStatus(TypedDict):
    page: int
    status: Status


class Review(TypedDict):
    document: Document
    pages: list[PageStatus]
    proposals: list[Proposal]


class Rejection(TypedDict):
    proposal_index: int
    reason: Literal[
        "document mismatch",
        "unavailable source page",
        "no matching requirement",
        "ambiguous evidence",
        "duplicate proposal",
    ]


class Score(TypedDict):
    document_matches: bool
    expected: int
    proposed: int
    matched: int
    missing: list[str]
    critical_missing: list[str]
    incomplete_pages: list[int]
    rejected: list[Rejection]
    complete: bool


def _valid_box(box: Box) -> bool:
    return (
        len(box) == 4
        and all(type(point) in (int, float) and math.isfinite(point) for point in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def _covers(outer: Box, inner: Box) -> bool:
    left, bottom, right, top = outer
    return left <= inner[0] and bottom <= inner[1] and right >= inner[2] and top >= inner[3]


def _page_exists(number: int, count: int) -> bool:
    return type(number) is int and 1 <= number <= count


def _check_reference(reference: Reference) -> None:
    document = reference["document"]
    if (
        not document["drawing"].strip()
        or not document["revision"].strip()
        or not re.fullmatch("[0-9a-f]{64}", document["sha256"])
    ):
        raise ValueError("The reference needs a drawing, revision and SHA-256.")
    pages = reference["page_boxes"]
    if not pages or not all(_valid_box(box) for box in pages):
        raise ValueError("The reference needs valid page bounds.")
    if not reference["requirements"]:
        raise ValueError("The reference needs at least one keyed requirement.")
    seen = set()
    for requirement in reference["requirements"]:
        identifier = requirement["id"]
        claim = requirement["claim"]
        if not identifier.strip() or identifier in seen:
            raise ValueError("Reference requirement identifiers must be unique and nonempty.")
        seen.add(identifier)
        if not claim["kind"].strip() or not claim["text"].strip():
            raise ValueError("A reference requirement needs a kind and printed value.")
        regions = requirement["evidence"]
        if "value" not in regions or (claim["unit"] is not None and "units" not in regions):
            raise ValueError("The reference needs evidence for its value and stated units.")
        if claim["scope"] in ("page-default", "document-default"):
            if not {"default_heading", "default_value"} <= regions.keys():
                raise ValueError("The reference needs the heading and value of its default.")
            if claim["scope"] == "page-default":
                value_page = regions["value"]["page"]
                if any(
                    regions[role]["page"] != value_page
                    for role in ("default_heading", "default_value")
                ):
                    raise ValueError("A page default needs both sources on the affected page.")
        for region in regions.values():
            page = region["page"]
            required, allowed = region["required"], region["allowed"]
            if (
                not _page_exists(page, len(pages))
                or not region["printed"].strip()
                or not _valid_box(required)
                or not _valid_box(allowed)
                or not _covers(pages[page - 1], allowed)
                or not _covers(allowed, required)
            ):
                raise ValueError(
                    f"Invalid evidence region in reference requirement {identifier!r}."
                )


def _page_statuses(pages: list[PageStatus], count: int) -> dict[int, Status]:
    result: dict[int, Status] = {}
    for page in pages:
        number, status = page["page"], page["status"]
        if not _page_exists(number, count) or number in result or status not in PAGE_STATUSES:
            raise ValueError("Review page statuses must name unique pages and valid states.")
        result[number] = status
    return result


def _fits_region(source: Region, reference: ReferenceRegion) -> bool:
    box = source["box"]
    return (
        source["page"] == reference["page"]
        and _valid_box(box)
        and _covers(reference["allowed"], box)
        and _covers(box, reference["required"])
    )


def _matches_claim(proposal: Claim, reference: Requirement) -> bool:
    expected = reference["claim"]
    return (
        proposal["kind"] == expected["kind"]
        and proposal["field"] == expected["field"]
        and proposal["unit"] == expected["unit"]
        and proposal["scope"] == expected["scope"]
        and proposal["qualifiers"] == expected["qualifiers"]
        and (
            proposal["text"] == expected["text"] or proposal["text"] in reference["other_spellings"]
        )
    )


def _matches(proposal: Proposal, reference: Requirement) -> bool:
    sources = proposal["evidence"]
    required = reference["evidence"]
    return (
        _matches_claim(proposal, reference)
        and sources.keys() == required.keys()
        and all(_fits_region(sources[role], region) for role, region in required.items())
    )


def score(reference: Reference, review: Review) -> Score:
    """Match each proposal to one independently keyed requirement.

    An unavailable page contributes no matches. Partial pages can contribute
    individual matches and keep the review incomplete. A complete score covers
    every page and requirement with no rejected proposal.
    """
    _check_reference(reference)
    page_count = len(reference["page_boxes"])
    statuses = _page_statuses(review["pages"], page_count)
    available = {number for number, state in statuses.items() if state in ("complete", "partial")}
    incomplete = [
        number for number in range(1, page_count + 1) if statuses.get(number) != "complete"
    ]
    requirements = reference["requirements"]
    document_matches = reference["document"] == review["document"]
    taken: set[str] = set()
    rejected: list[Rejection] = []
    for index, proposal in enumerate(review["proposals"]):
        if not document_matches:
            rejected.append({"proposal_index": index, "reason": "document mismatch"})
            continue
        if any(
            not _page_exists(source["page"], page_count) or source["page"] not in available
            for source in proposal["evidence"].values()
        ):
            rejected.append({"proposal_index": index, "reason": "unavailable source page"})
            continue
        matches = [item["id"] for item in requirements if _matches(proposal, item)]
        if not matches:
            rejected.append({"proposal_index": index, "reason": "no matching requirement"})
        elif len(matches) > 1:
            rejected.append({"proposal_index": index, "reason": "ambiguous evidence"})
        elif matches[0] in taken:
            rejected.append({"proposal_index": index, "reason": "duplicate proposal"})
        else:
            taken.add(matches[0])
    missing = [item["id"] for item in requirements if item["id"] not in taken]
    critical_missing = [
        item["id"] for item in requirements if item["critical"] and item["id"] not in taken
    ]
    return {
        "document_matches": document_matches,
        "expected": len(requirements),
        "proposed": len(review["proposals"]),
        "matched": len(taken),
        "missing": missing,
        "critical_missing": critical_missing,
        "incomplete_pages": incomplete,
        "rejected": rejected,
        "complete": document_matches and not missing and not rejected and not incomplete,
    }
