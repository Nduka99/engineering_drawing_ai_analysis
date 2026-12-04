"""What a person reviewing a drawing is shown, as plain data: the reader's report
(`reader.read_selectable`) with each checklist item's place and an evidence crop, each page's
coverage in plain words, and checked explanations by topic, whose every sentence is an item's
printed text under a label code gives it, never written by a model: the local models tested
for this left out printed values or added facts the question did not ask for. Nothing here is
stored."""

import base64
import io
import math
from typing import Any, TypedDict

from drawing_reader import checklist, limits, reader
from drawing_reader.characters import Box

SCALE = 2.0  # renders at 144 dots per inch: a crop's lettering stays legible
PADDING = 6.0  # points of drawing round an item's box in its crop
STATUS = {
    "complete": "Read",
    "partial": "Read, with parts to check",
    "manual": "Not read: check by hand",
    "refused": "Not read",
    "timed-out": "Not read: it took too long",
}
REASONS = {
    "no readable text": (
        "The text is drawn as outlines or scanned, which this service does not read."
    ),
    "unreadable characters": "Some characters use a symbol font the reader cannot decode.",
    "non-text content": (
        "The page also holds drawn lines or images; any lettering in them was not read."
    ),
    "text did not match its location": (
        "Some text did not match where it is printed and was left out."
    ),
}
TOPICS = {
    "title block": "Title block",
    "note": "Notes",
    "dimension": "Dimensions",
    "tolerance": "Geometric tolerances",
    "datum feature": "Datum features",
    "thread": "Threads",
    "hardness": "Hardness",
    "surface texture": "Surface texture",
}
# One item's label under its topic.
LABELS = {
    "note": "Note",
    "dimension": "Dimension",
    "tolerance": "Geometric tolerance",
    "datum feature": "Datum feature",
    "thread": "Thread",
}


class Item(TypedDict):
    id: str
    page: int
    topic: str
    label: str
    text: str
    basic: bool
    evidence: str  # a PNG of the drawing round the item, as a data address


class Page(TypedDict):
    page: int
    status: str
    reasons: list[str]


class Explained(TypedDict):
    topic: str
    sentences: list[str]
    needs_review: bool


class Review(TypedDict):
    status: str
    reason: str | None
    document: str | None
    pages: list[Page]
    issues: list[str]
    items: list[Item]
    explanations: list[Explained]


def plain(reason: str) -> str:
    return REASONS.get(reason, reason[:1].upper() + reason[1:] + ".")


def topic_of(entry: checklist.Entry) -> str:
    return TOPICS.get(entry["kind"], entry["kind"][:1].upper() + entry["kind"][1:])


def label_of(entry: checklist.Entry) -> str:
    """The item's own heading: its title-block field as printed, or its topic."""
    if entry["kind"] == "title block" and entry["field"]:
        field = entry["field"]
        return field[:1].upper() + field[1:].lower()
    return LABELS.get(entry["kind"], topic_of(entry))


def sentence(entry: checklist.Entry) -> str:
    """The checked wording of one item: its printed text, exactly, under its label."""
    suffix = " (basic)" if entry["basic"] else ""
    return f"{label_of(entry)}: {entry['text']}{suffix}"


def crop_box(box: Box, size: tuple[float, float], image: tuple[int, int]) -> tuple[int, ...]:
    """A page box (points from the bottom) as image pixels from the top, padded and clamped to
    a valid non-empty rectangle inside the rendered page."""
    left, bottom, right, top = box
    width, height = size
    px, py = image
    x0 = max(0, min(px - 1, math.floor((left - PADDING) * px / width)))
    y0 = max(0, min(py - 1, math.floor((height - top - PADDING) * py / height)))
    x1 = max(x0 + 1, min(px, math.ceil((right + PADDING) * px / width)))
    y1 = max(y0 + 1, min(py, math.ceil((height - bottom + PADDING) * py / height)))
    return (x0, y0, x1, y1)


def crops(data: bytes, entries: list[checklist.Entry]) -> list[str]:
    """Each entry's evidence: the drawing round its box, rendered in unrotated page space to
    match the character reader's boxes and turned upright for display."""
    found = []
    with limits.open_pdf(data) as document:
        renders: dict[int, Any] = {}
        for entry in entries:
            number = entry["page"]
            if number not in renders:
                page = document[number - 1]
                rotation = page.get_rotation() % 360
                page.set_rotation(0)
                width, height = page.get_size()
                limits.check_render(width, height, 72 * SCALE)
                renders[number] = ((width, height), page.render(scale=SCALE).to_pil(), rotation)
                page.close()
            size, image, rotation = renders[number]
            excerpt = image.crop(crop_box(entry["box"], size, image.size))
            if rotation == 90:
                excerpt = excerpt.rotate(-90, expand=True)
            elif rotation == 180:
                excerpt = excerpt.rotate(180)
            elif rotation == 270:
                excerpt = excerpt.rotate(90, expand=True)
            output = io.BytesIO()
            excerpt.save(output, format="PNG", optimize=True)
            found.append("data:image/png;base64," + base64.b64encode(output.getvalue()).decode())
    return found


def explained(entries: list[checklist.Entry]) -> list[Explained]:
    """The items grouped by topic, each topic's sentences in the drawing's order (`sentence`):
    a checked explanation, every word of it the drawing's printed text or code's label. All of it
    needs review until a person confirms each item."""
    found: dict[str, list[str]] = {}
    for entry in entries:
        found.setdefault(topic_of(entry), []).append(sentence(entry))
    return [
        {"topic": topic, "sentences": lines, "needs_review": True}
        for topic, lines in sorted(found.items())
    ]


def review(data: bytes, report: reader.Report) -> Review:
    """The report as a reviewer is shown it."""
    pages: list[Page] = [
        {
            "page": state["page"],
            "status": STATUS[state["status"]],
            "reasons": [plain(reason) for reason in state["reasons"]],
        }
        for state in report["pages"]
    ]
    issues = [
        f"Page {issue['page']}: {plain(issue['reason'])}" for issue in report["review_issues"]
    ]
    result = report["checklist"]
    entries = result["lists"]["items"] if result is not None else []
    evidence = crops(data, entries) if entries else []
    items: list[Item] = [
        {
            "id": f"item-{index}",
            "page": entry["page"],
            "topic": topic_of(entry),
            "label": label_of(entry),
            "text": entry["text"],
            "basic": entry["basic"],
            "evidence": evidence[index],
        }
        for index, entry in enumerate(entries)
    ]
    return {
        "status": STATUS[report["status"]],
        "reason": plain(report["reason"]) if report["reason"] else None,
        "document": report["document_sha256"],
        "pages": pages,
        "issues": issues,
        "items": items,
        "explanations": explained(entries),
    }
