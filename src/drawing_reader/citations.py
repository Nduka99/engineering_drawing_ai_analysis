"""Specification citations read in code: every document a note or title-block value invokes by
its number, with the publisher's own classification of that document.

A citation is found by its family's numbering form. The forms were measured, not guessed, on
public sources: Airbus's Specification / Nadcap commodity Cross Table (18 June 2021), the text
of NASA Johnson Space Center process specifications and their drawing notes, MIL-STD-100G, and
the wording of this project's synthetic drawings. Forms none of them print (QQ-, TT-, FED-STD,
DEF STAN, BS aerospace series) are left out until a source shows them. Standard-part numbers
(MS, NAS, NASM, AN) share their prefixes with specifications, so they are not read here.

A citation's topic comes from its publisher's classification, never from the note's words:
Airbus assigns each of its specifications a Nadcap commodity, and NASA JSC files each process
specification under a family. Other publishers' documents are "not classified".
"""

import re
from typing import Any, TypedDict

from drawing_reader.characters import Box, Char
from drawing_reader.location import spelt_in_box

# One row per numbering form: family, publisher, pattern, and the template that writes the
# number as its publisher indexes it (each named group with its spaces removed; a missing group
# is empty). A pattern's optional "rev" group is the revision printed with the number.
FAMILIES: list[tuple[str, str, str, str]] = [
    ("Airbus", "Airbus", r"(?P<f>AIPS|AIPI|AIMS) ?(?P<n>\d{2}-\d{2}-\d{3}(?:-\d{2})?)", "{f}{n}"),
    ("Airbus", "Airbus", r"IPS ?(?P<n>\d{2}-\d{2}-\d{3}-\d{2,3})", "IPS{n}"),
    ("Airbus", "Airbus", r"(?P<f>AITM|ABP) ?(?P<n>\d-\d{4})", "{f}{n}"),
    ("Airbus", "Airbus", r"80-T-(?P<n>\d{2}-\d{4}|D\d{3}-\d{5})", "80-T-{n}"),
    ("Airbus", "Airbus", r"IPDA ?(?P<n>\d{2}-\d{2,3})", "IPDA{n}"),
    ("Airbus", "Airbus", r"I\+D-(?P<k>[A-Z])-(?P<n>\d{3})", "I+D-{k}-{n}"),
    ("Airbus", "Airbus", r"ADET ?(?P<n>\d{4})", "ADET{n}"),
    ("Airbus", "Airbus", r"IGC ?(?P<n>\d{2}-\d{2}-\d{3})", "IGC{n}"),
    ("Airbus", "Airbus", r"QVA-Z(?P<n>\d{2}-\d{2}-\d{2})", "QVA-Z{n}"),
    ("NASA JSC", "NASA", r"(?:NASA/JSC |JSC )?PRC(?:- ?| )(?P<n>\d{4})(?P<rev>[A-Z])?", "PRC-{n}"),
    ("NASA JSC", "NASA", r"JPR[ -]?(?P<n>\d{4}\.\d{1,2})(?P<rev>[A-Z])?", "JPR {n}"),
    (
        "NASA",
        "NASA",
        r"NASA-(?P<k>STD|HDBK)-(?P<n>\d{4,5}(?:\.\d{1,2})?)(?P<rev>[A-Z])?",
        "NASA-{k}-{n}",
    ),
    ("NASA", "NASA", r"SSP (?P<n>\d{5})", "SSP {n}"),
    ("SAE", "SAE", r"(?:SAE ?)?AMS ?(?P<n>\d{4})(?P<s>/\d{1,3})?(?P<rev>[A-Z])?", "AMS{n}{s}"),
    (
        "SAE",
        "SAE",
        r"(?:SAE ?)?AMS-(?P<k>STD|QQ-[A-Z]|[A-Z])-(?P<n>\d{1,6})(?P<s>/\d{1,3})?(?P<rev>[A-Z])?",
        "AMS-{k}-{n}{s}",
    ),
    ("SAE", "SAE", r"SAE AS ?(?P<n>\d{3,5})(?P<rev>[A-Z])?", "AS{n}"),
    ("SAE", "SAE", r"AS(?P<n>\d{3,5})(?P<rev>[A-Z])?", "AS{n}"),
    ("SAE", "SAE", r"(?:SAE )?ARP ?(?P<n>\d{3,4})(?P<rev>[A-Z])?", "ARP{n}"),
    # ASTM's letter and number are printed joined, as ASTM indexes them ("ASTM E2375"), spaced
    # (MIL-HDBK-5J, NASA JSC process specifications) or hyphenated (NASA-STD-5009C); the
    # number is written joined.
    (
        "ASTM",
        "ASTM",
        r"ASTM ?(?P<l>[A-G])[ -]?(?P<d>\d{1,4})(?:/[A-G]\d{1,4}M)?(?:-(?P<rev>\d{2}[a-z]?))?",
        "ASTM {l}{d}",
    ),
    (
        "MIL",
        "US DoD",
        r"MIL-(?P<k>STD|PRF|DTL|HDBK|SPEC|[A-Z]{1,2})-(?P<n>\d{1,6})(?P<p>-\d{1,2})?"
        r"(?P<s>/\d{1,3})?(?P<rev>[A-Z])?",
        "MIL-{k}-{n}{p}{s}",
    ),
    ("MIL", "US DoD", r"DOD-(?P<k>STD|[A-Z])-(?P<n>\d{1,6})(?P<rev>[A-Z])?", "DOD-{k}-{n}"),
    ("MIL", "US DoD", r"A-A-(?P<n>\d{4,5})(?P<rev>[A-Z])?", "A-A-{n}"),
    (
        "AWS",
        "AWS",
        r"AWS (?P<n>[A-G]\d{1,2}\.\d{1,2})M?(?:/[A-G]\d{1,2}\.\d{1,2}M)?(?::(?P<rev>\d{4}))?",
        "AWS {n}",
    ),
    (
        "ASME",
        "ASME",
        r"(?P<p>ASME|ANSI) ?(?P<n>(?:Y14\.\d{1,3}|B\d{1,3}\.\d{1,3})M?)(?:-(?P<rev>\d{4}))?",
        "{p} {n}",
    ),
    (
        "ISO",
        "ISO",
        r"(?:BS )?(?:EN )?ISO ?(?P<n>\d{3,5}(?:-\d{1,2})*)(?::(?P<rev>\d{4}))?",
        "ISO {n}",
    ),
    ("EN", "CEN", r"(?:BS )?(?:pr)?EN ?(?P<n>\d{3,5}(?:-\d{1,3})*)(?::(?P<rev>\d{4}))?", "EN {n}"),
    ("IPC", "IPC", r"IPC-(?P<k>[A-Z]{1,2})-(?P<n>\d{2,4})(?P<rev>[A-Z])?", "IPC-{k}-{n}"),
]
# A citation starts where no letter or digit is glued to it, and ends where no digit, letter or
# slash continues it, nor a hyphen and a digit, so "AIPS02-01-0011" and "XAMS 2700" are no
# citations at all, while "ISO 2768-mK" cites ISO 2768.
STARTS = r"(?<![A-Za-z0-9+/-])"
ENDS = r"(?![A-Za-z0-9/]|-\d)"
PATTERNS = [
    (family, publisher, re.compile(STARTS + form + ENDS), template)
    for family, publisher, form, template in FAMILIES
]
# Qualifiers directly after a citation, with or without a comma: "PRC-5002, METHOD 1, TYPE VI".
QUALIFIER = re.compile(
    r",? +(?P<key>TYPE|CLASS|METHOD|GRADE|LEVEL|FORM|CODE)\b +(?P<value>[A-Z0-9]{1,6})\b",
    re.IGNORECASE,
)
REVISION = re.compile(r",? +(?:REV(?:ISION)?\.?|ISSUE) +(?P<rev>[A-Z0-9]{1,3})\b", re.IGNORECASE)
# The publisher's classification, mapped to the topics a note can carry: finish is any surface
# treatment or coating (chemical processing, surface enhancement); heat treatment is any thermal
# process; inspection is any check or test (non-destructive and material testing). Assembly,
# composites, machining, welding and electronics carry none of these topics.
COMMODITY_TOPICS = {
    "CP": "finish",
    "SE": "finish",
    "HT": "heat treatment",
    "NDT": "inspection",
    "MTL": "inspection",
    "NMMT": "inspection",
}
JSC_FAMILY_TOPICS = {
    "coatings and finishes": "finish",
    "heat treatment": "heat treatment",
    "inspection": "inspection",
}


class Citation(TypedDict):
    """One citation: as printed, its family and publisher, its number as the publisher indexes
    it, the revision printed with it, its qualifiers, and where it stands in the text."""

    printed: str
    family: str
    publisher: str
    number: str
    revision: str
    qualifiers: dict[str, str]
    start: int
    end: int


def found(text: str) -> list[Citation]:
    """Every citation in the text, in reading order. Where two forms overlap, the one that
    starts first wins, then the longer: "BS EN ISO 9001" is one ISO citation."""
    candidates = []
    for family, publisher, pattern, template in PATTERNS:
        for match in pattern.finditer(text):
            candidates.append((match.start(), -match.end(), family, publisher, match, template))
    candidates.sort(key=lambda c: (c[0], c[1]))
    citations: list[Citation] = []
    taken_to = -1
    for start, _, family, publisher, match, template in candidates:
        if start < taken_to:
            continue
        citations.append(citation(text, family, publisher, match, template))
        taken_to = citations[-1]["end"]
    return citations


def in_box(found_in_text: list[Citation], chars: list[Char], box: Box) -> list[Citation]:
    """The citations the visible characters inside their element's box spell, as printed."""
    return [c for c in found_in_text if spelt_in_box(c["printed"], chars, box)]


def citation(
    text: str, family: str, publisher: str, match: re.Match[str], template: str
) -> Citation:
    groups = {name: (value or "").replace(" ", "") for name, value in match.groupdict().items()}
    found_here: Citation = {
        "printed": match.group(0),
        "family": family,
        "publisher": publisher,
        "number": template.format(**groups),
        "revision": groups.get("rev", ""),
        "qualifiers": {},
        "start": match.start(),
        "end": match.end(),
    }
    position = match.end()
    while True:
        qualifier = QUALIFIER.match(text, position)
        revision = REVISION.match(text, position)
        if qualifier:
            key, value = qualifier.group("key").upper(), qualifier.group("value").upper()
            found_here["qualifiers"][key] = value
            position = qualifier.end()
        elif revision and not found_here["revision"]:
            found_here["revision"] = revision.group("rev").upper()
            position = revision.end()
        else:
            return found_here


def topics(citation: Citation, index: dict[str, Any]) -> list[str] | None:
    """The topics the citation's publisher gives it through its classification, sorted; None
    when the publisher's classification of this document is not known."""
    if citation["publisher"] == "Airbus":
        entry = index["airbus"].get(citation["number"])
        if entry is None:
            return None
        return sorted({COMMODITY_TOPICS[c] for c in entry["commodities"] if c in COMMODITY_TOPICS})
    if citation["family"] == "NASA JSC":
        entry = index["jsc"].get(citation["number"])
        if entry is None:
            return None
        topic = JSC_FAMILY_TOPICS.get(entry["family"])
        return [topic] if topic else []
    return None
