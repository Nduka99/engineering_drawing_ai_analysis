"""Export-control classifications read in code: the classification a drawing or its data is
marked with, and the export laws a text cites, each split into its parts as printed.

- US Export Administration Regulations (EAR, 15 CFR chapter VII, subchapter C): an Export
  Control Classification Number (ECCN) is a category digit 0-9, a group letter A-E and three
  digits whose value falls in one of the ranges of 15 CFR 738.2(d)(1) Table 1, then optionally
  a paragraph, a letter and a number in turn ("9A610.x", "3A002.c.4.b.1"). Items subject to the
  EAR but not on its Commerce Control List are designated "EAR99" (15 CFR 734.3(c)).
- US International Traffic in Arms Regulations (ITAR, 22 CFR parts 120-130): a United States
  Munitions List category, I to XXI (22 CFR 121.1), with its paragraphs ("XV(e)(1)").
- UK Strategic Export Control Lists (December 2025): Military List entries ML1 to ML22 with their
  items written with dots ("ML10.a.1."), the national entries (PL and four digits) and the
  dual-use entries of Annex I, numbered like ECCNs but with their own numbers (1C450 is one).

An ECCN-shaped number means nothing alone (a CAGE code or a part number can share the shape), so
it is read after the EAR's own key, "ECCN" or "ECCNs", or where the text cites a regulation that
lists it; where two are cited, it goes to the nearer. A USML category is read only where its list
is named next to it, as the Commerce Control List writes them: "USML Category XV", "Category XI
of the International Traffic in Arms Regulations", "22 CFR 121.1 Category X(a)", "ITAR CATEGORY
XIX", and the categories that continue such a list. Other lists number their categories in Roman
too ("Category I of the MTCR Annex"). A reading of a law says only which regulation a text cites:
a notice can cite the ITAR to say a document is not controlled.
"""

import re
from typing import Any, TypedDict

# 15 CFR 738.2(d)(1) Table 1: the ranges of an ECCN's last three digits.
RANGES = [
    (0, 99),
    (100, 199),
    (200, 299),
    (300, 399),
    (500, 599),
    (600, 699),
    (900, 979),
    (980, 989),
    (990, 999),
]
# The UK list's national entries (December 2025).
NATIONAL_ENTRIES = {
    "PL5001",
    "PL8001",
    "PL9002",
    "PL9003",
    "PL9004",
    "PL9005",
    "PL9006",
    "PL9008",
    "PL9009",
    "PL9010",
    "PL9011",
    "PL9012",
}
HIGHEST_MILITARY_ENTRY = 22
# USML categories I-XXI, longest first so a longer numeral is never cut short.
CATEGORIES = "XXI|XX|XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I"
STARTS = r"(?<![A-Za-z0-9])"
ENDS = r"(?![A-Za-z0-9])"
# A number with paragraphs must not stop where a dot and a letter or digit carry it on, or
# "9A610.aa" would be read as 9A610. Drawings print capitals, so paragraph letters take either.
PARAGRAPH_ENDS = r"(?!\.?[A-Za-z0-9])"
NUMBER = r"\d[A-E]\d{3}"
LETTER = r"[a-zA-Z]"
# A letter and a number in turn, up to six levels, as the Commerce Control List writes them.
PARAGRAPH = (
    r"(?:\.[a-zA-Z]"
    r"(?:\.\d{1,2}"
    r"(?:\.[a-zA-Z]"
    r"(?:\.\d{1,2}"
    r"(?:\.[a-zA-Z]"
    r"(?:\.\d{1,2})?"
    r")?)?)?)?)?"
)
ECCN = re.compile(STARTS + rf"(?P<value>{NUMBER}{PARAGRAPH})" + PARAGRAPH_ENDS)
KEY = re.compile(STARTS + r"ECCNS?" + ENDS + r"\s*:?\s*", re.IGNORECASE)
LIST_SEPARATOR = re.compile(r"\s*(?:,\s*(?:and|or)\s+|,\s*|\s+(?:and|or)\s+)", re.IGNORECASE)
EAR99 = re.compile(STARTS + r"(?P<value>EAR99)" + ENDS)
USML_PARAGRAPHS = r"(?:\((?:[A-Za-z]{1,4}|\d{1,2})\))*"
CATEGORY_WORD = r"(?:CATEGORIES|CATEGORY|CAT\.?)\s*"
USML_VALUE = rf"(?P<value>(?:{CATEGORIES}){USML_PARAGRAPHS})(?![A-Za-z0-9])"
LIST_NAME = r"(?:U\.S\.|United\s+States)\s+Munitions\s+List"
# The list named before its categories: "USML" (the word "Category" optional, as in "USML
# VIII(a)"), the list's full name, "ITAR", or the list's citation ("22 CFR part 121,", "22 CFR
# 121.1 (USML),").
CITATION = r"22\s+C\.?F\.?R\.?\s+(?:part\s+|§\s*)?121(?:\.1)?(?:\s*\(USML\))?,?"
NAMED_BEFORE = re.compile(
    STARTS + rf"(?:USML\s+(?:{CATEGORY_WORD})?|(?:{LIST_NAME}|ITAR|{CITATION})\s+{CATEGORY_WORD})",
    re.IGNORECASE,
)
# The list named after its categories: "of the USML", "on the USML", "of the International
# Traffic in Arms Regulations".
NAMED_AFTER = re.compile(
    rf"\s+(?:of|on)\s+the\s+(?:USML|{LIST_NAME}|International\s+Traffic\s+in\s+Arms\s+Regulations)",
    re.IGNORECASE,
)
CATEGORY = re.compile(STARTS + CATEGORY_WORD + USML_VALUE, re.IGNORECASE)
FIRST_CATEGORY = re.compile(USML_VALUE, re.IGNORECASE)
NEXT_CATEGORY = re.compile(
    r"\s*(?:,\s*(?:and|or)\s+|,\s*|\s+(?:and|or)\s+)(?:CATEGORY\s+)?" + USML_VALUE, re.IGNORECASE
)
MILITARY = re.compile(
    STARTS
    + rf"(?P<value>ML(?P<n>\d{{1,2}})(?:\.{LETTER}\.(?:\d{{1,2}}\.(?:{LETTER}\.)?)?)?)"
    + PARAGRAPH_ENDS
)
NATIONAL = re.compile(STARTS + r"(?P<value>PL\d{4})" + ENDS)
# Each law writing as its source prints it (the EAR, ITAR and UK regulations, read at their official
# texts on 23 November 2026), with the regulation it means. Abbreviations are read with or without
# their full stops.
USC = r"(?:TITLE\s+)?{title},?\s+U\.?S\.?C\.?,?\s+(?:(?:SEC(?:TION)?\.?|§)\s*)?"
LAWS = [
    ("ITAR", r"International\s+Traffic\s+in\s+Arms\s+Regulations"),
    ("ITAR", r"(?-i:ITAR)"),
    ("ITAR", r"22\s+C\.?F\.?R\.?\s+(?:PARTS?\s+)?120\s*-\s*130"),
    ("ITAR", r"Arms\s+Export\s+Control\s+Act"),
    ("ITAR", USC.format(title="22") + r"(?:2752|2778|2797)"),
    ("EAR", r"Export\s+Administration\s+Regulations"),
    ("EAR", r"(?-i:EAR)"),
    ("EAR", r"Export\s+Control\s+Reform\s+Act"),
    ("EAR", USC.format(title="50") + r"48(?:0[1-9]|[1-4]\d|5[0-2])(?:\s*-\s*4852)?"),
    ("EAR", r"Export\s+Administration\s+Act"),
    ("EAR", USC.format(title="50") + r"4601"),
    ("EAR", USC.format(title="50") + r"APP(?:\.|ENDIX)?,?\s+(?:(?:SEC(?:TION)?\.?|§)\s*)?2401"),
    ("EAR", r"(?:EXECUTIVE\s+ORDER|E\.?O\.?)\s+(?:NO\.?\s+)?12470"),
    ("UK", r"Export\s+Control\s+Order\s+2008"),
    ("UK", r"UK\s+Military\s+List"),
    ("UK", r"UK\s+Dual-Use\s+List"),
    ("UK", r"UK\s+Strategic\s+Export\s+Control\s+Lists?"),
    ("UK", r"(?:Council\s+)?Regulation\s+\(EC\)\s+No\.?\s+428/2009"),
    ("UK", r"(?:Council\s+)?Regulation\s+\(EU\)\s+2021/821"),
]
LAW_PATTERNS = [
    (regulation, re.compile(STARTS + form + ENDS, re.IGNORECASE)) for regulation, form in LAWS
]


class Marking(TypedDict):
    """One classification or cited law as printed, where it stands in the text, and its parts:
    the system (EAR, ITAR or UK), the key (ECCN, EAR99, USML category, Military List, national
    entry, dual-use, or law for a cited law) and the value as printed."""

    printed: str
    start: int
    end: int
    parts: dict[str, str]


def found(text: str) -> list[Marking]:
    """Every classification and cited law in the text, in reading order."""
    laws = cited(text)
    readings = list(laws)
    taken = set()
    for reading in keyed(text):
        readings.append(reading)
        taken.add(reading["start"])
    anchors = [(law["start"], law["parts"]["system"]) for law in laws]
    for match in ECCN.finditer(text):
        if match.start() not in taken:
            unkeyed = anchored(match, anchors)
            if unkeyed is not None:
                readings.append(unkeyed)
    for match in EAR99.finditer(text):
        readings.append(marking(match, "EAR", "EAR99"))
    readings += usml(text)
    for match in MILITARY.finditer(text):
        if 1 <= int(match.group("n")) <= HIGHEST_MILITARY_ENTRY:
            readings.append(marking(match, "UK", "Military List"))
    for match in NATIONAL.finditer(text):
        if match.group("value") in NATIONAL_ENTRIES:
            readings.append(marking(match, "UK", "national entry"))
    return sorted(readings, key=lambda r: (r["start"], r["end"]))


def cited(text: str) -> list[Marking]:
    """The export laws and regulations the text cites, each with the regulation it means."""
    readings: list[Marking] = []
    for regulation, pattern in LAW_PATTERNS:
        for match in pattern.finditer(text):
            readings.append(
                {
                    "printed": match.group(0),
                    "start": match.start(),
                    "end": match.end(),
                    "parts": {"system": regulation, "key": "law", "value": match.group(0)},
                }
            )
    return readings


def keyed(text: str) -> list[Marking]:
    """ECCNs after "ECCN", and the list of numbers after "ECCNs"."""
    readings = []
    for key in KEY.finditer(text):
        position = key.end()
        while True:
            match = ECCN.match(text, position)
            if match is None or not in_table_1(match.group("value")):
                break
            readings.append(marking(match, "EAR", "ECCN"))
            separator = LIST_SEPARATOR.match(text, match.end())
            if separator is None:
                break
            position = separator.end()
    return readings


def anchored(match: re.Match[str], anchors: list[tuple[int, str]]) -> Marking | None:
    """An unkeyed number, read for the nearer cited system that lists such numbers."""
    places = [(abs(place - match.start()), system) for place, system in anchors if system != "ITAR"]
    if not places:
        return None
    system = min(places)[1]
    if system == "EAR" and not in_table_1(match.group("value")):
        return None
    return marking(match, system, "ECCN" if system == "EAR" else "dual-use")


def usml(text: str) -> list[Marking]:
    """USML categories where their list is named next to them: before the first category, or
    after the last of a run of categories."""
    readings: list[Marking] = []
    taken: set[int] = set()
    for named in NAMED_BEFORE.finditer(text):
        readings += unread(categories_from(text, named.end()), taken)
    # A category inside a run already looked at ends where that run ends, so it is skipped:
    # each category is looked at once, however long the run.
    looked_at: set[int] = set()
    for word in CATEGORY.finditer(text):
        if word.start("value") in looked_at:
            continue
        run = categories_from(text, word.start("value"))
        looked_at.update(reading["start"] for reading in run)
        if run and NAMED_AFTER.match(text, run[-1]["end"]):
            readings += unread(run, taken)
    return readings


def categories_from(text: str, position: int) -> list[Marking]:
    """The category at `position` and the ones joined to it by ", ", "and" or "or"."""
    run: list[Marking] = []
    match = FIRST_CATEGORY.match(text, position)
    while match is not None:
        run.append(marking(match, "ITAR", "USML category"))
        match = NEXT_CATEGORY.match(text, match.end())
    return run


def unread(run: list[Marking], taken: set[int]) -> list[Marking]:
    """The readings of a run not read already, each marked as read."""
    fresh = [reading for reading in run if reading["start"] not in taken]
    taken.update(reading["start"] for reading in fresh)
    return fresh


def in_table_1(value: str) -> bool:
    last = int(value[2:5])
    return any(low <= last <= high for low, high in RANGES)


def marking(match: re.Match[str], system: str, key: str) -> Marking:
    return {
        "printed": match.group("value"),
        "start": match.start("value"),
        "end": match.end("value"),
        "parts": {"system": system, "key": key, "value": match.group("value")},
    }


def findings(readings: list[Marking], catalogue: dict[str, Any]) -> list[str]:
    """What the pinned catalogues do not hold: an ECCN not among the Commerce Control List's
    headings, a UK dual-use number not on the UK list (each may be older or newer than the
    list)."""
    headings = set(catalogue["eccn_headings"])
    dual_use = set(catalogue["uk_dual_use_entries"])
    found_here = []
    for reading in readings:
        parts = reading["parts"]
        number = parts["value"][:5]
        if parts["key"] == "ECCN" and number not in headings:
            found_here.append(f"ECCN {number} is not on the pinned Commerce Control List")
        if parts["key"] == "dual-use" and number not in dual_use:
            found_here.append(f"{number} is not on the pinned UK dual-use list")
    return found_here
