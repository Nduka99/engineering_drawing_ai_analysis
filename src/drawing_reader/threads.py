"""Screw thread designations read in code: every thread a text calls out, split into its parts
exactly as printed.

Two systems, each written as its standard's designation clause prescribes:

- ISO metric (M) and its aerospace form with a controlled root radius (MJ; MJS for a special
  size). ISO 965-1:1998 clause 5, read in its identical Indian adoption IS 14962 (Part 1):2001:
  "M", the nominal diameter, "x" and the pitch in millimetres (the pitch may be left out for a
  coarse pitch thread); or "Ph" and the lead with "P" and the pitch for a multiple-start thread;
  then after dashes the tolerance class, the length of engagement group (S or L) and "LH" for a
  left-hand thread. A tolerance class is a pitch-diameter class and a crest-diameter class, each
  a grade figure and a position letter, written once when both are the same; a fit writes the
  internal class, a stroke and the external class ("6H/6g"). Positions are G and H for internal
  threads, e, f, g and h for external ones (clause 7); grades are 4 to 8 for both internal
  diameters, 3 to 9 for the external pitch diameter and 4, 6 or 8 for the external major
  diameter (clause 6). The MJ forms follow US Federal Standard FED-STD-H28/21B (1984).
- Unified inch (UN) and its controlled-root forms (UNJ, UNR): the nominal size, a dash, threads
  per inch, the series symbol, a dash and the thread class, as in "0.2500-28 UNJF-3A"
  (MIL-S-8879C 3.3) and "2.500 - 28UNS-2A" (FED-STD-H28/2B 5.4). Classes are 1A, 2A, 3A
  (external), 1B, 2B, 3B (internal) and the special external class 1AR (FED-STD-H28/2B). Sizes
  may also be written as fractions or as number sizes ("1/4-20 UNC-2B", "10-32 UNF-2B"), as
  drawings and the public texts read here print them; ASME B1.1, which defines those forms, was
  not read.

Sizes are not checked against the standard series: special sizes and pitches are legal (UNS;
ISO 261 clause 5.4), and a quotation needs them read all the same.
"""

import re
from typing import TypedDict

# A dash between parts: hyphen, en dash or em dash, with spaces or without.
DASH = r"\s*[-–—]\s*"
TIMES = r"\s*[x×X]\s*"
MM = r"\d{1,3}(?:[.,]\d{1,3})?"
INTERNAL = r"[4-8][GH](?:[4-8][GH])?"
EXTERNAL = r"[3-9][efgh](?:[468][efgh])?"
METRIC_TOLERANCE = rf"{INTERNAL}(?:/{EXTERNAL})?|{EXTERNAL}"
METRIC = (
    rf"(?P<system>MJS|MJ|M) ?(?P<size>{MM})"
    rf"(?:{TIMES}(?:Ph(?P<lead>{MM})P(?P<lead_pitch>{MM})|(?P<pitch>{MM})))?"
    r"(?: ?\((?P<starts>[a-z]+) starts\))?"
    rf"(?:{DASH}(?P<tolerance>{METRIC_TOLERANCE}))?"
    rf"(?:{DASH}(?P<engagement>[SL]))?"
    rf"(?:{DASH}(?P<hand>LH))?"
)
# Fractions first, so "1-1/4-7" and "1 1/4-7" keep their whole number.
INCH_SIZE = r"\d{1,2}[ -]\d{1,2}/\d{1,2}|\d{1,2}/\d{1,2}|\d{0,2}\.\d{1,4}|#?\d{1,2}"
SERIES = r"UN[JR]?(?:EF|C|F|S)?"
INCH_TOLERANCE = r"1AR|[123][AB]"
INCH = (
    rf"(?P<size>{INCH_SIZE}){DASH}(?P<per_inch>\d{{1,3}}(?:\.5)?) ?(?P<series>{SERIES})"
    rf"(?:{DASH}(?P<tolerance>{INCH_TOLERANCE}))?"
    rf"(?:{DASH}(?P<hand>LH))?"
)
# A thread starts where no letter or digit is glued to it. A metric one also never follows a
# number and a space, where "20 M6" is a size with its ISO 286 fit. An inch one never follows a
# point, slash, hash or dash, which would make it the tail of another number. A thread ends where
# no letter, digit or slash continues it, nor a decimal mark and a digit.
ENDS = r"(?![A-Za-z0-9/]|[.,]\d)"
PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9])(?<!\d )" + METRIC + ENDS),
    re.compile(r"(?<![A-Za-z0-9.,/#-])" + INCH + ENDS),
]
PARTS = (
    "system",
    "size",
    "pitch",
    "lead",
    "starts",
    "per_inch",
    "series",
    "tolerance",
    "engagement",
    "hand",
)
COUNT = re.compile(r"(?P<count>\d{1,3}) ?[X×x] ?")


class Thread(TypedDict):
    """One thread as printed, where it stands in the text, and its parts (each as printed; an
    absent part is ""). `pitch` is in millimetres, `per_inch` is threads per inch, `lead` is a
    multiple-start metric thread's lead, and `tolerance` is the tolerance class (metric) or the
    thread class (inch)."""

    printed: str
    start: int
    end: int
    parts: dict[str, str]


def found(text: str) -> list[Thread]:
    """Every thread in the text, in reading order; where two readings overlap, the one that
    starts first wins, then the longer."""
    candidates = []
    for pattern in PATTERNS:
        for match in pattern.finditer(text):
            candidates.append((match.start(), -match.end(), match))
    candidates.sort(key=lambda c: (c[0], c[1]))
    threads: list[Thread] = []
    taken_to = -1
    for start, _, match in candidates:
        if start < taken_to:
            continue
        threads.append(thread(match))
        taken_to = match.end()
    return threads


def thread(match: re.Match[str]) -> Thread:
    groups = match.groupdict()
    parts = {name: (groups.get(name) or "") for name in PARTS}
    if groups.get("lead_pitch"):
        parts["pitch"] = groups["lead_pitch"]
    if "per_inch" in groups:
        parts["system"] = "UN"
    return {"printed": match.group(0), "start": match.start(), "end": match.end(), "parts": parts}


def callout(text: str) -> tuple[str, Thread] | None:
    """The count ("" if none) and the thread a text starts with, as a thread callout does
    ("4X M6x1-6H ↧ 12"); None when the text starts with anything else."""
    stripped = text.lstrip()
    offset = len(text) - len(stripped)
    count = COUNT.match(stripped)
    if count:
        offset += count.end()
    for first in found(text):
        if first["start"] == offset:
            return (count.group("count") if count else ""), first
        if first["start"] > offset:
            return None
    return None
