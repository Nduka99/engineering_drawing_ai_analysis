"""NDT classifications read in code: the designations a non-destructive testing note gives its
process, each split into its parts as printed and checked against the system that defines it.

- Penetrant systems, MIL-I-25135E (1989) 1.2: Type I, II or III; Method A to D; Sensitivity
  Level 1/2 and 1 to 4; developer Form a to e; solvent remover Class (1) to (3). Its 1.1 says
  these are the systems "required by MIL-STD-6866 and MIL-STD-271(SH)".
- Ultrasonic inspection, MIL-STD-2154 (1982) 1.3: Type I (immersion) or II (contact) and the
  acceptance classes AAA, AA, A, B and C of its Table VI. Its Notice 3 (2009) names
  SAE-AMS-STD-2154 and ASTM E2375 as successors.
- NASA's NDE levels, as NASA Johnson Space Center's process specifications print them:
  "STANDARD LEVEL NDE", "SPECIAL LEVEL NDE", "SPECIAL NDE".

"TYPE I" or "CLASS A" means nothing without its system, so a designation is read only when the
text holds an anchor of a system that lists it: a citation of a document that defines or
applies the system (found by `drawing_reader.citations`), or, for penetrant, a sensitivity level
(the system's own designation). Where two systems are anchored, a designation goes to the
nearer anchor. Method words ("PENETRANT", "ULTRASONIC") are never used.

A document that replaced an anchoring one anchors the same system only when a primary source
names it the replacement and its publisher's public description says it defines that
classification for the same use. ASTM E2375 meets both: MIL-STD-2154's Notice 3 names it, and
ASTM's published scope states that it was adopted to replace MIL-STD-2154 for the same
applications and defines five ultrasonic acceptance classes (taken to be MIL-STD-2154's five;
its table was not read). ASTM E1417 and SAE AMS 2644, which replaced MIL-STD-6866 and
MIL-I-25135, are not anchors: no public description of their classes could be read.
"""

import re
from typing import TypedDict

from drawing_reader import citations

DOCUMENTS = {
    "penetrant": {"MIL-I-25135", "MIL-STD-6866", "MIL-STD-271", "PRC-6506"},
    "ultrasonic": {"MIL-STD-2154", "AMS-STD-2154", "ASTM E2375", "PRC-6504"},
}
KEYS = {
    "type": r"TYPE",
    "method": r"METHOD",
    "sensitivity level": r"(?:SENSITIVITY +)?LEVEL",
    "form": r"FORM",
    "class": r"CLASS",
}
VALUES = {
    "penetrant": {
        "type": r"III|II|I",
        "method": r"[A-D]",
        "sensitivity level": r"1/2|½|[1-4]",
        "form": r"[a-eA-E]",
        "class": r"\([1-3]\)|[1-3]",
    },
    "ultrasonic": {
        "type": r"II|I",
        "class": r"AAA|AA|A|B|C",
    },
}
# A value ends where no letter, digit, slash or bracket continues it, nor a hyphen and a digit:
# "LEVEL 2-1T" is a radiographic quality level and "LEVEL 3-4" a range, neither one level.
ENDS = r"(?![A-Za-z0-9/(]|-\d)"


def designation_pattern(key: str, value: str) -> re.Pattern[str]:
    """A key, in any case, then one of its values, standing as a word."""
    return re.compile(rf"(?<![A-Za-z])(?i:{KEYS[key]}) +(?P<value>{value}){ENDS}")


PATTERNS = {
    system: {key: designation_pattern(key, value) for key, value in values.items()}
    for system, values in VALUES.items()
}
NDE = re.compile(r"(?<![A-Za-z])(?P<value>(?i:STANDARD|SPECIAL))(?: +(?i:LEVEL))? +NDE(?![A-Za-z])")
SENSITIVITY_VALUE = VALUES["penetrant"]["sensitivity level"]
SENSITIVITY_ANCHOR = re.compile(
    rf"(?<![A-Za-z])(?i:SENSITIVITY +LEVEL) +(?P<value>{SENSITIVITY_VALUE}){ENDS}"
)
HALF = {"1/2", "½"}


class Designation(TypedDict):
    """One designation as printed, where it stands in the text, and its parts: the system
    (penetrant, ultrasonic or NASA NDE), the key (type, method, sensitivity level, form, class
    or level) and the value, as printed."""

    printed: str
    start: int
    end: int
    parts: dict[str, str]


def found(text: str) -> list[Designation]:
    """Every anchored designation in the text, in reading order."""
    anchors = anchors_in(text)
    best: dict[tuple[int, int], tuple[int, str, str, re.Match[str]]] = {}
    for system, patterns in PATTERNS.items():
        places = [place for place, anchored in anchors if anchored == system]
        if not places:
            continue
        for key, pattern in patterns.items():
            for match in pattern.finditer(text):
                distance = min(abs(place - match.start()) for place in places)
                span = (match.start(), match.end())
                if span not in best or distance < best[span][0]:
                    best[span] = (distance, system, key, match)
    readings = [designation(system, key, match) for _, system, key, match in best.values()]
    for match in NDE.finditer(text):
        readings.append(designation("NASA NDE", "level", match))
    return sorted(readings, key=lambda r: r["start"])


def anchors_in(text: str) -> list[tuple[int, str]]:
    """Where each system is anchored: its documents' citations and penetrant's own levels."""
    anchors = []
    for cited in citations.found(text):
        for system, documents in DOCUMENTS.items():
            if cited["number"] in documents:
                anchors.append((cited["start"], system))
    anchors.extend((match.start(), "penetrant") for match in SENSITIVITY_ANCHOR.finditer(text))
    return anchors


def designation(system: str, key: str, match: re.Match[str]) -> Designation:
    return {
        "printed": match.group(0),
        "start": match.start(),
        "end": match.end(),
        "parts": {"system": system, "key": key, "value": match.group("value")},
    }


def findings(readings: list[Designation]) -> list[str]:
    """What MIL-I-25135E 1.2.1 rules out among one text's penetrant designations: a sensitivity
    level for a type II or III system, and level 1/2 other than with Method A and Type I."""
    given: dict[str, set[str]] = {}
    for reading in readings:
        if reading["parts"]["system"] == "penetrant":
            parts = reading["parts"]
            given.setdefault(parts["key"], set()).add(parts["value"])
    types = given.get("type", set())
    levels = given.get("sensitivity level", set())
    methods = given.get("method", set())
    found_here = []
    if levels and types & {"II", "III"}:
        found_here.append("a sensitivity level for a type II or III penetrant system")
    if levels & HALF and (methods - {"A"} or types - {"I"}):
        found_here.append("sensitivity level 1/2 other than with Method A and Type I")
    return found_here
