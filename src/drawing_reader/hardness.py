"""Hardness designations read in code: Rockwell, Brinell and Vickers, each split into its parts
exactly as printed.

- Value first, as the test standards write them:
  - Rockwell, IS 1586:2000 clause 4.1: "HR preceded by the hardness value and completed by a
    letter indicating the scale" ("59 HRC", "70 HR30N"); the scales of its Table 1 are A to H
    and K, and the superficial 15N, 30N, 45N, 15T, 30T and 45T.
  - Brinell, IS 1500:2005 (identical with ISO 6506-1:1999) clauses 4.1-4.2: HBW, then the ball
    diameter, the force index and an optional duration ("350 HBW 5/750", "600 HBW 1/30/20"); its
    Table 2 groups thousands with a space ("10/3 000") and writes decimals with a comma
    ("5/62,5"). Former standards wrote HB or HBS (its note to 4.1).
  - Vickers, IS 1501:2002 (identical with ISO 6507-1:1997) clause 4.2: HV, then the force index
    and an optional duration ("640 HV 30", "640 HV 30/20").
- Symbol first, for Rockwell, as MIL-H-6875H (heat treatment of steel, 1989) prints it: "HRC 46",
  "Rc 46", a range "Rc 40-45" or "Rc 58 to 65", a limit "Rc 52 minimum". Its short "Rc" names the
  C scale, which reads 20 to 70 (IS 1586 Table 1), so its value has two digits; that keeps the
  running fits "RC 1" to "RC 9" out. Symbol first is not read for Brinell or Vickers: there the
  number after the symbol is the test condition.
- Limits "MIN", "MAX" and "maximum" are read as the dimension notation's limits are; no hardness
  source read here prints them.

Values, ball diameters and forces are not checked against the tables (IS 1501 allows forces
above its table); the tables stay the test's own record.
"""

import re
from typing import TypedDict

NUMBER = r"\d+(?:[.,]\d+)?"
ROCKWELL = r"HR(?:[A-HK]|(?:15|30|45)[NT])"
SHORT_C = r"R[Cc]"
# A force index may group its thousands with a space ("3 000") as IS 1500's table prints it.
FORCE = r"\d{1,3}(?: ?\d{3})?(?:[.,]\d+)?"
BRINELL_CONDITION = rf"(?:10|5|2[.,]5|1)/{FORCE}(?:/\d+)?"
VICKERS_CONDITION = rf"{NUMBER}(?:/\d+)?"
LIMIT = r"(?i:MINIMUM|MAXIMUM|MIN|MAX)"
# A range's second value follows a hyphen (or an en dash, the same mark typeset) or "to".
TO = r"(?:[-–]| +(?i:TO) +)"
VALUE_FIRST = (
    rf"(?P<value>{NUMBER}) +(?:(?P<rockwell>{ROCKWELL})"
    rf"|(?P<brinell>HBW|HBS|HB)(?: +(?P<brinell_condition>{BRINELL_CONDITION}))?"
    rf"|(?P<vickers>HV)(?: +(?P<vickers_condition>{VICKERS_CONDITION}))?)"
    rf"(?: +(?P<limit>{LIMIT}))?"
)
SYMBOL_FIRST = (
    rf"(?:(?P<symbol>{ROCKWELL}) +(?P<symbol_value>{NUMBER})"
    rf"|(?P<short>{SHORT_C}) +(?P<short_value>\d{{2}}(?:[.,]\d+)?))"
    rf"(?:{TO}(?P<high>{NUMBER}))?(?: +(?P<symbol_limit>{LIMIT}))?"
)
STARTS = r"(?<![A-Za-z0-9.,/-])"
ENDS = r"(?![A-Za-z0-9/]|[.,]\d)"
PATTERNS = [
    re.compile(STARTS + VALUE_FIRST + ENDS),
    re.compile(STARTS + SYMBOL_FIRST + ENDS),
]
PARTS = ("family", "scale", "value", "high", "condition", "limit")


class Hardness(TypedDict):
    """One hardness designation as printed, where it stands in the text, and its parts: the
    family (Rockwell, Brinell or Vickers), the scale's symbol, the value, a range's second value,
    the test condition (Brinell's ball and force, Vickers's force, each with an optional
    duration) and a limit word (each as printed; absent is "")."""

    printed: str
    start: int
    end: int
    parts: dict[str, str]


def found(text: str) -> list[Hardness]:
    """Every hardness designation in the text, in reading order; where two readings overlap,
    the one that starts first wins, then the longer."""
    candidates = []
    for pattern in PATTERNS:
        for match in pattern.finditer(text):
            candidates.append((match.start(), -match.end(), match))
    candidates.sort(key=lambda c: (c[0], c[1]))
    readings: list[Hardness] = []
    taken_to = -1
    for start, _, match in candidates:
        if start < taken_to:
            continue
        reading: Hardness = {
            "printed": match.group(0),
            "start": start,
            "end": match.end(),
            "parts": parts_of(match),
        }
        readings.append(reading)
        taken_to = match.end()
    return readings


def leading(text: str) -> Hardness | None:
    """The hardness designation the text starts with, if any."""
    readings = found(text)
    if readings and readings[0]["start"] == 0:
        return readings[0]
    return None


def parts_of(match: re.Match[str]) -> dict[str, str]:
    """One match's parts, from whichever writing matched."""
    groups = {name: value or "" for name, value in match.groupdict().items()}
    parts = dict.fromkeys(PARTS, "")
    if "value" in groups:
        scale = groups["rockwell"] or groups["brinell"] or groups["vickers"]
        parts.update(
            value=groups["value"],
            condition=groups["brinell_condition"] or groups["vickers_condition"],
            limit=groups["limit"],
        )
    else:
        scale = groups["symbol"] or groups["short"]
        parts.update(
            value=groups["symbol_value"] or groups["short_value"],
            high=groups["high"],
            limit=groups["symbol_limit"],
        )
    parts["scale"] = scale
    parts["family"] = family_of(scale)
    return parts


def family_of(scale: str) -> str:
    """The test a scale's symbol belongs to."""
    if scale.startswith("HB"):
        return "Brinell"
    if scale == "HV":
        return "Vickers"
    return "Rockwell"
