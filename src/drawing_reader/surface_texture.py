"""Surface texture requirements written as text, read in code, each split into its parts exactly
as printed.

- A parameter and its limit value, as ISO 1302:2002 clause 5 writes them: the designation first,
  then the value ("Ra 0,8"; the standard asks for a double blank between them). The designations
  are those its clauses 3 and 6 print: Ra, Rz, Rp, Rv, Rt, RSm, Wz, Wa, Rk, Rpk, Rvk, Rpq, Rvq,
  Rmq, Rke, Rpke and Rvke, each with an optional count of sampling lengths ("Rz3", "Wz5") and
  "max" for the max-rule ("Ramax"). A transmission band may stand before the designation with an
  oblique stroke ("0,0025-0,8/Rz 6,8", "-0,8/Rz 6,8"). Case is kept, as ISO writes the symbols.
  ISO's "Rc" is left out: MIL-H-6875H writes the Rockwell C scale "Rc" the same way, and the
  hardness reader takes it.
- The value's unit: micrometres by default (ISO 1302:1978, Table 1: values in µm), "µm" written,
  or microinches (MIL-STD-10A rates roughness in microinches), written "microinches",
  "microinch" or "µin" (the last is the unit's usual symbol; no source read here prints it).
- A roughness height rating with the name MIL-STD-10A gives it: Arithmetical Average ("63 AA"),
  Centre Line Average ("63 CLA") or, by its former method, RMS microinches ("63 RMS").
- A roughness grade number, N1 to N12 (ISO 1302:1978 Table 1, printed "N 12"), only as a whole
  text: a grade alone in a note could be many other things.
- A limit "MAX" or "MIN" after the value, read as the dimension notation's limits are (ISO
  1302:1978 4.1.3: one value is the maximum); no source read here prints the words.

Values are not checked against the preferred series; the tables stay the test's own record.
"""

import re
from typing import TypedDict

NUMBER = r"\d+(?:[.,]\d+)?"
SYMBOLS = "Ra Rz Rp Rv Rt RSm Wz Wa Rk Rpk Rvk Rpq Rvq Rmq Rke Rpke Rvke".split()
# Longer designations first, so "Rpk" is not read as "Rp" with letters glued on.
PARAMETER = "(?:" + "|".join(sorted(SYMBOLS, key=len, reverse=True)) + r")\d{0,2}(?:max)?"
BAND = rf"{NUMBER}-(?:{NUMBER})?|-{NUMBER}"
UNIT = r"(?:[µμ]m|[µμ](?i:in)|(?i:MICROINCH(?:ES)?))"
NAME = r"AA|CLA|RMS"
LIMIT = r"(?i:MAX|MIN)"
RATING = r"\d+(?:[.,]\d+)?|\d/\d"
ISO = (
    rf"(?:(?P<band>{BAND})/)?(?P<parameter>{PARAMETER}) +(?P<value>{NUMBER})"
    rf"(?: ?(?P<unit>{UNIT}))?(?: +(?P<limit>{LIMIT}))?"
)
RATED = rf"(?P<rating>{RATING}) +(?P<name>{NAME})(?: +(?P<rated_limit>{LIMIT}))?"
GRADE = r"^(?P<grade>N ?(?:1[0-2]|[1-9]))$"
STARTS = r"(?<![A-Za-z0-9.,/-])"
ENDS = r"(?![A-Za-z0-9/]|[.,]\d)"
PATTERNS = [
    re.compile(STARTS + ISO + ENDS),
    re.compile(STARTS + RATED + ENDS),
    re.compile(GRADE),
]
PARTS = ("band", "parameter", "value", "unit", "name", "grade", "limit")


class Texture(TypedDict):
    """One surface texture requirement as printed, where it stands in the text, and its parts:
    the transmission band, the parameter's designation, the value, its unit, the rating's name
    (AA, CLA or RMS), the roughness grade number and a limit word (each as printed; absent is
    "")."""

    printed: str
    start: int
    end: int
    parts: dict[str, str]


def found(text: str) -> list[Texture]:
    """Every surface texture requirement in the text, in reading order; where two readings
    overlap, the one that starts first wins, then the longer."""
    candidates = []
    for pattern in PATTERNS:
        for match in pattern.finditer(text):
            candidates.append((match.start(), -match.end(), match))
    candidates.sort(key=lambda c: (c[0], c[1]))
    readings: list[Texture] = []
    taken_to = -1
    for start, _, match in candidates:
        if start < taken_to:
            continue
        reading: Texture = {
            "printed": match.group(0),
            "start": start,
            "end": match.end(),
            "parts": parts_of(match),
        }
        readings.append(reading)
        taken_to = match.end()
    return readings


def leading(text: str) -> Texture | None:
    """The surface texture requirement the text starts with, if any."""
    readings = found(text)
    if readings and readings[0]["start"] == 0:
        return readings[0]
    return None


def parts_of(match: re.Match[str]) -> dict[str, str]:
    """One match's parts, from whichever writing matched."""
    groups = {name: value or "" for name, value in match.groupdict().items()}
    parts = dict.fromkeys(PARTS, "")
    if "parameter" in groups:
        parts.update(
            band=groups["band"],
            parameter=groups["parameter"],
            value=groups["value"],
            unit=groups["unit"],
            limit=groups["limit"],
        )
    elif "rating" in groups:
        parts.update(value=groups["rating"], name=groups["name"], limit=groups["rated_limit"])
    else:
        parts["grade"] = groups["grade"]
    return parts
