"""General tolerances: the default a drawing states for dimensions without a tolerance of their
own, read from its title block and notes, and applied to each such dimension.

ISO 2768 is read from IS 2102 (Part 1):1993 and (Part 2):1993, the Bureau of Indian Standards'
adoptions of ISO 2768-1:1989 and ISO 2768-2:1989, published by Public.Resource.Org:

- the designation, "in or near the title block": "ISO 2768" and the Part 1 class (f, m, c, v),
  then the Part 2 class (H, K, L) if Part 2 also applies, then "-E" if the envelope requirement
  applies to every single feature of size ("ISO 2768-m", "ISO 2768-mK", "ISO 2768-mK-E");
- Part 1, Table 1 (linear dimensions) and Table 2 (external radii and chamfer heights), below;
  Table 3 (angles) depends on the length of the angle's shorter side, which a dimension's text
  does not give, so it is named without a value;
- general tolerances do not apply to auxiliary dimensions in brackets or to theoretically exact
  dimensions in frames.

Inch drawings state their defaults as rows by decimal places (".XX ±.01", ".XXX ±.005") and an
angle row ("ANGLES ±1°"). That form is general practice; ASME Y14.100, which governs it, could
not be read. ISO 22081:2021, which replaces ISO 2768-2, is recorded as printed: its indication
clause could not be read.
"""

import re
from typing import NotRequired, TypedDict

from drawing_reader.citations import found as cited
from drawing_reader.drafting import Box

ISO_2768 = re.compile(
    r"(?<![A-Za-z0-9])ISO ?2768(?:-1)?[- ](?P<linear>[fmcvFMCV])(?P<geometric>[hklHKL])?"
    r"(?P<envelope>-[Ee])?(?![A-Za-z0-9])"
)
ISO_22081 = re.compile(r"(?<![A-Za-z0-9])ISO ?22081(?![0-9])")
DECIMALS = re.compile(r"(?<![A-Za-z0-9])(?:X*|0)\.(?P<places>X{1,4}) *± *(?P<value>\d*\.\d+|\d+)")
ANGLE_VALUE = r"\d+(?:\.\d+)?°(?: *\d+['′])?|\d+° *\d+['′]"
ANGLES = re.compile(rf"ANGLES? *± *(?P<value>{ANGLE_VALUE})")
MILLIMETRES = re.compile(r"\b(?:MILLIMET(?:RE|ER)S|MM)\b", re.IGNORECASE)
INCHES = re.compile(r"\bINCH(?:ES)?\b", re.IGNORECASE)
# ISO 2768-1 Table 1: the upper end of each basic size range in millimetres ("0.5 up to 3",
# "over 3 up to 6", ...), and the permissible deviation (±) of each class in it; None where the
# table prints a dash.
SIZE_RANGES = [3, 6, 30, 120, 400, 1000, 2000, 4000]
TABLE_1: dict[str, list[str | None]] = {
    "f": ["0.05", "0.05", "0.1", "0.15", "0.2", "0.3", "0.5", None],
    "m": ["0.1", "0.1", "0.2", "0.3", "0.5", "0.8", "1.2", "2"],
    "c": ["0.2", "0.3", "0.5", "0.8", "1.2", "2", "3", "4"],
    "v": [None, "0.5", "1", "1.5", "2.5", "4", "6", "8"],
}
# ISO 2768-1 Table 2, external radii and chamfer heights: "0.5 up to 3", "over 3 up to 6",
# "over 6".
EDGE_RANGES = [3, 6]
TABLE_2 = {
    "f": ["0.2", "0.5", "1"],
    "m": ["0.2", "0.5", "1"],
    "c": ["0.4", "1", "2"],
    "v": ["0.4", "1", "2"],
}
SMALLEST = 0.5  # millimetres: below it, ISO 2768-1 asks for the deviation beside the size


class Defaults(TypedDict):
    """What a sheet states for dimensions without their own tolerance."""

    iso_2768: dict[str, str] | None  # linear class, geometric class ("" if none), envelope "E"
    iso_22081: str | None  # as printed
    decimals: dict[str, str]  # places ("2") to the printed tolerance ("±.03")
    angles: str | None  # "±1°"
    units: str | None  # "mm" or "in"
    interpretation: list[str]  # ISO 8015 or ASME Y14.5 citations, as printed
    printed: list[str]  # the texts the defaults were read from


class Source(TypedDict):
    page: int
    box: Box
    printed: str


class ColumnEvidence(TypedDict):
    table: Source
    default_heading: Source
    default_value: Source
    units: Source


class Applied(TypedDict):
    """The general tolerance a dimension takes: the rule, the deviation (None when the rule
    gives no value), and for a radius or chamfer, Table 2's deviation beside Table 1's.
    A verified column includes its same-page source regions."""

    rule: str
    tolerance: str | None
    edge_tolerance: str | None
    note: str
    evidence: NotRequired[ColumnEvidence]


def defaults(texts: list[str]) -> Defaults:
    """The defaults the sheet's texts state: title-block values, notes and unlabelled cells."""
    found: Defaults = {
        "iso_2768": None,
        "iso_22081": None,
        "decimals": {},
        "angles": None,
        "units": None,
        "interpretation": [],
        "printed": [],
    }
    for text in texts:
        used = False
        iso = ISO_2768.search(text)
        if iso and found["iso_2768"] is None:
            found["iso_2768"] = {
                "linear": iso.group("linear").lower(),
                "geometric": (iso.group("geometric") or "").upper(),
                "envelope": "E" if iso.group("envelope") else "",
            }
            used = True
        later = ISO_22081.search(text)
        if later and found["iso_22081"] is None:
            found["iso_22081"] = text
            used = True
        for row in DECIMALS.finditer(text):
            found["decimals"].setdefault(str(len(row.group("places"))), "±" + row.group("value"))
            used = True
        angles = ANGLES.search(text)
        if angles and found["angles"] is None:
            found["angles"] = "±" + angles.group("value")
            used = True
        if "DIMENSION" in text.upper() and found["units"] is None:
            if MILLIMETRES.search(text):
                found["units"] = "mm"
                used = True
            elif INCHES.search(text):
                found["units"] = "in"
                used = True
        for citation in cited(text):
            if citation["number"] in ("ISO 8015",) or citation["number"].startswith(
                ("ASME Y14.5", "ANSI Y14.5")
            ):
                found["interpretation"].append(citation["printed"])
                used = True
        if used:
            found["printed"].append(text)
    return found


def exempt(text: str, parts: dict[str, str], basic: bool) -> bool:
    """Whether the dimension states its own limits, or none apply: a tolerance, a fit, MIN or
    MAX, a basic (theoretically exact) frame, or brackets (auxiliary)."""
    words = parts.get("words", "").upper().split()
    bracketed = text.strip().startswith("(") and text.strip().endswith(")")
    own = "tolerance" in parts or "fit" in parts or "MIN" in words or "MAX" in words
    return own or basic or bracketed or "value" not in parts


def places(value: str) -> int:
    return len(value.split(".")[1]) if "." in value else 0


def in_range(size: float, upper_ends: list[int]) -> int | None:
    """The index of the range the size falls in ("over a up to b": b included), or None above
    the last."""
    for index, upper in enumerate(upper_ends):
        if size <= upper:
            return index
    return None


def iso(value: str, symbol: str, angle: bool, chosen: dict[str, str], units: str | None) -> Applied:
    linear = chosen["linear"]
    designation = "ISO 2768-" + linear + chosen["geometric"] + ("-E" if chosen["envelope"] else "")
    if units == "in":
        return applied(
            designation, None, None, "ISO 2768 is in millimetres; the sheet is in inches"
        )
    if angle:
        return applied(
            designation + " Table 3", None, None, "set by the shorter side's length, not read"
        )
    size = float(value)
    if size < SMALLEST:
        return applied(
            designation, None, None, "below 0.5 mm the deviation is given beside the size"
        )
    index = in_range(size, SIZE_RANGES)
    if index is None:
        return applied(designation + " Table 1", None, None, "beyond the table's 4000 mm")
    deviation = TABLE_1[linear][index]
    tolerance = "±" + deviation if deviation else None
    note = "" if deviation else "the table prints no value for this class and size"
    edge = None
    if symbol in ("R", "CR"):
        edge_index = in_range(size, EDGE_RANGES)
        edge = "±" + TABLE_2[linear][2 if edge_index is None else edge_index]
        note = "Table 2 if this is a broken edge's radius; the edge type is not read"
    return applied(designation + " Table 1", tolerance, edge, note)


def applied(rule: str, tolerance: str | None, edge: str | None, note: str) -> Applied:
    return {"rule": rule, "tolerance": tolerance, "edge_tolerance": edge, "note": note}


def general(text: str, parts: dict[str, str], basic: bool, sheet: Defaults) -> Applied | None:
    """The general tolerance a dimension takes under the sheet's defaults; None when it states
    its own limits or none apply."""
    if exempt(text, parts, basic):
        return None
    value = parts["value"]
    angle = "°" in text.split(value, 1)[1][:2]
    chosen = sheet["iso_2768"]
    if chosen is not None:
        return iso(value, parts.get("symbol", ""), angle, chosen, sheet["units"])
    if angle and sheet["angles"]:
        return applied("ANGLES row", sheet["angles"], None, "")
    if sheet["decimals"]:
        row = sheet["decimals"].get(str(places(value)))
        if row is None:
            return applied("decimal rows", None, None, f"no row for {places(value)} decimal places")
        return applied(f"{places(value)}-place row", row, None, "")
    return applied("none stated", None, None, "the sheet states no general tolerance")
