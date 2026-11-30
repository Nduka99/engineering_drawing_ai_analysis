"""Material callouts read in code: wrought aluminium alloys with their temper, titanium alloys by
composition name, and precipitation-hardening (PH) stainless steels with their condition, each
split into its parts exactly as printed.

- Wrought aluminium: the Aluminum Association's International Designation System, as its
  register of alloys (the Teal Sheet, 2018) states it: four digits, the first (1 to 8) naming
  the alloy group, and for a variation a serial capital letter, omitting I, O and Q. The temper
  follows the alloy, separated by a hyphen, as MIL-HDBK-5J Table 3.1.2 (based on ANSI H35.1)
  writes it: F; O, alone or with a digit other than zero; H1, H2 or H3 with a degree 1-9 and an
  optional third digit; W, alone or with 51, 52 or 54; T1 to T10 with additional digits whose
  first is not zero; and P after a temper for a negotiated variation. A space instead of the
  hyphen is read too, as drawings often print it, but only before a temper with a digit, since a
  lone letter after a number is often a unit ("1025 F"). A four-digit number with no temper is read
  only after the family's name ("ALUMINUM", "ALUMINIUM", alone or with "ALLOY" or "ALLOYS") or a
  designation prefix ("AA", "EN AW-"), because years and part numbers are four digits too.
- Titanium: the composition name, groups of a percentage and an element symbol, after "Ti-"
  ("Ti-6Al-4V", "Ti-6Al-2Sn-4Zr-2Mo", MIL-HDBK-5J Table 5.1) or after the family's name
  ("Titanium 6Al-6V-2Sn", as the handbook's references write it). Each symbol must be one of the
  periodic table's, in any case, as drawings are lettered in capitals.
- PH stainless steels: the names MIL-HDBK-5J section 2.6 lists ("15-5PH", "PH13-8Mo", "AM-355",
  "Custom 455"), the first two forms read as a pattern, and the condition the handbook prints
  after them ("H1025", "H1150M", "SCT 850", "TH1050", or "Condition A"). A condition code may be
  joined by a hyphen, as an aluminium temper is. A trade name's letters and number may be joined
  by a hyphen, a space or nothing: the handbook prints "AM-350", SAE's AMS S8840 title "AM350",
  and the producer's data sheet "AM 350".

Neither alloy registration nor composition is checked here; the published registers stay the
test's own record.
"""

import re
from typing import TypedDict

# The periodic table's symbols, IUPAC 2016.
ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se "
    "Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb "
    "Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm "
    "Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
# Two-letter symbols first, so "SN" is tin and not sulphur and nitrogen.
SYMBOL = "(?i:" + "|".join(sorted(ELEMENTS, key=len, reverse=True)) + ")"
PERCENT = r"\d{1,2}(?:\.\d{1,2})?"
GROUPS = rf"{PERCENT}{SYMBOL}(?:-{PERCENT}{SYMBOL})+"
# A family's name may be followed by "ALLOY" or "ALLOYS", in any case.
ALLOY_WORD = r"(?: (?i:ALLOYS?))?"
# A temper or condition follows its alloy after a hyphen (or an en dash), spaced or not.
JOINT = r" ?[-–] ?"
TITANIUM = (
    rf"(?:(?P<ti_name>(?i:TITANIUM){ALLOY_WORD}) (?P<ti_groups>{GROUPS})"
    rf"|(?P<ti_alloy>(?i:Ti)-{GROUPS}))"
)

ALLOY = r"[1-8]\d{3}[A-HJ-NPR-Z]?"
TEMPER = r"(?:F|O[1-9]?|H[1-3][1-9][1-9]?|W(?:5[124])?|T(?:10|[1-9])(?:[1-9]\d{0,3})?)P?"
# After a space instead of the standard's hyphen, only a temper with a digit is read: a lone
# letter after a number is too often a unit ("AGE AT 1025 F").
SPACED_TEMPER = r"(?:O[1-9]|H[1-3][1-9][1-9]?|W5[124]|T(?:10|[1-9])(?:[1-9]\d{0,3})?)P?"
ALUMINIUM = (
    rf"(?:(?P<al_name>(?i:ALUMINI?UM){ALLOY_WORD}) |(?P<al_prefix>AA ?|EN AW-))?"
    rf"(?P<al_alloy>{ALLOY})"
    rf"(?:{JOINT}(?P<al_temper>{TEMPER})| (?P<al_spaced>{SPACED_TEMPER}))?"
)

TRADE_JOINT = r"[- ]?"
PH_NAMES = (
    r"\d{2}-\d{1,2} ?PH|PH ?\d{2}-\d{1,2} ?(?i:Mo)"
    rf"|(?i:AM{TRADE_JOINT}35[05]|Custom{TRADE_JOINT}4(?:5[05]|65))"
)
CONDITION_CODE = r"H\d{3,4}M?|(?:SCT|TH|RH|CH) ?\d{3,4}"
CONDITION_WORD = r"(?i:CONDITION|COND\.?)"
PH = (
    rf"(?P<ph_alloy>{PH_NAMES})"
    rf"(?:,? {CONDITION_WORD} (?P<ph_letter>[A-Z])(?![A-Za-z0-9])"
    rf"|(?:,? (?:{CONDITION_WORD} )?|{JOINT})(?P<ph_code>{CONDITION_CODE}))?"
)
STARTS = r"(?<![A-Za-z0-9.,/-])"
ENDS = r"(?![A-Za-z0-9/]|[.,]\d)"
PATTERNS = [
    ("aluminium", re.compile(STARTS + ALUMINIUM + ENDS)),
    ("titanium", re.compile(STARTS + TITANIUM + ENDS)),
    ("PH stainless steel", re.compile(STARTS + PH + ENDS)),
]
PARTS = ("family", "name", "prefix", "alloy", "temper")


class Material(TypedDict):
    """One material as printed, where it stands in the text, and its parts: the family
    (aluminium, titanium or PH stainless steel), the family's name as printed before the alloy,
    a designation prefix, the alloy, and its temper or condition (each as printed; absent is
    "")."""

    printed: str
    start: int
    end: int
    parts: dict[str, str]


def found(text: str) -> list[Material]:
    """Every material in the text, in reading order; where two readings overlap, the one that
    starts first wins, then the longer."""
    candidates = []
    for family, pattern in PATTERNS:
        for match in pattern.finditer(text):
            parts = parts_of(family, match)
            if parts is not None:
                candidates.append((match.start(), -match.end(), match, parts))
    candidates.sort(key=lambda c: (c[0], c[1]))
    materials: list[Material] = []
    taken_to = -1
    for start, _, match, parts in candidates:
        if start < taken_to:
            continue
        materials.append(
            {"printed": match.group(0), "start": start, "end": match.end(), "parts": parts}
        )
        taken_to = match.end()
    return materials


def parts_of(family: str, match: re.Match[str]) -> dict[str, str] | None:
    """The parts of one match, or None for a four-digit number that names no aluminium alloy
    (no temper, family name or prefix)."""
    groups = {name: value or "" for name, value in match.groupdict().items()}
    parts = dict.fromkeys(PARTS, "")
    parts["family"] = family
    if family == "aluminium":
        temper = groups["al_temper"] or groups["al_spaced"]
        if not (temper or groups["al_name"] or groups["al_prefix"]):
            return None
        parts.update(
            name=groups["al_name"],
            prefix=groups["al_prefix"],
            alloy=groups["al_alloy"],
            temper=temper,
        )
    elif family == "titanium":
        parts["name"] = groups["ti_name"]
        parts["alloy"] = groups["ti_groups"] or groups["ti_alloy"]
    else:
        parts["alloy"] = groups["ph_alloy"]
        parts["temper"] = groups["ph_letter"] or groups["ph_code"]
    return parts
