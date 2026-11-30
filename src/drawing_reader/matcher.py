"""Decide whether two writings state the same drawing requirement, or whether one holds the other.

A value the reader keeps is compared twice: with an independent re-read of its place on the sheet,
and with an answer key written by other hands. Sources write one requirement in many ways: NIST's
index writes "Position ⌀ .015|E|A|B" where NIST's spreadsheet writes "⌖ | ⌀.015 | E | A | B" and
the drawing's text layer holds "Ø.015 E A B". So each writing is folded into a list of tokens
(numbers, runs of letters, single other characters) and the lists are compared.

Rules carried from the author's care-inspection-reader (github.com/Nduka99/care-inspection-reader,
`quotes.py`, MIT; itself adapted from the author's homecare_intelligence and PetroKnowledge
projects): the same words in the same order; spacing free where different kinds of character meet
and fixed inside a word or number ("therapist" is not "the rapist"); whole tokens only ("3 to 6" is
not in "3 to 60"); a comma, semicolon, colon or full stop may be added or dropped except between two
numbers; typographic and compatibility forms folded; invisible format characters dropped.

Rules added for drawings:
- a number keeps its decimal point, sign and trailing zeros, which set its tolerance on an inch
  drawing (".25" is not ".250"); only a lone leading zero is dropped ("0.015" is ".015");
- letter case is kept: ISO 286-1 marks holes with capitals and shafts with small letters
  ("H7" is not "h7");
- circled letters are kept apart from plain ones ("Ⓜ", maximum material condition, is not "M");
- the characters sources use for one symbol are folded to one, an "x" after a number is the "×"
  of "4X" or ".006 X 1.500", and a geometric characteristic's name becomes its symbol;
- a bar (a frame's cell boundary, drawn as a line on the sheet) and a slash that does not join two
  numbers (NIST's index writes a line break as "/") count as spacing.
"""

import re
import unicodedata

TYPOGRAPHY = str.maketrans(
    dict.fromkeys("‘’‚′", "'") | dict.fromkeys("“”„″", '"') | dict.fromkeys("–—−‐‑", "-")
)
# One character for each drawing symbol that sources write in several ways. NIST's spreadsheet
# uses ▱ for flatness, ⫽ for parallelism, ⏊ for perpendicularity, and both Ø and ⌀ for diameter.
SYMBOLS = str.maketrans(
    dict.fromkeys("Øø∅", "⌀")
    | dict.fromkeys("⏊⊥", "⟂")
    | {"▱": "⏥", "⫽": "∥", "◯": "○", "⟨": "<", "⟩": ">"}
)
# Unicode's Enclosed Alphanumerics block: circled letters are GD&T modifiers, and compatibility
# folding would turn them into plain letters.
CIRCLED = range(0x2460, 0x2500)
TOKEN = re.compile(r"\d*\.\d+|\d+|[^\W\d_]+|\S")
NUMBER = re.compile(r"\d*\.\d+|\d+")
# The fourteen geometric characteristics as ASME Y14.5 names them, and the two shorter names
# NIST's index uses for profile of a surface. Matched with their case, as answer keys write them,
# in this order: a longer name comes before the shorter one it starts with.
CHARACTERISTICS = {
    "Straightness": "⏤",
    "Flatness": "⏥",
    "Circularity": "○",
    "Cylindricity": "⌭",
    "Profile of a Line": "⌒",
    "Profile of a Surface": "⌓",
    "Profile Surface": "⌓",
    "Profile": "⌓",
    "Angularity": "∠",
    "Perpendicularity": "⟂",
    "Parallelism": "∥",
    "Position": "⌖",
    "Concentricity": "◎",
    "Symmetry": "⌯",
    "Circular Runout": "↗",
    "Total Runout": "⌰",
}
SOFT_MARKS = {",", ";", ":", "."}
TIMES = {"x", "X"}


def folded(text: str) -> str:
    """The text with typographic, compatibility and symbol forms folded to one each, and
    invisible format characters left out."""
    out = []
    for char in text:
        if unicodedata.category(char) == "Cf":
            continue
        char = char.translate(TYPOGRAPHY)
        if ord(char) not in CIRCLED:
            char = unicodedata.normalize("NFKC", char).translate(TYPOGRAPHY)
        out.append(char.translate(SYMBOLS))
    return "".join(out)


def is_number(token: str) -> bool:
    return NUMBER.fullmatch(token) is not None


def name_at(raw: list[str], index: int) -> tuple[str, int] | None:
    """The symbol for a characteristic's name starting at `index`, and how many tokens the name
    takes."""
    for name, symbol in CHARACTERISTICS.items():
        words = name.split()
        if raw[index : index + len(words)] == words:
            return symbol, len(words)
    return None


def with_symbols(raw: list[str]) -> list[str]:
    """The tokens with each characteristic's name replaced by its symbol."""
    out = []
    index = 0
    while index < len(raw):
        found = name_at(raw, index)
        if found is None:
            out.append(raw[index])
            index += 1
        else:
            out.append(found[0])
            index += found[1]
    return out


def is_spacing(raw: list[str], index: int) -> bool:
    """Whether the token only separates its neighbours: a bar always; a slash or a soft mark
    unless it joins two numbers ("1/1", "1:1", "1. 5")."""
    token = raw[index]
    if token == "|":
        return True
    if token != "/" and token not in SOFT_MARKS:
        return False
    inside = 0 < index < len(raw) - 1
    return not (inside and is_number(raw[index - 1]) and is_number(raw[index + 1]))


def tokens(text: str) -> list[str]:
    """The writing as the tokens two writings are compared by."""
    raw = with_symbols(TOKEN.findall(folded(text)))
    kept: list[str] = []
    for index, token in enumerate(raw):
        if is_spacing(raw, index):
            continue
        if token in TIMES and kept and is_number(kept[-1]):
            token = "×"
        if token.startswith("0."):
            token = token[1:]
        kept.append(token)
    return kept


def same(first: str, second: str) -> bool:
    """Whether the two writings state the same requirement. An empty writing matches nothing."""
    first_tokens = tokens(first)
    return bool(first_tokens) and first_tokens == tokens(second)


def contains(text: str, value: str) -> bool:
    """Whether the text holds the value as whole tokens. An empty value is never held."""
    wanted = tokens(value)
    if not wanted:
        return False
    have = tokens(text)
    for start in range(len(have) - len(wanted) + 1):
        if have[start : start + len(wanted)] == wanted:
            return True
    return False
