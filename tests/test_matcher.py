"""Tests for the matcher that decides whether two writings state the same drawing requirement.

The pairs below were copied by hand from public-domain NIST sources for test parts FTC 06, 07 and
08: the Feature and Specification Index (the answer keys' wording), NIST's spreadsheet of the same
specifications (NIST-FTC-PMI-Definitions.xlsx) and the text layer of the FTC 07 drawing.
"""

import pytest

from drawing_reader.matcher import contains, same, tokens

# The index's wording, then the spreadsheet's, for one requirement (FTC 06 and 07).
SAME_IN_INDEX_AND_SPREADSHEET = [
    ("4X ⌀ .281 ± .008", "4X ⌀.281 ± .008"),
    ("Position ⌀ .015|E|A|B", "⌖ | ⌀.015 | E | A | B"),
    ("Position ⌀ .02 Ⓜ |F", "⌖ |  ⌀.02Ⓜ | F"),
    ("2X S ⌀ 1.250 ± .008", "2X S⌀ 1.250 ± .008"),
    ("Position S ⌀ .025|D|B|C", "⌖ | S⌀ .025 | D | B | C"),
    ("Position ⌀ .025 Ⓜ |A|B|C", "⌖ | ⌀.025Ⓜ | A | B | C"),
    ("Position ⌀ .015|C|A|B", "⌖ | ⌀.015 | C | A | B"),
    ("Position ⌀ .025 Ⓜ |C|A|B", "⌖ | ⌀.025Ⓜ | C | A | B"),
    ("2X CR.50 ± .02", "2X CR .50 ± .02"),
    ("3X ⌀ .875 ±.020 ⟨ST⟩", "3X ⌀.875 ± .020 <ST>"),
    ("3X ⌀ .875 ±.010", "3X ⌀.875 ± .010"),
    ("Position ⌀ .050 ⟨ST⟩ |A|B|C", "⌖ | Ø.050<ST> | A | B | C"),
    ("Position ⌀ .040 Ⓜ | ⌀ .045 / MAX |A|B|C", "⌖ | Ø.040Ⓜ | ⌀.045 MAX | A | B | C"),
    ("Flatness .01/ ⌀ 1.00", "▱ | .01 / Ø1.00"),
    ("Profile .06|A|B|C", "⌓ | .06 | A | B | C"),
    ("Parallelism .03|A", "⫽ | .03 | A"),
]

# A spreadsheet cell holding several lines, then one requirement from the index (FTC 06).
ROW_11 = "2X ⌀.415 ± .008\r\n2X ⌴⌀.625 ± .020 ↧.50 ± .02\r\n⌖ | ⌀.025Ⓜ | A | B | C"
ROW_12 = (
    "2X ⌀.563 ± .008\r\n⌖ | ⌀.015 | C | A | B\r\n2X ⌴ ⌀.813 ± .020 ↧.56 ± .02\r\n"
    "⌖ | ⌀.025Ⓜ | C | A | B"
)
ROW_13 = (
    "4X ⌀.281 ± .008\r\n⌖ | ⌀.015 | E | A | B\r\nF - 4X INDIVIDUALLY\r\n"
    "4X ⌴ ⌀.40 ± .01  ↧.31 ± .02\r\n⌖ |  ⌀.02Ⓜ | F\r\n4X INDIVIDUALLY"
)
ROW_10 = (
    "(⌀1.000) ⌖ |  ⌀.025 | D | B | C\r\n(⌀1.000) ⌖ | ⌀.025 | D | B | C\r\n"
    "(1.106) ⌖ | .025 | A | B | C\r\n(1.106) ⌖ | .025 | A | B | C"
)
IN_SPREADSHEET_ROW = [
    (ROW_11, "⌴⌀ .625 ±.020"),
    (ROW_11, "↧ .50 ±.02"),
    (ROW_12, "↧ .56 ±.02"),
    (ROW_13, "⌴⌀ .40 ±.01"),
    (ROW_13, "↧ .31 ± .02"),
    (ROW_10, "( ⌀ 1.000)"),
    (ROW_10, "(1.106)"),
]

# Parts of FTC 07's text layer as pdfium returns it, then the index's wording.
IN_FTC_07_TEXT = [
    ("2X Ø.250 +.003 -.000.425 F1.2 F1.1 Y Z X", "2X ⌀ .250 +.003/-.000"),
    ("Y Z X 4X Ø.250 +.003 -.001 B P", "4X ⌀ .250 +.003/-.001"),
    ("Y Z X 4X Ø.173 +.005 -.001 .060 A B C", "4X ⌀ .173 +.005/-.001"),
    ("D 4X Ø.281 +.006 -.001 .06 E B C", "4X ⌀ .281 +.006/-.001"),
    ("2X Ø.594 +.012 -.002 3X Ø.875 ±.020", "2X ⌀ .594 +.012/-.002"),
    ("3X Ø.875 ±.020 3X Ø.875 ±.010 B", "3X ⌀ .875 ±.010"),
    (".01 / Ø1.00 4 COPLANAR SURFACES", ".01/ ⌀ 1.00"),
    ("A B C .005 A B C R.012 - .022 INNER AND OUTER RADII", "R.012 - .022"),
    ("A C .015 2 SURFACES F1.1 AND F1.2 2X", "2 SURFACES F1.1 AND F1.2"),
]

# Examples from the matcher's design of writings that must be equal.
SAME_BY_CONVENTION = [
    ("4× ⌀9 THRU", "4X Ø9 THRU"),
    ("4x ⌀9 THRU", "4× ⌀9 THRU"),
    ("Position ⌀0.3|A|B|C", "Position ⌀.3|A|B|C"),
    (".375 ± .006 X 1.500 ± .012", ".375 ± .006 × 1.500 ± .012"),
    ("DO NOT SCALE DRAWING.", "DO NOT SCALE DRAWING"),
]

# FTC 08, labelled before the matcher was written and used to choose none of its rules.
SAME_IN_FTC_08 = [
    ("Parallelism .03 ⒻⓉ |A", "⫽ | .03ⒻⓉ | A"),
    ("Position ⌀ .020 ⓂⒻ |A|B", "⌖ | ⌀ .020ⓂⒻ | A | B"),
    ("Flatness .015", "▱ | .015"),
]
IN_FTC_08 = [
    ("⫽ | .03ⒻⓉ | A\r\n⫽ | .015Ⓣ | D", "Parallelism .015 Ⓣ |D"),
    ("Profile .04|D|E-F / All Around", "⌓ | .04 | D | E-F"),
    ("Profile .015|D|H Ⓜ -J Ⓜ / All Around", "⌓ | .015 | D | HⓂ-JⓂ"),
    ("▱ | .015\r\nL1 <---> L2", "Flatness .015"),
]

# Where NIST's sources disagree, or two requirements differ only a little (FTC 06-08).
DIFFERENT_IN_THE_DATA = [
    ("2X ⌴ ⌀ .812 ±.020", "2X ⌴ ⌀.813 ± .020"),
    ("2X ⌀ .562 ±.008", "2X ⌀.563 ± .008"),
    ("24X R.125 ± .020", "24X R.12 ± .02"),
    ("(SR.500)", "(SR 1.000)"),
    ("4X ⌀ .415 ± .008", "2X ⌀.415 ± .008"),
    ("3X ⌀ .875 ±.020", "3X ⌀ .875 ±.010"),
    ("↧ .50 ± .05", "↧ .50 ±.02"),
    ("Position ⌀ .015|D|G", "Position ⌀ .015|D|H"),
    ("Parallelism .03 ⒻⓉ |A", "Parallelism .03|A"),
    ("⌀ .250 +.003/-.000", "⌀ .250 +.003/-.001"),
    ("Position ⌀ .050 Ⓜ |D|B|C", "⌖ | ⌀.050 | D | B | C"),
    ("( □ 1.100)", "(o 1.100)"),
    ("⌳ 1.00 : 2.00", "⌳ 1.00 : 2:00"),
]


@pytest.mark.parametrize(("first", "second"), SAME_IN_INDEX_AND_SPREADSHEET + SAME_BY_CONVENTION)
def test_two_writings_of_one_requirement_are_the_same(first: str, second: str) -> None:
    assert same(first, second)
    assert same(second, first)


@pytest.mark.parametrize(("text", "value"), IN_SPREADSHEET_ROW + IN_FTC_07_TEXT)
def test_a_requirement_is_found_in_a_longer_writing_that_holds_it(text: str, value: str) -> None:
    assert contains(text, value)


@pytest.mark.parametrize(("first", "second"), SAME_IN_FTC_08)
def test_fresh_pairs_from_ftc_08_are_the_same(first: str, second: str) -> None:
    assert same(first, second)


@pytest.mark.parametrize(("text", "value"), IN_FTC_08)
def test_fresh_pairs_from_ftc_08_are_found(text: str, value: str) -> None:
    assert contains(text, value)


@pytest.mark.parametrize(("first", "second"), DIFFERENT_IN_THE_DATA)
def test_requirements_that_differ_in_the_data_are_not_the_same(first: str, second: str) -> None:
    assert not same(first, second)
    assert not contains(second, first)


def test_a_number_keeps_its_decimal_point_sign_and_trailing_zeros() -> None:
    assert not same("+.003", "+003")
    assert not same(".015", "015")
    assert not same(".25", ".250")
    assert not same("1.5", "1. 5")
    assert not same("+.003/-.000", "+.003/.000")
    assert tokens("+.003 -.000") == ["+", ".003", "-", ".000"]


def test_only_a_lone_leading_zero_is_dropped() -> None:
    assert same("⌀0.015", "⌀.015")
    assert not same("2021-03-25", "2021-3-25")
    assert not same("10.5", "1.5")


def test_letter_case_is_kept() -> None:
    assert not same("⌀20 H7", "⌀20 h7")
    assert not same("POSITION ⌀.1", "⌖ ⌀.1")


def test_circled_letters_are_not_plain_letters() -> None:
    assert not same("⌀.025Ⓜ", "⌀.025 M")
    assert tokens("Ⓜ") == ["Ⓜ"]


def test_every_diameter_form_is_one_symbol() -> None:
    for form in ["⌀", "Ø", "ø", "∅"]:
        assert tokens(form + ".5") == ["⌀", ".5"]


def test_symbol_forms_from_nists_spreadsheet_are_folded() -> None:
    assert same("▱ .01", "⏥ .01")
    assert same("⫽ .03", "∥ .03")
    assert same("⏊ .25", "⟂ .25")
    assert same("<ST>", "⟨ST⟩")
    assert same("◯ .01", "○ .01")


def test_an_x_is_a_times_sign_only_after_a_number() -> None:
    assert tokens("4X") == ["4", "×"]
    assert tokens("2 x 3") == ["2", "×", "3"]
    assert not same("Y Z X", "Y Z ×")
    assert not same("4XR", "4×R")


def test_characteristic_names_become_symbols() -> None:
    assert tokens("Profile of a Line .1") == ["⌒", ".1"]
    assert tokens("Profile of a Surface .1") == ["⌓", ".1"]
    assert tokens("Profile Surface .1") == tokens("Profile .1")
    assert tokens("Total Runout .1") == ["⌰", ".1"]


def test_a_bar_separates_like_a_space() -> None:
    assert same("A|B|C", "A B C")
    assert not same("A|B", "AB")


def test_a_slash_between_numbers_is_kept_and_elsewhere_is_a_line_break() -> None:
    assert not same("1/1", "1 1")
    assert same("+.003/-.000", "+.003 -.000")
    assert same(".045 / MAX", ".045 MAX")


def test_soft_marks_are_optional_except_between_numbers() -> None:
    assert same("NOTES: SEE SHEET 2.", "NOTES SEE SHEET 2")
    assert not same("1:1", "1 1")
    assert same("1.00 : 2.00", "1.00:2.00")


def test_typographic_forms_are_folded() -> None:
    assert same("1″", '1"')
    assert same("−.001", "-.001")
    assert same("A–B", "A-B")
    assert not same('1"', "1")


def test_compatibility_forms_and_invisible_characters_are_folded() -> None:
    micro_sign, greek_mu, soft_hyphen = chr(0xB5), chr(0x3BC), chr(0xAD)
    assert same(f"Ra 32 {micro_sign}in", f"Ra 32 {greek_mu}in")
    assert same(f"DRAW{soft_hyphen}ING", "DRAWING")


def test_words_and_numbers_are_whole() -> None:
    assert not same("therapist", "the rapist")
    assert not contains("3 to 60", "3 to 6")
    assert contains("BREAK EDGES .015 MAX", ".015")
    assert not contains("BREAK EDGES .0150 MAX", ".015")


def test_an_empty_writing_matches_nothing() -> None:
    assert not same("", "")
    assert not same(" | / ", "")
    assert not contains("ANY TEXT", "  ")
