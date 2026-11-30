"""General tolerances: designations read as ISO 2768 writes them, the tables' ranges at their
boundaries (computed by hand from IS 2102 Part 1, the adoption of ISO 2768-1), rows by decimal
places, and dimensions that state their own limits left alone."""

import pytest

from drawing_reader import general_tolerances as gt
from drawing_reader.structure import parts_of

DESIGNATIONS = [
    f"ISO 2768-{linear}{geometric}{envelope}"
    for linear in "fmcv"
    for geometric, envelopes in (
        ("", ("",)),
        ("H", ("", "-E")),
        ("K", ("", "-E")),
        ("L", ("", "-E")),
    )
    for envelope in envelopes
]


@pytest.mark.parametrize("text", DESIGNATIONS)
def test_every_designation_is_read(text: str) -> None:
    linear, rest = text.removeprefix("ISO 2768-")[0], text.removeprefix("ISO 2768-")[1:]
    geometric = rest[:1] if rest[:1] in ("H", "K", "L") else ""
    chosen = gt.defaults([text])["iso_2768"]
    assert chosen == {
        "linear": linear,
        "geometric": geometric,
        "envelope": "E" if "-E" in text else "",
    }


def test_designations_lettered_in_capitals_are_read() -> None:
    chosen = gt.defaults(["GENERAL TOLERANCES ISO 2768-MK"])["iso_2768"]
    assert chosen == {"linear": "m", "geometric": "K", "envelope": ""}


def test_other_numbers_are_not_designations() -> None:
    assert gt.defaults(["ISO 27681-m", "ISO 2768", "ISO 2768-x"])["iso_2768"] is None


def sheet_iso(linear: str, units: str = "mm") -> gt.Defaults:
    sheet = gt.defaults([f"ISO 2768-{linear}", "DIMENSIONS IN MILLIMETRES"])
    sheet["units"] = units
    return sheet


def general(text: str, sheet: gt.Defaults, basic: bool = False) -> gt.Applied | None:
    return gt.general(text, parts_of(text), basic, sheet)


@pytest.mark.parametrize(
    ("text", "linear", "tolerance"),
    [
        ("0.5", "c", "±0.2"),  # 0.5 up to 3
        ("3", "c", "±0.2"),
        ("3.01", "c", "±0.3"),  # over 3 up to 6
        ("6", "c", "±0.3"),
        ("6.5", "c", "±0.5"),  # over 6 up to 30
        ("30", "c", "±0.5"),
        ("31", "c", "±0.8"),  # over 30 up to 120
        ("140", "f", "±0.2"),  # over 120 up to 400
        ("400", "m", "±0.5"),
        ("401", "m", "±0.8"),  # over 400 up to 1000
        ("1500", "m", "±1.2"),  # over 1000 up to 2000
        ("4000", "c", "±4"),  # over 2000 up to 4000
        ("⌀9 THRU", "f", "±0.1"),
        ("4× ⌀9 THRU", "m", "±0.2"),
    ],
)
def test_table_1_by_size_range(text: str, linear: str, tolerance: str) -> None:
    found = general(text, sheet_iso(linear))
    assert found is not None
    assert (found["rule"], found["tolerance"]) == (f"ISO 2768-{linear} Table 1", tolerance)


@pytest.mark.parametrize(
    ("text", "linear", "note_part"),
    [
        ("1", "v", "no value"),  # v prints a dash for 0.5 up to 3
        ("3000", "f", "no value"),  # f prints a dash over 2000
        ("4001", "m", "4000 mm"),
        ("0.4", "m", "below 0.5 mm"),
    ],
)
def test_no_value_where_the_table_gives_none(text: str, linear: str, note_part: str) -> None:
    found = general(text, sheet_iso(linear))
    assert found is not None and found["tolerance"] is None and note_part in found["note"]


@pytest.mark.parametrize(
    ("text", "edge"),
    [("4× R3", "±0.2"), ("R6", "±0.5"), ("R6.5", "±1"), ("R12", "±1")],
)
def test_radii_give_table_2_beside_table_1(text: str, edge: str) -> None:
    found = general(text, sheet_iso("m"))
    assert found is not None and found["edge_tolerance"] == edge
    assert "edge type is not read" in found["note"]


def test_angles_name_table_3_without_a_value() -> None:
    found = general("30°", sheet_iso("m"))
    assert found is not None and found["rule"].endswith("Table 3") and found["tolerance"] is None


def test_iso_2768_on_an_inch_sheet_is_flagged() -> None:
    found = general("4.00", sheet_iso("m", units="in"))
    assert found is not None and found["tolerance"] is None and "inches" in found["note"]


@pytest.mark.parametrize("text", ["10 ±0.1", "⌀30 H8", "(25)", "20 MAX", ".625 ±.005"])
def test_dimensions_with_their_own_limits_take_none(text: str) -> None:
    assert general(text, sheet_iso("m")) is None


def test_a_basic_dimension_takes_none() -> None:
    assert general("25", sheet_iso("m"), basic=True) is None


INCH_SHEET = [".XX ±.03", ".XXX ±.005", "ANGLES ±1°", "DIMENSIONS ARE IN INCHES"]


def test_inch_rows_are_read() -> None:
    sheet = gt.defaults(INCH_SHEET)
    assert sheet["decimals"] == {"2": "±.03", "3": "±.005"}
    assert (sheet["angles"], sheet["units"], sheet["iso_2768"]) == ("±1°", "in", None)


@pytest.mark.parametrize(
    ("text", "tolerance"),
    [
        ("4.00", "±.03"),
        (".380", "±.005"),
        ("4X ⌀.281 THRU", "±.005"),
        ("4X R.12", "±.03"),
        ("30°", "±1°"),
    ],
)
def test_inch_dimensions_take_the_row_of_their_decimal_places(text: str, tolerance: str) -> None:
    found = general(text, gt.defaults(INCH_SHEET))
    assert found is not None and found["tolerance"] == tolerance


def test_a_value_with_no_matching_row_is_flagged() -> None:
    found = general("10", gt.defaults(INCH_SHEET))
    assert found is not None and found["tolerance"] is None and "0 decimal places" in found["note"]


def test_a_sheet_without_defaults_says_so() -> None:
    found = general("25", gt.defaults(["DO NOT SCALE DRAWING."]))
    assert found is not None and found["rule"] == "none stated" and found["tolerance"] is None


def test_interpretation_and_iso_22081_are_recorded_as_printed() -> None:
    sheet = gt.defaults(
        [
            "INTERPRET DIMENSIONS AND TOLERANCES PER ASME Y14.5-2018.",
            "TOLERANCING ISO 8015.",
            "ISO 22081",
        ]
    )
    assert sheet["interpretation"] == ["ASME Y14.5-2018", "ISO 8015"]
    assert sheet["iso_22081"] == "ISO 22081"
