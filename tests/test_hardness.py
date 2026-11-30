"""Hardness designations: Rockwell, Brinell and Vickers read whole with their parts, value first
as the test standards write them and symbol first as a heat-treatment specification does; near
misses, running fits and unread writings refused; and the grammar bounded in time on hostile
text."""

import time

import pytest

from drawing_reader import hardness

# (text, parts that are not empty)
FORMS = [
    ("59 HRC", {"family": "Rockwell", "scale": "HRC", "value": "59"}),
    ("70 HR30N", {"family": "Rockwell", "scale": "HR30N", "value": "70"}),
    ("85 HR15T", {"family": "Rockwell", "scale": "HR15T", "value": "85"}),
    ("92 HRB", {"family": "Rockwell", "scale": "HRB", "value": "92"}),
    (
        "640 HV 30",
        {"family": "Vickers", "scale": "HV", "value": "640", "condition": "30"},
    ),
    (
        "640 HV 30/20",
        {"family": "Vickers", "scale": "HV", "value": "640", "condition": "30/20"},
    ),
    (
        "420 HV 0,2",
        {"family": "Vickers", "scale": "HV", "value": "420", "condition": "0,2"},
    ),
    (
        "350 HBW 5/750",
        {"family": "Brinell", "scale": "HBW", "value": "350", "condition": "5/750"},
    ),
    (
        "600 HBW 1/30/20",
        {"family": "Brinell", "scale": "HBW", "value": "600", "condition": "1/30/20"},
    ),
    (
        "229 HBW 10/3 000",
        {"family": "Brinell", "scale": "HBW", "value": "229", "condition": "10/3 000"},
    ),
    (
        "120 HBW 2,5/62,5",
        {"family": "Brinell", "scale": "HBW", "value": "120", "condition": "2,5/62,5"},
    ),
    ("300 HB", {"family": "Brinell", "scale": "HB", "value": "300"}),
    ("HRC 46", {"family": "Rockwell", "scale": "HRC", "value": "46"}),
    ("Rc 35", {"family": "Rockwell", "scale": "Rc", "value": "35"}),
    ("RC 35", {"family": "Rockwell", "scale": "RC", "value": "35"}),
    ("Rc 40-45", {"family": "Rockwell", "scale": "Rc", "value": "40", "high": "45"}),
    ("Rc 58 to 65", {"family": "Rockwell", "scale": "Rc", "value": "58", "high": "65"}),
    ("HRC 36 TO 40", {"family": "Rockwell", "scale": "HRC", "value": "36", "high": "40"}),
    (
        "Rc 52 minimum",
        {"family": "Rockwell", "scale": "Rc", "value": "52", "limit": "minimum"},
    ),
    ("HRC 40 MIN", {"family": "Rockwell", "scale": "HRC", "value": "40", "limit": "MIN"}),
    ("59 HRC MAX", {"family": "Rockwell", "scale": "HRC", "value": "59", "limit": "MAX"}),
]
NOT_HARDNESS = [
    "HRC",
    "59HRC",
    "59 HRCX",
    "59 HRI",
    "59 HRJ",
    "59 HR60N",
    "59 HRBW",
    "RC 4",
    "RC4",
    "H7/g6",
    "HV 30",
    "HB 300",
    "SHRC 46",
    "36-40 HRC",
]


@pytest.mark.parametrize(("text", "parts"), FORMS)
def test_each_form_is_read_whole_with_its_parts(text: str, parts: dict[str, str]) -> None:
    found = hardness.found(text)
    assert len(found) == 1
    assert found[0]["printed"] == text
    assert {k: v for k, v in found[0]["parts"].items() if v} == parts


@pytest.mark.parametrize("text", NOT_HARDNESS)
def test_near_misses_fits_and_unread_writings_are_not_read(text: str) -> None:
    assert hardness.found(text) == []


def test_a_designation_inside_a_note_and_the_one_a_text_starts_with() -> None:
    note = "HEAT TREAT TO Rc 40-45 PER MIL-H-6875, HRC 46 (220 ksi) AND ABOVE"
    assert [h["printed"] for h in hardness.found(note)] == ["Rc 40-45", "HRC 46"]
    assert hardness.leading(note) is None
    leading = hardness.leading("HRC 46 (220 ksi)")
    assert leading is not None
    assert leading["printed"] == "HRC 46"


def test_attack_many_note_length_texts_are_read_in_bounded_time() -> None:
    texts = [
        f"HEAT TREAT TO HRC {20 + n % 50}-{25 + n % 45}, VERIFY {n % 700} HBW 10/3 000 {n}"
        for n in range(5000)
    ]
    started = time.perf_counter()
    for text in texts:
        hardness.found(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "hostile",
    [
        "1" * 10000,
        "1 " * 5000,
        "59 HRC " * 1400,
        "HRC 4" + "0" * 10000,
        "640 HV " + "3" * 10000,
        "350 HBW 10/" + "3 000" * 2000,
        "Rc 40" + "-" * 10000,
        "Rc 58 to " * 1100,
        "1," * 5000,
    ],
)
def test_attack_hostile_text_is_read_in_bounded_time(hostile: str) -> None:
    started = time.perf_counter()
    hardness.found(hostile)
    assert time.perf_counter() - started < 0.1
