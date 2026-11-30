"""Material callouts: aluminium alloys with tempers, titanium composition names and PH stainless
steels with conditions, read whole with their parts; near misses, units and out-of-scope
materials refused; and the grammar bounded in time on hostile text."""

import time

import pytest

from drawing_reader import materials

# (text, parts that are not empty)
FORMS = [
    ("7075-T7351", {"family": "aluminium", "alloy": "7075", "temper": "T7351"}),
    ("2024-T351", {"family": "aluminium", "alloy": "2024", "temper": "T351"}),
    ("7075 T6511", {"family": "aluminium", "alloy": "7075", "temper": "T6511"}),
    ("6061-T6P", {"family": "aluminium", "alloy": "6061", "temper": "T6P"}),
    ("5083-H111", {"family": "aluminium", "alloy": "5083", "temper": "H111"}),
    ("1100-O", {"family": "aluminium", "alloy": "1100", "temper": "O"}),
    ("2219-W52", {"family": "aluminium", "alloy": "2219", "temper": "W52"}),
    ("7075-T1051", {"family": "aluminium", "alloy": "7075", "temper": "T1051"}),
    ("2024A-T3", {"family": "aluminium", "alloy": "2024A", "temper": "T3"}),
    (
        "AA7075-T73",
        {"family": "aluminium", "prefix": "AA", "alloy": "7075", "temper": "T73"},
    ),
    (
        "EN AW-2024-T3",
        {"family": "aluminium", "prefix": "EN AW-", "alloy": "2024", "temper": "T3"},
    ),
    (
        "ALUMINIUM ALLOY 6082-T6",
        {"family": "aluminium", "name": "ALUMINIUM ALLOY", "alloy": "6082", "temper": "T6"},
    ),
    ("ALUMINUM 6061", {"family": "aluminium", "name": "ALUMINUM", "alloy": "6061"}),
    ("Ti-6Al-4V", {"family": "titanium", "alloy": "Ti-6Al-4V"}),
    ("TI-6AL-2SN-4ZR-2MO", {"family": "titanium", "alloy": "TI-6AL-2SN-4ZR-2MO"}),
    ("Ti-4.5Al-3V-2Fe-2Mo", {"family": "titanium", "alloy": "Ti-4.5Al-3V-2Fe-2Mo"}),
    ("15-5PH H1025", {"family": "PH stainless steel", "alloy": "15-5PH", "temper": "H1025"}),
    (
        "17-4PH, CONDITION H1150M",
        {"family": "PH stainless steel", "alloy": "17-4PH", "temper": "H1150M"},
    ),
    ("PH13-8Mo H950", {"family": "PH stainless steel", "alloy": "PH13-8Mo", "temper": "H950"}),
    ("17-7PH Condition A", {"family": "PH stainless steel", "alloy": "17-7PH", "temper": "A"}),
    ("AM-355 SCT 850", {"family": "PH stainless steel", "alloy": "AM-355", "temper": "SCT 850"}),
    (
        "Custom 455 H1000",
        {"family": "PH stainless steel", "alloy": "Custom 455", "temper": "H1000"},
    ),
    # The family's name before a titanium composition, as MIL-HDBK-5J writes "Titanium
    # 6Al-6V-2Sn" in its references.
    ("Titanium 6Al-4V", {"family": "titanium", "name": "Titanium", "alloy": "6Al-4V"}),
    (
        "TITANIUM ALLOY 6AL-2SN-4ZR-2MO",
        {"family": "titanium", "name": "TITANIUM ALLOY", "alloy": "6AL-2SN-4ZR-2MO"},
    ),
    # The family's name in the plural, as the handbook writes "Aluminum Alloys 7049-T73".
    ("Aluminum Alloys 7050", {"family": "aluminium", "name": "Aluminum Alloys", "alloy": "7050"}),
    (
        "ALUMINIUM ALLOYS 7075-T73",
        {"family": "aluminium", "name": "ALUMINIUM ALLOYS", "alloy": "7075", "temper": "T73"},
    ),
    # A PH condition joined by a hyphen, as an aluminium temper is.
    ("17-7 PH-CH900", {"family": "PH stainless steel", "alloy": "17-7 PH", "temper": "CH900"}),
    ("15-5PH-H1025", {"family": "PH stainless steel", "alloy": "15-5PH", "temper": "H1025"}),
    # A trade name's letters and number joined by a space or nothing, as SAE's AMS S8840
    # ("AM350 and AM355") and the producer ("AM 350") write it.
    ("AM350", {"family": "PH stainless steel", "alloy": "AM350"}),
    ("AM 355 SCT 850", {"family": "PH stainless steel", "alloy": "AM 355", "temper": "SCT 850"}),
    ("Custom465 H950", {"family": "PH stainless steel", "alloy": "Custom465", "temper": "H950"}),
]

NOT_MATERIALS = [
    "6061",  # a four-digit number alone
    "2021-03-25",  # a date
    "AGE AT 1025 F FOR 4 HR",  # a temperature, not a temper
    "AMS 4027",  # a specification
    "9075-T6",  # group 9 is unused
    "2024I-T3",  # I, O and Q are never serial letters
    "X7075-T6",  # a letter glued on
    "Ti-6A1-4V",  # A is no element
    "STAINLESS STEEL 316L",  # out of scope
    "MS21209F4-10L",  # a standard part number
    "Titanium 6A1-4V",  # A is no element, after the family's name too
    "TITANIUM 6AL",  # one group names no alloy
    "Aluminum Alloys 9075",  # group 9 after the plural name
    "AM 3500",  # a four-digit number after a trade name's letters
    "AM-3550 SCT 850",
]


@pytest.mark.parametrize(("text", "parts"), FORMS)
def test_each_form_is_read_whole_with_its_parts(text: str, parts: dict[str, str]) -> None:
    found = materials.found(text)
    assert len(found) == 1
    assert found[0]["printed"] == text
    assert {k: v for k, v in found[0]["parts"].items() if v} == parts


@pytest.mark.parametrize("text", NOT_MATERIALS)
def test_near_misses_units_and_other_materials_are_not_read(text: str) -> None:
    assert materials.found(text) == []


@pytest.mark.parametrize("text", ["7075-T0", "7075-H51", "7075-O0", "7075-T6X"])
def test_a_temper_outside_the_system_is_never_read(text: str) -> None:
    assert materials.found(text) == []


def test_a_material_inside_a_note_with_its_specification() -> None:
    found = materials.found("MATERIAL: ALUMINUM 7075-T651 PER ASTM B209.")
    assert [m["printed"] for m in found] == ["ALUMINUM 7075-T651"]


def test_the_plural_name_then_a_second_alloy_as_the_handbook_writes_them() -> None:
    found = materials.found("Aluminum Alloys 7049-T73 and 7175-T736")
    assert [m["printed"] for m in found] == ["Aluminum Alloys 7049-T73", "7175-T736"]
    assert found[0]["parts"]["name"] == "Aluminum Alloys"


def test_attack_many_note_length_texts_are_read_in_bounded_time() -> None:
    texts = [
        f"MATERIAL: ALUMINUM {2000 + n % 6000}-T{n % 9 + 1}51 PER AMS 4045, 15-5PH H1025 {n}"
        for n in range(5000)
    ]
    started = time.perf_counter()
    for text in texts:
        materials.found(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "hostile",
    [
        "1" * 10000,
        "Ti-" + "6Al-" * 2500,
        "ALUMINUM " * 1100,
        "7075" + "-" * 10000,
        "17-4PH" + " " * 10000 + "H",
        "Ti-6" + "A" * 10000,
        "TITANIUM ALLOY " * 700,
        "Titanium 6" + "Al-6" * 2500,
        "ALUMINUM ALLOYS " * 650,
        "AM " * 3400,
        "17-4PH-" * 1500,
    ],
)
def test_attack_hostile_text_is_read_in_bounded_time(hostile: str) -> None:
    started = time.perf_counter()
    materials.found(hostile)
    assert time.perf_counter() - started < 0.1
