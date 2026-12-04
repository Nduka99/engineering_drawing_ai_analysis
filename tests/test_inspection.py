"""NDT classifications: penetrant and ultrasonic designations read only when their system is
anchored, each checked against the values its source lists; NASA's NDE levels; the penetrant
findings MIL-I-25135E rules out; and the grammar bounded in time on hostile text."""

import time

import pytest

from drawing_reader import inspection


def read(text: str) -> list[tuple[str, str, str]]:
    return [
        (r["parts"]["system"], r["parts"]["key"], r["parts"]["value"])
        for r in inspection.found(text)
    ]


def test_a_penetrant_classification_after_its_document() -> None:
    text = "PENETRANT INSPECT PER MIL-STD-6866, TYPE I, METHOD D, SENSITIVITY LEVEL 3, FORM d"
    assert read(text) == [
        ("penetrant", "type", "I"),
        ("penetrant", "method", "D"),
        ("penetrant", "sensitivity level", "3"),
        ("penetrant", "form", "d"),
    ]


def test_a_classification_before_its_document_and_in_capitals() -> None:
    text = "FLUORESCENT PENETRANT INSPECT TYPE II METHOD C FORM D PER MIL-I-25135E"
    assert read(text) == [
        ("penetrant", "type", "II"),
        ("penetrant", "method", "C"),
        ("penetrant", "form", "D"),
    ]


def test_a_sensitivity_level_anchors_the_penetrant_system_without_a_known_document() -> None:
    text = "INSPECT PER ASTM E1417, TYPE I, METHOD A, SENSITIVITY LEVEL 1/2"
    assert read(text) == [
        ("penetrant", "type", "I"),
        ("penetrant", "method", "A"),
        ("penetrant", "sensitivity level", "1/2"),
    ]


def test_an_ultrasonic_class_after_its_document() -> None:
    text = "ULTRASONIC INSPECT PER AMS-STD-2154, TYPE I, CLASS AA"
    assert read(text) == [("ultrasonic", "type", "I"), ("ultrasonic", "class", "AA")]


@pytest.mark.parametrize("cited", ["ASTM E2375", "ASTM E 2375", "ASTM E-2375"])
def test_an_ultrasonic_class_after_the_practice_that_replaced_its_standard(cited: str) -> None:
    """ASTM E2375 was adopted to replace MIL-STD-2154 for the same applications (its Note 1),
    and MIL-STD-2154's cancellation notice names it."""
    text = f"ULTRASONIC INSPECT PER {cited}, TYPE II, CLASS AAA"
    assert read(text) == [("ultrasonic", "type", "II"), ("ultrasonic", "class", "AAA")]


def test_jsc_wrought_metal_ultrasonic_and_penetrant_specs_anchor_their_classes() -> None:
    assert read("PERFORM CLASS A ULTRASONIC INSPECTION PER JSC PRC-6504") == [
        ("ultrasonic", "class", "A")
    ]
    assert read("TYPE I, LEVEL 3 PER JSC PRC-6506") == [
        ("penetrant", "type", "I"),
        ("penetrant", "sensitivity level", "3"),
    ]
    # A bare LEVEL without an anchoring penetrant document never self-anchors.
    assert read("TYPE I, LEVEL 3") == []


@pytest.mark.parametrize(
    "text",
    [
        "ANODIZE PER MIL-A-8625, TYPE II, CLASS 1",
        "PERFORM ULTRASONIC INSPECTION PER JSC PRC-6510, CLASS A",
        "INSPECT PER ASTM E1417, TYPE I, METHOD D",
        "INSPECT PER ASTM E 1417, TYPE I, METHOD D",
        "INSPECT PER AMS 2644, TYPE I, METHOD D",
        "TYPE I, METHOD A, CLASS AA",
    ],
)
def test_without_an_anchor_nothing_is_read(text: str) -> None:
    assert read(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "PER MIL-STD-6866, TYPE IV",
        "PER MIL-STD-6866, METHOD E",
        "PER MIL-STD-6866, SENSITIVITY LEVEL 5",
        "PER MIL-STD-6866, FORM f",
        "PER MIL-STD-2154, CLASS AAAA",
        "PER MIL-STD-2154, CLASS D",
        "PER MIL-STD-2154, TYPE III",
        "PER MIL-STD-6866, TYPE IX",
    ],
)
def test_a_value_outside_its_system_is_never_read(text: str) -> None:
    assert read(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "PER MIL-STD-6866, TYPE I, METHOD A, SENSITIVITY LEVEL 2-1T",
            [("penetrant", "type", "I"), ("penetrant", "method", "A")],
        ),
        ("THE RADIOGRAPHIC SENSITIVITY LEVEL 2-1T APPLIES", []),
        ("PER MIL-STD-6866, TYPE I, SENSITIVITY LEVEL 3-4", [("penetrant", "type", "I")]),
        ("PER MIL-STD-2154, TYPE I-2, CLASS A-1", []),
    ],
)
def test_a_value_continued_by_a_hyphen_and_a_digit_is_not_that_value(
    text: str, expected: list[tuple[str, str, str]]
) -> None:
    """'2-1T' is a radiographic quality level and '3-4' a range: neither is one level."""
    assert read(text) == expected


def test_each_designation_goes_to_the_nearer_anchor() -> None:
    text = "PER MIL-STD-6866, TYPE II; THEN PER MIL-STD-2154, TYPE I, CLASS A"
    assert read(text) == [
        ("penetrant", "type", "II"),
        ("ultrasonic", "type", "I"),
        ("ultrasonic", "class", "A"),
    ]


def test_nasa_nde_levels_as_jsc_prints_them() -> None:
    text = (
        "EDDY CURRENT INSPECT AREA SHOWN TO SPECIAL LEVEL NDE. SPECIAL NDE CERTIFICATION REQUIRED."
    )
    assert read(text) == [("NASA NDE", "level", "SPECIAL"), ("NASA NDE", "level", "SPECIAL")]
    assert read("TO STANDARD LEVEL NDE") == [("NASA NDE", "level", "STANDARD")]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PER MIL-STD-6866, TYPE II, METHOD A, SENSITIVITY LEVEL 2", 1),
        ("PER MIL-STD-6866, TYPE I, METHOD B, SENSITIVITY LEVEL 1/2", 1),
        ("PER MIL-STD-6866, TYPE III, METHOD C, SENSITIVITY LEVEL 1/2", 2),
        ("PER MIL-STD-6866, TYPE I, METHOD A, SENSITIVITY LEVEL 1/2", 0),
        ("PER MIL-STD-6866, TYPE II, METHOD A", 0),
    ],
)
def test_findings_the_penetrant_source_rules_out(text: str, expected: int) -> None:
    assert len(inspection.findings(inspection.found(text))) == expected


def test_attack_many_note_length_texts_are_read_in_bounded_time() -> None:
    texts = [
        f"PENETRANT INSPECT PER MIL-STD-6866, TYPE I, METHOD {'ABCD'[n % 4]}, "
        f"SENSITIVITY LEVEL {n % 4 + 1}, FORM d; UT PER AMS-STD-2154 CLASS AA {n}"
        for n in range(5000)
    ]
    started = time.perf_counter()
    for text in texts:
        inspection.found(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "hostile",
    [
        "TYPE " * 2000,
        "SENSITIVITY " * 900 + "LEVEL 3",
        "SENSITIVITY LEVEL 3 " * 500,
        "MIL-STD-6866 " * 700,
        "PER MIL-STD-6866 " + "TYPE I " * 1400,
        "SPECIAL " * 1250 + "NDE",
        "1" * 10000,
    ],
)
def test_attack_hostile_text_is_read_in_bounded_time(hostile: str) -> None:
    started = time.perf_counter()
    inspection.found(hostile)
    assert time.perf_counter() - started < 0.1
