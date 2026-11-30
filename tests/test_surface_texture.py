"""Surface texture requirements written as text: ISO parameters with their values and units,
microinch ratings with their names, and roughness grades read whole with their parts; near
misses, other measurements and the Rockwell "Rc" refused; and the grammar bounded in time on
hostile text."""

import time

import pytest

from drawing_reader import surface_texture

# (text, parts that are not empty)
FORMS = [
    ("Ra 1.6", {"parameter": "Ra", "value": "1.6"}),
    ("Ra 0,8", {"parameter": "Ra", "value": "0,8"}),
    ("Ra  0,8", {"parameter": "Ra", "value": "0,8"}),
    ("Ra 3.2 µm", {"parameter": "Ra", "value": "3.2", "unit": "µm"}),
    ("Ra 125 µin", {"parameter": "Ra", "value": "125", "unit": "µin"}),
    ("Ra 32 MICROINCHES", {"parameter": "Ra", "value": "32", "unit": "MICROINCHES"}),
    ("Ra 0.8 MAX", {"parameter": "Ra", "value": "0.8", "limit": "MAX"}),
    ("Rz 6,3", {"parameter": "Rz", "value": "6,3"}),
    ("Rz3 6,3", {"parameter": "Rz3", "value": "6,3"}),
    ("Ramax 0,8", {"parameter": "Ramax", "value": "0,8"}),
    ("Wz1max 12", {"parameter": "Wz1max", "value": "12"}),
    ("Rpk 0,4", {"parameter": "Rpk", "value": "0,4"}),
    ("RSm 0,25", {"parameter": "RSm", "value": "0,25"}),
    (
        "0,0025-0,8/Rz 6,8",
        {"band": "0,0025-0,8", "parameter": "Rz", "value": "6,8"},
    ),
    ("-0,8/Rz 6,8", {"band": "-0,8", "parameter": "Rz", "value": "6,8"}),
    ("0,008-/Ra 3,2", {"band": "0,008-", "parameter": "Ra", "value": "3,2"}),
    ("63 RMS", {"value": "63", "name": "RMS"}),
    ("125 AA", {"value": "125", "name": "AA"}),
    ("32 CLA", {"value": "32", "name": "CLA"}),
    ("1/2 AA", {"value": "1/2", "name": "AA"}),
    ("63 RMS MAX", {"value": "63", "name": "RMS", "limit": "MAX"}),
    ("N7", {"grade": "N7"}),
    ("N 12", {"grade": "N 12"}),
]
NOT_TEXTURE = [
    "Ra",
    "Ra1.6",
    "RA 1.6",
    "Rc 46",
    "R 10",
    "Rx 3.2",
    "XRa 3.2",
    "Ra 3.2X",
    "25 µm",
    "125 µin",
    "63 RMSX",
    "N13",
    "N0",
    "NOTE N7",
    "SEE N7 BELOW",
]


@pytest.mark.parametrize(("text", "parts"), FORMS)
def test_each_form_is_read_whole_with_its_parts(text: str, parts: dict[str, str]) -> None:
    found = surface_texture.found(text)
    assert len(found) == 1
    assert found[0]["printed"] == text
    assert {k: v for k, v in found[0]["parts"].items() if v} == parts


@pytest.mark.parametrize("text", NOT_TEXTURE)
def test_near_misses_and_other_measurements_are_not_read(text: str) -> None:
    assert surface_texture.found(text) == []


@pytest.mark.parametrize("text", ["Ra 3.2 µn", "Ra 3.2 µix", "Ra 63 microinchex", "Ra 3.2 mm"])
def test_a_unit_outside_the_sources_is_never_taken(text: str) -> None:
    found = surface_texture.found(text)
    assert [t["printed"] for t in found] == [text.rsplit(" ", 1)[0]]
    assert found[0]["parts"]["unit"] == ""


def test_a_requirement_inside_a_note_and_the_one_a_text_starts_with() -> None:
    note = "ALL MACHINED SURFACES Ra 3.2 EXCEPT AS NOTED; BORE 32 RMS"
    assert [t["printed"] for t in surface_texture.found(note)] == ["Ra 3.2", "32 RMS"]
    assert surface_texture.leading(note) is None
    leading = surface_texture.leading("63 RMS ALL OVER")
    assert leading is not None
    assert leading["printed"] == "63 RMS"


def test_attack_many_note_length_texts_are_read_in_bounded_time() -> None:
    texts = [
        f"ALL OVER Ra {n % 50}.{n % 10} µm EXCEPT BORE {n % 500} RMS; 0,0025-0,8/Rz {n % 9},8"
        for n in range(5000)
    ]
    started = time.perf_counter()
    for text in texts:
        surface_texture.found(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "hostile",
    [
        "1" * 10000,
        "1 " * 5000,
        "Ra " * 3300,
        "Ra 1" + "0" * 10000,
        "1-" * 5000 + "/Ra 1",
        "0," * 5000,
        "63 " * 3300 + "RMS",
        "Rz" + "1" * 10000,
        "N " * 5000,
    ],
)
def test_attack_hostile_text_is_read_in_bounded_time(hostile: str) -> None:
    started = time.perf_counter()
    surface_texture.found(hostile)
    assert time.perf_counter() - started < 0.1
