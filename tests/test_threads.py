"""Screw thread designations: each standard form read whole with its parts, near misses refused,
callouts found at the start of a text, and the grammar bounded in time on hostile text."""

import time

import pytest

from drawing_reader import threads

# Forms as the standards and public texts print them: (text, parts that are not empty).
FORMS = [
    ("M8", {"system": "M", "size": "8"}),
    ("M8 × 1,25", {"system": "M", "size": "8", "pitch": "1,25"}),
    ("M10x1-5g6g", {"system": "M", "size": "10", "pitch": "1", "tolerance": "5g6g"}),
    ("M6 – 6H/6g", {"system": "M", "size": "6", "tolerance": "6H/6g"}),
    (
        "M20 × 2 – 5H – S",
        {"system": "M", "size": "20", "pitch": "2", "tolerance": "5H", "engagement": "S"},
    ),
    (
        "M16 × Ph3P1,5 (two starts) – 6H",
        {
            "system": "M",
            "size": "16",
            "lead": "3",
            "pitch": "1,5",
            "starts": "two",
            "tolerance": "6H",
        },
    ),
    (
        "M6 × 0,75 – 5h6h – S – LH",
        {
            "system": "M",
            "size": "6",
            "pitch": "0,75",
            "tolerance": "5h6h",
            "engagement": "S",
            "hand": "LH",
        },
    ),
    ("MJ8x1-4h6h", {"system": "MJ", "size": "8", "pitch": "1", "tolerance": "4h6h"}),
    ("MJS 6.5x1-4H5H", {"system": "MJS", "size": "6.5", "pitch": "1", "tolerance": "4H5H"}),
    (
        "0.2500-28 UNJF-3A",
        {"system": "UN", "size": "0.2500", "per_inch": "28", "series": "UNJF", "tolerance": "3A"},
    ),
    (
        "0.2500-32 UNJEF-3B",
        {"system": "UN", "size": "0.2500", "per_inch": "32", "series": "UNJEF", "tolerance": "3B"},
    ),
    (
        "2.500 - 28UNS-2A",
        {"system": "UN", "size": "2.500", "per_inch": "28", "series": "UNS", "tolerance": "2A"},
    ),
    (
        "1/4-20 UNC-2B",
        {"system": "UN", "size": "1/4", "per_inch": "20", "series": "UNC", "tolerance": "2B"},
    ),
    (
        "1-1/4-7 UNC-2A-LH",
        {
            "system": "UN",
            "size": "1-1/4",
            "per_inch": "7",
            "series": "UNC",
            "tolerance": "2A",
            "hand": "LH",
        },
    ),
    (
        "#10-32 UNF-2B",
        {"system": "UN", "size": "#10", "per_inch": "32", "series": "UNF", "tolerance": "2B"},
    ),
    (
        "2.0000-4.5 UNJC-3A",
        {"system": "UN", "size": "2.0000", "per_inch": "4.5", "series": "UNJC", "tolerance": "3A"},
    ),
    (
        "1.0625-12 UN-1AR",
        {"system": "UN", "size": "1.0625", "per_inch": "12", "series": "UN", "tolerance": "1AR"},
    ),
    ("1/4-20 UNRC", {"system": "UN", "size": "1/4", "per_inch": "20", "series": "UNRC"}),
]

# Near misses: a class outside the standards, wrong series letters, a pitch missing after "x",
# letters glued on, and things drawings print that are no thread.
NOT_THREADS = [
    "M10x-6H",
    "XM10x1.25-6H",
    "1/4-20 UMC-2B",
    "1/4-20 UNX-2B",
    "A1/4-20 UNC-2B",
    "M83248/1-110",
    "MS21209F4-10L",
    "AMS 2700",
    "2021-03-25",
    "⌀20 M6",
    "UNLESS OTHERWISE SPECIFIED",
]


@pytest.mark.parametrize(("text", "parts"), FORMS)
def test_each_standard_form_is_read_whole_with_its_parts(text: str, parts: dict[str, str]) -> None:
    found = threads.found(text)
    assert len(found) == 1
    assert found[0]["printed"] == text
    assert {k: v for k, v in found[0]["parts"].items() if v} == parts


@pytest.mark.parametrize("text", NOT_THREADS)
def test_near_misses_are_no_threads(text: str) -> None:
    assert threads.found(text) == []


@pytest.mark.parametrize(
    ("text", "tolerance"),
    [
        ("M10x1.25-6K", ""),
        ("M10x1.25-9H", ""),
        ("M10x1.25-2g", ""),
        ("M10x1.25-6HX", ""),
        ("1/4-20 UNC-4A", ""),
    ],
)
def test_a_class_outside_the_standard_is_left_off(text: str, tolerance: str) -> None:
    """The thread is read up to the dash before the class, so the class stays in the rest of
    the text as printed, never taken as the thread's."""
    found = threads.found(text)
    assert len(found) == 1
    assert found[0]["parts"]["tolerance"] == tolerance
    assert found[0]["end"] <= text.rindex("-")


def test_several_threads_in_reading_order() -> None:
    text = "INSTALL M6 AND M8 × 1 SCREWS; TAP 10-32 UNF-2B"
    assert [t["printed"] for t in threads.found(text)] == ["M6", "M8 × 1", "10-32 UNF-2B"]


def test_a_callout_starts_with_its_thread_after_a_count() -> None:
    called = threads.callout("4X M6x1-6H ↧ 12")
    assert called is not None
    count, thread = called
    assert count == "4"
    assert thread["printed"] == "M6x1-6H"


def test_text_that_only_mentions_a_thread_is_no_callout() -> None:
    assert threads.callout("INSTALL INSERT .250-28 UNF-3B") is None
    assert threads.callout("⌀20 H7") is None


def test_attack_many_note_length_texts_are_read_in_bounded_time() -> None:
    texts = [
        f"{n}X M{n % 90 + 1}x1.5-6H THRU PER NOTE {n}; 1/4-20 UNC-2B ↧ .50" for n in range(5000)
    ]
    started = time.perf_counter()
    for text in texts:
        threads.found(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "hostile",
    [
        "1" * 10000,
        "M" + "1" * 10000,
        "1/4" + "-" * 10000 + "20",
        "M8" + " " * 10000 + "x",
        "M8 x 1" + " -" * 5000,
        ("1-" * 5000),
        ("M8x1-6H/" * 1250),
    ],
)
def test_attack_hostile_text_is_read_in_bounded_time(hostile: str) -> None:
    started = time.perf_counter()
    threads.found(hostile)
    threads.callout(hostile)
    assert time.perf_counter() - started < 0.1
