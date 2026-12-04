"""Specification citations: each numbering form found as printed, near misses refused, the
publisher's classification mapped to topics, and a citation kept only where it is printed."""

import pytest

from drawing_reader import citations
from drawing_reader.characters import read
from pdf_pages import text_pdf

# Forms as public sources print them: (text, number, revision).
FORMS = [
    ("AIPS 02-01-001", "AIPS02-01-001", ""),
    ("AIPS01-02-003-01", "AIPS01-02-003-01", ""),
    ("AIPI 03-07-031", "AIPI03-07-031", ""),
    ("IPS 10-04-023-01", "IPS10-04-023-01", ""),
    ("AITM6-0013", "AITM6-0013", ""),
    ("ABP 6-5229", "ABP6-5229", ""),
    ("80-T-35-1107", "80-T-35-1107", ""),
    ("80-T-D533-76660", "80-T-D533-76660", ""),
    ("IPDA 03-051", "IPDA03-051", ""),
    ("I+D-P-123", "I+D-P-123", ""),
    ("ADET1234", "ADET1234", ""),
    ("IGC 04-26-180", "IGC04-26-180", ""),
    ("QVA-Z10-46-04", "QVA-Z10-46-04", ""),
    ("NASA/JSC PRC-4004", "PRC-4004", ""),
    ("JSC PRC-6510", "PRC-6510", ""),
    ("NASA/JSC PRC- 4004", "PRC-4004", ""),
    ("PRC-2001J", "PRC-2001", "J"),
    ("JPR 5322.1", "JPR 5322.1", ""),
    ("JPR 1700.1B", "JPR 1700.1", "B"),
    ("NASA-STD-8739.6", "NASA-STD-8739.6", ""),
    ("SSP 30233", "SSP 30233", ""),
    ("SAE AMS 2759/1E", "AMS2759/1", "E"),
    ("AMS2700F", "AMS2700", "F"),
    ("SAEAMS2631", "AMS2631", ""),
    ("AMS-QQ-A-250/4", "AMS-QQ-A-250/4", ""),
    ("SAE AMS-H-6875A", "AMS-H-6875", "A"),
    ("AMS-STD-2154", "AMS-STD-2154", ""),
    ("SAE AS9100", "AS9100", ""),
    ("AS9102B", "AS9102", "B"),
    ("ARP1917", "ARP1917", ""),
    ("ASTM E1417/E1417M-21", "ASTM E1417", "21"),
    ("ASTM A967", "ASTM A967", ""),
    ("ASTM A 108", "ASTM A108", ""),  # MIL-HDBK-5J
    ("ASTM E 2375", "ASTM E2375", ""),  # NASA JSC PRC-6510
    ("ASTM E-2375", "ASTM E2375", ""),  # NASA-STD-5009C
    ("MIL-STD-100G", "MIL-STD-100", "G"),
    ("MIL-A-8625F", "MIL-A-8625", "F"),
    ("MIL-R-12345/6", "MIL-R-12345/6", ""),
    ("MIL-DTL-5541", "MIL-DTL-5541", ""),
    ("DOD-D-1000", "DOD-D-1000", ""),
    ("A-A-2946", "A-A-2946", ""),
    ("AWS D17.1/D17.1M:2017", "AWS D17.1", "2017"),
    ("ASME Y14.5-2018", "ASME Y14.5", "2018"),
    ("ASME Y14.100M", "ASME Y14.100M", ""),
    ("ANSI Y14.5M-1982", "ANSI Y14.5M", "1982"),
    ("ISO 2768-1", "ISO 2768-1", ""),
    ("ISO 8015", "ISO 8015", ""),
    ("BS EN 10204", "EN 10204", ""),
    ("EN 2002-16", "EN 2002-16", ""),
    ("IPC-D-325", "IPC-D-325", ""),
]


@pytest.mark.parametrize(("text", "number", "revision"), FORMS)
def test_each_measured_form_is_read_whole(text: str, number: str, revision: str) -> None:
    found = citations.found(text)
    assert [(c["printed"], c["number"], c["revision"]) for c in found] == [(text, number, revision)]


@pytest.mark.parametrize(
    "text",
    [
        "AIPS02-01-0011",  # a digit added
        "AIPS02-01-01",  # a digit dropped
        "AIPS02/01/001",  # the separator changed
        "AIPX02-01-001",  # the prefix changed
        "XAMS 2700",  # glued to a word
        "PRC-40041",
        "MS21209F4-10L",  # a standard part, not a specification
        "NAS1149",
        "CLASS9100",
        "ASTM E/2375",  # a separator no source prints
        "ASTM E.2375",
        "ASTM E--2375",
    ],
)
def test_near_misses_and_standard_parts_are_no_citations(text: str) -> None:
    assert citations.found(text) == []


def test_qualifiers_and_case_follow_the_citation() -> None:
    found = citations.found("PASSIVATE PER NASA/JSC PRC-5002, METHOD 1, TYPE VI")
    assert found[0]["qualifiers"] == {"METHOD": "1", "TYPE": "VI"}
    found = citations.found("WELD PER NASA/JSC PRC-0007, Class E")
    assert found[0]["qualifiers"] == {"CLASS": "E"}
    found = citations.found("EDDY CURRENT INSPECT PER NASA/JSC PRC-6509 TO STANDARD LEVEL NDE.")
    assert found[0]["qualifiers"] == {}


def test_a_revision_written_after_the_number() -> None:
    found = citations.found("ANODIZE PER MIL-A-8625, REV. F, TYPE II")
    assert (found[0]["number"], found[0]["revision"]) == ("MIL-A-8625", "F")
    assert found[0]["qualifiers"] == {"TYPE": "II"}


def test_overlapping_forms_give_one_citation() -> None:
    found = citations.found("QUALITY SYSTEM PER BS EN ISO 9001:2015.")
    assert [(c["family"], c["number"], c["revision"]) for c in found] == [
        ("ISO", "ISO 9001", "2015")
    ]


def test_a_class_after_a_standard_still_cites_it() -> None:
    assert [c["number"] for c in citations.found("ISO 2768-mK")] == ["ISO 2768"]


def test_several_citations_in_reading_order() -> None:
    text = "INSTALL INSERTS PER NASA/JSC PRC-9008. SEAL WITH PRIMER PER NASA/JAC PRC-4004."
    assert [(c["printed"], c["number"]) for c in citations.found(text)] == [
        ("NASA/JSC PRC-9008", "PRC-9008"),
        ("PRC-4004", "PRC-4004"),
    ]


def test_a_citation_missing_its_series_is_not_read() -> None:
    """'NASA/JSC-9008' drops PRC; the grammar does not guess it (a known miss)."""
    assert citations.found("INSERT THRU PER NASA/JSC-9008") == []


INDEX = {
    "airbus": {
        "AIPS02-01-001": {"title": "CHROMIC ACID ANODIZING", "commodities": ["CP"]},
        "AIPS04-00-000": {"title": "HEAT TREATMENT", "commodities": ["HT"]},
        "ABP6-5229": {"title": "MAGNETIC PARTICLE", "commodities": ["NDT"]},
        "AIPS01-04-018": {"title": "PLASMA ARC WELDING", "commodities": ["WELD"]},
        "AIPS01-00-001": {"title": "SEALING", "commodities": []},
        "AIPS02-02-003": {"title": "BLASTING", "commodities": ["CP", "SE"]},
    },
    "jsc": {
        "PRC-5002": {"title": "Passivation", "family": "coatings and finishes"},
        "PRC-2001": {"title": "Heat treatment", "family": "heat treatment"},
        "PRC-6510": {"title": "Ultrasonic", "family": "inspection"},
        "PRC-0002": {"title": "Welding", "family": "welding"},
    },
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("AIPS 02-01-001", ["finish"]),
        ("AIPS 04-00-000", ["heat treatment"]),
        ("ABP 6-5229", ["inspection"]),
        ("AIPS 01-04-018", []),
        ("AIPS 01-00-001", []),
        ("AIPS 02-02-003", ["finish"]),
        ("AIPS 09-09-999", None),  # not in the publisher's table
        ("PRC-5002", ["finish"]),
        ("PRC-2001", ["heat treatment"]),
        ("PRC-6510", ["inspection"]),
        ("PRC-0002", []),
        ("AMS 2700", None),  # SAE publishes no classification here
    ],
)
def test_topics_come_from_the_publishers_classification(
    text: str, expected: list[str] | None
) -> None:
    assert citations.topics(citations.found(text)[0], INDEX) == expected


def test_a_citation_is_kept_only_where_it_is_printed() -> None:
    page = read(
        text_pdf(
            [
                {"text": "ANODIZE PER AIPS 02-01-001", "x": 100.0, "y": 200.0},
                {"text": "HEAT TREAT PER AIPS 04-00-000", "x": 100.0, "y": 50.0},
            ]
        )
    )[0]
    box = page["objects"][0]["box"]
    planted = citations.found("ANODIZE PER AIPS 02-01-001 AND HEAT TREAT PER AIPS 04-00-000")
    kept = citations.in_box(planted, page["chars"], box)
    assert [c["number"] for c in kept] == ["AIPS02-01-001"]
