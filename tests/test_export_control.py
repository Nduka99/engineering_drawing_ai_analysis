"""Export-control classifications: ECCNs by the EAR's structure, EAR99, USML categories and the
UK lists' entries, each read only where its system is named or anchored; the laws a text cites;
the findings against the pinned catalogues; and the grammar bounded in time on hostile text."""

import time

import pytest

from drawing_reader import export_control

WARNING = (
    "WARNING - THIS DOCUMENT CONTAINS TECHNICAL DATA WHOSE EXPORT IS RESTRICTED BY THE ARMS "
    "EXPORT CONTROL ACT (TITLE 22, USC, SECTION 2751 ET SEQ.) OR EXECUTIVE ORDER 12470. "
    "VIOLATIONS OF THESE EXPORT LAWS ARE SUBJECT TO SEVERE CRIMINAL PENALTIES."
)


def read(text: str) -> list[tuple[str, str, str]]:
    return [
        (r["parts"]["system"], r["parts"]["key"], r["parts"]["value"])
        for r in export_control.found(text)
    ]


def classifications(text: str) -> list[tuple[str, str, str]]:
    return [r for r in read(text) if r[1] != "law"]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("ECCN 9E991", "9E991"),
        ("ECCN: 9A610.x", "9A610.x"),
        ("ECCN 3A002.c.4.b.1", "3A002.c.4.b.1"),
        ("EXPORT CLASSIFICATION ECCN 9A610.y.1.", "9A610.y.1"),
    ],
)
def test_an_eccn_after_its_key(text: str, value: str) -> None:
    assert read(text) == [("EAR", "ECCN", value)]


def test_a_list_after_the_plural_key() -> None:
    text = "FOR ITEMS CONTROLLED UNDER ECCNs 0A506, 0A507, and 0A508 AS FOLLOWS"
    assert [v for _, _, v in read(text)] == ["0A506", "0A507", "0A508"]


def test_ear99_stands_alone_and_is_no_citation_of_the_ear() -> None:
    assert read("EXPORT CLASSIFICATION: EAR99") == [("EAR", "EAR99", "EAR99")]


def test_an_unkeyed_eccn_is_read_where_the_ear_is_named() -> None:
    assert read("CLASSIFIED 9E991 UNDER THE EAR") == [
        ("EAR", "ECCN", "9E991"),
        ("EAR", "law", "EAR"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "PART NO. 9E991-3",  # no system named: a part or CAGE code shares the shape
        "CAGE 1A001",
        "ECCN 9A401",  # 400-499 is no reason for control in Table 1
        "ECCN 9A750",
        "ECCN 9A850",
        "ECCN 9F001",  # groups are A to E
        "ECCN 9A001X",  # a letter glued on
        "ECCN 9A610.aa",
        "USML CATEGORY XXII",
        "USML CATEGORY IIII",
        "CATEGORY VIII",  # no ITAR anchor
        "ML23",
        "ML10a",  # the UK list writes items with dots
        "PL9007",  # not on the UK list
        "PL1234",
        "50 U.S.C. 4853",
    ],
)
def test_what_the_systems_rule_out_or_do_not_name_is_never_read(text: str) -> None:
    assert read(text) == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("USML CATEGORY XV(e)(1)", "XV(e)(1)"),
        ("USML Category X", "X"),
        ("CONTROLLED BY USML VIII(a)", "VIII(a)"),
        ("ITAR CATEGORY XIX", "XIX"),
    ],
)
def test_a_usml_category_after_usml_or_with_the_itar_named(text: str, value: str) -> None:
    assert classifications(text) == [("ITAR", "USML category", value)]


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("Category XV(e)(9) of the USML", ["XV(e)(9)"]),
        ("Category XI of the International Traffic in Arms Regulations", ["XI"]),
        ("in Category XIX on the USML", ["XIX"]),
        ("U.S. Munitions List Category VIII", ["VIII"]),
        ("see 22 CFR 121.1 Category X(a)", ["X(a)"]),
        ("described in 22 CFR part 121, Category VII are", ["VII"]),
        ("See 22 CFR 121.1 (USML), Category XIV(h), for vaccines", ["XIV(h)"]),
        ("a defense article in USML Category VIII or Category XIX", ["VIII", "XIX"]),
        ("See Categories V and XIV of the United States Munitions List", ["V", "XIV"]),
        ("USML Categories III, IV, or V", ["III", "IV", "V"]),
    ],
)
def test_a_usml_category_is_read_where_its_list_is_named_next_to_it(
    text: str, values: list[str]
) -> None:
    """The writings of the Commerce Control List (15 CFR part 774): the list named before,
    after, or at the head of a list of categories."""
    assert [v for _, k, v in read(text) if k == "USML category"] == values


@pytest.mark.parametrize(
    "text",
    [
        "PER THE ITAR. CATEGORY I OF THE MTCR ANNEX",
        "EXPORT UNDER THE ITAR REQUIRES A LICENSE FOR CATEGORY XV ITEMS",
        "is not in Category I of the MTCR Annex, and does not include any capability of the USML",
    ],
)
def test_a_category_with_no_list_named_next_to_it_is_not_a_usml_category(text: str) -> None:
    """Other lists number their categories in Roman too (the MTCR Annex's Category I)."""
    assert classifications(text) == []


def test_a_border_marking_with_no_category_reads_only_the_regulation() -> None:
    assert read("ITAR CATEGORY N/A") == [("ITAR", "law", "ITAR")]


@pytest.mark.parametrize(
    ("text", "key", "value"),
    [
        ("ML10", "Military List", "ML10"),
        ("RATED ML10.a.1.", "Military List", "ML10.a.1."),
        ("ML22.a.", "Military List", "ML22.a."),
        ("PL5001", "national entry", "PL5001"),
        ("PL9012", "national entry", "PL9012"),
    ],
)
def test_uk_list_entries_name_their_list(text: str, key: str, value: str) -> None:
    assert classifications(text) == [("UK", key, value)]


def test_a_dual_use_number_takes_the_nearer_system_and_the_uk_has_no_table_1() -> None:
    text = "EAR: 9A610. UK: 1C450 (UK DUAL-USE LIST)"
    assert classifications(text) == [("EAR", "ECCN", "9A610"), ("UK", "dual-use", "1C450")]
    assert classifications("1C450 PER THE EAR") == []  # 450 is no reason in Table 1


@pytest.mark.parametrize(
    ("text", "regulation"),
    [
        ("22 U.S.C. 2778", "ITAR"),
        ("22 CFR PARTS 120-130", "ITAR"),
        ("TITLE 50, U.S.C., APP. 2401 ET SEQ.", "EAR"),
        ("50 U.S.C. 4801-4852", "EAR"),
        ("50 USC 4817", "EAR"),
        ("E.O. 12470", "EAR"),
        ("EXPORT CONTROL ORDER 2008", "UK"),
        ("COUNCIL REGULATION (EC) NO. 428/2009", "UK"),
        ("REGULATION (EU) 2021/821", "UK"),
    ],
)
def test_a_cited_law_names_its_regulation(text: str, regulation: str) -> None:
    assert [(s, k) for s, k, _ in read(text)] == [(regulation, "law")]


def test_the_dod_warning_cites_both_acts_and_classifies_nothing() -> None:
    assert read(WARNING) == [
        ("ITAR", "law", "ARMS EXPORT CONTROL ACT"),
        ("EAR", "law", "EXECUTIVE ORDER 12470"),
    ]


def test_a_notice_that_says_not_controlled_cites_the_regulations_and_classifies_nothing() -> None:
    text = (
        "NOT EXPORT CONTROLLED This document has been reviewed by the KSC Export Control Office "
        "and it has been determined that it does not meet the criteria for control under the "
        "International Traffic in Arms Regulations (ITAR) or Export Administration Regulations "
        "(EAR)."
    )
    assert classifications(text) == []
    assert [s for s, _, _ in read(text)] == ["ITAR", "ITAR", "EAR", "EAR"]


CATALOGUE = {"eccn_headings": ["9A610", "9E991"], "uk_dual_use_entries": ["1C450"]}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ECCN 9A610.x", 0),
        ("ECCN 9A619", 1),  # a valid number not among the pinned headings
        ("1C450 PER THE UK DUAL-USE LIST", 0),
        ("1C451 PER THE UK DUAL-USE LIST", 1),
        ("EAR99; USML CATEGORY XV", 0),
    ],
)
def test_findings_against_the_pinned_catalogues(text: str, expected: int) -> None:
    assert len(export_control.findings(export_control.found(text), CATALOGUE)) == expected


def test_attack_many_note_length_texts_are_read_in_bounded_time() -> None:
    texts = [
        f"EXPORT CONTROLLED: ECCN 9A610.x.{n % 9 + 1}; USML CATEGORY XIX(f)(1); ML10.a. "
        f"PER THE EAR AND 22 CFR PARTS 120-130 {n}"
        for n in range(5000)
    ]
    started = time.perf_counter()
    for text in texts:
        export_control.found(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "hostile",
    [
        "ECCN " * 2000,
        "ECCNs 9A610, " * 760,
        "9A610 " * 1600 + "EAR",
        "USML CATEGORY " + "(a)" * 3300,
        "ITAR " + "CATEGORY X " * 900,
        "CATEGORY I, " * 900,  # one long run of categories with no list named
        "CATEGORY I AND " * 700,
        "ML10." + "a.1." * 2400,
        "EAR " * 2500,
        "1" * 10000,
    ],
)
def test_attack_hostile_text_is_read_in_bounded_time(hostile: str) -> None:
    started = time.perf_counter()
    export_control.found(hostile)
    assert time.perf_counter() - started < 0.1
