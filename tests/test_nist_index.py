"""NIST's specification index is read row by row from its ruled table, symbols included."""

from drawing_reader import nist_index
from drawing_reader.nist_index import Run

DIAMETER = "\uf06e"  # AIGDT "n"
MMC = "\uf06d"  # AIGDT "m"


def run(left: float, top: float, text: str, height: float = 9.0) -> Run:
    return {
        "left": left,
        "bottom": top - height,
        "right": left + 6 * len(text),
        "top": top,
        "text": text,
    }


HEADER = [
    run(33, 716, "Feature ID"),
    run(81, 716, "Feature Description"),
    run(220, 716, "Specification"),
    run(358, 716, "Element ID"),
    run(406, 716, "Comments"),
]


def test_aigdt_symbols_become_unicode_and_unknown_ones_are_marked() -> None:
    assert nist_index.symbols(f"4X {DIAMETER}.281 ±.008") == "4X ⌀.281 ±.008"
    assert nist_index.symbols(f"{DIAMETER}.025{MMC}") == "⌀.025Ⓜ"
    assert nist_index.symbols("\uf05e.5") == "⟨?⟩.5"
    assert nist_index.symbols("Semantically\ufffeImportant") == "SemanticallyImportant"


def test_a_raised_symbol_stays_on_its_line_and_lines_join_top_to_bottom() -> None:
    runs = [run(227, 625, ".250 +.003/-.000"), run(220, 627, DIAMETER), run(220, 612, "MAX")]
    assert nist_index.cell_text(runs) == f"{DIAMETER} .250 +.003/-.000 / MAX"


def test_rows_are_the_bands_between_rules_and_skip_the_header_and_footer() -> None:
    runs = [
        *HEADER,
        run(47, 704, "F1"),
        run(81, 704, "Datum Feature A"),
        run(220, 704, "Flatness .01"),
        run(372, 704, "T1"),
        run(220, 693, "Datum Feature Symbol A"),
        run(370, 693, "DF1"),
        run(240, 40, "page 1 of 2"),
    ]
    rows = nist_index.table_rows(runs, [719.9, 709.0, 698.0, 687.1])
    assert rows == [
        {
            "feature": "F1",
            "description": "Datum Feature A",
            "specification": "Flatness .01",
            "element": "T1",
            "comments": "",
        },
        {
            "feature": "",
            "description": "",
            "specification": "Datum Feature Symbol A",
            "element": "DF1",
            "comments": "",
        },
    ]


def row(feature: str, description: str, specification: str, element: str) -> dict[str, str]:
    return {
        "feature": feature,
        "description": description,
        "specification": specification,
        "element": element,
        "comments": "",
    }


def test_items_keep_printed_elements_and_carry_their_feature_forward() -> None:
    rows = [
        row("F10", "Datum Target G1", "Datum Target Symbol G1", "DT1"),
        row("", "", "Represented line element", "RLE1"),
        row("", "", "( ⌀ 1.000)", "D3"),
        row("MCS1", "MCS for Views 1, 2, 3", "", "CS1-1"),
        row("-", "General Notes", "NOTES…", "STR5"),
    ]
    items = nist_index.key_items(rows, "ftc_06")
    assert [item["element_ids"] for item in items] == [["DT1"], ["D3"], ["STR5"]]
    assert items[0]["printed"] == "G1"
    assert items[1]["feature"] == "F10"
    assert items[1]["printed"] == "( ⌀ 1.000)"
    assert items[2]["abridged"] is True


def test_a_row_repeated_by_a_merged_cell_becomes_one_item() -> None:
    rows = [
        row("", "Cone w/ G1", "Profile Surface .05|D|B|C", "T17"),
        row("F74", "Cylindrical Cone Support", "Profile Surface .05|D|B|C", "T17"),
    ]
    items = nist_index.key_items(rows, "ftc_06")
    assert len(items) == 1
    assert items[0]["feature"] == "F74"


def test_a_symbol_row_in_unexpected_words_is_kept_whole_and_flagged() -> None:
    items = nist_index.key_items([row("F1", "", "Datum letter A", "DF1")], "ftc_06")
    assert items[0]["printed"] == "Datum letter A"
    assert items[0]["label_from_wording"] is False


def test_an_unmapped_symbol_is_flagged() -> None:
    items = nist_index.key_items([row("F1", "", "Position ⟨?⟩.02|A", "T1")], "ftc_11")
    assert items[0]["unmapped_symbol"] is True
