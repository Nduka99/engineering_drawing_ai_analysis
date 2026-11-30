"""The synthetic generator draws what its key says in three storage modes, follows the drafting
rules it claims, and every check on its output refuses a planted fault.

Sheets in the held-out layouts (B, D) are built here from seeds outside the held-out sets and are
checked by counts only, so a failure never prints their text."""

import copy
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from drawing_reader import sheet_check, sheet_pdf, synthetic

ROOT = Path(__file__).resolve().parent.parent

TOPICS = {"material", "finish", "heat treatment", "inspection"}


def build(seed: int, layout: str) -> dict[str, Any]:
    sheet = synthetic.make_sheet(seed, layout)
    characters, boxes = sheet_pdf.draw(sheet, "characters")
    strokes, _ = sheet_pdf.draw(sheet, "strokes")
    rng = np.random.default_rng(seed)
    params = sheet_pdf.scan_params(rng)
    scan = sheet_pdf.scan(characters, params, rng)
    key = synthetic.key(sheet, boxes, params)
    return {
        "sheet": sheet,
        "characters": characters,
        "strokes": strokes,
        "scan": scan,
        "items": key["items"],
        "symbols": key.get("symbols"),
    }


@pytest.fixture(scope="module")
def uk() -> dict[str, Any]:
    return build(0, "A")


def all_problems(built: dict[str, Any]) -> list[str]:
    items = built["items"]
    return (
        sheet_check.key_problems(items, built["symbols"])
        + sheet_check.character_problems(built["characters"], items)
        + sheet_check.stroke_problems(built["strokes"], built["characters"], items)
        + sheet_check.scan_problems(built["scan"], built["characters"])
    )


def test_a_built_sheet_passes_every_check(uk: dict[str, Any]) -> None:
    assert all_problems(uk) == []
    assert all_problems(build(1, "B")) == []


def test_the_same_seed_gives_the_same_bytes(uk: dict[str, Any]) -> None:
    again = build(0, "A")
    for mode in ("characters", "strokes", "scan"):
        assert again[mode] == uk[mode]
    assert build(2, "A")["characters"] != uk["characters"]


def test_a_changed_printed_value_is_refused(uk: dict[str, Any]) -> None:
    items = copy.deepcopy(uk["items"])
    items[5]["printed"] += "1"
    assert any(p.startswith(items[5]["id"]) for p in sheet_check.key_problems(items))


def test_overlapping_boxes_are_refused(uk: dict[str, Any]) -> None:
    items = copy.deepcopy(uk["items"])
    items[3]["box"] = list(items[2]["box"])
    assert f"{items[2]['id']} and {items[3]['id']}: boxes overlap" in (
        sheet_check.key_problems(items)
    )


def test_a_missing_marking_is_refused(uk: dict[str, Any]) -> None:
    items = [i for i in uk["items"] if i["field"] != "marking"]
    assert "the SYNTHETIC marking is missing" in sheet_check.key_problems(items)


def test_a_moved_box_is_refused(uk: dict[str, Any]) -> None:
    items = copy.deepcopy(uk["items"])
    moved = next(i for i in items if i["kind"] == "dimension")
    moved["box"] = [moved["box"][0] + 40, moved["box"][1], moved["box"][2] + 40, moved["box"][3]]
    problems = sheet_check.character_problems(uk["characters"], items)
    assert [p.split(":")[0] for p in problems] == [moved["id"]]


def test_text_drawn_as_strokes_is_missing_from_the_text_layer(uk: dict[str, Any]) -> None:
    problems = sheet_check.character_problems(uk["strokes"], uk["items"])
    assert len(problems) == len(uk["items"])


def test_characters_on_the_strokes_sheet_are_refused(uk: dict[str, Any]) -> None:
    problems = sheet_check.stroke_problems(uk["characters"], uk["characters"], uk["items"])
    assert problems and problems[0].startswith("the strokes sheet holds")


def test_one_changed_character_on_the_strokes_sheet_is_refused(uk: dict[str, Any]) -> None:
    mutant = copy.deepcopy(uk["sheet"])
    number = next(n for n, i in enumerate(mutant["items"]) if i["field"] == "drawing number")
    run = mutant["items"][number]["runs"][0]
    digit = next(c for c in run["text"] if c.isdigit())
    run["text"] = run["text"].replace(digit, str((int(digit) + 3) % 10), 1)
    strokes, _ = sheet_pdf.draw(mutant, "strokes")
    problems = sheet_check.stroke_problems(strokes, uk["characters"], uk["items"])
    assert [p.split(":")[0] for p in problems] == [uk["items"][number]["id"]]


def test_a_scan_holding_text_is_refused(uk: dict[str, Any]) -> None:
    problems = sheet_check.scan_problems(uk["characters"], uk["characters"])
    assert any("not one image" in p for p in problems)


def test_a_scan_of_another_page_size_is_refused(uk: dict[str, Any]) -> None:
    small = sheet_pdf.image_pdf(np.full((100, 200), 255, dtype=np.uint8))
    assert any("not (" in p for p in sheet_check.scan_problems(small, uk["characters"]))


def test_the_scan_page_matches_the_drawing(uk: dict[str, Any]) -> None:
    # 3307 x 2338 pixels at 200 dpi: pdfium's float page width must not add a column.
    assert sheet_pdf.render(uk["scan"], 200).shape == (2338, 3307)


def test_skew_moves_ink_where_scan_point_says() -> None:
    rows, cols = 200, 300
    ink = np.zeros((rows, cols))
    ink[48:53, 238:243] = 1.0  # a blob centred on pixel (row 50, column 240)
    turned = sheet_pdf.skewed(ink, 10.0)
    found = np.argwhere(turned > 0).mean(axis=0)
    found_x, found_y = found[1] + 0.5, rows - (found[0] + 0.5)
    # One unit per pixel, y up, as scan_point measures a page.
    centre = (240.5, rows - 50.5)
    x, y = sheet_pdf.scan_point(*centre, (cols, rows), 10.0)
    assert abs(found_x - x) < 1 and abs(found_y - y) < 1
    # The opposite turn lands far away, so this test can fail.
    x, y = sheet_pdf.scan_point(*centre, (cols, rows), -10.0)
    assert abs(found_x - x) + abs(found_y - y) > 10


def test_scan_noise_stays_near_ink_and_blank_paper_stays_white() -> None:
    params = {"dpi": 200.0, "skew_degrees": 0.0, "blur": 0.7, "sensitivity": 0.3, "threshold": 0.25}
    ink = np.zeros((100, 100))
    ink[40:60, 50] = 1.0  # one thin vertical line
    noisy = sheet_pdf.degraded(ink, params, np.random.default_rng(1))
    # Noise of this size would blacken a fifth of blank paper if it reached it.
    assert not noisy[:, :45].any() and not noisy[:, 56:].any()
    clean = sheet_pdf.degraded(ink, {**params, "sensitivity": 0.0}, np.random.default_rng(1))
    assert (noisy != clean).any()


def test_scan_box_holds_the_turned_corners() -> None:
    box = sheet_pdf.scan_box((10.0, 10.0, 20.0, 20.0), (100.0, 100.0), 90.0)
    assert [round(v, 6) for v in box] == [80.0, 10.0, 90.0, 20.0]


def test_numbers_are_printed_as_each_convention_prints_them() -> None:
    assert [synthetic.mm(v) for v in (120.0, 6.6, 0.05)] == ["120", "6.6", "0.05"]
    assert [synthetic.inch(v, p) for v, p in ((0.25, 3), (6.0, 2), (0.0005, 4))] == [
        ".250",
        "6.00",
        ".0005",
    ]


def test_title_blocks_follow_the_rules_the_sources_give() -> None:
    for seed in range(20):
        values = {
            i["field"]: i["printed"]
            for i in synthetic.make_sheet(seed, "A")["items"]
            if i["kind"] == "title block"
        }
        assert values["revision"] not in ("I", "O")  # ISO 7200 5.1.4
        assert len(values["title"]) <= 25  # ISO 7200 table 2
        assert len(values["drawing number"]) <= 16  # ISO 7200 table 1
        if seed % 2:  # US: digits only (MIL-STD-100G: no I, O, Q, S, X, Z, blanks, symbols)
            assert re.fullmatch(r"\d{7}", values["drawing number"])
        else:
            assert re.fullmatch(r"ISO 2768-[fm]", values["general tolerance"])


def test_frames_name_their_characteristic_in_words(uk: dict[str, Any]) -> None:
    frames = [i["printed"] for i in uk["items"] if i["kind"] == "tolerance"]
    assert sorted(f.split(" ")[0] for f in frames) == ["Flatness", "Perpendicularity", "Position"]
    assert all("|" in f for f in frames if not f.startswith("Flatness"))


# ---- production layouts C and D ----------------------------------------------------------


@pytest.fixture(scope="module")
def us_production() -> dict[str, Any]:
    return build(21, "C")


def test_production_sheets_pass_every_check(us_production: dict[str, Any]) -> None:
    assert all_problems(us_production) == []
    assert all_problems(build(20, "C")) == []
    count = len(all_problems(build(41, "D")))  # layout D: counted, never shown
    assert count == 0


def test_revision_rows_end_at_the_title_block_revision() -> None:
    part = synthetic.draw_part(random.Random(3), "UK")
    for revision in "ADH":
        values = {"revision": revision, "date": "2021-03-01"}
        rows = synthetic.revision_rows(random.Random(5), synthetic.LAYOUT_C, "UK", part, values, 6)
        letters = [row[0] for row in rows]
        assert letters[-1] == revision and len(rows) == min(3, "ABCDEFGH".index(revision) + 1)
        assert letters == sorted(letters)
        dates = [row[2] for row in rows]
        assert dates == sorted(set(dates)) and dates[0] >= "2021-03-01"
        if revision == "A":
            assert rows == [("A", "INITIAL RELEASE", "2021-03-01", rows[0][3])]
        for _, text, _, _ in rows:
            # An old value never repeats the part's current one.
            assert f"⌀{synthetic.mm(part['bore'])}" not in text
            assert f"⌀{synthetic.mm(part['hole'])}" not in text


def test_every_note_and_title_value_on_a_production_sheet_has_topics(
    us_production: dict[str, Any],
) -> None:
    for seed in range(20, 26):
        for item in synthetic.make_sheet(seed, "C")["items"]:
            if item["kind"] in ("note", "title block"):
                assert set(item["topics"]) <= TOPICS
            else:
                assert "topics" not in item
    items = us_production["items"]
    material = next(i for i in items if i["printed"].startswith("MATERIAL:"))
    assert material["topics"] == ["material"]
    by_field = {i["field"]: i["topics"] for i in items if i["kind"] == "title block"}
    assert by_field["material"] == ["material"] and by_field["drawing number"] == []
    assert not any("topics" in i for i in synthetic.make_sheet(0, "A")["items"])


def test_production_text_is_in_capitals() -> None:
    general = {note for pool in synthetic.NOTES.values() for notes in pool for note in notes}
    lowercase = 0
    for seed, layout in ((20, "C"), (21, "C"), (40, "D"), (41, "D")):
        for item in synthetic.make_sheet(seed, layout)["items"]:
            added = item["kind"] == "sheet text" or (
                item["kind"] == "note" and item["printed"] not in general
            )
            lowercase += added and any(ch.islower() for ch in item["printed"])
    assert lowercase == 0


def test_the_detail_view_enlarges_the_whole_corner_and_misses_the_hole() -> None:
    for convention in ("UK", "US"):
        unit = synthetic.CONVENTIONS[convention]["unit"]
        for seed in range(200):
            part = synthetic.draw_part(random.Random(seed), convention)
            for factor, _ in synthetic.PRODUCTION_SCALES[convention]:
                scale, side = synthetic.detail_scale(part, convention, factor)
                assert scale > factor
                assert side * scale * unit <= synthetic.DETAIL_BOX + 1e-9
                assert side >= 1.1 * part["radius"]  # the corner's arc and some straight edge
                assert side < part["edge"] - part["hole"] / 2  # the hole stays outside


def test_the_flag_number_is_printed_in_the_list_and_at_the_feature(
    us_production: dict[str, Any],
) -> None:
    sheet = us_production["sheet"]
    notes = [i for i in sheet["items"] if i["kind"] == "note" and i["field"] != "marking"]
    number = next(n for n, i in enumerate(notes, start=1) if i["field"] == "flag note")
    small = synthetic.CONVENTIONS[sheet["convention"]]["label"]
    flags = [r for r in sheet["labels"] if r["text"] == str(number) and r["size"] == small]
    assert len(flags) == 2


def test_no_sheet_releases_to_the_public_what_it_restricts() -> None:
    clashes = 0
    for seed, layout in [(s, "C") for s in range(21, 40, 2)] + [(41, "D"), (43, "D")]:
        notices = [i["printed"] for i in synthetic.make_sheet(seed, layout)["items"]]
        public = any(n.startswith("DISTRIBUTION STATEMENT A") for n in notices)
        restricted = any(n.startswith("WARNING") or " RIGHTS " in n for n in notices)
        clashes += public and restricted
    assert clashes == 0


def strings(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    found: set[str] = set()
    if isinstance(value, dict):
        for item in value.values():
            found |= strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found |= strings(item)
    return found


def wording(layout: synthetic.Production) -> set[str]:
    """Every string a layout can print, without its places, notice kinds and topics."""
    names = (
        "base",
        "revisions_at",
        "notices_at",
        "application_at",
        "strip",
        "corner",
        "flagged",
        "us_notices",
    )
    found = set()
    for name, value in layout.items():
        if name not in names:
            found |= strings(value)
    return found - TOPICS


def test_layouts_c_and_d_draw_their_wording_from_separate_pools() -> None:
    shared = wording(synthetic.LAYOUT_C) & wording(synthetic.LAYOUT_D)
    # Only two column headings, ISO's detail label and DFARS's legend headings, whose forms are
    # fixed.
    fixed = {
        "CONTRACT NUMBER {contract}",
        "CONTRACTOR NAME {owner}",
        "CONTRACTOR ADDRESS {address}",
    }
    assert shared == {"DATE", "REV", "{letter} ({scale})"} | fixed


# ---- layout E: drafting symbols drawn as lines -------------------------------------------

DIMENSION_SYMBOLS = {"⌀", "⌴", "⌵", "↧", "□", "⌲", "⌳"}
E_DEV_SEEDS = range(400, 414)  # layout E's development seeds; 320-399 make other test sheets


@pytest.fixture(scope="module")
def symbol_sheet() -> dict[str, Any]:
    return build(400, "E")


def test_layout_e_sheets_pass_every_check(symbol_sheet: dict[str, Any]) -> None:
    assert all_problems(symbol_sheet) == []
    assert all_problems(build(401, "E")) == []


def test_layout_e_keys_every_symbol_it_draws_inside_the_page() -> None:
    for seed in E_DEV_SEEDS:
        sheet = synthetic.make_sheet(seed, "E")
        symbols = sheet["symbols"]
        assert len(symbols) >= 20
        width, height = sheet["page"]
        for symbol in symbols:
            left, bottom, right, top = symbol["box"]
            assert 0 < left < right < width and 0 < bottom < top < height


def test_layout_e_dev_sheets_draw_every_symbol_of_the_library() -> None:
    drawn: set[str] = set()
    for seed in E_DEV_SEEDS:
        drawn |= {s["character"] for s in synthetic.make_sheet(seed, "E")["symbols"]}
    characteristics = {character for character, _, _, _ in synthetic.SYMBOL_FRAMES}
    assert characteristics | DIMENSION_SYMBOLS <= drawn
    assert drawn & {"Ⓜ", "Ⓛ", "Ⓟ", "Ⓕ", "Ⓣ", "Ⓤ"}


def test_form_tolerances_cite_no_datum_on_layout_e() -> None:
    form = [name for _, name, rule, _ in synthetic.SYMBOL_FRAMES if rule == "none"]
    for seed in E_DEV_SEEDS:
        for item in synthetic.make_sheet(seed, "E")["items"]:
            name = item["printed"].split(" ")[0]
            if item["kind"] == "tolerance" and name in form:
                assert "|" not in item["printed"]


def test_layout_e_draws_symbols_in_its_own_style_not_the_readers_library() -> None:
    first, second = (synthetic.symbol_style(random.Random(seed)) for seed in (400, 401))
    assert first != second
    for module in ("drafting.py", "synthetic.py"):
        source = (ROOT / "src/drawing_reader" / module).read_text(encoding="utf-8")
        assert "symbol_library" not in source


def test_a_changed_value_beside_a_drawn_symbol_is_refused(symbol_sheet: dict[str, Any]) -> None:
    items = copy.deepcopy(symbol_sheet["items"])
    index = next(i for i, item in enumerate(items) if item["printed"].startswith("2× ⌀"))
    items[index]["printed"] = items[index]["printed"].replace("⌴⌀", "⌴⌀1")
    problems = sheet_check.key_problems(items, symbol_sheet["symbols"])
    assert any(p.startswith(items[index]["id"]) for p in problems)
