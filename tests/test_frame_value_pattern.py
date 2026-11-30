"""A frame's tolerance value is matched in linear time, and matches exactly what the earlier
pattern matched. The earlier pattern is kept here as the reference: it read each number of a
run written without spaces apart, so a run of digits that did not match was split every
possible way (22 digits took two minutes)."""

import itertools
import re
import time

from drawing_reader import sheet_graph

NUMBER = r"\d*[.,]?\d+"
EARLIER = re.compile(
    rf"(?:S?[⌀Ø∅] ?)?{NUMBER}(?: ?(?:[ⓂⓁⓅⒻⒺⓉⓊ]|[MLPFETU]|ST|CZ|LD|MD|PD|ACS|NC|⟨ST⟩|{NUMBER}))*"
)
ALPHABET = ["1", "0", ".", ",", " ", "M", "D", "S", "T", "⌀"]
HOSTILE = ["1" * 5000 + "X", "1." * 2000 + "X", "1 " * 2000 + "X", "M1" * 2000 + "X"]


def test_the_value_pattern_matches_every_short_text_as_the_earlier_one_did() -> None:
    for length in range(6):
        for chars in itertools.product(ALPHABET, repeat=length):
            text = "".join(chars)
            now = sheet_graph.TOLERANCE.fullmatch(text) is not None
            assert now == (EARLIER.fullmatch(text) is not None), text


def test_printed_values_still_read() -> None:
    for text in ["⌀0.05Ⓜ", "0.1", "S⌀0.4 Ⓜ", "0.1M5", ".5ST", "0.1 0.2", "0.1MD", "⌀.010"]:
        assert sheet_graph.TOLERANCE.fullmatch(text), text
    for text in ["A", "0.1 A", "⌀", "0.1  M", "1..2"]:
        assert not sheet_graph.TOLERANCE.fullmatch(text), text


def test_hostile_texts_of_thousands_of_characters_take_no_time() -> None:
    started = time.perf_counter()
    for text in HOSTILE:
        assert sheet_graph.TOLERANCE.fullmatch(text) is None
    assert time.perf_counter() - started < 0.5


def test_the_earlier_pattern_fails_the_same_attack() -> None:
    # Control: 18 digits that do not match take the earlier pattern seconds (16 s at 20).
    started = time.perf_counter()
    EARLIER.fullmatch("1" * 18 + "X")
    assert time.perf_counter() - started > 0.5
