"""Steering the first reader: the beam search sums every path to a text as a brute-force count
does, a grammar that takes nothing changes nothing, a steered reading is always one of the
reader's own, and the second reader must still agree. Each attack test passes only when the
attack fails."""

import itertools
import math
import random

import numpy as np
import pytest

from drawing_reader import crops, drawn_text, steering

CLASSES = ["", "a", "b"]  # the blank first, as the reader's classes are


def collapsed(path: tuple[int, ...]) -> str:
    """A CTC path's text: repeats joined, blanks dropped."""
    text = []
    previous = -1
    for c in path:
        if c != previous and c != 0:
            text.append(CLASSES[c])
        previous = c
    return "".join(text)


def brute_force(steps: np.ndarray) -> dict[str, float]:
    """Every text's probability, summed over every path of steps that collapses to it."""
    found: dict[str, float] = {}
    for path in itertools.product(range(len(CLASSES)), repeat=len(steps)):
        p = math.prod(float(steps[t, c]) for t, c in enumerate(path))
        found[collapsed(path)] = found.get(collapsed(path), 0.0) + p
    return found


def test_the_beam_search_gives_each_text_the_probability_of_all_its_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(crops, "PRUNE", 1e-30)  # try every class, so nothing is pruned
    rng = np.random.default_rng(7)
    for _ in range(20):
        steps = rng.dirichlet(np.ones(len(CLASSES)), size=4)
        expected = brute_force(steps)
        found = dict(crops.n_best(steps, CLASSES, beam=1000))
        assert set(found) == set(expected)
        for text, p in expected.items():
            assert found[text] == pytest.approx(math.log(p), abs=1e-9)


def test_on_a_clear_line_the_most_likely_reading_is_the_greedy_one() -> None:
    steps = np.array([[0.05, 0.9, 0.05], [0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
    assert crops.n_best(steps, CLASSES, beam=8)[0][0] == crops.greedy(steps, CLASSES)[0] == "aab"


@pytest.mark.parametrize(
    "text", ["⌀20 H8", "25 ±0.1", "M6x1-6H", "59 HRC", "Ra 1.6", "⌀0.02", "4X ⌀.281 ±.008"]
)
def test_the_notation_grammars_take_a_drawings_notation(text: str) -> None:
    assert steering.accepted(text)


@pytest.mark.parametrize(
    "text", ["BREAK SHARP EDGES", "SCALE 2:1", "1O ±0.1", "25 ±O.1", "CL", "A", ""]
)
def test_prose_and_misread_notation_are_no_notation(text: str) -> None:
    assert not steering.accepted(text)


def test_a_misread_value_is_steered_to_a_close_reading_the_notation_allows() -> None:
    candidates = [("25 ±O.1", -1.0), ("25 ±0.1", -1.5), ("25 ±0.7", -1.6)]
    assert steering.steered("25 ±O.1", candidates, bias=1.0) == "25 ±0.1"
    assert steering.steered("25 ±O.1", candidates, bias=0.4) == "25 ±O.1"  # too far
    assert steering.steered("25 ±0.1", [("25 ±0.7", 0.0)], bias=9.0) == "25 ±0.1"  # kept


def test_a_grammar_that_takes_nothing_changes_nothing() -> None:
    candidates = [("25 ±O.1", -1.0), ("25 ±0.1", -1.1)]
    assert steering.steered("25 ±O.1", candidates, 3.0, lambda text: False) == "25 ±O.1"


def test_a_steered_reading_is_always_the_readers_own() -> None:
    """Attack: whatever the grammar takes, steering returns the greedy reading or one of the
    reader's candidates, never a text of its own."""
    rng = random.Random(11)
    for _ in range(300):
        greedy = "".join(rng.choice("0123±.⌀AB ") for _ in range(5))
        candidates = [
            ("".join(rng.choice("0123±.⌀AB ") for _ in range(5)), -rng.random() * 4)
            for _ in range(8)
        ]
        taken = {text for text, _ in candidates if rng.random() < 0.5}
        result = steering.steered(greedy, candidates, 2.0, taken.__contains__)
        assert result == greedy or result in {text for text, _ in candidates}


def test_a_steered_reading_the_second_reader_does_not_give_is_not_kept() -> None:
    """Attack: steering turns "25 ±O.1" into "25 ±0.7"; a second reader reading "25 ±0.1" does
    not agree, so nothing is kept."""
    steered = steering.steered("25 ±O.1", [("25 ±O.1", -1.0), ("25 ±0.7", -1.2)], bias=1.0)
    assert steered == "25 ±0.7"
    assert drawn_text.kept_way([steered, "1.0± 52"], [0.9, 0.2], ["25 ±0.1", None]) is None
