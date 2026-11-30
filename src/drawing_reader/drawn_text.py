"""Text drawn as strokes or held in a scan, read by two independent readers that must agree.

Each box the text detector finds (`drawing_reader.boxes`) is read both ways up by PP-OCRv6's
line reader (`drawing_reader.crops`), and a vision model served by llama-server, GLM-OCR, reads
the same two upright crops. Both readers read most text turned half a turn as if it were upright,
so agreement alone cannot tell the way up: the way up is the first reader's more confident one.
A line is kept when the two readings agree in that way, unless the other way up also agrees on
another writing ("68" that reads "89" upside down), which is ambiguous and goes to the person, as
does a line they do not agree on.

The kept text is always the first reader's, so the second reader can confirm a value but never
supply one: an instruction printed on the sheet, or a value a model invents, cannot reach the
checklist. Nothing is repaired; on a page that stores its line work, a dimension symbol drawn in
the line is set into both readings where the two symbol readers read it before they are compared
(`symbol_slots`, wired in `drawn_page`). This is the location check for drawn text: a value is
kept only when independent readings of its box give it.
"""

import re
from collections.abc import Callable
from typing import NotRequired, TypedDict

import numpy as np
from pylatexenc.latex2text import LatexNodes2Text

from drawing_reader import crops, steering
from drawing_reader.boxes import Quad
from drawing_reader.matcher import NUMBER, folded, same

Ask = Callable[[bytes], str | None]  # a reader's answer for one PNG crop; None if unfinished
BEAM = 8  # the first reader's most likely readings kept for steering
# The bias the reader steers with (`steering`), set from the steering evaluation's run of
# record; None keeps the first reader unsteered, as when steering does not pass its gates.
STEERING_BIAS: float | None = None
MATH = re.compile(r"\$(.+?)\$|\\\((.+?)\\\)")  # inline LaTeX: $...$ or \(...\)


class Line(TypedDict):
    box: Quad  # image pixels at boxes.DPI, y down
    turns: list[int]  # the two ways up tried (quarter turns)
    first: list[str]  # PP-OCRv6's reading in each way up (steered, when steering is on)
    unsteered: list[str]  # PP-OCRv6's greedy reading in each way up
    candidates: list[list[tuple[str, float]]]  # its most likely readings in each way up
    confidence: list[float]  # PP-OCRv6's mean confidence in each greedy reading
    second: list[str | None]  # the second reader's reading in each way up, as printed (`plain`)
    way: int | None  # the kept way up, as an index into `turns`; None when not kept
    # Both readings in the kept way with the dimension symbols drawn in the line set at their
    # places (`symbol_slots`), when that changed them.
    with_symbols: NotRequired[list[str]]


def plain(answer: str | None) -> str | None:
    """The second reader's answer as the characters it reads: GLM-OCR writes a symbol as inline
    LaTeX ("10 $ \\pm 0.1 $", "4 x $ \\varnothing 9 $ THRU"). A span between dollar signs, or
    between \\( and \\), is math only when it holds LaTeX markup, so the dollar signs of amounts
    stay as written. Copied from the author's PetroKnowledge (github.com/Nduka99/nnpc_ai_assistant),
    its `transcribe.plain` and `tables.unlatex` (MIT), which read the same model's answers, with one
    rule added: whitespace inside a converted span is dropped, as LaTeX ignores it in math
    mode ("$ \\pm . 0 0 5 $" is "±.005")."""
    if answer is None:
        return None
    converter = LatexNodes2Text()

    def convert(match: re.Match[str]) -> str:
        span = match.group(0)
        if not any(mark in span for mark in "\\^_{"):
            return span
        latex = match.group(1) or match.group(2)
        latex = latex.replace("^{\\circ}", "°").replace("^\\circ", "°")
        text = re.sub(r"[\^_{}]", "", converter.latex_to_text(latex))
        return "".join(text.split())

    return " ".join(MATH.sub(convert, answer).split())


# A decimal placeholder as an inch drawing's tolerance rows print it (".XX ±.01", read by
# `general_tolerances`): the count of X after the point gives the decimal places, so the point is
# part of the value.
PLACEHOLDER = re.compile(r"(?<![^\W\d_])(?:X*|0)\.X{1,4}(?![^\W\d_])")


def written_values(text: str) -> list[str]:
    """The text's numbers and decimal placeholders, as written."""
    plain_text = folded(text)
    return NUMBER.findall(plain_text) + PLACEHOLDER.findall(plain_text)


# A word: two or more letters with no digit beside them. Case carries meaning in values (ISO 286
# fit letters "H7" and "h7", datum and revision letters), not in a word, and the second reader
# writes some words in capitals that the sheet prints otherwise ("DWG NO." for "DWG No."), so a
# word's case is folded when two readings are compared, where `foldable` allows.
WORD = re.compile(r"(?<![\w.])[^\W\d_]{2,}(?!\w)")
# Letters after a number stand in a unit's place: NIST SP 811 places a unit symbol after the
# number with a space between (7.2), and unit and prefix symbols have their case (6.1.2, 6.2.2):
# "mm" is not "Mm", milli against mega.
AFTER_NUMBER = re.compile(r"\d\s*$")


def foldable(text: str, word: re.Match[str]) -> bool:
    """Whether a word's case may be folded: written in capitals, in small letters or with one
    initial capital (a small letter before a capital inside a word is a misreading), and not in
    a unit's place after a number."""
    letters = word.group(0)
    regular = letters.isupper() or letters.islower() or letters.istitle()
    return regular and AFTER_NUMBER.search(text[: word.start()]) is None


def words_in_capitals(text: str) -> str:
    """The text with each word whose case may be folded (`foldable`) in capitals."""
    parts = []
    last = 0
    for word in WORD.finditer(text):
        parts.append(text[last : word.start()])
        parts.append(word.group(0).upper() if foldable(text, word) else word.group(0))
        last = word.end()
    parts.append(text[last:])
    return "".join(parts)


def agreed(first: str, other: str | None) -> bool:
    """Whether two readings of the same pixels agree: the same writing (`matcher.same`) once
    words are compared in capitals where their case may be folded, with every number and decimal
    placeholder written alike. The matcher drops a lone leading zero, which is right for two
    writings of one requirement but not for two readings of one crop, where a "0" that one reader
    sees can be a drawn ⌀ the other leaves out (".005" against "0.005"); and it takes a full stop
    beside letters for spacing, which would let a placeholder lose its point (".XX" against
    "XX")."""
    if other is None or first.strip() == "":
        return False
    alike = same(words_in_capitals(first), words_in_capitals(other))
    return alike and written_values(first) == written_values(other)


def kept_way(first: list[str], confidence: list[float], second: list[str | None]) -> int | None:
    """The first reader's more confident way up, when the second reader agrees there and the
    other way up does not agree on another writing; otherwise None."""
    way = int(np.argmax(confidence))
    if not agreed(first[way], second[way]):
        return None
    other = 1 - way
    if agreed(first[other], second[other]) and not agreed(first[way], first[other]):
        return None
    return way


def lines(
    found: list[Quad],
    reader: object,
    classes: list[str],
    grey: np.ndarray,
    second: Ask,
    bias: float | None = None,
    ways: tuple[int, int] | None = None,
) -> list[Line]:
    """Every box with both readers' readings in both ways up (`ways`, or those each box's shape
    gives), and whether it is kept. With a `bias`, the first reader is steered by the notation
    grammars (`steering`); the way up still comes from its greedy readings' confidence."""
    result: list[Line] = []
    beam = BEAM if bias is not None else 0
    for box in found:
        readings = crops.both_ways(reader, classes, grey, box, beam, ways)
        turns = [r["turn"] for r in readings]
        unsteered = [r["text"] for r in readings]
        candidates = [r["candidates"] for r in readings]
        first = unsteered
        if bias is not None:
            first = [steering.steered(r["text"], r["candidates"], bias) for r in readings]
        confidence = [r["confidence"] for r in readings]
        others = [plain(second(crops.second_image(grey, box, turn))) for turn in turns]
        result.append(
            {
                "box": box,
                "turns": turns,
                "first": first,
                "unsteered": unsteered,
                "candidates": candidates,
                "confidence": confidence,
                "second": others,
                "way": kept_way(first, confidence, others),
            }
        )
    return result


def text_of(line: Line) -> str:
    """A kept line's text: the first reader's, in its kept way up, with any dimension symbols
    drawn in it set at their places; "" when not kept."""
    if line["way"] is None:
        return ""
    if "with_symbols" in line:
        return line["with_symbols"][0]
    return line["first"][line["way"]]
