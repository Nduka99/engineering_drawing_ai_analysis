"""The location check: a value is kept only when the visible characters inside its box on the
sheet spell it. It re-reads the page through pdfium's text page, a different reading from the
text objects the elements were built from, and it guards every later step that might alter a
value.

`spell` is copied from the author's Lime Green assistant
(github.com/Nduka99/lime_green_ai_assistant, `limespec/tables.py`, MIT), with one change: text is
folded by this project's matcher, which keeps letter case (drawings tell holes from shafts by case,
H7 against h7) and folds the several forms of one drawing symbol.
"""

from bisect import bisect_left, bisect_right

from drawing_reader.characters import Box, Char
from drawing_reader.matcher import folded

MARGIN = 1.0  # points around a box within which its characters are looked for (as Lime Green)


def fold(text: str) -> str:
    """Text for comparison only: drawing symbols, typography and compatibility forms folded,
    whitespace removed, case kept."""
    return "".join(folded(text).split())


def spell(text: str, words: list[str], used: set[int]) -> list[int] | None:
    """The unused words, by index, that spell `text` once folded and joined, taken in reading
    order where possible; None when the words cannot spell it."""
    return _spell(fold(text), [fold(word) for word in words], frozenset(used), 0)


def _spell(rest: str, words: list[str], used: frozenset[int], start: int) -> list[int] | None:
    if not rest:
        return []
    tried = set()
    for index in [*range(start, len(words)), *range(start)]:
        word = words[index]
        if index in used or not word or word in tried or not rest.startswith(word):
            continue
        tried.add(word)  # the same word elsewhere spells the same rest
        tail = _spell(rest[len(word) :], words, used | {index}, index + 1)
        if tail is not None:
            return [index, *tail]
    return None


def inside(box: Box, outer: Box) -> bool:
    """Whether the box's centre lies inside `outer`, widened by MARGIN."""
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    left, bottom, right, top = outer
    return left - MARGIN <= x <= right + MARGIN and bottom - MARGIN <= y <= top + MARGIN


def words_inside(chars: list[Char], box: Box) -> list[str]:
    """The visible words inside the box, in the text page's order. A blank, a hidden character,
    one outside the box, or the start of another text object ends a word."""
    words = []
    current = ""
    previous = -1
    for char in chars:
        if current and char["obj"] != previous:
            words.append(current)
            current = ""
        previous = char["obj"]
        if char["visible"] and char["text"].strip() and inside(char["box"], box):
            current += char["text"]
        elif current:
            words.append(current)
            current = ""
    if current:
        words.append(current)
    return words


CharIndex = tuple[list[float], list[int]]  # centre x of each readable character, its place


def char_index(chars: list[Char]) -> CharIndex:
    """The page's visible, non-blank characters sorted by their centre's x, so a box's
    characters are found by bisection instead of a pass over the page for every value."""
    found = []
    for place, char in enumerate(chars):
        if char["visible"] and char["text"].strip():
            left, _, right, _ = char["box"]
            found.append(((left + right) / 2, place))
    found.sort()
    return [x for x, _ in found], [place for _, place in found]


def words_indexed(chars: list[Char], index: CharIndex, box: Box) -> list[str]:
    """The words `words_inside` reads, through the index. A word is a run of characters taken
    in the text page's order with none between them and one text object throughout, so the
    taken characters' places rebuild the same words in the same order."""
    xs, places = index
    left, _, right, _ = box
    strip = places[bisect_left(xs, left - MARGIN) : bisect_right(xs, right + MARGIN)]
    taken = sorted(place for place in strip if inside(chars[place]["box"], box))
    words = []
    current = ""
    previous = -2
    for place in taken:
        joined = place == previous + 1 and chars[place]["obj"] == chars[previous]["obj"]
        if current and not joined:
            words.append(current)
            current = ""
        current += chars[place]["text"]
        previous = place
    if current:
        words.append(current)
    return words


def spelt_in_box(value: str, chars: list[Char], box: Box) -> bool:
    """Whether the visible characters inside the box spell the value."""
    return spell(value, words_inside(chars, box), set()) is not None
