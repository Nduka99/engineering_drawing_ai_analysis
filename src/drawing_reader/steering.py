"""The first reader steered by the notation grammars: of the readings it finds most likely, one
that a drawing's notation can be is preferred to one that it cannot, when the two are close.

After Shi et al., "Improving Structured Text Recognition with Regular Expression Biasing"
(arXiv 2111.06738), which compiles a regular expression into the CTC decoder and weights its
paths: on text the expression matched, errors fell by about a third; on other text, a weak bias
changed nothing and a strong one added false matches. Scaled down here: no decoder is rebuilt;
the reader's most likely texts (`crops.n_best`) are rescored after decoding.

- A reading is notation when a grammar the reader already has takes all of it: a dimension's
  shape (`structure.anchored`, with no more words than numbers), a thread callout, a hardness or
  surface texture designation, or a frame compartment's tolerance value (`sheet_graph`). Every
  one holds a number. A lone letter, which a datum compartment holds, is no evidence of notation
  outside its frame, so it is not taken: on development pages it drew garbled words to short
  letter pairs ("CLE" to "CL").
- The greedy reading stays unless it is no notation and a reading that is lies within `bias` of
  the most likely one's log probability; then the likeliest such reading is taken. A grammar
  that takes nothing leaves every reading as it was.

The second reader must still agree with the steered reading (`drawn_text`), so steering can only
choose among the first reader's own readings; it never supplies a value.
"""

from collections.abc import Callable

from drawing_reader import hardness, sheet_graph, structure, surface_texture, threads

Accepts = Callable[[str], bool]


def accepted(text: str) -> bool:
    """Whether a grammar the reader has takes the whole text as a drawing's notation."""
    text = " ".join(text.split())
    if not text:
        return False
    if threads.callout(text) is not None:
        return True
    for leading in (hardness.leading(text), surface_texture.leading(text)):
        if leading is not None and not text[leading["end"] :].strip():
            return True
    compact = text.replace(" ", "")
    if sheet_graph.TOLERANCE.fullmatch(compact):
        return True
    numbers, words = structure.counts(text)
    return numbers >= 1 and words <= numbers and structure.anchored(text)


def steered(
    greedy: str, candidates: list[tuple[str, float]], bias: float, accepts: Accepts = accepted
) -> str:
    """The reading kept: the greedy one, unless it is no notation and one of the most likely
    readings is, within `bias` of the likeliest's log probability."""
    if not candidates or accepts(greedy):
        return greedy
    best = max(logp for _, logp in candidates)
    for text, logp in sorted(candidates, key=lambda c: -c[1]):
        if logp < best - bias:
            break
        if accepts(text):
            return text
    return greedy
