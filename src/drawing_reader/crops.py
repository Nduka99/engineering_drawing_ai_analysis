"""Read the text in each box found on a drawn page (`drawing_reader.boxes`).

- A box is cut from the page with its long side horizontal and read both ways up: as cut and
  upside down, or, for a box standing on end, a quarter turn either way. Drawings turn text
  both ways, and PP-OCRv6 medium's text line reader (ONNX, CPU) has no orientation model of its
  own, so the way up is decided later, by two readers agreeing (`drawing_reader.drawn_text`).
- The reader takes a line 48 pixels high, normalised to -1..1 as its `inference.yml` says, and
  gives a class per step. Greedy CTC decoding keeps each step's most likely class, joins repeats
  and drops the blank (class 0); classes 1 to n are the yml's character list, then a space.
- For steering (`drawing_reader.steering`), the most likely readings are also found by CTC
  prefix beam search (`n_best`).
- The same upright crop, at its own size with a white margin, is what the second reader sees
  (`second_image`), so both readers read the same pixels.
"""

import io
import json
import math
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import onnxruntime as ort
from PIL import Image

from drawing_reader.boxes import Quad

MODEL = Path("models/pp-ocrv6-medium-rec/inference.onnx")
CONFIG = Path("models/pp-ocrv6-medium-rec/inference.yml")
LINE_HEIGHT = 48
MARGIN = 4  # white pixels around the second reader's crop
PRUNE = 1e-3  # beam search tries a class only this likely relative to its step's best
TINY = 1e-30  # the least probability taken, so that its logarithm is finite


class Reading(TypedDict):
    text: str
    confidence: float  # the mean probability of the kept steps
    turn: int  # quarter turns (anticlockwise) applied to the box's own cut
    candidates: list[tuple[str, float]]  # the most likely texts and their log probabilities


def session(model: Path = MODEL) -> Any:
    return ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])


def characters(config: Path = CONFIG) -> list[str]:
    """The reader's classes: the blank, the yml's character list, then a space. The list is
    read line by line ("  - x"), unquoting YAML's single- and double-quoted forms, so no YAML
    library is needed."""
    lines = config.read_text(encoding="utf-8").split("\n")
    start = lines.index("  character_dict:") + 1
    found = []
    for line in lines[start:]:
        if not line.startswith("  - "):
            break
        value = line[4:]
        if len(value) >= 2 and value[0] == value[-1] == "'":
            value = value[1:-1].replace("''", "'")
        elif len(value) >= 2 and value[0] == value[-1] == '"':
            value = json.loads(value)
        found.append(value)
    return ["", *found, " "]


def cut(grey: np.ndarray, box: Quad, turn: int) -> np.ndarray:
    """The box's pixels as a rectangle along its first side, then turned `turn` quarter turns."""
    first, second, third, fourth = box
    width = max(1, round(math.dist(first, second)))
    height = max(1, round(math.dist(first, fourth)))
    # PIL's QUAD maps the corners upper-left, lower-left, lower-right, upper-right.
    data = (*first, *fourth, *third, *second)
    image = Image.fromarray(grey).transform(
        (width, height),
        Image.Transform.QUAD,
        data=data,
        resample=Image.Resampling.BILINEAR,
        fillcolor=255,
    )
    return np.rot90(np.asarray(image), turn)


def turns(box: Quad) -> tuple[int, int]:
    """The two ways up to try: as cut and upside down for a box lying along its first side;
    a quarter turn either way for one standing on end."""
    first, second, _, fourth = box
    if math.dist(first, second) >= math.dist(first, fourth):
        return (0, 2)
    return (1, 3)


def line_steps(reader: Any, strip: np.ndarray) -> np.ndarray:
    """The reader's class probabilities at each step along the line."""
    height, width = strip.shape
    scaled = Image.fromarray(np.ascontiguousarray(strip)).resize(
        (max(1, round(LINE_HEIGHT * width / height)), LINE_HEIGHT), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(scaled).astype(np.float32) / 255.0
    colour = (np.repeat(pixels[:, :, None], 3, axis=2) - 0.5) / 0.5
    name = reader.get_inputs()[0].name
    steps: np.ndarray = reader.run(None, {name: colour.transpose(2, 0, 1)[None]})[0][0]
    return steps


def greedy(steps: np.ndarray, classes: list[str]) -> tuple[str, float]:
    """Greedy CTC decoding and its confidence (the mean probability of the kept steps)."""
    text = []
    sure = []
    previous = -1
    for step, best in enumerate(steps.argmax(axis=1)):
        if best != previous and best != 0:
            text.append(classes[best])
            sure.append(float(steps[step, best]))
        previous = int(best)
    return "".join(text), (sum(sure) / len(sure) if sure else 0.0)


def line_reading(reader: Any, classes: list[str], strip: np.ndarray) -> tuple[str, float]:
    return greedy(line_steps(reader, strip), classes)


def log_add(a: float, b: float) -> float:
    """log(exp(a) + exp(b)), exact when either is minus infinity."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    high, low = max(a, b), min(a, b)
    return high + math.log1p(math.exp(low - high))


# Each prefix's log probability, summed over the paths ending in a blank and in its last class.
Beams = dict[tuple[int, ...], tuple[float, float]]


def add(beams: Beams, prefix: tuple[int, ...], ends_blank: float, ends_char: float) -> None:
    """Adds paths to a prefix; none when they have no probability (a repeated character with no
    blank before it), so no impossible text enters the beam."""
    if ends_blank == -math.inf and ends_char == -math.inf:
        return
    old = beams.get(prefix, (-math.inf, -math.inf))
    beams[prefix] = (log_add(old[0], ends_blank), log_add(old[1], ends_char))


def n_best(steps: np.ndarray, classes: list[str], beam: int) -> list[tuple[str, float]]:
    """The `beam` most likely texts with their log probabilities, by CTC prefix beam search
    (Hannun et al. 2014, arXiv 1408.2873): a text's probability is summed over every path of
    steps that collapses to it, kept apart by whether the path ends in a blank or in its last
    character, as a repeated character only counts twice across a blank. At each step only the
    classes at least PRUNE times as likely as the step's best are tried."""
    logs = np.log(np.maximum(steps, TINY))
    beams: Beams = {(): (0.0, -math.inf)}
    for row in logs:
        tried = [int(c) for c in np.flatnonzero(row >= row.max() + math.log(PRUNE)) if c != 0]
        blank = float(row[0])
        grown: Beams = {}
        for prefix, (ends_blank, ends_char) in beams.items():
            total = log_add(ends_blank, ends_char)
            add(grown, prefix, total + blank, -math.inf)
            for c in tried:
                p = float(row[c])
                if prefix and prefix[-1] == c:
                    add(grown, prefix + (c,), -math.inf, ends_blank + p)
                    add(grown, prefix, -math.inf, ends_char + p)
                else:
                    add(grown, prefix + (c,), -math.inf, total + p)
        ranked = sorted(grown.items(), key=lambda item: -log_add(*item[1]))
        beams = dict(ranked[:beam])
    ranked = sorted(beams.items(), key=lambda item: -log_add(*item[1]))
    return [("".join(classes[c] for c in prefix), log_add(*probs)) for prefix, probs in ranked]


def both_ways(
    reader: Any,
    classes: list[str],
    grey: np.ndarray,
    box: Quad,
    beam: int = 0,
    ways: tuple[int, int] | None = None,
) -> list[Reading]:
    """The box's text read in each of its two ways up (`ways`, or those its shape gives), with
    the `beam` most likely texts in each (none when `beam` is 0)."""
    found: list[Reading] = []
    for turn in ways if ways is not None else turns(box):
        steps = line_steps(reader, cut(grey, box, turn))
        text, confidence = greedy(steps, classes)
        candidates = n_best(steps, classes, beam) if beam else []
        found.append(
            {"text": text, "confidence": confidence, "turn": turn, "candidates": candidates}
        )
    return found


def second_image(grey: np.ndarray, box: Quad, turn: int) -> bytes:
    """The upright crop the first reader read, at its own size with a white margin, as PNG."""
    strip = cut(grey, box, turn)
    framed = np.full((strip.shape[0] + 2 * MARGIN, strip.shape[1] + 2 * MARGIN), 255, np.uint8)
    framed[MARGIN:-MARGIN, MARGIN:-MARGIN] = strip
    buffer = io.BytesIO()
    Image.fromarray(framed).save(buffer, format="PNG")
    return buffer.getvalue()
