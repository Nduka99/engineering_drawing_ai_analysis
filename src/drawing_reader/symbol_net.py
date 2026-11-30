"""The scan's second symbol reader: a small trained classifier that names a symbol region the
harness has already found, from a closed set (the drafting symbols the readers know, the circled
modifiers, and "none" for letters, digits, specks and cell corners). It never writes text.

Three 3 x 3 convolutions (padding 1), each followed by ReLU and 2 x 2 max pooling, then one linear
layer, run in numpy, so the reader needs no learning framework. The weights were trained on
generator scans of layout E only (the training code is kept private with the evaluation records,
as it holds the evaluation sets) and are pinned by SHA-256 in `models.json`; both files are checked
before first use. The forward pass and the crop's normalisation are the training code's own, so
the reader sees a region exactly as training and its tests did."""

import json
from functools import cache
from typing import Any

import numpy as np

from drawing_reader import models, symbols

WEIGHTS = "symbol-classifier"
CLASSES = "symbol-classifier-classes"
SIZE = 32  # the classifier's input side, in samples
THRESHOLD = 0.95  # the least probability a reading is given at: the one every gate used


def normalised(region: np.ndarray) -> np.ndarray:
    """The ink's bounding box padded to a square (its aspect kept), resampled to SIZE x SIZE by
    area averaging: 0 paper to 1 ink. The region holds ink."""
    rows, cols = np.nonzero(region)
    cut = region[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1].astype(np.float32)
    side = max(cut.shape)
    square = np.zeros((side, side), dtype=np.float32)
    r0, c0 = (side - cut.shape[0]) // 2, (side - cut.shape[1]) // 2
    square[r0 : r0 + cut.shape[0], c0 : c0 + cut.shape[1]] = cut
    # Area average onto SIZE x SIZE: repeat up to a multiple of SIZE, then take block means.
    factor = int(np.ceil(SIZE * 4 / side))
    big = np.repeat(np.repeat(square, factor, axis=0), factor, axis=1)
    idx = (np.arange(SIZE + 1) * big.shape[0] / SIZE).astype(int)
    sums = np.add.reduceat(np.add.reduceat(big, idx[:-1], axis=0), idx[:-1], axis=1)
    widths = np.diff(idx).astype(np.float32)
    out: np.ndarray = sums / np.outer(widths, widths)
    return out


def conv(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """x (N, C, H, W), weight (K, C, 3, 3): a 3 x 3 convolution with zero padding 1."""
    n, c, h, w = x.shape
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    patches = np.empty((n, c, 3, 3, h, w), dtype=np.float32)
    for dr in range(3):
        for dc in range(3):
            patches[:, :, dr, dc] = padded[:, :, dr : dr + h, dc : dc + w]
    out: np.ndarray = np.einsum("ncijhw,kcij->nkhw", patches, weight, optimize=True)
    biased: np.ndarray = out + bias[None, :, None, None]
    return biased


def pool(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def logits(state: dict[str, np.ndarray], images: np.ndarray) -> np.ndarray:
    """images (N, SIZE, SIZE), 0 paper to 1 ink."""
    x = images[:, None].astype(np.float32)
    for name in ("c1", "c2", "c3"):
        x = pool(np.maximum(conv(x, state[f"{name}.weight"], state[f"{name}.bias"]), 0.0))
    flat = x.reshape(x.shape[0], -1)
    out: np.ndarray = flat @ state["fc.weight"].T + state["fc.bias"]
    return out


@cache
def loaded() -> tuple[dict[str, np.ndarray], list[str]]:
    """The weights and class names, once each file matches its pin."""
    items = [models.entry(WEIGHTS), models.entry(CLASSES)]
    found = models.problems(items, models.FOLDER, quick=False)
    if found:
        raise SystemExit("; ".join(found))
    with np.load(models.FOLDER / items[0]["file"], allow_pickle=False) as stored:
        state = {name: stored[name] for name in stored.files}
    text = (models.FOLDER / items[1]["file"]).read_text(encoding="utf-8")
    classes: list[str] = json.loads(text)["classes"]
    if state["fc.bias"].shape != (len(classes),):
        raise SystemExit("the symbol classifier's outputs do not match its class names")
    return state, classes


def read(region: Any) -> str | None:
    """The region's symbol: the top class at THRESHOLD or more, never "none"; None for a region
    with no ink or more ink than a symbol (`symbols.MAX_INK`)."""
    if not 0 < int(region.sum()) <= symbols.MAX_INK:
        return None
    state, classes = loaded()
    # As training and its tests read crops: the normalised image stored as bytes, then scaled back.
    image = (normalised(region) * 255).round().astype(np.uint8)
    out = logits(state, image[None].astype(np.float32) / 255.0)[0]
    p = np.exp(out - out.max())
    p /= p.sum()
    top = classes[int(p.argmax())]
    return top if top != "none" and p.max() >= THRESHOLD else None
