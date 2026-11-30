"""The pixel reader of drafting symbols (`drawing_reader.symbols`)."""

import numpy as np
import pytest

from drawing_reader import symbols
from drawing_reader.symbol_library import LIBRARY, Shape, Symbol


def drawn(shapes: list[Shape], size: int, at: tuple[int, int] = (6, 6)) -> np.ndarray:
    """The shapes' strokes as a boolean image: the symbol `size` pixels across its larger side,
    its box's top left at `at`, strokes about two pixels wide."""
    points = np.array([p for shape in shapes for p in symbols.shape_points(shape)])
    low, high = points.min(axis=0), points.max(axis=0)
    scaled = (points - low) / float(max(high - low)) * size
    image = np.zeros((size + 2 * at[1] + 2, size + 2 * at[0] + 2), dtype=bool)
    for x, y in scaled:
        column, row = int(round(x)) + at[0], int(round(y)) + at[1]
        image[row : row + 2, column : column + 2] = True
    return image


@pytest.mark.parametrize("symbol", LIBRARY, ids=[s["name"] for s in LIBRARY])
def test_every_library_symbol_ranks_itself_first(symbol: Symbol) -> None:
    for size, at in ((28, (4, 4)), (44, (11, 3))):
        found = symbols.read(drawn(symbol["shapes"], size, at))
        assert found["ranked"][0][0] == symbol["character"]


def test_a_region_over_the_ink_limit_is_refused() -> None:
    with pytest.raises(ValueError, match="ink pixels"):
        symbols.read(np.ones((70, 70), dtype=bool))


def test_a_region_with_almost_no_ink_stays_unread() -> None:
    region = np.zeros((30, 30), dtype=bool)
    region[10, 10] = region[11, 11] = True
    assert symbols.read(region)["character"] is None


def test_the_reading_ranks_every_template_with_its_evidence() -> None:
    found = symbols.read(drawn(LIBRARY[9]["shapes"], 36))
    assert len(found["ranked"]) == len(LIBRARY)
    scores = [value for _, value in found["ranked"]]
    assert scores == sorted(scores)
    assert found["margin"] == pytest.approx(scores[1] - scores[0])


def scalar_score(ink: np.ndarray, ink_distances: np.ndarray, candidate: symbols.Template) -> float:
    """Check one placement at a time, reducing its distances in point order."""
    scores = []
    for scale in symbols.SCALES:
        for aspect in symbols.ASPECTS:
            stretch = scale * np.array([min(1.0, 1 / aspect), min(1.0, aspect)])
            for dx in symbols.OFFSETS:
                for dy in symbols.OFFSETS:
                    offset = np.array([dx, dy])
                    placed = candidate["points"] * stretch + offset
                    back = (ink - offset) / stretch
                    to_ink = symbols.looked_up(ink_distances, placed).mean()
                    to_template = symbols.looked_up(candidate["distances"], back).mean()
                    scores.append(float(to_ink + to_template) / (2 * symbols.TRUNCATE))
    return min(scores)


def test_lookup_returns_values_in_placement_order_including_outside_the_grid() -> None:
    grid = np.arange(16, dtype=float).reshape(4, 4)
    points = np.array([[(0, 1), (3, 0), (-2, 0)], [(1, 2), (2, 3), (0, 6)]])
    placed = points * symbols.GRID - symbols.EXTENT
    expected = [[4.0, 3.0, symbols.TRUNCATE], [9.0, 14.0, symbols.TRUNCATE]]
    assert symbols.looked_up(grid, placed).tolist() == expected


@pytest.mark.parametrize("dense", [False, True], ids=["sparse", "ink-limit"])
def test_placement_search_matches_the_scalar_ranking(
    dense: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if dense:
        region = np.zeros((80, 80), dtype=bool)
        indices = np.random.default_rng(781).choice(region.size, symbols.MAX_INK, replace=False)
        region.flat[indices] = True
    else:
        region = drawn(LIBRARY[9]["shapes"], 39, (4, 9))
        region[2, 1] = True
    first, other = symbols.TEMPLATES[9], symbols.TEMPLATES[6]
    tied: symbols.Template = {**first, "character": "tied"}
    templates = [other, first, tied]
    found = symbols.read(region, templates)
    monkeypatch.setattr(symbols, "score", scalar_score)
    expected = symbols.read(region, templates)
    assert found == expected
    ranks = [character for character, _ in found["ranked"]]
    assert ranks.index(first["character"]) < ranks.index("tied")


def test_placement_search_checks_offsets_together(monkeypatch: pytest.MonkeyPatch) -> None:
    original = symbols.looked_up
    calls = 0

    def counted(array: np.ndarray, points: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original(array, points)

    monkeypatch.setattr(symbols, "looked_up", counted)
    ink = symbols.normalised(symbols.ink_points(drawn(LIBRARY[9]["shapes"], 39)))
    symbols.score(ink, symbols.distance_array(ink), symbols.TEMPLATES[9])
    assert calls == 2 * len(symbols.SCALES) * len(symbols.ASPECTS)
