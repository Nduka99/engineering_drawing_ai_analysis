"""Cells on scanned pages from pixels, and a compartment's ink cleared of its sides
(`drawing_reader.raster_cells`). Each attack test passes only when the attack fails."""

import numpy as np
import pytest

from drawing_reader import limits, raster_cells


def frame_image(skew_rows: int = 0) -> np.ndarray:
    """A 3-compartment frame row 56 pixels high, 2-pixel lines, its top line falling
    `skew_rows` rows across its length (a turned scan)."""
    ink = np.zeros((120, 260), dtype=bool)
    for x in range(20, 240):
        drop = skew_rows * (x - 20) // 220
        ink[20 + drop : 22 + drop, x] = True
        ink[76:78, x] = True
    for x in (20, 76, 160, 238):
        ink[20:78, x : x + 2] = True
    return ink


def test_a_frames_cells_are_found_from_its_lines_even_on_a_turned_scan() -> None:
    for skew in (0, 2):
        found = raster_cells.cells(frame_image(skew), 28.0, 200.0, 1)
        assert len(found) == 3, skew


def test_a_symbols_own_strokes_are_not_taken_as_cell_sides() -> None:
    ink = frame_image()
    # A straightness symbol 45 px long, ending within the cell finder's snap of both sides: a
    # line if runs of one text height (28 px) counted, not at 1.8 (50 px).
    ink[48:50, 25:70] = True
    assert len(raster_cells.cells(ink, 28.0, 200.0, 1)) == 3


def test_ink_touching_the_regions_edge_and_specks_are_cleared() -> None:
    region = np.zeros((30, 30), dtype=bool)
    region[0:30, 0:2] = True  # a cell side brought inside by the scan's turn
    region[10, 20] = True  # a speck
    region[14:16, 8:24] = True  # the symbol
    cleared = raster_cells.cleared(region)
    assert int(cleared.sum()) == 32 and cleared[14:16, 8:24].all()


def test_a_scan_with_more_lines_than_the_limit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "MAX_EDGES", 3)
    with pytest.raises(limits.Refused, match="straight lines"):
        raster_cells.cells(frame_image(), 28.0, 200.0, 1)
