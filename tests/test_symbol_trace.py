"""A symbol's ink traced into strokes (`drawing_reader.symbol_trace`) for the line-work reader, and
the scan's two symbol readers required to agree (`drawn_symbols.scan_read`). Each case is built
from a measured one; each safety test passes only when the attack fails."""

from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pytest

from drawing_reader import (
    boxes,
    drafting,
    drawn,
    drawn_symbols,
    models,
    raster_cells,
    sheet_pdf,
    symbol_net,
    symbol_shapes,
    symbol_trace,
    symbols,
)
from pdf_pages import paths_pdf

# The trained symbol classifier's files are not in the public repository; these tests need them.
CLASSIFIER_HERE = all(
    (models.FOLDER / models.entry(name)["file"]).is_file()
    for name in (symbol_net.WEIGHTS, symbol_net.CLASSES)
)
needs_classifier = pytest.mark.skipif(
    not CLASSIFIER_HERE, reason="the trained symbol classifier's files are not here"
)

STEP = 72 / drawn_symbols.DPI
SIZE = 10.0  # points: the development sheets' text size, which their symbols are drawn to
EVERY = [character for character, _ in symbol_shapes.RULES]
# Read from a clean render at SIZE in both head styles, measured before these tests were written:
# every symbol but cylindricity's sloping pair and the profile of a surface.
READ = [c for c in EVERY if c not in ("⌭", "⌓")]


def style(head: str, aspect: float = 1.0) -> drafting.Style:
    return {
        "scale": 0.7,
        "aspect": aspect,
        "slant": 68.0,
        "opening": 38.0,
        "ratio": 0.5,
        "tilt": 55.0,
        "width": 0.4,
        "head": head,
    }


def symbol_pdf(
    character: str, head: str, aspect: float = 1.0
) -> tuple[bytes, tuple[float, float, float, float]]:
    """A 200-point page holding the symbol drawn as lines at its centre, and the symbol's box
    widened by 4 points."""
    marks = drafting.symbol_marks(character, 100.0, 100.0, SIZE, style(head, aspect))
    paths: list[Any] = [
        {"points": m["points"], "fill": m["fill"], "stroke": not m["fill"]} for m in marks
    ]
    xs = [x for m in marks for x, _ in m["points"]]
    ys = [y for m in marks for _, y in m["points"]]
    return paths_pdf(paths, 200.0, 200.0), (min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4)


def region(data: bytes, box: tuple[float, float, float, float]) -> tuple[Any, np.ndarray]:
    page = pdfium.PdfDocument(data)[0]
    view = drawn.page_view(page)
    rendered = drawn_symbols.render(page, view)
    ink = raster_cells.cleared(drawn_symbols.ink(rendered, box, (0.0, 90.0), []))
    return rendered, ink


def traced(character: str, head: str = "filled") -> symbol_shapes.Pieces:
    data, box = symbol_pdf(character, head)
    _, ink = region(data, box)
    return symbol_shapes.pieces_of(symbol_trace.subpaths(ink, box, STEP))


def reading(character: str, head: str) -> str | None:
    data, box = symbol_pdf(character, head)
    _, ink = region(data, box)
    return symbol_shapes.read(symbol_trace.subpaths(ink, box, STEP))


@pytest.mark.parametrize("head", ["filled", "open"])
def test_every_symbol_traced_from_a_clean_render_reads_as_itself_or_not_at_all(head: str) -> None:
    readings = {character: reading(character, head) for character in EVERY}
    wrong = {c: r for c, r in readings.items() if r is not None and r != c}
    assert wrong == {}
    assert [c for c in READ if readings[c] != c] == []


def test_a_diameter_sign_is_one_closed_circle_crossed_by_one_line_past_it() -> None:
    # The thinning cuts the slash's short tips beyond the circle; its ends are rebuilt from the
    # ink, so the slash is longer than the diameter as the diameter rule asks.
    found = traced("⌀")
    assert (len(found["lines"]), len(found["circles"]), len(found["arcs"])) == (1, 1, 0)
    circle = found["circles"][0]
    assert found["lines"][0]["length"] >= 2.05 * circle["radius"]


def test_a_position_symbols_circle_stays_one_circle_through_its_four_crossings() -> None:
    found = traced("⌖")
    assert (len(found["lines"]), len(found["circles"]), len(found["arcs"])) == (2, 1, 0)


@pytest.mark.parametrize("aspect", [0.85, 1.15])
def test_a_circle_drawn_stretched_still_reads_as_a_circle(aspect: float) -> None:
    # The development sheets draw symbols at an aspect of 0.85 to 1.15, so a circle's strokes
    # lie on an ellipse, further from any one circle than the fit's tolerance.
    data, box = symbol_pdf("○", "filled", aspect)
    _, ink = region(data, box)
    assert symbol_shapes.read(symbol_trace.subpaths(ink, box, STEP)) == "○"


def test_a_depth_symbols_small_head_is_found_from_the_strokes_width() -> None:
    found = traced("↧", "filled")
    assert len(found["heads"]) == 1


def test_a_square_closes_at_its_corners() -> None:
    found = traced("□")
    assert len(found["lines"]) == 4
    assert symbol_shapes.closed_loop(found["lines"])


def test_a_stroke_three_pixels_thick_thins_to_one() -> None:
    ink = np.zeros((9, 30), dtype=bool)
    ink[3:6, 2:28] = True
    thin = symbol_trace.thinned(ink)
    columns = thin[:, 5:25].sum(axis=0)
    assert list(columns) == [1] * 20


def test_a_speck_beside_a_stroke_is_removed_and_the_stroke_kept() -> None:
    ink = np.zeros((10, 30), dtype=bool)
    ink[4:6, 2:28] = True
    ink[8, 10:12] = True  # two pixels: Baird's sensitivity speck
    clean = symbol_trace.despeckled(ink)
    assert clean[4:6, 2:28].all() and not clean[8].any()


def test_a_staircase_is_one_branch_between_two_ends() -> None:
    # A slanted stroke's skeleton can step four-connected: each step pixel then has three
    # neighbours, and must not make a junction.
    stairs = set()
    for k in range(10):
        stairs |= {(k, k), (k, k + 1)}
    unthinned = symbol_trace.graph(set(stairs))
    assert (len(unthinned[0]), len(unthinned[1])) != (2, 1)
    nodes, branches = symbol_trace.graph(symbol_trace.minimal(set(stairs)))
    assert (len(nodes), len(branches)) == (2, 1)


def scan_of(character: str) -> tuple[Any, tuple[float, float, float, float], Any]:
    data, box = symbol_pdf(character, "filled")
    scan = sheet_pdf.image_pdf(boxes.render(pdfium.PdfDocument(data)[0]))
    page = pdfium.PdfDocument(scan)[0]
    view = drawn.page_view(page)
    return drawn_symbols.render(page, view), box, view


@needs_classifier
@pytest.mark.parametrize(("voted", "kept"), [("□", None), ("○", "○")])
def test_on_a_scan_a_symbol_is_kept_only_when_both_readers_name_it(
    monkeypatch: pytest.MonkeyPatch, voted: str, kept: str | None
) -> None:
    # The pixel reader alone with its margin read ○ and ⟂ as □ on development scans; the
    # classifier reads this circle as a circle, so a vote for □ is no longer enough.
    rendered, box, view = scan_of("○")

    def vote(region: Any, templates: Any = None) -> symbols.Reading:
        return {"character": voted, "score": 0.1, "margin": 0.5, "ranked": [(voted, 0.1)]}

    monkeypatch.setattr(symbols, "read", vote)
    found = drawn_symbols.scan_read(rendered, box, (0.0, 90.0), 1, view)
    assert (found["pixels"], found["net"], found["kept"]) == (voted, "○", kept)


def test_on_a_scan_the_pixel_reader_alone_keeps_nothing_even_with_its_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Alone with its margin it kept ○ and ⟂ as □ on development scans: with the classifier
    # naming nothing, a confident pixel vote keeps nothing.
    rendered, box, view = scan_of("⌭")

    def confident(region: Any, templates: Any = None) -> symbols.Reading:
        return {"character": "⌭", "score": 0.1, "margin": 0.5, "ranked": [("⌭", 0.1)]}

    monkeypatch.setattr(symbols, "read", confident)
    monkeypatch.setattr(symbol_net, "read", lambda region: None)
    found = drawn_symbols.scan_read(rendered, box, (0.0, 90.0), 1, view)
    assert (found["pixels"], found["net"], found["kept"]) == ("⌭", None, None)


@needs_classifier
def test_on_a_scan_the_classifier_reads_a_symbol_the_traced_strokes_leave_unread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The tracer leaves the cylindricity symbol's slanted sides unread; the classifier, which
    # replaced it as the pixel reader's partner, names it, so the two agree and it is kept.
    rendered, box, view = scan_of("⌭")

    def confident(region: Any, templates: Any = None) -> symbols.Reading:
        return {"character": "⌭", "score": 0.1, "margin": 0.5, "ranked": [("⌭", 0.1)]}

    monkeypatch.setattr(symbols, "read", confident)
    found = drawn_symbols.scan_read(rendered, box, (0.0, 90.0), 1, view)
    assert (found["lines"], found["net"], found["kept"]) == (None, "⌭", "⌭")
