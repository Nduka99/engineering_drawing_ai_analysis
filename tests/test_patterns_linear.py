"""Every pattern the reader keeps at module level (alone, or in a list, tuple or dict) answers
hostile texts quickly: a pattern that backtracks exponentially lets one printed string stall a
page for minutes. The earlier frame value pattern is the control the scan must flag."""

import importlib
import pkgutil
import re
import time

import drawing_reader
from test_frame_value_pattern import EARLIER

PIECES = ["1", "1.", "1 ", "A", "A ", "M1", "1/", "1-", "A-", "X1", "1X", "-1", " ", "1,", "ST"]
TAILS = ["!", "§", "\x00"]
LENGTH = 18
LIMIT = 0.05  # seconds for one search; a linear pattern takes microseconds here


def patterns() -> list[tuple[str, re.Pattern[str]]]:
    found = []
    for info in pkgutil.iter_modules(drawing_reader.__path__):
        module = importlib.import_module(f"drawing_reader.{info.name}")
        for name, value in vars(module).items():
            values = value.values() if isinstance(value, dict) else value
            if isinstance(value, re.Pattern):
                found.append((f"{info.name}.{name}", value))
            elif isinstance(value, (list, tuple, dict)):
                for inner in values:
                    if isinstance(inner, re.Pattern):
                        found.append((f"{info.name}.{name}", inner))
    return found


def slowest(pattern: re.Pattern[str]) -> float:
    worst = 0.0
    for piece in PIECES:
        for tail in TAILS:
            text = piece * (LENGTH // len(piece)) + tail
            for method in (pattern.fullmatch, pattern.search):
                started = time.perf_counter()
                method(text)
                worst = max(worst, time.perf_counter() - started)
    return worst


def test_every_reader_pattern_answers_hostile_texts_quickly() -> None:
    found = patterns()
    assert len(found) >= 40  # the scan reaches the readers' patterns
    slow = [name for name, pattern in found if slowest(pattern) > LIMIT]
    assert slow == []


def test_the_scan_flags_an_exponential_pattern() -> None:
    assert slowest(EARLIER) > LIMIT
