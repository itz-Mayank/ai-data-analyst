"""Scoring helpers for the eval runner (pure functions, unit-tested)."""

from __future__ import annotations

import math
import re
from typing import Any

_NUM = re.compile(
    r"(?<![\w.])[-+]?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(k|m|b|thousand|million|billion|mn|bn)?\b",
    re.I,
)
_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}


def extract_numbers(text: str) -> list[float]:
    """All numbers in a text, understanding thousands separators and K/M/B suffixes ('1.62M' -> 1620000)."""
    out: list[float] = []
    for m in _NUM.finditer(text):
        whole, frac, suffix = m.group(1), m.group(2), (m.group(3) or "").lower()
        value = float(whole.replace(",", "") + (f".{frac}" if frac else ""))
        if m.group(0).lstrip().startswith("-"):
            value = -value
        out.append(value * _MULT.get(suffix, 1.0))
    return out


def number_present(text: str, expected: float, *, rel_tol: float = 0.01, abs_tol: float = 0.0) -> bool:
    """True if some number in the text matches, allowing for rounding (e.g. '4.63M' for 4,629,770)."""
    for v in extract_numbers(text):
        if math.isclose(v, expected, rel_tol=rel_tol, abs_tol=abs_tol) or math.isclose(abs(v), abs(expected),
                                                                                       rel_tol=rel_tol, abs_tol=abs_tol):
            return True
    return False


def contains(text: str, value: Any) -> bool:
    return str(value).strip().lower() in text.lower()


def contains_any(text: str, values: list[str]) -> bool:
    return any(contains(text, v) for v in values)


def entity_recall(text: str, rows: list[tuple]) -> float:
    """Share of expected rows mentioned in the text (a row counts if any of its identifying values appears)."""
    if not rows:
        return 0.0
    hits = sum(1 for row in rows if any(contains(text, v) for v in row if v is not None))
    return hits / len(rows)
