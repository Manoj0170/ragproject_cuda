"""Map character spans between raw and normalized text (spec section 1)."""
from __future__ import annotations

from src.data.normalizer import NormalizationResult


def map_span(result: NormalizationResult, start: int, end: int) -> tuple[int, int]:
    """Raw span [start, end) -> normalized span [ns, ne) with edge whitespace stripped.

    The normalized span holds the kept chars whose raw index lies in [start, end).
    Offsets beyond the raw text are clamped to its length. Always returns ns <= ne.
    """
    if start < 0 or end < start:
        raise ValueError(f"invalid raw span [{start}, {end})")
    raw_len = len(result.original_to_normalized) - 1
    ns = result.original_to_normalized[min(start, raw_len)]
    ne = result.original_to_normalized[min(end, raw_len)]
    text = result.text
    while ns < ne and text[ns].isspace():
        ns += 1
    while ne > ns and text[ne - 1].isspace():
        ne -= 1
    return ns, ne


def to_original_span(result: NormalizationResult, ns: int, ne: int) -> tuple[int, int]:
    """Normalized span [ns, ne) -> tightest raw span [start, end) producing those chars."""
    if not 0 <= ns <= ne <= len(result.text):
        raise ValueError(f"invalid normalized span [{ns}, {ne}) for text of {len(result.text)}")
    n2o = result.normalized_to_original
    if ns == ne:
        return n2o[ns], n2o[ns]
    return n2o[ns], n2o[ne - 1] + 1
