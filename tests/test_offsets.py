"""Span mapping between raw and normalized text (map_span / to_original_span)."""
from __future__ import annotations

import random

import pytest

from src.data.normalizer import TextNormalizer
from src.data.offset_mapper import map_span, to_original_span

WORDS = ["The", "Licensee", "shall", "pay", "Royalties", "of", "5%", "(five", "percent)",
         "“Territory”", "Company’s", "Section", "12.3", "[***]", "§", "Agreement."]
SEPARATORS = [" ", "  ", "      ", "\t", " \t ", "\n", "  \n", "\r\n", "\r", "\n\n\n\n",
              "\r\n\r\n\r\n", "   \r\n  \r\n\r\n   ", " ", "  ", "​", " ﻿ ",
              " \x01 ", "\x0c", "‌"]
FLAG_NAMES = ["collapse_spaces", "collapse_blank_lines", "normalize_unicode_whitespace",
              "normalize_quotes", "strip_trailing_line_spaces"]


def messy_paragraph(rng: random.Random, n_words: int) -> tuple[str, list[tuple[int, int]]]:
    """Paragraph with messy separators plus the raw (start, end) offsets of every word."""
    parts, spans, pos = [], [], 0
    for _ in range(n_words):
        sep = rng.choice(SEPARATORS) if rng.random() < 0.6 else " "
        word = rng.choice(WORDS)
        parts.append(sep)
        pos += len(sep)
        spans.append((pos, pos + len(word)))
        parts.append(word)
        pos += len(word)
    parts.append(rng.choice(SEPARATORS))
    return "".join(parts), spans


def test_map_span_simple():
    raw = "A     B\r\nC"
    res = TextNormalizer().normalize(raw)
    assert map_span(res, 0, 7) == (0, 3)          # "A     B" -> "A B"
    assert res.text[slice(*map_span(res, 6, 10))] == "B\nC"
    assert map_span(res, 1, 6) == (2, 2)          # whitespace-only span collapses to empty
    assert map_span(res, 7, 9) == (4, 4)          # CRLF only
    assert map_span(res, 10, 10) == (5, 5)


def test_map_span_strips_edge_whitespace_and_guarantees_order():
    raw = "x   \n\n\n  hello   world  \r\n\r\n  y"
    res = TextNormalizer().normalize(raw)
    s = raw.index("hello")
    ns, ne = map_span(res, s - 5, s + len("hello   world") + 4)
    assert res.text[ns:ne] == "hello world"
    for start in range(len(raw) + 1):
        for end in range(start, len(raw) + 1):
            ns, ne = map_span(res, start, end)
            assert 0 <= ns <= ne <= len(res.text)


def test_map_span_clamps_and_rejects_invalid():
    res = TextNormalizer().normalize("abc")
    assert map_span(res, 1, 99) == (1, 3)
    with pytest.raises(ValueError):
        map_span(res, 2, 1)
    with pytest.raises(ValueError):
        map_span(res, -1, 2)
    with pytest.raises(ValueError):
        to_original_span(res, 2, 5)


def test_answer_spans_match_normalized_answer_randomized():
    """Known answer offsets in messy text map onto exactly the normalized answer text."""
    rng = random.Random(20240913)
    n_checked = 0
    for case in range(400):
        flags = dict(zip(FLAG_NAMES, (rng.random() < 0.8 for _ in FLAG_NAMES), strict=True))
        normalizer = TextNormalizer(**flags) if case % 2 else TextNormalizer()
        raw, word_spans = messy_paragraph(rng, rng.randint(1, 40))
        res = normalizer.normalize(raw)
        answers = []
        for _ in range(8):   # word-aligned answers, as CUAD annotations are
            i = rng.randrange(len(word_spans))
            j = rng.randrange(i, min(len(word_spans), i + 12))
            answers.append((word_spans[i][0], word_spans[j][1]))
        for _ in range(4):   # arbitrary spans, including ones starting/ending inside whitespace
            a = rng.randint(0, len(raw))
            answers.append((a, rng.randint(a, len(raw))))
        for start, end in answers:
            ns, ne = map_span(res, start, end)
            expected = normalizer.normalize(raw[start:end]).text.strip()
            assert res.text[ns:ne] == expected, (raw, start, end, flags)
            assert res.text[ns:ne] == res.text[ns:ne].strip()
            n_checked += 1
    assert n_checked == 400 * 12


def test_to_original_span_round_trip():
    rng = random.Random(99)
    normalizer = TextNormalizer()
    for _ in range(300):
        raw, _ = messy_paragraph(rng, rng.randint(1, 25))
        res = normalizer.normalize(raw)
        n = len(res.text)
        for _ in range(10):
            ns = rng.randint(0, n)
            ne = rng.randint(ns, n)
            while ns < ne and res.text[ns].isspace():
                ns += 1
            while ne > ns and res.text[ne - 1].isspace():
                ne -= 1
            start, end = to_original_span(res, ns, ne)
            assert 0 <= start <= end <= len(raw)
            assert map_span(res, start, end) == (ns, ne)
            assert normalizer.normalize(raw[start:end]).text.strip() == res.text[ns:ne]


def test_to_original_span_is_tight():
    raw = "  \x01hello  \r\n\r\n\r\nworld\x02  "
    res = TextNormalizer().normalize(raw)
    ns = res.text.index("hello")
    ne = res.text.index("world") + len("world")
    start, end = to_original_span(res, ns, ne)
    assert raw[start:end] == "hello  \r\n\r\n\r\nworld"
    assert to_original_span(res, ns, ns) == (raw.index("hello"),) * 2
