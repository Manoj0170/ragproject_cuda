"""TextNormalizer rules, flags, and index-map invariants."""
from __future__ import annotations

import itertools
import random

import pytest

from src.data.normalizer import NormalizationResult, TextNormalizer

MESSY_PIECES = [
    "A", "b", "Z", "7", ".", ",", "(", ")", "-", "­", "—",
    " ", " ", "  ", "     ", "\t", "\n", "\n", "\n\n\n", "\r\n", "\r", "\r\n\r\n\r\n",
    " ", " ", " ", " ", " ", "　", " ",
    "​", "﻿", "‌", "‍", "⁠",
    "\x00", "\x01", "\x07", "\x0b", "\x0c", "\x1b", "\x7f", "\x85",
    "‘", "’", "“", "”", "'", '"',
]
FLAG_NAMES = ["collapse_spaces", "collapse_blank_lines", "normalize_unicode_whitespace",
              "normalize_quotes", "strip_trailing_line_spaces"]


def random_messy(rng: random.Random, max_pieces: int = 30) -> str:
    return "".join(rng.choice(MESSY_PIECES) for _ in range(rng.randint(0, max_pieces)))


def assert_map_invariants(raw: str, res: NormalizationResult, normalizer: TextNormalizer) -> None:
    text, o2n, n2o = res.text, res.original_to_normalized, res.normalized_to_original
    assert len(o2n) == len(raw) + 1
    assert len(n2o) == len(text) + 1
    assert o2n[-1] == len(text) and n2o[-1] == len(raw)
    assert all(a <= b for a, b in itertools.pairwise(o2n))
    assert all(a < b for a, b in itertools.pairwise(n2o))      # strictly: distinct sources
    for j, ch in enumerate(text):
        # every output char comes from a raw char that normalizes (on its own) to it
        assert normalizer.normalize(raw[n2o[j]]).text == ch, (raw, j)
    for i in range(len(raw) + 1):
        expected = next(j for j, src in enumerate(n2o) if src >= i)
        assert o2n[i] == expected, (raw, i)


def test_basic_example_exact_maps():
    raw = "A     B\r\nC"
    res = TextNormalizer().normalize(raw)
    assert res.text == "A B\nC"
    assert res.normalized_to_original == [0, 1, 6, 7, 9, 10]
    # raw spaces 2..5 were collapsed -> map to "B"; the LF of CRLF was merged -> maps to "C"
    assert res.original_to_normalized == [0, 1, 2, 2, 2, 2, 2, 3, 4, 4, 5]
    assert_map_invariants(raw, res, TextNormalizer())


@pytest.mark.parametrize("raw", [
    "A     B\r\nC",
    "",
    "   ",
    "\r\n\r\n\r\n",
    "x \t  y  \n  \n\n\n  z  ",
    "﻿Hello​world‍!\x01\x02",
    "“Quoted” and ‘single’",
    "line one   \r\n\r\n\r\n\r\nline two\rline three\t\t\n",
])
def test_map_invariants_on_examples(raw):
    normalizer = TextNormalizer()
    assert_map_invariants(raw, normalizer.normalize(raw), normalizer)


def test_map_invariants_randomized_all_flag_combinations():
    rng = random.Random(1234)
    for flags in itertools.product([True, False], repeat=len(FLAG_NAMES)):
        normalizer = TextNormalizer(**dict(zip(FLAG_NAMES, flags, strict=True)))
        for _ in range(40):
            raw = random_messy(rng)
            assert_map_invariants(raw, normalizer.normalize(raw), normalizer)


def test_default_rules():
    n = TextNormalizer()
    assert n.normalize("a\r\nb\rc\nd").text == "a\nb\nc\nd"
    assert n.normalize("a\tb c d　e﻿f​g").text == "a b c d e f g"
    assert n.normalize("fo‍od‌s⁠x").text == "foodsx"
    assert n.normalize("a\x00b\x07c\x1bd\x7fe").text == "abcde"
    assert n.normalize("a      b").text == "a b"
    assert n.normalize("a   \nb").text == "a\nb"
    assert n.normalize("a\n\n\n\n\nb").text == "a\n\nb"
    assert n.normalize("a \n \n \n b").text == "a\n\n b"
    assert n.normalize("‘x’ “y” „z‟").text == "'x' \"y\" \"z\""
    assert n.normalize("a \x01 \x02 b").text == "a b"


def test_never_lowercases_or_removes_punctuation():
    raw = "Section 12.3(a): The LICENSEE's [***] fee is $1,000.00; see § 4 -- — done!?"
    assert TextNormalizer().normalize(raw).text == raw


def test_output_is_clean_and_idempotent():
    rng = random.Random(7)
    n = TextNormalizer()
    for _ in range(300):
        text = n.normalize(random_messy(rng, 50)).text
        assert "\r" not in text and "\t" not in text
        assert "  " not in text and " \n" not in text and "\n\n\n" not in text
        assert not any(c in text for c in "‘’“” ​﻿\x00\x7f")
        assert n.normalize(text).text == text


def test_flag_collapse_spaces_off():
    n = TextNormalizer(collapse_spaces=False)
    assert n.normalize("a   b").text == "a   b"
    assert n.normalize("a  \t b  \nc").text == "a    b\nc"


def test_flag_collapse_blank_lines_off():
    n = TextNormalizer(collapse_blank_lines=False)
    assert n.normalize("a\n\n\n\nb").text == "a\n\n\n\nb"
    assert n.normalize("a\r\n\r\n\r\nb").text == "a\n\n\nb"


def test_flag_normalize_unicode_whitespace_off():
    n = TextNormalizer(normalize_unicode_whitespace=False)
    raw = "a\tb c​d‍e"
    assert n.normalize(raw).text == raw
    assert n.normalize("a\x01b\r\nc").text == "ab\nc"   # CR and control chars still handled


def test_flag_normalize_quotes_off():
    raw = "“x” ’y‘"
    assert TextNormalizer(normalize_quotes=False).normalize(raw).text == raw


def test_flag_strip_trailing_line_spaces_off():
    n = TextNormalizer(strip_trailing_line_spaces=False)
    assert n.normalize("a   \nb").text == "a \nb"
    # spaces separate the newlines, so they are not a run of 3+
    assert n.normalize("a\n \n \nb").text == "a\n \n \nb"


def test_trailing_and_leading_spaces_kept_as_single_space():
    assert TextNormalizer().normalize("   x   ").text == " x "
