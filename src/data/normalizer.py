"""Conservative, offset-preserving text normalization (spec section 1).

A single left-to-right pass rewrites whitespace/quotes and records, for every output
char, the raw index it came from. Both index maps are built during that pass, so CUAD
annotation offsets (which index the raw text) can always be mapped onto normalized text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SINGLE_QUOTES = "‘’‚‛"
DOUBLE_QUOTES = "“”„‟"
QUOTE_MAP = {**dict.fromkeys(SINGLE_QUOTES, "'"), **dict.fromkeys(DOUBLE_QUOTES, '"')}
# Zero-width chars that act as word separators in CUAD (e.g. "Section ​7.1") -> space.
ZERO_WIDTH_SPACES = "​﻿"
# Zero-width chars that never separate words (ZWNJ, ZWJ, word joiner) -> removed.
ZERO_WIDTH_JOINERS = "‌‍⁠"

# Maximal runs of chars that pass through unchanged; everything else is handled one by one.
# `\s` matches exactly the chars for which str.isspace() is true.
_TOKEN_RE = re.compile(
    r"(?P<run>[^\s\x00-\x1f\x7f-\x9f​-‍⁠﻿‘-‟]+)"
    r"|(?P<crlf>\r\n)|(?P<char>.)",
    re.DOTALL,
)


@dataclass
class NormalizationResult:
    text: str
    original_to_normalized: list[int]   # len == len(raw) + 1
    normalized_to_original: list[int]   # len == len(text) + 1, monotone non-decreasing


class _Emitter:
    """Output buffer that maintains both index maps while chars are emitted in order."""

    def __init__(self, collapse_spaces: bool, collapse_blank_lines: bool,
                 strip_trailing_line_spaces: bool):
        self.collapse_spaces = collapse_spaces
        self.collapse_blank_lines = collapse_blank_lines
        self.strip_trailing_line_spaces = strip_trailing_line_spaces
        self.pieces: list[str] = []
        self.n2o: list[int] = []
        self.o2n: list[int] = []
        self.filled = 0                  # raw indices [0, filled) already have o2n entries
        self.pending_spaces: list[int] = []
        self.trailing_newlines = 0

    def emit(self, out: str, start: int) -> None:
        """Emit `out` whose chars come from raw indices start, start+1, ..."""
        j = len(self.n2o)
        # Raw indices skipped since the last emission map to this output char.
        self.o2n.extend([j] * (start + 1 - self.filled))
        self.o2n.extend(range(j + 1, j + len(out)))
        self.n2o.extend(range(start, start + len(out)))
        self.filled = start + len(out)
        self.pieces.append(out)

    def text(self, out: str, start: int) -> None:
        self.flush_spaces()
        self.emit(out, start)
        self.trailing_newlines = 0

    def space(self, src: int) -> None:
        if not (self.collapse_spaces and self.pending_spaces):
            self.pending_spaces.append(src)

    def flush_spaces(self) -> None:
        if not self.pending_spaces:
            return
        for src in self.pending_spaces:
            self.emit(" ", src)
        self.pending_spaces.clear()
        self.trailing_newlines = 0

    def newline(self, src: int) -> None:
        if self.strip_trailing_line_spaces:
            self.pending_spaces.clear()
        else:
            self.flush_spaces()
        if self.collapse_blank_lines and self.trailing_newlines >= 2:
            return
        self.emit("\n", src)
        self.trailing_newlines += 1

    def finish(self, raw_len: int) -> NormalizationResult:
        self.flush_spaces()
        self.o2n.extend([len(self.n2o)] * (raw_len + 1 - self.filled))
        self.n2o.append(raw_len)
        return NormalizationResult("".join(self.pieces), self.o2n, self.n2o)


class TextNormalizer:
    """Whitespace/quote normalizer. Never lowercases and never removes punctuation.

    Rules: CRLF and lone CR -> LF; tabs, unicode whitespace, ZWSP and BOM -> space
    (ZWNJ/ZWJ/word-joiner removed); other control chars except LF removed; runs of spaces
    -> one space; spaces immediately before a newline removed; 3+ newlines -> 2; curly
    quotes -> straight. Each rule except CR handling and control-char removal has a flag.
    """

    def __init__(self, collapse_spaces: bool = True, collapse_blank_lines: bool = True,
                 normalize_unicode_whitespace: bool = True, normalize_quotes: bool = True,
                 strip_trailing_line_spaces: bool = True):
        self.collapse_spaces = collapse_spaces
        self.collapse_blank_lines = collapse_blank_lines
        self.normalize_unicode_whitespace = normalize_unicode_whitespace
        self.normalize_quotes = normalize_quotes
        self.strip_trailing_line_spaces = strip_trailing_line_spaces

    def normalize(self, raw: str) -> NormalizationResult:
        em = _Emitter(self.collapse_spaces, self.collapse_blank_lines,
                      self.strip_trailing_line_spaces)
        for m in _TOKEN_RE.finditer(raw):
            if m.lastgroup == "run":
                em.text(m.group(), m.start())
            elif m.lastgroup == "crlf":
                em.newline(m.start())       # the LF is merged into the CR's output char
            else:
                self._special(em, m.group(), m.start())
        return em.finish(len(raw))

    def _special(self, em: _Emitter, ch: str, i: int) -> None:
        if ch in "\r\n":
            em.newline(i)
        elif ch == " ":
            em.space(i)
        elif ch.isspace() or ch in ZERO_WIDTH_SPACES:
            if self.normalize_unicode_whitespace:
                em.space(i)
            else:
                em.text(ch, i)
        elif ch in ZERO_WIDTH_JOINERS:
            if not self.normalize_unicode_whitespace:
                em.text(ch, i)
        elif ch in QUOTE_MAP:
            em.text(QUOTE_MAP[ch] if self.normalize_quotes else ch, i)
        # Anything else reaching here is a non-whitespace control char: removed.
