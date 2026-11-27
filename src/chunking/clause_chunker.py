"""Clause-aware chunking of ContractDocument.normalized_text (spec section 2).

Boundaries are detected only at line starts, so numbers inside sentences ("1.5 million",
"Section 5 of this Agreement") never split a clause. Section titles come solely from
headings found in the contract text, never from annotations.
"""
from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

from src.chunking.chunk_utils import (
    TokenCounter,
    is_word_start,
    link_neighbors,
    make_chunk_id,
    token_groups,
    token_windows,
    trim_span,
)
from src.data.schemas import Chunk, ContractDocument

BoundaryKind = Literal["section", "numbered", "enumerated", "heading"]

HEADING_MAX_CHARS = 80
HEADING_MAX_WORDS = 10
REPEATED_HEADING_MIN = 3   # a heading-like line this frequent is a running header/footer
MAX_HEADING_CHAIN = 3      # consecutive heading-only units glued onto the following unit
TITLE_PARTS = 2            # a glued unit's title joins its last two headings

# "Section 5", "SECTION 5.2", "ARTICLE IV", "Article XIV." followed by end of line,
# punctuation or a capitalised word (rejects wrapped references like "Section 5 of ...").
_SECTION_RE = re.compile(
    r"(?:SECTION|Section|ARTICLE|Article)[ \t]+(?:\d{1,3}(?:\.\d{1,3})*|[IVXLCDM]{1,7}|[A-Z])\b\.?"
    r"(?=[ \t]*(?:$|[-–—:.]|[\"'(\[]?[A-Z0-9]))"
)
# "1." / "1.1." / "1.1" / "12.4" followed by a non-lowercase start (rejects "1.5 million",
# years and bare integers such as page numbers).
_NUMBERED_RE = re.compile(
    r"(?:\d{1,3}(?:\.\d{1,3})*\.|\d{1,3}(?:\.\d{1,3})+)(?=[ \t]+[A-Z\"'(\[])"
)
# "(a)", "(aa)", "(iv)", "(viii)", "(1)" followed by text.
_ENUMERATED_RE = re.compile(r"\((?:[a-zA-Z]{1,2}|[ivxlcdmIVXLCDM]{2,6}|\d{1,2})\)(?=[ \t]+\S)")
_CAPTION_RE = re.compile(r"(.+?)(?:[.:;](?=\s|$)|$)")
_UPPER_START_RE = re.compile(r"[\"'(\[]*[A-Z]")
_PARAGRAPH_SEP_RE = re.compile(r"\n[ \t]*\n\s*")
_SENTENCE_SEP_RE = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])|\s*\n\s*"
)
_WORD_PUNCT = "\"'()[]{}.,:;!?-–—/&*"
_TERMINAL_CHARS = ".:;!?)\"'"
_TITLE_SMALL_WORDS = frozenset({
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "per",
    "the", "to", "under", "upon", "with", "without",
})


@dataclass(frozen=True)
class ClauseBoundary:
    """A clause start at a line start (offset of its first non-space character)."""

    start: int
    kind: BoundaryKind
    heading: str | None        # heading text detected on this line, if any
    heading_line: bool         # the line holds nothing but that heading


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    tokens: int
    title: str | None = None


def _clean(title: str) -> str:
    return " ".join(title.split()).rstrip(" .:;-–—")


def _is_heading_text(line: str) -> bool:
    """Short ALL-CAPS line, or short Title Case line without a trailing period."""
    words = line.split()
    if not words or len(line) > HEADING_MAX_CHARS or len(words) > HEADING_MAX_WORDS:
        return False
    if line[-1] in ",;":
        return False
    letters = [c for c in line if c.isalpha()]
    if len(letters) < 4:
        return False
    if all(c.isupper() for c in letters):
        return any(w.strip(_WORD_PUNCT).isalpha() and len(w.strip(_WORD_PUNCT)) >= 3
                   for w in words)
    if line[-1] == "." or ":" in line[:-1]:
        return False
    cores = [w.strip(_WORD_PUNCT) for w in words]
    cores = [c for c in cores if c]
    if not cores or not cores[0][0].isupper():
        return False
    return all(not any(ch.isdigit() for ch in c) and (c[0].isupper() or c in _TITLE_SMALL_WORDS)
               for c in cores)


def _heading_context_ok(prev_line: str) -> bool:
    """A heading line must follow a blank line, a finished sentence or another heading."""
    return (not prev_line or prev_line[-1] in _TERMINAL_CHARS
            or (len(prev_line) <= HEADING_MAX_CHARS
                and bool(_is_heading_text(prev_line) or _SECTION_RE.match(prev_line)
                         or _NUMBERED_RE.match(prev_line))))


def _marker_heading(line: str, marker_end: int, keep_bare: bool) -> tuple[str | None, bool]:
    """(heading, heading_line) for a line starting with a section/numbered marker."""
    marker = line[:marker_end]
    rest = line[marker_end:].strip().lstrip("-–—:. \t")
    if not rest:
        return (_clean(marker), True) if keep_bare else (None, False)
    caption_match = _CAPTION_RE.match(rest)
    caption = caption_match.group(1).strip()
    if (len(caption) <= HEADING_MAX_CHARS and len(caption.split()) <= HEADING_MAX_WORDS
            and _UPPER_START_RE.match(caption)):
        return _clean(f"{marker} {caption}"), not rest[caption_match.end():].strip()
    return (_clean(marker), False) if keep_bare else (None, False)


def _classify(line: str, start: int, prev_line: str, has_next_line: bool) -> ClauseBoundary | None:
    if m := _SECTION_RE.match(line):
        return ClauseBoundary(start, "section", *_marker_heading(line, m.end(), keep_bare=True))
    if m := _NUMBERED_RE.match(line):
        return ClauseBoundary(start, "numbered", *_marker_heading(line, m.end(), keep_bare=False))
    if _ENUMERATED_RE.match(line):
        return ClauseBoundary(start, "enumerated", None, False)
    if not (_is_heading_text(line) and _heading_context_ok(prev_line)):
        return None
    is_all_caps = all(c.isupper() for c in line if c.isalpha())
    if is_all_caps or has_next_line:  # Title Case headings must be followed by a newline
        return ClauseBoundary(start, "heading", _clean(line), True)
    return None


def detect_boundaries(text: str) -> list[ClauseBoundary]:
    """Clause boundaries at line starts, in document order (running headers dropped)."""
    found: list[tuple[ClauseBoundary, str]] = []
    prev_line = ""
    pos = 0
    for raw_line in text.split("\n"):
        line_end = pos + len(raw_line)
        s, e = trim_span(text, pos, line_end)
        line = text[s:e]
        if line and (b := _classify(line, s, prev_line, line_end < len(text))):
            found.append((b, " ".join(line.split())))
        prev_line = line
        pos = line_end + 1
    repeats = Counter(key for b, key in found if b.kind == "heading")
    return [b for b, key in found if b.kind != "heading" or repeats[key] < REPEATED_HEADING_MIN]


class ClauseChunker:
    """Packs detected clause units into chunks of ~target_tokens (hard cap max_tokens)."""

    def __init__(self, counter: TokenCounter, target_tokens: int = 650, max_tokens: int = 900,
                 overlap_tokens: int = 100, min_tokens: int = 80) -> None:
        if not 0 <= min_tokens <= target_tokens <= max_tokens or target_tokens < 1:
            raise ValueError("need 0 <= min_tokens <= target_tokens <= max_tokens, target >= 1")
        if not 0 <= overlap_tokens < max_tokens:
            raise ValueError("need 0 <= overlap_tokens < max_tokens")
        self.counter = counter
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens
        # size of the non-overlapping part of a split piece, so piece + overlap <= max_tokens
        self._piece_budget = min(target_tokens, max_tokens - overlap_tokens)

    def chunk(self, doc: ContractDocument) -> list[Chunk]:
        text = doc.normalized_text
        spans = self._merge_small(text, self._pack(text, self._units(text)))
        return link_neighbors([
            Chunk(
                chunk_id=make_chunk_id(doc.document_id, i),
                document_id=doc.document_id,
                display_name=doc.display_name,
                chunk_index=i,
                section_title=span.title,
                text=text[span.start:span.end],
                start_char=span.start,
                end_char=span.end,
                token_count=span.tokens,
                chunking_strategy="clause",
            )
            for i, span in enumerate(spans)
        ])

    def _count(self, text: str, start: int, end: int) -> int:
        return self.counter.count(text[start:end])

    def _units(self, text: str) -> list[_Span]:
        """Clause units with section titles; heading-only units are glued forward."""
        boundaries = detect_boundaries(text)
        cuts = [0, *(b.start for b in boundaries), len(text)]
        groups: list[list[tuple[int, int, ClauseBoundary | None]]] = []
        pending: list[tuple[int, int, ClauseBoundary | None]] = []
        for (cut, next_cut), boundary in zip(pairwise(cuts), [None, *boundaries], strict=True):
            s, e = trim_span(text, cut, next_cut)
            if s == e:
                continue
            pending.append((s, e, boundary))
            heading_only = boundary is not None and boundary.heading_line and "\n" not in text[s:e]
            if not heading_only or len(pending) > MAX_HEADING_CHAIN:
                groups.append(pending)
                pending = []
        if pending:
            groups.append(pending)

        units: list[_Span] = []
        title: str | None = None
        for group in groups:
            headings = [b.heading for _, _, b in group if b is not None and b.heading]
            if headings:
                title = " - ".join(headings[-TITLE_PARTS:])
            start, end = group[0][0], group[-1][1]
            units.append(_Span(start, end, self._count(text, start, end), title))
        return units

    def _pack(self, text: str, units: list[_Span]) -> list[_Span]:
        """Greedy packing to target_tokens; oversize units are split on their own."""
        out: list[_Span] = []
        current: _Span | None = None
        for unit in units:
            if unit.tokens > self.max_tokens:
                if current is not None:
                    out.append(current)
                    current = None
                out.extend(self._split_unit(text, unit))
                continue
            if current is not None:
                joint = self._count(text, current.start, unit.end)
                if joint <= self.target_tokens:
                    current = _Span(current.start, unit.end, joint, current.title)
                    continue
                out.append(current)
            current = unit
        if current is not None:
            out.append(current)
        return out

    def _merge_small(self, text: str, spans: list[_Span]) -> list[_Span]:
        """Merge any span under min_tokens into its neighbour when the result fits max_tokens."""
        out: list[_Span] = []
        for span in spans:
            if out and min(out[-1].tokens, span.tokens) < self.min_tokens:
                joint = self._count(text, out[-1].start, span.end)
                if joint <= self.max_tokens:
                    out[-1] = _Span(out[-1].start, span.end, joint, out[-1].title)
                    continue
            out.append(span)
        return out

    def _split_unit(self, text: str, unit: _Span) -> list[_Span]:
        """Paragraphs -> sentences -> token windows, packed; pieces of this unit overlap."""
        budget = self._piece_budget
        bases: list[_Span] = []
        for segment in self._segments(text, unit.start, unit.end, budget):
            if bases:
                joint = self._count(text, bases[-1].start, segment.end)
                if joint <= budget:
                    bases[-1] = _Span(bases[-1].start, segment.end, joint)
                    continue
            bases.append(segment)
        pieces = [_Span(bases[0].start, bases[0].end, bases[0].tokens, unit.title)]
        pieces.extend(self._with_overlap(text, prev, base, unit.title)
                      for prev, base in pairwise(bases))
        return pieces

    def _segments(self, text: str, start: int, end: int, budget: int) -> list[_Span]:
        out: list[_Span] = []
        for ps, pe in _split_on(text, start, end, _PARAGRAPH_SEP_RE):
            tokens = self._count(text, ps, pe)
            if tokens <= budget:
                out.append(_Span(ps, pe, tokens))
                continue
            for ss, se in _split_on(text, ps, pe, _SENTENCE_SEP_RE):
                tokens = self._count(text, ss, se)
                if tokens <= budget:
                    out.append(_Span(ss, se, tokens))
                else:
                    out.extend(_Span(ws, we, wt)
                               for ws, we, wt in token_windows(text, ss, se, self.counter, budget))
        return out

    def _with_overlap(self, text: str, prev: _Span, base: _Span, title: str | None) -> _Span:
        """Extend `base` back over the last ~overlap_tokens of `prev`, snapped to a word start.

        The overlap halves while the extended piece recounts above max_tokens.
        """
        starts, cum = token_groups(self.counter, text, prev.start, base.start)
        budget = self.overlap_tokens
        while budget > 0:
            # first word start after prev.start with at most `budget` tokens up to base.start
            first = max(1, bisect_left(cum, cum[-1] - budget))
            k = next((m for m in range(first, len(starts)) if is_word_start(text, starts[m])),
                     None)
            if k is None:
                break
            tokens = self._count(text, starts[k], base.end)
            if tokens <= self.max_tokens:
                return _Span(starts[k], base.end, tokens, title)
            budget = (cum[-1] - cum[k]) // 2
        return _Span(base.start, base.end, base.tokens, title)


def _split_on(text: str, start: int, end: int, separator: re.Pattern[str]) -> list[tuple[int, int]]:
    """Trimmed, non-empty pieces of text[start:end] between whitespace-only separators."""
    pieces = []
    pos = start
    for m in separator.finditer(text, start, end):
        pieces.append(trim_span(text, pos, m.start()))
        pos = m.end()
    pieces.append(trim_span(text, pos, end))
    return [(s, e) for s, e in pieces if s < e]
