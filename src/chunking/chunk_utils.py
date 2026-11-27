"""Token counting and span helpers shared by the clause and fixed chunkers."""
from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from functools import lru_cache
from typing import Any, Protocol

from src.data.schemas import Chunk

_NON_WHITESPACE_RE = re.compile(r"\S+")


class TokenCounter(Protocol):
    """Counts tokens and reports the character span of every token."""

    def count(self, text: str) -> int: ...

    def token_spans(self, text: str) -> list[tuple[int, int]]: ...


@lru_cache(maxsize=None)
def _load_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer  # deferred: heavy import, may load weights files

    return AutoTokenizer.from_pretrained(model_name)


class HFTokenCounter:
    """Hugging Face tokenizer without special tokens; loaded lazily and cached per model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @property
    def tokenizer(self) -> Any:
        return _load_tokenizer(self.model_name)

    def count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                             verbose=False)
        return [(int(s), int(e)) for s, e in enc["offset_mapping"]]


class WhitespaceTokenCounter:
    """Every maximal run of non-whitespace characters is one token (tests, no downloads)."""

    def count(self, text: str) -> int:
        return sum(1 for _ in _NON_WHITESPACE_RE.finditer(text))

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in _NON_WHITESPACE_RE.finditer(text)]


def make_chunk_id(document_id: str, index: int) -> str:
    return f"{document_id}_chunk_{index:04d}"


def link_neighbors(chunks: list[Chunk]) -> list[Chunk]:
    """Copies of one document's ordered chunks with chunk_index and previous/next ids set."""
    if len({c.document_id for c in chunks}) > 1:
        raise ValueError("link_neighbors expects the chunks of a single document")
    ids = [c.chunk_id for c in chunks]
    return [
        c.model_copy(update={
            "chunk_index": i,
            "previous_chunk_id": ids[i - 1] if i > 0 else None,
            "next_chunk_id": ids[i + 1] if i + 1 < len(ids) else None,
        })
        for i, c in enumerate(chunks)
    ]


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) past edge whitespace by moving offsets (never editing text)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def is_word_start(text: str, pos: int) -> bool:
    """True if text[pos] is non-whitespace and directly preceded by whitespace."""
    return 0 < pos < len(text) and text[pos - 1].isspace() and not text[pos].isspace()


def token_groups(counter: TokenCounter, text: str, start: int,
                 end: int) -> tuple[list[int], list[int]]:
    """Distinct token start offsets of text[start:end] with cumulative token counts.

    Each start is the absolute offset of a non-whitespace character. Tokens sharing a start
    (bge-m3 emits a bare "▁" with the same start as the following "3.6") form one group, so
    starts are distinct cut points. `cum[k]` is the number of tokens before `starts[k]` and
    `cum[-1]` the total (len(cum) == len(starts) + 1).
    """
    starts: list[int] = []
    cum = [0]
    for s, _ in counter.token_spans(text[start:end]):
        s += start
        while s < end and text[s].isspace():
            s += 1
        if s < end and (not starts or s > starts[-1]):
            starts.append(s)
            cum.append(cum[-1])
        cum[-1] += 1
    return starts, cum


def token_windows(text: str, start: int, end: int, counter: TokenCounter, size: int,
                  overlap: int = 0) -> list[tuple[int, int, int]]:
    """Split text[start:end] into windows of <= `size` tokens overlapping by ~`overlap` tokens.

    Window ends are picked by real token counts, then snap back to a word start when one lies
    in the second half of the window; window starts snap forward to a word start. Cuts fall
    mid-word only inside long whitespace-free runs. Returns trimmed (start, end, token_count)
    triples with strictly increasing starts and ends that jointly cover every non-whitespace
    character of the range. Each window's exact recount is authoritative, so the cap is hard:
    raises ValueError when not even one token start fits (bge-m3 needs `size` >= 2 for that).
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError(f"need size >= 1 and 0 <= overlap < size (got {size}, {overlap})")
    starts, cum = token_groups(counter, text, start, end)
    n = len(starts)

    def fit(i: int, floor: int) -> tuple[int, tuple[int, int, int]] | None:
        """Cut j >= floor of the longest fitting window from starts[i], with that window."""
        hi = max(floor, bisect_right(cum, cum[i] + size) - 1)  # in-context count <= size
        while hi >= floor:
            lowest = max(floor, i + max(1, (hi - i) // 2))
            j = hi if hi == n else next(
                (k for k in range(hi, lowest - 1, -1) if is_word_start(text, starts[k])), hi)
            ws, we = trim_span(text, start if i == 0 else starts[i], end if j == n else starts[j])
            tokens = counter.count(text[ws:we])
            if tokens <= size:
                return j, (ws, we, tokens)
            hi = j - 1  # context made the substring longer: retry, re-snapping below this cut
        return None

    windows: list[tuple[int, int, int]] = []
    i = prev_j = 0
    while i < n:
        found = fit(i, max(i, prev_j) + 1)  # every window ends past the previous cut
        if found is None:
            if i >= prev_j:
                raise ValueError(f"the tokens starting at offset {starts[i]} alone exceed "
                                 f"size={size}; use a larger window")
            i = prev_j  # the overlap leaves no room for a window past the previous cut
            continue
        prev_j, window = found
        windows.append(window)
        if prev_j == n:
            break
        k = max(i + 1, bisect_left(cum, cum[prev_j] - overlap))  # <= overlap tokens to the cut
        i = next((m for m in range(k, prev_j + 1) if is_word_start(text, starts[m])), k)
    return windows
