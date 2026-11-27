"""Clause-aware chunking with exact character-offset preservation."""
import re

from clause_rag.config import settings
from clause_rag.schemas import Chunk

CLAUSE_BOUNDARY = re.compile(
    r"""
    (?:^|\n)[ \t]*
    (?:
        \d+(?:\.\d+)*\.?[ \t]+
      | \([a-zA-Z]\)[ \t]+
      | \([ivxlcdm]+\)[ \t]+
      | \([IVXLCDM]+\)[ \t]+
      | (?:ARTICLE|Article)[ \t]+[0-9IVXLCDM]+
      | (?:SECTION|Section)[ \t]+[0-9IVXLCDM]+
    )
    """,
    re.VERBOSE,
)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

HEADING_PATTERNS = [
    re.compile(r"^(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{0,80})"),
    re.compile(r"^(\((?:[a-zA-Z]|[ivxlcdmIVXLCDM]+)\)\s+[^\n]{0,80})"),
    re.compile(r"^((?:ARTICLE|Article|SECTION|Section)\s+[0-9IVXLCDM]+[^\n]{0,80})"),
    re.compile(r"^([A-Z][A-Z \t]{3,60})$"),
]


class ClauseChunker:
    def __init__(self, target: int = settings.CHUNK_TARGET,
                 overlap: int = settings.CHUNK_OVERLAP,
                 min_size: int = settings.CHUNK_MIN,
                 max_size: int = settings.CLAUSE_MAX):
        self.target = target
        self.overlap = overlap
        self.min_size = min_size
        self.max_size = max_size

    def _clause_spans(self, text: str) -> list[tuple[int, int]]:
        cuts = []
        for m in CLAUSE_BOUNDARY.finditer(text):
            pos = m.start()
            while pos < len(text) and text[pos] in "\r\n":
                pos += 1
            cuts.append(pos)
        cuts = sorted({0, *cuts, len(text)})
        return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)
                if cuts[i + 1] > cuts[i]]

    @staticmethod
    def _trim(text: str, start: int, end: int) -> tuple[str, int, int] | None:
        raw = text[start:end]
        lstripped = raw.lstrip()
        lead = len(raw) - len(lstripped)
        content = lstripped.rstrip()
        if not content:
            return None
        s = start + lead
        return content, s, s + len(content)

    def _heading(self, text: str, start: int) -> str | None:
        line_end = text.find("\n", start)
        if line_end == -1:
            line_end = min(len(text), start + 120)
        line = text[start:line_end].strip()[:120]
        for pat in HEADING_PATTERNS:
            m = pat.match(line)
            if m:
                return m.group(1).strip()
        return None

    def _split_large(self, text: str, start: int, end: int) -> list[tuple[int, int]]:
        clause = text[start:end]
        starts = [0] + [m.end() for m in SENTENCE_BOUNDARY.finditer(clause)] + [len(clause)]
        spans: list[tuple[int, int]] = []
        seg_start = 0
        for i in range(1, len(starts)):
            seg_end = starts[i]
            if seg_end - seg_start >= self.target or i == len(starts) - 1:
                spans.append((start + seg_start, start + seg_end))
                overlap_target = max(0, seg_end - self.overlap)
                new_start = seg_start
                for cand in starts:
                    if cand <= overlap_target:
                        new_start = cand
                    else:
                        break
                seg_start = new_start if new_start > seg_start else seg_end
                if seg_start >= len(clause):
                    break
        return spans or [(start, end)]

    def chunk(self, text: str, contract_id: str, contract_name: str) -> list[Chunk]:
        trimmed = [r for r in (self._trim(text, s, e)
                               for s, e in self._clause_spans(text)) if r]

        merged: list[tuple[int, int]] = []
        pending: int | None = None
        for _c, cs, ce in trimmed:
            if pending is None:
                pending = cs
            if ce - pending < self.min_size:
                continue
            merged.append((pending, ce))
            pending = None
        if pending is not None and trimmed:
            last_end = trimmed[-1][2]
            if merged and last_end - pending < self.min_size:
                merged[-1] = (merged[-1][0], last_end)
            else:
                merged.append((pending, last_end))

        chunks: list[Chunk] = []
        idx = 0
        for s, e in merged:
            spans = self._split_large(text, s, e) if (e - s) > self.max_size else [(s, e)]
            for ss, se in spans:
                t = self._trim(text, ss, se)
                if not t:
                    continue
                content, true_s, true_e = t
                chunks.append(Chunk(
                    contract_id=contract_id, contract_name=contract_name,
                    chunk_id=f"{contract_id}::c{idx:04d}", text=content,
                    start_char=true_s, end_char=true_e,
                    section_heading=self._heading(text, true_s),
                ))
                idx += 1
        return chunks
