"""CUAD answer spans -> AnnotationRecords with raw and normalized offsets (evaluation side).

Annotations are ground truth: they are realigned (with an explicit note) and mapped onto
normalized text, never rewritten, and never passed to retrieval or generation.
"""
from __future__ import annotations

import re

from src.data.normalizer import NormalizationResult
from src.data.offset_mapper import map_span
from src.data.schemas import AnnotationRecord, ContractDocument

REALIGN_WINDOW = 500
_CATEGORY_RE = re.compile(r'related to "([^"]+)"')


def extract_category(question: str) -> str:
    """Category inside the first `related to "..."` of a CUAD question ("" if absent)."""
    match = _CATEGORY_RE.search(question)
    return match.group(1).strip() if match else ""


def _nearest_occurrence(haystack: str, needle: str, target: int, lo: int, hi: int) -> int | None:
    """Start of the occurrence of `needle` within haystack[lo:hi] closest to `target`."""
    best: int | None = None
    pos = haystack.find(needle, lo, hi)
    while pos != -1:
        if best is None or abs(pos - target) < abs(best - target):
            best = pos
        pos = haystack.find(needle, pos + 1, hi)
    return best


def _align(raw_text: str, answer: str, start: int) -> tuple[int, bool, str | None]:
    """Return (start, alignment_ok, alignment_note) for one annotated answer."""
    if start >= 0 and raw_text[start:start + len(answer)] == answer:
        return start, True, None
    if answer:
        lo = max(0, start - REALIGN_WINDOW)
        hi = min(len(raw_text), max(start, 0) + len(answer) + REALIGN_WINDOW)
        for scope, (a, b) in (("local", (lo, hi)), ("global", (0, len(raw_text)))):
            found = _nearest_occurrence(raw_text, answer, start, a, b)
            if found is not None:
                return found, True, f"realigned: answer_start {start} -> {found} ({scope} search)"
    return start, False, f"unaligned: answer text not found; kept answer_start {start}"


def load_annotations(cuad_entries: list[dict],
                     documents_by_title: dict[str, ContractDocument],
                     norm_results: dict[str, NormalizationResult]) -> list[AnnotationRecord]:
    """One record per answer span of every entry whose title is in `documents_by_title`."""
    records: list[AnnotationRecord] = []
    for entry in cuad_entries:
        doc = documents_by_title.get(entry["title"])
        if doc is None:
            continue
        result = norm_results[entry["title"]]
        paragraph = entry["paragraphs"][0]
        if paragraph["context"] != doc.raw_text or result.text != doc.normalized_text:
            raise ValueError(f"document/normalization mismatch for {entry['title']!r}")
        for qa in paragraph["qas"]:
            category = extract_category(qa["question"])
            for index, answer in enumerate(qa.get("answers", [])):
                text = answer["text"]
                start, ok, note = _align(doc.raw_text, text, answer["answer_start"])
                end = start + len(text)
                ns, ne = map_span(result, max(start, 0), max(end, 0))
                records.append(AnnotationRecord(
                    annotation_id=f"{qa['id']}__{index}",
                    qa_id=qa["id"],
                    document_id=doc.document_id,
                    category=category,
                    question=qa["question"],
                    answer_text=text,
                    original_start=start,
                    original_end=end,
                    normalized_start=ns,
                    normalized_end=ne,
                    normalized_answer_text=doc.normalized_text[ns:ne],
                    alignment_ok=ok,
                    alignment_note=note,
                ))
    return records
