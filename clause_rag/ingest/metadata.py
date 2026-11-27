"""Attach CUAD metadata to chunks by character-span overlap."""

from clause_rag.schemas import Annotation, Chunk


def _overlaps(chunk: Chunk, a_start: int, a_end: int) -> bool:
    return max(chunk.start_char, a_start) < min(chunk.end_char, a_end)


def tag_chunks(chunks: list[Chunk], annotations: list[Annotation]) -> list[Chunk]:
    for chunk in chunks:
        cats: set[str] = set()
        contains = False
        for ann in annotations:
            for ans in ann.answers:
                start = ans.get("answer_start", -1)
                atext = ans.get("text", "")
                if start < 0 or not atext:
                    continue
                if _overlaps(chunk, start, start + len(atext)):
                    contains = True
                    if ann.category:
                        cats.add(ann.category)
        chunk.contains_answer = contains
        chunk.clause_categories = sorted(cats)
    return chunks


def ground_truth(chunks: list[Chunk],
                 annotations: list[Annotation]) -> dict[str, set[str]]:
    """annotation id -> set of chunk_ids covering its gold answer span(s)."""
    truth: dict[str, set[str]] = {}
    for ann in annotations:
        hit: set[str] = set()
        for ans in ann.answers:
            start = ans.get("answer_start", -1)
            atext = ans.get("text", "")
            if start < 0 or not atext:
                continue
            for chunk in chunks:
                if _overlaps(chunk, start, start + len(atext)):
                    hit.add(chunk.chunk_id)
        if hit:
            truth[ann.id] = hit
    return truth


def gold_chunk_ids(chunks: list[Chunk], annotations: list[Annotation]) -> set[str]:
    """Union of all gold chunk ids for the given annotations."""
    truth = ground_truth(chunks, annotations)
    return set().union(*truth.values()) if truth else set()
