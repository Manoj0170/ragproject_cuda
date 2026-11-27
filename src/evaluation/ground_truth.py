"""Ground truth for evaluation: benchmark queries and chunk relevance (spec section 7).

Evaluation side only. CUAD annotations are mapped onto chunk ids purely through their
NORMALIZED offsets so retrieval can be scored; nothing produced here is ever passed to
indexing, retrieval, reranking or generation.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from src.data.annotation_loader import extract_category
from src.data.schemas import (
    AnnotationRecord,
    BenchmarkQuery,
    Chunk,
    ChunkingStrategy,
    ChunkRelevance,
    ContractDocument,
    Split,
)
from src.evaluation.question_templates import natural_question


def is_aligned(annotation: AnnotationRecord) -> bool:
    """True if the span aligned to the raw text and maps to a non-empty normalized span."""
    return annotation.alignment_ok and annotation.normalized_end > annotation.normalized_start


def _category(question: str) -> str:
    """CUAD category of a question (same rule as the annotation loader); never empty."""
    category = extract_category(question)
    if not category:
        raise ValueError(f"cannot extract CUAD category from question: {question!r}")
    return category


def _split_for(doc: ContractDocument, splits: Mapping[str, Split]) -> Split:
    """Split of a document; `splits` may be keyed by CUAD title or by document_id."""
    if doc.title in splits:
        return splits[doc.title]
    if doc.document_id in splits:
        return splits[doc.document_id]
    raise KeyError(f"no split assigned to document {doc.title!r} ({doc.document_id})")


def build_queries(cuad_entries: Iterable[dict],
                  documents_by_title: Mapping[str, ContractDocument],
                  annotations: Iterable[AnnotationRecord],
                  splits: Mapping[str, Split],
                  natural_templates: Mapping[str, str] | None = None) -> list[BenchmarkQuery]:
    """One BenchmarkQuery per CUAD qas id per loaded contract, in CUAD order.

    Entries whose title is not in `documents_by_title` (e.g. a `--limit` run) are skipped.
    A query is answerable iff it has at least one aligned annotation; `annotation_ids`
    lists every annotation (misaligned ones included, so relevance can count them) and
    `answer_texts` holds the distinct normalized texts of the aligned ones.

    Raises ValueError if a qa's annotations do not match its CUAD answers (one annotation
    per answer, as `load_annotations` produces) or if `is_impossible` contradicts the
    answers, so incomplete annotations cannot silently make answerable questions unanswerable.
    """
    by_qa: dict[str, list[AnnotationRecord]] = defaultdict(list)
    for ann in annotations:
        by_qa[ann.qa_id].append(ann)

    queries: list[BenchmarkQuery] = []
    seen: set[str] = set()
    for entry in cuad_entries:
        doc = documents_by_title.get(entry["title"])
        if doc is None:
            continue
        split = _split_for(doc, splits)
        for qa in entry["paragraphs"][0]["qas"]:
            qa_id = qa["id"]
            if qa_id in seen:
                raise ValueError(f"duplicate CUAD qa id: {qa_id}")
            seen.add(qa_id)
            anns = by_qa.get(qa_id, [])
            foreign = [a.annotation_id for a in anns if a.document_id != doc.document_id]
            if foreign:
                raise ValueError(f"annotations {foreign} do not belong to {doc.document_id}")
            answers = qa.get("answers", [])
            if len(anns) != len(answers):
                raise ValueError(f"qa {qa_id}: CUAD lists {len(answers)} answers but "
                                 f"{len(anns)} annotations were given")
            if "is_impossible" in qa and qa["is_impossible"] == bool(answers):
                raise ValueError(f"qa {qa_id}: is_impossible={qa['is_impossible']} "
                                 f"contradicts its {len(answers)} answers")
            category = _category(qa["question"])
            template = (natural_templates or {}).get(category)
            aligned = [a for a in anns if is_aligned(a)]
            queries.append(BenchmarkQuery(
                query_id=qa_id,
                document_id=doc.document_id,
                display_name=doc.display_name,
                category=category,
                split=split,
                cuad_question=qa["question"],
                natural_question=template or natural_question(category),
                is_answerable=bool(aligned),
                annotation_ids=[a.annotation_id for a in anns],
                answer_texts=list(dict.fromkeys(a.normalized_answer_text for a in aligned)),
            ))
    return queries


def _overlaps(chunk: Chunk, start: int, end: int) -> bool:
    return max(chunk.start_char, start) < min(chunk.end_char, end)


def _contains(chunk: Chunk, start: int, end: int) -> bool:
    return start >= chunk.start_char and end <= chunk.end_char


def build_relevance(queries: Iterable[BenchmarkQuery],
                    annotations_by_id: Mapping[str, AnnotationRecord],
                    chunks_by_document: Mapping[str, list[Chunk]],
                    strategy: ChunkingStrategy) -> list[ChunkRelevance]:
    """Map each query's aligned annotation spans onto one chunking strategy's chunks.

    relevant_chunk_ids: chunks overlapping any span (max(cs, as) < min(ce, ae));
    span_containing_chunk_ids: chunks fully containing a span (as >= cs and ae <= ce);
    spans_split_across_chunks: some aligned span is contained by no single chunk;
    alignment_errors: annotations excluded because they are not aligned.
    Chunk ids are listed in the given (document) order. Chunks are never modified.
    """
    for document_id, chunks in chunks_by_document.items():
        wrong = {c.chunking_strategy for c in chunks} - {strategy}
        if wrong:
            raise ValueError(f"{document_id}: chunks of strategy {wrong}, expected {strategy}")

    relevance: list[ChunkRelevance] = []
    for query in queries:
        chunks = chunks_by_document[query.document_id]
        anns = [annotations_by_id[aid] for aid in query.annotation_ids]
        foreign = [a.annotation_id for a in anns if a.document_id != query.document_id]
        if foreign:
            raise ValueError(f"annotations {foreign} do not belong to {query.document_id}")
        spans = [(a.normalized_start, a.normalized_end) for a in anns if is_aligned(a)]
        relevance.append(ChunkRelevance(
            query_id=query.query_id,
            document_id=query.document_id,
            chunking_strategy=strategy,
            relevant_chunk_ids=[c.chunk_id for c in chunks
                                if any(_overlaps(c, s, e) for s, e in spans)],
            span_containing_chunk_ids=[c.chunk_id for c in chunks
                                       if any(_contains(c, s, e) for s, e in spans)],
            spans_split_across_chunks=any(not any(_contains(c, s, e) for c in chunks)
                                          for s, e in spans),
            alignment_errors=len(anns) - len(spans),
        ))
    return relevance
