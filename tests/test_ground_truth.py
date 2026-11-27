"""Tests for src/evaluation/ground_truth.py (synthetic data, no models)."""
from __future__ import annotations

import copy
import json
from collections.abc import Sequence

import pytest

from src.config import resolve_path
from src.data.schemas import AnnotationRecord, Chunk, ContractDocument
from src.evaluation.ground_truth import build_queries, build_relevance, is_aligned
from src.evaluation.question_templates import NATURAL_QUESTIONS

TITLE = "ACME_01_01_2000-EX-10-SUPPLY AGREEMENT"
DOC_ID = "acme_supply"
TEXT = "x" * 200


def _question(category: str) -> str:
    return (f'Highlight the parts (if any) of this contract related to "{category}" that '
            "should be reviewed by a lawyer.")


def _doc(title: str = TITLE, document_id: str = DOC_ID) -> ContractDocument:
    return ContractDocument(document_id=document_id, title=title, display_name="ACME Supply",
                            raw_text=TEXT, normalized_text=TEXT)


def _ann(qa_id: str, index: int, start: int, end: int, *, ok: bool = True,
         category: str = "Governing Law", text: str | None = None,
         original: tuple[int, int] | None = None, document_id: str = DOC_ID) -> AnnotationRecord:
    os_, oe = original or (start, end)
    return AnnotationRecord(
        annotation_id=f"{qa_id}__{index}", qa_id=qa_id, document_id=document_id,
        category=category, question=_question(category), answer_text=text or TEXT[start:end],
        original_start=os_, original_end=oe, normalized_start=start, normalized_end=end,
        normalized_answer_text=text or TEXT[start:end], alignment_ok=ok,
    )


def _chunk(index: int, start: int, end: int, strategy: str = "clause",
           document_id: str = DOC_ID) -> Chunk:
    return Chunk(chunk_id=f"{document_id}_chunk_{index:04d}", document_id=document_id,
                 display_name="ACME Supply", chunk_index=index, text=TEXT[start:end],
                 start_char=start, end_char=end, token_count=1, chunking_strategy=strategy)


def _entry(title: str, categories: list[str],
           annotations: Sequence[AnnotationRecord] = ()) -> dict:
    """CUAD entry whose qas carry one answer per given annotation of that qa id."""
    qas = []
    for category in categories:
        qa_id = f"{title}__{category}"
        answers = [{"text": a.answer_text, "answer_start": a.original_start}
                   for a in annotations if a.qa_id == qa_id]
        qas.append({"id": qa_id, "question": _question(category), "answers": answers,
                    "is_impossible": not answers})
    return {"title": title, "paragraphs": [{"context": TEXT, "qas": qas}]}


# --------------------------------------------------------------------------- #
# build_queries
# --------------------------------------------------------------------------- #

CATEGORIES = ["Governing Law", "Parties", "Cap On Liability"]
GOV, PARTIES, CAP = (f"{TITLE}__{c}" for c in CATEGORIES)
ANNOTATIONS = [
    _ann(GOV, 0, 10, 20, text="New York"),
    _ann(GOV, 1, 30, 40, text="New York"),              # duplicate normalized text
    _ann(GOV, 2, 50, 60, ok=False, text="lost"),
    _ann(CAP, 0, 5, 9, ok=False, category="Cap On Liability"),
]


def _queries(**kwargs):
    """build_queries on TITLE (+ an unloaded entry); CUAD answers follow `annotations`."""
    annotations = kwargs.get("annotations", ANNOTATIONS)
    entries = [_entry(TITLE, CATEGORIES, annotations),
               _entry("NOT_LOADED-EX-10", ["Governing Law"])]
    args = {"cuad_entries": entries, "documents_by_title": {TITLE: _doc()},
            "annotations": annotations, "splits": {TITLE: "dev"},
            "natural_templates": NATURAL_QUESTIONS}
    args.update(kwargs)
    return build_queries(**args)


def test_build_queries_one_per_qa_of_loaded_contracts():
    queries = _queries()
    assert [q.query_id for q in queries] == [GOV, PARTIES, CAP]
    assert all(q.document_id == DOC_ID and q.display_name == "ACME Supply" for q in queries)
    assert all(q.split == "dev" for q in queries)


def test_build_queries_answerability_and_answer_texts():
    gov, parties, cap = _queries()
    assert gov.is_answerable
    assert gov.annotation_ids == [f"{GOV}__0", f"{GOV}__1", f"{GOV}__2"]
    assert gov.answer_texts == ["New York"]             # aligned only, deduplicated
    assert gov.category == "Governing Law"
    assert gov.cuad_question == _question("Governing Law")
    assert gov.natural_question == NATURAL_QUESTIONS["Governing Law"]

    assert not parties.is_answerable                     # unanswerable: no annotations
    assert parties.annotation_ids == [] and parties.answer_texts == []
    assert parties.category == "Parties"                 # parsed from the question

    assert not cap.is_answerable                         # only a misaligned annotation
    assert cap.annotation_ids == [f"{CAP}__0"] and cap.answer_texts == []


def test_build_queries_templates_and_fallback():
    gov, parties, _ = _queries(natural_templates={"Governing Law": "Which law applies?"})
    assert gov.natural_question == "Which law applies?"
    assert parties.natural_question == NATURAL_QUESTIONS["Parties"]


def test_build_queries_split_keyed_by_document_id():
    assert {q.split for q in _queries(splits={DOC_ID: "test"})} == {"test"}


def test_build_queries_missing_split_raises():
    with pytest.raises(KeyError):
        _queries(splits={})


def test_build_queries_rejects_annotation_of_other_document():
    foreign = _ann(GOV, 0, 10, 20).model_copy(update={"document_id": "other"})
    with pytest.raises(ValueError):
        _queries(annotations=[foreign])


def test_build_queries_rejects_annotations_missing_for_cuad_answers():
    entries = [_entry(TITLE, CATEGORIES, ANNOTATIONS)]
    with pytest.raises(ValueError, match="annotations"):
        _queries(cuad_entries=entries, annotations=[])
    with pytest.raises(ValueError, match="annotations"):
        _queries(cuad_entries=entries, annotations=ANNOTATIONS[:2])


def test_build_queries_rejects_annotations_without_cuad_answers():
    with pytest.raises(ValueError, match="annotations"):
        _queries(cuad_entries=[_entry(TITLE, CATEGORIES)], annotations=ANNOTATIONS)


def test_build_queries_rejects_is_impossible_contradicting_answers():
    entry = _entry(TITLE, CATEGORIES, ANNOTATIONS)
    entry["paragraphs"][0]["qas"][0]["is_impossible"] = True        # GOV has answers
    with pytest.raises(ValueError, match="is_impossible"):
        _queries(cuad_entries=[entry])


def test_build_queries_question_without_category_raises():
    entry = _entry(TITLE, ["Parties"])
    entry["paragraphs"][0]["qas"][0]["question"] = "What is this?"
    with pytest.raises(ValueError):
        _queries(cuad_entries=[entry], annotations=[])


def test_is_aligned_requires_ok_and_non_empty_span():
    assert is_aligned(_ann("q", 0, 10, 20))
    assert not is_aligned(_ann("q", 0, 10, 20, ok=False))
    assert not is_aligned(_ann("q", 0, 10, 10, text="x"))


def test_build_queries_on_real_cuad_entry():
    path = resolve_path("data/raw/CUAD_v1/CUAD_v1.json")
    if not path.exists():
        pytest.skip("CUAD_v1.json not available")
    with open(path, encoding="utf-8") as f:
        entry = json.load(f)["data"][0]
    context = entry["paragraphs"][0]["context"]
    doc = ContractDocument(document_id="real", title=entry["title"], display_name="Real",
                           raw_text=context, normalized_text=context)
    annotations = [
        AnnotationRecord(
            annotation_id=f"{qa['id']}__{i}", qa_id=qa["id"], document_id="real",
            category=qa["id"].split("__")[-1], question=qa["question"], answer_text=a["text"],
            original_start=a["answer_start"], original_end=a["answer_start"] + len(a["text"]),
            normalized_start=a["answer_start"],
            normalized_end=a["answer_start"] + len(a["text"]), normalized_answer_text=a["text"])
        for qa in entry["paragraphs"][0]["qas"] for i, a in enumerate(qa["answers"])
    ]
    queries = build_queries([entry], {entry["title"]: doc}, annotations,
                            {entry["title"]: "train"}, NATURAL_QUESTIONS)
    qas = entry["paragraphs"][0]["qas"]
    assert len(queries) == len(qas) == 41
    assert [q.is_answerable for q in queries] == [not qa["is_impossible"] for qa in qas]
    assert {q.category for q in queries} == set(NATURAL_QUESTIONS)
    with pytest.raises(ValueError):                     # annotations not passed in
        build_queries([entry], {entry["title"]: doc}, [], {entry["title"]: "train"})


# --------------------------------------------------------------------------- #
# build_relevance
# --------------------------------------------------------------------------- #

def _relevance(annotations, chunks, strategy="clause"):
    queries = _queries(annotations=annotations)
    by_id = {a.annotation_id: a for a in annotations}
    rel = build_relevance(queries, by_id, {DOC_ID: chunks}, strategy)
    return {r.query_id: r for r in rel}


ADJACENT = [_chunk(0, 0, 50), _chunk(1, 50, 100), _chunk(2, 100, 200)]
CHUNK_IDS = [c.chunk_id for c in ADJACENT]


def test_contained_span():
    rel = _relevance([_ann(GOV, 0, 10, 20)], ADJACENT)[GOV]
    assert rel.relevant_chunk_ids == [CHUNK_IDS[0]]
    assert rel.span_containing_chunk_ids == [CHUNK_IDS[0]]
    assert not rel.spans_split_across_chunks
    assert rel.alignment_errors == 0
    assert rel.chunking_strategy == "clause" and rel.document_id == DOC_ID


def test_span_split_across_two_chunks():
    rel = _relevance([_ann(GOV, 0, 45, 60)], ADJACENT)[GOV]
    assert rel.relevant_chunk_ids == CHUNK_IDS[:2]
    assert rel.span_containing_chunk_ids == []
    assert rel.spans_split_across_chunks


def test_overlap_but_not_contained_with_overlapping_chunks():
    chunks = [_chunk(0, 0, 50), _chunk(1, 40, 100)]
    rel = _relevance([_ann(GOV, 0, 45, 60)], chunks)[GOV]
    assert rel.relevant_chunk_ids == [chunks[0].chunk_id, chunks[1].chunk_id]
    assert rel.span_containing_chunk_ids == [chunks[1].chunk_id]   # chunk 0 only overlaps
    assert not rel.spans_split_across_chunks


def test_half_open_boundaries():
    rel = _relevance([_ann(GOV, 0, 50, 60)], ADJACENT)[GOV]
    assert rel.relevant_chunk_ids == [CHUNK_IDS[1]]              # touching chunk 0 is not overlap
    assert rel.span_containing_chunk_ids == [CHUNK_IDS[1]]
    exact = _relevance([_ann(GOV, 0, 0, 50)], ADJACENT)[GOV]
    assert exact.span_containing_chunk_ids == [CHUNK_IDS[0]]


def test_one_split_span_among_contained_spans_marks_split():
    rel = _relevance([_ann(GOV, 0, 10, 20), _ann(GOV, 1, 95, 110)], ADJACENT)[GOV]
    assert rel.relevant_chunk_ids == CHUNK_IDS
    assert rel.span_containing_chunk_ids == [CHUNK_IDS[0]]
    assert rel.spans_split_across_chunks


def test_misaligned_annotation_is_counted_not_scored():
    anns = [_ann(GOV, 0, 10, 20), _ann(GOV, 1, 120, 130, ok=False),
            _ann(CAP, 0, 60, 70, ok=False, category="Cap On Liability")]
    rel = _relevance(anns, ADJACENT)
    assert rel[GOV].relevant_chunk_ids == [CHUNK_IDS[0]]
    assert rel[GOV].alignment_errors == 1
    assert rel[CAP].relevant_chunk_ids == [] and rel[CAP].span_containing_chunk_ids == []
    assert not rel[CAP].spans_split_across_chunks
    assert rel[CAP].alignment_errors == 1


def test_zero_length_aligned_span_is_an_alignment_error():
    anns = [_ann(GOV, 0, 10, 20), _ann(GOV, 1, 60, 60, text="x")]   # alignment_ok, empty span
    rel = _relevance(anns, ADJACENT)[GOV]
    assert rel.relevant_chunk_ids == [CHUNK_IDS[0]]
    assert rel.span_containing_chunk_ids == [CHUNK_IDS[0]]
    assert not rel.spans_split_across_chunks
    assert rel.alignment_errors == 1


def test_relevance_only_uses_chunks_of_the_query_document():
    other_title, other_id = "OTHER_02_02_2002-EX-10-LICENSE AGREEMENT", "other_license"
    other_gov = f"{other_title}__Governing Law"
    anns = [_ann(GOV, 0, 10, 20), _ann(other_gov, 0, 120, 130, document_id=other_id)]
    entries = [_entry(TITLE, ["Governing Law"], anns), _entry(other_title, ["Governing Law"], anns)]
    queries = build_queries(entries, {TITLE: _doc(), other_title: _doc(other_title, other_id)},
                            anns, {TITLE: "dev", other_title: "dev"})
    other_chunks = [_chunk(c.chunk_index, c.start_char, c.end_char, document_id=other_id)
                    for c in ADJACENT]                  # same offsets as this document's chunks
    rel = {r.query_id: r for r in build_relevance(
        queries, {a.annotation_id: a for a in anns},
        {DOC_ID: ADJACENT, other_id: other_chunks}, "clause")}
    assert rel[GOV].relevant_chunk_ids == [CHUNK_IDS[0]]
    assert rel[GOV].span_containing_chunk_ids == [CHUNK_IDS[0]]
    assert rel[other_gov].document_id == other_id
    assert rel[other_gov].relevant_chunk_ids == [other_chunks[2].chunk_id]
    assert rel[other_gov].span_containing_chunk_ids == [other_chunks[2].chunk_id]


def test_build_relevance_rejects_annotation_of_other_document():
    ann = _ann(GOV, 0, 10, 20)
    queries = _queries(annotations=[ann])
    foreign = {ann.annotation_id: ann.model_copy(update={"document_id": "other"})}
    with pytest.raises(ValueError, match="do not belong"):
        build_relevance(queries, foreign, {DOC_ID: ADJACENT}, "clause")


def test_unanswerable_query_has_empty_relevance():
    rel = _relevance([_ann(GOV, 0, 10, 20)], ADJACENT)[PARTIES]
    assert rel.relevant_chunk_ids == [] and rel.span_containing_chunk_ids == []
    assert not rel.spans_split_across_chunks and rel.alignment_errors == 0


def test_relevance_uses_normalized_offsets_only():
    ann = _ann(GOV, 0, 110, 120, original=(10, 20))
    rel = _relevance([ann], ADJACENT)[GOV]
    assert rel.relevant_chunk_ids == [CHUNK_IDS[2]]


def test_chunks_are_not_mutated():
    chunks = [_chunk(0, 0, 50), _chunk(1, 50, 100)]
    before = copy.deepcopy([c.model_dump() for c in chunks])
    _relevance([_ann(GOV, 0, 45, 60)], chunks)
    assert [c.model_dump() for c in chunks] == before


