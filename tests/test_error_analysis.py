"""Tests for src/evaluation/error_analysis.py (synthetic per-query records)."""
from __future__ import annotations

import pytest

import src.evaluation.error_analysis as ea
from src.evaluation.error_analysis import analyze, classify

GOLD = "d1_chunk_0003"


def _record(**overrides) -> dict:
    """A hybrid + reranker record whose final top-5 contains the gold chunk at rank 1."""
    record = {
        "query_id": "q1", "document_id": "d1", "category": "Governing Law",
        "question": "Which law governs? (Contract: D1)", "mode": "hybrid", "reranked": True,
        "scope": "global",
        "retrieved_chunk_ids": [GOLD, "d1_chunk_0001", "d2_chunk_0001", "d2_chunk_0002",
                                "d3_chunk_0001", "d3_chunk_0002"],
        "retrieved_document_ids": ["d1", "d1", "d2", "d2", "d3", "d3"],
        "dense_ids": [GOLD, "d1_chunk_0001"], "sparse_ids": ["d1_chunk_0001", GOLD],
        "rrf_ids": [GOLD, "d1_chunk_0001"], "reranked_ids": [GOLD, "d1_chunk_0001"],
        "relevant_chunk_ids": [GOLD], "span_containing_chunk_ids": [GOLD],
        "spans_split_across_chunks": False, "alignment_errors": 0,
        "latency_ms": {"total": 12.0},
    }
    record.update(overrides)
    return record


def _miss(**overrides) -> dict:
    """Same record, but gold absent from every stage and d1 still in the top-5 documents."""
    base = {
        "retrieved_chunk_ids": ["d1_chunk_0001", "d2_chunk_0001", "d2_chunk_0002",
                                "d3_chunk_0001", "d3_chunk_0002"],
        "retrieved_document_ids": ["d1", "d2", "d2", "d3", "d3"],
        "dense_ids": ["d1_chunk_0001"], "sparse_ids": ["d2_chunk_0001"],
        "rrf_ids": ["d1_chunk_0001", "d2_chunk_0001"], "reranked_ids": ["d1_chunk_0001"],
    }
    base.update(overrides)
    return _record(**base)


OTHER_DOCS = {
    "retrieved_chunk_ids": ["d2_chunk_0001", "d2_chunk_0002", "d3_chunk_0001"],
    "retrieved_document_ids": ["d2", "d2", "d3"],
}


def test_error_types_match_spec():
    assert ea.ERROR_TYPES == [
        "WRONG_DOCUMENT", "RIGHT_DOCUMENT_WRONG_CLAUSE", "ANSWER_SPAN_SPLIT_ACROSS_CHUNKS",
        "DENSE_MISS", "SPARSE_MISS", "RRF_ORDERING_ERROR", "RERANKER_ERROR",
        "GENERATOR_HALLUCINATION", "GENERATOR_INCOMPLETE", "ANNOTATION_ALIGNMENT_ERROR",
    ]


def test_clean_hit_has_no_error():
    assert classify(_record()) == {"primary": None, "flags": []}


# ---- one test per primary type ------------------------------------------- #

def test_annotation_alignment_error():
    result = classify(_record(relevant_chunk_ids=[], span_containing_chunk_ids=[],
                              alignment_errors=2))
    assert result == {"primary": ea.ANNOTATION_ALIGNMENT_ERROR, "flags": []}


def test_answer_span_split_across_chunks():
    result = classify(_miss(spans_split_across_chunks=True, span_containing_chunk_ids=[]))
    assert result["primary"] == ea.ANSWER_SPAN_SPLIT_ACROSS_CHUNKS
    assert ea.RIGHT_DOCUMENT_WRONG_CLAUSE in result["flags"]


def test_wrong_document():
    result = classify(_miss(**OTHER_DOCS))
    assert result["primary"] == ea.WRONG_DOCUMENT
    assert ea.RIGHT_DOCUMENT_WRONG_CLAUSE not in result["flags"]


def test_reranker_error():
    result = classify(_miss(rrf_ids=["d1_chunk_0001", GOLD], dense_ids=[GOLD]))
    assert result["primary"] == ea.RERANKER_ERROR
    assert result["flags"] == [ea.RIGHT_DOCUMENT_WRONG_CLAUSE, ea.SPARSE_MISS]


def test_reranker_error_single_leg_mode_uses_leg_candidates():
    result = classify(_miss(mode="dense", dense_ids=["d1_chunk_0001", GOLD], sparse_ids=[],
                            rrf_ids=[]))
    assert result["primary"] == ea.RERANKER_ERROR
    assert ea.SPARSE_MISS not in result["flags"]          # sparse leg did not run
    assert ea.RRF_ORDERING_ERROR not in result["flags"]   # no fusion in dense mode


def test_fused_top_k_bounds_reranker_pool_in_single_leg_mode():
    dense = [f"d2_chunk_{i:04d}" for i in range(30)]
    dense[25] = GOLD                                      # leg rank 26, never reranked at 20
    record = _miss(mode="dense", dense_ids=dense, sparse_ids=[], rrf_ids=[])
    assert classify(record)["primary"] == ea.RERANKER_ERROR          # stored list = the pool
    assert classify(record, fused_top_k=20) == {
        "primary": ea.RIGHT_DOCUMENT_WRONG_CLAUSE, "flags": []}
    assert classify(record, fused_top_k=26)["primary"] == ea.RERANKER_ERROR


def test_fused_top_k_bounds_reranker_pool_in_hybrid_mode():
    rrf = [f"d2_chunk_{i:04d}" for i in range(20)] + [GOLD]          # gold at fused rank 21
    record = _miss(rrf_ids=rrf, dense_ids=rrf)
    assert classify(record)["primary"] == ea.RERANKER_ERROR
    assert classify(record, fused_top_k=20)["primary"] == ea.RIGHT_DOCUMENT_WRONG_CLAUSE


def test_rrf_ordering_error_with_reranker():
    result = classify(_miss(dense_ids=["d1_chunk_0001", GOLD]))
    assert result["primary"] == ea.RRF_ORDERING_ERROR
    assert result["flags"] == [ea.RIGHT_DOCUMENT_WRONG_CLAUSE, ea.SPARSE_MISS]


def test_rrf_ordering_error_without_reranker_gold_ranked_below_k():
    rrf = ["d1_chunk_0001", "d2_chunk_0001", "d2_chunk_0002", "d3_chunk_0001",
           "d3_chunk_0002", GOLD]
    result = classify(_miss(reranked=False, reranked_ids=[], rrf_ids=rrf,
                            sparse_ids=[GOLD], retrieved_chunk_ids=rrf,
                            retrieved_document_ids=["d1", "d2", "d2", "d3", "d3", "d1"]))
    assert result["primary"] == ea.RRF_ORDERING_ERROR
    assert ea.RERANKER_ERROR not in result["flags"]
    assert ea.DENSE_MISS in result["flags"]


def test_rrf_not_blamed_when_fusion_keeps_leg_rank_without_reranker():
    shared = [f"d1_chunk_{i:04d}" for i in range(10, 16)]            # top 6 of both legs
    dense, sparse = shared + [GOLD], shared + ["d2_chunk_0001"]
    rrf = shared + [GOLD, "d2_chunk_0001"]               # what RRF yields: gold rank 7 = dense
    record = _miss(reranked=False, reranked_ids=[], dense_ids=dense, sparse_ids=sparse,
                   rrf_ids=rrf, retrieved_chunk_ids=rrf,
                   retrieved_document_ids=["d1"] * 7 + ["d2"])
    assert classify(record, k=5) == {"primary": ea.RIGHT_DOCUMENT_WRONG_CLAUSE,
                                     "flags": [ea.SPARSE_MISS]}
    assert classify(record, k=6)["primary"] == ea.RIGHT_DOCUMENT_WRONG_CLAUSE
    demoted = dict(record, dense_ids=[GOLD] + shared)    # dense rank 1, fused rank 7
    assert classify(demoted, k=5)["primary"] == ea.RRF_ORDERING_ERROR


def test_fused_top_k_bounds_leg_candidates_for_rrf_error_with_reranker():
    dense = [f"d1_chunk_{i:04d}" for i in range(10, 15)] + [GOLD]    # gold at dense rank 6
    record = _miss(dense_ids=dense, rrf_ids=dense[:5] + ["d2_chunk_0001"])
    assert classify(record)["primary"] == ea.RRF_ORDERING_ERROR      # whole leg lists
    assert classify(record, fused_top_k=5)["primary"] == ea.RIGHT_DOCUMENT_WRONG_CLAUSE
    assert classify(record, fused_top_k=6)["primary"] == ea.RRF_ORDERING_ERROR


def test_right_document_wrong_clause():
    result = classify(_miss())
    assert result["primary"] == ea.RIGHT_DOCUMENT_WRONG_CLAUSE
    assert result["flags"] == [ea.DENSE_MISS, ea.SPARSE_MISS]


def test_generator_hallucination_low_faithfulness():
    result = classify(_record(faithfulness={"faithfulness": 2, "unsupported_claims": []},
                              correctness={"correctness": 4}))
    assert result == {"primary": ea.GENERATOR_HALLUCINATION, "flags": []}


def test_generator_hallucination_unsupported_claims():
    record = _record(faithfulness={"faithfulness": 4, "unsupported_claims": ["made up"]})
    assert classify(record)["primary"] == ea.GENERATOR_HALLUCINATION


def test_generator_incomplete():
    record = _record(faithfulness={"faithfulness": 4, "unsupported_claims": []},
                     correctness={"correctness": 2, "label": "partially_correct"})
    assert classify(record) == {"primary": ea.GENERATOR_INCOMPLETE, "flags": []}


def test_good_generation_is_not_an_error():
    record = _record(faithfulness={"faithfulness": 3, "unsupported_claims": []},
                     correctness={"correctness": 3})
    assert classify(record)["primary"] is None


def test_judge_failure_scores_none_are_not_errors():
    record = _record(faithfulness={"faithfulness": None, "error": "timeout"},
                     correctness={"correctness": None, "error": "timeout"})
    assert classify(record)["primary"] is None


def test_judge_output_shapes():
    nested = _record(judge={"faithfulness": {"faithfulness": 4, "unsupported_claims": []},
                            "correctness": {"correctness": 1}})
    flat = _record(judge_faithfulness=4, judge_correctness=0)
    scores = _record(faithfulness=1)
    assert classify(nested)["primary"] == ea.GENERATOR_INCOMPLETE
    assert classify(flat)["primary"] == ea.GENERATOR_INCOMPLETE
    assert classify(scores)["primary"] == ea.GENERATOR_HALLUCINATION


@pytest.mark.parametrize("judge", [True, "deepseek-chat", ["x"], None, {"model": "m"}])
def test_non_dict_or_unrelated_judge_field_is_ignored(judge):
    assert classify(_record(judge=judge)) == {"primary": None, "flags": []}
    assert classify(_record(judge=judge, faithfulness=1))["primary"] == ea.GENERATOR_HALLUCINATION


def test_flat_judge_dict_keeps_its_unsupported_claims():
    record = _record(judge={"correctness": 4, "label": "correct", "faithfulness": 4,
                            "unsupported_claims": ["invented clause"]})
    assert classify(record)["primary"] == ea.GENERATOR_HALLUCINATION
    sample = analyze([record])["samples"][ea.GENERATOR_HALLUCINATION][0]
    assert sample["faithfulness"] == 4 and sample["unsupported_claims"] == ["invented clause"]
    assert sample["correctness"] == 4


def test_judge_claims_come_from_the_score_container():
    nested_score = _record(judge={"faithfulness": 4}, unsupported_claims=["elsewhere"])
    assert classify(nested_score)["primary"] is None
    flat = _record(judge_faithfulness=4, unsupported_claims=["made up"])
    assert classify(flat)["primary"] == ea.GENERATOR_HALLUCINATION


def test_malformed_judge_values_are_not_errors():
    record = _record(faithfulness={"faithfulness": "2", "unsupported_claims": "none"},
                     correctness={"correctness": True})
    assert classify(record) == {"primary": None, "flags": []}


# ---- precedence conflicts ----------------------------------------------- #

def test_alignment_error_beats_wrong_document():
    result = classify(_miss(alignment_errors=1, **OTHER_DOCS))
    assert result["primary"] == ea.ANNOTATION_ALIGNMENT_ERROR
    assert ea.WRONG_DOCUMENT in result["flags"]


def test_alignment_error_beats_split():
    result = classify(_miss(alignment_errors=1, spans_split_across_chunks=True))
    assert result["primary"] == ea.ANNOTATION_ALIGNMENT_ERROR
    assert ea.ANSWER_SPAN_SPLIT_ACROSS_CHUNKS in result["flags"]


def test_split_beats_wrong_document():
    result = classify(_miss(spans_split_across_chunks=True, **OTHER_DOCS))
    assert result["primary"] == ea.ANSWER_SPAN_SPLIT_ACROSS_CHUNKS
    assert ea.WRONG_DOCUMENT in result["flags"]


def test_wrong_document_beats_reranker_error():
    result = classify(_miss(rrf_ids=[GOLD], **OTHER_DOCS))
    assert result["primary"] == ea.WRONG_DOCUMENT
    assert ea.RERANKER_ERROR in result["flags"]


def test_wrong_document_beats_rrf_ordering_error():
    result = classify(_miss(dense_ids=[GOLD], **OTHER_DOCS))
    assert result["primary"] == ea.WRONG_DOCUMENT
    assert ea.RRF_ORDERING_ERROR in result["flags"]


def test_split_ignored_when_retrieval_hit():
    result = classify(_record(spans_split_across_chunks=True))
    assert result == {"primary": None, "flags": []}


def test_hallucination_beats_incomplete():
    record = _record(faithfulness={"faithfulness": 1, "unsupported_claims": ["x"]},
                     correctness={"correctness": 0})
    result = classify(record)
    assert result["primary"] == ea.GENERATOR_HALLUCINATION
    assert ea.GENERATOR_INCOMPLETE not in result["flags"]


def test_generator_errors_only_when_retrieval_hit():
    record = _miss(faithfulness={"faithfulness": 0, "unsupported_claims": ["x"]},
                   correctness={"correctness": 0})
    result = classify(record)
    assert result["primary"] == ea.RIGHT_DOCUMENT_WRONG_CLAUSE
    assert not {ea.GENERATOR_HALLUCINATION, ea.GENERATOR_INCOMPLETE} & set(result["flags"])


def test_alignment_error_on_clean_hit_is_only_a_flag():
    record = _record(alignment_errors=1, dense_ids=[],
                     faithfulness={"faithfulness": 4, "unsupported_claims": []},
                     correctness={"correctness": 4})
    assert classify(record) == {"primary": None,
                                "flags": [ea.DENSE_MISS, ea.ANNOTATION_ALIGNMENT_ERROR]}
    report = analyze([record])
    assert report["n_without_error"] == 1 and report["counts"][ea.ANNOTATION_ALIGNMENT_ERROR] == 0
    assert report["flag_counts"][ea.ANNOTATION_ALIGNMENT_ERROR] == 1


def test_alignment_error_beats_generator_error_on_hit():
    record = _record(alignment_errors=1, faithfulness={"faithfulness": 0})
    result = classify(record)
    assert result["primary"] == ea.ANNOTATION_ALIGNMENT_ERROR
    assert result["flags"] == [ea.GENERATOR_HALLUCINATION]


# ---- flags, k, unanswerable ---------------------------------------------- #

def test_dense_and_sparse_miss_flags_on_hit():
    dense_miss = classify(_record(dense_ids=["d1_chunk_0001"]))
    sparse_miss = classify(_record(sparse_ids=[]))
    assert dense_miss == {"primary": None, "flags": [ea.DENSE_MISS]}
    assert sparse_miss == {"primary": None, "flags": [ea.SPARSE_MISS]}


def test_leg_flags_respect_mode():
    sparse_mode = _record(mode="sparse", dense_ids=[], rrf_ids=[])
    assert classify(sparse_mode) == {"primary": None, "flags": []}
    missing_lists = _record(mode="sparse", dense_ids=None, sparse_ids=None, rrf_ids=None)
    assert classify(missing_lists)["flags"] == [ea.SPARSE_MISS]


def test_k_controls_retrieval_hit():
    record = _record(retrieved_chunk_ids=["d1_chunk_0001", "d1_chunk_0002", "d1_chunk_0004",
                                          GOLD],
                     retrieved_document_ids=["d1"] * 4, rrf_ids=["d9_chunk_0001"],
                     reranked=False)
    assert classify(record, k=5)["primary"] is None
    assert classify(record, k=3)["primary"] == ea.RRF_ORDERING_ERROR


def test_gold_document_only_below_k_is_wrong_document():
    chunks = ["d2_chunk_0001", "d2_chunk_0002", "d3_chunk_0001", "d3_chunk_0002",
              "d4_chunk_0001", "d1_chunk_0001"]
    record = _miss(retrieved_chunk_ids=chunks,
                   retrieved_document_ids=["d2", "d2", "d3", "d3", "d4", "d1"])
    assert classify(record, k=5)["primary"] == ea.WRONG_DOCUMENT
    assert classify(record, k=6)["primary"] == ea.RIGHT_DOCUMENT_WRONG_CLAUSE


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": -1}, {"fused_top_k": 0}])
def test_invalid_depths_raise(kwargs):
    with pytest.raises(ValueError):
        classify(_record(), **kwargs)
    with pytest.raises(ValueError):
        analyze([], **kwargs)


def test_unanswerable_record_is_not_classified():
    record = _record(relevant_chunk_ids=[], span_containing_chunk_ids=[],
                     faithfulness={"faithfulness": 0}, **OTHER_DOCS)
    assert classify(record) == {"primary": None, "flags": []}


# ---- analyze --------------------------------------------------------------- #

def test_analyze_counts_rates_and_samples():
    records = [
        _record(query_id="ok"),
        _miss(query_id="clause1"),
        _miss(query_id="clause2", chunk_texts=["long text"]),
        _miss(query_id="wrongdoc", **OTHER_DOCS),
        _record(query_id="densemiss", dense_ids=[]),
    ]
    report = analyze(records, k=5, samples_per_type=1)
    assert report["k"] == 5 and report["n_queries"] == 5 and report["n_with_relevant"] == 5
    assert report["n_without_error"] == report["n_with_relevant_without_error"] == 2
    assert set(report["counts"]) == set(ea.ERROR_TYPES)
    assert report["counts"][ea.RIGHT_DOCUMENT_WRONG_CLAUSE] == 2
    assert report["counts"][ea.WRONG_DOCUMENT] == 1
    assert report["counts"][ea.DENSE_MISS] == 0                # flag-only type
    assert report["rates"][ea.RIGHT_DOCUMENT_WRONG_CLAUSE] == 0.4
    assert report["flag_counts"][ea.DENSE_MISS] == 4
    assert report["flag_counts"][ea.SPARSE_MISS] == 3
    assert report["flag_rates"][ea.DENSE_MISS] == 0.8

    samples = report["samples"]
    assert [s["query_id"] for s in samples[ea.RIGHT_DOCUMENT_WRONG_CLAUSE]] == ["clause1"]
    assert [s["query_id"] for s in samples[ea.DENSE_MISS]] == ["clause1"]
    assert samples[ea.RERANKER_ERROR] == []
    sample = samples[ea.WRONG_DOCUMENT][0]
    assert sample["primary"] == ea.WRONG_DOCUMENT
    assert sample["gold_ranks"] == {"dense": None, "sparse": None, "rrf": None,
                                    "reranked": None, "final": None}
    assert "dense_ids" not in sample and "latency_ms" not in sample
    assert sample["relevant_chunk_ids"] == [GOLD]


def test_analyze_rates_exclude_queries_without_relevant_chunks():
    empty = {"relevant_chunk_ids": [], "span_containing_chunk_ids": []}
    records = ([_record(query_id=f"u{i}", **empty, **OTHER_DOCS) for i in range(7)]
               + [_miss(query_id=f"m{i}", **OTHER_DOCS) for i in range(3)]
               + [_record(query_id="misaligned", alignment_errors=2, **empty)])
    report = analyze(records, fused_top_k=20)
    assert report["n_queries"] == 11 and report["n_with_relevant"] == 3
    assert report["fused_top_k"] == 20
    assert report["n_without_error"] == 7 and report["n_with_relevant_without_error"] == 0
    assert report["counts"][ea.WRONG_DOCUMENT] == 3
    assert report["rates"][ea.WRONG_DOCUMENT] == 1.0
    assert report["flag_rates"][ea.SPARSE_MISS] == 1.0
    assert report["rates"][ea.ANNOTATION_ALIGNMENT_ERROR] == 1 / 11
    assert report["rate_denominators"][ea.WRONG_DOCUMENT] == "n_with_relevant"
    assert report["rate_denominators"][ea.ANNOTATION_ALIGNMENT_ERROR] == "n_queries"


def test_analyze_prefers_primary_samples_and_trims():
    long_ids = [f"d1_chunk_{i:04d}" for i in range(10, 20)]
    records = [
        _record(query_id="flagged", sparse_ids=[]),                       # SPARSE_MISS flag
        _miss(query_id="primary_clause", retrieved_chunk_ids=long_ids,
              retrieved_document_ids=["d1"] * 10),
    ]
    report = analyze(records, k=3, samples_per_type=2)
    clause = report["samples"][ea.RIGHT_DOCUMENT_WRONG_CLAUSE][0]
    assert clause["retrieved_chunk_ids"] == long_ids[:3]
    assert clause["retrieved_document_ids"] == ["d1"] * 3
    assert [s["query_id"] for s in report["samples"][ea.SPARSE_MISS]] == [
        "flagged", "primary_clause"]


def test_analyze_includes_judge_scores_in_samples():
    record = _record(answer="New York law", supported=True,
                     faithfulness={"faithfulness": 1, "unsupported_claims": ["x"]},
                     correctness={"correctness": 3})
    sample = analyze([record])["samples"][ea.GENERATOR_HALLUCINATION][0]
    assert sample["faithfulness"] == 1 and sample["unsupported_claims"] == ["x"]
    assert sample["correctness"] == 3 and sample["answer"] == "New York law"
    assert sample["gold_ranks"]["final"] == 1


def test_analyze_empty():
    report = analyze([])
    assert report["n_queries"] == 0 and report["n_without_error"] == 0
    assert report["n_with_relevant"] == 0
    assert all(rate == 0.0 for rate in report["rates"].values())
    assert all(rate == 0.0 for rate in report["flag_rates"].values())
    assert all(s == [] for s in report["samples"].values())
