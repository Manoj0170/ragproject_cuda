"""Hand-computed tests for retrieval and generation metrics."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation.generation_metrics import (
    exact_match,
    normalize_answer,
    semantic_similarity,
    token_f1,
)
from src.evaluation.retrieval_metrics import (
    ALL_QUERY_METRICS,
    GOLD_METRICS,
    aggregate,
    chunk_recall_at_k,
    compute_query_metrics,
    document_hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    span_hit_at_k,
)

# 1 / log2(i + 1) for i = 1..4
G1, G2, G3, G4 = 1.0, 0.6309297535714574, 0.5, 0.43067655807339306

RETRIEVED = ["c1", "c2", "c3", "c4", "c5"]
RELEVANT = {"c2", "c4", "c9"}  # c9 is never retrieved


# --------------------------------------------------------------------------- #
# Retrieval metrics
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("k, expected", [(1, 0.0), (2, 1.0), (5, 1.0), (10, 1.0)])
def test_recall_at_k_is_query_level_hit(k, expected):
    assert recall_at_k(RETRIEVED, RELEVANT, k) == expected


@pytest.mark.parametrize("k, expected", [(1, 0.0), (2, 1 / 3), (3, 1 / 3), (4, 2 / 3),
                                         (5, 2 / 3)])
def test_chunk_recall_at_k(k, expected):
    assert chunk_recall_at_k(RETRIEVED, RELEVANT, k) == pytest.approx(expected)


@pytest.mark.parametrize("k, expected", [(1, 0.0), (2, 0.5), (4, 0.5), (5, 0.4), (10, 0.2)])
def test_precision_at_k_divides_by_k(k, expected):
    assert precision_at_k(RETRIEVED, RELEVANT, k) == pytest.approx(expected)


def test_span_hit_at_k_uses_span_containing_ids():
    span_ids = {"c4"}
    assert span_hit_at_k(RETRIEVED, span_ids, 3) == 0.0
    assert span_hit_at_k(RETRIEVED, span_ids, 4) == 1.0
    # overlapping-but-not-containing chunks do not count
    assert span_hit_at_k(RETRIEVED, set(), 5) == 0.0


def test_document_hit_at_k():
    doc_ids = ["d2", "d2", "d1", "d3"]
    assert document_hit_at_k(doc_ids, "d1", 2) == 0.0
    assert document_hit_at_k(doc_ids, "d1", 3) == 1.0
    assert document_hit_at_k(doc_ids, "d9", 4) == 0.0
    assert document_hit_at_k([], "d1", 5) == 0.0
    # a missing gold document id never matches a missing retrieved document id
    assert document_hit_at_k(["", "d1"], "", 2) == 0.0
    assert document_hit_at_k(["d1"], None, 1) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RETRIEVED, RELEVANT) == 0.5
    assert reciprocal_rank(RETRIEVED, {"c5"}) == 0.2
    assert reciprocal_rank(RETRIEVED, {"zz"}) == 0.0
    assert reciprocal_rank([], {"c1"}) == 0.0


def test_ndcg_at_k_hand_computed():
    # k=2: DCG = G2 (c2 at rank 2); ideal = min(3, 2) = 2 -> IDCG = G1 + G2
    assert ndcg_at_k(RETRIEVED, RELEVANT, 2) == pytest.approx(
        0.38685280723454163, rel=1e-12)
    assert ndcg_at_k(RETRIEVED, RELEVANT, 2) == pytest.approx(G2 / (G1 + G2), rel=1e-12)
    # k=5: DCG = G2 + G4 (ranks 2 and 4); ideal = min(3, 5) = 3 -> IDCG = G1 + G2 + G3
    assert ndcg_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(
        0.49818925746641285, rel=1e-12)
    # k=1: nothing relevant at rank 1
    assert ndcg_at_k(RETRIEVED, RELEVANT, 1) == 0.0
    # hits at ranks 1 and 3 of 3 relevant, k=4: (G1 + G3) / (G1 + G2 + G3)
    assert ndcg_at_k(["a", "x", "b", "y"], {"a", "b", "c"}, 4) == pytest.approx(
        0.7039180890341347, rel=1e-12)


def test_ndcg_perfect_and_ideal_capped_by_relevant_count():
    assert ndcg_at_k(["c2", "c4", "c9", "x"], RELEVANT, 3) == pytest.approx(1.0)
    # only 3 relevant exist: a perfect top-3 is still ideal at k=10
    assert ndcg_at_k(["c2", "c4", "c9", "x"], RELEVANT, 10) == pytest.approx(1.0)
    # single relevant chunk at rank 2: G2 / G1
    assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(G2)


def test_duplicate_retrieved_ids_count_once_without_shifting_positions():
    retrieved = ["c2", "c2", "c4"]
    relevant = {"c2", "c4"}
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert chunk_recall_at_k(retrieved, relevant, 2) == 0.5
    # hits at ranks 1 and 3 -> (G1 + G3) / (G1 + G2)
    assert ndcg_at_k(retrieved, relevant, 3) == pytest.approx(0.9197207891481876, rel=1e-12)


def test_empty_relevant_set_scores_zero():
    for fn in (recall_at_k, chunk_recall_at_k, precision_at_k, ndcg_at_k):
        assert fn(RETRIEVED, set(), 5) == 0.0
    assert reciprocal_rank(RETRIEVED, []) == 0.0


def test_empty_retrieved_list_scores_zero():
    for fn in (recall_at_k, chunk_recall_at_k, precision_at_k, ndcg_at_k):
        assert fn([], RELEVANT, 5) == 0.0


@pytest.mark.parametrize("fn", [recall_at_k, chunk_recall_at_k, precision_at_k, span_hit_at_k,
                                ndcg_at_k])
def test_k_must_be_positive(fn):
    with pytest.raises(ValueError):
        fn(RETRIEVED, RELEVANT, 0)
    with pytest.raises(ValueError):
        document_hit_at_k(["d1"], "d1", 0)


def test_compute_query_metrics_keys_and_values():
    metrics = compute_query_metrics(RETRIEVED, ["d1", "d1", "d2", "d1", "d3"], RELEVANT,
                                    {"c4"}, "d2", ks=(1, 5))
    assert set(metrics) == {f"{m}@{k}" for m in ("recall", "chunk_recall", "precision",
                                                 "span_hit", "document_hit", "ndcg")
                            for k in (1, 5)} | {"mrr"}
    assert metrics["recall@1"] == 0.0 and metrics["recall@5"] == 1.0
    assert metrics["chunk_recall@5"] == pytest.approx(2 / 3)
    assert metrics["precision@5"] == pytest.approx(0.4)
    assert metrics["span_hit@1"] == 0.0 and metrics["span_hit@5"] == 1.0
    assert metrics["document_hit@1"] == 0.0 and metrics["document_hit@5"] == 1.0
    assert metrics["ndcg@5"] == pytest.approx(0.49818925746641285)
    assert metrics["mrr"] == 0.5


def test_aggregate_excludes_queries_without_relevant_chunks():
    records = [
        {"query_id": "q1", "relevant_chunk_ids": ["c1"], "recall@1": 1.0, "ndcg@1": 1.0,
         "precision@1": 1.0, "document_hit@1": 1.0, "mrr": 1.0, "alignment_errors": 3,
         "latency_ms": {"total": 12.0}},
        {"query_id": "q2", "relevant_chunk_ids": ["c2", "c3"], "recall@1": 0.0,
         "ndcg@1": 0.0, "precision@1": 0.0, "document_hit@1": 1.0, "mrr": 0.5},
        {"query_id": "q3", "relevant_chunk_ids": [], "recall@1": 0.0, "ndcg@1": 0.0,
         "precision@1": 0.0, "document_hit@1": 0.0, "mrr": 0.0},
    ]
    agg = aggregate(records)
    assert agg["recall@1"] == pytest.approx(0.5)       # (1 + 0) / 2
    assert agg["ndcg@1"] == pytest.approx(0.5)
    assert agg["precision@1"] == pytest.approx(0.5)
    assert agg["mrr"] == pytest.approx(0.75)           # (1 + 0.5) / 2
    assert agg["document_hit@1"] == pytest.approx(2 / 3)  # over all 3 queries
    assert (agg["n"], agg["n_with_relevant"], agg["n_without_relevant"]) == (3, 2, 1)
    assert "alignment_errors" not in agg and "latency_ms" not in agg and "query_id" not in agg


def test_aggregate_alternate_key_style_none_values_and_empty():
    records = [
        {"relevant_chunk_ids": ["a"], "recall_at_5": 1.0, "reciprocal_rank": 0.25},
        {"relevant_chunk_ids": ["b"], "recall_at_5": 0.0, "reciprocal_rank": None},
    ]
    agg = aggregate(records)
    assert agg["recall_at_5"] == 0.5
    assert agg["reciprocal_rank"] == 0.25
    only_unanswerable = aggregate([{"relevant_chunk_ids": [], "recall@5": 0.0}])
    assert only_unanswerable["recall@5"] is None
    assert only_unanswerable["n_without_relevant"] == 1
    assert aggregate([]) == {"n": 0, "n_with_relevant": 0, "n_without_relevant": 0}


def test_aggregate_recognises_case_and_cutoff_variants():
    records = [
        {"relevant_chunk_ids": ["a"], "MRR": 1.0, "nDCG@5": 1.0, "hit@5": 1.0,
         "hit_rate_at_5": 1.0, "Document_Hit@5": 1.0},
        {"relevant_chunk_ids": [], "MRR": 0.0, "nDCG@5": 0.0, "hit@5": 0.0,
         "hit_rate_at_5": 0.0, "Document_Hit@5": 0.0},
    ]
    agg = aggregate(records)
    for key in ("MRR", "nDCG@5", "hit@5", "hit_rate_at_5"):
        assert agg[key] == 1.0                   # gold metrics: answerable query only
    assert agg["Document_Hit@5"] == 0.5          # all queries


def test_aggregate_generation_and_judge_metrics():
    records = [
        {"relevant_chunk_ids": ["a"], "EM": 1.0, "F1": 0.5, "exact_match": 1.0,
         "token_f1": 0.5, "semantic_similarity": 0.9, "supported": True,
         "correctness": {"correctness": 4, "label": "correct", "reason": "ok"},
         "faithfulness": 3, "judge_correctness": 2},
        {"relevant_chunk_ids": ["b"], "EM": 0.0, "F1": 0.25, "exact_match": 0.0,
         "token_f1": 0.25, "semantic_similarity": None, "supported": False,
         "correctness": {"correctness": None, "error": "parse"}, "faithfulness": 1,
         "judge_correctness": 4},
        # unanswerable: EM/F1/similarity have no reference; the judge still rates it
        {"relevant_chunk_ids": [], "EM": 0.0, "F1": 0.0, "exact_match": 0.0, "token_f1": 0.0,
         "semantic_similarity": 0.0, "supported": False,
         "correctness": {"correctness": 1, "label": "incorrect", "reason": "x"},
         "faithfulness": 2, "judge_correctness": 3},
    ]
    agg = aggregate(records)
    assert agg["EM"] == agg["exact_match"] == 0.5
    assert agg["F1"] == agg["token_f1"] == pytest.approx(0.375)
    assert agg["semantic_similarity"] == pytest.approx(0.9)
    assert agg["correctness"] == pytest.approx(2.5)        # (4 + 1) / 2, None skipped
    assert agg["faithfulness"] == pytest.approx(2.0)       # (3 + 1 + 2) / 3
    assert agg["judge_correctness"] == pytest.approx(3.0)
    assert "supported" not in agg


def test_aggregate_averages_unrecognised_numeric_fields_with_warning(caplog):
    records = [{"relevant_chunk_ids": ["a"], "recall@5": 1.0, "rougeL": 0.5,
                "alignment_errors": 2, "spans_split_across_chunks": True,
                "latency_ms": {"total": 3.0}, "query_id": "q1"},
               {"relevant_chunk_ids": [], "recall@5": 0.0, "rougeL": 0.25,
                "alignment_errors": 0, "spans_split_across_chunks": False,
                "latency_ms": {"total": 5.0}, "query_id": "q2"}]
    with caplog.at_level(logging.WARNING, logger="src.evaluation.retrieval_metrics"):
        agg = aggregate(records)
    assert agg["rougeL"] == pytest.approx(0.375)           # never dropped; all queries
    assert "rougeL" in caplog.text
    assert set(agg) == {"recall@5", "rougeL", "n", "n_with_relevant", "n_without_relevant"}
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="src.evaluation.retrieval_metrics"):
        aggregate([{"relevant_chunk_ids": ["a"], "recall@5": 1.0, "alignment_errors": 1}])
    assert caplog.text == ""


def test_aggregate_rejects_misshapen_metrics():
    with pytest.raises(TypeError, match="recall@5"):
        aggregate([{"relevant_chunk_ids": ["a"], "recall@5": "1.0"}])
    with pytest.raises(TypeError, match="EM"):
        aggregate([{"relevant_chunk_ids": ["a"], "EM": {"EM": 1.0}}])
    with pytest.raises(ValueError, match="judge"):
        aggregate([{"relevant_chunk_ids": ["a"], "judge": {"correctness": {"correctness": 3}}}])


def test_metric_populations_are_disjoint():
    assert not GOLD_METRICS & ALL_QUERY_METRICS


def test_aggregate_end_to_end_with_compute_query_metrics():
    q1 = {"relevant_chunk_ids": ["c2"], **compute_query_metrics(
        ["c1", "c2"], ["d1", "d1"], ["c2"], ["c2"], "d1", ks=(1, 2))}
    q2 = {"relevant_chunk_ids": ["c7"], **compute_query_metrics(
        ["c7", "c8"], ["d2", "d2"], ["c7"], [], "d2", ks=(1, 2))}
    agg = aggregate([q1, q2])
    assert agg["recall@1"] == 0.5 and agg["recall@2"] == 1.0
    assert agg["span_hit@2"] == 0.5          # q2's span is split across chunks
    assert agg["mrr"] == pytest.approx(0.75)
    assert agg["ndcg@2"] == pytest.approx((G2 + 1.0) / 2)


# --------------------------------------------------------------------------- #
# Generation metrics
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("raw, expected", [
    ("the Cat sat", "cat sat"),
    ("  The  Cat,   sat!\n", "cat sat"),
    ("An apple a day", "apple day"),
    ("theater anthem", "theater anthem"),     # articles only as whole words
    ("State of New-York.", "state of newyork"),  # punctuation removed, not replaced
    ("the-agreement", "theagreement"),        # punctuation goes before articles are removed
    ("", ""),
])
def test_normalize_answer(raw, expected):
    assert normalize_answer(raw) == expected


def test_exact_match_reference_cases():
    assert exact_match("the Cat sat", ["cat sat"]) == 1.0
    assert exact_match("The cat sat.", "a cat sat") == 1.0       # single gold string
    assert exact_match("cat sat down", ["cat sat"]) == 0.0
    assert exact_match("cat sat", ["dog ran", "Cat, sat!"]) == 1.0  # max over golds
    assert exact_match("", ["cat sat"]) == 0.0
    assert exact_match("cat sat", []) == 0.0
    assert exact_match("cat sat", ["", "   "]) == 0.0


def test_token_f1_reference_cases():
    assert token_f1("the Cat sat", ["cat sat"]) == 1.0
    # pred [cat, sat, on, mat] vs gold [cat, sat]: P = 2/4, R = 2/2 -> F1 = 2/3
    assert token_f1("The cat sat on the mat.", ["a cat sat"]) == pytest.approx(2 / 3)
    # pred [cat] vs gold [cat, sat]: P = 1, R = 1/2 -> F1 = 2/3
    assert token_f1("cat", "cat sat") == pytest.approx(2 / 3)
    # max over golds: "dog" -> 0; [cat, sat, on]: P = 1, R = 2/3 -> F1 = 0.8
    assert token_f1("cat sat", ["dog", "cat sat on"]) == pytest.approx(0.8)
    # repeated tokens are clipped: pred [cat, cat] vs [cat]: P = 1/2, R = 1 -> 2/3
    assert token_f1("cat cat", ["cat"]) == pytest.approx(2 / 3)
    assert token_f1("dog ran", ["cat sat"]) == 0.0


def test_token_f1_empty_inputs():
    assert token_f1("", ["cat"]) == 0.0
    assert token_f1("   ", ["cat"]) == 0.0
    assert token_f1("cat", []) == 0.0
    assert token_f1("the", ["a"]) == 0.0   # both normalise to no tokens


class FakeEmbedder:
    """Maps known texts to fixed vectors; records every passage-encoding call."""

    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def encode_passages(self, texts: list[str]) -> SimpleNamespace:
        self.calls.append(list(texts))
        return SimpleNamespace(dense=np.array([self.vectors[t] for t in texts],
                                              dtype=np.float32))

    def encode_queries(self, texts: list[str]) -> SimpleNamespace:
        raise AssertionError("answers must not be truncated to the query length")


def test_semantic_similarity_is_max_cosine_over_golds():
    embedder = FakeEmbedder({"pred": [1.0, 0.0], "g1": [0.0, 1.0], "g2": [0.6, 0.8]})
    assert semantic_similarity("pred", ["g1", "g2"], embedder) == pytest.approx(0.6)
    assert embedder.calls == [["pred", "g1", "g2"]]
    assert semantic_similarity("pred", "g1", embedder) == pytest.approx(0.0)


def test_semantic_similarity_renormalizes_and_handles_negative_and_zero_vectors():
    embedder = FakeEmbedder({"pred": [2.0, 0.0], "g": [3.0, 4.0], "neg": [-1.0, 0.0],
                             "zero": [0.0, 0.0]})
    assert semantic_similarity("pred", ["g"], embedder) == pytest.approx(0.6)
    assert semantic_similarity("pred", ["neg"], embedder) == pytest.approx(-1.0)
    assert semantic_similarity("pred", ["zero", "neg"], embedder) == pytest.approx(0.0)


def test_semantic_similarity_empty_inputs_skip_embedder():
    embedder = FakeEmbedder({})
    assert semantic_similarity("", ["gold"], embedder) == 0.0
    assert semantic_similarity("pred", [], embedder) == 0.0
    assert semantic_similarity("pred", [" "], embedder) == 0.0
    assert embedder.calls == []
