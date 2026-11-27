"""Offline tests for src/evaluation/evaluator.py and generation_metrics.cuad_jaccard_match.

Fakes only: scripted retriever results, a scripted LLMClient, and (for one integration test)
the real HybridRetriever over in-memory Qdrant with the fake embedder from test_retrieval.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import config as config_module
from src.config import load_config
from src.data.schemas import BenchmarkQuery, ChunkRelevance, RetrievalResult, RetrievedChunk
from src.evaluation import error_analysis
from src.evaluation.evaluator import (
    OUTPUT_SUBDIRS,
    RAGEvaluator,
    RetrievalEvaluator,
    context_metrics,
    generation_summary,
    latency_summary,
    sample_queries,
    write_run,
)
from src.evaluation.generation_metrics import cuad_jaccard_match
from src.evaluation.llm_judge import LLMJudge
from src.evaluation.retrieval_metrics import compute_query_metrics
from src.generation.answer_generator import AnswerGenerator
from src.generation.llm_cache import CachedLLMClient
from src.generation.llm_client import LLMClient, LLMError, MissingAPIKeyError
from src.generation.prompts import (
    ANSWER_SYSTEM_PROMPT,
    CORRECTNESS_JUDGE_PROMPT,
    FAITHFULNESS_JUDGE_PROMPT,
    INSUFFICIENT_EVIDENCE_MESSAGE,
)
from src.retrieval.hybrid_retriever import HybridRetriever
from tests.test_retrieval import (
    ACME,
    COLLECTION,
    GLOBEX,
    FakeEmbedder,
    FakeReranker,
    make_chunks,
    new_client,
)

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

RETRIEVAL_RECORD_KEYS = {
    "query_id", "document_id", "category", "question", "mode", "reranked", "scope",
    "retrieved_chunk_ids", "retrieved_document_ids", "dense_ids", "sparse_ids", "rrf_ids",
    "reranked_ids", "relevant_chunk_ids", "span_containing_chunk_ids",
    "spans_split_across_chunks", "alignment_errors", "latency_ms", "error",
}
RAG_KEYS = {
    "is_answerable", "answer", "supported", "answer_outcome", "abstained", "model_answer",
    "raw_response", "source_chunk_ids", "document_ids", "invalid_source_ids", "parse_error",
    "context_chunk_ids", "contextual_recall", "contextual_precision", "exact_match",
    "token_f1", "cuad_jaccard_match", "semantic_similarity", "correctness", "faithfulness",
    "llm_from_cache",
}
FAKE_KEY = "sk-test-FAKE-deepseek-0123456789abcdef"
FAKE_QDRANT_KEY = "qdrant-test-FAKE-9876543210"
STYLE = "natural_with_contract"


# --------------------------------------------------------------------------- #
# fakes and builders
# --------------------------------------------------------------------------- #

def cid(doc: str, index: int) -> str:
    return f"{doc}_chunk_{index:04d}"


def rchunk(chunk_id: str) -> RetrievedChunk:
    doc = chunk_id.rsplit("_chunk_", 1)[0]
    return RetrievedChunk(chunk_id=chunk_id, document_id=doc, display_name=f"{doc} Agreement",
                          section_title="Section", text=f"Passage text of {chunk_id}.",
                          start_char=0, end_char=10)


def query(qid: str, doc: str, category: str = "Governing Law", answerable: bool = True,
          split: str = "dev", answers: list[str] | None = None) -> BenchmarkQuery:
    if answers is None:
        answers = [f"GOLDTEXT {qid} alpha beta"] if answerable else []
    return BenchmarkQuery(
        query_id=qid, document_id=doc, display_name=f"{doc.upper()} Agreement",
        category=category, split=split,
        cuad_question=f'Highlight the parts (if any) of this contract related to "{category}".',
        natural_question=f"What does the contract say about {category.lower()}?",
        is_answerable=answerable, annotation_ids=[f"{qid}__0"] if answerable else [],
        answer_texts=answers)


def relevance(q: BenchmarkQuery, relevant: list[str], containing: list[str] | None = None,
              split_across: bool = False, alignment_errors: int = 0) -> ChunkRelevance:
    return ChunkRelevance(
        query_id=q.query_id, document_id=q.document_id, chunking_strategy="clause",
        relevant_chunk_ids=relevant,
        span_containing_chunk_ids=relevant if containing is None else containing,
        spans_split_across_chunks=split_across, alignment_errors=alignment_errors)


class FakeRetriever:
    """Returns scripted traces keyed by question text; records every call."""

    def __init__(self, traces: dict[str, dict] | None = None, fused_top_k: int = 20) -> None:
        self.traces = traces or {}
        self.cfg = {"fused_top_k": fused_top_k}
        self.calls: list[dict] = []

    def retrieve(self, question: str, mode: str = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None, document_id: str | None = None) -> RetrievalResult:
        self.calls.append({"question": question, "mode": mode, "use_reranker": use_reranker,
                           "top_k": top_k, "document_id": document_id})
        trace = self.traces.get(question, {})

        def chunks(name: str) -> list[RetrievedChunk]:
            return [rchunk(c) for c in trace.get(name, [])]

        return RetrievalResult(
            question=question, mode=mode, reranked=use_reranker,
            scope="global" if document_id is None else "contract",
            document_filter=document_id, chunks=chunks("final")[:top_k],
            dense_results=chunks("dense"), sparse_results=chunks("sparse"),
            rrf_results=chunks("rrf"), reranked_results=chunks("reranked"),
            latency_ms=trace.get("latency", {"embedding": 1.0, "total": 2.0}))


Responder = Callable[[str, str], dict]


class FakeLLM(LLMClient):
    """Scripted LLM: ``responder(system, user)`` returns the parsed object or raises."""

    def __init__(self, responder: Responder, model: str = "fake-llm") -> None:
        self.model = model
        self.responder = responder
        self.calls: list[dict] = []
        self.usage_totals = {"calls": 0, "prompt_tokens": 0, "latency_ms": 0.0}

    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        self.calls.append({"system": system, "user": user})
        parsed = self.responder(system, user)
        self.usage_totals["calls"] += 1
        self.usage_totals["prompt_tokens"] += 10
        return parsed, json.dumps(parsed)

    def prompts(self, system: str) -> list[str]:
        return [c["user"] for c in self.calls if c["system"] == system]


def responder(answers: dict[str, object] | None = None,
              correctness: dict[str, object] | None = None,
              faithfulness: dict[str, tuple[object, list[str]]] | None = None) -> Responder:
    """Answers keyed by question (abstain by default; an Exception value is raised); judge
    scores keyed by text in the prompt (default: correctness 4, faithfulness 4, no claims)."""

    def find(table: dict, user: str, default: object) -> object:
        return next((value for q, value in (table or {}).items() if q in user), default)

    def respond(system: str, user: str) -> dict:
        if system == ANSWER_SYSTEM_PROMPT:
            reply = find(answers, user, {"answer": INSUFFICIENT_EVIDENCE_MESSAGE,
                                         "supported": False, "source_chunk_ids": []})
            if isinstance(reply, Exception):
                raise reply
            return reply
        if system == CORRECTNESS_JUDGE_PROMPT:
            return {"correctness": find(correctness, user, 4), "reason": "ok"}
        if system == FAITHFULNESS_JUDGE_PROMPT:
            score, claims = find(faithfulness, user, (4, []))
            return {"faithfulness": score, "unsupported_claims": claims, "reason": "ok"}
        raise AssertionError(f"unexpected system prompt: {system[:40]!r}")

    return respond


def supported(answer: str, chunk_ids: list[str]) -> dict:
    return {"answer": answer, "supported": True, "source_chunk_ids": chunk_ids}


class PassageEmbedder:
    """Hashed bag-of-words dense vectors; raises if queries are encoded."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode_passages(self, texts: list[str]) -> SimpleNamespace:
        self.calls.append(list(texts))
        dense = np.zeros((len(texts), 16), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                dense[row, sum(map(ord, token)) % 16] += 1.0
        return SimpleNamespace(dense=dense)


# --------------------------------------------------------------------------- #
# cuad_jaccard_match (official CUAD evaluate.py rule)
# --------------------------------------------------------------------------- #

def test_cuad_jaccard_normalisation_rules():
    assert cuad_jaccard_match("The Company, Inc.; Delaware:", ["the company inc delaware"]) == 1.0
    assert cuad_jaccard_match("and/or assigns", ["and or assigns"]) == 1.0
    # articles are NOT removed (unlike SQuAD): {the, law} vs {law} = 1/2 -> match at >= 0.5
    assert cuad_jaccard_match("the law", ["law"]) == 1.0
    # other punctuation is kept: "(a)" != "a"
    assert cuad_jaccard_match("(a) term", ["a term"]) == 0.0


def test_cuad_jaccard_threshold_is_inclusive():
    assert cuad_jaccard_match("a b", ["a b c d"]) == 1.0        # 2 / 4 = 0.5
    assert cuad_jaccard_match("a b", ["a b c d e"]) == 0.0      # 2 / 5 = 0.4
    assert cuad_jaccard_match("a b", ["x y", "a b c"]) == 1.0   # any gold matching counts
    assert cuad_jaccard_match("a b", "a b c") == 1.0            # a single string is one gold


def test_cuad_jaccard_parties_substring_rule():
    pred = "The agreement is between Acme Corp, a Delaware corporation, and Beta LLC."
    assert cuad_jaccard_match(pred, ["Beta LLC"]) == 0.0
    assert cuad_jaccard_match(pred, ["Beta LLC"], category="Governing Law") == 0.0
    assert cuad_jaccard_match(pred, ["Beta LLC"], category="Parties") == 1.0
    assert cuad_jaccard_match(pred, ["beta llc"], category="Parties") == 0.0  # case-sensitive


def test_cuad_jaccard_empty_inputs():
    assert cuad_jaccard_match("", ["gold"]) == 0.0
    assert cuad_jaccard_match("   ", ["gold"], category="Parties") == 0.0
    assert cuad_jaccard_match("pred", []) == 0.0
    assert cuad_jaccard_match("pred", ["  "]) == 0.0
    assert cuad_jaccard_match(".", [";"]) == 0.0              # no words on either side
    assert cuad_jaccard_match("line one\nline two", ["line one line two"]) == 1.0


# --------------------------------------------------------------------------- #
# RetrievalEvaluator
# --------------------------------------------------------------------------- #

def two_query_setup() -> tuple[list[BenchmarkQuery], dict[str, ChunkRelevance], FakeRetriever]:
    """q1: gold at final rank 2. q2: gold only in the fused candidates (reranker miss)."""
    q1, q2 = query("q1", "docA"), query("q2", "docB", category="Parties")
    rel = {"q1": relevance(q1, [cid("docA", 3)], containing=[]),
           "q2": relevance(q2, [cid("docB", 7), cid("docB", 8)], containing=[cid("docB", 7)])}
    style = "natural_with_contract"
    traces = {
        q1.question_for(style): {
            "final": [cid("docX", 1), cid("docA", 3), cid("docA", 4)],
            "dense": [cid("docA", 3)], "sparse": [cid("docX", 1)],
            "rrf": [cid("docX", 1), cid("docA", 3)],
            "reranked": [cid("docX", 1), cid("docA", 3), cid("docA", 4)],
            "latency": {"embedding": 1.0, "total": 10.0},
        },
        q2.question_for(style): {
            "final": [cid("docB", 1), cid("docC", 2), cid("docB", 2)],
            "dense": [cid("docB", 7)], "sparse": [cid("docB", 1)],
            "rrf": [cid("docB", 1), cid("docB", 7)],
            "reranked": [cid("docB", 1), cid("docC", 2), cid("docB", 2)],
            "latency": {"embedding": 3.0, "total": 30.0},
        },
    }
    return [q1, q2], rel, FakeRetriever(traces)


def test_record_fields_are_complete_and_consumable_by_error_analysis():
    queries, rel, retriever = two_query_setup()
    records, _ = RetrievalEvaluator(retriever, ks=(1, 3)).evaluate(
        queries, rel, mode="hybrid", use_reranker=True, progress=False)

    metric_keys = set(compute_query_metrics([], [], [], [], None, (1, 3)))
    assert metric_keys == {"recall@1", "recall@3", "chunk_recall@1", "chunk_recall@3",
                           "precision@1", "precision@3", "span_hit@1", "span_hit@3",
                           "document_hit@1", "document_hit@3", "ndcg@1", "ndcg@3", "mrr"}
    for record in records:
        assert set(record) == RETRIEVAL_RECORD_KEYS | metric_keys
        assert record["error"] == error_analysis.classify(record, k=5, fused_top_k=20)
    first = records[0]
    assert first["retrieved_chunk_ids"] == [cid("docX", 1), cid("docA", 3), cid("docA", 4)]
    assert first["retrieved_document_ids"] == ["docX", "docA", "docA"]
    assert first["dense_ids"] == [cid("docA", 3)] and first["rrf_ids"][0] == cid("docX", 1)
    assert (first["mode"], first["reranked"], first["scope"]) == ("hybrid", True, "global")
    assert first["question"] == queries[0].question_for("natural_with_contract")
    json.dumps(records)  # records are plain JSON
    analysis = error_analysis.analyze(records, k=5, fused_top_k=20)
    assert analysis["counts"]["RERANKER_ERROR"] == 1


def test_global_scope_never_passes_the_gold_document():
    queries, rel, retriever = two_query_setup()
    records, metrics = RetrievalEvaluator(retriever, retrieval_depth=12).evaluate(
        queries, rel, mode="dense", use_reranker=False, progress=False)
    assert [c["document_id"] for c in retriever.calls] == [None, None]
    assert all(c["top_k"] == 12 and c["mode"] == "dense" and c["use_reranker"] is False
               for c in retriever.calls)
    assert {r["scope"] for r in records} == {"global"}
    assert metrics["settings"]["scope"] == "global"


def test_contract_scope_passes_the_gold_document():
    queries, rel, retriever = two_query_setup()
    records, _ = RetrievalEvaluator(retriever).evaluate(
        queries, rel, mode="hybrid", use_reranker=True, scope="contract", progress=False)
    assert [c["document_id"] for c in retriever.calls] == ["docA", "docB"]
    assert {r["scope"] for r in records} == {"contract"}


def test_invalid_scope_style_and_limits_raise():
    queries, rel, retriever = two_query_setup()
    evaluator = RetrievalEvaluator(retriever)
    with pytest.raises(ValueError, match="scope"):
        evaluator.evaluate(queries, rel, "hybrid", True, scope="everything", progress=False)
    with pytest.raises(ValueError, match="query_style"):
        evaluator.evaluate(queries, rel, "hybrid", True, query_style="gold", progress=False)
    with pytest.raises(ValueError, match="limit"):
        evaluator.evaluate(queries, rel, "hybrid", True, limit=-1, progress=False)
    with pytest.raises(ValueError, match="retrieval_depth"):
        RetrievalEvaluator(retriever, ks=(1, 20), retrieval_depth=10)
    with pytest.raises(ValueError, match="ks"):
        RetrievalEvaluator(retriever, ks=(0, 5))
    assert retriever.calls == []


@pytest.mark.parametrize("style", ["natural", "natural_with_contract", "cuad_original"])
def test_query_style_selects_the_question_text(style):
    queries, rel, retriever = two_query_setup()
    records, metrics = RetrievalEvaluator(retriever).evaluate(
        queries, rel, "hybrid", True, query_style=style, progress=False)
    expected = [q.question_for(style) for q in queries]
    assert [c["question"] for c in retriever.calls] == expected
    assert [r["question"] for r in records] == expected
    assert metrics["settings"]["query_style"] == style


def test_skipped_queries_are_counted_by_reason():
    scorable = [query(f"s{i}", "docA") for i in range(3)]
    unanswerable = query("u1", "docA", answerable=False)
    missing = query("m1", "docA")
    empty = query("e1", "docA")
    other_split = query("t1", "docA", split="test")
    queries = [*scorable, unanswerable, missing, empty, other_split]
    rel = {q.query_id: relevance(q, [cid("docA", 1)]) for q in [*scorable, other_split]}
    rel["u1"] = relevance(unanswerable, [])
    rel["e1"] = relevance(empty, [], alignment_errors=1)
    retriever = FakeRetriever()

    records, metrics = RetrievalEvaluator(retriever).evaluate(
        queries, rel, "hybrid", True, split="dev", limit=2, progress=False)

    assert [r["query_id"] for r in records] == ["s0", "s1"]
    assert metrics["counts"] == {
        "n_queries": 7, "n_in_split": 6, "n_scorable": 3, "n_evaluated": 2,
        "skipped": {"unanswerable": 1, "missing_relevance": 1, "no_relevant_chunks": 1},
    }
    assert metrics["n"] == 2 and metrics["settings"]["limit"] == 2
    assert len(retriever.calls) == 2


def test_relevance_for_another_document_or_mixed_strategies_raises():
    q = query("q1", "docA")
    retriever = FakeRetriever()
    evaluator = RetrievalEvaluator(retriever)
    wrong = relevance(query("q1", "docB"), [cid("docB", 1)])
    with pytest.raises(ValueError, match="document"):
        evaluator.evaluate([q], {"q1": wrong}, "hybrid", True, progress=False)
    q2 = query("q2", "docA")
    other = relevance(q2, [cid("docA", 1)]).model_copy(update={"chunking_strategy": "other"})
    mixed = {"q1": relevance(q, [cid("docA", 1)]), "q2": other}
    with pytest.raises(ValueError, match="strategies"):
        evaluator.evaluate([q, q2], mixed, "hybrid", True, progress=False)
    assert retriever.calls == []                         # validated before any retrieval


def test_relevance_filed_under_another_query_id_raises():
    qa, qb = query("qa", "docA"), query("qb", "docA", category="Parties")   # same contract
    retriever = FakeRetriever({qa.question_for("natural_with_contract"): {
        "final": [cid("docA", 9)]}})
    misfiled = {"qa": relevance(qb, [cid("docA", 9)])}
    with pytest.raises(ValueError, match="for query qb"):
        RetrievalEvaluator(retriever).evaluate([qa], misfiled, "hybrid", True, progress=False)
    rag = RAGEvaluator(retriever, AnswerGenerator(FakeLLM(responder())))
    with pytest.raises(ValueError, match="for query qb"):
        rag.evaluate([qa], misfiled, progress=False)
    assert retriever.calls == []


def test_split_is_validated_and_keyword_only_so_limit_keeps_its_spec_position(caplog):
    queries, rel, retriever = two_query_setup()
    evaluator = RetrievalEvaluator(retriever)
    rag = RAGEvaluator(retriever, AnswerGenerator(FakeLLM(responder())))
    for bad in ("validation", "val", 1):
        with pytest.raises(ValueError, match="split"):
            evaluator.evaluate(queries, rel, "hybrid", True, split=bad, progress=False)
        with pytest.raises(ValueError, match="split"):
            rag.evaluate(queries, rel, split=bad, progress=False)
    with pytest.raises(TypeError):
        evaluator.evaluate(queries, rel, "hybrid", True, "global", STYLE, None, False, "dev")
    with pytest.raises(TypeError):
        rag.evaluate(queries, rel, "global", STYLE, 5)              # sample_size is keyword-only
    assert retriever.calls == []

    # spec order: evaluate(queries, relevance, mode, use_reranker, scope, query_style, limit)
    records, metrics = evaluator.evaluate(queries, rel, "hybrid", True, "global", STYLE, 1,
                                          False)
    assert [r["query_id"] for r in records] == ["q1"]
    assert (metrics["settings"]["limit"], metrics["settings"]["split"]) == (1, None)

    with caplog.at_level("WARNING", logger="src.evaluation.evaluator"):
        records, metrics = evaluator.evaluate(queries, rel, "hybrid", True, split="test",
                                              progress=False)
    assert records == [] and metrics["counts"]["n_in_split"] == 0
    assert "none of the 2 queries is in split 'test'" in caplog.text


def test_aggregate_hand_built_case():
    queries, rel, retriever = two_query_setup()
    records, metrics = RetrievalEvaluator(retriever, ks=(1, 3), retrieval_depth=3).evaluate(
        queries, rel, mode="hybrid", use_reranker=True, progress=False)

    # q1: gold docA_3 at rank 2; no span-containing chunk. q2: no gold in the final list.
    assert records[0]["recall@1"] == 0.0 and records[0]["recall@3"] == 1.0
    assert records[1]["recall@3"] == 0.0 and records[1]["document_hit@1"] == 1.0
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == pytest.approx(0.5)
    assert metrics["mrr"] == pytest.approx((1 / 2 + 0.0) / 2)
    assert metrics["precision@3"] == pytest.approx((1 / 3 + 0.0) / 2)
    assert metrics["span_hit@3"] == 0.0
    assert metrics["document_hit@1"] == pytest.approx(0.5)       # docX first for q1, docB for q2
    assert metrics["document_hit@3"] == 1.0
    assert metrics["ndcg@3"] == pytest.approx((1 / np.log2(3)) / 2)
    assert (metrics["n"], metrics["n_with_relevant"], metrics["n_without_relevant"]) == (2, 2, 0)

    assert metrics["latency_ms"]["total"] == pytest.approx(
        {"n": 2, "mean": 20.0, "p50": 20.0, "p95": 29.0})
    assert metrics["latency_ms"]["embedding"]["mean"] == pytest.approx(2.0)

    analysis = metrics["error_analysis"]
    assert "samples" not in analysis
    assert analysis["counts"]["RERANKER_ERROR"] == 1                  # q2
    assert analysis["flag_counts"]["RIGHT_DOCUMENT_WRONG_CLAUSE"] == 1
    assert analysis["flag_counts"]["SPARSE_MISS"] == 2               # both sparse legs missed
    assert records[0]["error"]["primary"] is None
    assert records[1]["error"]["primary"] == "RERANKER_ERROR"
    assert metrics["settings"] == {
        "mode": "hybrid", "reranked": True, "scope": "global",
        "query_style": "natural_with_contract", "split": None, "strategy": "clause",
        "ks": [1, 3], "retrieval_depth": 3, "error_k": 5, "fused_top_k": 20, "limit": None,
    }


def test_explicit_fused_top_k_overrides_retriever_cfg():
    retriever = FakeRetriever(fused_top_k=20)
    assert RetrievalEvaluator(retriever).fused_top_k == 20
    assert RetrievalEvaluator(retriever, fused_top_k=7).fused_top_k == 7
    assert RetrievalEvaluator(SimpleNamespace(retrieve=None)).fused_top_k is None


def test_latency_summary_and_empty_evaluation():
    assert latency_summary([]) == {}
    records, metrics = RetrievalEvaluator(FakeRetriever()).evaluate(
        [], {}, "hybrid", True, progress=False)
    assert records == [] and metrics["n"] == 0 and metrics["latency_ms"] == {}
    assert metrics["counts"]["n_evaluated"] == 0 and metrics["settings"]["strategy"] is None


def test_with_real_hybrid_retriever_over_in_memory_qdrant():
    chunks = make_chunks()
    client = new_client(chunks)
    cfg = {"dense_top_k": 6, "sparse_top_k": 6, "fused_top_k": 5, "rerank_top_k": 3,
           "rrf_k": 60, "rrf_weights": {"dense": 1.0, "sparse": 1.0}}
    reranker = FakeReranker()
    retriever = HybridRetriever(FakeEmbedder(), client, COLLECTION, reranker=reranker,
                                retrieval_cfg=cfg)
    law = query("acme_law", ACME, answers=["laws of the State of Delaware"])
    law = law.model_copy(update={"natural_question": "Which state laws govern the agreement?",
                                 "display_name": "ACME Supply Agreement"})
    termination = query("globex_term", GLOBEX, category="Termination")
    termination = termination.model_copy(update={
        "natural_question": "When may the licensor terminate the license for breach?",
        "display_name": "GLOBEX License Agreement"})
    rel = {"acme_law": relevance(law, [f"{ACME}_chunk_0001"]),
           "globex_term": relevance(termination, [f"{GLOBEX}_chunk_0002"])}

    evaluator = RetrievalEvaluator(retriever, ks=(1, 3, 5), retrieval_depth=5)
    assert evaluator.fused_top_k == 5
    records, metrics = evaluator.evaluate([law, termination], rel, "hybrid", True,
                                          progress=False)

    for record, q in zip(records, [law, termination], strict=True):
        direct = retriever.retrieve(q.question_for("natural_with_contract"), top_k=5)
        assert record["retrieved_chunk_ids"] == [c.chunk_id for c in direct.chunks]
        assert record["rrf_ids"] == [c.chunk_id for c in direct.rrf_results]
        assert len(record["rrf_ids"]) == 5 and len(record["dense_ids"]) == 6
        assert record["reranked_ids"] == record["retrieved_chunk_ids"]
        assert set(record["latency_ms"]) == set(direct.latency_ms)
    # the reranker saw only questions and candidates, never relevance
    assert all(call[0] in {r["question"] for r in records} for call in reranker.calls)
    assert metrics["n"] == 2 and 0.0 <= metrics["mrr"] <= 1.0
    error_analysis.analyze(records, k=5, fused_top_k=5)


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #

def pools(n_answerable: int = 30, n_unanswerable: int = 30):
    answerable = [query(f"a{i:02d}", "docA") for i in range(n_answerable)]
    unanswerable = [query(f"u{i:02d}", "docA", answerable=False) for i in range(n_unanswerable)]
    return answerable, unanswerable


def ids(qs: list[BenchmarkQuery]) -> list[str]:
    return [q.query_id for q in qs]


def test_sample_queries_is_seeded_and_order_independent():
    answerable, unanswerable = pools()
    first = sample_queries(answerable, unanswerable, 10, 0.2, seed=42)
    again = sample_queries(list(reversed(answerable)), unanswerable[::-1], 10, 0.2, seed=42)
    other = sample_queries(answerable, unanswerable, 10, 0.2, seed=7)
    assert [ids(p) for p in first] == [ids(p) for p in again]
    assert [ids(p) for p in first] != [ids(p) for p in other]
    assert (len(first[0]), len(first[1])) == (8, 2)
    assert ids(first[0]) == sorted(ids(first[0]))


def test_sample_queries_quotas():
    answerable, unanswerable = pools(8, 30)
    kept, extra = sample_queries(answerable, unanswerable, None, 0.2, seed=1)
    assert ids(kept) == ids(answerable) and len(extra) == 2      # 2 of 10 = 20%
    kept, extra = sample_queries(answerable, unanswerable, None, 0.0, seed=1)
    assert len(kept) == 8 and extra == []
    kept, extra = sample_queries(answerable, unanswerable[:1], 100, 0.5, seed=1)
    assert len(kept) == 8 and len(extra) == 1                    # small pools taken whole
    with pytest.raises(ValueError):
        sample_queries(answerable, unanswerable, None, 1.0, seed=1)
    with pytest.raises(ValueError):
        sample_queries(answerable, unanswerable, -1, 0.0, seed=1)


# --------------------------------------------------------------------------- #
# RAGEvaluator
# --------------------------------------------------------------------------- #

class SpyGenerator(AnswerGenerator):
    def __init__(self, llm: LLMClient, max_context_chunks: int = 5) -> None:
        super().__init__(llm, max_context_chunks=max_context_chunks)
        self.calls: list[tuple] = []

    def generate(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return super().generate(*args, **kwargs)


class SpyJudge(LLMJudge):
    def __init__(self, llm: LLMClient) -> None:
        super().__init__(llm)
        self.correctness_calls: list[tuple] = []
        self.faithfulness_calls: list[tuple] = []

    def correctness(self, *args):
        self.correctness_calls.append(args)
        return super().correctness(*args)

    def faithfulness(self, *args):
        self.faithfulness_calls.append(args)
        return super().faithfulness(*args)


def rag_setup(max_context_chunks: int = 2, **responder_tables):
    """a1 answered correctly; a2 abstains; u1 abstains; u2 answers (a hallucination)."""
    a1, a2 = query("a1", "docA", answers=["governed by Delaware law"]), query("a2", "docB")
    u1, u2 = query("u1", "docC", answerable=False), query("u2", "docD", answerable=False)
    queries = [u2, a2, a1, u1]                   # order must not matter
    rel = {"a1": relevance(a1, [cid("docA", 1)]), "a2": relevance(a2, [cid("docB", 1)]),
           "u1": relevance(u1, [])}
    traces = {q.question_for(STYLE): {"final": [cid(q.document_id, i) for i in range(1, 5)],
                                      "rrf": [cid(q.document_id, i) for i in range(1, 5)],
                                      "latency": {"total": 5.0}}
              for q in queries}
    tables = {
        "answers": {a1.question_for(STYLE): supported("governed by Delaware law",
                                                      [cid("docA", 1), "invented_id"]),
                    u2.question_for(STYLE): supported("It renews yearly.", [cid("docD", 1)])},
        "correctness": {a2.question_for(STYLE): 0},
        "faithfulness": {u2.question_for(STYLE): (1, ["It renews yearly."])},
    }
    tables.update(responder_tables)
    llm = FakeLLM(responder(**tables))
    retriever = FakeRetriever(traces)
    generator = SpyGenerator(llm, max_context_chunks=max_context_chunks)
    judge = SpyJudge(llm)
    return queries, rel, retriever, generator, judge, llm


def test_rag_records_and_generation_aggregate():
    queries, rel, retriever, generator, judge, llm = rag_setup()
    embedder = PassageEmbedder()
    evaluator = RAGEvaluator(retriever, generator, judge, embedder=embedder, ks=(1, 3))
    records, metrics = evaluator.evaluate(queries, rel, include_unanswerable_fraction=0.5,
                                          progress=False)

    by_id = {r["query_id"]: r for r in records}
    assert list(by_id) == ["a1", "a2", "u1", "u2"]
    metric_keys = set(compute_query_metrics([], [], [], [], None, (1, 3)))
    for qid in ("a1", "a2"):
        assert set(by_id[qid]) == RETRIEVAL_RECORD_KEYS | RAG_KEYS | metric_keys
    for qid in ("u1", "u2"):
        assert set(by_id[qid]) == RETRIEVAL_RECORD_KEYS | RAG_KEYS   # no gold to score
        assert all(by_id[qid][m] is None for m in
                   ("exact_match", "token_f1", "cuad_jaccard_match", "semantic_similarity",
                    "contextual_recall", "contextual_precision", "correctness"))
        assert by_id[qid]["faithfulness"]["faithfulness"] is not None

    a1 = by_id["a1"]
    assert a1["supported"] is True and a1["abstained"] is False
    assert a1["answer_outcome"] == "answered" and a1["model_answer"] == a1["answer"]
    assert json.loads(a1["raw_response"])["source_chunk_ids"] == [cid("docA", 1), "invented_id"]
    assert a1["source_chunk_ids"] == [cid("docA", 1)] and a1["document_ids"] == ["docA"]
    assert a1["invalid_source_ids"] == ["invented_id"]
    assert a1["llm_from_cache"] == {"generation": None, "correctness": None,
                                    "faithfulness": None}    # FakeLLM has no cache stats
    assert a1["exact_match"] == 1.0 and a1["token_f1"] == 1.0 and a1["cuad_jaccard_match"] == 1.0
    assert a1["semantic_similarity"] == pytest.approx(1.0)
    assert a1["correctness"]["correctness"] == 4 and a1["correctness"]["label"] == "correct"
    assert a1["context_chunk_ids"] == [cid("docA", 1), cid("docA", 2)]
    assert a1["contextual_recall"] == 1.0 and a1["contextual_precision"] == 1.0
    assert set(a1["latency_ms"]) == {"total", "generation"}
    assert by_id["a2"]["abstained"] is True and by_id["a2"]["exact_match"] == 0.0
    assert by_id["u1"]["abstained"] is True and by_id["u2"]["abstained"] is False
    assert [by_id[q]["answer_outcome"] for q in ("a2", "u1", "u2")] == [
        "abstained", "abstained", "answered"]
    assert by_id["u2"]["error"] == {"primary": None, "flags": []}  # unanswerable: not classified
    assert by_id["a2"]["error"]["primary"] == "GENERATOR_INCOMPLETE"

    generation = dict(metrics["generation"])
    assert generation.pop("semantic_similarity") == pytest.approx(
        (1.0 + by_id["a2"]["semantic_similarity"]) / 2)
    assert by_id["a2"]["semantic_similarity"] < 1.0
    assert generation == {
        "n": 4, "n_answerable": 2, "n_unanswerable": 2,
        "contextual_recall": 1.0, "contextual_precision": 1.0,
        "exact_match": 0.5, "token_f1": 0.5, "cuad_jaccard_match": 0.5,
        "correctness_mean": 2.0,
        "correctness_labels": {"correct": 1, "incorrect": 1},
        "n_correctness_judged": 2, "n_correctness_failed": 0,
        "faithfulness_mean": pytest.approx((4 + 4 + 4 + 1) / 4),
        "n_faithfulness_judged": 4, "n_faithfulness_failed": 0,
        "hallucination_rate": 0.25,
        "answer_outcomes": {"answered": 2, "abstained": 2, "uncited_answer": 0, "failed": 0},
        "abstention_accuracy": 0.5,
        "false_abstention_rate": 0.5,
        "generation_failure_rate": 0.0,
        "invalid_citation_rate": 0.25,
        "parse_error_rate": 0.0,
    }
    # retrieval metrics cover answerable queries only; both have gold at final rank 1
    assert metrics["n"] == 2 and metrics["recall@1"] == 1.0
    assert metrics["latency_ms"]["generation"]["n"] == 4
    assert metrics["latency_ms"]["generation"]["mean"] >= 0.0
    assert metrics["counts"] == {
        "n_queries": 4, "n_in_split": 4, "n_answerable_available": 2,
        "n_unanswerable_available": 2, "n_answerable": 2, "n_unanswerable": 2,
        "n_evaluated": 4, "skipped": {"missing_relevance": 0, "no_relevant_chunks": 0},
    }
    settings = metrics["settings"]
    assert settings["generator_model"] == "fake-llm" and settings["max_context_chunks"] == 2
    assert settings["semantic_similarity"] is True and settings["seed"] == 42
    # 4 answers + 2 correctness + 4 faithfulness calls on one shared client, counted once
    assert len(llm.calls) == 10
    assert metrics["llm_usage"] == {"usage_totals": {"calls": 10, "prompt_tokens": 100,
                                                     "latency_ms": 0.0},
                                    "cache": {"generator": None, "judge": None}}
    json.dumps(records)


def test_contextual_precision_is_rank_aware_average_precision():
    assert context_metrics(["gold", "d2", "d3", "d4", "d5"], ["gold"]) == {
        "contextual_recall": 1.0, "contextual_precision": 1.0}
    assert context_metrics(["d1", "d2", "d3", "d4", "gold"], ["gold"]) == {
        "contextual_recall": 1.0, "contextual_precision": 0.2}
    assert context_metrics(["gold_a", "d2", "gold_b", "d4"], ["gold_a", "gold_b"]) == {
        "contextual_recall": 1.0, "contextual_precision": pytest.approx((1 / 1 + 2 / 3) / 2)}
    assert context_metrics(["gold_a"], ["gold_a", "gold_b"]) == {
        "contextual_recall": 0.5, "contextual_precision": 1.0}
    assert context_metrics(["d1", "d2"], ["gold"]) == {
        "contextual_recall": 0.0, "contextual_precision": 0.0}


def test_rag_sampling_is_deterministic_with_seed():
    answerable, unanswerable = pools(12, 12)
    rel = {q.query_id: relevance(q, [cid("docA", 1)]) for q in answerable}

    def run(seed: int, order: int = 1) -> list[str]:
        llm = FakeLLM(responder())
        evaluator = RAGEvaluator(FakeRetriever(), AnswerGenerator(llm), LLMJudge(llm))
        records, metrics = evaluator.evaluate((answerable + unanswerable)[::order], rel,
                                              sample_size=5, include_unanswerable_fraction=0.4,
                                              seed=seed, progress=False)
        assert (metrics["counts"]["n_answerable"], metrics["counts"]["n_unanswerable"]) == (3, 2)
        return [r["query_id"] for r in records]

    assert run(3) == run(3) == run(3, order=-1)
    assert run(3) != run(4)


def test_judges_receive_exactly_the_selected_context_chunks():
    queries, rel, retriever, generator, judge, llm = rag_setup(max_context_chunks=3)
    records, _ = RAGEvaluator(retriever, generator, judge).evaluate(
        queries, rel, include_unanswerable_fraction=0.5, progress=False)

    assert len(judge.faithfulness_calls) == 4
    for (question, generated, chunks), record in zip(judge.faithfulness_calls, records,
                                                     strict=True):
        assert question == record["question"] and generated == record["answer"]
        assert [c.chunk_id for c in chunks] == record["retrieved_chunk_ids"][:3]
        assert [c.chunk_id for c in chunks] == record["context_chunk_ids"]
    # correctness judge: answerable queries only, with their gold answer texts
    by_id = {q.query_id: q for q in queries}
    assert [(q, golds) for q, golds, _ in judge.correctness_calls] == [
        (by_id[qid].question_for(STYLE), by_id[qid].answer_texts) for qid in ("a1", "a2")]


def test_generator_never_receives_annotation_data():
    queries, rel, retriever, generator, judge, llm = rag_setup()
    records, _ = RAGEvaluator(retriever, generator, judge).evaluate(
        queries, rel, include_unanswerable_fraction=0.5, progress=False)

    by_question = {r["question"]: r for r in records}
    assert len(generator.calls) == 4
    for args, kwargs in generator.calls:
        assert kwargs == {} and len(args) == 2
        question, chunks = args
        assert all(isinstance(c, RetrievedChunk) for c in chunks)
        assert [c.chunk_id for c in chunks] == by_question[question]["retrieved_chunk_ids"]

    gold_markers = [text for q in queries for text in q.answer_texts]
    gold_markers += [aid for q in queries for aid in q.annotation_ids]
    answer_prompts = llm.prompts(ANSWER_SYSTEM_PROMPT)
    assert len(answer_prompts) == 4 and len(gold_markers) == 4
    for prompt in answer_prompts:
        assert not [m for m in gold_markers if m in prompt]
    # the faithfulness judge sees question, context and the generated answer (which for a1
    # legitimately repeats the gold text) but no gold data of its own
    for prompt in llm.prompts(FAITHFULNESS_JUDGE_PROMPT):
        assert not [m for m in gold_markers if m in prompt.split("GENERATED ANSWER:")[0]]
    # only the correctness judge sees gold answer texts
    correctness_prompts = llm.prompts(CORRECTNESS_JUDGE_PROMPT)
    assert any("GOLDTEXT a2" in p for p in correctness_prompts)
    # the retriever saw only question text and retrieval settings
    assert all(set(c) == {"question", "mode", "use_reranker", "top_k", "document_id"}
               and c["document_id"] is None for c in retriever.calls)


@pytest.mark.parametrize("failing", [ANSWER_SYSTEM_PROMPT, CORRECTNESS_JUDGE_PROMPT,
                                     FAITHFULNESS_JUDGE_PROMPT])
def test_missing_api_key_error_propagates(failing):
    queries, rel, retriever, *_ = rag_setup()
    base = responder()

    def respond(system: str, user: str) -> dict:
        if system == failing:
            raise MissingAPIKeyError("DEEPSEEK_API_KEY is not set")
        return base(system, user)

    llm = FakeLLM(respond)
    evaluator = RAGEvaluator(retriever, AnswerGenerator(llm), LLMJudge(llm))
    with pytest.raises(MissingAPIKeyError):
        evaluator.evaluate(queries, rel, include_unanswerable_fraction=0.5, progress=False)


VALID_ID = cid("docU", 1)
FABRICATED = "The agreement renews automatically for 5 years."


@pytest.mark.parametrize(("reply", "outcome", "model_answer"), [
    (supported("Delaware law.", [VALID_ID]), "answered", "Delaware law."),
    ({"answer": INSUFFICIENT_EVIDENCE_MESSAGE, "supported": False, "source_chunk_ids": []},
     "abstained", INSUFFICIENT_EVIDENCE_MESSAGE),
    ({"answer": "Not stated in these passages.", "supported": "false"}, "abstained",
     "Not stated in these passages."),
    (supported(INSUFFICIENT_EVIDENCE_MESSAGE, [VALID_ID]), "abstained",
     INSUFFICIENT_EVIDENCE_MESSAGE),                       # contradiction, but it declines
    (supported(FABRICATED, ["made_up"]), "uncited_answer", FABRICATED),
    (supported(FABRICATED, []), "uncited_answer", FABRICATED),
    (supported("   ", [VALID_ID]), "failed", ""),
    ({"answer": 5, "supported": True, "source_chunk_ids": [VALID_ID]}, "failed", None),
    ({"answer": "Delaware law.", "supported": "maybe"}, "failed", "Delaware law."),
    ({"supported": True, "source_chunk_ids": [VALID_ID]}, "failed", None),
    (["not", "an", "object"], "failed", None),
    (LLMError("DeepSeek gave no valid JSON object after 3 attempt(s)"), "failed", None),
    (LLMError("truncated JSON: finish_reason='length'",       # the call failed: not an answer
              raw_text=json.dumps(supported("Delaware law.", [VALID_ID]))),
     "failed", "Delaware law."),
])
@pytest.mark.parametrize("answerable", [False, True])
def test_answer_outcome_separates_model_decisions_from_failures(reply, outcome, model_answer,
                                                                answerable):
    q = query("x1", "docU", answerable=answerable)
    rel = {"x1": relevance(q, [VALID_ID])} if answerable else {}
    traces = {q.question_for(STYLE): {"final": [VALID_ID, cid("docU", 2)]}}
    llm = FakeLLM(responder(answers={q.question_for(STYLE): reply}))
    judge = SpyJudge(llm)
    sampling = {} if answerable else {"sample_size": 2, "include_unanswerable_fraction": 0.5}
    records, metrics = RAGEvaluator(FakeRetriever(traces), AnswerGenerator(llm), judge).evaluate(
        [q], rel, progress=False, **sampling)

    (record,) = records
    assert (record["answer_outcome"], record["model_answer"]) == (outcome, model_answer)
    assert record["abstained"] is (outcome == "abstained")
    assert record["supported"] is (outcome == "answered")
    expected_raw = reply.raw_text if isinstance(reply, LLMError) else json.dumps(reply)
    assert record["raw_response"] == expected_raw
    if outcome == "failed":                                  # no model decision to judge
        assert record["faithfulness"] is None and judge.faithfulness_calls == []
    else:
        judged = model_answer if outcome == "uncited_answer" else record["answer"]
        assert [call[1] for call in judge.faithfulness_calls] == [judged]
    generation = metrics["generation"]
    assert generation["answer_outcomes"][outcome] == 1
    assert generation["generation_failure_rate"] == float(outcome == "failed")
    decided = None if outcome == "failed" else float(outcome == "abstained")
    rate = "false_abstention_rate" if answerable else "abstention_accuracy"
    assert generation[rate] == decided


def test_abstention_metrics_exclude_failures_and_count_uncited_answers():
    """Before the fix, every non-supported record counted as an abstention (accuracy 1.0) and
    a replaced fabricated answer was judged as the insufficient-evidence message (no
    hallucination)."""
    u_fail, u_uncited, u_abstain = (query(f"u_{name}", f"doc{doc}", answerable=False)
                                    for name, doc in (("fail", "P"), ("uncited", "Q"),
                                                      ("abstain", "R")))
    a_fail, a_abstain, a_ok = (query(f"a_{name}", f"doc{doc}")
                               for name, doc in (("fail", "S"), ("abstain", "T"), ("ok", "V")))
    queries = [u_fail, u_uncited, u_abstain, a_fail, a_abstain, a_ok]
    rel = {q.query_id: relevance(q, [cid(q.document_id, 1)]) for q in (a_fail, a_abstain, a_ok)}
    traces = {q.question_for(STYLE): {"final": [cid(q.document_id, 1)]} for q in queries}
    answers = {
        u_fail.question_for(STYLE): LLMError("DeepSeek request timed out"),
        a_fail.question_for(STYLE): LLMError("DeepSeek request timed out"),
        u_uncited.question_for(STYLE): supported(FABRICATED, ["made_up"]),
        a_ok.question_for(STYLE): supported("GOLDTEXT a_ok alpha beta", [cid("docV", 1)]),
    }
    llm = FakeLLM(responder(answers=answers, faithfulness={FABRICATED: (1, [FABRICATED])}))
    records, metrics = RAGEvaluator(FakeRetriever(traces), AnswerGenerator(llm),
                                    LLMJudge(llm)).evaluate(
        queries, rel, include_unanswerable_fraction=0.5, progress=False)

    by_id = {r["query_id"]: r for r in records}
    assert {qid: r["answer_outcome"] for qid, r in by_id.items()} == {
        "a_abstain": "abstained", "a_fail": "failed", "a_ok": "answered",
        "u_abstain": "abstained", "u_fail": "failed", "u_uncited": "uncited_answer"}
    assert by_id["u_uncited"]["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert by_id["u_uncited"]["faithfulness"]["unsupported_claims"] == [FABRICATED]
    generation = metrics["generation"]
    assert generation["answer_outcomes"] == {"answered": 1, "abstained": 2,
                                             "uncited_answer": 1, "failed": 2}
    assert generation["abstention_accuracy"] == 0.5      # u_abstain yes, u_uncited no
    assert generation["false_abstention_rate"] == 0.5    # a_abstain yes, a_ok no
    assert generation["generation_failure_rate"] == pytest.approx(2 / 6)
    assert generation["parse_error_rate"] == 0.5         # 2 failed + 1 uncited
    assert generation["n_faithfulness_judged"] == 4      # failed records are not judged
    assert generation["hallucination_rate"] == 0.25      # the uncited fabricated answer


class UsageLLM(FakeLLM):
    """FakeLLM whose ``last_usage`` carries the call latency, as DeepSeekClient's does."""

    last_usage = {"latency_ms": 1234.5}


@pytest.mark.parametrize(("llm_class", "cached_latency"), [(UsageLLM, 1234.5), (FakeLLM, None)])
def test_generation_latency_of_a_cached_answer_is_the_original_call_latency(
        tmp_path, llm_class, cached_latency):
    queries, rel, retriever, *_ = rag_setup()
    inner = llm_class(responder())

    def run() -> tuple[list[dict], dict]:
        llm = CachedLLMClient(inner, tmp_path / "llm_cache")
        return RAGEvaluator(retriever, AnswerGenerator(llm), LLMJudge(llm)).evaluate(
            queries, rel, progress=False)                  # 2 answerable queries

    first_records, first = run()
    assert [r["llm_from_cache"] for r in first_records] == [
        {"generation": False, "correctness": False, "faithfulness": False}] * 2
    assert all(0.0 <= r["latency_ms"]["generation"] < 1000.0 for r in first_records)
    assert first["latency_ms"]["generation"]["n"] == 2

    second_records, second = run()                         # served from the cache
    assert [r["llm_from_cache"] for r in second_records] == [
        {"generation": True, "correctness": True, "faithfulness": True}] * 2
    if cached_latency is None:                             # unknown: left out, not a disk read
        assert all("generation" not in r["latency_ms"] for r in second_records)
        assert "generation" not in second["latency_ms"]
    else:
        assert [r["latency_ms"]["generation"] for r in second_records] == [cached_latency] * 2
        assert second["latency_ms"]["generation"] == {
            "n": 2, "mean": cached_latency, "p50": cached_latency, "p95": cached_latency}
    assert second["latency_ms"]["total"]["n"] == 2


def test_cache_stats_with_one_wrapper_shared_by_generator_and_judge(tmp_path):
    queries, rel, retriever, *_ = rag_setup()
    inner = FakeLLM(responder())

    def run() -> dict:
        llm = CachedLLMClient(inner, tmp_path / "llm_cache")
        _, metrics = RAGEvaluator(retriever, AnswerGenerator(llm), LLMJudge(llm)).evaluate(
            queries, rel, progress=False)                  # 2 queries x 3 calls
        return metrics["llm_usage"]

    first = run()
    assert first == {"usage_totals": {"calls": 6, "prompt_tokens": 60, "latency_ms": 0.0},
                     "cache": {"generator": {"hits": 0, "misses": 2},
                               "judge": {"hits": 0, "misses": 4}}}
    second = run()
    assert second["usage_totals"]["calls"] == 0 and len(inner.calls) == 6
    assert second["cache"] == {"generator": {"hits": 2, "misses": 0},
                               "judge": {"hits": 4, "misses": 0}}


def test_rag_without_judge_or_embedder_and_judge_failures():
    queries, rel, retriever, generator, _, llm = rag_setup()
    records, metrics = RAGEvaluator(retriever, generator).evaluate(
        queries, rel, include_unanswerable_fraction=0.5, progress=False)
    assert all(r["correctness"] is None and r["faithfulness"] is None for r in records)
    assert all(r["semantic_similarity"] is None for r in records)
    generation = metrics["generation"]
    assert generation["correctness_mean"] is None and generation["hallucination_rate"] is None
    assert generation["semantic_similarity"] is None and generation["exact_match"] == 0.5
    assert metrics["settings"]["judge_model"] is None
    assert set(metrics["llm_usage"]["cache"]) == {"generator"}

    queries, rel, retriever, generator, judge, llm = rag_setup(
        correctness={"": "not a score"}, faithfulness={"": (None, ["claim"])})
    _, metrics = RAGEvaluator(retriever, generator, judge).evaluate(
        queries, rel, include_unanswerable_fraction=0.5, progress=False)
    generation = metrics["generation"]
    assert (generation["n_correctness_judged"], generation["n_correctness_failed"]) == (0, 2)
    assert (generation["n_faithfulness_judged"], generation["n_faithfulness_failed"]) == (0, 4)
    assert generation["correctness_labels"] == {} and generation["faithfulness_mean"] is None


def test_llm_usage_is_a_per_run_delta_and_reports_cache_stats():
    queries, rel, retriever, _, _, _ = rag_setup()
    llm = FakeLLM(responder())
    llm.chat_json(ANSWER_SYSTEM_PROMPT, "earlier call outside the run")
    llm.stats = {"hits": 5, "misses": 1}
    evaluator = RAGEvaluator(retriever, AnswerGenerator(llm), LLMJudge(llm))
    _, metrics = evaluator.evaluate(queries, rel, progress=False)   # 2 answerable queries
    usage = metrics["llm_usage"]
    assert usage["usage_totals"]["calls"] == 2 * 3                  # answer + 2 judges each
    assert usage["cache"] == {"generator": {"hits": 0, "misses": 0},
                              "judge": {"hits": 0, "misses": 0}}


def test_llm_usage_with_cached_wrappers_sharing_one_client(tmp_path):
    queries, rel, retriever, *_ = rag_setup()
    inner = FakeLLM(responder())

    def run() -> tuple[list[dict], dict]:
        generator_llm = CachedLLMClient(inner, tmp_path / "llm_cache")
        judge_llm = CachedLLMClient(inner, tmp_path / "llm_cache")
        evaluator = RAGEvaluator(retriever, AnswerGenerator(generator_llm), LLMJudge(judge_llm))
        return evaluator.evaluate(queries, rel, progress=False)   # 2 answerable queries

    first_records, first = run()
    assert first["llm_usage"] == {
        "usage_totals": {"calls": 6, "prompt_tokens": 60, "latency_ms": 0.0},
        "cache": {"generator": {"hits": 0, "misses": 2}, "judge": {"hits": 0, "misses": 4}},
    }
    second_records, second = run()                  # offline re-run served from the cache
    assert second["llm_usage"]["usage_totals"]["calls"] == 0 and len(inner.calls) == 6
    assert second["llm_usage"]["cache"] == {"generator": {"hits": 2, "misses": 0},
                                            "judge": {"hits": 4, "misses": 0}}
    assert second_records[0]["answer"] == first_records[0]["answer"]
    assert second["generation"] == first["generation"]


def test_generation_summary_empty():
    summary = generation_summary([])
    assert summary["n"] == 0 and summary["exact_match"] is None
    assert summary["abstention_accuracy"] is None and summary["parse_error_rate"] is None


# --------------------------------------------------------------------------- #
# write_run
# --------------------------------------------------------------------------- #

@pytest.fixture()
def cfg(monkeypatch) -> dict:
    """Real configs with fake secrets (the local .env is not read)."""
    monkeypatch.setattr(config_module, "_load_dotenv", lambda: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY)
    monkeypatch.setenv("QDRANT_API_KEY", FAKE_QDRANT_KEY)
    loaded = load_config()
    assert loaded["generation"]["api_key"] == FAKE_KEY
    return loaded


def test_write_run_files_and_metadata(cfg, tmp_path):
    queries, rel, retriever, generator, judge, _ = rag_setup()
    records, metrics = RAGEvaluator(retriever, generator, judge).evaluate(
        queries, rel, include_unanswerable_fraction=0.5, split="dev", progress=False)
    records[0]["answer"] = f"leaked {FAKE_KEY}"          # scrubbed even outside the config

    path = write_run("rag_dev", cfg, records, metrics,
                     extra={"note": f"key={FAKE_KEY}", "cfg_copy": cfg}, outputs_dir=tmp_path)

    run_id = path.stem
    assert path == tmp_path / "metrics" / f"{run_id}.json" and run_id.startswith("rag_dev_")
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert set(meta) == {"run_id", "timestamp", "git_commit", "config", "models", "split",
                         "scope", "query_style", "strategy", "mode", "reranked", "counts",
                         "metrics", "extra"}
    assert meta["run_id"] == run_id and meta["git_commit"]
    assert meta["models"] == {"embedding": cfg["embedding"]["model"],
                              "reranker": cfg["reranker"]["model"],
                              "llm": cfg["generation"]["model"]}
    assert (meta["split"], meta["scope"], meta["query_style"], meta["strategy"], meta["mode"],
            meta["reranked"]) == ("dev", "global", STYLE, "clause", "hybrid", True)
    assert meta["counts"] == metrics["counts"]
    assert meta["metrics"]["generation"] == json.loads(json.dumps(metrics["generation"]))
    assert meta["config"]["generation"]["api_key"] == "***"
    assert meta["config"]["qdrant"]["api_key"] == "***"
    assert meta["extra"]["note"] == "key=***"

    predictions = (tmp_path / "predictions" / f"{run_id}.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in predictions.splitlines()]
    assert [r["query_id"] for r in rows] == [r["query_id"] for r in records]
    assert rows[0]["answer"] == "leaked ***"

    analysis = json.loads((tmp_path / "error_analysis" / f"{run_id}.json").read_text())
    assert analysis["run_id"] == run_id and "samples" in analysis
    assert analysis["counts"] == metrics["error_analysis"]["counts"]

    for sub in OUTPUT_SUBDIRS:
        for file in (tmp_path / sub).iterdir():
            text = file.read_text(encoding="utf-8")
            assert FAKE_KEY not in text and FAKE_QDRANT_KEY not in text


def test_write_run_retrieval_only_unique_ids_and_bad_names(cfg, tmp_path):
    queries, rel, retriever = two_query_setup()
    records, metrics = RetrievalEvaluator(retriever).evaluate(
        queries, rel, "sparse", use_reranker=False, progress=False)
    first = write_run("retrieval_sparse", cfg, records, metrics, outputs_dir=tmp_path)
    second = write_run("retrieval_sparse", cfg, records, metrics, outputs_dir=tmp_path)
    assert first != second and first.exists() and second.exists()
    meta = json.loads(first.read_text(encoding="utf-8"))
    assert meta["models"]["reranker"] is None and meta["models"]["llm"] is None
    assert meta["mode"] == "sparse" and meta["extra"] == {}
    assert len(list((tmp_path / "predictions").iterdir())) == 2
    for bad in ("", "../escape", "a/b", " spaced"):
        with pytest.raises(ValueError, match="run_name"):
            write_run(bad, cfg, records, metrics, outputs_dir=tmp_path)


def files_under(root: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_write_run_serialises_everything_before_writing_and_writes_metrics_last(
        cfg, tmp_path, monkeypatch):
    queries, rel, retriever = two_query_setup()
    records, metrics = RetrievalEvaluator(retriever).evaluate(
        queries, rel, "sparse", use_reranker=False, progress=False)
    write_run("atomic", cfg, records, metrics, outputs_dir=tmp_path)
    before = files_under(tmp_path)

    unserialisable = [records[0], {**records[1], "debug": object()}]
    with pytest.raises(TypeError, match="not JSON serializable"):
        write_run("atomic", cfg, unserialisable, metrics, outputs_dir=tmp_path)
    assert files_under(tmp_path) == before                # no partial run, no temp files
    with pytest.raises(TypeError):
        write_run("fresh", cfg, unserialisable, metrics, outputs_dir=tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()

    real_replace = os.replace

    def replace_failing_for_metrics(src: str, dst: str | Path) -> None:
        if Path(dst).parent.name == "metrics":
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace_failing_for_metrics)
    late = tmp_path / "late"
    with pytest.raises(OSError, match="disk full"):
        write_run("late", cfg, records, metrics, outputs_dir=late)
    assert list((late / "metrics").iterdir()) == []       # no metrics file => run incomplete
    assert len(list((late / "predictions").iterdir())) == 1
    assert not [p for p in late.rglob("*") if p.name.startswith(".")]


def _reject_constant(constant: str) -> None:
    raise ValueError(f"non-standard JSON constant {constant}")


def test_write_run_writes_non_finite_numbers_as_null(cfg, tmp_path, caplog):
    queries, rel, retriever = two_query_setup()
    records, metrics = RetrievalEvaluator(retriever).evaluate(
        queries, rel, "sparse", use_reranker=False, progress=False)
    metrics = {**metrics, "degenerate": float("nan"), "series": (1.0, float("inf"))}
    records[0]["numpy"] = {"nan": np.float32("nan"), "half": np.float64(0.5),
                           "flag": np.bool_(True), "ids": {"b", "a"}}

    with caplog.at_level("WARNING", logger="src.evaluation.evaluator"):
        path = write_run("nan", cfg, records, metrics, outputs_dir=tmp_path)

    assert "wrote 3 non-finite number(s) as null" in caplog.text
    meta = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    assert meta["metrics"]["degenerate"] is None and meta["metrics"]["series"] == [1.0, None]
    lines = (tmp_path / "predictions" / f"{path.stem}.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line, parse_constant=_reject_constant) for line in lines.splitlines()]
    assert rows[0]["numpy"] == {"nan": None, "half": 0.5, "flag": True, "ids": ["a", "b"]}
    json.loads((tmp_path / "error_analysis" / f"{path.stem}.json").read_text(encoding="utf-8"),
               parse_constant=_reject_constant)
