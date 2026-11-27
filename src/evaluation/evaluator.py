"""Retrieval and end-to-end RAG evaluation against CUAD ground truth (spec section 7).

Leakage rules (spec section 0):
* the retriever receives only the query text, mode, reranker flag and depth, plus the gold
  document id in the ``scope="contract"`` diagnostic only (``"global"`` passes None);
* the generator receives only the query text and the retrieved chunks;
* ground truth is read only after retrieval (and generation) for that query has finished;
  of the LLM calls, only the correctness judge sees gold answer texts.
"""
from __future__ import annotations

import json
import math
import numbers
import os
import random
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar, get_args

import numpy as np
from pydantic import BaseModel
from tqdm import tqdm

from src.config import redacted, resolve_path
from src.data.schemas import (
    CHUNKING_STRATEGY,
    BenchmarkQuery,
    ChunkRelevance,
    GeneratedAnswer,
    QueryStyle,
    RetrievalMode,
    RetrievalResult,
    RetrievalScope,
    RetrievedChunk,
    Split,
)
from src.evaluation import error_analysis
from src.evaluation.generation_metrics import (
    PassageEncoder,
    cuad_jaccard_match,
    exact_match,
    semantic_similarity,
    token_f1,
)
from src.evaluation.llm_judge import LLMJudge
from src.evaluation.retrieval_metrics import aggregate, compute_query_metrics
from src.generation.answer_generator import (
    AnswerGenerator,
    coerce_ids,
    parse_bool,
    states_insufficient_evidence,
)
from src.generation.llm_client import LLMClient, LLMError, parse_json_object
from src.utils.io import ensure_dir
from src.utils.logging import get_logger
from src.utils.run_meta import git_commit, run_id, utc_timestamp

logger = get_logger(__name__)

T = TypeVar("T")

DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10)
SCOPES: tuple[str, ...] = get_args(RetrievalScope)
QUERY_STYLES: tuple[str, ...] = get_args(QueryStyle)
SPLITS: tuple[str, ...] = get_args(Split)
ANSWER_METRICS: tuple[str, ...] = (
    "exact_match", "token_f1", "cuad_jaccard_match", "semantic_similarity",
)
CONTEXT_METRICS: tuple[str, ...] = ("contextual_recall", "contextual_precision")
#: How the model responded to one answer request (see ``answer_outcome``).
ANSWER_OUTCOMES: tuple[str, ...] = ("answered", "abstained", "uncited_answer", "failed")
#: LLM calls of each RAG role, as keyed in a record's ``llm_from_cache``.
CACHE_ROLE_CALLS: dict[str, tuple[str, ...]] = {
    "generator": ("generation",), "judge": ("correctness", "faithfulness"),
}
OUTPUT_SUBDIRS: tuple[str, ...] = ("metrics", "predictions", "error_analysis")
_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class Retriever(Protocol):
    """What the evaluators need from ``HybridRetriever``."""

    def retrieve(self, question: str, mode: RetrievalMode = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None, document_id: str | None = None) -> RetrievalResult: ...


@dataclass
class _Pools:
    """Queries of one split, partitioned by whether they can be scored."""

    n_queries: int
    n_in_split: int
    answerable: list[BenchmarkQuery]      # answerable with >= 1 relevant chunk
    unanswerable: list[BenchmarkQuery]
    skipped: dict[str, int]               # answerable but unscorable, by reason


def _partition(queries: Iterable[BenchmarkQuery], relevance_by_query: Mapping[str, ChunkRelevance],
               split: str | None) -> _Pools:
    queries = list(queries)
    in_split = [q for q in queries if split is None or q.split == split]
    if queries and not in_split:
        logger.warning("none of the %d queries is in split %r", len(queries), split)
    answerable: list[BenchmarkQuery] = []
    unanswerable: list[BenchmarkQuery] = []
    skipped = {"missing_relevance": 0, "no_relevant_chunks": 0}
    for query in in_split:
        relevance = relevance_by_query.get(query.query_id)
        if relevance is not None and relevance.query_id != query.query_id:
            raise ValueError(f"relevance under key {query.query_id} is for query "
                             f"{relevance.query_id}")
        if relevance is not None and relevance.document_id != query.document_id:
            raise ValueError(f"relevance for {query.query_id} is for document "
                             f"{relevance.document_id}, the query for {query.document_id}")
        if not query.is_answerable:
            unanswerable.append(query)
        elif relevance is None:
            skipped["missing_relevance"] += 1
        elif not relevance.relevant_chunk_ids:
            skipped["no_relevant_chunks"] += 1
        else:
            answerable.append(query)
    if any(skipped.values()):
        logger.warning("answerable queries not scorable for retrieval: %s", skipped)
    return _Pools(len(queries), len(in_split), answerable, unanswerable, skipped)


def _chunking_strategy(relevance_by_query: Mapping[str, ChunkRelevance]) -> str | None:
    strategies = {r.chunking_strategy for r in relevance_by_query.values()}
    if len(strategies) > 1:
        raise ValueError(f"relevance mixes chunking strategies: {sorted(strategies)}")
    return next(iter(strategies), None)


def _check_options(scope: str, query_style: str, split: str | None) -> None:
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    if query_style not in QUERY_STYLES:
        raise ValueError(f"query_style must be one of {QUERY_STYLES}, got {query_style!r}")
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS} or None, got {split!r}")


def _chunk_ids(chunks: Sequence[RetrievedChunk]) -> list[str]:
    return [chunk.chunk_id for chunk in chunks]


def latency_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """{stage: {"n", "mean", "p50", "p95"}} over the records' ``latency_ms`` dicts.

    ``n`` is the number of records that report the stage.
    """
    stages: dict[str, list[float]] = {}
    for record in records:
        for stage, ms in record.get("latency_ms", {}).items():
            stages.setdefault(stage, []).append(float(ms))
    return {stage: {"n": len(values), "mean": float(np.mean(values)),
                    "p50": float(np.percentile(values, 50)),
                    "p95": float(np.percentile(values, 95))}
            for stage, values in stages.items()}


class RetrievalEvaluator:
    """Scores a retriever's final ranked lists against chunk-level CUAD ground truth.

    ``retrieval_depth`` is the ``top_k`` requested per query (>= max(ks)). ``error_k`` is the
    cutoff for error classification. ``fused_top_k`` is the reranker candidate pool used by
    error analysis; None reads ``retriever.cfg["fused_top_k"]`` when the retriever has one.
    """

    def __init__(self, retriever: Retriever, ks: Iterable[int] = DEFAULT_KS,
                 retrieval_depth: int = 10, error_k: int = 5,
                 fused_top_k: int | None = None) -> None:
        self.ks = tuple(ks)
        if not self.ks or min(self.ks) < 1:
            raise ValueError(f"ks must be non-empty positive cutoffs, got {self.ks}")
        if retrieval_depth < max(self.ks):
            raise ValueError(f"retrieval_depth ({retrieval_depth}) must be >= max(ks)")
        if error_k < 1:
            raise ValueError(f"error_k must be >= 1, got {error_k}")
        cfg = getattr(retriever, "cfg", None)
        if fused_top_k is None and isinstance(cfg, Mapping):
            fused_top_k = cfg.get("fused_top_k")
        self.retriever = retriever
        self.retrieval_depth = retrieval_depth
        self.error_k = error_k
        self.fused_top_k = fused_top_k
        self.metric_keys = tuple(compute_query_metrics([], [], [], [], None, self.ks))

    def evaluate(self, queries: Iterable[BenchmarkQuery],
                 relevance_by_query: Mapping[str, ChunkRelevance], mode: RetrievalMode,
                 use_reranker: bool, scope: RetrievalScope = "global",
                 query_style: QueryStyle = "natural_with_contract", limit: int | None = None,
                 progress: bool = True, *,
                 split: Split | None = None) -> tuple[list[dict], dict[str, Any]]:
        """Retrieve and score every scorable query; returns (per-query records, aggregate).

        Scorable = answerable with a ChunkRelevance listing >= 1 relevant chunk; the others
        are counted under ``counts["skipped"]`` by reason. ``split`` (keyword-only; a Split
        value or None) keeps only that split's queries; ``limit`` keeps the first ``limit``
        scorable queries in input order.
        """
        _check_options(scope, query_style, split)
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be >= 0 or None, got {limit}")
        pools = _partition(queries, relevance_by_query, split)
        strategy = _chunking_strategy(relevance_by_query)
        selected = pools.answerable if limit is None else pools.answerable[:limit]
        records = []
        for query in tqdm(selected, desc=f"retrieval[{mode}]", disable=not progress):
            record, _ = self.run_query(query, relevance_by_query[query.query_id], mode,
                                       use_reranker, scope, query_style)
            record["error"] = self.classify(record)
            records.append(record)
        counts = {
            "n_queries": pools.n_queries, "n_in_split": pools.n_in_split,
            "n_scorable": len(pools.answerable), "n_evaluated": len(records),
            "skipped": {"unanswerable": len(pools.unanswerable), **pools.skipped},
        }
        settings = {
            "mode": mode, "reranked": use_reranker, "scope": scope, "query_style": query_style,
            "split": split, "strategy": strategy,
            "ks": list(self.ks), "retrieval_depth": self.retrieval_depth,
            "error_k": self.error_k, "fused_top_k": self.fused_top_k, "limit": limit,
        }
        return records, self.summarize(records, counts, settings)

    def run_query(self, query: BenchmarkQuery, relevance: ChunkRelevance | None,
                  mode: RetrievalMode, use_reranker: bool, scope: RetrievalScope,
                  query_style: QueryStyle) -> tuple[dict, RetrievalResult]:
        """Retrieve for one query, then build its record (metrics only if it has relevance)."""
        question = query.question_for(query_style)
        result = self.retriever.retrieve(
            question, mode=mode, use_reranker=use_reranker, top_k=self.retrieval_depth,
            document_id=query.document_id if scope == "contract" else None)
        # Retrieval for this query is complete: ground truth may be read from here on.
        retrieved_ids = _chunk_ids(result.chunks)
        retrieved_docs = [chunk.document_id for chunk in result.chunks]
        relevant = list(relevance.relevant_chunk_ids) if relevance else []
        containing = list(relevance.span_containing_chunk_ids) if relevance else []
        record: dict[str, Any] = {
            "query_id": query.query_id,
            "document_id": query.document_id,
            "category": query.category,
            "question": question,
            "mode": result.mode,
            "reranked": result.reranked,
            "scope": result.scope,
            "retrieved_chunk_ids": retrieved_ids,
            "retrieved_document_ids": retrieved_docs,
            "dense_ids": _chunk_ids(result.dense_results),
            "sparse_ids": _chunk_ids(result.sparse_results),
            "rrf_ids": _chunk_ids(result.rrf_results),
            "reranked_ids": _chunk_ids(result.reranked_results),
            "relevant_chunk_ids": relevant,
            "span_containing_chunk_ids": containing,
            "spans_split_across_chunks": bool(relevance and relevance.spans_split_across_chunks),
            "alignment_errors": relevance.alignment_errors if relevance else 0,
        }
        if relevant:
            record.update(compute_query_metrics(retrieved_ids, retrieved_docs, relevant,
                                                containing, query.document_id, self.ks))
        record["latency_ms"] = dict(result.latency_ms)
        return record, result

    def classify(self, record: dict) -> dict:
        return error_analysis.classify(record, k=self.error_k, fused_top_k=self.fused_top_k)

    def summarize(self, records: Sequence[dict], counts: dict,
                  settings: dict) -> dict[str, Any]:
        """Retrieval metric means (records with relevant chunks), latency stats, error
        analysis summary (without samples), counts and settings."""
        scored = [{"relevant_chunk_ids": r["relevant_chunk_ids"],
                   **{key: r[key] for key in self.metric_keys}}
                  for r in records if r["relevant_chunk_ids"]]
        metrics = aggregate(scored)
        metrics["latency_ms"] = latency_summary(records)
        analysis = error_analysis.analyze(list(records), k=self.error_k,
                                          fused_top_k=self.fused_top_k)
        analysis.pop("samples")
        metrics["error_analysis"] = analysis
        metrics["counts"] = counts
        metrics["settings"] = settings
        return metrics


def sample_queries(answerable: Sequence[BenchmarkQuery], unanswerable: Sequence[BenchmarkQuery],
                   sample_size: int | None, unanswerable_fraction: float,
                   seed: int) -> tuple[list[BenchmarkQuery], list[BenchmarkQuery]]:
    """Seeded (answerable, unanswerable) sample, each sorted by query_id.

    With ``sample_size`` the sample has ``round(sample_size * unanswerable_fraction)``
    unanswerable queries and the rest answerable; with None it keeps every answerable query
    and adds unanswerable ones so they make up ``unanswerable_fraction`` of the total. A pool
    smaller than its quota is taken whole. Each pool is sorted by query_id and drawn with its
    own ``random.Random(seed)``, so the result does not depend on input order.
    """
    if sample_size is not None and sample_size < 0:
        raise ValueError(f"sample_size must be >= 0 or None, got {sample_size}")
    if not 0.0 <= unanswerable_fraction < 1.0:
        raise ValueError(f"unanswerable_fraction must be in [0, 1), got {unanswerable_fraction}")
    if sample_size is None:
        n_answerable = len(answerable)
        n_unanswerable = round(n_answerable * unanswerable_fraction / (1 - unanswerable_fraction))
    else:
        n_unanswerable = round(sample_size * unanswerable_fraction)
        n_answerable = sample_size - n_unanswerable
    return (_draw(answerable, n_answerable, seed), _draw(unanswerable, n_unanswerable, seed))


def _draw(pool: Sequence[BenchmarkQuery], n: int, seed: int) -> list[BenchmarkQuery]:
    ordered = sorted(pool, key=lambda q: q.query_id)
    if n >= len(ordered):
        return ordered
    return sorted(random.Random(seed).sample(ordered, n), key=lambda q: q.query_id)


def _mean(values: Iterable[float | None]) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return math.fsum(kept) / len(kept) if kept else None


def _rate(flags: Iterable[bool]) -> float | None:
    return _mean(float(flag) for flag in flags)


def _hallucinated(faithfulness: Mapping[str, Any]) -> bool:
    return (faithfulness["faithfulness"] <= error_analysis.JUDGE_FAILURE_MAX_SCORE
            or bool(faithfulness["unsupported_claims"]))


def generation_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Generation aggregates of RAG records (rates and means are None with no eligible record).

    Answer metrics, correctness and false abstention use answerable records; abstention
    accuracy uses unanswerable ones; faithfulness, hallucination, invalid-citation,
    parse-error and generation-failure rates use all records. Abstention is the model's own
    decision, so records whose generation ``failed`` (no usable model response) are left out
    of both abstention denominators; ``answer_outcomes`` counts every outcome. Judge failures
    (score None) are counted, not averaged. Hallucination = faithfulness <= 2 or any
    unsupported claim.
    """
    answerable = [r for r in records if r["is_answerable"]]
    unanswerable = [r for r in records if not r["is_answerable"]]
    correctness = [r["correctness"] for r in answerable if r["correctness"] is not None]
    scores = [c["correctness"] for c in correctness if c["correctness"] is not None]
    faithfulness = [r["faithfulness"] for r in records if r["faithfulness"] is not None]
    judged = [f for f in faithfulness if f["faithfulness"] is not None]
    outcomes = Counter(r["answer_outcome"] for r in records)

    def abstention_rate(group: list[Mapping[str, Any]]) -> float | None:
        return _rate(r["abstained"] for r in group if r["answer_outcome"] != "failed")

    return {
        "n": len(records),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        **{name: _mean(r[name] for r in answerable) for name in CONTEXT_METRICS},
        **{name: _mean(r[name] for r in answerable) for name in ANSWER_METRICS},
        "correctness_mean": _mean(scores),
        "correctness_labels": dict(sorted(Counter(c["label"] for c in correctness
                                                  if c["label"] is not None).items())),
        "n_correctness_judged": len(scores),
        "n_correctness_failed": len(correctness) - len(scores),
        "faithfulness_mean": _mean(f["faithfulness"] for f in judged),
        "n_faithfulness_judged": len(judged),
        "n_faithfulness_failed": len(faithfulness) - len(judged),
        "hallucination_rate": _rate(_hallucinated(f) for f in judged),
        "answer_outcomes": {outcome: outcomes[outcome] for outcome in ANSWER_OUTCOMES},
        "abstention_accuracy": abstention_rate(unanswerable),
        "false_abstention_rate": abstention_rate(answerable),
        "generation_failure_rate": _rate(r["answer_outcome"] == "failed" for r in records),
        "invalid_citation_rate": _rate(bool(r["invalid_source_ids"]) for r in records),
        "parse_error_rate": _rate(r["parse_error"] is not None for r in records),
    }


def _model_response(raw: str) -> tuple[str | None, bool | None, list[str]]:
    """(answer text, claimed ``supported``, cited ids) of a raw answer response.

    The answer text is None when the response holds no JSON object with a string ``answer``.
    """
    try:
        parsed = parse_json_object(raw)
    except LLMError:
        return None, None, []
    answer = parsed.get("answer")
    return (answer.strip() if isinstance(answer, str) else None,
            parse_bool(parsed.get("supported")), coerce_ids(parsed.get("source_chunk_ids")))


def answer_outcome(generated: GeneratedAnswer,
                   context_ids: Sequence[str]) -> tuple[str, str | None]:
    """(outcome, the model's own answer text) of one generation, derived from its raw response.

    ``answered``: a validated supported answer. ``abstained``: the model declined
    (``supported`` false, or ``supported`` true with an insufficient-evidence answer), or there
    was no context to send. ``uncited_answer``: the model asserted an answer but cited none of
    ``context_ids``, so the generator replaced it with the insufficient-evidence message.
    ``failed``: the LLM call failed or the response was malformed (no usable model decision).
    The answer text is None when the raw response is not a well-formed answer object.
    """
    model_answer, claimed, cited = _model_response(generated.raw_response)
    if generated.supported:
        return "answered", model_answer
    if generated.parse_error is None:
        return "abstained", model_answer
    if claimed is True and model_answer:
        if states_insufficient_evidence(model_answer):
            return "abstained", model_answer
        if not set(cited) & set(context_ids):
            return "uncited_answer", model_answer
    return "failed", model_answer


def context_metrics(context_ids: Sequence[str],
                    relevant_ids: Sequence[str]) -> dict[str, float | None]:
    """Evidence coverage of the chunks actually shown to the generator.

    ``contextual_recall`` asks how much of the gold evidence was shown.
    ``contextual_precision`` is ranking-aware average precision over the shown context: for
    every relevant chunk in the context, average the precision at that chunk's rank. A single
    gold chunk at rank 1 scores 1.0; the same chunk at rank 5 scores 0.2. Queries without gold
    chunks have no contextual reference and return None for both.
    """
    relevant = set(relevant_ids)
    if not relevant:
        return {"contextual_recall": None, "contextual_precision": None}
    seen: set[str] = set()
    hits = 0
    precision_sum = 0.0
    for rank, chunk_id in enumerate(context_ids, start=1):
        if chunk_id in relevant and chunk_id not in seen:
            seen.add(chunk_id)
            hits += 1
            precision_sum += hits / rank
    return {
        "contextual_recall": hits / len(relevant),
        "contextual_precision": precision_sum / hits if hits else 0.0,
    }


def _numeric(mapping: object) -> dict[str, float] | None:
    if not isinstance(mapping, Mapping):
        return None
    return {k: v for k, v in mapping.items()
            if isinstance(v, numbers.Real) and not isinstance(v, bool)}


def _metered(llm: LLMClient, call: Callable[..., T], *args: Any) -> tuple[T, bool | None]:
    """``call(*args)`` and whether its request was served from ``llm``'s response cache.

    Read from the change in ``llm.stats`` hits/misses around this one call, so a cache wrapper
    shared by several roles is attributed per call: True when every lookup hit, False when
    any missed, None when the client has no ``stats`` or made no lookup.
    """
    before = _numeric(getattr(llm, "stats", None))
    result = call(*args)
    after = _numeric(getattr(llm, "stats", None))
    if before is None or after is None:
        return result, None
    hits, misses = (after.get(key, 0) - before.get(key, 0) for key in ("hits", "misses"))
    return result, (misses == 0 if hits + misses > 0 else None)


def _cached_call_latency(llm: LLMClient) -> float | None:
    """The original latency (ms) of the response ``llm`` just served from its cache.

    Read from ``last_provenance["usage"]["latency_ms"]`` (DeepSeekClient records it with each
    entry); None when the client does not expose it.
    """
    provenance = getattr(llm, "last_provenance", None)
    usage = provenance.get("usage") if isinstance(provenance, Mapping) else None
    latency = usage.get("latency_ms") if isinstance(usage, Mapping) else None
    if isinstance(latency, numbers.Real) and not isinstance(latency, bool):
        return float(latency) if math.isfinite(latency) else None
    return None


def _base_client(llm: LLMClient) -> LLMClient:
    """Innermost client of a wrapper chain such as ``CachedLLMClient.inner``."""
    while isinstance(getattr(llm, "inner", None), LLMClient):
        llm = llm.inner
    return llm


def _usage_snapshot(llms: Mapping[str, LLMClient]) -> dict[int, dict[str, float]]:
    """Billed usage totals per distinct base client."""
    return {id(_base_client(llm)): totals for llm in llms.values()
            if (totals := _numeric(getattr(llm, "usage_totals", None))) is not None}


def _llm_usage(llms: Mapping[str, LLMClient], before: Mapping[int, Mapping[str, float]],
               records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """LLM usage during one run.

    ``usage_totals``: the change in billed usage, summed over distinct base clients (wrappers
    sharing one base client are counted once); None when no client exposes usage. ``cache``:
    per role, the run's calls served from the cache (``hits``) or not (``misses``), counted
    from the records' ``llm_from_cache``; None when that role's client has no ``stats``.
    """
    after = _usage_snapshot(llms)
    totals: dict[str, float] = {}
    for key, snapshot in after.items():
        for name, value in snapshot.items():
            totals[name] = totals.get(name, 0) + value - before.get(key, {}).get(name, 0)
    cache: dict[str, dict[str, int] | None] = {}
    for role, llm in llms.items():
        served = [r["llm_from_cache"][call] for r in records for call in CACHE_ROLE_CALLS[role]]
        cache[role] = (None if _numeric(getattr(llm, "stats", None)) is None else
                       {"hits": served.count(True), "misses": served.count(False)})
    return {"usage_totals": totals if after else None, "cache": cache}


class RAGEvaluator:
    """End-to-end evaluation: retrieval metrics, then generation, answer metrics and judges."""

    def __init__(self, retriever: Retriever, generator: AnswerGenerator,
                 judge: LLMJudge | None = None, embedder: PassageEncoder | None = None,
                 ks: Iterable[int] = DEFAULT_KS, retrieval_depth: int = 10,
                 mode: RetrievalMode = "hybrid", use_reranker: bool = True, error_k: int = 5,
                 fused_top_k: int | None = None) -> None:
        self.retrieval = RetrievalEvaluator(retriever, ks, retrieval_depth, error_k, fused_top_k)
        self.generator = generator
        self.judge = judge
        self.embedder = embedder
        self.mode = mode
        self.use_reranker = use_reranker

    def evaluate(self, queries: Iterable[BenchmarkQuery],
                 relevance_by_query: Mapping[str, ChunkRelevance],
                 scope: RetrievalScope = "global",
                 query_style: QueryStyle = "natural_with_contract", *,
                 sample_size: int | None = None, include_unanswerable_fraction: float = 0.0,
                 seed: int = 42, split: Split | None = None,
                 progress: bool = True) -> tuple[list[dict], dict[str, Any]]:
        """Run RAG on a seeded sample (see ``sample_queries``); returns (records, aggregate).

        Options after ``query_style`` are keyword-only. MissingAPIKeyError (and its
        subclasses) propagate: the run fails fast.
        """
        _check_options(scope, query_style, split)
        pools = _partition(queries, relevance_by_query, split)
        strategy = _chunking_strategy(relevance_by_query)
        answerable, unanswerable = sample_queries(pools.answerable, pools.unanswerable,
                                                  sample_size, include_unanswerable_fraction,
                                                  seed)
        selected = sorted(answerable + unanswerable, key=lambda q: q.query_id)
        llms = {"generator": self.generator.llm,
                **({"judge": self.judge.llm} if self.judge is not None else {})}
        before = _usage_snapshot(llms)
        records = [self.run_query(query, relevance_by_query.get(query.query_id), scope,
                                  query_style)
                   for query in tqdm(selected, desc=f"rag[{self.mode}]", disable=not progress)]
        counts = {
            "n_queries": pools.n_queries, "n_in_split": pools.n_in_split,
            "n_answerable_available": len(pools.answerable),
            "n_unanswerable_available": len(pools.unanswerable),
            "n_answerable": len(answerable), "n_unanswerable": len(unanswerable),
            "n_evaluated": len(records), "skipped": pools.skipped,
        }
        retrieval = self.retrieval
        settings = {
            "mode": self.mode, "reranked": self.use_reranker, "scope": scope,
            "query_style": query_style, "split": split,
            "strategy": strategy, "ks": list(retrieval.ks),
            "retrieval_depth": retrieval.retrieval_depth, "error_k": retrieval.error_k,
            "fused_top_k": retrieval.fused_top_k, "sample_size": sample_size,
            "include_unanswerable_fraction": include_unanswerable_fraction, "seed": seed,
            "max_context_chunks": self.generator.max_context_chunks,
            "generator_model": self.generator.llm.model,
            "judge_model": self.judge.llm.model if self.judge is not None else None,
            "semantic_similarity": self.embedder is not None,
        }
        metrics = retrieval.summarize(records, counts, settings)
        metrics["generation"] = generation_summary(records)
        metrics["llm_usage"] = _llm_usage(llms, before, records)
        return records, metrics

    def run_query(self, query: BenchmarkQuery, relevance: ChunkRelevance | None,
                  scope: RetrievalScope, query_style: QueryStyle) -> dict:
        """Retrieve, generate, score and judge one query.

        Answer metrics and correctness score the final ``answer`` shown to users. Faithfulness
        judges the model's own text for an ``uncited_answer`` (the generator replaced it) and
        is not judged when generation ``failed``. Generation latency is the measured call
        time, or the original call's latency when the answer came from the response cache
        (the stage is omitted when that is unknown).
        """
        record, result = self.retrieval.run_query(query, relevance, self.mode,
                                                  self.use_reranker, scope, query_style)
        question = record["question"]
        context = self.generator.select_context(result.chunks)
        llm = self.generator.llm
        # The generator sees the question and the retrieved chunks only.
        generated, generation_cached = _metered(llm, self.generator.generate, question,
                                                result.chunks)
        outcome, model_answer = answer_outcome(generated, _chunk_ids(context))
        record.update({
            "is_answerable": query.is_answerable,
            "answer": generated.answer,
            "supported": generated.supported,
            "answer_outcome": outcome,
            "abstained": outcome == "abstained",
            "model_answer": model_answer,
            "raw_response": generated.raw_response,
            "source_chunk_ids": list(generated.source_chunk_ids),
            "document_ids": list(generated.document_ids),
            "invalid_source_ids": list(generated.invalid_source_ids),
            "parse_error": generated.parse_error,
            "context_chunk_ids": _chunk_ids(context),
            **context_metrics(_chunk_ids(context), record["relevant_chunk_ids"]),
        })
        latency = _cached_call_latency(llm) if generation_cached else generated.latency_ms
        if latency is not None:
            record["latency_ms"]["generation"] = latency
        from_cache: dict[str, bool | None] = {
            "generation": generation_cached, "correctness": None, "faithfulness": None}
        record.update(dict.fromkeys((*ANSWER_METRICS, "correctness", "faithfulness")))
        if query.is_answerable:
            golds = list(query.answer_texts)
            record["exact_match"] = exact_match(generated.answer, golds)
            record["token_f1"] = token_f1(generated.answer, golds)
            record["cuad_jaccard_match"] = cuad_jaccard_match(generated.answer, golds,
                                                              query.category)
            if self.embedder is not None:
                record["semantic_similarity"] = semantic_similarity(generated.answer, golds,
                                                                    self.embedder)
            if self.judge is not None:
                record["correctness"], from_cache["correctness"] = _metered(
                    self.judge.llm, self.judge.correctness, question, golds, generated.answer)
        if self.judge is not None and outcome != "failed":
            judged = model_answer if outcome == "uncited_answer" else generated.answer
            record["faithfulness"], from_cache["faithfulness"] = _metered(
                self.judge.llm, self.judge.faithfulness, question, judged, context)
        record["llm_from_cache"] = from_cache
        record["error"] = self.retrieval.classify(record)
        return record


def _json_data(obj: object, nonfinite: list[float]) -> object:
    """``obj`` as plain JSON data; non-finite floats become None and are appended to
    ``nonfinite``. Raises TypeError for values JSON cannot represent."""
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    elif isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, Mapping):
        return {key: _json_data(value, nonfinite) for key, value in obj.items()}
    if isinstance(obj, set | frozenset):
        obj = sorted(obj)
    if isinstance(obj, list | tuple):
        return [_json_data(item, nonfinite) for item in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        nonfinite.append(obj)
        return None
    if obj is None or isinstance(obj, str | int | float):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serializable")


def _secrets(cfg: Mapping[str, Any]) -> list[str]:
    values = [(cfg.get(section) or {}).get("api_key") for section in ("generation", "qdrant")]
    return [value for value in values if isinstance(value, str) and value.strip()]


def _scrub(text: str, secrets: Sequence[str]) -> str:
    """``text`` with every secret (raw or JSON-escaped) replaced by ``***``."""
    for secret in secrets:
        for form in (secret, json.dumps(secret, ensure_ascii=False)[1:-1]):
            text = text.replace(form, "***")
    return text


def _write_all(texts: Mapping[Path, str]) -> None:
    """Write every file to a temp file first, then move them into place in order.

    Nothing is replaced unless every temp file was written, so put the file whose presence
    marks a complete run last.
    """
    pending: list[tuple[str, Path]] = []
    try:
        for path, text in texts.items():
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
            pending.append((tmp, path))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
        for tmp, path in pending:
            os.replace(tmp, path)
    finally:
        for tmp, _ in pending:
            Path(tmp).unlink(missing_ok=True)


def _unique_run_id(run_name: str, dirs: Mapping[str, Path]) -> str:
    base = candidate = run_id(run_name)
    n = 1
    while any(p.exists() for p in (dirs["metrics"] / f"{candidate}.json",
                                    dirs["predictions"] / f"{candidate}.jsonl",
                                    dirs["error_analysis"] / f"{candidate}.json")):
        n += 1
        candidate = f"{base}_{n}"
    return candidate


def write_run(run_name: str, cfg: Mapping[str, Any], per_query: Sequence[dict],
              metrics: Mapping[str, Any], extra: Mapping[str, Any] | None = None,
              outputs_dir: str | Path | None = None) -> Path:
    """Write one run's metadata+metrics, predictions and error analysis; returns the metrics path.

    Files (under ``outputs_dir``, default ``cfg["paths"]["outputs_dir"]``):
    ``metrics/{run_id}.json``, ``predictions/{run_id}.jsonl`` and
    ``error_analysis/{run_id}.json`` (``error_analysis.analyze`` with samples). Run settings
    come from ``metrics["settings"]`` as returned by the evaluators. The config is redacted
    and any configured API key is scrubbed from every file. All three files are serialised
    before anything is written (an unserialisable value raises TypeError and writes nothing)
    and then written atomically, the metrics file last. Non-finite numbers are written as
    null (strict JSON), with a warning.
    """
    if not _RUN_NAME.fullmatch(run_name):
        raise ValueError(f"run_name must match {_RUN_NAME.pattern}, got {run_name!r}")
    root = Path(outputs_dir) if outputs_dir is not None else resolve_path(
        cfg["paths"]["outputs_dir"])
    dirs = {name: root / name for name in OUTPUT_SUBDIRS}
    rid = _unique_run_id(run_name, dirs)
    settings = metrics.get("settings", {})
    reranked = settings.get("reranked")
    metadata = {
        "run_id": rid,
        "timestamp": utc_timestamp(),
        "git_commit": git_commit(),
        "config": redacted(dict(cfg)),
        "models": {
            "embedding": cfg["embedding"]["model"],
            "reranker": cfg["reranker"]["model"] if reranked else None,
            "llm": cfg["generation"]["model"] if "generation" in metrics else None,
        },
        "split": settings.get("split"),
        "scope": settings.get("scope"),
        "query_style": settings.get("query_style"),
        "strategy": settings.get("strategy") or CHUNKING_STRATEGY,
        "mode": settings.get("mode"),
        "reranked": reranked,
        "counts": metrics.get("counts"),
        "metrics": dict(metrics),
        "extra": dict(extra or {}),
    }
    analysis = error_analysis.analyze(list(per_query), k=settings.get("error_k", 5),
                                      fused_top_k=settings.get("fused_top_k"))
    secrets = _secrets(cfg)
    nonfinite: list[float] = []

    def dumps(obj: object, indent: int | None = 2) -> str:
        text = json.dumps(_json_data(obj, nonfinite), indent=indent, ensure_ascii=False,
                          allow_nan=False)
        return _scrub(text, secrets)

    metrics_path = dirs["metrics"] / f"{rid}.json"
    texts = {
        dirs["predictions"] / f"{rid}.jsonl":
            "".join(dumps(record, indent=None) + "\n" for record in per_query),
        dirs["error_analysis"] / f"{rid}.json": dumps({"run_id": rid, **analysis}),
        metrics_path: dumps(metadata),
    }
    if nonfinite:
        logger.warning("run %s: wrote %d non-finite number(s) as null", rid, len(nonfinite))
    for directory in dirs.values():
        ensure_dir(directory)
    _write_all(texts)
    logger.info("wrote run %s to %s", rid, root)
    return metrics_path
