"""Retrieval ablations with shared computation (plan section 8, spec section 9).

Groups (``--which``, run in the order given):

* ``modes``: A dense only, B sparse only, C hybrid RRF, D hybrid RRF + reranker
  (``evaluation.ablations.retrieval_modes``).
* ``topk``: K in ``evaluation.ablations.top_ks`` for the configured pipeline; with
  ``--with-generation`` also sampled answer quality per context size K (cached LLM).
* ``query_style``: natural vs natural_with_contract vs cuad_original, global scope.
* ``scope``: global vs contract-scoped retrieval (diagnostic).

The base variant is the clause collection, ``evaluation.query_style`` and global scope.
The modes, query_style and scope tables show every configuration of
``retrieval_modes`` for each variant, since they all derive from the same legs.

Compute reuse: each distinct question is embedded once, and for each (collection, question,
document filter) the dense and sparse legs run once at max(dense_top_k, sparse_top_k). The
dense-only, sparse-only, hybrid RRF and hybrid RRF + rerank results all come from those legs.
All fused candidates are reranked once, and every top-K is a prefix of that ranking. The
derived traces equal what ``HybridRetriever.retrieve`` returns, so the shared
RetrievalEvaluator and error analysis score them. A configuration's latency is the sum of the
stages it uses, each measured once.

Outputs: ``<outputs_dir>/metrics/ablations_<timestamp>.json`` and ``.md``, rewritten after
every group so an interrupted run keeps the finished groups, plus one evaluator run (metrics,
predictions, error analysis) per evaluation under ``<outputs_dir>/ablations/<ablation id>/``.
Every table cell is copied from those runs. A split containing test contracts needs
``--final``. Exit codes: 2 invalid or missing inputs, 3 Qdrant unreachable, 4 DeepSeek refused
the key or account, 130 interrupted.

Usage: python scripts/run_ablations.py [--split dev|test|train|all] [--limit N]
           [--which modes,topk,query_style,scope]
           [--collection NAME] [--with-generation]
           [--generation-sample N] [--final]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

from scripts.evaluate_rag import estimate_cost_usd, llm_errors, require_api_key
from scripts.evaluate_retriever import (
    MODES,
    QUERY_STYLES,
    SCOPES,
    SPLIT_CHOICES,
    ScriptError,
    check_collection,
    check_final,
    choice,
    configure_logging,
    connect_qdrant,
    fmt,
    load_eval_inputs,
    markdown_table,
    metric_header,
    model_errors,
    positive_int,
    run_name,
    split_filter,
)
from src import factory
from src.config import collection_name, deep_merge, load_config, redacted, resolve_path
from src.data.schemas import BenchmarkQuery, ChunkRelevance, RetrievalResult, RetrievedChunk
from src.embeddings.types import EmbeddingOutput
from src.evaluation.evaluator import RAGEvaluator, RetrievalEvaluator, write_run
from src.retrieval.rrf import reciprocal_rank_fusion
from src.utils.io import ensure_dir
from src.utils.logging import get_logger
from src.utils.run_meta import git_commit, run_id, utc_timestamp

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from src.retrieval.hybrid_retriever import HybridRetriever

logger = get_logger("run_ablations")

EXIT_INTERRUPTED = 130
GROUPS: tuple[str, ...] = ("modes", "topk", "query_style", "scope")
GROUP_TITLES = {
    "modes": "Retrieval modes (plan section 8: A dense, B sparse, C hybrid RRF, D C + reranker)",
    "topk": "Top-K for the configured pipeline",
    "query_style": "Query wording (global scope)",
    "scope": "Scope: global vs contract-scoped (diagnostic)",
}
LATENCY_STAGES = ("embedding", "dense_search", "sparse_search", "fusion", "reranking", "total")
TABLE_KS = (1, 5, 10)   # cutoffs the summary tables always show
SUMMARY_KEYS = ("recall@1", "recall@5", "recall@10", "mrr", "span_hit@5", "document_hit@5",
                "ndcg@10")
SUMMARY_COLUMNS = [*((key, metric_header(key)) for key in SUMMARY_KEYS),
                   ("latency_mean_ms", "Latency mean (ms)"),
                   ("latency_p95_ms", "Latency p95 (ms)"), ("n", "Queries")]
TOPK_METRICS = ("recall", "span_hit", "document_hit", "precision", "ndcg")
ANSWER_KEYS = ("exact_match", "token_f1", "cuad_jaccard_match", "semantic_similarity",
               "contextual_recall", "contextual_precision", "correctness_mean",
               "faithfulness_mean", "hallucination_rate", "abstention_accuracy")
ANSWER_COLUMNS = [("exact_match", "EM"), ("token_f1", "Token F1"),
                  ("cuad_jaccard_match", "CUAD Jaccard"), ("semantic_similarity", "Semantic sim"),
                  ("contextual_recall", "Contextual recall"),
                  ("contextual_precision", "Contextual precision"),
                  ("correctness_mean", "Correctness (0-4)"),
                  ("faithfulness_mean", "Faithfulness (0-4)"),
                  ("hallucination_rate", "Hallucination rate"),
                  ("abstention_accuracy", "Abstention accuracy"),
                  ("generation_latency_mean_ms", "Generation latency mean (ms)"),
                  ("n_generated", "Answers")]


class SkipGroup(Exception):
    """A group cannot run with the available inputs (reported in the results, not fatal)."""


@dataclass(frozen=True)
class Variant:
    """Retrieval inputs that change the legs: chunking strategy, question wording, scope."""

    strategy: str
    query_style: str
    scope: str

    @property
    def name(self) -> str:
        return f"{self.strategy}__{self.query_style}__{self.scope}"


@dataclass(frozen=True)
class RetrievalConfig:
    """A pipeline derived from the shared legs (one ``retrieval_modes`` entry)."""

    name: str
    mode: str
    use_reranker: bool


@dataclass(frozen=True)
class _Legs:
    dense: list[RetrievedChunk]
    sparse: list[RetrievedChunk]
    dense_ms: float
    sparse_ms: float


def _ms_since(mark: float) -> float:
    return (time.perf_counter() - mark) * 1000.0


class SharedLegRetriever:
    """``HybridRetriever.retrieve`` replayed from legs computed once per question and filter.

    Uses the components of ``retriever`` (embedder, dense and sparse legs, reranker, cfg); the
    HybridRetriever itself is not changed. For the same arguments ``retrieve`` returns the
    result ``retriever.retrieve`` would. ``embeddings`` (query embeddings by question) may be
    shared by retrievers over different collections; ``texts`` interns chunk texts by chunk id
    and must only be shared by retrievers over the same collection.
    """

    def __init__(self, retriever: HybridRetriever, texts: dict[str, str] | None = None,
                 embeddings: dict[str, tuple[EmbeddingOutput, float]] | None = None) -> None:
        self.embedder = retriever.embedder
        self.dense = retriever.dense
        self.sparse = retriever.sparse
        self.reranker = retriever.reranker
        self.cfg = dict(retriever.cfg)
        self._texts = texts if texts is not None else {}
        self._embeddings = embeddings if embeddings is not None else {}
        self._legs: dict[tuple[str, str | None], _Legs] = {}
        self._reranked: dict[tuple[str, str | None, str], tuple[list[RetrievedChunk], float]] = {}

    def retrieve(self, question: str, mode: str = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None, document_id: str | None = None) -> RetrievalResult:
        """Same contract as ``HybridRetriever.retrieve``, without repeating shared work."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if use_reranker and self.reranker is None:
            raise ValueError("use_reranker=True but no reranker was configured")
        cfg = self.cfg
        final_k = cfg["rerank_top_k"] if top_k is None else top_k
        if final_k < 0:
            raise ValueError(f"top_k must be >= 0, got {final_k}")
        latency = dict.fromkeys(LATENCY_STAGES, 0.0)
        latency["embedding"] = self._embed(question)[1]
        legs = self._legs_for(question, document_id)

        dense_results: list[RetrievedChunk] = []
        sparse_results: list[RetrievedChunk] = []
        if mode in ("dense", "hybrid"):
            dense_results = legs.dense[:cfg["dense_top_k"]]
            latency["dense_search"] = legs.dense_ms
        if mode in ("sparse", "hybrid"):
            sparse_results = legs.sparse[:cfg["sparse_top_k"]]
            latency["sparse_search"] = legs.sparse_ms

        rrf_results: list[RetrievedChunk] = []
        if mode == "hybrid":
            mark = time.perf_counter()
            rrf_results = reciprocal_rank_fusion(
                {"dense": dense_results, "sparse": sparse_results}, k=cfg["rrf_k"],
                weights=cfg["rrf_weights"], top_k=cfg["fused_top_k"])
            latency["fusion"] = _ms_since(mark)
            candidates = rrf_results
        else:
            candidates = (dense_results if mode == "dense" else sparse_results)[
                :cfg["fused_top_k"]]

        reranked_results: list[RetrievedChunk] = []
        if use_reranker:
            ranking, latency["reranking"] = self._rerank(question, document_id, mode, candidates)
            reranked_results = ranking[:final_k]
            chunks = reranked_results
        else:
            chunks = candidates[:final_k]
        latency["total"] = sum(latency.values())      # "total" itself is still 0.0 here
        return RetrievalResult(
            question=question, mode=mode, reranked=use_reranker,
            scope="global" if document_id is None else "contract", document_filter=document_id,
            chunks=chunks, dense_results=dense_results, sparse_results=sparse_results,
            rrf_results=rrf_results, reranked_results=reranked_results, latency_ms=latency)

    def _embed(self, question: str) -> tuple[EmbeddingOutput, float]:
        if question not in self._embeddings:
            mark = time.perf_counter()
            query = self.embedder.encode_queries([question])
            if len(query) != 1:
                raise ValueError(f"embedder returned {len(query)} query vectors, expected 1")
            self._embeddings[question] = (query, _ms_since(mark))
        return self._embeddings[question]

    def _legs_for(self, question: str, document_id: str | None) -> _Legs:
        key = (question, document_id)
        if key not in self._legs:
            query = self._embed(question)[0]
            depth = max(self.cfg["dense_top_k"], self.cfg["sparse_top_k"])
            mark = time.perf_counter()
            dense = self.dense.search(query.dense[0], depth, document_id)
            dense_ms = _ms_since(mark)
            mark = time.perf_counter()
            sparse = self.sparse.search(query.sparse[0], depth, document_id)
            self._legs[key] = _Legs(self._intern(dense), self._intern(sparse), dense_ms,
                                    _ms_since(mark))
        return self._legs[key]

    def _rerank(self, question: str, document_id: str | None, mode: str,
                candidates: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], float]:
        """The reranker's full ordering of ``candidates`` (computed once) and its latency."""
        key = (question, document_id, mode)
        if key not in self._reranked:
            mark = time.perf_counter()
            ranking = self.reranker.rerank(question, candidates, top_k=len(candidates))
            self._reranked[key] = (ranking, _ms_since(mark))
        return self._reranked[key]

    def _intern(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """One text object per chunk id, so cached legs do not hold duplicate chunk texts."""
        for chunk in chunks:
            chunk.text = self._texts.setdefault(chunk.chunk_id, chunk.text)
        return chunks


def _summary_cells(metrics: Mapping[str, Any]) -> dict[str, Any]:
    total = metrics["latency_ms"].get("total", {})
    return {**{key: metrics.get(key) for key in SUMMARY_KEYS},
            "latency_mean_ms": total.get("mean"), "latency_p95_ms": total.get("p95"),
            "n": metrics["counts"]["n_evaluated"]}


def _finite(obj: Any) -> Any:
    """``obj`` with non-finite floats replaced by None (strict JSON)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {key: _finite(value) for key, value in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(value) for value in obj]
    return obj


def _atomic_write(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class Ablation:
    """Runs the requested groups, memoising evaluations and saving results after each group."""

    def __init__(self, cfg: Mapping[str, Any], args: argparse.Namespace, split: str,
                 queries: list[BenchmarkQuery], base_relevance: dict[str, ChunkRelevance],
                 client: QdrantClient) -> None:
        evaluation, retrieval = cfg["evaluation"], cfg["retrieval"]
        ablations = evaluation["ablations"]
        self.cfg, self.args, self.split, self.queries, self.client = (cfg, args, split, queries,
                                                                      client)
        self.top_ks = sorted(set(ablations["top_ks"]))
        self.ks = sorted(set(evaluation["ks"]) | set(self.top_ks) | set(TABLE_KS))
        self.depth = max(evaluation["retrieval_depth"], max(self.ks))
        self.configs = [RetrievalConfig(c["name"], choice(c["mode"], MODES, "mode"),
                                        bool(c["use_reranker"]))
                        for c in ablations["retrieval_modes"]]
        self.base = Variant(factory.strategy_for(cfg),
                            choice(evaluation["query_style"], QUERY_STYLES, "query_style"),
                            "global")
        main = (retrieval["mode"], bool(retrieval["use_reranker"]))
        self.main = next((c for c in self.configs if (c.mode, c.use_reranker) == main),
                         RetrievalConfig(run_name(main[0], "rerank" if main[1] else "norerank"),
                                         *main))
        self.with_generation = bool(args.with_generation and "topk" in args.which)
        self.embedder = factory.build_embedder(cfg)
        self.reranker = factory.build_reranker(cfg)
        self._relevance = {self.base.strategy: base_relevance}
        self._texts: dict[str, dict[str, str]] = {}
        self._embeddings: dict[str, tuple[EmbeddingOutput, float]] = {}
        self._retrievers: dict[Variant, SharedLegRetriever] = {}
        self._evaluations: dict[tuple[Variant, str, bool], dict[str, Any]] = {}
        self._llm: tuple[Any, Any] | None = None

        outputs = resolve_path(cfg["paths"]["outputs_dir"])
        self.ablation_id = _unique_id(outputs / "metrics", outputs / "ablations")
        self.json_path = outputs / "metrics" / f"{self.ablation_id}.json"
        self.md_path = self.json_path.with_suffix(".md")
        self.runs_dir = outputs / "ablations" / self.ablation_id
        self.report: dict[str, Any] = {
            "ablation_id": self.ablation_id, "status": "running", "error": None,
            "started_at": utc_timestamp(), "updated_at": None, "git_commit": git_commit(),
            "split": split, "final": args.final, "limit": args.limit,
            "strategy": self.base.strategy,
            "collections": {self.base.strategy: self.collection_for(self.base.strategy)},
            "base_variant": asdict(self.base),
            "configurations": [asdict(c) for c in self.configs],
            "main_configuration": asdict(self.main),
            "ks": self.ks, "retrieval_depth": self.depth, "top_ks": self.top_ks,
            "retrieval": dict(retrieval),
            "models": {"embedding": cfg["embedding"]["model"], "reranker": cfg["reranker"]["model"],
                       "llm": cfg["generation"]["model"] if self.with_generation else None},
            "with_generation": self.with_generation,
            "generation_sample": (args.generation_sample or evaluation["generation"]["sample_size"]
                                  if self.with_generation else None),
            "groups_requested": list(args.which), "groups": {}, "query_counts": None,
            "reranker_cache": None, "runs_dir": str(self.runs_dir), "evaluations": {},
            "config": redacted(dict(cfg)),
        }

    # ----------------------------------------------------------------- inputs

    def collection_for(self, strategy: str) -> str:
        if strategy == self.base.strategy and self.args.collection:
            return self.args.collection
        return collection_name(self.cfg)

    def relevance_for(self, strategy: str) -> dict[str, ChunkRelevance]:
        if strategy not in self._relevance:
            try:
                self._relevance[strategy] = factory.load_relevance(self.cfg, strategy)
            except (FileNotFoundError, ValueError) as exc:
                raise ScriptError(f"cannot load the {strategy} relevance labels: {exc}") from exc
        return self._relevance[strategy]

    def variants_for(self, group: str) -> list[Variant]:
        base = self.base
        if group == "query_style":
            return [Variant(base.strategy, style, base.scope) for style in QUERY_STYLES]
        if group == "scope":
            return [Variant(base.strategy, base.query_style, scope) for scope in SCOPES]
        return [base]

    def retriever(self, variant: Variant) -> SharedLegRetriever:
        if variant not in self._retrievers:
            collection = self.collection_for(variant.strategy)
            hybrid = factory.build_retriever(self.cfg, variant.strategy, collection,
                                             embedder=self.embedder, client=self.client,
                                             reranker=self.reranker)
            self._retrievers[variant] = SharedLegRetriever(
                hybrid, texts=self._texts.setdefault(collection, {}),
                embeddings=self._embeddings)
        return self._retrievers[variant]

    # ------------------------------------------------------------ evaluations

    def evaluate(self, variant: Variant, config: RetrievalConfig) -> dict[str, Any]:
        """Retrieval evaluation of ``config`` on ``variant`` (run once, then memoised)."""
        key = (variant, config.mode, config.use_reranker)
        if key not in self._evaluations:
            evaluator = RetrievalEvaluator(self.retriever(variant), ks=self.ks,
                                           retrieval_depth=self.depth)
            with model_errors():
                records, metrics = evaluator.evaluate(
                    self.queries, self.relevance_for(variant.strategy), config.mode,
                    config.use_reranker, variant.scope, variant.query_style,
                    limit=self.args.limit, split=split_filter(self.split))
            run_file = self._write(f"{variant.name}__{config.name}", self.cfg, records, metrics,
                                   variant, config)
            self._evaluations[key] = {"id": run_file.stem, "metrics": metrics,
                                      "query_ids": [r["query_id"] for r in records]}
            if variant == self.base and self.report["query_counts"] is None:
                self.report["query_counts"] = metrics["counts"]
        return self._evaluations[key]

    def _write(self, name: str, cfg: Mapping[str, Any], records: list[dict],
               metrics: dict[str, Any], variant: Variant, config: RetrievalConfig) -> Path:
        collection = self.collection_for(variant.strategy)
        run_file = write_run(name, cfg, records, metrics, outputs_dir=self.runs_dir, extra={
            "script": "run_ablations", "ablation_id": self.ablation_id, "final": self.args.final,
            "variant": asdict(variant), "configuration": asdict(config),
            "collection": collection})
        self.report["evaluations"][run_file.stem] = {
            "variant": asdict(variant), "configuration": asdict(config),
            "collection": collection, "run_file": str(run_file), "metrics": metrics}
        return run_file

    def _rows(self, variants: Sequence[Variant],
              labels: Callable[[Variant, int, RetrievalConfig], dict[str, Any]]) -> list[dict]:
        rows = []
        for variant in variants:
            for index, config in enumerate(self.configs):
                evaluation = self.evaluate(variant, config)
                rows.append({**labels(variant, index, config),
                             **_summary_cells(evaluation["metrics"]),
                             "evaluation": evaluation["id"]})
        return rows

    # ----------------------------------------------------------------- groups

    def group_modes(self) -> dict[str, Any]:
        rows = self._rows(self.variants_for("modes"), lambda variant, index, config: {
            "config": f"{chr(ord('A') + index)} {config.name}", "mode": config.mode,
            "reranker": config.use_reranker})
        return {"columns": [("config", "Configuration"), ("mode", "Mode"),
                            ("reranker", "Reranker"), *SUMMARY_COLUMNS],
                "rows": rows, "notes": []}


    def group_topk(self) -> dict[str, Any]:
        config = self.main
        evaluation = self.evaluate(self.base, config)
        metrics = evaluation["metrics"]
        total = metrics["latency_ms"].get("total", {})
        rows = [{"k": k, **{name: metrics.get(f"{name}@{k}") for name in TOPK_METRICS},
                 "retrieval_latency_mean_ms": total.get("mean"),
                 "retrieval_latency_p95_ms": total.get("p95"),
                 "n": metrics["counts"]["n_evaluated"], "evaluation": evaluation["id"]}
                for k in self.top_ks]
        columns = [("k", "K"), *((name, f"{metric_header(name)}@K") for name in TOPK_METRICS),
                   ("retrieval_latency_mean_ms", "Retrieval latency mean (ms)"),
                   ("retrieval_latency_p95_ms", "Retrieval latency p95 (ms)"), ("n", "Queries")]
        notes = [f"Configuration {config.name} (mode {config.mode}, reranker "
                 f"{fmt(config.use_reranker)}). Every K is a prefix of one ranked list, so the "
                 "retrieval latency is the same for every K."]
        entry: dict[str, Any] = {"configuration": asdict(config), "columns": columns,
                                 "rows": rows, "notes": notes}
        if self.with_generation:
            for row in rows:
                row.update(self.answer_quality(row["k"], evaluation))
            columns += ANSWER_COLUMNS
            usage = getattr(self._generation()[0], "usage_totals", None)
            entry["llm_usage_totals"] = dict(usage) if usage is not None else None
            entry["estimated_cost_usd"] = estimate_cost_usd(usage,
                                                            self.cfg["generation"]["model"])
            gen_eval = self.cfg["evaluation"]["generation"]
            notes.append(f"Answer quality: RAG on a seeded sample of "
                         f"{self.report['generation_sample']} queries (unanswerable fraction "
                         f"{gen_eval['include_unanswerable_fraction']}, judge "
                         f"{fmt(gen_eval['judge'])}) with the top K chunks as context; LLM "
                         f"responses are cached.")
        return entry

    def group_query_style(self) -> dict[str, Any]:
        rows = self._rows(self.variants_for("query_style"), lambda variant, index, config: {
            "query_style": variant.query_style, "config": config.name})
        return {"columns": [("query_style", "Query style"), ("config", "Configuration"),
                            *SUMMARY_COLUMNS], "rows": rows, "notes": []}

    def group_scope(self) -> dict[str, Any]:
        rows = self._rows(self.variants_for("scope"), lambda variant, index, config: {
            "scope": variant.scope, "config": config.name})
        return {"columns": [("scope", "Scope"), ("config", "Configuration"), *SUMMARY_COLUMNS],
                "rows": rows,
                "notes": ["Contract scope filters retrieval to the gold contract: a diagnostic "
                          "upper bound, never the main evaluation. Global low and contract "
                          "high means a document discovery problem."]}

    # ------------------------------------------------------------- generation

    def _generation(self) -> tuple[Any, Any]:
        """(shared DeepSeek client, judge or None), built on first use."""
        if self._llm is None:
            inner = factory.build_llm(self.cfg, cached=False)
            judge_on = self.cfg["evaluation"]["generation"]["judge"]
            self._llm = (inner, factory.build_judge(self.cfg, inner=inner) if judge_on else None)
        return self._llm

    def answer_quality(self, k: int, retrieval_evaluation: Mapping[str, Any]) -> dict[str, Any]:
        """Sampled RAG answer metrics with the top ``k`` retrieved chunks as context."""
        inner, judge = self._generation()
        gen_eval = self.cfg["evaluation"]["generation"]
        cfg_k = deep_merge(dict(self.cfg), {"generation": {"context_chunks": k}})
        config = self.main
        evaluator = RAGEvaluator(
            self.retriever(self.base), factory.build_generator(cfg_k, inner=inner), judge,
            self.embedder if gen_eval["semantic_similarity"] else None, ks=self.ks,
            retrieval_depth=self.depth, mode=config.mode, use_reranker=config.use_reranker)
        with model_errors(), llm_errors():
            records, metrics = evaluator.evaluate(
                self._generation_pool(retrieval_evaluation), self.relevance_for(self.base.strategy),
                self.base.scope, self.base.query_style,
                sample_size=self.report["generation_sample"],
                include_unanswerable_fraction=gen_eval["include_unanswerable_fraction"],
                seed=self.cfg["project"]["seed"], split=split_filter(self.split))
        run_file = self._write(f"{self.base.name}__{config.name}__rag_k{k}", cfg_k, records,
                               metrics, self.base, config)
        generation = metrics["generation"]
        return {**{key: generation[key] for key in ANSWER_KEYS},
                "generation_latency_mean_ms": metrics["latency_ms"].get("generation",
                                                                        {}).get("mean"),
                "n_generated": generation["n"], "rag_evaluation": run_file.stem}

    def _generation_pool(self, retrieval_evaluation: Mapping[str, Any]) -> list[BenchmarkQuery]:
        """Queries RAG samples from. With ``--limit``: the answerable queries the retrieval
        evaluation scored plus the split's first ``limit`` unanswerable queries."""
        limit = self.args.limit
        if limit is None:
            return self.queries
        evaluated = set(retrieval_evaluation["query_ids"])
        split = split_filter(self.split)
        unanswerable = [q for q in self.queries
                        if not q.is_answerable and split in (None, q.split)][:limit]
        return [q for q in self.queries if q.query_id in evaluated] + unanswerable

    # -------------------------------------------------------------------- run

    def run(self) -> None:
        """Run every requested group; results are saved after each one and on failure."""
        groups = list(self.args.which)
        current = None
        self.save("running")
        try:
            for index, name in enumerate(groups):
                current = name
                self.report["groups"][name] = {"status": "running"}
                self.save("running")
                started = time.perf_counter()
                try:
                    entry = {"status": "complete", **getattr(self, f"group_{name}")()}
                except SkipGroup as exc:
                    logger.warning("skipping the %s group: %s", name, exc)
                    entry = {"status": "skipped", "reason": str(exc)}
                entry["seconds"] = round(time.perf_counter() - started, 3)
                self.report["groups"][name] = entry
                self._release(groups[index + 1:])
                self.save("running")
                logger.info("group %s: %s in %.1f s", name, entry["status"], entry["seconds"])
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            if self.report["groups"].get(current, {}).get("status") == "running":
                self.report["groups"][current]["status"] = status
            self.save(status, error=f"{type(exc).__name__}: {exc}")
            logger.error("ablation %s; results so far are in %s", status, self.json_path)
            raise
        self.save("complete")

    def _release(self, remaining: Sequence[str]) -> None:
        """Drop the cached legs of variants no remaining group needs."""
        needed = {variant for group in remaining for variant in self.variants_for(group)}
        for variant in [v for v in self._retrievers if v not in needed]:
            del self._retrievers[variant]

    def save(self, status: str, error: str | None = None) -> None:
        cache = getattr(self.reranker, "cache", None)
        self.report.update(status=status, error=error, updated_at=utc_timestamp(),
                           reranker_cache=cache.stats() if cache is not None else None)
        _atomic_write(self.json_path, json.dumps(_finite(self.report), indent=2,
                                                 ensure_ascii=False, allow_nan=False) + "\n")
        _atomic_write(self.md_path, render_markdown(self.report))


def _unique_id(metrics_dir: Path, runs_root: Path) -> str:
    base = candidate = run_id("ablations")
    n = 1
    while (metrics_dir / f"{candidate}.json").exists() or (runs_root / candidate).exists():
        n += 1
        candidate = f"{base}_{n}"
    return candidate


def render_markdown(report: Mapping[str, Any]) -> str:
    """Human-readable results: run metadata, then one table per requested group."""
    counts, retrieval, models = report["query_counts"], report["retrieval"], report["models"]
    base = report["base_variant"]
    lines = [
        f"# Retrieval ablations: {report['ablation_id']}", "",
        f"- Status: {report['status']}" + (f" ({report['error']})" if report["error"] else ""),
        f"- Started {report['started_at']}, updated {report['updated_at']}",
        f"- Split: {report['split']} (final run: {fmt(report['final'])}), limit: "
        f"{fmt(report['limit'])}",
        f"- Base variant: strategy {base['strategy']}, query style {base['query_style']}, "
        f"scope {base['scope']}",
        "- Collections: " + ", ".join(f"{s} = {c}" for s, c in report["collections"].items()),
        "- Query counts (base variant): " + (
            f"{counts['n_evaluated']} evaluated, {counts['n_scorable']} scorable, "
            f"{counts['n_in_split']} in split, {counts['n_queries']} total; skipped "
            f"{counts['skipped']}" if counts else "n/a"),
        f"- Cutoffs: ks {report['ks']}, retrieval depth {report['retrieval_depth']}; "
        f"dense_top_k {retrieval['dense_top_k']}, sparse_top_k {retrieval['sparse_top_k']}, "
        f"fused_top_k {retrieval['fused_top_k']}, rrf_k {retrieval['rrf_k']}, rrf_weights "
        f"{retrieval['rrf_weights']}",
        f"- Models: embedding {models['embedding']}, reranker {models['reranker']}, LLM "
        f"{fmt(models['llm'])}",
        f"- Reranker score cache: {fmt(report['reranker_cache'])}",
        f"- Git commit: {report['git_commit']}",
        f"- Per-evaluation runs: {report['runs_dir']}",
        "- Latency (ms) is the sum of the stages a configuration uses, each measured once per "
        "distinct query; reranking time includes rerank-cache hits.",
        "",
    ]
    for name in report["groups_requested"]:
        lines += [f"## {GROUP_TITLES[name]}", ""]
        group = report["groups"].get(name)
        if group is None or group["status"] != "complete":
            status = "not run yet" if group is None else group["status"]
            reason = f": {group['reason']}" if group and group.get("reason") else ""
            lines += [f"_{status.capitalize()}{reason}_", ""]
            continue
        lines += [f"- {note}" for note in group["notes"]]
        if group.get("estimated_cost_usd"):
            cost = group["estimated_cost_usd"]
            lines.append(f"- LLM cost estimate ({cost['pricing_model']} prices, "
                         f"{cost['source']}): ${cost['peak_usd']:.4f} peak, "
                         f"${cost['off_peak_usd']:.4f} off-peak")
        columns = group["columns"]
        rows = [[fmt(row.get(key), 1 if key.endswith("_ms") else 3) for key, _ in columns]
                for row in group["rows"]]
        lines += ["", markdown_table([header for _, header in columns], rows), ""]
    return "\n".join(lines)


def _groups(value: str) -> tuple[str, ...]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names or set(names) - set(GROUPS):
        raise argparse.ArgumentTypeError(f"choose from {','.join(GROUPS)}; got {value!r}")
    return tuple(dict.fromkeys(names))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLIT_CHOICES, default=None,
                        help="query split (default: evaluation.split); test/all need --final")
    parser.add_argument("--limit", type=positive_int, default=None,
                        help="evaluate only the first N scorable queries of each variant")
    parser.add_argument("--which", type=_groups, default=GROUPS, metavar=",".join(GROUPS),
                        help="comma-separated groups to run (default: all)")
    parser.add_argument("--collection", default=None,
                        help="Qdrant collection (default: <prefix>_clause)")
    parser.add_argument("--with-generation", action="store_true",
                        help="add sampled answer quality to the topk group (DeepSeek, cached)")
    parser.add_argument("--generation-sample", type=positive_int, default=None,
                        help="RAG sample size (default: evaluation.generation.sample_size)")
    parser.add_argument("--final", action="store_true",
                        help="allow the held-out test split (the single final run)")
    return parser.parse_args(argv)


def run(cfg: Mapping[str, Any], args: argparse.Namespace) -> Ablation:
    split = choice(args.split or cfg["evaluation"]["split"], SPLIT_CHOICES, "split")
    check_final(split, args.final)
    if args.with_generation:
        if "topk" in args.which:
            require_api_key(cfg)
        else:
            logger.warning("--with-generation only applies to the topk group; ignored")
    strategy = factory.strategy_for(cfg)
    queries, relevance = load_eval_inputs(cfg, strategy)
    client = connect_qdrant(cfg)
    ablation = Ablation(cfg, args, split, queries, relevance, client)
    check_collection(cfg, client, ablation.collection_for(strategy), strategy)
    ablation.run()
    return ablation


def main(argv: list[str] | None = None, cfg: Mapping[str, Any] | None = None) -> int:
    args = parse_args(argv)
    cfg = cfg if cfg is not None else load_config()
    configure_logging(cfg)
    try:
        ablation = run(cfg, args)
    except ScriptError as exc:
        logger.error("%s", exc)
        return exc.exit_code
    except KeyboardInterrupt:
        logger.error("interrupted")
        return EXIT_INTERRUPTED
    print(ablation.md_path.read_text(encoding="utf-8"))
    print(f"Results: {ablation.json_path}\n         {ablation.md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
