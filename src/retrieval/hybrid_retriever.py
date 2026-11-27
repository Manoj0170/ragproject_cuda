"""Hybrid retrieval: BGE-M3 query -> dense + sparse legs -> RRF -> optional reranking.

``retrieve`` sees only the question (and, for the contract-scoped diagnostic, a document id).
It never receives annotations, gold chunk ids, or relevance labels (spec section 0).
"""
from __future__ import annotations

import time
from typing import Protocol

from qdrant_client import QdrantClient

from src.data.schemas import RetrievalMode, RetrievalResult, RetrievedChunk
from src.embeddings.types import EmbeddingOutput
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.rrf import reciprocal_rank_fusion
from src.retrieval.sparse_retriever import SparseRetriever
from src.utils.logging import QueryLogger
from src.utils.run_meta import utc_timestamp

MODES: tuple[str, ...] = ("dense", "sparse", "hybrid")
# Mirrors configs/retrieval.yaml; keys missing from retrieval_cfg fall back to these.
DEFAULT_RETRIEVAL_CFG: dict = {
    "dense_top_k": 30,
    "sparse_top_k": 30,
    "fused_top_k": 20,
    "rerank_top_k": 5,
    "rrf_k": 60,
    "rrf_weights": {"dense": 1.0, "sparse": 1.0},
}
_TRACE_LISTS = ("chunks", "dense_results", "sparse_results", "rrf_results", "reranked_results")


class QueryEmbedder(Protocol):
    def encode_queries(self, texts: list[str]) -> EmbeddingOutput: ...


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk],
               top_k: int) -> list[RetrievedChunk]: ...


class HybridRetriever:
    def __init__(self, embedder: QueryEmbedder, client: QdrantClient, collection: str,
                 reranker: Reranker | None = None, retrieval_cfg: dict | None = None,
                 dense_name: str = "dense", sparse_name: str = "sparse",
                 query_logger: QueryLogger | None = None):
        self.embedder = embedder
        self.collection = collection
        self.reranker = reranker
        self.cfg = {**DEFAULT_RETRIEVAL_CFG, **(retrieval_cfg or {})}
        self.dense = DenseRetriever(client, collection, vector_name=dense_name)
        self.sparse = SparseRetriever(client, collection, vector_name=sparse_name)
        self.query_logger = query_logger

    def retrieve(self, question: str, mode: RetrievalMode = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None, document_id: str | None = None) -> RetrievalResult:
        """Retrieve chunks for ``question`` and return the full per-stage trace.

        The query is embedded once. ``hybrid`` fuses the dense (``dense_top_k``) and sparse
        (``sparse_top_k``) legs with RRF into ``fused_top_k`` candidates; ``dense``/``sparse``
        use that leg's top ``fused_top_k`` as candidates. With ``use_reranker`` the candidates
        are reranked, otherwise truncated, to ``top_k`` (default ``rerank_top_k``).
        ``document_id`` restricts search to one contract (``scope="contract"`` diagnostic).
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if use_reranker and self.reranker is None:
            raise ValueError("use_reranker=True but no reranker was configured")
        cfg = self.cfg
        final_k = cfg["rerank_top_k"] if top_k is None else top_k
        if final_k < 0:
            raise ValueError(f"top_k must be >= 0, got {final_k}")
        latency = dict.fromkeys(("embedding", "dense_search", "sparse_search", "fusion",
                                 "reranking", "total"), 0.0)
        started = mark = time.perf_counter()
        query = self.embedder.encode_queries([question])
        if len(query) != 1:
            raise ValueError(f"embedder returned {len(query)} query vectors, expected 1")
        latency["embedding"] = _ms_since(mark)

        dense_results: list[RetrievedChunk] = []
        sparse_results: list[RetrievedChunk] = []
        if mode in ("dense", "hybrid"):
            mark = time.perf_counter()
            dense_results = self.dense.search(query.dense[0], cfg["dense_top_k"], document_id)
            latency["dense_search"] = _ms_since(mark)
        if mode in ("sparse", "hybrid"):
            mark = time.perf_counter()
            sparse_results = self.sparse.search(query.sparse[0], cfg["sparse_top_k"],
                                                document_id)
            latency["sparse_search"] = _ms_since(mark)

        rrf_results: list[RetrievedChunk] = []
        if mode == "hybrid":
            mark = time.perf_counter()
            rrf_results = reciprocal_rank_fusion(
                {"dense": dense_results, "sparse": sparse_results}, k=cfg["rrf_k"],
                weights=cfg["rrf_weights"], top_k=cfg["fused_top_k"])
            latency["fusion"] = _ms_since(mark)
            candidates = rrf_results
        else:
            leg = dense_results if mode == "dense" else sparse_results
            candidates = leg[:cfg["fused_top_k"]]

        reranked_results: list[RetrievedChunk] = []
        if use_reranker:
            mark = time.perf_counter()
            reranked_results = self.reranker.rerank(question, candidates, top_k=final_k)
            latency["reranking"] = _ms_since(mark)
            chunks = reranked_results
        else:
            chunks = candidates[:final_k]
        latency["total"] = _ms_since(started)

        result = RetrievalResult(
            question=question, mode=mode, reranked=use_reranker,
            scope="global" if document_id is None else "contract", document_filter=document_id,
            chunks=chunks, dense_results=dense_results, sparse_results=sparse_results,
            rrf_results=rrf_results, reranked_results=reranked_results, latency_ms=latency)
        if self.query_logger is not None:
            self.query_logger.log(self._log_record(result))
        return result

    def _log_record(self, result: RetrievalResult) -> dict:
        """Trace for the query log: every stage's ids, scores and ranks, without chunk text."""
        record = result.model_dump(exclude={name: {"__all__": {"text"}} for name in _TRACE_LISTS})
        return {"timestamp": utc_timestamp(), "collection": self.collection, **record}


def _ms_since(mark: float) -> float:
    return (time.perf_counter() - mark) * 1000.0
